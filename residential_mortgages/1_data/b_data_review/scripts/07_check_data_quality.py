import argparse
import csv
from datetime import date
import os
from pathlib import Path
import sys

# Add the repository root to the import path when running this script directly
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Point matplotlib cache to a writable workspace temp directory before importing pyplot
# Avoid read-only home config warnings while preserving user-provided MPLCONFIGDIR
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from residential_mortgages.shared import (
    Checks,
    check_matches_recompute,
    connect,
    record_run,
    settings,
)

MISSING_WARN_SHARE = 0.05
BLANK_SCREEN_MIN_SHARE = 0.001

ALLOWED_ZERO_BALANCE_CODES = ("01", "02", "03", "06", "09", "15", "16", "96")
ALLOWED_MODIFICATION_FLAGS = ("Y", "N")

# Documented enumerations from the Fannie Mae glossary and file layout
# First-time buyer explicitly documents null as Unknown, so blank is included
DOCUMENTED_CATEGORICALS: dict[str, set[str]] = {
    "channel": {"R", "C", "B"},
    "loan_purpose": {"C", "R", "P", "U"},
    "property_type": {"CO", "CP", "PU", "MH", "SF"},
    "occupancy": {"P", "S", "I", "U"},
    "first_time_buyer": {"Y", "N", "<BLANK>"},
    "amortization_type": {"ARM", "FRM"},
}


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database execution
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Run data quality profile checks across loans and loan_months."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def data_cut_date(config: dict) -> date:
    # Convert settings data_cut_month YYYY-MM into the first-of-month calendar date
    # Split year and month components and return a date on day 1
    year_str, month_str = config["data"]["data_cut_month"].split("-")
    return date(int(year_str), int(month_str), 1)


def is_blank_sql(col_name: str, data_type: str) -> str:
    # Build a SQL predicate that evaluates true when a column value is missing or blank
    # Trim VARCHAR values before checking emptiness and use IS NULL for non-text types
    if "VARCHAR" in data_type.upper():
        return f'("{col_name}" IS NULL OR TRIM("{col_name}") = \'\')'
    return f'"{col_name}" IS NULL'


def get_origination_columns(con) -> list[tuple[str, str]]:
    # List all origination attribute columns from loans along with their SQL types
    # Exclude the key columns loan_id and acquisition_quarter from DESCRIBE loans
    rows = con.execute("DESCRIBE loans").fetchall()
    return [
        (row[0], row[1])
        for row in rows
        if row[0] not in ("loan_id", "acquisition_quarter")
    ]


def collect_loans_profile(
    con, quarters: list[str], orig_cols: list[tuple[str, str]]
) -> tuple[dict, dict, dict, dict]:
    # Collect vintage missingness, total loan counts, and categorical frequencies from loans
    # Scan loans one acquisition quarter at a time so full-database memory stays bounded
    missing_by_field_year: dict[tuple[str, int], dict[str, int]] = {}
    field_totals: dict[str, dict[str, int]] = {
        col: {"loans": 0, "blank": 0} for col, _ in orig_cols
    }
    cat_counts: dict[str, dict[str, int]] = {
        col: {} for col in DOCUMENTED_CATEGORICALS
    }
    loans_per_quarter: dict[str, int] = {}
    total_loans = 0
    years_seen: set[int] = set()

    blank_exprs = ", ".join(
        f'COUNT(*) FILTER (WHERE {is_blank_sql(col, dtype)})'
        for col, dtype in orig_cols
    )
    missing_sql = f"""
        SELECT COUNT(*), {blank_exprs}
        FROM loans
        WHERE acquisition_quarter = ?
    """

    cat_cols = list(DOCUMENTED_CATEGORICALS.keys())
    cat_selects = ", ".join(
        f'COALESCE(NULLIF(TRIM("{c}"), \'\'), \'<BLANK>\') AS "{c}"'
        for c in cat_cols
    )
    cat_group_cols = ", ".join(f'"{c}"' for c in cat_cols)
    cat_sql = f"""
        SELECT {cat_selects}, COUNT(*) AS n
        FROM loans
        WHERE acquisition_quarter = ?
        GROUP BY {cat_group_cols}
    """

    for quarter in quarters:
        year = int(quarter[:4])
        years_seen.add(year)
        row = con.execute(missing_sql, [quarter]).fetchone()
        q_loans = int(row[0])
        loans_per_quarter[quarter] = q_loans
        total_loans += q_loans

        for idx, (col, _) in enumerate(orig_cols):
            q_blank = int(row[1 + idx])
            bucket = missing_by_field_year.setdefault(
                (col, year), {"loans": 0, "blank": 0}
            )
            bucket["loans"] += q_loans
            bucket["blank"] += q_blank
            field_totals[col]["loans"] += q_loans
            field_totals[col]["blank"] += q_blank

        for cat_row in con.execute(cat_sql, [quarter]).fetchall():
            cnt = int(cat_row[-1])
            for idx, col in enumerate(cat_cols):
                val = cat_row[idx]
                cat_counts[col][val] = cat_counts[col].get(val, 0) + cnt

    meta = {
        "total_loans": total_loans,
        "years": sorted(years_seen),
        "loans_per_quarter": loans_per_quarter,
    }
    return missing_by_field_year, field_totals, cat_counts, meta


def write_missing_by_vintage(
    con,
    orig_cols: list[tuple[str, str]],
    years: list[int],
    missing_by_field_year: dict[tuple[str, int], dict[str, int]],
) -> list[tuple]:
    # Materialise missing_by_vintage in DuckDB across all origination fields and years
    # Compute blank_share per field-year and insert sorted rows inside the active transaction
    con.execute(
        """
        CREATE OR REPLACE TABLE missing_by_vintage (
            field VARCHAR,
            year INTEGER,
            loans BIGINT,
            blank BIGINT,
            blank_share DOUBLE
        )
        """
    )
    records: list[tuple] = []
    for col, _ in orig_cols:
        for yr in years:
            counts = missing_by_field_year.get((col, yr), {"loans": 0, "blank": 0})
            n_loans = counts["loans"]
            n_blank = counts["blank"]
            share = n_blank / n_loans if n_loans > 0 else 0.0
            records.append((col, yr, n_loans, n_blank, share))

    con.executemany(
        "INSERT INTO missing_by_vintage VALUES (?, ?, ?, ?, ?)",
        records,
    )
    return records


def collect_blank_vs_filled(
    con,
    quarters: list[str],
    qualifying_cols: list[tuple[str, str]],
) -> dict[str, dict]:
    # Compare provisional 24-month bad rates when blank versus filled for qualifying fields
    # Aggregate mature loans and bad counts one acquisition quarter at a time
    stats = {
        col: {
            "blank_mature": 0,
            "blank_bad": 0,
            "filled_mature": 0,
            "filled_bad": 0,
        }
        for col, _ in qualifying_cols
    }
    if not qualifying_cols:
        return stats

    exprs = []
    for col, dtype in qualifying_cols:
        cond = is_blank_sql(col, dtype)
        exprs.append(f"COUNT(*) FILTER (WHERE {cond})")
        exprs.append(f"COUNT(*) FILTER (WHERE {cond} AND p.outcome = 'bad')")
        exprs.append(f"COUNT(*) FILTER (WHERE NOT {cond})")
        exprs.append(f"COUNT(*) FILTER (WHERE NOT {cond} AND p.outcome = 'bad')")

    query = f"""
        SELECT {', '.join(exprs)}
        FROM loans l
        JOIN provisional_outcome p ON l.loan_id = p.loan_id
        WHERE l.acquisition_quarter = ?
          AND p.outcome IN ('bad', 'good')
    """

    for quarter in quarters:
        row = con.execute(query, [quarter]).fetchone()
        for idx, (col, _) in enumerate(qualifying_cols):
            b_m, b_b, f_m, f_b = row[idx * 4 : idx * 4 + 4]
            stats[col]["blank_mature"] += int(b_m)
            stats[col]["blank_bad"] += int(b_b)
            stats[col]["filled_mature"] += int(f_m)
            stats[col]["filled_bad"] += int(f_b)

    for col in stats:
        s = stats[col]
        b_rate = s["blank_bad"] / s["blank_mature"] if s["blank_mature"] > 0 else None
        f_rate = s["filled_bad"] / s["filled_mature"] if s["filled_mature"] > 0 else None
        ratio = (
            b_rate / f_rate
            if (b_rate is not None and f_rate is not None and f_rate > 0)
            else None
        )
        s["blank_bad_rate"] = b_rate
        s["filled_bad_rate"] = f_rate
        s["ratio"] = ratio

    return stats


def pre_scan_whole_tables(con, cutoff_date: date) -> dict:
    # Validate partition coverage, null keys, and allowed values over whole tables
    # Scan loans and loan_months once before any date filter or per-quarter loop
    loans_row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE loan_id IS NULL),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (WHERE NULLIF(TRIM(acquisition_quarter), '') IS NULL)
        FROM loans
        """
    ).fetchone()
    loans_total = int(loans_row[0])
    loans_null_id = int(loans_row[1])
    loans_distinct_id = int(loans_row[2])
    loans_blank_quarter = int(loans_row[3])
    loans_dups = (loans_total - loans_null_id) - loans_distinct_id

    quarters = [
        row[0]
        for row in con.execute(
            """
            SELECT DISTINCT acquisition_quarter
            FROM loans
            WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
            ORDER BY acquisition_quarter
            """
        ).fetchall()
    ]

    zbc_list = ", ".join(f"'{code}'" for code in ALLOWED_ZERO_BALANCE_CODES)
    mod_list = ", ".join(f"'{flag}'" for flag in ALLOWED_MODIFICATION_FLAGS)

    # Check whole loan_months table for blank/orphan quarters, NULL keys, cutoff, and allowed values
    # Run allowed-value predicates without a date filter so rows with NULL reporting_period are never dropped
    lm_row = con.execute(
        f"""
        WITH loan_quarters AS (
            SELECT DISTINCT acquisition_quarter
            FROM loans
            WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
        )
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE NULLIF(TRIM(m.acquisition_quarter), '') IS NULL),
            COUNT(*) FILTER (
                WHERE NULLIF(TRIM(m.acquisition_quarter), '') IS NOT NULL
                  AND lq.acquisition_quarter IS NULL
            ),
            COUNT(*) FILTER (WHERE m.loan_id IS NULL),
            COUNT(*) FILTER (WHERE m.reporting_period IS NULL),
            COUNT(*) FILTER (
                WHERE m.reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', m.reporting_period) > ?
            ),
            COUNT(*) FILTER (
                WHERE m.zero_balance_code IS NOT NULL
                  AND TRIM(m.zero_balance_code) != ''
                  AND TRIM(m.zero_balance_code) NOT IN ({zbc_list})
            ),
            COUNT(*) FILTER (
                WHERE m.modification_flag IS NOT NULL
                  AND TRIM(m.modification_flag) != ''
                  AND TRIM(m.modification_flag) NOT IN ({mod_list})
            ),
            COUNT(*) FILTER (
                WHERE m.delinquency_months IS NULL
                  AND NOT (
                      COALESCE(m.is_dpd_unknown, FALSE)
                      OR m.delinquency_status IS NULL
                      OR TRIM(m.delinquency_status) = ''
                  )
            ),
            COUNT(*) FILTER (
                WHERE m.delinquency_months IS NOT NULL
                  AND (m.delinquency_months < 0 OR m.delinquency_months > 99)
            )
        FROM loan_months m
        LEFT JOIN loan_quarters lq
          ON m.acquisition_quarter = lq.acquisition_quarter
        """,
        [cutoff_date],
    ).fetchone()

    return {
        "quarters": quarters,
        "loans_total": loans_total,
        "loans_null_id": loans_null_id,
        "loans_dups": loans_dups,
        "loans_blank_quarter": loans_blank_quarter,
        "lm_total_rows": int(lm_row[0]),
        "lm_blank_quarter": int(lm_row[1]),
        "lm_orphan_quarter": int(lm_row[2]),
        "lm_null_loan_id": int(lm_row[3]),
        "lm_null_rp": int(lm_row[4]),
        "lm_after_cut": int(lm_row[5]),
        "bad_zbc": int(lm_row[6]),
        "bad_mod_flag": int(lm_row[7]),
        "bad_dpd_null": int(lm_row[8]),
        "bad_dpd_range": int(lm_row[9]),
    }


def check_loans_duplicates(con, pre_scan: dict) -> tuple[int, int, str]:
    # Obtain duplicate and null loan_id counts for loans and cross-check against data_dictionary
    # Use direct whole-table loans counts from pre_scan so cross-quarter duplicates are never missed
    loans_dups = pre_scan["loans_dups"]
    loans_nulls = pre_scan["loans_null_id"]
    total_loans = pre_scan["loans_total"]

    has_dict = (
        con.execute(
            """
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_schema = 'main' AND table_name = 'data_dictionary'
            """
        ).fetchone()[0]
        > 0
    )
    if has_dict:
        dict_row = con.execute(
            """
            SELECT rows, filled, distinct_values
            FROM data_dictionary
            WHERE "table" = 'loans' AND field = 'loan_id'
            """
        ).fetchone()
        if dict_row is not None and int(dict_row[0]) == total_loans:
            rows_cnt, filled_cnt, distinct_cnt = (
                int(dict_row[0]),
                int(dict_row[1]),
                int(dict_row[2]),
            )
            dict_nulls = rows_cnt - filled_cnt
            dict_dups = filled_cnt - distinct_cnt
            if dict_dups == loans_dups and dict_nulls == loans_nulls:
                return (
                    loans_dups,
                    loans_nulls,
                    "matches step 1.05 data_dictionary and direct loans count",
                )
            return (
                loans_dups,
                loans_nulls,
                f"recounted directly from loans (data_dictionary reported dups={dict_dups:,}, nulls={dict_nulls:,})",
            )

    return loans_dups, loans_nulls, "recounted directly from loans"


def count_cross_quarter_duplicates(con, pre_scan: dict) -> tuple[int, int]:
    # Count composite key duplicates spanning multiple quarters or sitting in blank or orphan quarters
    # Check all non-null key rows with no data-cut filter while restricting composite grouping to flagged loans
    cross_extra_dups = 0
    if pre_scan["multi_q_count"] > 0:
        cross_total = int(
            con.execute(
                """
                WITH multi_q_loans AS (
                    SELECT loan_id
                    FROM loan_months
                    WHERE loan_id IS NOT NULL
                      AND reporting_period IS NOT NULL
                    GROUP BY loan_id
                    HAVING MIN(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                        <> MAX(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                )
                SELECT COALESCE(SUM(cnt - 1), 0)
                FROM (
                    SELECT m.loan_id, m.reporting_period, COUNT(*) AS cnt
                    FROM loan_months m
                    JOIN multi_q_loans mq ON m.loan_id = mq.loan_id
                    WHERE m.reporting_period IS NOT NULL
                    GROUP BY m.loan_id, m.reporting_period
                    HAVING COUNT(*) > 1
                )
                """
            ).fetchone()[0]
        )
        cross_within_valid_q = int(
            con.execute(
                """
                WITH loan_quarters AS (
                    SELECT DISTINCT acquisition_quarter
                    FROM loans
                    WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
                ),
                multi_q_loans AS (
                    SELECT loan_id
                    FROM loan_months
                    WHERE loan_id IS NOT NULL
                      AND reporting_period IS NOT NULL
                    GROUP BY loan_id
                    HAVING MIN(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                        <> MAX(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                )
                SELECT COALESCE(SUM(cnt - 1), 0)
                FROM (
                    SELECT m.acquisition_quarter, m.loan_id, m.reporting_period, COUNT(*) AS cnt
                    FROM loan_months m
                    JOIN multi_q_loans mq ON m.loan_id = mq.loan_id
                    JOIN loan_quarters lq ON m.acquisition_quarter = lq.acquisition_quarter
                    WHERE m.reporting_period IS NOT NULL
                    GROUP BY m.acquisition_quarter, m.loan_id, m.reporting_period
                    HAVING COUNT(*) > 1
                )
                """
            ).fetchone()[0]
        )
        cross_extra_dups = cross_total - cross_within_valid_q

    unindexed_q_dups = 0
    if pre_scan["lm_blank_quarter"] + pre_scan["lm_orphan_quarter"] > 0:
        unindexed_q_dups = int(
            con.execute(
                """
                WITH loan_quarters AS (
                    SELECT DISTINCT acquisition_quarter
                    FROM loans
                    WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
                ),
                multi_q_loans AS (
                    SELECT loan_id
                    FROM loan_months
                    WHERE loan_id IS NOT NULL
                      AND reporting_period IS NOT NULL
                    GROUP BY loan_id
                    HAVING MIN(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                        <> MAX(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                )
                SELECT COALESCE(SUM(cnt - 1), 0)
                FROM (
                    SELECT m.loan_id, m.reporting_period, COUNT(*) AS cnt
                    FROM loan_months m
                    LEFT JOIN loan_quarters lq ON m.acquisition_quarter = lq.acquisition_quarter
                    LEFT JOIN multi_q_loans mq ON m.loan_id = mq.loan_id
                    WHERE lq.acquisition_quarter IS NULL
                      AND mq.loan_id IS NULL
                      AND m.loan_id IS NOT NULL
                      AND m.reporting_period IS NOT NULL
                    GROUP BY m.loan_id, m.reporting_period
                    HAVING COUNT(*) > 1
                )
                """
            ).fetchone()[0]
        )

    return cross_extra_dups, unindexed_q_dups


def scan_loan_months_quality(
    con,
    pre_scan: dict,
    cutoff_date: date,
    loans_per_quarter: dict[str, int],
) -> dict:
    # Check duplicates and allowed values across all rows plus integrity and orig_date up to cutoff
    # Scan loan_months one quarter at a time and include unindexed quarters for full-table parity
    quarters = pre_scan["quarters"]
    zbc_list = ", ".join(f"'{code}'" for code in ALLOWED_ZERO_BALANCE_CODES)
    mod_list = ", ".join(f"'{flag}'" for flag in ALLOWED_MODIFICATION_FLAGS)

    quarter_sql = f"""
        WITH q_loans AS (
            SELECT loan_id, MIN(orig_date) AS orig_date
            FROM loans
            WHERE acquisition_quarter = ?
            GROUP BY loan_id
        ),
        q_months AS (
            SELECT
                loan_id,
                reporting_period,
                zero_balance_code,
                modification_flag,
                delinquency_months,
                is_dpd_unknown,
                delinquency_status
            FROM loan_months
            WHERE acquisition_quarter = ?
        ),
        -- The two distinct counts are grouped subqueries, not COUNT(DISTINCT) in this one ungrouped aggregate:
        -- a grouped aggregate can spill to disk, the distinct sets of a large quarter could not (out of memory)
        distinct_keys AS (
            SELECT COUNT(*) AS n FROM (
                SELECT 1 FROM q_months WHERE loan_id IS NOT NULL AND reporting_period IS NOT NULL
                GROUP BY loan_id, reporting_period)
        ),
        matched AS (
            SELECT COUNT(*) AS n FROM (
                SELECT 1 FROM q_months m JOIN q_loans l ON m.loan_id = l.loan_id
                WHERE m.reporting_period IS NULL OR DATE_TRUNC('month', m.reporting_period) <= DATE '{cutoff_date}'
                GROUP BY m.loan_id)
        )
        SELECT
            COUNT(*) AS q_all_rows,
            COUNT(*) FILTER (WHERE m.loan_id IS NOT NULL AND m.reporting_period IS NOT NULL) AS q_valid_keys,
            ANY_VALUE((SELECT n FROM distinct_keys)) AS q_distinct_keys,
            COUNT(*) FILTER (
                WHERE (m.reporting_period IS NULL OR DATE_TRUNC('month', m.reporting_period) <= DATE '{cutoff_date}')
                  AND l.loan_id IS NULL
            ) AS orphan_months,
            ANY_VALUE((SELECT n FROM matched)) AS matched_loans,
            COUNT(*) FILTER (
                WHERE l.orig_date IS NOT NULL
                  AND m.reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', m.reporting_period) <= DATE '{cutoff_date}'
                  AND DATE_TRUNC('month', m.reporting_period) < DATE_TRUNC('month', l.orig_date)
            ) AS rp_before_orig,
            COUNT(*) FILTER (WHERE m.loan_id IS NOT NULL AND l.loan_id IS NULL) AS wrong_q_rows,
            COALESCE(SUM(CASE
                WHEN COALESCE(NULLIF(TRIM(m.zero_balance_code), ''), '01') NOT IN ({zbc_list}) THEN 1
                ELSE 0
            END), 0) AS recomp_bad_zbc,
            COALESCE(SUM(CASE
                WHEN COALESCE(NULLIF(TRIM(m.modification_flag), ''), 'N') NOT IN ({mod_list}) THEN 1
                ELSE 0
            END), 0) AS recomp_bad_mod_flag,
            COALESCE(SUM(CASE
                WHEN m.delinquency_months IS NULL
                 AND NOT COALESCE(m.is_dpd_unknown, FALSE)
                 AND NULLIF(TRIM(m.delinquency_status), '') IS NOT NULL THEN 1
                ELSE 0
            END), 0) AS recomp_bad_dpd_null,
            COALESCE(SUM(CASE
                WHEN m.delinquency_months IS NOT NULL
                 AND NOT (m.delinquency_months BETWEEN 0 AND 99) THEN 1
                ELSE 0
            END), 0) AS recomp_bad_dpd_range
        FROM q_months m
        LEFT JOIN q_loans l ON m.loan_id = l.loan_id
    """

    recomp_all_rows = 0
    within_q_dups = 0
    rp_before_orig_total = 0
    recomp_bad_zbc = 0
    recomp_bad_mod_flag = 0
    recomp_bad_dpd_null = 0
    recomp_bad_dpd_range = 0
    anomaly_quarters: list[str] = []
    any_wrong_q_rows = False

    for quarter in quarters:
        row = con.execute(
            quarter_sql,
            [quarter, quarter],
        ).fetchone()
        (
            q_all_rows,
            q_valid_keys,
            q_distinct_keys,
            orphan_months,
            matched_loans,
            rp_before_orig,
            wrong_q_rows,
            q_bad_zbc,
            q_bad_mod,
            q_bad_dpd_null,
            q_bad_dpd_range,
        ) = [int(v) for v in row]

        recomp_all_rows += q_all_rows
        within_q_dups += q_valid_keys - q_distinct_keys
        rp_before_orig_total += rp_before_orig
        recomp_bad_zbc += q_bad_zbc
        recomp_bad_mod_flag += q_bad_mod
        recomp_bad_dpd_null += q_bad_dpd_null
        recomp_bad_dpd_range += q_bad_dpd_range

        q_loans_expected = loans_per_quarter.get(quarter, 0)
        if orphan_months > 0 or matched_loans != q_loans_expected:
            anomaly_quarters.append(quarter)
        any_wrong_q_rows = any_wrong_q_rows or wrong_q_rows > 0

    has_unindexed_q = (pre_scan["lm_blank_quarter"] + pre_scan["lm_orphan_quarter"]) > 0
    # A loan can span quarters only if some quarter holds monthly rows whose loan is not a loans row of
    # that quarter (any date), or rows sit in blank/orphan quarters. Only then pay for the whole-table
    # GROUP BY loan_id over every monthly row (57.6M groups on full).
    pre_scan["multi_q_count"] = 0
    if any_wrong_q_rows or has_unindexed_q:
        pre_scan["multi_q_count"] = int(
            con.execute(
                """
                SELECT COUNT(*)
                FROM (
                    SELECT loan_id
                    FROM loan_months
                    WHERE loan_id IS NOT NULL
                      AND reporting_period IS NOT NULL
                    GROUP BY loan_id
                    HAVING MIN(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                        <> MAX(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                )
                """
            ).fetchone()[0]
        )
    cross_extra_dups, unindexed_q_dups = count_cross_quarter_duplicates(con, pre_scan)

    orphan_months_total = 0
    loans_without_months_total = 0
    # Include blank and orphan quarter rows in the independent allowed-value recomputation
    # Query only rows outside valid loan_quarters so the partition stays disjoint from quarters
    if has_unindexed_q:
        unindexed_row = con.execute(
            f"""
            WITH loan_quarters AS (
                SELECT DISTINCT acquisition_quarter
                FROM loans
                WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
            )
            SELECT
                COUNT(*),
                COALESCE(SUM(CASE
                    WHEN COALESCE(NULLIF(TRIM(m.zero_balance_code), ''), '01') NOT IN ({zbc_list}) THEN 1
                    ELSE 0
                END), 0),
                COALESCE(SUM(CASE
                    WHEN COALESCE(NULLIF(TRIM(m.modification_flag), ''), 'N') NOT IN ({mod_list}) THEN 1
                    ELSE 0
                END), 0),
                COALESCE(SUM(CASE
                    WHEN m.delinquency_months IS NULL
                     AND NOT COALESCE(m.is_dpd_unknown, FALSE)
                     AND NULLIF(TRIM(m.delinquency_status), '') IS NOT NULL THEN 1
                    ELSE 0
                END), 0),
                COALESCE(SUM(CASE
                    WHEN m.delinquency_months IS NOT NULL
                     AND NOT (m.delinquency_months BETWEEN 0 AND 99) THEN 1
                    ELSE 0
                END), 0)
            FROM loan_months m
            LEFT JOIN loan_quarters lq ON m.acquisition_quarter = lq.acquisition_quarter
            WHERE lq.acquisition_quarter IS NULL
            """
        ).fetchone()
        recomp_all_rows += int(unindexed_row[0])
        recomp_bad_zbc += int(unindexed_row[1])
        recomp_bad_mod_flag += int(unindexed_row[2])
        recomp_bad_dpd_null += int(unindexed_row[3])
        recomp_bad_dpd_range += int(unindexed_row[4])

    # Recompute cross-table key integrity globally whenever any quarter or partition shows anomalies
    # Include unindexed quarters and NULL reporting_period rows so orphan records cannot escape
    if anomaly_quarters or has_unindexed_q:
        for quarter in anomaly_quarters:
            orphan_months_total += int(
                con.execute(
                    """
                    SELECT COUNT(*)
                    FROM loan_months m
                    LEFT JOIN loans l ON m.loan_id = l.loan_id
                    WHERE m.acquisition_quarter = ?
                      AND (m.reporting_period IS NULL OR DATE_TRUNC('month', m.reporting_period) <= ?)
                      AND l.loan_id IS NULL
                    """,
                    [quarter, cutoff_date],
                ).fetchone()[0]
            )
        if has_unindexed_q:
            orphan_months_total += int(
                con.execute(
                    """
                    WITH loan_quarters AS (
                        SELECT DISTINCT acquisition_quarter
                        FROM loans
                        WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
                    )
                    SELECT COUNT(*)
                    FROM loan_months m
                    LEFT JOIN loan_quarters lq ON m.acquisition_quarter = lq.acquisition_quarter
                    LEFT JOIN loans l ON m.loan_id = l.loan_id
                    WHERE lq.acquisition_quarter IS NULL
                      AND (m.reporting_period IS NULL OR DATE_TRUNC('month', m.reporting_period) <= ?)
                      AND l.loan_id IS NULL
                    """,
                    [cutoff_date],
                ).fetchone()[0]
            )
        loans_without_months_total = int(
            con.execute(
                """
                SELECT COUNT(*)
                FROM loans l
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM loan_months m
                    WHERE m.loan_id = l.loan_id
                      AND (m.reporting_period IS NULL OR DATE_TRUNC('month', m.reporting_period) <= ?)
                )
                """,
                [cutoff_date],
            ).fetchone()[0]
        )

    return {
        "rows": pre_scan["lm_total_rows"],
        "recomp_all_rows": recomp_all_rows,
        "within_q_dups": within_q_dups,
        "cross_q_dups": cross_extra_dups + unindexed_q_dups,
        "dup_keys": within_q_dups + cross_extra_dups + unindexed_q_dups,
        "null_loan_id": pre_scan["lm_null_loan_id"],
        "null_rp": pre_scan["lm_null_rp"],
        "after_cut": pre_scan["lm_after_cut"],
        "blank_quarter": pre_scan["lm_blank_quarter"],
        "orphan_quarter": pre_scan["lm_orphan_quarter"],
        "orphan_months": orphan_months_total,
        "loans_without_months": loans_without_months_total,
        "rp_before_orig": rp_before_orig_total,
        "bad_zbc": pre_scan["bad_zbc"],
        "bad_mod_flag": pre_scan["bad_mod_flag"],
        "bad_dpd_null": pre_scan["bad_dpd_null"],
        "bad_dpd_range": pre_scan["bad_dpd_range"],
        "recomp_bad_zbc": recomp_bad_zbc,
        "recomp_bad_mod_flag": recomp_bad_mod_flag,
        "recomp_bad_dpd_null": recomp_bad_dpd_null,
        "recomp_bad_dpd_range": recomp_bad_dpd_range,
    }


def evaluate_checks(
    con,
    orig_cols: list[tuple[str, str]],
    years: list[int],
    missing_by_field_year: dict[tuple[str, int], dict[str, int]],
    field_totals: dict[str, dict[str, int]],
    blank_vs_filled: dict[str, dict],
    loans_dup_info: tuple[int, int, str],
    pre_scan: dict,
    lm_totals: dict,
    cat_counts: dict[str, dict[str, int]],
    total_loans: int,
    checks: Checks,
) -> list[tuple]:
    # Build all data_quality_checks rows and emit matching PASS, WARN, or FAIL lines via Checks
    # Verify computed totals independently against committed tables and return ordered check rows
    check_rows: list[tuple] = []
    total_months = lm_totals["rows"]

    # Check (a): Missing values by acquisition year for every origination field in loans
    # Warn for any origination field exceeding 5% blank in at least one acquisition year
    warn_missing_fields: list[str] = []
    pass_missing_count = 0
    for col, _ in orig_cols:
        worst_year = years[0]
        worst_blank = -1
        worst_loans = 0
        worst_share = -1.0
        years_over = 0
        for yr in years:
            counts = missing_by_field_year.get((col, yr), {"loans": 0, "blank": 0})
            n_loans = counts["loans"]
            n_blank = counts["blank"]
            share = n_blank / n_loans if n_loans > 0 else 0.0
            if share > MISSING_WARN_SHARE:
                years_over += 1
            if share > worst_share:
                worst_share = share
                worst_year = yr
                worst_blank = n_blank
                worst_loans = n_loans

        tot_blank = field_totals[col]["blank"]
        tot_share = tot_blank / total_loans if total_loans > 0 else 0.0
        status = "WARN" if worst_share > MISSING_WARN_SHARE else "PASS"
        note = (
            f"worst_year={worst_year} ({worst_blank:,}/{worst_loans:,}); "
            f"years_over_5pct={years_over}/{len(years)}; "
            f"overall={tot_blank:,}/{total_loans:,} ({tot_share:.2%})"
        )
        check_rows.append(
            (
                "missing_by_vintage",
                col,
                f"year {worst_year}",
                worst_blank,
                worst_share,
                "<= 0.05 in every year",
                status,
                note,
            )
        )
        if status == "WARN":
            warn_missing_fields.append(col)
            checks.warn(
                f"missing_by_vintage:{col}",
                f"peak={worst_share:.1%} in {worst_year} ({worst_blank:,}/{worst_loans:,}), "
                f"years>5%={years_over}/{len(years)}",
            )
        else:
            pass_missing_count += 1

    # Independently verify missing_by_vintage table totals against loans pre-scan and field sums
    # Query the written missing_by_vintage table in DuckDB and compare row and loan counts
    mv_stats = con.execute(
        """
        SELECT
            COUNT(*),
            COALESCE(SUM(loans), 0),
            COUNT(*) FILTER (WHERE blank_share < 0 OR blank_share > 1 OR blank > loans)
        FROM missing_by_vintage
        """
    ).fetchone()
    mv_ok = (
        pass_missing_count + len(warn_missing_fields) == len(orig_cols)
        and int(mv_stats[0]) == len(orig_cols) * len(years)
        and int(mv_stats[1]) == pre_scan["loans_total"] * len(orig_cols)
        and int(mv_stats[2]) == 0
    )
    checks.add(
        "missing_by_vintage_low_blank_fields",
        mv_ok,
        f"{pass_missing_count}/{len(orig_cols)} origination fields <=5.0% blank across all {len(years)} years",
    )

    # Check (b): Provisional 24-month bad rate when blank vs filled (>=0.1% blank fields)
    # Record both rates and their ratio for qualifying fields, or PASS cleanly when none qualify
    bvf_summaries: list[str] = []
    mature_pop_row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE outcome = 'bad')
        FROM provisional_outcome
        WHERE outcome IN ('bad', 'good')
        """
    ).fetchone()
    expected_mature = int(mature_pop_row[0])
    expected_bad = int(mature_pop_row[1])
    bvf_pop_mismatches = 0

    for col, s in blank_vs_filled.items():
        if (
            s["blank_mature"] + s["filled_mature"] != expected_mature
            or s["blank_bad"] + s["filled_bad"] != expected_bad
        ):
            bvf_pop_mismatches += 1
        b_rate_str = (
            f"{s['blank_bad_rate']:.2%}" if s["blank_bad_rate"] is not None else "n/a"
        )
        f_rate_str = (
            f"{s['filled_bad_rate']:.2%}" if s["filled_bad_rate"] is not None else "n/a"
        )
        ratio_str = f"{s['ratio']:.2f}x" if s["ratio"] is not None else "n/a"
        note = (
            f"blank_bad={s['blank_bad']:,}/{s['blank_mature']:,} ({b_rate_str}); "
            f"filled_bad={s['filled_bad']:,}/{s['filled_mature']:,} ({f_rate_str}); "
            f"ratio={ratio_str}; provisional_outcome rerun in step 1.32"
        )
        check_rows.append(
            (
                "blank_vs_filled_bad_rate",
                col,
                "mature loans (provisional_outcome)",
                s["blank_mature"],
                s["ratio"],
                "informative screen (blank / filled bad rate)",
                "PASS",
                note,
            )
        )
        bvf_summaries.append(f"{col}={ratio_str}")

    if blank_vs_filled:
        checks.add(
            "blank_vs_filled_bad_rate",
            bvf_pop_mismatches == 0,
            f"{len(blank_vs_filled)} fields >=0.1% blank screened on provisional_outcome: "
            + ", ".join(bvf_summaries)
            + (f" (mature_mismatches={bvf_pop_mismatches})" if bvf_pop_mismatches else ""),
        )
    else:
        check_rows.append(
            (
                "blank_vs_filled_bad_rate",
                "<none>",
                "mature loans (provisional_outcome)",
                0,
                None,
                ">= 0.001 blank share to screen",
                "PASS",
                "no field to screen; provisional_outcome rerun in step 1.32",
            )
        )
        checks.add(
            "blank_vs_filled_bad_rate",
            True,
            "no field to screen",
        )

    # Check (c0): Whole-table partition coverage before per-quarter scanning
    # Fail if any loan_months row has a blank or unknown acquisition_quarter or loans has blank quarters
    bad_quarter_rows = lm_totals["blank_quarter"] + lm_totals["orphan_quarter"]
    loans_blank_q = pre_scan["loans_blank_quarter"]
    quarter_cov_issues = bad_quarter_rows + loans_blank_q
    quarter_cov_status = "PASS" if quarter_cov_issues == 0 else "FAIL"
    check_rows.append(
        (
            "loan_months_quarter_coverage",
            "acquisition_quarter",
            "loan_months & loans (all rows)",
            quarter_cov_issues,
            bad_quarter_rows / total_months if total_months > 0 else 0.0,
            "= 0",
            quarter_cov_status,
            f"lm_blank_quarter={lm_totals['blank_quarter']:,}, "
            f"lm_orphan_quarter={lm_totals['orphan_quarter']:,}, "
            f"loans_blank_quarter={loans_blank_q:,}",
        )
    )
    checks.add(
        "loan_months_quarter_coverage",
        quarter_cov_issues == 0,
        f"lm_blank_quarter={lm_totals['blank_quarter']:,}, "
        f"lm_orphan_quarter={lm_totals['orphan_quarter']:,}, "
        f"loans_blank_quarter={loans_blank_q:,}",
    )

    # Check (c): Duplicate keys on loans (loan_id) and loan_months (loan_id, reporting_period)
    # Fail immediately if any duplicate or null key value exists across the whole table
    loans_dups, loans_nulls, loans_source = loans_dup_info
    loans_key_issues = loans_dups + loans_nulls
    loans_dup_status = "PASS" if loans_key_issues == 0 else "FAIL"
    check_rows.append(
        (
            "duplicates_loans",
            "loan_id",
            "loans (all rows)",
            loans_key_issues,
            loans_key_issues / pre_scan["loans_total"] if pre_scan["loans_total"] > 0 else 0.0,
            "= 0",
            loans_dup_status,
            f"duplicates={loans_dups:,}, null_loan_id={loans_nulls:,}; {loans_source}",
        )
    )
    checks.add(
        "duplicates_loans",
        loans_key_issues == 0,
        f"duplicates={loans_dups:,}, null_loan_id={loans_nulls:,} ({loans_source})",
    )

    lm_dups = lm_totals["dup_keys"]
    lm_null_keys = lm_totals["null_loan_id"] + lm_totals["null_rp"]
    lm_key_issues = lm_dups + lm_null_keys
    lm_dup_status = "PASS" if lm_key_issues == 0 else "FAIL"
    check_rows.append(
        (
            "duplicates_loan_months",
            "loan_id, reporting_period",
            "loan_months (whole table; NULL keys before cutoff)",
            lm_key_issues,
            lm_key_issues / total_months if total_months > 0 else 0.0,
            "= 0",
            lm_dup_status,
            f"duplicates={lm_dups:,} (within_q={lm_totals['within_q_dups']:,}, cross_q={lm_totals['cross_q_dups']:,}), "
            f"null_loan_id={lm_totals['null_loan_id']:,}, "
            f"null_reporting_period={lm_totals['null_rp']:,}",
        )
    )
    checks.add(
        "duplicates_loan_months",
        lm_key_issues == 0,
        f"duplicates={lm_dups:,} (within_q={lm_totals['within_q_dups']:,}, cross_q={lm_totals['cross_q_dups']:,}), "
        f"null_loan_id={lm_totals['null_loan_id']:,}, "
        f"null_reporting_period={lm_totals['null_rp']:,}",
    )

    # Check (d): Key integrity across loans and loan_months plus reporting_period vs orig_date
    # Fail on orphan months or loans with no monthly records; warn if reporting_period precedes orig_date
    orphans = lm_totals["orphan_months"]
    orphan_status = "PASS" if orphans == 0 else "FAIL"
    check_rows.append(
        (
            "key_integrity_orphan_months",
            "loan_id",
            "loan_months -> loans",
            orphans,
            orphans / total_months if total_months > 0 else 0.0,
            "= 0",
            orphan_status,
            f"loan_months rows with loan_id missing from loans: {orphans:,}",
        )
    )
    checks.add(
        "key_integrity_orphan_months",
        orphans == 0,
        f"orphan_loan_months={orphans:,}",
    )

    no_months = lm_totals["loans_without_months"]
    no_months_status = "PASS" if no_months == 0 else "FAIL"
    check_rows.append(
        (
            "key_integrity_loans_without_months",
            "loan_id",
            "loans -> loan_months",
            no_months,
            no_months / total_loans if total_loans > 0 else 0.0,
            "= 0",
            no_months_status,
            f"loans with zero monthly records up to data_cut_month: {no_months:,}",
        )
    )
    checks.add(
        "key_integrity_loans_without_months",
        no_months == 0,
        f"loans_without_months={no_months:,}",
    )

    rp_before = lm_totals["rp_before_orig"]
    rp_before_status = "WARN" if rp_before > 0 else "PASS"
    check_rows.append(
        (
            "reporting_period_before_orig_date",
            "reporting_period",
            "loan_months vs loans.orig_date",
            rp_before,
            rp_before / total_months if total_months > 0 else 0.0,
            "= 0 (WARN if > 0)",
            rp_before_status,
            f"loan-months with reporting_period before orig_date: {rp_before:,}",
        )
    )
    if rp_before > 0:
        checks.warn(
            "reporting_period_before_orig_date",
            f"rows={rp_before:,} ({rp_before / total_months:.4%})",
        )
    else:
        checks.add(
            "reporting_period_before_orig_date",
            True,
            f"rows={rp_before:,}",
        )

    # Check (e): Allowed values across all rows of loan_months (FAIL on any violation)
    # Verify zero_balance_code, modification_flag, delinquency_months NULL rule, and 0..99 range
    allowed_specs = [
        (
            "allowed_zero_balance_code",
            "zero_balance_code",
            lm_totals["bad_zbc"],
            "in (01, 02, 03, 06, 09, 15, 16, 96) or blank",
        ),
        (
            "allowed_modification_flag",
            "modification_flag",
            lm_totals["bad_mod_flag"],
            "in (Y, N) or blank",
        ),
        (
            "allowed_delinquency_months_null",
            "delinquency_months",
            lm_totals["bad_dpd_null"],
            "NULL only where is_dpd_unknown or blank status",
        ),
        (
            "allowed_delinquency_months_range",
            "delinquency_months",
            lm_totals["bad_dpd_range"],
            "between 0 and 99 when non-NULL",
        ),
    ]
    for chk_name, fld_name, bad_cnt, rule_desc in allowed_specs:
        status = "PASS" if bad_cnt == 0 else "FAIL"
        check_rows.append(
            (
                chk_name,
                fld_name,
                "loan_months (all rows)",
                bad_cnt,
                bad_cnt / total_months if total_months > 0 else 0.0,
                "= 0",
                status,
                f"rule: {rule_desc}; violations={bad_cnt:,}",
            )
        )
        checks.add(
            chk_name,
            bad_cnt == 0,
            f"violations={bad_cnt:,} ({rule_desc})",
        )

    # Check (f): Documented categorical values on origination fields
    # List all values found with counts and emit WARN if any unexpected value appears
    for col, allowed_set in DOCUMENTED_CATEGORICALS.items():
        counts_map = cat_counts[col]
        sorted_items = sorted(counts_map.items(), key=lambda kv: (-kv[1], kv[0]))
        found_str = ", ".join(f"{val}={cnt:,}" for val, cnt in sorted_items)
        unexpected = [(val, cnt) for val, cnt in sorted_items if val not in allowed_set]
        unexpected_cnt = sum(cnt for _, cnt in unexpected)
        unexpected_str = (
            ", ".join(f"{val}={cnt:,}" for val, cnt in unexpected)
            if unexpected
            else "none"
        )
        status = "WARN" if unexpected_cnt > 0 else "PASS"
        allowed_desc = ", ".join(sorted(allowed_set))
        check_rows.append(
            (
                "categorical_documented_values",
                col,
                "loans",
                unexpected_cnt,
                unexpected_cnt / total_loans if total_loans > 0 else 0.0,
                f"in {{{allowed_desc}}}",
                status,
                f"values_found=[{found_str}]; unexpected={unexpected_str}",
            )
        )
        if unexpected_cnt > 0:
            checks.warn(
                f"categorical_{col}",
                f"unexpected={unexpected_str}; found=[{found_str}]",
            )
        else:
            checks.add(
                f"categorical_{col}",
                True,
                f"all documented ({found_str})",
            )

    return check_rows


def check_stored_results_against_recompute(
    con,
    orig_cols: list[tuple[str, str]],
    qualifying_cols: list[tuple[str, str]],
    lm_totals: dict,
    checks: Checks,
) -> None:
    # Recompute the stored results with whole-table queries, separate from the per-quarter build
    # Fail if missing_by_vintage, the blank-vs-filled rates or the allowed-value counts differ
    vintage_sql = " UNION ALL ".join(
        f"""SELECT '{col}', CAST(LEFT(acquisition_quarter, 4) AS INTEGER),
                   COUNT(*), COUNT(*) FILTER (WHERE {is_blank_sql(col, dtype)}),
                   ROUND(COUNT(*) FILTER (WHERE {is_blank_sql(col, dtype)}) / COUNT(*), 10)
            FROM loans GROUP BY 2"""
        for col, dtype in orig_cols
    )
    check_matches_recompute(
        con,
        checks,
        "missing_by_vintage_matches_recompute",
        "SELECT field, year, loans, blank, ROUND(blank_share, 10) FROM missing_by_vintage",
        vintage_sql,
    )

    if qualifying_cols:
        # Bad rate when blank divided by bad rate when filled, mature loans only
        rate_sql = " UNION ALL ".join(
            f"""SELECT '{col}', COUNT(*) FILTER (WHERE {is_blank_sql(col, dtype)}),
                       ROUND((COUNT(*) FILTER (WHERE {is_blank_sql(col, dtype)} AND p.outcome = 'bad')
                              / NULLIF(COUNT(*) FILTER (WHERE {is_blank_sql(col, dtype)}), 0))
                             / NULLIF(COUNT(*) FILTER (WHERE NOT {is_blank_sql(col, dtype)} AND p.outcome = 'bad')
                                      / NULLIF(COUNT(*) FILTER (WHERE NOT {is_blank_sql(col, dtype)}), 0), 0), 10)
                FROM loans l JOIN provisional_outcome p USING (loan_id)
                WHERE p.outcome IN ('bad', 'good')"""
            for col, dtype in qualifying_cols
        )
        check_matches_recompute(
            con,
            checks,
            "blank_vs_filled_matches_recompute",
            "SELECT field, count, ROUND(share, 10) FROM data_quality_checks "
            "WHERE \"check\" = 'blank_vs_filled_bad_rate'",
            rate_sql,
        )

    # Allowed values were counted twice: whole table before the scan, then quarter by quarter
    recount_diffs = [
        key
        for key in ("bad_zbc", "bad_mod_flag", "bad_dpd_null", "bad_dpd_range")
        if lm_totals[key] != lm_totals[f"recomp_{key}"]
    ]
    checks.add(
        "allowed_values_recount_matches",
        not recount_diffs,
        f"differences={recount_diffs or 'none'}",
    )


def write_data_quality_checks_table(con, check_rows: list[tuple]) -> None:
    # Create or replace data_quality_checks in DuckDB and insert all check rows
    # Store one structured row per check/field inside the open transaction
    con.execute(
        """
        CREATE OR REPLACE TABLE data_quality_checks (
            "check" VARCHAR,
            field VARCHAR,
            scope VARCHAR,
            count BIGINT,
            share DOUBLE,
            threshold VARCHAR,
            result VARCHAR,
            note VARCHAR
        )
        """
    )
    con.executemany(
        "INSERT INTO data_quality_checks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        check_rows,
    )


def export_csvs(con, output_dir: Path) -> tuple[Path, Path]:
    # Export data_quality_checks.csv and missing_by_vintage.csv from committed tables
    # Write UTF-8 CSV files with headers into the sample or full outputs folder
    output_dir.mkdir(parents=True, exist_ok=True)
    checks_csv = output_dir / "data_quality_checks.csv"
    vintage_csv = output_dir / "missing_by_vintage.csv"

    for table_name, order_sql, path in [
        ("data_quality_checks", "", checks_csv),
        ("missing_by_vintage", "ORDER BY field, year", vintage_csv),
    ]:
        cursor = con.execute(f"SELECT * FROM {table_name} {order_sql}")
        headers = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)

    return checks_csv, vintage_csv


def build_missing_heatmap(con, sample: bool, output_dir: Path) -> Path:
    # Build missing_by_vintage.png heatmap across every origination field and acquisition year
    # Sort fields by peak blank share descending, add direct cell labels, and save at 300 dpi
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "missing_by_vintage.png"

    rows = con.execute(
        """
        WITH field_stats AS (
            SELECT
                field,
                MAX(blank_share) AS peak_share,
                SUM(blank) * 1.0 / NULLIF(SUM(loans), 0) AS overall_share
            FROM missing_by_vintage
            GROUP BY field
        )
        SELECT
            m.field,
            m.year,
            m.blank_share * 100.0 AS blank_pct,
            s.peak_share * 100.0 AS peak_pct,
            s.overall_share * 100.0 AS overall_pct
        FROM missing_by_vintage m
        JOIN field_stats s ON m.field = s.field
        ORDER BY
            CASE WHEN s.peak_share > 0 THEN 0 ELSE 1 END,
            s.overall_share DESC,
            s.peak_share DESC,
            m.field,
            m.year
        """
    ).fetchall()

    fields: list[str] = []
    seen_fields: set[str] = set()
    years_set: set[int] = set()
    grid_map: dict[tuple[str, int], float] = {}
    field_meta: dict[str, tuple[float, float]] = {}

    for field, year, blank_pct, peak_pct, overall_pct in rows:
        if field not in seen_fields:
            seen_fields.add(field)
            fields.append(field)
            field_meta[field] = (float(peak_pct), float(overall_pct))
        years_set.add(int(year))
        grid_map[(field, int(year))] = float(blank_pct)

    years = sorted(years_set)
    matrix = np.array(
        [[grid_map[(f, yr)] for yr in years] for f in fields],
        dtype=float,
    )

    warn_count = sum(1 for f in fields if field_meta[f][0] > MISSING_WARN_SHARE * 100.0)
    complete_count = sum(1 for f in fields if field_meta[f][0] == 0.0)

    fig, ax = plt.subplots(figsize=(16.0, 10.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "missing_amber_red",
        ["#ffffff", "#fef0d9", "#fdcc8a", "#fc8d59", "#e34a33", "#b30000"],
    )
    ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0.0, vmax=100.0)

    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(yr) for yr in years], fontsize=8.0, rotation=45, ha="left")
    ax.xaxis.tick_top()

    ax.set_yticks(range(len(fields)))
    ax.set_yticklabels(fields, fontsize=8.5, color="#1a1a1a")

    # Separate fields with missingness from always-complete fields for fast analyst scanning
    # Draw a subtle horizontal rule above the first 100%-complete field when both groups exist
    first_complete_idx = next(
        (idx for idx, f in enumerate(fields) if field_meta[f][0] == 0.0), None
    )
    if first_complete_idx is not None and 0 < first_complete_idx < len(fields):
        ax.axhline(first_complete_idx - 0.5, color="#666666", linewidth=1.0, linestyle="--")

    # Label non-zero cells directly inside the grid and add right-margin peak summaries
    # Leave 0.0% cells unmarked to avoid clutter while preserving every non-zero percentage
    for i, field in enumerate(fields):
        for j in range(len(years)):
            val = matrix[i, j]
            if val <= 0.0:
                continue
            label = "<1" if val < 0.5 else f"{val:.0f}"
            text_color = "#ffffff" if val >= 52.0 else "#1a1a1a"
            ax.text(j, i, label, ha="center", va="center", fontsize=6.6, color=text_color)

        peak_pct, overall_pct = field_meta[field]
        if peak_pct > MISSING_WARN_SHARE * 100.0:
            summary_txt = f"peak {peak_pct:.0f}% (all {overall_pct:.1f}%)"
            txt_color = "#990000"
            weight = "bold"
        elif peak_pct > 0.0:
            summary_txt = f"peak {peak_pct:.1f}%"
            txt_color = "#555555"
            weight = "normal"
        else:
            summary_txt = "0%"
            txt_color = "#777777"
            weight = "normal"
        ax.text(
            len(years) - 0.35,
            i,
            summary_txt,
            ha="left",
            va="center",
            fontsize=7.5,
            color=txt_color,
            fontweight=weight,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)

    mode_label = "sample" if sample else "full"
    fig.suptitle(
        f"{warn_count} of {len(fields)} origination fields exceed 5% blank in at least one vintage; {complete_count} fields are 100% complete",
        fontsize=11.5,
        fontweight="bold",
        x=0.04,
        y=0.975,
        ha="left",
        color="#1a1a1a",
    )
    fig.text(
        0.04,
        0.948,
        f"Blank share (%) by acquisition year ({years[0]}-{years[-1]}) for all {len(fields)} origination fields in loans ({mode_label} database; blank cells = 0%)",
        fontsize=9.0,
        ha="left",
        color="#555555",
    )

    fig.subplots_adjust(left=0.19, right=0.87, top=0.86, bottom=0.03)
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    return png_path


def print_summary(
    sample: bool,
    quarters: list[str],
    total_loans: int,
    lm_totals: dict,
    missing_rows_count: int,
) -> None:
    # Print concise database mode, row counts, and control totals before check lines
    # Avoid raw table dumps while surfacing loans, loan_months, and vintage table size
    mode = "sample" if sample else "full"
    print(f"Database: {mode}")
    print(
        f"Control totals: quarters={len(quarters)}, loans={total_loans:,}, "
        f"loan_months={lm_totals['rows']:,}, "
        f"missing_by_vintage_rows={missing_rows_count:,}"
    )


def main() -> None:
    # Run data quality checks across loans and loan_months, write tables, and export outputs
    # Wrap all reads, table writes, checks, and run_log inside one commit-on-pass transaction
    args = parse_args()
    config = settings()
    cutoff_date = data_cut_date(config)
    checks = Checks()

    stage_dir = Path(__file__).resolve().parents[1]
    mode_folder = "sample" if args.sample else "full"
    output_dir = stage_dir / "outputs" / mode_folder

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            pre_scan = pre_scan_whole_tables(con, cutoff_date)
            quarters = pre_scan["quarters"]
            orig_cols = get_origination_columns(con)
            missing_by_field_year, field_totals, cat_counts, loans_meta = (
                collect_loans_profile(con, quarters, orig_cols)
            )
            total_loans = loans_meta["total_loans"]
            years = loans_meta["years"]

            missing_records = write_missing_by_vintage(
                con, orig_cols, years, missing_by_field_year
            )

            qualifying_cols = [
                (col, dtype)
                for col, dtype in orig_cols
                if total_loans > 0
                and (field_totals[col]["blank"] / total_loans) >= BLANK_SCREEN_MIN_SHARE
            ]
            blank_vs_filled = collect_blank_vs_filled(con, quarters, qualifying_cols)

            loans_dup_info = check_loans_duplicates(con, pre_scan)
            lm_totals = scan_loan_months_quality(
                con, pre_scan, cutoff_date, loans_meta["loans_per_quarter"]
            )

            print_summary(
                args.sample,
                quarters,
                total_loans,
                lm_totals,
                len(missing_records),
            )
            check_rows = evaluate_checks(
                con,
                orig_cols,
                years,
                missing_by_field_year,
                field_totals,
                blank_vs_filled,
                loans_dup_info,
                pre_scan,
                lm_totals,
                cat_counts,
                total_loans,
                checks,
            )
            write_data_quality_checks_table(con, check_rows)
            check_stored_results_against_recompute(
                con, orig_cols, qualifying_cols, lm_totals, checks
            )

            checks.finish()
            record_run(con, "1.06", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted table writes whenever a check fails or an exception occurs
            # Leave the database unchanged so failed validations never persist partial tables
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)

        checks_csv, vintage_csv = export_csvs(con, output_dir)
        png_path = build_missing_heatmap(con, args.sample, output_dir)
        print(f"Wrote {checks_csv.relative_to(REPO_ROOT)}")
        print(f"Wrote {vintage_csv.relative_to(REPO_ROOT)}")
        print(f"Wrote {png_path.relative_to(REPO_ROOT)}")
    finally:
        # Close the DuckDB connection so file locks always release cleanly
        # Run close inside finally regardless of success or error
        con.close()


if __name__ == "__main__":
    main()
