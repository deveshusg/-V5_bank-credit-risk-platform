import argparse
import csv
from datetime import date
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# Add the repository root to the import path when running this script directly
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, connect, record_run, settings

EXPECTED_QUARTERS = 104
# DuckDB APPROX_COUNT_DISTINCT (HyperLogLog) error room for the full-run distinct bound check
APPROX_DISTINCT_TOLERANCE = 0.1
EXPECTED_GLOSSARY_POSITIONS = 118
IN_FILES_MAX_POSITION = 113

ALLOWED_GROUPS = (
    "key",
    "origination",
    "monthly performance",
    "loss and disposition",
    "forbearance and modification",
    "administrative",
)

ALLOWED_NOT_LOADED_REASONS = {
    "identifier",
    "administrative",
    "empty",
    "duplicate of another field",
}

LOAN_MONTH_GROUPS = {
    "acquisition_quarter": "key",
    "loan_id": "key",
    "reporting_period": "key",
    "servicer_name": "administrative",
    "servicer_activity": "administrative",
    "current_rate": "monthly performance",
    "current_upb": "monthly performance",
    "loan_age": "monthly performance",
    "months_to_legal_maturity": "monthly performance",
    "months_to_maturity": "monthly performance",
    "maturity_date": "monthly performance",
    "months_to_amortization": "monthly performance",
    "delinquency_status": "monthly performance",
    "delinquency_months": "monthly performance",
    "is_dpd_unknown": "monthly performance",
    "payment_history": "monthly performance",
    "total_principal": "monthly performance",
    "modification_flag": "forbearance and modification",
    "mod_non_interest_upb": "forbearance and modification",
    "principal_forgiveness": "forbearance and modification",
    "borrower_assistance_plan": "forbearance and modification",
    "alt_delinquency_resolution": "forbearance and modification",
    "alt_delinquency_resolution_count": "forbearance and modification",
    "total_deferral_amount": "forbearance and modification",
    "payment_deferral_mod_event": "forbearance and modification",
    "zero_balance_code": "loss and disposition",
    "exit_reason": "loss and disposition",
    "zero_balance_date": "loss and disposition",
    "upb_at_removal": "loss and disposition",
    "last_paid_date": "loss and disposition",
    "foreclosure_date": "loss and disposition",
    "disposition_date": "loss and disposition",
    "foreclosure_costs": "loss and disposition",
    "preservation_repair_costs": "loss and disposition",
    "asset_recovery_costs": "loss and disposition",
    "misc_holding_expenses": "loss and disposition",
    "holding_taxes": "loss and disposition",
    "net_sales_proceeds": "loss and disposition",
    "credit_enhancement_proceeds": "loss and disposition",
    "repurchase_make_whole_proceeds": "loss and disposition",
    "other_foreclosure_proceeds": "loss and disposition",
    "foreclosure_writeoff": "loss and disposition",
    "repurchase_make_whole_flag": "loss and disposition",
}


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database execution
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Build data dictionary, verify table grain, and plot monthly fill rates by decade."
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


def describe_table(con, table_name: str) -> list[tuple[str, str]]:
    # Retrieve ordered column names and SQL types for a table or view
    # Run DESCRIBE on the target object and keep only column name and type
    rows = con.execute(f'DESCRIBE "{table_name}"').fetchall()
    return [(row[0], row[1]) for row in rows]


def format_bound(value) -> str | None:
    # Format native SQL min or max values consistently as plain strings
    # Handle None, booleans, dates, and numeric or text values without altering precision
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def update_bounds(acc: dict, col: str, q_min, q_max) -> None:
    # Merge one quarter's native min and max values into the running global bounds
    # Compare using native Python ordering so integers, dates, and decimals sort accurately
    if q_min is not None:
        if acc[col]["min"] is None or q_min < acc[col]["min"]:
            acc[col]["min"] = q_min
    if q_max is not None:
        if acc[col]["max"] is None or q_max > acc[col]["max"]:
            acc[col]["max"] = q_max


def assign_group(table_name: str, field_name: str) -> str:
    # Map each column of loans and loan_months to its plain analyst field group
    # Return key for identifiers and partition keys, origination for loans, or lookup for monthly
    if table_name == "loans":
        if field_name in ("loan_id", "acquisition_quarter"):
            return "key"
        return "origination"
    return LOAN_MONTH_GROUPS[field_name]


def v4_catalogue(con) -> str:
    # Layout positions come from the moved V4 catalogue; step 1.12b keeps it as feature_catalogue_v4
    # Before step 1.12b has run, the V4 version still sits under its own name feature_catalogue
    found = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'feature_catalogue_v4'"
    ).fetchone()[0]
    return "feature_catalogue_v4" if found else "feature_catalogue"


def load_metadata(con) -> tuple[dict, dict]:
    # Load layout positions from feature_catalogue and restatement totals from origination_restatements
    # Normalize legacy source_object names to loans and loan_months and sum restatements per field
    layout_map: dict[tuple[str, str], int | None] = {}
    for field_name, source_object, layout_position in con.execute(
        f"SELECT field_name, source_object, layout_position FROM {v4_catalogue(con)}"
    ).fetchall():
        table_name = "loans" if source_object == "loans_table" else "loan_months"
        layout_map[(table_name, field_name)] = layout_position

    restatements = {
        col_name: int(total_restated)
        for col_name, total_restated in con.execute(
            "SELECT column_name, SUM(loans_restated) FROM origination_restatements GROUP BY column_name"
        ).fetchall()
    }
    return layout_map, restatements


def validate_partition_and_keys(con) -> dict:
    # Verify partition coverage, whole-table loan grain, and key integrity before scanning
    # Count blank quarters, null keys, whole-table distinct loans, and cross-quarter loan_ids
    loans_row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (WHERE loan_id IS NULL),
            COUNT(*) FILTER (WHERE NULLIF(TRIM(acquisition_quarter), '') IS NULL)
        FROM loans
        """
    ).fetchone()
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
    lm_row = con.execute(
        """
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
            COUNT(*) FILTER (WHERE m.reporting_period IS NULL)
        FROM loan_months m
        LEFT JOIN loan_quarters lq
          ON m.acquisition_quarter = lq.acquisition_quarter
        """
    ).fetchone()
    # Count loan_ids appearing in loan_months under more than one acquisition_quarter
    # Compare min and max quarter per loan_id so no nested per-group hash sets are allocated
    cross_quarter_loan_ids = con.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT loan_id
            FROM loan_months
            GROUP BY loan_id
            HAVING MIN(COALESCE(acquisition_quarter, '')) <> MAX(COALESCE(acquisition_quarter, ''))
        )
        """
    ).fetchone()[0]
    return {
        "quarters": quarters,
        "loans_total_rows": int(loans_row[0]),
        "loans_distinct_loan_id": int(loans_row[1]),
        "loans_null_loan_id": int(loans_row[2]),
        "loans_blank_quarter": int(loans_row[3]),
        "lm_total_rows": int(lm_row[0]),
        "lm_blank_quarter": int(lm_row[1]),
        "lm_orphan_quarter": int(lm_row[2]),
        "lm_null_loan_id": int(lm_row[3]),
        "lm_null_rp": int(lm_row[4]),
        "lm_cross_quarter_loan_ids": int(cross_quarter_loan_ids),
    }


def collect_loans_stats(
    con,
    quarters: list[str],
    loans_cols: list[tuple[str, str]],
    loans_distinct_loan_id: int,
) -> tuple[dict, dict]:
    # Collect column fill rates, native bounds, distinct counts, and grain metrics for loans
    # Aggregate non-key distincts across quarters and assign whole-table distinct loan_id count
    col_names = [col for col, _ in loans_cols]
    other_cols = [col for col in col_names if col != "loan_id"]
    acc = {
        col: {"rows": 0, "filled": 0, "min": None, "max": None, "distinct": 0}
        for col in col_names
    }
    distinct_sets: dict[str, set] = {col: set() for col in other_cols}
    per_quarter_exprs = ", ".join(
        f'COUNT("{c}"), MIN("{c}"), MAX("{c}")' for c in col_names
    )
    distinct_list_exprs = ", ".join(
        f'LIST(DISTINCT "{c}") FILTER (WHERE "{c}" IS NOT NULL)' for c in other_cols
    )

    total_loans = 0
    null_loan_ids = 0
    quarters_with_duplicates = 0

    for quarter in quarters:
        row = con.execute(
            f"""
            SELECT
                COUNT(*),
                COUNT(DISTINCT loan_id),
                COUNT(*) FILTER (WHERE loan_id IS NULL),
                {per_quarter_exprs},
                {distinct_list_exprs}
            FROM loans
            WHERE acquisition_quarter = ?
            """,
            [quarter],
        ).fetchone()
        q_rows = int(row[0])
        q_distinct_ids = int(row[1])
        total_loans += q_rows
        null_loan_ids += int(row[2])
        if q_rows != q_distinct_ids:
            quarters_with_duplicates += 1

        offset = 3
        for idx, col in enumerate(col_names):
            q_filled, q_min, q_max = row[offset + idx * 3 : offset + idx * 3 + 3]
            acc[col]["rows"] += q_rows
            acc[col]["filled"] += int(q_filled)
            update_bounds(acc, col, q_min, q_max)

        list_offset = offset + len(col_names) * 3
        for idx, col in enumerate(other_cols):
            val_list = row[list_offset + idx]
            if val_list:
                distinct_sets[col].update(val_list)

    # Set loan_id distinct count from the whole-table query rather than summing per quarter
    # Compute exact distinct counts for all other loans columns from the union of quarter sets
    acc["loan_id"]["distinct"] = loans_distinct_loan_id
    for col in other_cols:
        acc[col]["distinct"] = len(distinct_sets[col])

    grain = {
        "total_loans": total_loans,
        "distinct_loan_ids": loans_distinct_loan_id,
        "null_loan_ids": null_loan_ids,
        "quarters_with_duplicates": quarters_with_duplicates,
    }
    return acc, grain


def collect_loan_months_stats(
    con,
    quarters: list[str],
    lm_cols: list[tuple[str, str]],
    cutoff_date: date,
    sample: bool,
) -> tuple[dict, dict]:
    # Collect column fill rates by overall and decade, bounds, distinct counts, and grain metrics
    # Scan loan_months one acquisition quarter at a time up to data_cut_month and combine per-quarter results
    col_names = [col for col, _ in lm_cols]
    other_cols = [
        col for col in col_names if col not in ("loan_id", "acquisition_quarter")
    ]
    acc = {
        col: {
            "rows": 0,
            "filled": 0,
            "min": None,
            "max": None,
            "distinct": 0,
            "filled_2000s": 0,
            "filled_2010s": 0,
            "filled_2020s": 0,
        }
        for col in col_names
    }
    decade_rows = {"2000s": 0, "2010s": 0, "2020s": 0}
    sample_distinct_sets: dict[str, set] = (
        {col: set() for col in other_cols} if sample else {}
    )

    # Check grain, cutoff counts, and composite key uniqueness for one quarter at a time
    # Use a single quarter filter so cutoff and null checks run cleanly per partition
    grain_query = """
        SELECT
            COUNT(*) FILTER (WHERE DATE_TRUNC('month', reporting_period) > ?) AS after_cut,
            COUNT(*) FILTER (WHERE loan_id IS NULL) AS null_loan_id,
            COUNT(*) FILTER (WHERE reporting_period IS NULL) AS null_rp,
            COUNT(*) FILTER (WHERE DATE_TRUNC('month', reporting_period) <= ?) AS q_rows,
            COUNT(DISTINCT (loan_id, reporting_period)) FILTER (
                WHERE DATE_TRUNC('month', reporting_period) <= ?
            ) AS q_distinct_keys,
            COUNT(DISTINCT loan_id) FILTER (
                WHERE DATE_TRUNC('month', reporting_period) <= ?
            ) AS q_distinct_loan_id,
            COUNT(DISTINCT acquisition_quarter) FILTER (
                WHERE DATE_TRUNC('month', reporting_period) <= ?
            ) AS q_distinct_quarter
        FROM loan_months
        WHERE acquisition_quarter = ?
    """

    # Aggregate column fill counts and bounds by decade for one quarter up to data_cut_month
    # Grouping by decade avoids repeating 129 FILTER clauses per quarter
    col_stat_exprs = ", ".join(
        f'COUNT("{c}"), MIN("{c}"), MAX("{c}")' for c in col_names
    )
    decade_query = f"""
        SELECT
            CASE
                WHEN EXTRACT(YEAR FROM reporting_period) BETWEEN 2000 AND 2009 THEN '2000s'
                WHEN EXTRACT(YEAR FROM reporting_period) BETWEEN 2010 AND 2019 THEN '2010s'
                WHEN EXTRACT(YEAR FROM reporting_period) BETWEEN 2020 AND 2029 THEN '2020s'
                ELSE 'other'
            END AS decade,
            COUNT(*),
            {col_stat_exprs}
        FROM loan_months
        WHERE acquisition_quarter = ?
          AND DATE_TRUNC('month', reporting_period) <= ?
        GROUP BY decade
    """

    # Sample: exact distinct sets per quarter. Full: one whole-table approximate count after the loop,
    # because a per-quarter maximum undercounts values that differ across quarters.
    dist_exprs = ", ".join(
        f'LIST(DISTINCT "{c}") FILTER (WHERE "{c}" IS NOT NULL)'
        for c in other_cols
    )
    distinct_query = f"""
        SELECT {dist_exprs}
        FROM loan_months
        WHERE acquisition_quarter = ?
          AND DATE_TRUNC('month', reporting_period) <= ?
    """

    total_rows = 0
    total_after_cut = 0
    total_null_loan_id = 0
    total_null_rp = 0
    quarters_with_duplicates = 0
    quarters_with_rows = 0

    for quarter in quarters:
        g_row = con.execute(
            grain_query,
            [cutoff_date, cutoff_date, cutoff_date, cutoff_date, cutoff_date, quarter],
        ).fetchone()
        after_cut = int(g_row[0])
        null_loan_id = int(g_row[1])
        null_rp = int(g_row[2])
        q_rows = int(g_row[3])
        q_distinct_keys = int(g_row[4])
        q_distinct_loan_id = int(g_row[5])
        q_distinct_quarter = int(g_row[6])

        total_after_cut += after_cut
        total_null_loan_id += null_loan_id
        total_null_rp += null_rp
        total_rows += q_rows
        if q_rows > 0:
            quarters_with_rows += 1
        if q_rows != q_distinct_keys:
            quarters_with_duplicates += 1

        # Combine disjoint loan_id and acquisition_quarter distinct counts across quarters
        # Every loan belongs to one acquisition quarter so summing per-quarter counts is exact
        acc["loan_id"]["distinct"] += q_distinct_loan_id
        acc["acquisition_quarter"]["distinct"] += q_distinct_quarter

        for d_row in con.execute(decade_query, [quarter, cutoff_date]).fetchall():
            decade_label = d_row[0]
            d_rows = int(d_row[1])
            if decade_label in decade_rows:
                decade_rows[decade_label] += d_rows
            offset = 2
            for idx, col in enumerate(col_names):
                d_filled, d_min, d_max = d_row[offset + idx * 3 : offset + idx * 3 + 3]
                acc[col]["rows"] += d_rows
                acc[col]["filled"] += int(d_filled)
                if decade_label in ("2000s", "2010s", "2020s"):
                    acc[col][f"filled_{decade_label}"] += int(d_filled)
                update_bounds(acc, col, d_min, d_max)

        if sample and q_rows > 0:
            dist_row = con.execute(distinct_query, [quarter, cutoff_date]).fetchone()
            for col, val in zip(other_cols, dist_row):
                if val:
                    sample_distinct_sets[col].update(val)

    if sample:
        for col, vals in sample_distinct_sets.items():
            acc[col]["distinct"] = len(vals)
    else:
        approx_exprs = ", ".join(f'APPROX_COUNT_DISTINCT("{c}")' for c in other_cols)
        approx_row = con.execute(
            f"""
            SELECT {approx_exprs}
            FROM loan_months
            WHERE DATE_TRUNC('month', reporting_period) <= ?
            """,
            [cutoff_date],
        ).fetchone()
        for col, val in zip(other_cols, approx_row):
            acc[col]["distinct"] = int(val)

    grain = {
        "total_rows": total_rows,
        "after_cut": total_after_cut,
        "null_loan_id": total_null_loan_id,
        "null_rp": total_null_rp,
        "quarters_with_duplicates": quarters_with_duplicates,
        "quarters_with_rows": quarters_with_rows,
        "decade_rows": decade_rows,
    }
    return acc, grain


def build_dictionary_rows(
    loans_cols: list[tuple[str, str]],
    lm_cols: list[tuple[str, str]],
    loans_acc: dict,
    lm_acc: dict,
    decade_rows: dict[str, int],
    layout_map: dict,
    restatements: dict[str, int],
) -> list[tuple]:
    # Combine loans and loan_months column statistics into ordered rows for data_dictionary
    # Compute fill rates and attach layout positions, analyst groups, and origination restatements
    records = []
    for field_name, data_type in loans_cols:
        stats = loans_acc[field_name]
        rows_cnt = stats["rows"]
        filled_cnt = stats["filled"]
        fill_rate = filled_cnt / rows_cnt if rows_cnt > 0 else 0.0
        group_name = assign_group("loans", field_name)
        restated = (
            None
            if group_name == "key"
            else restatements.get(field_name, 0)
        )
        records.append(
            (
                field_name,
                "loans",
                data_type,
                layout_map.get(("loans", field_name)),
                group_name,
                rows_cnt,
                filled_cnt,
                fill_rate,
                stats["distinct"],
                format_bound(stats["min"]),
                format_bound(stats["max"]),
                restated,
                None,
                None,
                None,
            )
        )

    for field_name, data_type in lm_cols:
        stats = lm_acc[field_name]
        rows_cnt = stats["rows"]
        filled_cnt = stats["filled"]
        fill_rate = filled_cnt / rows_cnt if rows_cnt > 0 else 0.0
        fr_2000s = (
            stats["filled_2000s"] / decade_rows["2000s"]
            if decade_rows["2000s"] > 0
            else None
        )
        fr_2010s = (
            stats["filled_2010s"] / decade_rows["2010s"]
            if decade_rows["2010s"] > 0
            else None
        )
        fr_2020s = (
            stats["filled_2020s"] / decade_rows["2020s"]
            if decade_rows["2020s"] > 0
            else None
        )
        records.append(
            (
                field_name,
                "loan_months",
                data_type,
                layout_map.get(("loan_months", field_name)),
                assign_group("loan_months", field_name),
                rows_cnt,
                filled_cnt,
                fill_rate,
                stats["distinct"],
                format_bound(stats["min"]),
                format_bound(stats["max"]),
                None,
                fr_2000s,
                fr_2010s,
                fr_2020s,
            )
        )
    return records


def write_data_dictionary_table(con, records: list[tuple]) -> None:
    # Create or replace the data_dictionary table and insert all column profile rows
    # Quote reserved SQL column names table and group and populate in one batch inside the transaction
    con.execute(
        """
        CREATE OR REPLACE TABLE data_dictionary (
            field VARCHAR,
            "table" VARCHAR,
            data_type VARCHAR,
            layout_position INTEGER,
            "group" VARCHAR,
            rows BIGINT,
            filled BIGINT,
            fill_rate DOUBLE,
            distinct_values BIGINT,
            min VARCHAR,
            max VARCHAR,
            loans_restated_full_population BIGINT,
            fill_rate_2000s DOUBLE,
            fill_rate_2010s DOUBLE,
            fill_rate_2020s DOUBLE
        )
        """
    )
    con.executemany(
        """
        INSERT INTO data_dictionary (
            field, "table", data_type, layout_position, "group",
            rows, filled, fill_rate, distinct_values, min, max,
            loans_restated_full_population, fill_rate_2000s, fill_rate_2010s, fill_rate_2020s
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        records,
    )


def verify_layout_csv(con, layout_path: Path) -> tuple[bool, str]:
    # Check that fannie_mae_layout.csv accounts for all 118 positions and every 1-113 status
    # Cross-check loaded_as against feature_catalogue and require valid reason groups when unloaded
    if not layout_path.exists():
        return False, f"missing layout file {layout_path}"

    with open(layout_path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    positions = [int(r["position"]) for r in rows]
    expected_positions = list(range(1, EXPECTED_GLOSSARY_POSITIONS + 1))
    if sorted(positions) != expected_positions or len(positions) != EXPECTED_GLOSSARY_POSITIONS:
        return False, f"positions count={len(positions)}, expected 1..{EXPECTED_GLOSSARY_POSITIONS}"

    fc_rows = con.execute(
        f"""
        SELECT layout_position, source_object, field_name
        FROM {v4_catalogue(con)}
        WHERE layout_position IS NOT NULL
        """
    ).fetchall()
    expected_loaded: dict[int, list[str]] = {}
    for pos, sobj, fname in fc_rows:
        tbl = "loans" if sobj == "loans_table" else "loan_months"
        expected_loaded.setdefault(int(pos), []).append(f"{tbl}.{fname}")

    bad_in_files = 0
    loaded_mismatches = 0
    bad_reasons = 0
    loaded_count = 0
    unloaded_1_113 = 0

    for r in rows:
        pos = int(r["position"])
        in_files = (r["in_files"] or "").strip()
        loaded_as = (r["loaded_as"] or "").strip()
        reason = (r.get("not_loaded_reason") or "").strip()

        if pos <= IN_FILES_MAX_POSITION and in_files != "yes":
            bad_in_files += 1
        if pos > IN_FILES_MAX_POSITION and in_files != "no":
            bad_in_files += 1

        if pos in expected_loaded:
            loaded_count += 1
            expected_str = ", ".join(sorted(expected_loaded[pos], reverse=True))
            if loaded_as != expected_str or reason != "":
                loaded_mismatches += 1
        elif pos <= IN_FILES_MAX_POSITION:
            unloaded_1_113 += 1
            if loaded_as != "" or reason not in ALLOWED_NOT_LOADED_REASONS:
                bad_reasons += 1
        else:
            if loaded_as != "" or reason != "":
                bad_reasons += 1

    ok = (
        bad_in_files == 0
        and loaded_mismatches == 0
        and bad_reasons == 0
        and loaded_count == len(expected_loaded)
    )
    detail = (
        f"positions={len(rows)}, loaded_positions={loaded_count}, "
        f"not_loaded_1_113={unloaded_1_113}, added_2026={len(rows) - IN_FILES_MAX_POSITION}, "
        f"mismatches={bad_in_files + loaded_mismatches + bad_reasons}"
    )
    return ok, detail


def rates_match(stored: float | None, expected: float | None) -> bool:
    # Compare stored and recomputed fill rates while preserving None for empty decades
    # Require matching nullness and double-precision equality within 1e-12 tolerance
    if expected is None:
        return stored is None
    if stored is None:
        return False
    return math.isclose(float(stored), float(expected), rel_tol=1e-12, abs_tol=1e-12)


def recompute_loans_profiles(
    con, loans_cols: list[tuple[str, str]]
) -> dict[str, dict]:
    # Recompute loans column counts, fill rates, bounds, and distinct counts in whole-table queries
    # Run one aggregate scan for counts and bounds plus small column batches for exact distincts
    col_names = [col for col, _ in loans_cols]
    agg_exprs = ", ".join(f'COUNT("{c}"), MIN("{c}"), MAX("{c}")' for c in col_names)
    agg_row = con.execute(f"SELECT COUNT(*), {agg_exprs} FROM loans").fetchone()
    total_rows = int(agg_row[0])

    profiles: dict[str, dict] = {}
    for idx, (col, data_type) in enumerate(loans_cols):
        filled_cnt, min_val, max_val = agg_row[1 + idx * 3 : 1 + idx * 3 + 3]
        filled_int = int(filled_cnt)
        profiles[col] = {
            "data_type": data_type,
            "rows": total_rows,
            "filled": filled_int,
            "fill_rate": filled_int / total_rows if total_rows > 0 else 0.0,
            "distinct_values": 0,
            "min": format_bound(min_val),
            "max": format_bound(max_val),
        }

    batch_size = 5
    for start in range(0, len(col_names), batch_size):
        batch = col_names[start : start + batch_size]
        dist_exprs = ", ".join(f'COUNT(DISTINCT "{c}")' for c in batch)
        dist_row = con.execute(f"SELECT {dist_exprs} FROM loans").fetchone()
        for col, dist_val in zip(batch, dist_row):
            profiles[col]["distinct_values"] = int(dist_val)

    return profiles


def recompute_loan_months_profiles(
    con,
    lm_cols: list[tuple[str, str]],
    cutoff_date: date,
    sample: bool,
) -> dict[str, dict]:
    # Recompute loan_months counts, bounds, distincts, and decade fill rates directly from source
    # Run a whole-table decade scan up to cutoff_date plus independent distinct-count queries
    col_names = [col for col, _ in lm_cols]
    agg_exprs = ", ".join(f'COUNT("{c}"), MIN("{c}"), MAX("{c}")' for c in col_names)
    decade_rows_db = con.execute(
        f"""
        SELECT
            CASE
                WHEN EXTRACT(YEAR FROM reporting_period) BETWEEN 2000 AND 2009 THEN '2000s'
                WHEN EXTRACT(YEAR FROM reporting_period) BETWEEN 2010 AND 2019 THEN '2010s'
                WHEN EXTRACT(YEAR FROM reporting_period) BETWEEN 2020 AND 2029 THEN '2020s'
                ELSE 'other'
            END AS decade,
            COUNT(*),
            {agg_exprs}
        FROM loan_months
        WHERE DATE_TRUNC('month', reporting_period) <= ?
        GROUP BY decade
        """,
        [cutoff_date],
    ).fetchall()

    acc = {
        col: {
            "rows": 0,
            "filled": 0,
            "min": None,
            "max": None,
            "distinct": 0,
            "filled_2000s": 0,
            "filled_2010s": 0,
            "filled_2020s": 0,
        }
        for col in col_names
    }
    decade_totals = {"2000s": 0, "2010s": 0, "2020s": 0}
    for d_row in decade_rows_db:
        decade_label = d_row[0]
        d_rows = int(d_row[1])
        if decade_label in decade_totals:
            decade_totals[decade_label] += d_rows
        for idx, col in enumerate(col_names):
            d_filled, d_min, d_max = d_row[2 + idx * 3 : 2 + idx * 3 + 3]
            acc[col]["rows"] += d_rows
            acc[col]["filled"] += int(d_filled)
            if decade_label in ("2000s", "2010s", "2020s"):
                acc[col][f"filled_{decade_label}"] += int(d_filled)
            update_bounds(acc, col, d_min, d_max)

    # Recompute distinct values independently using exact whole-table batches on sample
    # On full use whole-table exact key distincts and grouped per-quarter approximate distincts
    if sample:
        batch_size = 8
        for start in range(0, len(col_names), batch_size):
            batch = col_names[start : start + batch_size]
            dist_exprs = ", ".join(f'COUNT(DISTINCT "{c}")' for c in batch)
            dist_row = con.execute(
                f"""
                SELECT {dist_exprs}
                FROM loan_months
                WHERE DATE_TRUNC('month', reporting_period) <= ?
                """,
                [cutoff_date],
            ).fetchone()
            for col, dist_val in zip(batch, dist_row):
                acc[col]["distinct"] = int(dist_val)
    else:
        key_row = con.execute(
            """
            SELECT COUNT(DISTINCT loan_id), COUNT(DISTINCT acquisition_quarter)
            FROM loan_months
            WHERE DATE_TRUNC('month', reporting_period) <= ?
            """,
            [cutoff_date],
        ).fetchone()
        acc["loan_id"]["distinct"] = int(key_row[0])
        acc["acquisition_quarter"]["distinct"] = int(key_row[1])

        other_cols = [
            col for col in col_names if col not in ("loan_id", "acquisition_quarter")
        ]
        approx_exprs = ", ".join(
            f'APPROX_COUNT_DISTINCT("{c}")' for c in other_cols
        )
        # Independent bound for the stored whole-table estimate: it must lie between the largest
        # per-quarter estimate and the sum of per-quarter estimates (with HLL error room)
        bounds = {col: [0, 0] for col in other_cols}
        for q_row in con.execute(
            f"""
            SELECT acquisition_quarter, {approx_exprs}
            FROM loan_months
            WHERE DATE_TRUNC('month', reporting_period) <= ?
            GROUP BY acquisition_quarter
            """,
            [cutoff_date],
        ).fetchall():
            for col, val in zip(other_cols, q_row[1:]):
                bounds[col][0] = max(bounds[col][0], int(val))
                bounds[col][1] += int(val)
        for col in other_cols:
            acc[col]["distinct"] = (
                math.floor(bounds[col][0] * (1 - APPROX_DISTINCT_TOLERANCE)),
                math.ceil(bounds[col][1] * (1 + APPROX_DISTINCT_TOLERANCE)),
            )

    profiles: dict[str, dict] = {}
    for col, data_type in lm_cols:
        stats = acc[col]
        rows_cnt = stats["rows"]
        filled_cnt = stats["filled"]
        profiles[col] = {
            "data_type": data_type,
            "rows": rows_cnt,
            "filled": filled_cnt,
            "fill_rate": filled_cnt / rows_cnt if rows_cnt > 0 else 0.0,
            "distinct_values": stats["distinct"],
            "min": format_bound(stats["min"]),
            "max": format_bound(stats["max"]),
            "fill_rate_2000s": (
                stats["filled_2000s"] / decade_totals["2000s"]
                if decade_totals["2000s"] > 0
                else None
            ),
            "fill_rate_2010s": (
                stats["filled_2010s"] / decade_totals["2010s"]
                if decade_totals["2010s"] > 0
                else None
            ),
            "fill_rate_2020s": (
                stats["filled_2020s"] / decade_totals["2020s"]
                if decade_totals["2020s"] > 0
                else None
            ),
        }
    return profiles


def verify_profiles_from_sources(
    con,
    sample: bool,
    cutoff_date: date,
    loans_cols: list[tuple[str, str]],
    lm_cols: list[tuple[str, str]],
    layout_map: dict,
    restatements: dict[str, int],
) -> tuple[int, int, list[str]]:
    # Compare every stored data_dictionary row against independently recomputed source profiles
    # Return total fields checked, mismatch count, and up to five sample mismatch descriptions
    stored_rows = con.execute(
        """
        SELECT
            "table", field, data_type, layout_position, "group",
            rows, filled, fill_rate, distinct_values, min, max,
            loans_restated_full_population,
            fill_rate_2000s, fill_rate_2010s, fill_rate_2020s
        FROM data_dictionary
        """
    ).fetchall()
    stored_map: dict[tuple[str, str], tuple] = {
        (row[0], row[1]): row[2:] for row in stored_rows
    }

    loans_expected = recompute_loans_profiles(con, loans_cols)
    lm_expected = recompute_loan_months_profiles(con, lm_cols, cutoff_date, sample)

    expected_keys: list[tuple[str, str, dict]] = [
        ("loans", col, loans_expected[col]) for col, _ in loans_cols
    ] + [
        ("loan_months", col, lm_expected[col]) for col, _ in lm_cols
    ]

    mismatches = 0
    examples: list[str] = []

    def record_mismatch(msg: str) -> None:
        # Increment mismatch count and retain up to five concise diagnostic examples
        # Avoid printing long lists while keeping failure reasons traceable
        nonlocal mismatches
        mismatches += 1
        if len(examples) < 5:
            examples.append(msg)

    expected_key_set = {(tbl, col) for tbl, col, _ in expected_keys}
    extra_keys = set(stored_map.keys()) - expected_key_set
    if extra_keys:
        record_mismatch(f"extra_rows={sorted(extra_keys)[:3]}")

    for tbl, col, exp in expected_keys:
        row = stored_map.get((tbl, col))
        if row is None:
            record_mismatch(f"{tbl}.{col}:missing")
            continue
        (
            s_type,
            s_pos,
            s_group,
            s_rows,
            s_filled,
            s_fill_rate,
            s_distinct,
            s_min,
            s_max,
            s_restated,
            s_fr_2000s,
            s_fr_2010s,
            s_fr_2020s,
        ) = row

        exp_group = assign_group(tbl, col)
        exp_pos = layout_map.get((tbl, col))
        exp_restated = (
            restatements.get(col, 0)
            if tbl == "loans" and exp_group == "origination"
            else None
        )
        exp_fr_2000s = exp.get("fill_rate_2000s")
        exp_fr_2010s = exp.get("fill_rate_2010s")
        exp_fr_2020s = exp.get("fill_rate_2020s")

        field_diffs = []
        if s_type != exp["data_type"]:
            field_diffs.append("data_type")
        if s_pos != exp_pos:
            field_diffs.append("layout_position")
        if s_group != exp_group:
            field_diffs.append("group")
        if s_rows != exp["rows"]:
            field_diffs.append("rows")
        if s_filled != exp["filled"]:
            field_diffs.append("filled")
        if not rates_match(s_fill_rate, exp["fill_rate"]):
            field_diffs.append("fill_rate")
        exp_distinct = exp["distinct_values"]
        if isinstance(exp_distinct, tuple):
            if not exp_distinct[0] <= s_distinct <= exp_distinct[1]:
                field_diffs.append("distinct_values")
        elif s_distinct != exp_distinct:
            field_diffs.append("distinct_values")
        if s_min != exp["min"]:
            field_diffs.append("min")
        if s_max != exp["max"]:
            field_diffs.append("max")
        if s_restated != exp_restated:
            field_diffs.append("loans_restated_full_population")
        if not rates_match(s_fr_2000s, exp_fr_2000s):
            field_diffs.append("fill_rate_2000s")
        if not rates_match(s_fr_2010s, exp_fr_2010s):
            field_diffs.append("fill_rate_2010s")
        if not rates_match(s_fr_2020s, exp_fr_2020s):
            field_diffs.append("fill_rate_2020s")

        if field_diffs:
            record_mismatch(f"{tbl}.{col}({','.join(field_diffs)})")

    return len(expected_keys), mismatches, examples


def run_checks(
    con,
    sample: bool,
    cutoff_date: date,
    quarters: list[str],
    pre_scan: dict,
    loans_cols: list[tuple[str, str]],
    lm_cols: list[tuple[str, str]],
    loans_grain: dict,
    lm_grain: dict,
    layout_map: dict,
    restatements: dict[str, int],
    layout_path: Path,
    checks: Checks,
) -> None:
    # Run grain, partition, cutoff, layout, completeness, restatement, and profile checks
    # Record every check via Checks and abort cleanly if any check fails
    checks.add(
        "loans_grain",
        pre_scan["loans_total_rows"] > 0
        and pre_scan["loans_total_rows"] == pre_scan["loans_distinct_loan_id"]
        and loans_grain["total_loans"] == pre_scan["loans_total_rows"]
        and loans_grain["quarters_with_duplicates"] == 0
        and pre_scan["loans_null_loan_id"] == 0
        and pre_scan["loans_blank_quarter"] == 0,
        f"rows={pre_scan['loans_total_rows']:,}, distinct_loan_id={pre_scan['loans_distinct_loan_id']:,}, "
        f"null_loan_id={pre_scan['loans_null_loan_id']}, blank_quarter={pre_scan['loans_blank_quarter']}, "
        f"dup_quarters={loans_grain['quarters_with_duplicates']}",
    )

    checks.add(
        "loan_months_partition_and_keys",
        pre_scan["lm_blank_quarter"] == 0
        and pre_scan["lm_orphan_quarter"] == 0
        and pre_scan["lm_null_loan_id"] == 0
        and pre_scan["lm_null_rp"] == 0
        and pre_scan["lm_cross_quarter_loan_ids"] == 0,
        f"total_rows={pre_scan['lm_total_rows']:,}, "
        f"blank_quarter={pre_scan['lm_blank_quarter']}, "
        f"orphan_quarter={pre_scan['lm_orphan_quarter']}, "
        f"null_loan_id={pre_scan['lm_null_loan_id']}, "
        f"null_reporting_period={pre_scan['lm_null_rp']}, "
        f"cross_quarter_loan_ids={pre_scan['lm_cross_quarter_loan_ids']}",
    )

    checks.add(
        "loan_months_grain",
        len(quarters) == EXPECTED_QUARTERS
        and lm_grain["quarters_with_rows"] == EXPECTED_QUARTERS
        and lm_grain["quarters_with_duplicates"] == 0
        and lm_grain["null_loan_id"] == 0
        and lm_grain["null_rp"] == 0
        and pre_scan["lm_cross_quarter_loan_ids"] == 0
        and lm_grain["total_rows"] + lm_grain["after_cut"] == pre_scan["lm_total_rows"],
        f"quarters={len(quarters)}, quarters_with_rows={lm_grain['quarters_with_rows']}, "
        f"rows={lm_grain['total_rows']:,}, dup_quarters={lm_grain['quarters_with_duplicates']}, "
        f"cross_quarter_loan_ids={pre_scan['lm_cross_quarter_loan_ids']}, "
        f"null_loan_id={lm_grain['null_loan_id']}, null_reporting_period={lm_grain['null_rp']}",
    )

    checks.add(
        "reporting_period_cutoff",
        lm_grain["after_cut"] == 0,
        f"rows_after_cutoff={lm_grain['after_cut']:,}",
    )

    layout_ok, layout_detail = verify_layout_csv(con, layout_path)
    checks.add("layout_coverage_1_to_113", layout_ok, layout_detail)

    dict_rows, distinct_pairs, bad_groups = con.execute(
        f"""
        SELECT
            COUNT(*),
            COUNT(DISTINCT ("table", field)),
            COUNT(*) FILTER (WHERE "group" NOT IN ({', '.join(f"'{g}'" for g in ALLOWED_GROUPS)}))
        FROM data_dictionary
        """
    ).fetchone()
    expected_dict_rows = len(loans_cols) + len(lm_cols)
    checks.add(
        "data_dictionary_completeness",
        dict_rows == expected_dict_rows and distinct_pairs == dict_rows and bad_groups == 0,
        f"rows={dict_rows}, expected={expected_dict_rows} "
        f"(loans={len(loans_cols)} + loan_months={len(lm_cols)}), bad_groups={bad_groups}",
    )

    restatement_mismatches = 0
    for field_name, loans_restated_full in con.execute(
        """
        SELECT field, loans_restated_full_population
        FROM data_dictionary
        WHERE "table" = 'loans' AND "group" = 'origination'
        """
    ).fetchall():
        if loans_restated_full != restatements.get(field_name, 0):
            restatement_mismatches += 1
    checks.add(
        "origination_restatements_match",
        restatement_mismatches == 0,
        f"mismatches={restatement_mismatches}",
    )

    checked_fields, profile_mismatches, mismatch_examples = verify_profiles_from_sources(
        con, sample, cutoff_date, loans_cols, lm_cols, layout_map, restatements
    )
    example_suffix = f", examples={mismatch_examples}" if mismatch_examples else ""
    checks.add(
        "data_dictionary_profiles_match",
        profile_mismatches == 0,
        f"fields_checked={checked_fields}, mismatches={profile_mismatches}{example_suffix}",
    )

    checks.finish()


def export_outputs(
    con, sample: bool, cut_month: str, output_dir: Path
) -> tuple[Path, Path]:
    # Export data_dictionary.csv and the monthly_fill_rate_by_decade.png heatmap
    # Query the committed data_dictionary table so exported files reflect validated values
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "data_dictionary.csv"
    png_path = output_dir / "monthly_fill_rate_by_decade.png"

    cursor = con.execute(
        """
        SELECT
            field, "table", data_type, layout_position, "group",
            rows, filled, fill_rate, distinct_values, min, max,
            loans_restated_full_population, fill_rate_2000s, fill_rate_2010s, fill_rate_2020s
        FROM data_dictionary
        ORDER BY CASE WHEN "table" = 'loans' THEN 0 ELSE 1 END, layout_position NULLS LAST, field
        """
    )
    headers = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)

    # Fetch monthly fields ordered by analyst group and descending 2020s fill rate for the heatmap
    # Separate core fields from 2020-enhanced and sparse fields visually
    heat_rows = con.execute(
        """
        SELECT
            field,
            "group",
            fill_rate_2000s * 100.0 AS pct_2000s,
            fill_rate_2010s * 100.0 AS pct_2010s,
            fill_rate_2020s * 100.0 AS pct_2020s
        FROM data_dictionary
        WHERE "table" = 'loan_months'
        ORDER BY
            CASE "group"
                WHEN 'key' THEN 1
                WHEN 'administrative' THEN 2
                WHEN 'monthly performance' THEN 3
                WHEN 'forbearance and modification' THEN 4
                WHEN 'loss and disposition' THEN 5
                ELSE 6
            END,
            fill_rate_2020s DESC,
            field
        """
    ).fetchall()

    fields = [r[0] for r in heat_rows]
    groups = [r[1] for r in heat_rows]
    matrix = np.array([[r[2], r[3], r[4]] for r in heat_rows], dtype=float)

    core_always_full = sum(
        1 for r in heat_rows if min(r[2], r[3], r[4]) >= 95.0
    )
    newly_populated_2020s = sum(
        1 for r in heat_rows if r[2] == 0.0 and r[3] < 5.0 and r[4] >= 90.0
    )
    sparse_fields = sum(
        1 for r in heat_rows if max(r[2], r[3], r[4]) < 5.0
    )

    fig, ax = plt.subplots(figsize=(10.5, 13.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "fill_blues", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    )
    ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0.0, vmax=100.0)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["2000s\n(2000–2009)", "2010s\n(2010–2019)", "2020s\n(2020–2025)"], fontsize=10, fontweight="bold")
    ax.xaxis.tick_top()

    ax.set_yticks(range(len(fields)))
    ax.set_yticklabels(fields, fontsize=8.5, color="#1a1a1a")

    # Add horizontal group dividers and right-margin group labels to clarify field roles
    # Scan consecutive group transitions so each analytical block stands out cleanly
    group_labels = {
        "key": "Key",
        "administrative": "Administrative",
        "monthly performance": "Monthly\nPerformance",
        "forbearance and modification": "Forbearance &\nModification",
        "loss and disposition": "Loss &\nDisposition",
    }
    group_spans: list[tuple[str, int, int]] = []
    start_idx = 0
    for idx in range(1, len(groups) + 1):
        if idx == len(groups) or groups[idx] != groups[start_idx]:
            group_spans.append((groups[start_idx], start_idx, idx - 1))
            if idx < len(groups):
                ax.axhline(idx - 0.5, color="#ffffff", linewidth=2.2)
                ax.axhline(idx - 0.5, color="#888888", linewidth=0.7, linestyle="--")
            start_idx = idx

    for grp_name, g_start, g_end in group_spans:
        mid_y = (g_start + g_end) / 2.0
        ax.text(
            2.58,
            mid_y,
            group_labels.get(grp_name, grp_name.title()),
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#333333",
        )

    # Label every heatmap cell directly with its fill percentage
    # Switch text between dark charcoal and white for contrast against cell shading
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if val == 0.0:
                label = "0.0%"
            elif val < 0.1:
                label = f"{val:.2f}%"
            else:
                label = f"{val:.1f}%"
            text_color = "#ffffff" if val >= 55.0 else "#1a1a1a"
            ax.text(j, i, label, ha="center", va="center", fontsize=7.6, color=text_color)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)

    mode_label = "sample" if sample else "full"
    fig.suptitle(
        f"2020s reporting added {newly_populated_2020s} fields; {core_always_full} core fields stay >=95% while {sparse_fields} fields stay sparse (<5%)",
        fontsize=10.5,
        fontweight="bold",
        x=0.04,
        y=0.975,
        ha="left",
        color="#1a1a1a",
    )
    fig.text(
        0.04,
        0.952,
        f"Monthly field fill rate (%) by reporting decade up to {cut_month} across all 43 loan_months columns ({mode_label} database)",
        fontsize=9.0,
        ha="left",
        color="#555555",
    )

    fig.subplots_adjust(left=0.28, right=0.82, top=0.90, bottom=0.02)
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    return csv_path, png_path


def print_summary(
    sample: bool,
    quarters: list[str],
    loans_grain: dict,
    lm_grain: dict,
    dict_count: int,
) -> None:
    # Print concise database mode, row counts, and decade control totals before check lines
    # Avoid dumping raw table rows while surfacing key coverage metrics
    mode = "sample" if sample else "full"
    dr = lm_grain["decade_rows"]
    print(f"Database: {mode}")
    print(
        f"Control totals: quarters={len(quarters)}, loans={loans_grain['total_loans']:,}, "
        f"loan_months={lm_grain['total_rows']:,} "
        f"(2000s={dr['2000s']:,}, 2010s={dr['2010s']:,}, 2020s={dr['2020s']:,}), "
        f"data_dictionary_rows={dict_count}"
    )


def main() -> None:
    # Build data_dictionary, validate grain and layout coverage, log the run, and export outputs
    # Execute database reads, table writes, and checks inside one transaction that commits only on pass
    args = parse_args()
    config = settings()
    cutoff_date = data_cut_date(config)
    cut_month = config["data"]["data_cut_month"]
    checks = Checks()

    stage_dir = Path(__file__).resolve().parents[1]
    layout_path = stage_dir / "fannie_mae_layout.csv"
    mode_folder = "sample" if args.sample else "full"
    output_dir = stage_dir / "outputs" / mode_folder

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            pre_scan = validate_partition_and_keys(con)
            quarters = pre_scan["quarters"]
            loans_cols = describe_table(con, "loans")
            lm_cols = describe_table(con, "loan_months")
            layout_map, restatements = load_metadata(con)

            loans_acc, loans_grain = collect_loans_stats(
                con, quarters, loans_cols, pre_scan["loans_distinct_loan_id"]
            )
            lm_acc, lm_grain = collect_loan_months_stats(
                con, quarters, lm_cols, cutoff_date, args.sample
            )
            records = build_dictionary_rows(
                loans_cols,
                lm_cols,
                loans_acc,
                lm_acc,
                lm_grain["decade_rows"],
                layout_map,
                restatements,
            )
            write_data_dictionary_table(con, records)

            print_summary(args.sample, quarters, loans_grain, lm_grain, len(records))
            run_checks(
                con,
                args.sample,
                cutoff_date,
                quarters,
                pre_scan,
                loans_cols,
                lm_cols,
                loans_grain,
                lm_grain,
                layout_map,
                restatements,
                layout_path,
                checks,
            )
            record_run(con, "1.05", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted table writes whenever a check fails or an error occurs
            # Keep the database clean so partial results never persist
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)

        csv_path, png_path = export_outputs(con, args.sample, cut_month, output_dir)
        print(f"Wrote {csv_path.relative_to(REPO_ROOT)}")
        print(f"Wrote {png_path.relative_to(REPO_ROOT)}")
    finally:
        # Close the DuckDB connection cleanly so file locks are always released
        # Run close inside finally regardless of success or error
        con.close()


if __name__ == "__main__":
    main()
