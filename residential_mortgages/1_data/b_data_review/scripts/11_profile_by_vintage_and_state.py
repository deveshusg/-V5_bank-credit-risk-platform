import argparse
import csv
from datetime import date
import math
import os
from pathlib import Path
import sys

# Add the repository root to the import path and set a writable matplotlib cache path
# Walk up four parent folders from the script path to reach the repository root
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from residential_mortgages.shared import (
    Checks,
    check_close_to_recompute,
    connect,
    record_run,
    settings,
)

PSI_FLOOR = 0.0001
PSI_PASS_MAX = 0.10
PSI_WARN_MAX = 0.25
WILSON_Z = 1.959963984540054
SHARE_TOLERANCE_PCT = 1e-6
NUMERIC_TOLERANCE = 1e-9
NUMERIC_PSI_BANDS = 11  # ten reference-era deciles plus one blank band

PSI_NUMERIC_FIELDS = ["credit_score", "orig_ltv", "dti", "note_rate", "orig_upb"]
PSI_CATEGORICAL_FIELDS = ["occupancy", "loan_purpose"]

VINTAGE_TABLE_COMMENT = (
    "Annual origination profile by acquisition_year with loan counts, UPB, "
    "underwriting percentiles, provisional 24-month bad rates, macro conditions, and state HHI."
)
ERA_TABLE_COMMENT = (
    "Population stability index by acquisition era against the recovery reference era "
    "across core underwriting numeric decile bands and categorical distributions."
)
STATE_TABLE_COMMENT = (
    "Portfolio exposure and provisional 24-month bad rates with 95% Wilson confidence intervals "
    "by property_state."
)
ACTIVE_TABLE_COMMENT = (
    "Monthly active loan counts and total current_upb up to data_cut_month."
)


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database execution
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Profile mortgage portfolio over time, across eras, and by property state."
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


def parse_eras(config: dict) -> tuple[str, list[tuple[str, int, int]]]:
    # Parse acquisition era year ranges and the reference era name from settings
    # Return the reference era string and chronologically ordered (era, start, end) tuples
    eras_cfg = config["eras"]
    reference_era = str(eras_cfg["reference_era"])
    era_list = [
        (name, int(bounds[0]), int(bounds[1]))
        for name, bounds in eras_cfg.items()
        if name != "reference_era"
    ]
    era_list.sort(key=lambda item: item[1])
    if reference_era not in {name for name, _, _ in era_list}:
        raise ValueError(f"Reference era '{reference_era}' not found in [eras]")
    return reference_era, era_list


def era_for_year(year: int, era_list: list[tuple[str, int, int]]) -> str:
    # Map an integer acquisition year to its configured era label
    # Scan ordered era boundaries and fail if a year falls outside all configured eras
    for name, start_yr, end_yr in era_list:
        if start_yr <= year <= end_yr:
            return name
    raise ValueError(f"Acquisition year {year} does not belong to any configured era")


def wilson_interval(bad_count: int, mature_count: int) -> tuple[float | None, float | None, float | None]:
    # Compute the binomial rate and 95% Wilson score confidence interval bounds
    # Return (None, None, None) when zero mature loans exist and clamp bounds to [0, 1]
    if mature_count <= 0:
        return None, None, None
    p_hat = bad_count / mature_count
    z2 = WILSON_Z * WILSON_Z
    denom = 1.0 + z2 / mature_count
    center = (p_hat + z2 / (2.0 * mature_count)) / denom
    margin = (
        WILSON_Z
        * math.sqrt((p_hat * (1.0 - p_hat)) / mature_count + z2 / (4.0 * mature_count * mature_count))
        / denom
    )
    low = 0.0 if bad_count == 0 else max(0.0, min(p_hat, center - margin))
    high = 1.0 if bad_count == mature_count else min(1.0, max(p_hat, center + margin))
    return p_hat, low, high


def compute_psi_with_details(
    ref_counts: list[int],
    era_counts: list[int],
    band_labels: list[str],
) -> tuple[float, int, str]:
    # Calculate population stability index across aligned bands without dropping empty bands
    # Floor every band share at PSI_FLOOR, sum contributions, and identify the top shift band
    ref_total = sum(ref_counts)
    era_total = sum(era_counts)
    if ref_total <= 0 or era_total <= 0:
        raise ValueError("Cannot compute PSI when reference or era non-null count is zero")

    psi = 0.0
    empty_bands = 0
    top_band = band_labels[0]
    top_contrib = -1.0

    for label, r_cnt, e_cnt in zip(band_labels, ref_counts, era_counts):
        if e_cnt == 0:
            empty_bands += 1
        r_share = max(r_cnt / ref_total, PSI_FLOOR)
        e_share = max(e_cnt / era_total, PSI_FLOOR)
        contrib = (e_share - r_share) * math.log(e_share / r_share)
        psi += contrib
        if contrib > top_contrib:
            top_contrib = contrib
            top_band = label

    return psi, empty_bands, top_band


def stability_label(psi: float) -> str:
    # Classify a PSI score into plain credit risk stability tiers
    # Return stable below 0.10, moderate_shift up to 0.25, and major_shift above 0.25
    if psi < PSI_PASS_MAX:
        return "stable (<0.10)"
    if psi <= PSI_WARN_MAX:
        return "moderate_shift (0.10-0.25)"
    return "major_shift (>0.25)"


def pre_scan_whole_tables(con, cutoff_date: date) -> dict:
    # Validate whole-table partition coverage, non-null keys, and cross-quarter uniqueness
    # Check loans and loan_months before any date filter or per-quarter scan runs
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

    # Inspect the entire loan_months table without filtering out NULL reporting periods
    # Verify non-blank quarters exist in loans and count NULL keys and post-cutoff rows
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
            COUNT(*) FILTER (WHERE m.reporting_period IS NULL),
            COUNT(*) FILTER (
                WHERE m.reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', m.reporting_period) > ?
            )
        FROM loan_months m
        LEFT JOIN loan_quarters lq
          ON m.acquisition_quarter = lq.acquisition_quarter
        """,
        [cutoff_date],
    ).fetchone()

    # Detect any loan_id appearing across multiple acquisition quarters across the whole table
    # Group all non-null loan_id rows without a date filter to prevent cross-quarter duplicates
    cross_q_loan_dups = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT loan_id
                FROM loan_months
                WHERE loan_id IS NOT NULL
                GROUP BY loan_id
                HAVING MIN(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                    <> MAX(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
            )
            """
        ).fetchone()[0]
    )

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
        "cross_q_loan_dups": cross_q_loan_dups,
    }


def collect_vintage_profile(
    con, quarters: list[str], era_list: list[tuple[str, int, int]]
) -> list[tuple]:
    # Build annual vintage summary rows across underwriting percentiles, bad rates, macro, and HHI
    # Query loans, provisional_outcome, and economy_monthly one acquisition year at a time
    quarters_by_year: dict[int, list[str]] = {}
    for quarter in quarters:
        yr = int(quarter[:4])
        quarters_by_year.setdefault(yr, []).append(quarter)

    rows: list[tuple] = []
    for yr in sorted(quarters_by_year):
        yr_quarters = quarters_by_year[yr]
        placeholders = ", ".join("?" for _ in yr_quarters)
        era_name = era_for_year(yr, era_list)

        summary = con.execute(
            f"""
            SELECT
                COUNT(*) AS loans,
                CAST(SUM(l.orig_upb) AS DECIMAL(18, 2)) AS orig_upb_total,
                QUANTILE_CONT(l.credit_score, 0.10)::DOUBLE,
                QUANTILE_CONT(l.credit_score, 0.50)::DOUBLE,
                QUANTILE_CONT(l.credit_score, 0.90)::DOUBLE,
                QUANTILE_CONT(l.orig_ltv, 0.10)::DOUBLE,
                QUANTILE_CONT(l.orig_ltv, 0.50)::DOUBLE,
                QUANTILE_CONT(l.orig_ltv, 0.90)::DOUBLE,
                QUANTILE_CONT(l.dti, 0.10)::DOUBLE,
                QUANTILE_CONT(l.dti, 0.50)::DOUBLE,
                QUANTILE_CONT(l.dti, 0.90)::DOUBLE,
                QUANTILE_CONT(l.note_rate, 0.10)::DOUBLE,
                QUANTILE_CONT(l.note_rate, 0.50)::DOUBLE,
                QUANTILE_CONT(l.note_rate, 0.90)::DOUBLE,
                QUANTILE_CONT(l.orig_upb, 0.10)::DOUBLE,
                QUANTILE_CONT(l.orig_upb, 0.50)::DOUBLE,
                QUANTILE_CONT(l.orig_upb, 0.90)::DOUBLE,
                COUNT(*) FILTER (WHERE p.outcome IN ('bad', 'good')) AS mature_loans,
                COUNT(*) FILTER (WHERE p.outcome = 'bad') AS bad_loans,
                COUNT(*) FILTER (WHERE p.outcome = 'not_yet_observed') AS nyo_loans,
                COUNT(*) FILTER (WHERE p.outcome = 'excluded') AS excluded_loans,
                AVG(e.federal_funds_rate_pct)::DOUBLE AS avg_fed_funds,
                AVG(e.unemployment_rate_pct)::DOUBLE AS avg_unemp
            FROM loans l
            JOIN provisional_outcome p
              ON l.loan_id = p.loan_id
             AND p.acquisition_quarter IN ({placeholders})
            LEFT JOIN economy_monthly e
              ON CAST(DATE_TRUNC('month', l.orig_date) AS DATE) = e.period
            WHERE l.acquisition_quarter IN ({placeholders})
            """,
            yr_quarters + yr_quarters,
        ).fetchone()

        state_upb_rows = con.execute(
            f"""
            SELECT
                COALESCE(NULLIF(TRIM(property_state), ''), '<BLANK>') AS st,
                CAST(SUM(orig_upb) AS DOUBLE) AS st_upb
            FROM loans
            WHERE acquisition_quarter IN ({placeholders})
            GROUP BY 1
            """,
            yr_quarters,
        ).fetchall()

        total_upb_float = sum(float(r[1]) for r in state_upb_rows)
        hhi = 0.0
        top_state = None
        top_share_pct = 0.0
        if total_upb_float > 0:
            for st_code, st_upb in state_upb_rows:
                share = float(st_upb) / total_upb_float
                hhi += share * share
                share_pct = share * 100.0
                if share_pct > top_share_pct:
                    top_share_pct = share_pct
                    top_state = st_code

        mature_cnt = int(summary[17])
        bad_cnt = int(summary[18])
        bad_rate = (bad_cnt / mature_cnt) if mature_cnt > 0 else None

        rows.append(
            (
                yr,
                era_name,
                int(summary[0]),
                summary[1],
                float(summary[2]),
                float(summary[3]),
                float(summary[4]),
                float(summary[5]),
                float(summary[6]),
                float(summary[7]),
                float(summary[8]),
                float(summary[9]),
                float(summary[10]),
                float(summary[11]),
                float(summary[12]),
                float(summary[13]),
                float(summary[14]),
                float(summary[15]),
                float(summary[16]),
                mature_cnt,
                bad_cnt,
                int(summary[19]),
                int(summary[20]),
                bad_rate,
                None if summary[21] is None else float(summary[21]),
                None if summary[22] is None else float(summary[22]),
                hhi,
                hhi * 10000.0,
                top_state,
                top_share_pct,
                # Under half the vintage mature: the rate rests on a few early defaults, not representative
                mature_cnt < 0.5 * int(summary[0]),
            )
        )
    return rows


def collect_era_stability(
    con,
    quarters: list[str],
    reference_era: str,
    era_list: list[tuple[str, int, int]],
) -> tuple[list[tuple], dict[str, list[float]]]:
    # Compute PSI of every era against the reference era across numeric and categorical fields
    # Derive 10 decile cutpoints from the reference era, then accumulate band counts per quarter
    ref_quarters = [
        q for q in quarters if era_for_year(int(q[:4]), era_list) == reference_era
    ]
    ref_placeholders = ", ".join("?" for _ in ref_quarters)

    deciles: dict[str, list[float]] = {}
    for col in PSI_NUMERIC_FIELDS:
        cuts = con.execute(
            f"""
            SELECT QUANTILE_CONT("{col}", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
            FROM loans
            WHERE acquisition_quarter IN ({ref_placeholders})
              AND "{col}" IS NOT NULL
            """,
            ref_quarters,
        ).fetchone()[0]
        deciles[col] = [float(val) for val in cuts]

    # Build SQL band count expressions for all five numeric fields in a single quarter scan
    # Partition non-null values into 10 ordered bands matching the reference decile cutpoints
    num_exprs: list[str] = []
    band_labels_map: dict[str, list[str]] = {}
    for col in PSI_NUMERIC_FIELDS:
        cuts = deciles[col]
        num_exprs.append(f'COUNT(*) FILTER (WHERE "{col}" IS NOT NULL AND "{col}" <= {cuts[0]})')
        labels = [f"band_01 (<= {cuts[0]:g})"]
        for idx in range(1, 9):
            num_exprs.append(
                f'COUNT(*) FILTER (WHERE "{col}" > {cuts[idx - 1]} AND "{col}" <= {cuts[idx]})'
            )
            labels.append(f"band_{idx + 1:02d} ({cuts[idx - 1]:g}, {cuts[idx]:g}]")
        num_exprs.append(f'COUNT(*) FILTER (WHERE "{col}" > {cuts[8]})')
        labels.append(f"band_10 (> {cuts[8]:g})")
        # Blank values get their own band so a change in the blank share between eras shows in PSI
        num_exprs.append(f'COUNT(*) FILTER (WHERE "{col}" IS NULL)')
        labels.append("band_11 (<BLANK>)")
        band_labels_map[col] = labels

    num_sql = f"""
        SELECT {", ".join(num_exprs)}
        FROM loans
        WHERE acquisition_quarter = ?
    """
    cat_sql = """
        SELECT
            CASE WHEN GROUPING(occ) = 0 THEN 'occupancy' ELSE 'loan_purpose' END AS field_name,
            COALESCE(occ, purp) AS cat_val,
            COUNT(*) AS n
        FROM (
            SELECT
                COALESCE(NULLIF(TRIM(occupancy), ''), '<BLANK>') AS occ,
                COALESCE(NULLIF(TRIM(loan_purpose), ''), '<BLANK>') AS purp
            FROM loans
            WHERE acquisition_quarter = ?
        )
        GROUP BY GROUPING SETS ((occ), (purp))
    """

    num_counts: dict[tuple[str, str], list[int]] = {
        (era_name, col): [0] * NUMERIC_PSI_BANDS
        for era_name, _, _ in era_list
        for col in PSI_NUMERIC_FIELDS
    }
    cat_counts: dict[tuple[str, str], dict[str, int]] = {
        (era_name, col): {}
        for era_name, _, _ in era_list
        for col in PSI_CATEGORICAL_FIELDS
    }
    observed_cats: dict[str, set[str]] = {col: set() for col in PSI_CATEGORICAL_FIELDS}

    for quarter in quarters:
        era_name = era_for_year(int(quarter[:4]), era_list)
        num_row = con.execute(num_sql, [quarter]).fetchone()
        for col_idx, col in enumerate(PSI_NUMERIC_FIELDS):
            slice_vals = num_row[col_idx * NUMERIC_PSI_BANDS : (col_idx + 1) * NUMERIC_PSI_BANDS]
            target = num_counts[(era_name, col)]
            for b_idx, cnt in enumerate(slice_vals):
                target[b_idx] += int(cnt)

        for field_name, cat_val, cnt in con.execute(cat_sql, [quarter]).fetchall():
            observed_cats[field_name].add(cat_val)
            bucket = cat_counts[(era_name, field_name)]
            bucket[cat_val] = bucket.get(cat_val, 0) + int(cnt)

    rows: list[tuple] = []
    for era_name, start_yr, end_yr in era_list:
        for col in PSI_NUMERIC_FIELDS:
            ref_list = num_counts[(reference_era, col)]
            era_list_cnt = num_counts[(era_name, col)]
            psi, empty_bands, top_band = compute_psi_with_details(
                ref_list, era_list_cnt, band_labels_map[col]
            )
            rows.append(
                (
                    era_name,
                    start_yr,
                    end_yr,
                    reference_era,
                    col,
                    "numeric_decile",
                    sum(era_list_cnt),
                    sum(ref_list),
                    NUMERIC_PSI_BANDS,
                    empty_bands,
                    psi,
                    stability_label(psi),
                    top_band,
                )
            )

        for col in PSI_CATEGORICAL_FIELDS:
            cats = sorted(observed_cats[col])
            ref_map = cat_counts[(reference_era, col)]
            era_map = cat_counts[(era_name, col)]
            ref_list = [ref_map.get(c, 0) for c in cats]
            era_list_cnt = [era_map.get(c, 0) for c in cats]
            psi, empty_bands, top_band = compute_psi_with_details(
                ref_list, era_list_cnt, cats
            )
            rows.append(
                (
                    era_name,
                    start_yr,
                    end_yr,
                    reference_era,
                    col,
                    "categorical",
                    sum(era_list_cnt),
                    sum(ref_list),
                    len(cats),
                    empty_bands,
                    psi,
                    stability_label(psi),
                    top_band,
                )
            )

    return rows, deciles


def collect_state_profile(con, quarters: list[str]) -> list[tuple]:
    # Aggregate loan counts, original UPB, and provisional outcomes by property_state
    # Scan loans joined to provisional_outcome one acquisition quarter at a time
    acc: dict[str, dict] = {}
    state_sql = """
        SELECT
            COALESCE(NULLIF(TRIM(l.property_state), ''), '<BLANK>') AS property_state,
            COUNT(*) AS loans,
            CAST(SUM(l.orig_upb) AS DECIMAL(18, 2)) AS orig_upb_total,
            COUNT(*) FILTER (WHERE p.outcome IN ('bad', 'good')) AS mature_loans,
            COUNT(*) FILTER (WHERE p.outcome = 'bad') AS bad_loans,
            COUNT(*) FILTER (WHERE p.outcome = 'not_yet_observed') AS nyo_loans,
            COUNT(*) FILTER (WHERE p.outcome = 'excluded') AS excluded_loans
        FROM loans l
        JOIN provisional_outcome p
          ON l.loan_id = p.loan_id
         AND p.acquisition_quarter = ?
        WHERE l.acquisition_quarter = ?
        GROUP BY 1
    """

    for quarter in quarters:
        for st_code, n_loans, upb_val, mature, bad, nyo, excl in con.execute(
            state_sql, [quarter, quarter]
        ).fetchall():
            bucket = acc.setdefault(
                st_code,
                {
                    "loans": 0,
                    "upb": 0,
                    "mature": 0,
                    "bad": 0,
                    "nyo": 0,
                    "excl": 0,
                },
            )
            bucket["loans"] += int(n_loans)
            bucket["upb"] += upb_val
            bucket["mature"] += int(mature)
            bucket["bad"] += int(bad)
            bucket["nyo"] += int(nyo)
            bucket["excl"] += int(excl)

    total_loans = sum(v["loans"] for v in acc.values())
    total_upb = sum(v["upb"] for v in acc.values())

    rows: list[tuple] = []
    for st_code, v in sorted(
        acc.items(), key=lambda item: (-item[1]["upb"], item[0])
    ):
        loan_share_pct = (v["loans"] / total_loans * 100.0) if total_loans > 0 else 0.0
        bal_share_pct = (float(v["upb"]) / float(total_upb) * 100.0) if total_upb > 0 else 0.0
        bad_rate, ci_low, ci_high = wilson_interval(v["bad"], v["mature"])
        rows.append(
            (
                st_code,
                v["loans"],
                loan_share_pct,
                v["upb"],
                bal_share_pct,
                v["mature"],
                v["bad"],
                v["nyo"],
                v["excl"],
                bad_rate,
                ci_low,
                ci_high,
            )
        )
    return rows


def collect_active_loans_by_month(
    con, quarters: list[str], cutoff_date: date
) -> tuple[list[tuple], int]:
    # Count active loans and sum current_upb by reporting month up to data_cut_month
    # Scan loan_months one acquisition quarter at a time while checking within-quarter key uniqueness
    acc: dict[date, dict] = {}
    within_quarter_dups = 0

    # Duplicate keys come from a grouped subquery (spills to disk), not COUNT(DISTINCT) per month, whose distinct
    # sets for a large quarter do not fit in memory on the full data
    month_sql = """
        WITH m AS (
            SELECT loan_id, reporting_period, current_upb, zero_balance_code FROM loan_months
            WHERE acquisition_quarter = ? AND DATE_TRUNC('month', reporting_period) <= ?
        ),
        d AS (
            SELECT CAST(DATE_TRUNC('month', reporting_period) AS DATE) AS reporting_month, SUM(c - 1) AS dups
            FROM (SELECT reporting_period, COUNT(*) AS c FROM m GROUP BY loan_id, reporting_period HAVING COUNT(*) > 1)
            GROUP BY 1
        )
        SELECT
            CAST(DATE_TRUNC('month', m.reporting_period) AS DATE) AS reporting_month,
            COUNT(*) AS active_loans,
            CAST(COALESCE(SUM(m.current_upb), 0) AS DECIMAL(18, 2)) AS total_current_upb,
            COUNT(*) FILTER (WHERE NULLIF(TRIM(m.zero_balance_code), '') IS NOT NULL) AS exiting_loans,
            COALESCE(ANY_VALUE(d.dups), 0) AS dup_keys
        FROM m LEFT JOIN d ON d.reporting_month = CAST(DATE_TRUNC('month', m.reporting_period) AS DATE)
        GROUP BY 1
    """

    for quarter in quarters:
        for rm_date, active_cnt, sum_upb, exiting_cnt, dup_cnt in con.execute(
            month_sql, [quarter, cutoff_date]
        ).fetchall():
            within_quarter_dups += int(dup_cnt)
            bucket = acc.setdefault(
                rm_date,
                {"active_loans": 0, "total_current_upb": 0, "exiting_loans": 0},
            )
            bucket["active_loans"] += int(active_cnt)
            bucket["total_current_upb"] += sum_upb
            bucket["exiting_loans"] += int(exiting_cnt)

    rows: list[tuple] = []
    for rm_date in sorted(acc):
        v = acc[rm_date]
        n_active = v["active_loans"]
        upb_tot = v["total_current_upb"]
        mean_upb = float(upb_tot) / n_active if n_active > 0 else 0.0
        rows.append(
            (
                rm_date,
                rm_date.strftime("%Y-%m"),
                n_active,
                upb_tot,
                mean_upb,
                v["exiting_loans"],
            )
        )
    return rows, within_quarter_dups


def write_tables(
    con,
    vintage_rows: list[tuple],
    era_rows: list[tuple],
    state_rows: list[tuple],
    active_rows: list[tuple],
) -> None:
    # Create or replace all four DuckDB output tables inside the active transaction
    # Define explicit column types, attach table comments, and insert sorted result rows
    con.execute(
        """
        CREATE OR REPLACE TABLE vintage_profile (
            acquisition_year INTEGER,
            era VARCHAR,
            loans BIGINT,
            orig_upb_total DECIMAL(18, 2),
            credit_score_p10 DOUBLE,
            credit_score_p50 DOUBLE,
            credit_score_p90 DOUBLE,
            orig_ltv_p10 DOUBLE,
            orig_ltv_p50 DOUBLE,
            orig_ltv_p90 DOUBLE,
            dti_p10 DOUBLE,
            dti_p50 DOUBLE,
            dti_p90 DOUBLE,
            note_rate_p10 DOUBLE,
            note_rate_p50 DOUBLE,
            note_rate_p90 DOUBLE,
            orig_upb_p10 DOUBLE,
            orig_upb_p50 DOUBLE,
            orig_upb_p90 DOUBLE,
            mature_loans BIGINT,
            bad_loans BIGINT,
            not_yet_observed_loans BIGINT,
            excluded_loans BIGINT,
            provisional_bad_rate DOUBLE,
            fed_funds_rate_at_orig_pct DOUBLE,
            unemployment_rate_at_orig_pct DOUBLE,
            state_balance_hhi DOUBLE,
            state_balance_hhi_10000 DOUBLE,
            top_state_code VARCHAR,
            top_state_balance_share_pct DOUBLE,
            bad_rate_immature BOOLEAN
        )
        """
    )
    con.execute(f"COMMENT ON TABLE vintage_profile IS '{VINTAGE_TABLE_COMMENT}'")
    con.executemany(
        "INSERT INTO vintage_profile VALUES (" + ", ".join("?" for _ in range(31)) + ")",
        vintage_rows,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE era_stability (
            era VARCHAR,
            era_start_year INTEGER,
            era_end_year INTEGER,
            reference_era VARCHAR,
            field VARCHAR,
            field_type VARCHAR,
            era_loans BIGINT,
            reference_loans BIGINT,
            band_count INTEGER,
            empty_bands_in_era INTEGER,
            psi DOUBLE,
            stability_band VARCHAR,
            top_shift_band VARCHAR
        )
        """
    )
    con.execute(f"COMMENT ON TABLE era_stability IS '{ERA_TABLE_COMMENT}'")
    con.executemany(
        "INSERT INTO era_stability VALUES (" + ", ".join("?" for _ in range(13)) + ")",
        era_rows,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE state_profile (
            property_state VARCHAR,
            loans BIGINT,
            loan_share_pct DOUBLE,
            orig_upb_total DECIMAL(18, 2),
            balance_share_pct DOUBLE,
            mature_loans BIGINT,
            bad_loans BIGINT,
            not_yet_observed_loans BIGINT,
            excluded_loans BIGINT,
            provisional_bad_rate DOUBLE,
            wilson_ci_low DOUBLE,
            wilson_ci_high DOUBLE
        )
        """
    )
    con.execute(f"COMMENT ON TABLE state_profile IS '{STATE_TABLE_COMMENT}'")
    con.executemany(
        "INSERT INTO state_profile VALUES (" + ", ".join("?" for _ in range(12)) + ")",
        state_rows,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE active_loans_by_month (
            reporting_month DATE,
            reporting_period VARCHAR,
            active_loans BIGINT,
            total_current_upb DECIMAL(18, 2),
            mean_current_upb DOUBLE,
            exiting_loans BIGINT
        )
        """
    )
    con.execute(f"COMMENT ON TABLE active_loans_by_month IS '{ACTIVE_TABLE_COMMENT}'")
    con.executemany(
        "INSERT INTO active_loans_by_month VALUES (?, ?, ?, ?, ?, ?)",
        active_rows,
    )


def check_profiles_against_sql(con, cut_quarter: str, checks: Checks) -> None:
    # Recompute every vintage_profile and state_profile row in one whole-table SQL query each
    # Fail on any count difference or any rate, percentile, Wilson bound or share difference above 1e-9
    pct = ", ".join(
        f"QUANTILE_CONT(l.{f}, {q})::DOUBLE AS {f}_p{int(q * 100)}"
        for f in PSI_NUMERIC_FIELDS
        for q in (0.1, 0.5, 0.9)
    )
    pct_cols = [f"{f}_p{p}" for f in PSI_NUMERIC_FIELDS for p in (10, 50, 90)]
    vintage_values = pct_cols + [
        "provisional_bad_rate",
        "fed_funds_rate_at_orig_pct",
        "unemployment_rate_at_orig_pct",
        "state_balance_hhi",
    ]
    vintage_sql = f"""
        WITH by_year AS (
            SELECT CAST(LEFT(l.acquisition_quarter, 4) AS INTEGER) AS acquisition_year,
                   COUNT(*) AS loans, CAST(SUM(l.orig_upb) AS DECIMAL(18, 2)) AS orig_upb_total, {pct},
                   COUNT(*) FILTER (WHERE p.outcome IN ('bad', 'good')) AS mature_loans,
                   COUNT(*) FILTER (WHERE p.outcome = 'bad') AS bad_loans,
                   COUNT(*) FILTER (WHERE p.outcome = 'bad')
                     / NULLIF(COUNT(*) FILTER (WHERE p.outcome IN ('bad', 'good')), 0) AS provisional_bad_rate,
                   AVG(e.federal_funds_rate_pct)::DOUBLE AS fed_funds_rate_at_orig_pct,
                   AVG(e.unemployment_rate_pct)::DOUBLE AS unemployment_rate_at_orig_pct
            FROM loans l
            LEFT JOIN provisional_outcome p USING (loan_id)
            LEFT JOIN economy_monthly e ON CAST(DATE_TRUNC('month', l.orig_date) AS DATE) = e.period
            WHERE l.acquisition_quarter <= '{cut_quarter}' AND LEFT(l.acquisition_quarter, 4) = '{{year}}'
            GROUP BY 1
        ), state_year AS (
            SELECT CAST(LEFT(acquisition_quarter, 4) AS INTEGER) AS acquisition_year,
                   SUM(orig_upb)::DOUBLE AS upb
            FROM loans WHERE acquisition_quarter <= '{cut_quarter}' AND LEFT(acquisition_quarter, 4) = '{{year}}' GROUP BY 1, COALESCE(NULLIF(TRIM(property_state), ''), '<BLANK>')
        ), shares AS (
            SELECT acquisition_year, upb / SUM(upb) OVER (PARTITION BY acquisition_year) AS share FROM state_year
        ), hhi AS (
            SELECT acquisition_year, SUM(share * share) AS state_balance_hhi FROM shares GROUP BY 1
        )
        SELECT * FROM by_year JOIN hhi USING (acquisition_year)
    """
    vintage_keys = ["acquisition_year", "loans", "orig_upb_total", "mature_loans", "bad_loans"]
    # One acquisition year at a time: exact percentiles cannot spill to disk, and all 57.6M loans at once ran out of memory
    years = [r[0] for r in con.execute(
        f"SELECT DISTINCT LEFT(acquisition_quarter, 4) FROM loans WHERE acquisition_quarter <= '{cut_quarter}' ORDER BY 1"
    ).fetchall()]
    con.execute("DROP TABLE IF EXISTS vintage_recompute")
    for i, year in enumerate(years):
        year_sql = vintage_sql.replace("{year}", year)
        con.execute(f"CREATE TEMP TABLE vintage_recompute AS {year_sql}" if i == 0 else f"INSERT INTO vintage_recompute {year_sql}")
    check_close_to_recompute(
        con,
        checks,
        "vintage_profile_rows_match_sql_recompute",
        f"SELECT {', '.join(vintage_keys + vintage_values)} FROM vintage_profile",
        f"SELECT {', '.join(vintage_keys + vintage_values)} FROM vintage_recompute",
        keys=vintage_keys,
        values=vintage_values,
    )
    con.execute("DROP TABLE vintage_recompute")

    # Wilson score interval written out in SQL with z = 1.959963984540054 (two-sided 95%)
    state_sql = f"""
        WITH s AS (
            SELECT COALESCE(NULLIF(TRIM(l.property_state), ''), '<BLANK>') AS property_state,
                   COUNT(*) AS loans, CAST(SUM(l.orig_upb) AS DECIMAL(18, 2)) AS orig_upb_total,
                   COUNT(*) FILTER (WHERE p.outcome IN ('bad', 'good')) AS mature_loans,
                   COUNT(*) FILTER (WHERE p.outcome = 'bad') AS bad_loans
            FROM loans l LEFT JOIN provisional_outcome p USING (loan_id)
            WHERE l.acquisition_quarter <= '{cut_quarter}'
            GROUP BY 1
        ), w AS (
            SELECT *, bad_loans / NULLIF(mature_loans, 0) AS rate, 1.959963984540054 AS z,
                   100.0 * orig_upb_total::DOUBLE / SUM(orig_upb_total::DOUBLE) OVER () AS balance_share_pct,
                   100.0 * loans / SUM(loans) OVER () AS loan_share_pct
            FROM s
        )
        SELECT property_state, loans, orig_upb_total, mature_loans, bad_loans,
               balance_share_pct, loan_share_pct, rate AS provisional_bad_rate,
               CASE WHEN mature_loans = 0 THEN NULL WHEN bad_loans = 0 THEN 0
                    ELSE GREATEST(0, LEAST(rate, ((rate + z * z / (2 * mature_loans))
                         - z * SQRT(rate * (1 - rate) / mature_loans + z * z / (4.0 * mature_loans * mature_loans)))
                         / (1 + z * z / mature_loans))) END AS wilson_ci_low,
               CASE WHEN mature_loans = 0 THEN NULL WHEN bad_loans = mature_loans THEN 1
                    ELSE LEAST(1, GREATEST(rate, ((rate + z * z / (2 * mature_loans))
                         + z * SQRT(rate * (1 - rate) / mature_loans + z * z / (4.0 * mature_loans * mature_loans)))
                         / (1 + z * z / mature_loans))) END AS wilson_ci_high
        FROM w
    """
    state_keys = ["property_state", "loans", "orig_upb_total", "mature_loans", "bad_loans"]
    state_values = [
        "balance_share_pct",
        "loan_share_pct",
        "provisional_bad_rate",
        "wilson_ci_low",
        "wilson_ci_high",
    ]
    check_close_to_recompute(
        con,
        checks,
        "state_profile_rows_match_sql_recompute",
        f"SELECT {', '.join(state_keys + state_values)} FROM state_profile",
        state_sql,
        keys=state_keys,
        values=state_values,
    )


def check_psi_against_sql(
    con,
    era_case_sql: str,
    era_list: list[tuple[str, int, int]],
    reference_era: str,
    cut_quarter: str,
    checks: Checks,
) -> None:
    # Recompute PSI for all 7 fields in SQL: reference-era deciles, band counts, floored shares and the sum
    # Numeric fields: band = 1 + cuts below the value, blanks in band 11; categorical: one band per value
    eras = " UNION ALL ".join(f"SELECT '{name}' AS era" for name, _, _ in era_list)
    probs = "[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]"
    parts = []
    for col in PSI_NUMERIC_FIELDS + PSI_CATEGORICAL_FIELDS:
        if col in PSI_NUMERIC_FIELDS:
            banded = f"""
                cuts AS (SELECT QUANTILE_CONT("{col}", {probs}) AS c FROM base
                         WHERE era = '{reference_era}' AND "{col}" IS NOT NULL),
                banded AS (SELECT era, CASE WHEN "{col}" IS NULL THEN '11'
                                  ELSE CAST(1 + LEN(LIST_FILTER(c, lambda x: x < "{col}")) AS VARCHAR) END AS band
                           FROM base, cuts),
                bands AS (SELECT CAST(range AS VARCHAR) AS band FROM range(1, {NUMERIC_PSI_BANDS + 1}))"""
        else:
            banded = f"""
                banded AS (SELECT era, COALESCE(NULLIF(TRIM("{col}"), ''), '<BLANK>') AS band FROM base),
                bands AS (SELECT DISTINCT band FROM banded)"""
        parts.append(
            f"""SELECT * FROM (
                WITH base AS (SELECT {era_case_sql} AS era, "{col}" FROM loans
                              WHERE acquisition_quarter <= '{cut_quarter}'), {banded},
                counts AS (
                    SELECT g.era, b.band, COUNT(x.band) AS n
                    FROM ({eras}) g CROSS JOIN bands b
                    LEFT JOIN banded x ON x.era = g.era AND x.band = b.band
                    GROUP BY ALL
                ), shares AS (
                    SELECT era, band, SUM(n) OVER (PARTITION BY era) AS era_loans,
                           GREATEST(n / SUM(n) OVER (PARTITION BY era), {PSI_FLOOR}) AS share
                    FROM counts
                )
                SELECT e.era, '{col}' AS field, e.era_loans, r.era_loans AS reference_loans,
                       SUM((e.share - r.share) * LN(e.share / r.share)) AS psi
                FROM shares e JOIN shares r ON r.era = '{reference_era}' AND r.band = e.band
                GROUP BY ALL)"""
        )
    check_close_to_recompute(
        con,
        checks,
        "psi_all_fields_match_sql_recompute",
        "SELECT era, field, era_loans, reference_loans, psi FROM era_stability",
        " UNION ALL ".join(parts),
        keys=["era", "field", "era_loans", "reference_loans"],
        values=["psi"],
    )


def run_checks(
    con,
    pre_scan: dict,
    within_quarter_dups: int,
    era_list: list[tuple[str, int, int]],
    reference_era: str,
    cutoff_date: date,
    cut_quarter: str,
    checks: Checks,
) -> None:
    # Independently recompute totals, shares, PSI, HHI, and monthly row counts to verify tables
    # Run direct SQL cross-check queries against loans, provisional_outcome, and loan_months
    partition_ok = (
        pre_scan["loans_null_id"] == 0
        and pre_scan["loans_blank_quarter"] == 0
        and pre_scan["loans_dups"] == 0
        and pre_scan["lm_blank_quarter"] == 0
        and pre_scan["lm_orphan_quarter"] == 0
        and pre_scan["lm_null_loan_id"] == 0
        and pre_scan["lm_null_rp"] == 0
        and pre_scan["cross_q_loan_dups"] == 0
        and within_quarter_dups == 0
    )
    checks.add(
        "whole_table_partition_and_keys",
        partition_ok,
        f"loans={pre_scan['loans_total']:,}, quarters={len(pre_scan['quarters'])}, "
        f"lm_rows={pre_scan['lm_total_rows']:,}, lm_after_cut={pre_scan['lm_after_cut']:,}, "
        f"cross_q_dups={pre_scan['cross_q_loan_dups']}, within_q_dups={within_quarter_dups}",
    )

    # Check 1: vintage loans, UPB, and provisional outcomes independently match loans & provisional_outcome
    # Run separate aggregate queries on loans, provisional_outcome, and vintage_profile
    indep_loans = con.execute(
        f"SELECT COUNT(*), CAST(SUM(orig_upb) AS DECIMAL(18, 2)) FROM loans WHERE acquisition_quarter <= '{cut_quarter}'"
    ).fetchone()
    indep_prov = con.execute(
        f"""
        SELECT
            COUNT(*) FILTER (WHERE outcome IN ('bad', 'good')),
            COUNT(*) FILTER (WHERE outcome = 'bad')
        FROM provisional_outcome
        WHERE acquisition_quarter <= '{cut_quarter}'
        """
    ).fetchone()
    vp_totals = con.execute(
        """
        SELECT
            COUNT(*),
            COALESCE(SUM(loans), 0),
            COALESCE(SUM(orig_upb_total), 0),
            COALESCE(SUM(mature_loans), 0),
            COALESCE(SUM(bad_loans), 0)
        FROM vintage_profile
        """
    ).fetchone()
    vintage_ok = (
        int(vp_totals[0]) > 0
        and int(vp_totals[1]) == int(indep_loans[0])
        and vp_totals[2] == indep_loans[1]
        and int(vp_totals[3]) == int(indep_prov[0])
        and int(vp_totals[4]) == int(indep_prov[1])
    )
    checks.add(
        "vintage_loans_add_to_loans",
        vintage_ok,
        f"years={int(vp_totals[0])}, vintage_loans={int(vp_totals[1]):,} vs loans={int(indep_loans[0]):,}, "
        f"upb_diff={float(vp_totals[2] - indep_loans[1]):.2f}, "
        f"mature={int(vp_totals[3]):,}, bad={int(vp_totals[4]):,}",
    )

    # Check 2: state balance shares add to 100%, totals match loans, Wilson CI bounds valid, and HHI matches SQL
    # Recompute state totals, Wilson invariants, and annual state HHI directly from loans
    sp_totals = con.execute(
        """
        SELECT
            COUNT(*),
            COALESCE(SUM(loans), 0),
            COALESCE(SUM(orig_upb_total), 0),
            COALESCE(SUM(balance_share_pct), 0),
            COALESCE(SUM(loan_share_pct), 0),
            COUNT(*) FILTER (
                WHERE mature_loans > 0 AND (
                    wilson_ci_low < 0 OR wilson_ci_high > 1
                    OR wilson_ci_low > provisional_bad_rate
                    OR provisional_bad_rate > wilson_ci_high
                )
            )
        FROM state_profile
        """
    ).fetchone()
    hhi_diff = con.execute(
        f"""
        WITH yr_state AS (
            SELECT
                CAST(SUBSTR(acquisition_quarter, 1, 4) AS INTEGER) AS yr,
                SUM(orig_upb)::DOUBLE AS st_upb
            FROM loans
            WHERE acquisition_quarter <= '{cut_quarter}'
            GROUP BY 1, COALESCE(NULLIF(TRIM(property_state), ''), '<BLANK>')
        ),
        yr_tot AS (
            SELECT yr, SUM(st_upb) AS tot_upb FROM yr_state GROUP BY 1
        ),
        indep_hhi AS (
            SELECT s.yr, SUM(POWER(s.st_upb / t.tot_upb, 2)) AS hhi
            FROM yr_state s
            JOIN yr_tot t ON s.yr = t.yr
            GROUP BY 1
        )
        SELECT MAX(ABS(i.hhi - v.state_balance_hhi))
        FROM vintage_profile v
        FULL OUTER JOIN indep_hhi i ON v.acquisition_year = i.yr
        """
    ).fetchone()[0]
    bal_share_sum = float(sp_totals[3])
    state_ok = (
        int(sp_totals[1]) == int(indep_loans[0])
        and sp_totals[2] == indep_loans[1]
        and abs(bal_share_sum - 100.0) <= SHARE_TOLERANCE_PCT
        and abs(float(sp_totals[4]) - 100.0) <= SHARE_TOLERANCE_PCT
        and int(sp_totals[5]) == 0
        and hhi_diff is not None
        and float(hhi_diff) <= NUMERIC_TOLERANCE
    )
    checks.add(
        "state_balance_shares_add_to_100",
        state_ok,
        f"states={int(sp_totals[0])}, balance_share_sum={bal_share_sum:.6f}%, "
        f"loan_share_sum={float(sp_totals[4]):.6f}%, wilson_bad_bounds={int(sp_totals[5])}, "
        f"max_hhi_diff={float(hhi_diff):.2e}",
    )

    # Check 3: every era has a PSI row per field, PSI >= 0, and independent SQL PSI recomputation matches
    # Recompute categorical and credit_score band PSI directly from loans SQL without using accumulators
    all_fields = PSI_NUMERIC_FIELDS + PSI_CATEGORICAL_FIELDS
    expected_era_rows = len(era_list) * len(all_fields)
    era_stats = con.execute(
        f"""
        SELECT
            COUNT(*),
            COUNT(DISTINCT (era, field)),
            MIN(psi),
            MAX(ABS(psi)) FILTER (WHERE era = ?),
            COUNT(*) FILTER (WHERE field_type = 'numeric_decile' AND band_count <> {NUMERIC_PSI_BANDS})
        FROM era_stability
        """,
        [reference_era],
    ).fetchone()

    era_case_sql = "CASE " + " ".join(
        f"WHEN CAST(SUBSTR(acquisition_quarter, 1, 4) AS INTEGER) BETWEEN {s} AND {e} THEN '{name}'"
        for name, s, e in era_list
    ) + " ELSE 'other' END"

    era_ok = (
        int(era_stats[0]) == expected_era_rows
        and int(era_stats[1]) == expected_era_rows
        and era_stats[2] is not None
        and float(era_stats[2]) >= 0.0
        and float(era_stats[3]) <= NUMERIC_TOLERANCE
        and int(era_stats[4]) == 0
    )
    checks.add(
        "era_stability_coverage_and_nonnegative",
        era_ok,
        f"rows={int(era_stats[0])}/{expected_era_rows} ({len(era_list)} eras x {len(all_fields)} fields), "
        f"min_psi={float(era_stats[2]):.6f}, ref_max_psi={float(era_stats[3]):.2e}",
    )
    check_psi_against_sql(con, era_case_sql, era_list, reference_era, cut_quarter, checks)

    # Check 4: active_loans per month equal loan_months rows per month up to data_cut_month
    # Run an independent second query directly over loan_months grouped by reporting_month
    active_cmp = con.execute(
        """
        WITH indep AS (
            SELECT
                CAST(DATE_TRUNC('month', reporting_period) AS DATE) AS reporting_month,
                COUNT(*) AS lm_rows,
                CAST(COALESCE(SUM(current_upb), 0) AS DECIMAL(18, 2)) AS lm_upb
            FROM loan_months
            WHERE DATE_TRUNC('month', reporting_period) <= ?
            GROUP BY 1
        )
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE a.reporting_month IS NULL OR i.reporting_month IS NULL),
            COUNT(*) FILTER (WHERE a.active_loans IS DISTINCT FROM i.lm_rows),
            COUNT(*) FILTER (WHERE a.total_current_upb IS DISTINCT FROM i.lm_upb),
            COALESCE(SUM(a.active_loans), 0),
            COALESCE(SUM(i.lm_rows), 0)
        FROM active_loans_by_month a
        FULL OUTER JOIN indep i ON a.reporting_month = i.reporting_month
        """,
        [cutoff_date],
    ).fetchone()
    active_ok = (
        int(active_cmp[0]) > 0
        and int(active_cmp[1]) == 0
        and int(active_cmp[2]) == 0
        and int(active_cmp[3]) == 0
    )
    checks.add(
        "active_loans_equal_loan_months_per_month",
        active_ok,
        f"months={int(active_cmp[0])}, missing_months={int(active_cmp[1])}, "
        f"count_mismatches={int(active_cmp[2])}, upb_mismatches={int(active_cmp[3])}, "
        f"total_loan_months={int(active_cmp[4]):,}",
    )

    # Check 5: origination months match economy_monthly and annual macro averages match direct SQL
    # Join loans directly to economy_monthly and compare against vintage_profile columns
    eco_cmp = con.execute(
        f"""
        WITH indep AS (
            SELECT
                CAST(SUBSTR(l.acquisition_quarter, 1, 4) AS INTEGER) AS yr,
                COUNT(*) FILTER (WHERE e.period IS NULL) AS unmatched_months,
                AVG(e.federal_funds_rate_pct)::DOUBLE AS avg_ff,
                AVG(e.unemployment_rate_pct)::DOUBLE AS avg_ur
            FROM loans l
            LEFT JOIN economy_monthly e
              ON CAST(DATE_TRUNC('month', l.orig_date) AS DATE) = e.period
            WHERE l.acquisition_quarter <= '{cut_quarter}'
            GROUP BY 1
        )
        SELECT
            COALESCE(SUM(i.unmatched_months), 0),
            MAX(ABS(i.avg_ff - v.fed_funds_rate_at_orig_pct)),
            MAX(ABS(i.avg_ur - v.unemployment_rate_at_orig_pct))
        FROM vintage_profile v
        JOIN indep i ON v.acquisition_year = i.yr
        """
    ).fetchone()
    eco_ok = (
        int(eco_cmp[0]) == 0
        and float(eco_cmp[1]) <= NUMERIC_TOLERANCE
        and float(eco_cmp[2]) <= NUMERIC_TOLERANCE
    )
    checks.add(
        "vintage_economy_join_and_averages",
        eco_ok,
        f"unmatched_orig_months={int(eco_cmp[0])}, "
        f"max_fed_funds_diff={float(eco_cmp[1]):.2e}, max_unemp_diff={float(eco_cmp[2]):.2e}",
    )
    check_profiles_against_sql(con, cut_quarter, checks)


def export_csv(con, query: str, csv_path: Path) -> Path:
    # Export a DuckDB query result to a UTF-8 CSV file with column headers
    # Fetch all ordered rows from the committed table and write via csv.writer
    cursor = con.execute(query)
    headers = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return csv_path


def style_axes(ax) -> None:
    # Apply standard clean chart styling with white background and no top/right spines
    # Remove top and right borders and configure subtle horizontal gridlines
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.7)
    ax.set_axisbelow(True)


def plot_underwriting_by_vintage(con, sample: bool, output_dir: Path) -> Path:
    # Plot annual underwriting distributions, macro rates, and mature provisional bad rates
    # Show P10-P90 bands and medians across 2000-2025 with era shading and direct labels
    rows = con.execute(
        """
        SELECT
            acquisition_year,
            loans,
            credit_score_p10, credit_score_p50, credit_score_p90,
            orig_ltv_p10, orig_ltv_p50, orig_ltv_p90,
            dti_p10, dti_p50, dti_p90,
            note_rate_p10, note_rate_p50, note_rate_p90,
            orig_upb_p10, orig_upb_p50, orig_upb_p90,
            mature_loans,
            provisional_bad_rate,
            fed_funds_rate_at_orig_pct,
            unemployment_rate_at_orig_pct
        FROM vintage_profile
        ORDER BY acquisition_year
        """
    ).fetchall()

    years = [r[0] for r in rows]
    cs_p10, cs_p50, cs_p90 = [r[2] for r in rows], [r[3] for r in rows], [r[4] for r in rows]
    ltv_p10, ltv_p50, ltv_p90 = [r[5] for r in rows], [r[6] for r in rows], [r[7] for r in rows]
    dti_p10, dti_p50, dti_p90 = [r[8] for r in rows], [r[9] for r in rows], [r[10] for r in rows]
    rate_p10, rate_p50, rate_p90 = [r[11] for r in rows], [r[12] for r in rows], [r[13] for r in rows]
    upb_p10 = [r[14] / 1000.0 for r in rows]
    upb_p50 = [r[15] / 1000.0 for r in rows]
    upb_p90 = [r[16] / 1000.0 for r in rows]
    fed_funds = [r[19] for r in rows]
    unemp = [r[20] for r in rows]

    # Exclude cohorts with <50% mature observation so recent censored windows do not skew the line
    # Keep mature bad rates as percentages and annotate incomplete cohorts clearly
    mature_yrs = []
    mature_bad_pct = []
    for r in rows:
        tot_loans = r[1]
        mat_loans = r[17]
        if tot_loans > 0 and (mat_loans / tot_loans) >= 0.50 and r[18] is not None:
            mature_yrs.append(r[0])
            mature_bad_pct.append(r[18] * 100.0)

    fig, axes = plt.subplots(3, 2, figsize=(13.5, 10.5), sharex=True)
    fig.patch.set_facecolor("white")

    era_highlights = [
        (2004, 2006, "#fff4e6", "Boom"),
        (2007, 2009, "#fdecec", "Crisis"),
        (2020, 2021, "#eef6ff", "Pandemic"),
        (2022, 2025, "#f3efff", "Rate rises"),
    ]
    for ax in axes.flat:
        style_axes(ax)
        for s_yr, e_yr, color, _ in era_highlights:
            ax.axvspan(s_yr - 0.5, e_yr + 0.5, color=color, alpha=0.8, zorder=0)

    def plot_band(ax, x_vals, p10, p50, p90, color, title_txt, ylabel_txt, fmt_fn):
        # Draw P10-P90 shaded range, median line, and direct start/peak/end annotations
        # Keep labels legible without overlapping by offsetting peak vs latest values
        ax.fill_between(x_vals, p10, p90, color=color, alpha=0.18, label="10th–90th pct")
        ax.plot(x_vals, p50, color=color, linewidth=2.1, marker="o", markersize=3.2)
        ax.set_title(title_txt, fontsize=10, fontweight="bold", loc="left", color="#1a1a1a")
        ax.set_ylabel(ylabel_txt, fontsize=9, color="#333333")
        ax.annotate(
            fmt_fn(p50[0]),
            (x_vals[0], p50[0]),
            textcoords="offset points",
            xytext=(-4, 7),
            fontsize=8,
            fontweight="bold",
            color=color,
        )
        ax.annotate(
            fmt_fn(p50[-1]),
            (x_vals[-1], p50[-1]),
            textcoords="offset points",
            xytext=(4, 0),
            va="center",
            fontsize=8,
            fontweight="bold",
            color=color,
        )

    plot_band(
        axes[0, 0], years, cs_p10, cs_p50, cs_p90, "#1f5a8a",
        "Credit score at origination", "FICO score", lambda v: f"{v:.0f}"
    )
    cs_min_idx = min(range(len(years)), key=lambda i: cs_p50[i])
    cs_max_idx = max(range(len(years)), key=lambda i: cs_p50[i])
    if cs_min_idx not in (0, len(years) - 1):
        axes[0, 0].annotate(
            f"{years[cs_min_idx]}: {cs_p50[cs_min_idx]:.0f}",
            (years[cs_min_idx], cs_p50[cs_min_idx]),
            textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#1f5a8a",
        )
    if cs_max_idx not in (0, len(years) - 1):
        axes[0, 0].annotate(
            f"{years[cs_max_idx]}: {cs_p50[cs_max_idx]:.0f}",
            (years[cs_max_idx], cs_p50[cs_max_idx]),
            textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1f5a8a",
        )

    # Panel 2: Note rate vs federal funds rate at origination
    # Overlay fed funds as a dashed charcoal series to link mortgage pricing to policy rates
    plot_band(
        axes[0, 1], years, rate_p10, rate_p50, rate_p90, "#0b7a75",
        "Note rate vs federal funds rate (%)", "Rate (%)", lambda v: f"{v:.2f}%"
    )
    axes[0, 1].plot(years, fed_funds, color="#444444", linewidth=1.6, linestyle="--")
    axes[0, 1].annotate(
        f"Fed funds {fed_funds[-1]:.2f}%",
        (years[-1], fed_funds[-1]),
        textcoords="offset points", xytext=(4, -2), va="center", fontsize=7.8, color="#444444",
    )
    axes[0, 1].text(2009.5, max(rate_p90) * 0.92, "Dashed: Fed funds", fontsize=8, color="#444444")

    plot_band(
        axes[1, 0], years, ltv_p10, ltv_p50, ltv_p90, "#7b4b94",
        "Original loan-to-value (%)", "LTV (%)", lambda v: f"{v:.0f}%"
    )
    plot_band(
        axes[1, 1], years, dti_p10, dti_p50, dti_p90, "#b85d19",
        "Debt-to-income ratio (%)", "DTI (%)", lambda v: f"{v:.0f}%"
    )
    plot_band(
        axes[2, 0], years, upb_p10, upb_p50, upb_p90, "#2f6b2f",
        "Original loan balance ($ thousands)", "UPB ($k)", lambda v: f"${v:.0f}k"
    )

    # Panel 6: Mature provisional 24-month bad rate (%) alongside origination unemployment (%)
    # Keep mature bad rate on the left axis and dashed unemployment rate on a clean right axis
    ax_bad = axes[2, 1]
    ax_bad.plot(mature_yrs, mature_bad_pct, color="#a61c1c", linewidth=2.1, marker="o", markersize=3.2)
    ax_bad.set_title(
        "Provisional 24m bad rate (mature) & unemployment",
        fontsize=10, fontweight="bold", loc="left", color="#1a1a1a",
    )
    ax_bad.set_ylabel("24m bad rate (%)", fontsize=9, color="#a61c1c")
    peak_bad_idx = max(range(len(mature_bad_pct)), key=lambda i: mature_bad_pct[i])
    ax_bad.annotate(
        f"Peak {mature_yrs[peak_bad_idx]}: {mature_bad_pct[peak_bad_idx]:.1f}%",
        (mature_yrs[peak_bad_idx], mature_bad_pct[peak_bad_idx]),
        textcoords="offset points", xytext=(6, 4), fontsize=8, fontweight="bold", color="#a61c1c",
    )
    ax_bad.annotate(
        f"{mature_yrs[-1]}: {mature_bad_pct[-1]:.2f}%",
        (mature_yrs[-1], mature_bad_pct[-1]),
        textcoords="offset points", xytext=(5, 4), ha="left", fontsize=8, fontweight="bold", color="#a61c1c",
    )
    ax_ur = ax_bad.twinx()
    ax_ur.spines["top"].set_visible(False)
    ax_ur.plot(years, unemp, color="#666666", linewidth=1.4, linestyle="--")
    ax_ur.set_ylabel("Unemployment (%)", fontsize=8.5, color="#555555")
    ax_ur.tick_params(axis="y", colors="#555555", labelsize=8)
    ax_bad.text(
        2024.0, max(mature_bad_pct) * 0.85,
        "2024–25\nimmature", fontsize=7.5, color="#666666", ha="center",
    )

    for ax in axes[2, :]:
        ax.set_xticks(range(2000, 2026, 5))
        ax.set_xlim(1999.2, 2026.8)
    for ax in axes.flat:
        ax.set_xlim(1999.2, 2026.8)

    pre_08_fico = sum(cs_p50[i] for i, y in enumerate(years) if y <= 2007) / 8.0
    post_09_fico = sum(cs_p50[i] for i, y in enumerate(years) if y >= 2009) / (len(years) - 9)
    mode_label = "sample" if sample else "full"
    fig.suptitle(
        f"Median FICO jumped from ~{pre_08_fico:.0f} (2000–2007) to ~{post_09_fico:.0f} (2009–2025) as rates swung from {max(rate_p50):.2f}% to {min(rate_p50):.2f}% and back",
        fontsize=11.5, fontweight="bold", x=0.04, y=0.975, ha="left", color="#1a1a1a",
    )
    fig.text(
        0.04, 0.948,
        f"Annual underwriting medians with 10th–90th percentile bands, macro rates at origination, and mature provisional bad rates ({mode_label} database)",
        fontsize=9.2, ha="left", color="#555555",
    )
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.935])
    out_path = output_dir / "underwriting_by_vintage.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def plot_active_loans_by_month(con, sample: bool, cut_month: str, output_dir: Path) -> Path:
    # Plot monthly active loan counts and total current UPB up to data_cut_month
    # Scale UPB to billions or trillions dynamically so axis ticks stay clean across modes
    rows = con.execute(
        """
        SELECT reporting_month, active_loans, CAST(total_current_upb AS DOUBLE)
        FROM active_loans_by_month
        ORDER BY reporting_month
        """
    ).fetchall()

    months = [r[0] for r in rows]
    counts = [r[1] for r in rows]
    upb_raw = [r[2] for r in rows]

    max_count = max(counts)
    count_scale, count_unit = (1e6, "millions") if max_count >= 1e6 else (1e3, "thousands")
    scaled_counts = [c / count_scale for c in counts]

    max_upb = max(upb_raw)
    upb_scale, upb_unit = (1e12, "$ trillions") if max_upb >= 1e12 else (1e9, "$ billions")
    scaled_upb = [u / upb_scale for u in upb_raw]

    peak_cnt_idx = max(range(len(months)), key=lambda i: scaled_counts[i])
    peak_upb_idx = max(range(len(months)), key=lambda i: scaled_upb[i])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True)
    fig.patch.set_facecolor("white")

    for ax in (ax1, ax2):
        style_axes(ax)
        ax.axvspan(date(2007, 1, 1), date(2009, 12, 31), color="#fdecec", alpha=0.85, zorder=0)
        ax.axvspan(date(2020, 1, 1), date(2021, 12, 31), color="#eef6ff", alpha=0.85, zorder=0)

    ax1.plot(months, scaled_counts, color="#1f5a8a", linewidth=2.0)
    ax1.fill_between(months, 0, scaled_counts, color="#1f5a8a", alpha=0.12)
    ax1.set_ylabel(f"Active loans ({count_unit})", fontsize=9.5, color="#1a1a1a")
    ax1.annotate(
        f"Peak {months[peak_cnt_idx].strftime('%Y-%m')}: {scaled_counts[peak_cnt_idx]:.2f}",
        (months[peak_cnt_idx], scaled_counts[peak_cnt_idx]),
        textcoords="offset points", xytext=(-10, 7), ha="right", fontsize=8.5, fontweight="bold", color="#1f5a8a",
    )
    ax1.annotate(
        f"{months[-1].strftime('%Y-%m')}: {scaled_counts[-1]:.2f}",
        (months[-1], scaled_counts[-1]),
        textcoords="offset points", xytext=(-6, -13), ha="right", fontsize=8.5, fontweight="bold", color="#1f5a8a",
    )

    ax2.plot(months, scaled_upb, color="#0b7a75", linewidth=2.0)
    ax2.fill_between(months, 0, scaled_upb, color="#0b7a75", alpha=0.12)
    ax2.set_ylabel(f"Total current UPB ({upb_unit})", fontsize=9.5, color="#1a1a1a")
    ax2.annotate(
        f"Peak {months[peak_upb_idx].strftime('%Y-%m')}: {scaled_upb[peak_upb_idx]:.2f}",
        (months[peak_upb_idx], scaled_upb[peak_upb_idx]),
        textcoords="offset points", xytext=(-10, 7), ha="right", fontsize=8.5, fontweight="bold", color="#0b7a75",
    )
    ax2.annotate(
        f"{months[-1].strftime('%Y-%m')}: {scaled_upb[-1]:.2f}",
        (months[-1], scaled_upb[-1]),
        textcoords="offset points", xytext=(-6, -13), ha="right", fontsize=8.5, fontweight="bold", color="#0b7a75",
    )
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    mode_label = "sample" if sample else "full"
    fig.suptitle(
        f"Active book peaked at {scaled_counts[peak_cnt_idx]:.2f} ({count_unit}) loans in {months[peak_cnt_idx].strftime('%Y-%m')} and {scaled_upb[peak_upb_idx]:.2f} ({upb_unit}) UPB in {months[peak_upb_idx].strftime('%Y-%m')}",
        fontsize=11, fontweight="bold", x=0.06, y=0.965, ha="left", color="#1a1a1a",
    )
    fig.text(
        0.06, 0.93,
        f"Monthly active loans and total current_upb from {months[0].strftime('%Y-%m')} through {cut_month} ({mode_label} database; shaded: 2007–09 Crisis, 2020–21 Pandemic)",
        fontsize=9, ha="left", color="#555555",
    )
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.91])
    out_path = output_dir / "active_loans_by_month.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def plot_bad_rate_by_state(con, sample: bool, output_dir: Path) -> Path:
    # Plot provisional 24-month bad rates with 95% Wilson intervals across property states
    # Sort states by provisional bad rate and highlight >=2% balance share states in dark blue
    rows = con.execute(
        """
        SELECT
            property_state,
            loans,
            balance_share_pct,
            mature_loans,
            bad_loans,
            provisional_bad_rate,
            wilson_ci_low,
            wilson_ci_high
        FROM state_profile
        WHERE mature_loans > 0
        ORDER BY provisional_bad_rate ASC, balance_share_pct DESC
        """
    ).fetchall()

    tot_mature = sum(r[3] for r in rows)
    tot_bad = sum(r[4] for r in rows)
    overall_pct = (tot_bad / tot_mature * 100.0) if tot_mature > 0 else 0.0

    states = [r[0] for r in rows]
    bal_shares = [r[2] for r in rows]
    rates_pct = [r[5] * 100.0 for r in rows]
    lows_pct = [r[6] * 100.0 for r in rows]
    highs_pct = [r[7] * 100.0 for r in rows]

    fig, ax = plt.subplots(figsize=(10.5, 13.5))
    fig.patch.set_facecolor("white")
    style_axes(ax)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.7)
    ax.grid(axis="y", visible=False)

    y_pos = list(range(len(states)))
    max_high = max(highs_pct)

    ax.axvline(overall_pct, color="#555555", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(
        overall_pct + max_high * 0.01, len(states) + 0.15,
        f"Portfolio avg: {overall_pct:.2f}%",
        fontsize=8.5, fontweight="bold", color="#444444", va="bottom",
    )

    for idx, (st, share, rate, lo, hi) in enumerate(
        zip(states, bal_shares, rates_pct, lows_pct, highs_pct)
    ):
        is_major = share >= 2.0
        color = "#1f5a8a" if is_major else "#7a869a"
        lw = 1.8 if is_major else 1.1
        ms = 5.5 if is_major else 4.0
        ax.plot([lo, hi], [idx, idx], color=color, linewidth=lw, alpha=0.85, zorder=2)
        ax.plot(rate, idx, marker="o", color=color, markersize=ms, zorder=3)
        ax.text(
            hi + max_high * 0.015, idx,
            f"{rate:.2f}% ({share:.1f}% bal)",
            va="center", ha="left",
            fontsize=7.3,
            fontweight="bold" if is_major else "normal",
            color="#1a1a1a" if is_major else "#555555",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(states, fontsize=8.0, color="#1a1a1a")
    ax.set_xlabel("Provisional 24-month bad rate (%) with 95% Wilson interval", fontsize=9.5, color="#1a1a1a")
    ax.set_xlim(-0.1, max_high * 1.28)
    ax.set_ylim(-0.8, len(states) + 1.0)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))

    major_rows = [r for r in rows if r[2] >= 2.0]
    if major_rows:
        highest_major = max(major_rows, key=lambda r: r[5])
        lowest_major = min(major_rows, key=lambda r: r[5])
        finding_title = (
            f"Among major states (>=2% balance), {highest_major[0]} ({highest_major[5]*100:.2f}%) leads "
            f"provisional bad rate while {lowest_major[0]} ({lowest_major[5]*100:.2f}%) is lowest"
        )
    else:
        finding_title = f"State provisional 24-month bad rates cluster around the {overall_pct:.2f}% portfolio average"

    mode_label = "sample" if sample else "full"
    fig.suptitle(
        finding_title,
        fontsize=11, fontweight="bold", x=0.05, y=0.98, ha="left", color="#1a1a1a",
    )
    fig.text(
        0.05, 0.96,
        f"95% Wilson intervals by property_state ({mode_label} database; dark blue = states >=2% balance share; early screening outcome)",
        fontsize=8.8, ha="left", color="#555555",
    )
    fig.tight_layout(rect=[0.02, 0.01, 0.98, 0.95])
    out_path = output_dir / "bad_rate_by_state.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def print_summary(
    sample: bool,
    pre_scan: dict,
    vintage_rows: list[tuple],
    era_rows: list[tuple],
    state_rows: list[tuple],
    active_rows: list[tuple],
) -> None:
    # Print concise database mode, row counts, and control totals before check lines
    # Avoid dumping tables while reporting key totals across all four built tables
    mode = "sample" if sample else "full"
    tot_upb = sum(float(r[3]) for r in vintage_rows)
    tot_active_months = len(active_rows)
    peak_active = max(active_rows, key=lambda r: r[2])
    print(f"Database: {mode}")
    print(
        f"Control totals: loans={pre_scan['loans_total']:,} (in data cut: {sum(r[2] for r in vintage_rows):,}), "
        f"orig_upb=${tot_upb:,.2f}, "
        f"vintage_years={len(vintage_rows)}, era_psi_rows={len(era_rows)}, "
        f"states={len(state_rows)}, active_months={tot_active_months} "
        f"(peak {peak_active[1]}={peak_active[2]:,})"
    )


def main() -> None:
    # Build vintage, era stability, state, and monthly active tables, validate, and export outputs
    # Execute all writes, independent checks, and run_log inside one committing transaction
    args = parse_args()
    config = settings()
    cutoff_date = data_cut_date(config)
    cut_month = config["data"]["data_cut_month"]
    reference_era, era_list = parse_eras(config)
    cut_quarter = f"{cutoff_date.year}Q{(cutoff_date.month - 1) // 3 + 1}"
    # Eras starting after the cut have no loans; drop them so PSI never compares against an empty era
    era_list = [era for era in era_list if era[1] <= cutoff_date.year]
    if reference_era not in {name for name, _, _ in era_list}:
        raise ValueError(f"Reference era '{reference_era}' starts after data_cut_month {cut_month}")
    checks = Checks()

    stage_dir = Path(__file__).resolve().parents[1]
    mode_folder = "sample" if args.sample else "full"
    output_dir = stage_dir / "outputs" / mode_folder
    output_dir.mkdir(parents=True, exist_ok=True)

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            pre_scan = pre_scan_whole_tables(con, cutoff_date)
            # Loans acquired after the data cut are not known at the cut, so keep quarters up to the cut's quarter
            quarters = [q for q in pre_scan["quarters"] if q <= cut_quarter]

            vintage_rows = collect_vintage_profile(con, quarters, era_list)
            era_rows, _ = collect_era_stability(
                con, quarters, reference_era, era_list
            )
            state_rows = collect_state_profile(con, quarters)
            active_rows, within_quarter_dups = collect_active_loans_by_month(
                con, quarters, cutoff_date
            )

            write_tables(con, vintage_rows, era_rows, state_rows, active_rows)
            print_summary(
                args.sample, pre_scan, vintage_rows, era_rows, state_rows, active_rows
            )

            run_checks(
                con,
                pre_scan,
                within_quarter_dups,
                era_list,
                reference_era,
                cutoff_date,
                cut_quarter,
                checks,
            )
            if checks.passed < checks.total:
                checks.finish()

            record_run(con, "1.10", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted table writes if any check failed or an error was raised
            # Ensure partial outputs never persist in the DuckDB database
            if not committed:
                con.execute("ROLLBACK")

        checks.finish()

        csv_paths = [
            export_csv(
                con,
                "SELECT * FROM vintage_profile ORDER BY acquisition_year",
                output_dir / "vintage_profile.csv",
            ),
            export_csv(
                con,
                "SELECT * FROM era_stability ORDER BY era_start_year, field",
                output_dir / "era_stability.csv",
            ),
            export_csv(
                con,
                "SELECT * FROM state_profile ORDER BY orig_upb_total DESC, property_state",
                output_dir / "state_profile.csv",
            ),
            export_csv(
                con,
                "SELECT * FROM active_loans_by_month ORDER BY reporting_month",
                output_dir / "active_loans_by_month.csv",
            ),
        ]
        png_paths = [
            plot_underwriting_by_vintage(con, args.sample, output_dir),
            plot_active_loans_by_month(con, args.sample, cut_month, output_dir),
            plot_bad_rate_by_state(con, args.sample, output_dir),
        ]
        for path in csv_paths + png_paths:
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        # Close the DuckDB connection cleanly so file locks are always released
        # Execute close inside finally regardless of success or failure
        con.close()


if __name__ == "__main__":
    main()
