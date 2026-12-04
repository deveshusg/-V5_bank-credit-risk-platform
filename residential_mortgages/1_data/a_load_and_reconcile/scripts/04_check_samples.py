import argparse
import csv
import math
from pathlib import Path
import sys

# Add the repository root to the import path when running this script directly
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, connect, record_run, settings

EXPECTED_QUARTERS = 104
EXPECTED_FULL_LOANS = 57_597_528
EXPECTED_SAMPLE_LOANS = 17_275
EXPECTED_SUBSET_ROUNDED = round(0.10 * EXPECTED_FULL_LOANS)
EXPECTED_SUBSET_STORED = 5_759_759

SAMPLE_SHARE_MIN_PCT = 0.02
SAMPLE_SHARE_MAX_PCT = 0.05
SUBSET_SHARE_MIN_PCT = 9.0
SUBSET_SHARE_MAX_PCT = 11.0

PSI_FLOOR = 1e-6
PSI_PASS_MAX = 0.10
PSI_WARN_MAX = 0.25

NUMERIC_FIELDS = ["credit_score", "orig_ltv", "dti", "note_rate", "orig_upb"]
CATEGORICAL_FIELDS = ["occupancy", "loan_purpose", "property_state"]


def parse_args() -> argparse.Namespace:
    # Parse command line arguments for the sample verification script
    # Provide standard CLI help output with no sample flag required
    parser = argparse.ArgumentParser(
        description="Verify sample database and 10% development subset against the full database."
    )
    return parser.parse_args()


def psi_status(psi_value: float) -> str:
    # Map a population stability index value to its traffic-light check status
    # Return PASS below 0.10, WARN up to 0.25, and FAIL above 0.25
    if psi_value < PSI_PASS_MAX:
        return "PASS"
    if psi_value <= PSI_WARN_MAX:
        return "WARN"
    return "FAIL"


def compute_psi(full_counts: list[int], sample_counts: list[int]) -> float:
    # Calculate population stability index across aligned bands without dropping empty bands
    # Floor every band share at PSI_FLOOR before summing (s - f) * ln(s / f)
    # zip would silently drop unmatched bands, so require aligned lists
    if len(full_counts) != len(sample_counts):
        raise ValueError(f"PSI bands not aligned: {len(full_counts)} vs {len(sample_counts)}")
    full_total = sum(full_counts)
    sample_total = sum(sample_counts)
    if full_total == 0 or sample_total == 0:
        return float("nan")
    psi = 0.0
    for f_count, s_count in zip(full_counts, sample_counts):
        f_share = max(f_count / full_total, PSI_FLOOR)
        s_share = max(s_count / sample_total, PSI_FLOOR)
        psi += (s_share - f_share) * math.log(s_share / f_share)
    return psi


def check_origination_match(
    con, checks: Checks, rows: list[tuple]
) -> tuple[int, int]:
    # Verify every sample loan_id exists in full loans and all origination columns match
    # Compare each sample column to full_db.loans using IS DISTINCT FROM in one scan
    missing_in_full = con.execute(
        """
        SELECT COUNT(*)
        FROM loans s
        LEFT JOIN full_db.loans f ON s.loan_id = f.loan_id
        WHERE f.loan_id IS NULL
        """
    ).fetchone()[0]
    rows.append(
        (
            "sample",
            "loan_id",
            "missing_in_full",
            0.0,
            float(missing_in_full),
            float(missing_in_full),
            "PASS" if missing_in_full == 0 else "FAIL",
        )
    )

    # List all non-key origination columns in loans and count per-column mismatches
    # Build one aggregate query with COUNT(*) FILTER per column across joined loans
    orig_cols = [
        row[0]
        for row in con.execute("DESCRIBE loans").fetchall()
        if row[0] != "loan_id"
    ]
    filter_exprs = ", ".join(
        f'COUNT(*) FILTER (WHERE s."{col}" IS DISTINCT FROM f."{col}")'
        for col in orig_cols
    )
    mismatch_counts = con.execute(
        f"""
        SELECT {filter_exprs}
        FROM loans s
        JOIN full_db.loans f ON s.loan_id = f.loan_id
        """
    ).fetchone()

    # Append one sample_checks row per origination column and compute total mismatches
    # Mark PASS when zero loans differ on that column and FAIL otherwise
    total_col_mismatches = 0
    for col, count in zip(orig_cols, mismatch_counts):
        total_col_mismatches += count
        rows.append(
            (
                "sample",
                col,
                "origination_mismatch_count",
                0.0,
                float(count),
                float(count),
                "PASS" if count == 0 else "FAIL",
            )
        )

    # Record overall loan presence and origination column match checks
    # Pass only when zero sample loans are missing and zero column values differ
    sample_count = con.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
    checks.add(
        "sample_loans_in_full",
        sample_count == EXPECTED_SAMPLE_LOANS and missing_in_full == 0,
        f"sample_loans={sample_count:,}, missing_in_full={missing_in_full}",
    )
    checks.add(
        "sample_origination_columns_match",
        total_col_mismatches == 0,
        f"columns_checked={len(orig_cols)}, total_column_mismatches={total_col_mismatches}",
    )
    return sample_count, total_col_mismatches


def check_sample_loan_months(
    con, data_cut_month: str, checks: Checks, rows: list[tuple]
) -> tuple[int, int]:
    # Compare per-loan monthly history in sample loan_months against the full parquet view
    # Filter full_db.loan_months by sample loan_ids and reporting_period <= data_cut_month
    stats = con.execute(
        """
        WITH sample_ids AS (
            SELECT loan_id FROM loans
        ),
        sample_agg AS (
            SELECT
                loan_id,
                COUNT(*) AS month_count,
                MIN(reporting_period) AS first_period,
                MAX(reporting_period) AS last_period,
                CAST(SUM(current_upb) AS DECIMAL(18, 2)) AS sum_upb
            FROM loan_months
            WHERE date_trunc('month', reporting_period) <= CAST(? || '-01' AS DATE)
            GROUP BY loan_id
        ),
        full_agg AS (
            SELECT
                loan_id,
                COUNT(*) AS month_count,
                MIN(reporting_period) AS first_period,
                MAX(reporting_period) AS last_period,
                CAST(SUM(current_upb) AS DECIMAL(18, 2)) AS sum_upb
            FROM full_db.loan_months
            WHERE loan_id IN (SELECT loan_id FROM sample_ids)
              AND date_trunc('month', reporting_period) <= CAST(? || '-01' AS DATE)
            GROUP BY loan_id
        )
        SELECT
            COUNT(*) FILTER (WHERE s.loan_id IS NOT NULL),
            COUNT(*) FILTER (WHERE f.loan_id IS NOT NULL),
            COALESCE(SUM(s.month_count), 0),
            COALESCE(SUM(f.month_count), 0),
            COALESCE(SUM(s.sum_upb), CAST(0 AS DECIMAL(18, 2))),
            COALESCE(SUM(f.sum_upb), CAST(0 AS DECIMAL(18, 2))),
            COUNT(*) FILTER (WHERE s.month_count IS DISTINCT FROM f.month_count),
            COUNT(*) FILTER (WHERE s.first_period IS DISTINCT FROM f.first_period),
            COUNT(*) FILTER (WHERE s.last_period IS DISTINCT FROM f.last_period),
            COUNT(*) FILTER (WHERE s.sum_upb IS DISTINCT FROM f.sum_upb)
        FROM sample_agg s
        FULL OUTER JOIN full_agg f ON s.loan_id = f.loan_id
        """,
        [data_cut_month, data_cut_month],
    ).fetchone()

    (
        sample_loans,
        full_loans,
        sample_months,
        full_months,
        sample_upb,
        full_upb,
        count_mismatches,
        first_mismatches,
        last_mismatches,
        upb_mismatches,
    ) = stats

    # Record monthly history control totals and per-loan mismatch counts in sample_checks
    # Compare counts, total UPB, and all four per-loan consistency measures
    rows.extend(
        [
            (
                "sample",
                "loan_months",
                "loans_compared",
                float(full_loans),
                float(sample_loans),
                float(sample_loans - full_loans),
                "PASS" if sample_loans == full_loans == EXPECTED_SAMPLE_LOANS else "FAIL",
            ),
            (
                "sample",
                "loan_months",
                "total_months",
                float(full_months),
                float(sample_months),
                float(sample_months - full_months),
                "PASS" if sample_months == full_months else "FAIL",
            ),
            (
                "sample",
                "loan_months",
                "total_current_upb",
                float(full_upb),
                float(sample_upb),
                float(sample_upb - full_upb),
                "PASS" if sample_upb == full_upb else "FAIL",
            ),
            (
                "sample",
                "loan_months",
                "month_count_mismatches",
                0.0,
                float(count_mismatches),
                float(count_mismatches),
                "PASS" if count_mismatches == 0 else "FAIL",
            ),
            (
                "sample",
                "loan_months",
                "first_reporting_period_mismatches",
                0.0,
                float(first_mismatches),
                float(first_mismatches),
                "PASS" if first_mismatches == 0 else "FAIL",
            ),
            (
                "sample",
                "loan_months",
                "last_reporting_period_mismatches",
                0.0,
                float(last_mismatches),
                float(last_mismatches),
                "PASS" if last_mismatches == 0 else "FAIL",
            ),
            (
                "sample",
                "loan_months",
                "sum_current_upb_mismatches",
                0.0,
                float(upb_mismatches),
                float(upb_mismatches),
                "PASS" if upb_mismatches == 0 else "FAIL",
            ),
        ]
    )

    # Add the consolidated sample_loan_months_match check to Checks
    # Require zero mismatches across months count, boundary dates, and UPB sum
    all_match = (
        sample_loans == full_loans == EXPECTED_SAMPLE_LOANS
        and sample_months == full_months
        and sample_upb == full_upb
        and count_mismatches == 0
        and first_mismatches == 0
        and last_mismatches == 0
        and upb_mismatches == 0
    )
    checks.add(
        "sample_loan_months_match",
        all_match,
        f"loans={sample_loans:,}, loan_months={sample_months:,}, "
        f"count_mism={count_mismatches}, first_mism={first_mismatches}, "
        f"last_mism={last_mismatches}, upb_mism={upb_mismatches}",
    )
    return sample_months, full_months


def check_sample_stratification(
    con, checks: Checks, rows: list[tuple]
) -> None:
    # Verify quarterly stratification coverage and sampling rate for the sample database
    # Join quarterly loan counts between full_db.loans and sample loans
    quarter_rows = con.execute(
        """
        WITH full_q AS (
            SELECT acquisition_quarter, COUNT(*) AS full_n
            FROM full_db.loans
            GROUP BY acquisition_quarter
        ),
        sample_q AS (
            SELECT acquisition_quarter, COUNT(*) AS sample_n
            FROM loans
            GROUP BY acquisition_quarter
        )
        SELECT
            f.acquisition_quarter,
            f.full_n,
            COALESCE(s.sample_n, 0) AS sample_n,
            COALESCE(s.sample_n, 0) * 100.0 / f.full_n AS share_pct
        FROM full_q f
        LEFT JOIN sample_q s ON f.acquisition_quarter = s.acquisition_quarter
        ORDER BY f.acquisition_quarter
        """
    ).fetchall()

    quarters_covered = sum(1 for _, _, s_n, _ in quarter_rows if s_n > 0)
    min_loans = min(s_n for _, _, s_n, _ in quarter_rows)
    max_loans = max(s_n for _, _, s_n, _ in quarter_rows)
    shares = [pct for _, _, _, pct in quarter_rows]
    min_pct = min(shares)
    max_pct = max(shares)
    outside = sum(
        1
        for pct in shares
        if pct < SAMPLE_SHARE_MIN_PCT or pct > SAMPLE_SHARE_MAX_PCT
    )

    # Record sample stratification coverage and share bounds in sample_checks
    # Flag share bounds as WARN if any quarter falls outside 0.02% to 0.05%
    rows.extend(
        [
            (
                "sample",
                "acquisition_quarter",
                "quarters_covered",
                float(EXPECTED_QUARTERS),
                float(quarters_covered),
                float(quarters_covered - EXPECTED_QUARTERS),
                "PASS" if quarters_covered == EXPECTED_QUARTERS and min_loans >= 1 else "FAIL",
            ),
            (
                "sample",
                "acquisition_quarter",
                "min_quarter_share_pct",
                0.03,
                min_pct,
                min_pct - 0.03,
                "PASS" if min_pct >= SAMPLE_SHARE_MIN_PCT else "WARN",
            ),
            (
                "sample",
                "acquisition_quarter",
                "max_quarter_share_pct",
                0.03,
                max_pct,
                max_pct - 0.03,
                "PASS" if max_pct <= SAMPLE_SHARE_MAX_PCT else "WARN",
            ),
            (
                "sample",
                "acquisition_quarter",
                "quarters_outside_0.02_to_0.05_pct",
                0.0,
                float(outside),
                float(outside),
                "PASS" if outside == 0 else "WARN",
            ),
        ]
    )

    # Report quarter coverage as PASS/FAIL and out-of-band shares as WARN when needed
    # Emit PASS for sample_stratification_share when all 104 quarters sit inside 0.02%-0.05%
    checks.add(
        "sample_stratification_quarters",
        quarters_covered == EXPECTED_QUARTERS and min_loans >= 1,
        f"quarters={quarters_covered}/{EXPECTED_QUARTERS}, min_loans={min_loans}, max_loans={max_loans}",
    )
    if outside == 0:
        checks.add(
            "sample_stratification_share",
            True,
            f"min_share={min_pct:.4f}%, max_share={max_pct:.4f}%, outside_0.02_to_0.05_pct=0",
        )
    else:
        checks.warn(
            "sample_stratification_share",
            f"{outside}/{EXPECTED_QUARTERS} quarters outside 0.02%-0.05% "
            f"(min={min_pct:.4f}%, max={max_pct:.4f}%)",
        )


def check_development_subset(
    con, checks: Checks, rows: list[tuple]
) -> int:
    # Validate loan_id uniqueness, full-table membership, total count, and quarter shares for the 10% subset
    # Compare development_subset_loans against full_db.loans globally and by acquisition_quarter
    subset_total, distinct_ids, missing_in_loans = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (WHERE loan_id NOT IN (SELECT loan_id FROM full_db.loans))
        FROM full_db.development_subset_loans
        """
    ).fetchone()

    quarter_rows = con.execute(
        """
        WITH full_q AS (
            SELECT acquisition_quarter, COUNT(*) AS full_n
            FROM full_db.loans
            GROUP BY acquisition_quarter
        ),
        subset_q AS (
            SELECT acquisition_quarter, COUNT(*) AS subset_n
            FROM full_db.development_subset_loans
            GROUP BY acquisition_quarter
        )
        SELECT
            f.acquisition_quarter,
            f.full_n,
            COALESCE(d.subset_n, 0) AS subset_n,
            COALESCE(d.subset_n, 0) * 100.0 / f.full_n AS share_pct
        FROM full_q f
        LEFT JOIN subset_q d ON f.acquisition_quarter = d.acquisition_quarter
        ORDER BY f.acquisition_quarter
        """
    ).fetchall()

    quarters_covered = sum(1 for _, _, d_n, _ in quarter_rows if d_n > 0)
    shares = [pct for _, _, _, pct in quarter_rows]
    min_pct = min(shares)
    max_pct = max(shares)
    outside = sum(
        1
        for pct in shares
        if pct < SUBSET_SHARE_MIN_PCT or pct > SUBSET_SHARE_MAX_PCT
    )

    matches_stored = subset_total == EXPECTED_SUBSET_STORED
    matches_rounded = subset_total == EXPECTED_SUBSET_ROUNDED
    count_label = (
        f"matches stored count ({EXPECTED_SUBSET_STORED:,}; "
        f"per-quarter half-up rounding vs global round(0.10*N)={EXPECTED_SUBSET_ROUNDED:,})"
        if matches_stored
        else f"matches global rounded count ({EXPECTED_SUBSET_ROUNDED:,})"
        if matches_rounded
        else f"unexpected count {subset_total:,}"
    )

    # Record 10% subset integrity, count comparison, and quarter share bounds in sample_checks
    # Store comparisons against both stored count and global rounded 10% target
    rows.extend(
        [
            (
                "subset",
                "loan_id",
                "distinct_loan_ids",
                float(subset_total),
                float(distinct_ids),
                float(distinct_ids - subset_total),
                "PASS" if subset_total == distinct_ids else "FAIL",
            ),
            (
                "subset",
                "loan_id",
                "missing_in_full",
                0.0,
                float(missing_in_loans),
                float(missing_in_loans),
                "PASS" if missing_in_loans == 0 else "FAIL",
            ),
            (
                "subset",
                "loan_id",
                "total_vs_rounded_10pct",
                float(EXPECTED_SUBSET_ROUNDED),
                float(subset_total),
                float(subset_total - EXPECTED_SUBSET_ROUNDED),
                "PASS" if (matches_stored or matches_rounded) else "FAIL",
            ),
            (
                "subset",
                "loan_id",
                "total_vs_stored_count",
                float(EXPECTED_SUBSET_STORED),
                float(subset_total),
                float(subset_total - EXPECTED_SUBSET_STORED),
                "PASS" if matches_stored else "FAIL",
            ),
            (
                "subset",
                "acquisition_quarter",
                "quarters_covered",
                float(EXPECTED_QUARTERS),
                float(quarters_covered),
                float(quarters_covered - EXPECTED_QUARTERS),
                "PASS" if quarters_covered == EXPECTED_QUARTERS else "FAIL",
            ),
            (
                "subset",
                "acquisition_quarter",
                "min_quarter_share_pct",
                10.0,
                min_pct,
                min_pct - 10.0,
                "PASS" if min_pct >= SUBSET_SHARE_MIN_PCT else "FAIL",
            ),
            (
                "subset",
                "acquisition_quarter",
                "max_quarter_share_pct",
                10.0,
                max_pct,
                max_pct - 10.0,
                "PASS" if max_pct <= SUBSET_SHARE_MAX_PCT else "FAIL",
            ),
            (
                "subset",
                "acquisition_quarter",
                "quarters_outside_9_to_11_pct",
                0.0,
                float(outside),
                float(outside),
                "PASS" if outside == 0 else "FAIL",
            ),
        ]
    )

    # Emit subset validation check lines covering IDs, total count, and quarterly shares
    # Require unique IDs in loans, expected count match, and all quarters within 9%-11%
    checks.add(
        "subset_ids_valid",
        subset_total == distinct_ids and missing_in_loans == 0,
        f"rows={subset_total:,}, distinct_loan_id={distinct_ids:,}, missing_in_loans={missing_in_loans}",
    )
    checks.add(
        "subset_total_count",
        matches_stored or matches_rounded,
        f"subset_loans={subset_total:,}, {count_label}",
    )
    checks.add(
        "subset_quarter_shares",
        quarters_covered == EXPECTED_QUARTERS and outside == 0,
        f"quarters={quarters_covered}/{EXPECTED_QUARTERS}, "
        f"min_share={min_pct:.4f}%, max_share={max_pct:.4f}%, outside_9_to_11_pct={outside}",
    )
    return subset_total


def fetch_numeric_deciles(con) -> dict[str, list[float]]:
    # Compute full-portfolio decile cutpoints for each numeric origination variable
    # Request quantiles 0.1 through 0.9 for all five numeric fields in a single table scan
    select_exprs = ", ".join(
        f'QUANTILE_CONT("{col}", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])'
        for col in NUMERIC_FIELDS
    )
    decile_row = con.execute(f"SELECT {select_exprs} FROM full_db.loans").fetchone()
    return {
        col: [float(val) for val in cuts]
        for col, cuts in zip(NUMERIC_FIELDS, decile_row)
    }


def fetch_numeric_profile(
    con, source_sql: str, deciles: dict[str, list[float]]
) -> dict[str, tuple[float, float, list[int]]]:
    # Compute mean, median, and counts across the 10 full-data decile bands in one scan
    # Build filter expressions per band for each numeric variable and fetch one summary row
    exprs: list[str] = []
    for col in NUMERIC_FIELDS:
        cuts = deciles[col]
        exprs.append(f'AVG("{col}")::DOUBLE')
        exprs.append(f'MEDIAN("{col}")::DOUBLE')
        exprs.append(f'COUNT(*) FILTER (WHERE "{col}" IS NOT NULL AND "{col}" <= {cuts[0]})')
        for idx in range(1, 9):
            exprs.append(
                f'COUNT(*) FILTER (WHERE "{col}" > {cuts[idx - 1]} AND "{col}" <= {cuts[idx]})'
            )
        exprs.append(f'COUNT(*) FILTER (WHERE "{col}" > {cuts[8]})')

    row = con.execute(f"SELECT {', '.join(exprs)} FROM {source_sql}").fetchone()
    profile: dict[str, tuple[float, float, list[int]]] = {}
    pos = 0
    for col in NUMERIC_FIELDS:
        mean_val = float(row[pos])
        median_val = float(row[pos + 1])
        band_counts = [int(row[pos + 2 + b]) for b in range(10)]
        profile[col] = (mean_val, median_val, band_counts)
        pos += 12
    return profile


def fetch_categorical_counts(
    con, source_sql: str
) -> dict[str, dict[str, int]]:
    # Count category frequencies for occupancy, loan_purpose, and property_state
    # Run one GROUP BY GROUPING SETS scan across all three categorical fields
    rows = con.execute(
        f"""
        SELECT
            CASE
                WHEN GROUPING(occupancy) = 0 THEN 'occupancy'
                WHEN GROUPING(loan_purpose) = 0 THEN 'loan_purpose'
                ELSE 'property_state'
            END AS field_name,
            COALESCE(occupancy, loan_purpose, property_state) AS category_value,
            COUNT(*) AS row_count
        FROM {source_sql}
        GROUP BY GROUPING SETS ((occupancy), (loan_purpose), (property_state))
        """
    ).fetchall()

    counts: dict[str, dict[str, int]] = {col: {} for col in CATEGORICAL_FIELDS}
    for field_name, cat_val, row_count in rows:
        key = "<NULL>" if cat_val is None else str(cat_val)
        counts[field_name][key] = int(row_count)
    return counts


def emit_psi_check(
    checks: Checks, sample_name: str, field: str, psi_val: float
) -> str:
    # Classify PSI against <0.10 PASS, 0.10-0.25 WARN, >0.25 FAIL and record in Checks
    # Call checks.warn for the warning band and checks.add for PASS or FAIL outcomes
    status = psi_status(psi_val)
    check_name = f"psi_{sample_name}_{field}"
    if status == "PASS":
        checks.add(check_name, True, f"psi={psi_val:.6f} (<0.10)")
    elif status == "WARN":
        checks.warn(check_name, f"psi={psi_val:.6f} (0.10-0.25)")
    else:
        checks.add(check_name, False, f"psi={psi_val:.6f} (>0.25)")
    return status


def check_representativeness(
    con, checks: Checks, rows: list[tuple]
) -> None:
    # Compare numeric distributions (mean, median, 10-band PSI) and categorical shares/PSI
    # Evaluate both the 17k sample database and the 10% subset against full_db.loans
    deciles = fetch_numeric_deciles(con)
    subset_sql = (
        "(SELECT l.* FROM full_db.loans l "
        "SEMI JOIN full_db.development_subset_loans d ON l.loan_id = d.loan_id)"
    )

    full_num = fetch_numeric_profile(con, "full_db.loans", deciles)
    sample_num = fetch_numeric_profile(con, "loans", deciles)
    subset_num = fetch_numeric_profile(con, subset_sql, deciles)

    full_cat = fetch_categorical_counts(con, "full_db.loans")
    sample_cat = fetch_categorical_counts(con, "loans")
    subset_cat = fetch_categorical_counts(con, subset_sql)

    datasets = [
        ("sample", sample_num, sample_cat),
        ("subset", subset_num, subset_cat),
    ]

    # Record mean, median, and decile PSI rows for each numeric field and sample dataset
    # Evaluate PSI thresholds into PASS, WARN, or FAIL while marking mean/median as INFO
    for sample_name, num_profile, cat_profile in datasets:
        for col in NUMERIC_FIELDS:
            f_mean, f_med, f_bands = full_num[col]
            s_mean, s_med, s_bands = num_profile[col]
            psi_val = compute_psi(f_bands, s_bands)
            status = emit_psi_check(checks, sample_name, col, psi_val)
            rows.extend(
                [
                    (
                        sample_name,
                        col,
                        "mean",
                        f_mean,
                        s_mean,
                        s_mean - f_mean,
                        "INFO",
                    ),
                    (
                        sample_name,
                        col,
                        "median",
                        f_med,
                        s_med,
                        s_med - f_med,
                        "INFO",
                    ),
                    (
                        sample_name,
                        col,
                        "psi",
                        0.0,
                        psi_val,
                        psi_val,
                        status,
                    ),
                ]
            )

        # Record per-category share comparisons and categorical PSI for each categorical field
        # Keep every category observed in full or sample using PSI_FLOOR for empty cells
        for col in CATEGORICAL_FIELDS:
            f_map = full_cat[col]
            s_map = cat_profile[col]
            all_cats = sorted(set(f_map) | set(s_map))
            f_counts = [f_map.get(cat, 0) for cat in all_cats]
            s_counts = [s_map.get(cat, 0) for cat in all_cats]
            f_total = sum(f_counts)
            s_total = sum(s_counts)

            for cat, f_cnt, s_cnt in zip(all_cats, f_counts, s_counts):
                f_share = f_cnt / f_total
                s_share = s_cnt / s_total
                rows.append(
                    (
                        sample_name,
                        col,
                        f"share:{cat}",
                        f_share,
                        s_share,
                        s_share - f_share,
                        "INFO",
                    )
                )

            psi_val = compute_psi(f_counts, s_counts)
            status = emit_psi_check(checks, sample_name, col, psi_val)
            rows.append(
                (
                    sample_name,
                    col,
                    "psi",
                    0.0,
                    psi_val,
                    psi_val,
                    status,
                )
            )


def write_sample_checks_table(con, rows: list[tuple]) -> None:
    # Create or replace sample_checks in the sample database and insert all check rows
    # Use a typed schema matching sample, field, measure, full_value, sample_value, difference, result
    con.execute(
        """
        CREATE OR REPLACE TABLE sample_checks (
            sample VARCHAR,
            field VARCHAR,
            measure VARCHAR,
            full_value DOUBLE,
            sample_value DOUBLE,
            difference DOUBLE,
            result VARCHAR
        )
        """
    )
    con.executemany(
        "INSERT INTO sample_checks VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def write_sample_checks_csv(con) -> Path:
    # Export sample_checks from the sample database to outputs/sample/sample_checks.csv
    # Read committed rows in insertion order and write UTF-8 CSV with headers
    output_dir = (
        REPO_ROOT
        / "residential_mortgages"
        / "1_data"
        / "a_load_and_reconcile"
        / "outputs"
        / "sample"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sample_checks.csv"

    cursor = con.execute("SELECT * FROM sample_checks")
    headers = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return output_path


def main() -> None:
    # Attach the full database read-only, run all sample checks in one transaction, and export CSV
    # Commit sample_checks and run_log into the sample database only if all checks pass
    parse_args()
    config = settings()
    data_cut_month = config["data"]["data_cut_month"]
    full_db_path = REPO_ROOT / config["paths"]["full_database"]
    checks = Checks()
    rows: list[tuple] = []

    con = connect(sample=True, read_only=False)
    try:
        con.execute(f"ATTACH '{full_db_path}' AS full_db (READ_ONLY)")
        sample_count = con.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
        full_count = con.execute("SELECT COUNT(*) FROM full_db.loans").fetchone()[0]
        subset_count = con.execute(
            "SELECT COUNT(*) FROM full_db.development_subset_loans"
        ).fetchone()[0]
        print(
            f"Control totals: full_loans={full_count:,}, "
            f"sample_loans={sample_count:,}, subset_loans={subset_count:,}, "
            f"data_cut_month={data_cut_month}"
        )

        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            check_origination_match(con, checks, rows)
            check_sample_loan_months(con, data_cut_month, checks, rows)
            check_sample_stratification(con, checks, rows)
            check_development_subset(con, checks, rows)
            check_representativeness(con, checks, rows)
            write_sample_checks_table(con, rows)
            checks.finish()
            record_run(con, "1.04", Path(__file__).name, True, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted table writes if any check fails or errors
            # Run ROLLBACK once before exiting or propagating the exception
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)

        output_path = write_sample_checks_csv(con)
        print(
            f"Wrote {output_path.relative_to(REPO_ROOT)} "
            f"({len(rows)} rows in sample_checks)"
        )
    finally:
        # Close the DuckDB connection so both sample and attached full locks release cleanly
        # Run close inside finally regardless of pass or failure
        con.close()


if __name__ == "__main__":
    main()
