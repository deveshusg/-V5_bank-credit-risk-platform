import argparse
import csv
from decimal import Decimal
from pathlib import Path
import sys

# Add the repository root to the import path when running this script directly
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, connect, record_run, settings

EXPECTED_FULL_LOANS = 57_597_528
EXPECTED_FULL_LOAN_MONTHS = 3_314_483_004
EXPECTED_FULL_ORIG_UPB = Decimal("12629831311000.00")
EXPECTED_SAMPLE_LOANS = 17_275
EXPECTED_SAMPLE_LOAN_MONTHS = 994_063
EXPECTED_QUARTERS = 104


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database reconciliation
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Reconcile loaded mortgage tables against load_log."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def quarter_first_month(quarter: str) -> str:
    # Convert a quarter label such as 2000Q1 into its first calendar month YYYY-MM
    # Map quarter number 1 through 4 to month 01, 04, 07, or 10
    if len(quarter) != 6 or quarter[4] != "Q" or quarter[5] not in "1234":
        raise ValueError(f"bad quarter label: {quarter}")
    year = int(quarter[:4])
    q_num = int(quarter[5:])
    month = (q_num - 1) * 3 + 1
    return f"{year:04d}-{month:02d}"


def build_reconciliation_table(con, sample: bool, parquet_glob: str) -> None:
    # Create or replace reconciliation_by_quarter comparing loaded counts to load_log
    # Aggregate loans and monthly counts per quarter using loan_months in sample or parquet_metadata in full
    if sample:
        monthly_cte = """
            SELECT
                acquisition_quarter AS quarter,
                COUNT(*) AS loan_months_loaded
            FROM loan_months
            GROUP BY acquisition_quarter
        """
        params: list[str] = []
    else:
        monthly_cte = """
            SELECT
                regexp_extract(file_name, '([0-9]{4}Q[1-4])', 1) AS quarter,
                SUM(row_group_num_rows) AS loan_months_loaded
            FROM (
                SELECT DISTINCT file_name, row_group_id, row_group_num_rows
                FROM parquet_metadata(?)
            )
            GROUP BY quarter
        """
        params = [parquet_glob]

    # Full-outer-join ledger and loaded quarters so a quarter present on only one side still gets a row
    # Sample ledger columns are full-portfolio reference values, so sample differences are left NULL
    def diff(loaded: str, ledger: str) -> str:
        return "NULL" if sample else f"COALESCE({loaded}, 0) - COALESCE({ledger}, 0)"

    query = f"""
        CREATE OR REPLACE TABLE reconciliation_by_quarter AS
        WITH loans_by_quarter AS (
            SELECT
                acquisition_quarter AS quarter,
                COUNT(*) AS loans_loaded,
                CAST(SUM(orig_upb) AS DECIMAL(18, 2)) AS orig_upb_loaded
            FROM loans
            GROUP BY acquisition_quarter
        ),
        months_by_quarter AS (
            {monthly_cte}
        )
        SELECT
            COALESCE(g.quarter, l.quarter, m.quarter) AS quarter,
            g.quarter IS NOT NULL AS in_ledger,
            COALESCE(l.loans_loaded, 0) AS loans_loaded,
            g.loans AS loans_ledger,
            {diff("l.loans_loaded", "g.loans")} AS loans_diff,
            COALESCE(m.loan_months_loaded, 0) AS loan_months_loaded,
            g.monthly_rows AS loan_months_ledger,
            {diff("m.loan_months_loaded", "g.monthly_rows")} AS loan_months_diff,
            CAST(COALESCE(l.orig_upb_loaded, 0) AS DECIMAL(18, 2)) AS orig_upb_loaded,
            g.orig_upb_total AS orig_upb_ledger,
            CAST({diff("l.orig_upb_loaded", "g.orig_upb_total")} AS DECIMAL(18, 2)) AS orig_upb_diff
        FROM load_log g
        FULL JOIN loans_by_quarter l ON g.quarter = l.quarter
        FULL JOIN months_by_quarter m ON COALESCE(g.quarter, l.quarter) = m.quarter
        ORDER BY quarter
    """
    con.execute(query, params)


def print_summary(con, sample: bool) -> dict:
    # Print a concise control-total summary for the current reconciliation run
    # Query aggregate totals from reconciliation_by_quarter and print one-line metrics
    row = con.execute(
        """
        SELECT
            COUNT(*),
            SUM(loans_loaded),
            SUM(loans_ledger),
            SUM(loan_months_loaded),
            SUM(loan_months_ledger),
            SUM(orig_upb_loaded),
            SUM(orig_upb_ledger)
        FROM reconciliation_by_quarter
        """
    ).fetchone()
    totals = {
        "quarters": row[0],
        "loans_loaded": row[1],
        "loans_ledger": row[2],
        "loan_months_loaded": row[3],
        "loan_months_ledger": row[4],
        "orig_upb_loaded": row[5],
        "orig_upb_ledger": row[6],
    }
    mode = "sample" if sample else "full"
    print(f"Database: {mode}")
    print(
        f"Control totals: quarters={totals['quarters']}, "
        f"loans={totals['loans_loaded']:,}, "
        f"loan_months={totals['loan_months_loaded']:,}, "
        f"orig_upb={totals['orig_upb_loaded']:,.2f}"
    )
    return totals


def check_published_totals(con, sample: bool, config: dict, checks: Checks) -> None:
    # Compare quarterly totals against Fannie Mae published totals when the CSV exists
    # Reject duplicate, extra, or missing quarter keys before running value comparisons
    ref_path = REPO_ROOT / config["paths"]["references_folder"] / "fannie_mae_published_totals.csv"
    if not ref_path.exists():
        checks.warn("published_totals", "published totals file not provided")
        return

    # Fetch ledger quarter targets from reconciliation_by_quarter for key and value checks
    # Use ledger columns in sample mode and loaded columns in full mode
    loans_col = "loans_ledger" if sample else "loans_loaded"
    upb_col = "orig_upb_ledger" if sample else "orig_upb_loaded"
    actual_rows = con.execute(
        f"SELECT quarter, {loans_col}, {upb_col} FROM reconciliation_by_quarter ORDER BY quarter"
    ).fetchall()
    actual_map = {q: (loans, upb) for q, loans, upb in actual_rows}

    # Load published quarter totals while detecting duplicate quarter keys
    # Read CSV rows with DictReader and count duplicates without overwriting earlier keys
    published: dict[str, tuple[int, Decimal]] = {}
    duplicates = 0
    row_count = 0
    with open(ref_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required_cols = {"quarter", "loans", "orig_upb"}
        if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
            checks.add(
                "published_totals",
                False,
                f"missing required columns: found={reader.fieldnames}",
            )
            return
        for row in reader:
            row_count += 1
            q_label = (row["quarter"] or "").strip()
            if q_label in published:
                duplicates += 1
                continue
            pub_loans = int((row["loans"] or "").replace(",", "").strip())
            pub_upb = Decimal((row["orig_upb"] or "").replace(",", "").strip())
            published[q_label] = (pub_loans, pub_upb)

    # Validate quarter key uniqueness and exact ledger coverage before comparing totals
    # Fail before comparison if any duplicate, extra, or missing ledger quarter exists
    extra = len(set(published.keys()) - set(actual_map.keys()))
    missing = len(set(actual_map.keys()) - set(published.keys()))
    if duplicates > 0 or extra > 0 or missing > 0:
        checks.add(
            "published_totals",
            False,
            f"invalid quarter keys: rows={row_count}, distinct={len(published)}, "
            f"duplicates={duplicates}, not_in_ledger={extra}, missing_ledger={missing}",
        )
        return

    # Compare exact loan counts and original UPB totals for every ledger quarter
    # Count quarters where published counts or Decimal UPB differ from actuals
    mismatches = sum(
        1 for q_label, actual_vals in actual_map.items() if published[q_label] != actual_vals
    )
    checks.add(
        "published_totals",
        mismatches == 0,
        f"quarters={len(actual_map)}, published={len(published)}, mismatches={mismatches}",
    )


def run_checks(con, sample: bool, config: dict, totals: dict, checks: Checks) -> None:
    # Run database-mode reconciliation checks and reporting-period cutoff validation
    # Apply full or sample assertions against reconciliation_by_quarter, loans, and loan_months
    data_cut_month = config["data"]["data_cut_month"]
    first_acq_month = quarter_first_month(config["data"]["first_quarter"])

    # Scan loan_months once for row count, quarter membership, and reporting_period bounds
    # Truncate dates to month so any day within data_cut_month remains allowed
    (
        first_date,
        last_date,
        after_cut,
        null_months,
        direct_loan_months,
        unmatched_month_quarters,
    ) = con.execute(
        """
        SELECT
            MIN(reporting_period),
            MAX(reporting_period),
            COUNT(*) FILTER (WHERE date_trunc('month', reporting_period) > CAST(? || '-01' AS DATE)),
            COUNT(*) FILTER (WHERE reporting_period IS NULL),
            COUNT(*),
            COUNT(*) FILTER (
                WHERE acquisition_quarter IS NULL
                OR acquisition_quarter NOT IN (SELECT quarter FROM load_log)
            )
        FROM loan_months
        """,
        [data_cut_month],
    ).fetchone()
    first_month = first_date.strftime("%Y-%m") if first_date else None
    last_month = last_date.strftime("%Y-%m") if last_date else None

    if sample:
        # Check that every ledger quarter has at least one sampled loan
        # Query minimum loans_loaded and total quarter rows from reconciliation_by_quarter
        q_count, min_loans, source_only = con.execute(
            "SELECT COUNT(*), MIN(loans_loaded), COUNT(*) FILTER (WHERE NOT in_ledger) "
            "FROM reconciliation_by_quarter"
        ).fetchone()
        checks.add(
            "sample_all_quarters_present",
            q_count == EXPECTED_QUARTERS and (min_loans or 0) >= 1 and source_only == 0,
            f"quarters={q_count}, min_loans_per_quarter={min_loans}, quarters_not_in_ledger={source_only}",
        )

        # Check bidirectional loan_id referential integrity between loans and loan_months
        # Count orphan rows in loan_months, loans missing monthly rows, and duplicate loans
        loan_rows, distinct_loans = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT loan_id) FROM loans"
        ).fetchone()
        orphan_months = con.execute(
            "SELECT COUNT(*) FROM loan_months m "
            "LEFT JOIN loans l ON m.loan_id = l.loan_id "
            "WHERE l.loan_id IS NULL"
        ).fetchone()[0]
        loans_no_months = con.execute(
            "SELECT COUNT(*) FROM loans l "
            "LEFT JOIN (SELECT DISTINCT loan_id FROM loan_months) m ON l.loan_id = m.loan_id "
            "WHERE m.loan_id IS NULL"
        ).fetchone()[0]
        checks.add(
            "sample_loan_id_integrity",
            loan_rows == distinct_loans and orphan_months == 0 and loans_no_months == 0,
            f"duplicate_loans={loan_rows - distinct_loans}, orphan_months={orphan_months}, loans_without_months={loans_no_months}",
        )

        # Check that every loan_months row has an acquisition_quarter in load_log and a loan_id in loans
        # Left-join loan_months to load_log and loans and verify zero unmatched rows
        unmatched_loan_months = con.execute(
            """
            SELECT COUNT(*)
            FROM loan_months m
            LEFT JOIN load_log g ON m.acquisition_quarter = g.quarter
            LEFT JOIN loans l ON m.loan_id = l.loan_id
            WHERE g.quarter IS NULL OR l.loan_id IS NULL
            """
        ).fetchone()[0]
        checks.add(
            "sample_loan_months_matched",
            unmatched_loan_months == 0,
            f"unmatched_rows={unmatched_loan_months}, unmatched_quarters={unmatched_month_quarters}, unmatched_loan_ids={orphan_months}",
        )

        # Check exact sample loan and monthly row totals directly from source tables
        # Compare direct counts from loans and loan_months to 17,275 and 994,063
        checks.add(
            "sample_totals",
            loan_rows == EXPECTED_SAMPLE_LOANS
            and direct_loan_months == EXPECTED_SAMPLE_LOAN_MONTHS,
            f"loans={loan_rows:,} (expected {EXPECTED_SAMPLE_LOANS:,}), "
            f"loan_months={direct_loan_months:,} (expected {EXPECTED_SAMPLE_LOAN_MONTHS:,})",
        )

        # Check sample reporting months run from the first acquisition month to the data cut month
        # The stratified sample has loans in every quarter, so both ends must be reached as in full mode
        checks.add(
            "reporting_months_range",
            null_months == 0
            and after_cut == 0
            and first_month == first_acq_month
            and last_month == data_cut_month,
            f"first={first_month} (expected {first_acq_month}), last={last_month} (expected {data_cut_month}), after_cut={after_cut}, nulls={null_months}",
        )
    else:
        # Check every quarter matches load_log on loans, loan-months, and exact original UPB
        # Count non-zero diffs in reconciliation_by_quarter for each of the three measures
        diff_stats = con.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE NOT in_ledger OR loans_ledger IS NULL),
                COUNT(*),
                COUNT(*) FILTER (WHERE loans_diff != 0),
                COUNT(*) FILTER (WHERE loan_months_diff != 0),
                COUNT(*) FILTER (WHERE orig_upb_diff != CAST(0 AS DECIMAL(18, 2)))
            FROM reconciliation_by_quarter
            """
        ).fetchone()
        source_only, q_count, loan_mismatches, month_mismatches, upb_mismatches = diff_stats
        checks.add(
            "quarters_in_ledger",
            source_only == 0,
            f"quarters with loans or parquet rows but no ledger row={source_only}",
        )
        checks.add(
            "quarter_loans_match",
            q_count == EXPECTED_QUARTERS and loan_mismatches == 0,
            f"quarters={q_count}, mismatches={loan_mismatches}",
        )
        checks.add(
            "quarter_loan_months_match",
            q_count == EXPECTED_QUARTERS and month_mismatches == 0,
            f"quarters={q_count}, mismatches={month_mismatches}",
        )
        checks.add(
            "quarter_orig_upb_match",
            q_count == EXPECTED_QUARTERS and upb_mismatches == 0,
            f"quarters={q_count}, mismatches={upb_mismatches}",
        )

        # Check overall loaded and ledger control totals against exact full-portfolio numbers
        # Verify loans, loan-months, and exact decimal sum(orig_upb) without rounding
        checks.add(
            "total_loans",
            totals["loans_loaded"] == totals["loans_ledger"] == EXPECTED_FULL_LOANS,
            f"loaded={totals['loans_loaded']:,}, ledger={totals['loans_ledger']:,}, expected={EXPECTED_FULL_LOANS:,}",
        )
        checks.add(
            "total_loan_months",
            totals["loan_months_loaded"] == totals["loan_months_ledger"] == EXPECTED_FULL_LOAN_MONTHS,
            f"loaded={totals['loan_months_loaded']:,}, ledger={totals['loan_months_ledger']:,}, expected={EXPECTED_FULL_LOAN_MONTHS:,}",
        )
        checks.add(
            "total_orig_upb",
            totals["orig_upb_loaded"] == totals["orig_upb_ledger"] == EXPECTED_FULL_ORIG_UPB,
            f"loaded={totals['orig_upb_loaded']:,.2f}, ledger={totals['orig_upb_ledger']:,.2f}, expected={EXPECTED_FULL_ORIG_UPB:,.2f}",
        )

        # Check that each loan_id is unique across quarters and every quarter is in load_log
        # Compare COUNT(*) to COUNT(DISTINCT loan_id) and count loans with unknown quarters
        loan_rows, distinct_loans = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT loan_id) FROM loans"
        ).fetchone()
        invalid_quarters = con.execute(
            "SELECT COUNT(*) FROM loans "
            "WHERE acquisition_quarter IS NULL "
            "OR acquisition_quarter NOT IN (SELECT quarter FROM load_log)"
        ).fetchone()[0]
        checks.add(
            "loan_id_and_quarter_integrity",
            loan_rows == distinct_loans and invalid_quarters == 0 and q_count == EXPECTED_QUARTERS,
            f"duplicate_loans={loan_rows - distinct_loans}, invalid_quarters={invalid_quarters}, ledger_quarters={q_count}",
        )

        # Check that every loan_months row maps to a valid quarter in load_log
        # Verify zero unmatched acquisition_quarter rows and matching direct vs metadata counts
        checks.add(
            "loan_months_quarter_integrity",
            unmatched_month_quarters == 0 and direct_loan_months == totals["loan_months_loaded"],
            f"unmatched_quarters={unmatched_month_quarters}, direct_rows={direct_loan_months:,}, parquet_meta_rows={totals['loan_months_loaded']:,}",
        )

        # Check that loan_months spans from first acquisition month through data_cut_month
        # Require exact start and end months and zero null or post-cutoff rows
        checks.add(
            "reporting_months_range",
            null_months == 0
            and after_cut == 0
            and first_month == first_acq_month
            and last_month == data_cut_month,
            f"first={first_month} (expected {first_acq_month}), last={last_month} (expected {data_cut_month}), after_cut={after_cut}, nulls={null_months}",
        )

    check_published_totals(con, sample=sample, config=config, checks=checks)
    checks.finish()


def write_reconciliation_csv(con, sample: bool) -> Path:
    # Export reconciliation_by_quarter to the stage outputs folder for sample or full mode
    # Fetch rows sorted by quarter and write exact text representations with Python csv
    mode = "sample" if sample else "full"
    output_dir = (
        REPO_ROOT
        / "residential_mortgages"
        / "1_data"
        / "a_load_and_reconcile"
        / "outputs"
        / mode
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "reconciliation_by_quarter.csv"

    cursor = con.execute("SELECT * FROM reconciliation_by_quarter ORDER BY quarter")
    headers = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return output_path


def main() -> None:
    # Reconcile loaded tables against load_log, validate checks, and persist outputs atomically
    # Roll back on any failed check or error and write CSV only after transaction commit
    args = parse_args()
    config = settings()
    checks = Checks()
    parquet_glob = f"{config['paths']['parquet_folder']}/*.parquet"
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_reconciliation_table(con, sample=args.sample, parquet_glob=parquet_glob)
            totals = print_summary(con, sample=args.sample)
            run_checks(con, sample=args.sample, config=config, totals=totals, checks=checks)
            record_run(con, "1.02", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted table changes when a check fails or an error occurs
            # Run ROLLBACK once before exiting or propagating the exception
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)
        output_path = write_reconciliation_csv(con, sample=args.sample)
        print(f"Wrote {output_path.relative_to(REPO_ROOT)}")
    finally:
        # Always close the DuckDB connection so database locks are released cleanly
        # Execute close inside finally regardless of success or failure
        con.close()


if __name__ == "__main__":
    main()
