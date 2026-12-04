import argparse
import re
import sys
from pathlib import Path

# Add the repository root to the import path when running this script directly
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, connect, record_run, settings

COMMON_RENAMES = [
    ("loans_table", "loans"),
    ("loaded_quarters_table", "load_log"),
    ("origination_restatements_table", "origination_restatements"),
    ("macro_monthly_table", "economy_monthly"),
    ("macro_state_hpi_table", "state_house_prices"),
    ("macro_sources_table", "economy_sources"),
    ("macro_economic_mart", "economy_features"),
    ("field_leakage_table", "field_leakage"),
    ("feature_catalogue_table", "feature_catalogue"),
]

FULL_ONLY_RENAMES = [
    ("sampled_loans_table", "development_subset_loans"),
]

OLD_NAMES = [old for old, _ in COMMON_RENAMES + FULL_ONLY_RENAMES] + [
    "macro_monthly_view",
    "loan_monthly_view",
    "_loan_monthly_table",
]

EXPECTED_COMMON = [new for _, new in COMMON_RENAMES] + ["loan_months"]
EXPECTED_FULL_ONLY = [new for _, new in FULL_ONLY_RENAMES]


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database setup
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(description="Set up the V5 mortgage database.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def current_objects(con) -> dict[str, str]:
    # List all tables and views currently defined in the main schema
    # Query information_schema.tables and map each object name to its type
    rows = con.execute(
        "SELECT table_name, table_type FROM information_schema.tables "
        "WHERE table_schema = 'main'"
    ).fetchall()
    return {name: obj_type for name, obj_type in rows}


def rewrite_loan_monthly_view_sql(old_sql: str, parquet_glob: str) -> str:
    # Keep the original loan_monthly_view query logic while fixing its file list
    # Replace the Windows list_value paths with the relative glob and rename the view
    updated_sql = re.sub(
        r"list_value\([^)]+\)",
        f"'{parquet_glob}'",
        old_sql,
        count=1,
    )
    updated_sql = updated_sql.replace(
        "CREATE VIEW loan_monthly_view AS ",
        "CREATE OR REPLACE VIEW loan_months AS ",
        1,
    )
    # Fail loudly if either replacement missed, so a changed DuckDB SQL format cannot leave old paths
    if (
        f"'{parquet_glob}'" not in updated_sql
        or "list_value(" in updated_sql
        or not updated_sql.startswith("CREATE OR REPLACE VIEW loan_months AS ")
    ):
        raise ValueError("loan_monthly_view SQL rewrite did not match the expected format")
    return updated_sql


def self_check_rewrite() -> bool:
    # Known-answer case: a hand-made stored view SQL must come back with the glob and new name
    old = "CREATE VIEW loan_monthly_view AS SELECT * FROM read_parquet(list_value('C:\\a.parquet', 'C:\\b.parquet'));"
    want = "CREATE OR REPLACE VIEW loan_months AS SELECT * FROM read_parquet('x/*.parquet');"
    try:
        rewrite_loan_monthly_view_sql("CREATE VIEW other AS SELECT 1;", "x/*.parquet")
        return False
    except ValueError:
        return rewrite_loan_monthly_view_sql(old, "x/*.parquet") == want


def expected_quarters(first_quarter: str, last_quarter: str) -> list[str]:
    # Build the complete ordered list of quarter labels from first_quarter to last_quarter
    # Convert both endpoints to year-quarter indices and format every quarter in range
    start_year, start_q = int(first_quarter[:4]), int(first_quarter[5:])
    end_year, end_q = int(last_quarter[:4]), int(last_quarter[5:])
    start_index = start_year * 4 + (start_q - 1)
    end_index = end_year * 4 + (end_q - 1)
    return [f"{idx // 4}Q{idx % 4 + 1}" for idx in range(start_index, end_index + 1)]


def migrate_schema(con, sample: bool, parquet_glob: str) -> None:
    # Rename legacy tables, drop redundant views, and create loan_months in the open transaction
    # Inspect existing objects first so already migrated databases can rerun safely
    objects = current_objects(con)
    renames = list(COMMON_RENAMES)
    if not sample:
        renames.extend(FULL_ONLY_RENAMES)

    # Rename each old table to its plain credit risk name if still present
    # Skip tables already renamed on an earlier run
    for old_name, new_name in renames:
        if old_name in objects and new_name not in objects:
            con.execute(f'ALTER TABLE "{old_name}" RENAME TO "{new_name}"')

    # Remove the redundant macro_monthly_view copy of economy_monthly
    # Use DROP VIEW IF EXISTS so repeated runs do not fail
    con.execute("DROP VIEW IF EXISTS macro_monthly_view")

    if sample:
        # Promote the sample monthly table to loan_months and remove the old view
        # Rename _loan_monthly_table only if it exists and drop loan_monthly_view
        if "_loan_monthly_table" in objects and "loan_months" not in objects:
            con.execute('ALTER TABLE "_loan_monthly_table" RENAME TO "loan_months"')
        con.execute("DROP VIEW IF EXISTS loan_monthly_view")
    else:
        # Replace the broken Windows-path view with a view pointing at relative parquet files
        # Read the stored view SQL, swap the file list, drop the old view, and create loan_months
        if "loan_monthly_view" in objects:
            old_sql = con.execute(
                "SELECT sql FROM duckdb_views() "
                "WHERE schema_name = 'main' AND view_name = 'loan_monthly_view'"
            ).fetchone()[0]
            new_sql = rewrite_loan_monthly_view_sql(old_sql, parquet_glob)
            con.execute("DROP VIEW loan_monthly_view")
            con.execute(new_sql)


def run_checks(con, sample: bool, config: dict, checks: Checks) -> Checks:
    # Verify table names, row counts, parquet reconciliation, and view readability
    # Record each result in Checks and exit non-zero if any check fails
    objects = current_objects(con)
    expected = list(EXPECTED_COMMON)
    if not sample:
        expected.extend(EXPECTED_FULL_ONLY)

    # Check that every expected object is present and no old object name remains
    # Allow economy_features to be absent once step 1.03 has created state_house_prices_monthly
    post_103 = (
        "state_house_prices_monthly" in objects
        and "economy_features" not in objects
    )
    if post_103:
        expected = [name for name in expected if name != "economy_features"]
    missing = [name for name in expected if name not in objects]
    leftover = [name for name in OLD_NAMES if name in objects]
    checks.add(
        "schema_objects",
        not missing and not leftover,
        f"{len(expected) - len(missing)}/{len(expected)} expected present, {len(leftover)} old names left",
    )

    # Check the loans table row count and uniqueness of loan_id
    # Expect 17,275 rows in sample mode or 57,597,528 rows in full mode
    expected_loans = 17_275 if sample else 57_597_528
    loan_rows, distinct_loans = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT loan_id) FROM loans"
    ).fetchone()
    checks.add(
        "loans_count",
        loan_rows == expected_loans and distinct_loans == loan_rows,
        f"rows={loan_rows:,}, distinct_loan_id={distinct_loans:,}",
    )

    # Check that load_log covers every expected quarter from settings with no duplicates
    # Compare the full quarter set in load_log against all 104 quarters in range
    first_q = config["data"]["first_quarter"]
    last_q = config["data"]["last_quarter"]
    expected_q = expected_quarters(first_q, last_q)
    actual_q = [
        row[0]
        for row in con.execute("SELECT quarter FROM load_log ORDER BY quarter").fetchall()
    ]
    unique_q = set(actual_q)
    missing_q = len(set(expected_q) - unique_q)
    extra_q = len(unique_q - set(expected_q))
    checks.add(
        "load_log_quarters",
        len(expected_q) == 104
        and len(actual_q) == len(unique_q) == 104
        and unique_q == set(expected_q),
        f"rows={len(actual_q)}, distinct={len(unique_q)}, missing={missing_q}, extra={extra_q}, first={actual_q[0] if actual_q else None}, last={actual_q[-1] if actual_q else None}",
    )

    if sample:
        # Check the sample monthly table row count against the expected 994,063 rows
        # Query COUNT(*) directly from loan_months
        monthly_rows = con.execute("SELECT COUNT(*) FROM loan_months").fetchone()[0]
        checks.add(
            "loan_months_rows",
            monthly_rows == 994_063,
            f"loan_months_rows={monthly_rows:,}",
        )
    else:
        # Check that all 104 parquet files exist and match load_log monthly_rows total
        # Sum distinct row-group row counts from parquet_metadata and compare to 3,314,483,004
        parquet_folder = REPO_ROOT / config["paths"]["parquet_folder"]
        disk_files = len(list(parquet_folder.glob("*.parquet")))
        parquet_glob = f"{config['paths']['parquet_folder']}/*.parquet"
        meta_files, parquet_rows = con.execute(
            "SELECT COUNT(DISTINCT file_name), SUM(row_group_num_rows) "
            "FROM ("
            "  SELECT DISTINCT file_name, row_group_id, row_group_num_rows "
            "  FROM parquet_metadata(?)"
            ")",
            [parquet_glob],
        ).fetchone()
        log_monthly_rows = con.execute(
            "SELECT SUM(monthly_rows) FROM load_log"
        ).fetchone()[0]
        checks.add(
            "parquet_reconciliation",
            disk_files == 104
            and meta_files == 104
            and parquet_rows == log_monthly_rows == 3_314_483_004,
            f"files={meta_files}, parquet_rows={parquet_rows:,}, load_log_rows={log_monthly_rows:,}",
        )

        # Check every parquet file has the same column set, so a later quarter with a changed schema fails
        # parquet_schema reads only file footers, one row per column per file
        schema_files, schema_variants = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT cols) FROM ("
            "  SELECT file_name, string_agg(name, ',' ORDER BY name) AS cols"
            "  FROM parquet_schema(?) WHERE num_children IS NULL GROUP BY file_name"
            ")",
            [parquet_glob],
        ).fetchone()
        checks.add(
            "parquet_schema_per_file",
            schema_files == 104 and schema_variants == 1,
            f"files={schema_files}, distinct_column_sets={schema_variants}",
        )

    checks.add(
        "view_rewrite_self_check",
        self_check_rewrite(),
        "hand-made legacy view SQL rewrites to the glob and loan_months; unmatched SQL raises",
    )

    # Check that loan_months returns 1,000 readable rows with all 43 expected columns
    # Fetch 1,000 rows directly so DuckDB evaluates every column rather than counting rows
    sample_rows = con.execute("SELECT * FROM loan_months LIMIT 1000").fetchall()
    row_count = len(sample_rows)
    col_count = len(sample_rows[0]) if sample_rows else 0
    checks.add(
        "loan_months_readable",
        row_count == 1000 and all(len(row) == 43 for row in sample_rows),
        f"sample_rows={row_count}, columns={col_count}",
    )

    # Check that reference and macroeconomic tables keep expected counts before or after step 1.03
    # Require exact 1.01 counts initially and post-1.03 rebuilt counts once state_house_prices_monthly exists
    expected_ref = {
        "economy_monthly": 322,
        "state_house_prices": 5406,
        "feature_catalogue": 78,
        "field_leakage": 78,
    }
    actual_ref = {
        name: con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        for name in expected_ref
    }
    if post_103:
        # Rebuilt tables grow, so also require unique keys and complete coverage to catch duplicates
        # economy_monthly: one row per month, no gaps, from 1991-01
        em_rows, em_keys, em_span, em_first = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT period), "
            "DATE_DIFF('month', MIN(period), MAX(period)) + 1, MIN(period) FROM economy_monthly"
        ).fetchone()
        # state_house_prices: one row per state and quarter, every state on every quarter
        sh_rows, sh_keys, sh_grid = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT (state, quarter_date)), "
            "COUNT(DISTINCT state) * COUNT(DISTINCT quarter_date) FROM state_house_prices"
        ).fetchone()
        # Steps 1.12a and 1.12b rebuild these two and add the economy fields: same unique key set in both.
        # Until 1.12a/b have run on this database they keep the delivered layout (no field column): count only
        rebuilt = all(con.execute(
            "SELECT COUNT(*) FROM information_schema.columns WHERE table_name = ? AND column_name = 'field'", [t]
        ).fetchone()[0] for t in ("feature_catalogue", "field_leakage"))
        if rebuilt:
            fc_rows, fc_keys = con.execute(
                'SELECT COUNT(*), COUNT(DISTINCT (field, "table")) FROM feature_catalogue'
            ).fetchone()
            fl_rows, fl_keys = con.execute(
                'SELECT COUNT(*), COUNT(DISTINCT (field, "table")) FROM field_leakage'
            ).fetchone()
            unmatched = con.execute(
                'SELECT COUNT(*) FROM feature_catalogue f FULL JOIN field_leakage l USING (field, "table") '
                "WHERE f.field IS NULL OR l.field IS NULL"
            ).fetchone()[0]
        else:
            fc_rows = fc_keys = actual_ref["feature_catalogue"]
            fl_rows = fl_keys = actual_ref["field_leakage"]
            unmatched = 0
        ref_ok = (
            all(actual_ref[name] >= expected_ref[name] for name in expected_ref)
            and em_rows == em_keys == em_span
            and str(em_first) == "1991-01-01"
            and sh_rows == sh_keys == sh_grid
            and fc_rows == fc_keys
            and fl_rows == fl_keys
            and unmatched == 0
        )
    else:
        ref_ok = actual_ref == expected_ref
    checks.add(
        "reference_counts",
        ref_ok,
        ", ".join(f"{name}={count:,}" for name, count in actual_ref.items())
        + (
            f"; economy_monthly months={em_keys:,}/{em_span:,} from {em_first}"
            f", state_house_prices keys={sh_keys:,} grid={sh_grid:,}"
            f", catalogue/leakage unique={fc_keys:,}/{fl_keys:,} unmatched={unmatched}"
            if post_103
            else ""
        ),
    )

    checks.finish()
    return checks


def main() -> None:
    # Run the database migration, verification checks, and audit logging in one transaction
    # Roll back unless every check passes before committing changes
    args = parse_args()
    config = settings()
    checks = Checks()
    parquet_glob = f"{config['paths']['parquet_folder']}/*.parquet"
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            migrate_schema(con, sample=args.sample, parquet_glob=parquet_glob)
            run_checks(con, sample=args.sample, config=config, checks=checks)
            record_run(con, "1.01", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back any uncommitted schema changes when a check fails or errors
            # Run ROLLBACK once before exiting or propagating the failure
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)
    finally:
        # Close the DuckDB connection so file locks are always released
        # Run close inside finally regardless of check pass or failure
        con.close()


if __name__ == "__main__":
    main()
