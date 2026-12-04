from datetime import datetime
import os
import re
import shutil
import sys
import tomllib
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb

# Locate the repository root folder relative to this helper file
# Walk up two parent directories from residential_mortgages/shared.py
REPO_ROOT = Path(__file__).resolve().parent.parent
IST = ZoneInfo("Asia/Kolkata")


def now_ist() -> datetime:
    # Return the current timestamp in Indian Standard Time (Asia/Kolkata)
    # Call datetime.now with the Asia/Kolkata ZoneInfo timezone
    return datetime.now(IST)


def settings() -> dict:
    # Load project paths and data cutoffs from the root settings file
    # Open settings.toml in binary mode and parse it with tomllib
    with open(REPO_ROOT / "settings.toml", "rb") as handle:
        return tomllib.load(handle)


def regulatory_parameters() -> dict:
    # Load Basel and IFRS 9 parameter values and citations
    # Open regulatory_parameters.toml in binary mode and parse it with tomllib
    with open(REPO_ROOT / "regulatory_parameters.toml", "rb") as handle:
        return tomllib.load(handle)


def connect(sample: bool, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    # Open a DuckDB connection to the sample or full database with resource limits applied
    # Switch to REPO_ROOT, ensure temp_directory exists, connect, and apply [duckdb] settings
    os.chdir(REPO_ROOT)
    config = settings()
    # Let separate builds work on their own copy of the sample or full database
    # Check V5_SAMPLE_DATABASE or V5_FULL_DATABASE before falling back to settings.toml
    env_key = "V5_SAMPLE_DATABASE" if sample else "V5_FULL_DATABASE"
    key = "sample_database" if sample else "full_database"
    override = os.environ.get(env_key)
    db_path = REPO_ROOT / (override or config["paths"][key])
    duckdb_cfg = config["duckdb"]
    (REPO_ROOT / duckdb_cfg["temp_directory"]).mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=read_only)
    con.execute(f"SET memory_limit = '{duckdb_cfg['memory_limit']}'")
    con.execute(f"SET threads = {int(duckdb_cfg['threads'])}")
    con.execute(f"SET temp_directory = '{duckdb_cfg['temp_directory']}'")
    return con


class Checks:
    def __init__(self) -> None:
        # Initialise counters and IST start time for tracking validation results
        # Store passed, total, warnings counts and capture the run start timestamp in IST
        self.passed = 0
        self.total = 0
        self.warnings = 0
        self.warning_lines = []
        self.started_at_ist = now_ist()

    def add(self, name: str, passed: bool, detail: str) -> None:
        # Record and print the result of a single validation check
        # Format the line as PASS or FAIL followed by the check name and detail
        ok = bool(passed)
        self.total += 1
        if ok:
            self.passed += 1
        label = "PASS" if ok else "FAIL"
        print(f"{label} {name}: {detail}")

    def warn(self, name: str, detail: str) -> None:
        # Record and print a non-fatal warning line during validation
        # Increment the separate warnings counter and print WARN with name and detail
        self.warnings += 1
        self.warning_lines.append(f"{name}: {detail}")
        print(f"WARN {name}: {detail}")

    def finish(self) -> None:
        # Print the overall check and warning summary and exit non-zero on failure
        # Report passed out of total plus warning count, then exit(1) if any check failed
        print(f"{self.passed} of {self.total} checks passed, {self.warnings} warnings")
        if self.passed < self.total:
            sys.exit(1)


def record_run(
    con: duckdb.DuckDBPyConnection,
    step: str,
    script: str,
    sample: bool,
    checks: Checks,
) -> None:
    # Append one execution audit row to run_log in IST inside the active transaction
    # Create run_log with _ist columns if missing, migrate old UTC columns once, and insert row
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS run_log (
            step VARCHAR,
            script VARCHAR,
            database VARCHAR,
            data_cut_month VARCHAR,
            started_at_ist TIMESTAMP,
            finished_at_ist TIMESTAMP,
            checks_passed INTEGER,
            checks_total INTEGER,
            warnings INTEGER,
            duckdb_version VARCHAR,
            warning_text VARCHAR
        )
        """
    )
    cols = {
        row[0]
        for row in con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_catalog = current_database() "
            "AND table_schema = 'main' AND table_name = 'run_log'"
        ).fetchall()
    }
    # Migrate legacy UTC started_at and finished_at columns once to IST (+ 5 h 30 min)
    # Add _ist columns, populate from old columns, and drop the old UTC columns
    if "started_at_ist" not in cols:
        con.execute("ALTER TABLE run_log ADD COLUMN started_at_ist TIMESTAMP")
    if "finished_at_ist" not in cols:
        con.execute("ALTER TABLE run_log ADD COLUMN finished_at_ist TIMESTAMP")
    if "warning_text" not in cols:
        con.execute("ALTER TABLE run_log ADD COLUMN warning_text VARCHAR")
    if "started_at" in cols:
        con.execute(
            "UPDATE run_log "
            "SET started_at_ist = started_at + INTERVAL '5 hours 30 minutes' "
            "WHERE started_at_ist IS NULL AND started_at IS NOT NULL"
        )
        con.execute("ALTER TABLE run_log DROP COLUMN started_at")
    if "finished_at" in cols:
        con.execute(
            "UPDATE run_log "
            "SET finished_at_ist = finished_at + INTERVAL '5 hours 30 minutes' "
            "WHERE finished_at_ist IS NULL AND finished_at IS NOT NULL"
        )
        con.execute("ALTER TABLE run_log DROP COLUMN finished_at")

    config = settings()
    started_ist = checks.started_at_ist.astimezone(IST).replace(tzinfo=None)
    finished_ist = now_ist().replace(tzinfo=None)
    con.execute(
        """
        INSERT INTO run_log (
            step,
            script,
            database,
            data_cut_month,
            started_at_ist,
            finished_at_ist,
            checks_passed,
            checks_total,
            warnings,
            duckdb_version,
            warning_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            step,
            script,
            "sample" if sample else "full",
            config["data"]["data_cut_month"],
            started_ist,
            finished_ist,
            checks.passed,
            checks.total,
            checks.warnings,
            duckdb.__version__,
            "; ".join(checks.warning_lines) or None,
        ],
    )


def check_matches_recompute(
    con: duckdb.DuckDBPyConnection,
    checks: Checks,
    name: str,
    stored_sql: str,
    recomputed_sql: str,
) -> None:
    # Pass only when the stored table equals a separate recompute from the source, row for row
    # Both queries return the same columns in the same order; round decimals the same way in both
    missing = con.execute(
        f"SELECT COUNT(*) FROM (({recomputed_sql}) EXCEPT ALL ({stored_sql}))"
    ).fetchone()[0]
    extra = con.execute(
        f"SELECT COUNT(*) FROM (({stored_sql}) EXCEPT ALL ({recomputed_sql}))"
    ).fetchone()[0]
    detail = f"rows differing from recompute: missing={missing:,}, extra={extra:,}"
    if missing or extra:
        first = con.execute(
            f"(({recomputed_sql}) EXCEPT ALL ({stored_sql})) LIMIT 1"
        ).fetchone()
        detail += f", first missing row={first}"
    checks.add(name, missing == 0 and extra == 0, detail)


def check_close_to_recompute(
    con: duckdb.DuckDBPyConnection,
    checks: Checks,
    name: str,
    stored_sql: str,
    recomputed_sql: str,
    keys: list[str],
    values: list[str],
    tolerance: float = 1e-9,
) -> None:
    # Pass only when every stored row has a recomputed row with the same keys and values within tolerance
    # Both queries name their columns the same; use for decimals where summing order changes the last digits
    on = " AND ".join(f's."{k}" = r."{k}"' for k in keys)
    differs = " OR ".join(
        f'(s."{v}" IS NULL) <> (r."{v}" IS NULL) OR ABS(s."{v}" - r."{v}") > {tolerance}'
        for v in values
    )
    stored_rows, recomputed_rows = con.execute(
        f"SELECT (SELECT COUNT(*) FROM ({stored_sql})), (SELECT COUNT(*) FROM ({recomputed_sql}))"
    ).fetchone()
    matched, different, largest = con.execute(
        f"""
        SELECT COUNT(*), COUNT(*) FILTER (WHERE {differs}),
               MAX(GREATEST({', '.join(f'ABS(s."{v}" - r."{v}")' for v in values)}))
        FROM ({stored_sql}) s JOIN ({recomputed_sql}) r ON {on}
        """
    ).fetchone()
    ok = stored_rows == recomputed_rows == matched and different == 0
    checks.add(
        name,
        ok,
        f"rows stored={stored_rows:,}, recomputed={recomputed_rows:,}, matched={matched:,}, "
        f"outside tolerance={different:,}, largest difference={largest or 0:.1e}",
    )


def new_parquet_folder(base_rel: str) -> str:
    # A fresh versioned folder for a full-run Parquet output, e.g. data/clean/book_snapshots_20261202_231500.
    # The view is pointed at it inside the transaction, so a crash before COMMIT leaves the old view and folder intact
    return f"{base_rel}_{now_ist():%Y%m%d_%H%M%S}"


def remove_other_parquet_folders(base_rel: str, keep_rel: str) -> None:
    # After COMMIT: delete the older folders of this output, and only those this pipeline makes: the plain legacy
    # name, the old staging names (.tmp, .bak, _building) and timestamped versions; a folder with any other name
    # (a manual copy such as book_snapshots_backup) is never touched
    base = REPO_ROOT / base_rel
    ours = re.compile(re.escape(base.name) + r"(|\.tmp|\.bak|_building|_\d{8}_\d{6})")
    for p in base.parent.iterdir() if base.parent.exists() else []:
        if p.is_dir() and ours.fullmatch(p.name) and p.name != Path(keep_rel).name:
            shutil.rmtree(p)
