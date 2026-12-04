import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, connect, record_run

# Fields that describe how a loan ended or what was lost: never a model input (they are the outcome)
QUARANTINED = {
    "zero_balance_code", "zero_balance_date", "exit_reason", "upb_at_removal",
    "foreclosure_date", "disposition_date", "last_paid_date", "foreclosure_writeoff",
    "principal_forgiveness", "servicer_activity", "repurchase_make_whole_flag",
}
# Loss amounts: measured for LGD (realised loss), never used as an input
LOSS_AMOUNTS = {
    "asset_recovery_costs", "foreclosure_costs", "holding_taxes", "misc_holding_expenses",
    "preservation_repair_costs", "credit_enhancement_proceeds", "net_sales_proceeds",
    "other_foreclosure_proceeds", "repurchase_make_whole_proceeds",
}
MONTHLY_KEYS = {"loan_id", "acquisition_quarter", "reporting_period"}
LOANS_KEYS = {"loan_id", "acquisition_quarter"}

# Economy tables from step 1.03: only the "known at" columns (publication lag applied) may be inputs
ECONOMY = {
    "economy_monthly": {
        "key": ["period", "reporting_period", "year", "month", "quarter_label"],
        "known": ["federal_funds_known_pct", "unemployment_known_pct", "national_hpi_known_sa"],
        "portfolio": ["new_loan_rate_pct", "new_loans_count"],
    },
    "state_house_prices_monthly": {
        "key": ["state", "period", "year", "month", "quarter_label", "known_quarter_label"],
        "known": ["house_price_index_known_sa"],
        "portfolio": [],
    },
}
PERMITTED_ALL = "PD, LGD, EAD"
# Reviewed class changes against V4; any other difference fails the check until it is reviewed and added here
# Reviewed differences from V4: (table, field, V4 class, V4 usable, new class, new usable)
EXPECTED_V4_CHANGES = {("loan_months", "servicer_activity", "monthly", True, "quarantined", False)}
FULL_POPULATION_LOANS = 57_597_528


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.12a leakage audit")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def classify(table: str, field: str, group: str | None) -> tuple[str, int | None, bool, str, str]:
    # Return class, lag in months, usable as input, permitted uses and the plain reason for one field
    # Loan fields follow the data dictionary group; economy fields follow the known-at rule of step 1.03
    if table == "loans":
        if field in LOANS_KEYS:
            return "key", None, False, "none", "identifier used to join tables"
        return "origination", 0, True, PERMITTED_ALL, "known when the loan is approved"
    if table == "loan_months":
        if field in MONTHLY_KEYS:
            return "key", None, False, "none", "identifier or month used to join tables"
        if field in LOSS_AMOUNTS:
            return ("quarantined", None, False, "LGD only",
                    "loss or recovery amount after default: used to measure realised loss, never as an input")
        if field == "servicer_activity":
            return ("quarantined", None, False, "none",
                    "servicing activity flag is often set by default-related servicing actions: kept out as a precaution")
        if field in QUARANTINED:
            return ("quarantined", None, False, "none",
                    "describes how or when the loan ended: part of the outcome, never an input")
        return ("monthly", 1, True, PERMITTED_ALL,
                f"monthly {group or 'performance'} field: use only the value from the month before")
    spec = ECONOMY[table]
    if field in spec["key"]:
        return "key", None, False, "none", "date or state used to join economy data"
    if field in spec["known"]:
        return ("economy", 0, True, PERMITTED_ALL,
                "value as it was published at the time (publication lag already applied in step 1.03)")
    if field in spec["portfolio"]:
        # Approved exception to the known-at rule (user decision): not a published series, so no revision lag
        return ("economy", 1, True, PERMITTED_ALL,
                "built from the month's new Fannie Mae loans: known once the month closes; treatment: approved"
                " exception to the known-at rule, use the value from the month before")
    return ("economy", None, False, "none",
            "revised series or change built from it: not known at the time; use the known-at column")


def build_rows(con) -> list[tuple]:
    # Classify every data dictionary field plus every column of the two economy tables
    # Attach the full-population restatement count to origination fields
    restated = dict(
        con.execute(
            "SELECT column_name, SUM(loans_restated) FROM origination_restatements GROUP BY 1"
        ).fetchall()
    )
    fields = con.execute(
        'SELECT "table", field, "group" FROM data_dictionary ORDER BY "table", layout_position, field'
    ).fetchall()
    for table in ECONOMY:
        fields += [
            (table, r[0], None)
            for r in con.execute(f"DESCRIBE {table}").fetchall()
        ]
    rows = []
    for table, field, group in fields:
        cls, lag, usable, permitted, reason = classify(table, field, group)
        loans_restated = int(restated.get(field) or 0) if cls == "origination" else 0
        if loans_restated:
            reason += (
                f"; corrected later for {loans_restated:,} loans (full population): loans holds the corrected"
                " value, which could leak if the correction was made after the loan went bad; treatment: stays"
                " usable (user decision), check the as-of value before final model use"
            )
        rows.append((field, table, cls, lag, usable, permitted, loans_restated, reason))
    return rows


def write_table(con, rows: list[tuple]) -> None:
    # Keep the moved V4 classification once as field_leakage_v4, then rebuild field_leakage
    # The V4 copy is detected by its old column source_object and is never changed afterwards
    old_cols = {r[0] for r in con.execute("DESCRIBE field_leakage").fetchall()}
    has_v4 = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'field_leakage_v4'"
    ).fetchone()[0]
    if "source_object" in old_cols and not has_v4:
        con.execute("CREATE TABLE field_leakage_v4 AS SELECT * FROM field_leakage")
    con.execute(
        """
        CREATE OR REPLACE TABLE field_leakage (
            field VARCHAR, "table" VARCHAR, class VARCHAR, lag_months INTEGER,
            usable_as_feature BOOLEAN, permitted_for VARCHAR, loans_restated BIGINT, reason VARCHAR
        )
        """
    )
    con.executemany("INSERT INTO field_leakage VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)


def run_checks(con, checks: Checks) -> list[tuple]:
    # a: one class per dictionary field; b: no quarantined or non-input field in steps 1.09-1.11b;
    # c: differences against the V4 classification, each listed with the reason
    dict_rows, matched, extra_classes = con.execute(
        """
        SELECT COUNT(*), COUNT(l.field),
               (SELECT COUNT(*) FROM (SELECT "table", field FROM field_leakage
                                      GROUP BY ALL HAVING COUNT(*) > 1))
        FROM data_dictionary d
        LEFT JOIN field_leakage l ON l."table" = d."table" AND l.field = d.field
        """
    ).fetchone()
    bad_class = con.execute(
        "SELECT COUNT(*) FROM field_leakage "
        "WHERE class NOT IN ('key', 'origination', 'monthly', 'quarantined', 'economy')"
    ).fetchone()[0]
    checks.add(
        "every_field_has_one_class",
        dict_rows == matched and extra_classes == 0 and bad_class == 0,
        f"dictionary_fields={dict_rows}, classified={matched}, duplicates={extra_classes}, unknown_class={bad_class}",
    )

    # Field columns of the step 1.09-1.11b screening tables (all built on loans)
    used = {
        "field_information_value": ["field"], "field_woe_bands": ["field"],
        "field_correlations": ["field_a", "field_b"], "field_association": ["field_a", "field_b"],
        "field_vif": ["field"], "era_stability": ["field"],
    }
    present = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    missing = [t for t in used if t not in present]
    used_sql = " UNION ".join(f'SELECT "{c}" AS f FROM {t}' for t in used if t in present for c in used[t])
    hits = con.execute(
        f"""
        SELECT u.f, COALESCE(l.class, 'not classified')
        FROM ({used_sql}) u
        LEFT JOIN field_leakage l ON l."table" = 'loans' AND l.field = u.f
        WHERE l.field IS NULL OR NOT l.usable_as_feature OR l.class <> 'origination'
        """
    ).fetchall() if used_sql else []
    checks.add(
        "screening_tables_use_inputs_only",
        not missing and not hits,
        f"tables_checked={len(used) - len(missing)}/{len(used)}, missing_tables={missing or 'none'}, "
        f"bad_fields={hits or 'none'}",
    )

    changes = con.execute(
        """
        WITH v4 AS (
            SELECT field_name AS field,
                   CASE source_object WHEN 'loans_table' THEN 'loans' ELSE 'loan_months' END AS "table",
                   CASE field_class WHEN 'monthly_lag_1' THEN 'monthly' ELSE field_class END AS v4_class,
                   usable_as_feature AS v4_usable
            FROM field_leakage_v4
        )
        SELECT l.field, l."table", v4.v4_class, l.class, l.reason, v4.v4_usable, l.usable_as_feature
        FROM field_leakage l
        LEFT JOIN v4 USING (field, "table")
        WHERE l."table" IN ('loans', 'loan_months')
          AND (v4.v4_class IS DISTINCT FROM l.class OR v4.v4_usable IS DISTINCT FROM l.usable_as_feature)
        ORDER BY 2, 1
        """
    ).fetchall()
    # Pass only when the differences are exactly the reviewed ones, so a new silent reclassification fails
    # (the old and new class and usability are compared too, not only which fields changed)
    unexpected = {(t, f, old, ou, new, nu) for f, t, old, new, _, ou, nu in changes} ^ EXPECTED_V4_CHANGES
    checks.add(
        "differences_from_v4_are_reviewed",
        not unexpected,
        f"changed_fields={len(changes)}, unreviewed_or_missing={sorted(unexpected) or 'none'}"
        + "".join(f"\n    {t}.{f}: {old} -> {new} ({why.split(';')[0]})" for f, t, old, new, why, *_ in changes),
    )

    restated = con.execute(
        "SELECT COUNT(*), MAX(loans_restated), arg_max(field, loans_restated) "
        "FROM field_leakage WHERE loans_restated > 0"
    ).fetchone()
    if restated[0]:
        checks.warn(
            "restated_origination_fields",
            f"{restated[0]} origination fields were corrected after delivery for some loans; loans holds the "
            f"latest value. Largest: {restated[2]} ({restated[1]:,} of {FULL_POPULATION_LOANS:,} loans, "
            f"{restated[1] / FULL_POPULATION_LOANS:.1%})",
        )
    return changes


def main() -> None:
    # Rebuild field_leakage and run the checks inside one transaction; export the CSV after commit
    # A failed check rolls back so the earlier table stays in place
    args = parse_args()
    checks = Checks()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            rows = build_rows(con)
            write_table(con, rows)
            counts = con.execute(
                "SELECT class, COUNT(*) FROM field_leakage GROUP BY 1 ORDER BY 1"
            ).fetchall()
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Control totals: fields={len(rows)}, " + ", ".join(f"{c}={n}" for c, n in counts))
            run_checks(con, checks)
            checks.finish()
            record_run(con, "1.12a", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "field_leakage.csv"
        con.execute(
            f"COPY (SELECT * FROM field_leakage ORDER BY \"table\", class, field) TO '{csv_path}' (HEADER)"
        )
        print(f"Wrote {csv_path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
