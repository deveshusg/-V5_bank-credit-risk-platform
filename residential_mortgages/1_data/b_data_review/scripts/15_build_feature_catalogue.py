import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, check_close_to_recompute, connect, record_run

# Identifiers of seller, servicer and small areas, and the two vintage dates: used to split the book, not as inputs
SEGMENTATION_ONLY = {
    "seller_name": "seller names change with mergers; use for concentration and segments only",
    "servicer_name": "servicer names change with transfers; use for segments only",
    "msa": "too many small areas; use the pooled groups of step 1.11a for segments",
    "zip3": "too many small areas; use the pooled groups of step 1.11a for segments",
    "orig_date": "stands for the vintage (when the loan was written), not borrower risk",
    "first_payment_date": "stands for the vintage (when the loan was written), not borrower risk",
}
BLANK_BAND_FILL = 0.95  # below this fill rate, blanks get their own band
# Weak (IV < 0.02) and repeating (|r| > 0.7, the weaker of the pair) fields are not usable as model inputs;
# a mix shift between eras (PSI > 0.25) is a treatment note only, else credit score and DTI would be dropped
MIN_FILL = 0.01  # below this fill rate the field is not usable
HIGH_PSI = 0.25
HIGH_VIF = 10.0
LEAKAGE_LOOK_IV = 0.5
WEAK_IV = 0.02


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.12b feature catalogue")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def lookup(con, sql: str) -> dict:
    # Read a two-column query into a {key: value} map
    return {tuple(r[:-1]) if len(r) > 2 else r[0]: r[-1] for r in con.execute(sql).fetchall()}


def permitted_use(cls: str, field: str, usable: bool) -> str:
    # Which models may use the field: application PD only has what is known at approval
    if cls in ("key", "quarantined") or not usable:
        return "not usable"
    if field in SEGMENTATION_ONLY:
        return "segmentation only"
    if cls == "origination":
        return "PD application, PD behavioural, LGD, EAD"
    return "PD behavioural, LGD, EAD"


def build_rows(con) -> list[tuple]:
    # One row per field of field_leakage: dictionary profile plus the findings of steps 1.05-1.11b
    # Each source is read on its own; treatment notes and status follow plain rules written below
    leak = con.execute(
        'SELECT field, "table", class, lag_months, loans_restated, permitted_for, usable_as_feature FROM field_leakage'
    ).fetchall()
    dictionary = {(t, f): (g, fr) for t, f, g, fr in con.execute(
        'SELECT "table", field, "group", fill_rate FROM data_dictionary').fetchall()}
    iv = {f: (v, m) for f, v, m in con.execute(
        "SELECT field, iv, monotonic FROM field_information_value").fetchall()}
    psi = lookup(con, "SELECT field, MAX(psi) FROM era_stability GROUP BY 1")
    vif = lookup(con, "SELECT field, vif FROM field_vif")
    impossible = lookup(con, "SELECT table_name, field, SUM(violation_count) FROM impossible_values GROUP BY 1, 2")
    ratio = lookup(con, "SELECT field, share FROM data_quality_checks WHERE \"check\" = 'blank_vs_filled_bad_rate'")
    # Fields with a real effect in the step 1.11b risk story stay in even when their IV is weak
    real_effect = {r[0] for r in con.execute(
        "SELECT DISTINCT dimension FROM story_comparisons WHERE verdict = 'real effect'").fetchall()}
    # Pairs that move together (|r| > 0.7, step 1.09): keep the stronger field (higher IV), drop the other
    repeats: dict[str, tuple[str, float]] = {}
    for a, b, r in con.execute(
        "SELECT field_a, field_b, pearson_r FROM field_correlations WHERE high_correlation ORDER BY ABS(pearson_r) DESC"
    ).fetchall():
        if a in repeats or b in repeats:
            continue
        weaker, stronger = (a, b) if (iv.get(a, (0,))[0] or 0) < (iv.get(b, (0,))[0] or 0) else (b, a)
        repeats[weaker] = (stronger, r)

    rows = []
    for field, table, cls, lag, restated, permitted_for, usable in leak:
        group, fill = dictionary.get((table, field), ("economy" if cls in ("economy", "key") else None, None))
        on_loans = table == "loans"
        f_iv, mono = iv.get(field, (None, None)) if on_loans else (None, None)
        f_psi = psi.get(field) if on_loans else None
        f_vif = vif.get(field) if on_loans else None
        n_bad = int(impossible.get((table, field)) or 0)
        f_ratio = ratio.get(field) if on_loans else None
        use = permitted_use(cls, field, usable)
        almost_empty = fill is not None and fill < MIN_FILL and use != "not usable"
        weak = (f_iv is not None and f_iv < WEAK_IV and field not in real_effect and use != "not usable"
                and field not in SEGMENTATION_ONLY)
        repeated = field in repeats and use != "not usable"
        if almost_empty or weak or repeated:
            use = "not usable"

        notes = []
        if cls == "quarantined":
            notes.append("loss amount: used only to measure realised loss" if permitted_for == "LGD only"
                         else "outcome or exit field: never an input")
        if cls == "monthly":
            notes.append("use the value from the month before")
        if cls == "economy":
            notes.append("revised series: not known at the time; use the known-at column" if lag is None
                         else "use the known-at value" if lag == 0
                         else "use the value from the month before (approved exception to the known-at rule)")
        if field in SEGMENTATION_ONLY:
            notes.append(SEGMENTATION_ONLY[field])
        if almost_empty:
            notes.append(f"almost always blank ({fill:.1%} filled): nothing to learn from")
        elif repeated:
            notes.append(f"repeats {repeats[field][0]} (r = {repeats[field][1]:.2f}), which is stronger")
        elif weak:
            notes.append(f"too weak to help (IV {f_iv:.3f} < {WEAK_IV})")
        if use not in ("not usable", "segmentation only"):
            if fill is not None and fill < BLANK_BAND_FILL:
                notes.append(f"blank kept as its own band ({1 - fill:.0%} blank)")
            if n_bad:
                notes.append(f"{n_bad:,} impossible values: treat as blank")
            if f_vif is not None and f_vif > HIGH_VIF:
                notes.append(f"overlaps other fields (VIF {f_vif:.0f}): keep one per group")
            if f_psi is not None and f_psi > HIGH_PSI:
                notes.append(f"mix shifted between eras (PSI {f_psi:.2f}): check by era")
            if f_iv is not None and f_iv > LEAKAGE_LOOK_IV:
                notes.append(f"very strong on its own (IV {f_iv:.2f}): confirm it is not leaking")
            if f_iv is not None and f_iv < WEAK_IV:
                notes.append(f"weak on its own (IV {f_iv:.3f}) but kept: a real effect in the step 1.11b risk story")
            if restated:
                notes.append(f"corrected after delivery for {restated:,} loans (full population): "
                             "check the as-of value before final model use")

        if use == "not usable":
            status = "not usable"
        elif use == "segmentation only" or any(
            k in n for n in notes
            for k in ("own band", "impossible", "VIF", "PSI", "leaking", "corrected after delivery", "exception")
        ):
            status = "approved with treatment"
        else:
            status = "approved"
        rows.append((field, table, group, cls, lag, use, fill, f_iv, mono, f_psi, f_vif, n_bad,
                     f_ratio, "; ".join(notes) or None, status))
    return rows


def write_table(con, rows: list[tuple]) -> None:
    # Keep the moved V4 catalogue once as feature_catalogue_v4 (detected by its old column source_object)
    # Then rebuild feature_catalogue in the V5 layout
    old_cols = {r[0] for r in con.execute("DESCRIBE feature_catalogue").fetchall()}
    has_v4 = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'feature_catalogue_v4'"
    ).fetchone()[0]
    if "source_object" in old_cols and not has_v4:
        con.execute("CREATE TABLE feature_catalogue_v4 AS SELECT * FROM feature_catalogue")
    con.execute(
        """
        CREATE OR REPLACE TABLE feature_catalogue (
            field VARCHAR, "table" VARCHAR, "group" VARCHAR, class VARCHAR, lag_months INTEGER,
            permitted_use VARCHAR, fill_rate DOUBLE, information_value DOUBLE, monotonic VARCHAR,
            max_era_psi DOUBLE, vif DOUBLE, impossible_value_count BIGINT, blank_vs_filled_ratio DOUBLE,
            treatment_note VARCHAR, status VARCHAR
        )
        """
    )
    con.executemany(f"INSERT INTO feature_catalogue VALUES ({', '.join('?' * 15)})", rows)
    # Statuses rest on provisional-outcome screens; say so wherever the table is read
    con.execute(
        "COMMENT ON TABLE feature_catalogue IS 'Weak-IV and correlation statuses use the provisional outcome "
        "(step 1.04b); provisional until rerun on the real default flag in step 1.32.'"
    )


def run_checks(con, checks: Checks) -> None:
    # One row per field; quarantined never usable; approved fields have a use and a lag;
    # every number equals its source table (joined in SQL, apart from the Python build)
    missing, dupes, total = con.execute(
        """
        SELECT (SELECT COUNT(*) FROM data_dictionary d
                WHERE NOT EXISTS (SELECT 1 FROM feature_catalogue c
                                  WHERE c."table" = d."table" AND c.field = d.field)),
               (SELECT COUNT(*) FROM (SELECT "table", field FROM feature_catalogue GROUP BY ALL HAVING COUNT(*) > 1)),
               (SELECT COUNT(*) FROM feature_catalogue)
        """
    ).fetchone()
    leak_rows, not_in_catalogue, not_in_leakage = con.execute(
        """
        SELECT (SELECT COUNT(*) FROM field_leakage),
               (SELECT COUNT(*) FROM (SELECT "table", field FROM field_leakage
                                      EXCEPT SELECT "table", field FROM feature_catalogue)),
               (SELECT COUNT(*) FROM (SELECT "table", field FROM feature_catalogue
                                      EXCEPT SELECT "table", field FROM field_leakage))
        """
    ).fetchone()
    checks.add(
        "one_row_per_field",
        missing == 0 and dupes == 0 and total == leak_rows and not_in_catalogue == 0 and not_in_leakage == 0,
        f"rows={total}, field_leakage={leak_rows}, dictionary_fields_missing={missing}, duplicates={dupes}, "
        f"leakage_not_in_catalogue={not_in_catalogue}, catalogue_not_in_leakage={not_in_leakage}",
    )
    bad_quarantine = con.execute(
        "SELECT COUNT(*) FROM feature_catalogue WHERE class = 'quarantined' AND status <> 'not usable'"
    ).fetchone()[0]
    checks.add("quarantined_not_usable", bad_quarantine == 0, f"quarantined_with_other_status={bad_quarantine}")
    bad_approved = con.execute(
        "SELECT COUNT(*) FROM feature_catalogue WHERE status LIKE 'approved%' "
        "AND (permitted_use IS NULL OR permitted_use = 'not usable' OR lag_months IS NULL)"
    ).fetchone()[0]
    checks.add("approved_have_use_and_lag", bad_approved == 0, f"approved_without_use_or_lag={bad_approved}")

    keys = ["table", "field", "monotonic"]
    values = ["fill_rate", "information_value", "max_era_psi", "vif", "impossible_value_count",
              "blank_vs_filled_ratio", "lag_months"]
    check_close_to_recompute(
        con,
        checks,
        "numbers_match_source_tables",
        f'SELECT "table", field, COALESCE(monotonic, \'-\') AS monotonic, {", ".join(values)} FROM feature_catalogue',
        """
        SELECT l."table", l.field, d.fill_rate,
               COALESCE(CASE WHEN l."table" = 'loans' THEN i.monotonic END, '-') AS monotonic,
               CASE WHEN l."table" = 'loans' THEN i.iv END AS information_value,
               CASE WHEN l."table" = 'loans' THEN e.psi END AS max_era_psi,
               CASE WHEN l."table" = 'loans' THEN v.vif END AS vif,
               COALESCE(x.n, 0) AS impossible_value_count,
               CASE WHEN l."table" = 'loans' THEN q.share END AS blank_vs_filled_ratio,
               l.lag_months
        FROM field_leakage l
        LEFT JOIN data_dictionary d ON d."table" = l."table" AND d.field = l.field
        LEFT JOIN field_information_value i ON i.field = l.field
        LEFT JOIN (SELECT field, MAX(psi) AS psi FROM era_stability GROUP BY 1) e ON e.field = l.field
        LEFT JOIN field_vif v ON v.field = l.field
        LEFT JOIN (SELECT table_name, field, SUM(violation_count) AS n FROM impossible_values GROUP BY 1, 2) x
               ON x.table_name = l."table" AND x.field = l.field
        LEFT JOIN data_quality_checks q ON q."check" = 'blank_vs_filled_bad_rate' AND q.field = l.field
        """,
        keys=keys,
        values=values,
    )


def write_markdown(con, path: Path, sample: bool) -> None:
    # Plain-words register: one section per status, one table per field group
    lines = [
        "# Feature catalogue (Module 1, step 1.12b)",
        "",
        f"Generated by `scripts/15_build_feature_catalogue.py` from the {'sample' if sample else 'full'} database. "
        "Do not edit by hand. Numbers are screening results on the provisional outcome (rerun in step 1.32).",
        "",
    ]
    for status in ("approved", "approved with treatment", "not usable"):
        rows = con.execute(
            """
            SELECT "group", field, "table", permitted_use, fill_rate, information_value, max_era_psi, vif,
                   treatment_note
            FROM feature_catalogue WHERE status = ? ORDER BY "group", "table", field
            """,
            [status],
        ).fetchall()
        lines += [f"## {status.capitalize()} ({len(rows)} fields)", ""]
        for group in dict.fromkeys(r[0] for r in rows):
            lines += [f"### {group}", "", "| Field | Table | Permitted use | Filled | IV | Max PSI | VIF | Note |",
                      "|---|---|---|---|---|---|---|---|"]
            for _, field, table, use, fill, iv, psi, vif, note in (r for r in rows if r[0] == group):
                fmt = lambda v, f: "" if v is None else format(v, f)
                lines.append(
                    f"| {field} | {table} | {use} | {fmt(fill, '.1%')} | {fmt(iv, '.3f')} | {fmt(psi, '.2f')} "
                    f"| {fmt(vif, '.1f')} | {note or ''} |"
                )
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    # Rebuild feature_catalogue and check it inside one transaction; write CSV and markdown after commit
    # A failed check rolls back so the earlier table stays in place
    args = parse_args()
    checks = Checks()
    stage_dir = Path(__file__).resolve().parents[1]
    output_dir = stage_dir / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            rows = build_rows(con)
            write_table(con, rows)
            counts = con.execute("SELECT status, COUNT(*) FROM feature_catalogue GROUP BY 1 ORDER BY 1").fetchall()
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Control totals: fields={len(rows)}, " + ", ".join(f"{s}={n}" for s, n in counts))
            run_checks(con, checks)
            checks.finish()
            record_run(con, "1.12b", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "feature_catalogue.csv"
        con.execute(f"COPY (SELECT * FROM feature_catalogue ORDER BY status, \"table\", field) TO '{csv_path}' (HEADER)")
        md_path = stage_dir / "feature_catalogue.md"
        if args.sample:
            md_path = output_dir / "feature_catalogue.md"  # the stage-level register comes from the full run
        write_markdown(con, md_path, args.sample)
        print(f"Wrote {csv_path.relative_to(REPO_ROOT)}")
        print(f"Wrote {md_path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
