import argparse
import csv
import os
import subprocess
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import pandas as pd

from residential_mortgages.shared import Checks, connect, record_run, settings

STAGE_DIR = Path(__file__).resolve().parents[1]
LAYOUT = REPO_ROOT / "residential_mortgages/1_data/b_data_review/fannie_mae_layout.csv"
NOTEBOOK = STAGE_DIR / "notebooks" / "34_feature_waterfall.ipynb"
# Features built in later steps from the loaded fields: current LTV (step 1.19) and loan-month features (step 1.22)
DERIVED = {
    "current_ltv_indexed": "step 1.19", "current_ltv_downward": "step 1.19", "current_ltv_known": "step 1.19",
    "months_behind_last_month": "step 1.22", "worst_arrears_6m": "step 1.22", "worst_arrears_12m": "step 1.22",
    "months_since_last_arrears": "step 1.22", "ever_modified": "step 1.22", "ever_forbearance_12m": "step 1.22",
    "payment_deferral_12m": "step 1.22", "balance_paid_down_share": "step 1.22", "months_on_book": "step 1.22",
    "rate_incentive": "step 1.22", "unemployment_change_12m": "step 1.22", "state_hpi_change_12m": "step 1.22",
    "orig_unemployment_pct": "step 1.22", "orig_fed_funds_pct": "step 1.22", "orig_national_hpi_change_12m": "step 1.22",
}
# Derived features are inputs for behavioural PD, LGD and EAD only (they use months after approval)
DERIVED_USE = "PD behavioural, LGD, EAD"
MODELS = ("PD application", "PD behavioural", "LGD", "EAD")
MAX_ERA_PSI = 0.25
# Hand-checked stages for representative glossary fields (stage 9 = final); positions 114-118 are stage 2
KNOWN_STAGES = {"Reference Pool ID": 3, "Loan Identifier": 4, "Borrower Credit Score at Origination": 9,
                "Current Loan Delinquency Status": 9, "Credit Enhancement Proceeds": 5, "Months to Amortization": 7}
STAGES = [
    (1, "Fields in the Fannie Mae glossary"),
    (2, "Not in the files (positions 114-118, added in 2026)"),
    (3, "Not loaded (identifier, administrative, empty, duplicate)"),
    (4, "Keys and dates kept to join, not features"),
    (5, "Quarantined for leakage (loss fields kept for LGD measurement only)"),
    (6, "Monthly fields: usable only as last month's value"),
    (7, "Screened out: mostly blank, weak, repeating another field, or segmentation only (era shift reviewed)"),
    (8, "Derived features and known-at economy data added"),
    (9, "Final feature set"),
]


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.22b feature waterfall")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def screen_reason(note: str | None, use: str) -> str:
    # Plain reason group for a field screened out at stage 7, taken from its catalogue note
    note = note or ""
    if use == "segmentation only":
        return "segmentation only"
    for key, label in (("almost always blank", "mostly blank"), ("repeats", "repeats another field"),
                       ("too weak", "weak (IV < 0.02)")):
        if key in note:
            return label
    return "not usable"


def build_waterfall(con) -> list[dict]:
    # One row per glossary field (stages 1-7 or final) plus one per added feature (stage 8)
    # A loaded glossary field is final when any of its loaded fields is approved in the catalogue
    cat = {(r[0], r[1]): r[2:] for r in con.execute(
        'SELECT "table", field, class, status, permitted_use, treatment_note, max_era_psi FROM feature_catalogue'
    ).fetchall()}
    leak = {(r[0], r[1]): r[2] for r in con.execute('SELECT "table", field, permitted_for FROM field_leakage').fetchall()}
    rows = []
    with open(LAYOUT, newline="", encoding="utf-8") as handle:
        for g in csv.DictReader(handle):
            base = {"field": g["glossary_name"], "position": int(g["position"]), "loaded_as": g["loaded_as"] or None}
            if g["in_files"] != "yes":
                rows.append({**base, "group": "not in files", "stage": 2, "reason": "added to the glossary in 2026"})
                continue
            if not g["loaded_as"]:
                rows.append({**base, "group": g["not_loaded_reason"], "stage": 3,
                             "reason": f"not loaded: {g['not_loaded_reason']}"})
                continue
            fields = [tuple(x.strip().split(".")) for x in g["loaded_as"].split(",")]
            info = [cat[f] for f in fields]
            approved = [f for f, i in zip(fields, info) if i[1].startswith("approved") and i[2] != "segmentation only"]
            classes = {i[0] for i in info}
            if approved:
                i = cat[approved[0]]
                psi = max((cat[f][4] or 0) for f in approved)
                # Stage 7 era screen: a shift above 0.25 is kept with treatment (checked by era), not removed
                rows.append({**base, "group": i[0], "stage": 9, "reason": f"final: {i[2]}" +
                             (" (last month's value)" if i[0] == "monthly" else "") +
                             (f"; unstable across eras (max era PSI {psi:.2f} > {MAX_ERA_PSI}): kept with treatment, "
                              "checked by era" if psi > MAX_ERA_PSI else ""),
                             "final_fields": [f"{t}.{n}" for t, n in approved], "permitted_use": i[2],
                             "unstable": psi > MAX_ERA_PSI})
            elif classes == {"key"}:
                rows.append({**base, "group": "key", "stage": 4, "reason": "identifier or month used to join tables"})
            elif "quarantined" in classes:
                lgd = any(leak.get(f) == "LGD only" for f in fields)
                rows.append({**base, "group": "quarantined", "stage": 5,
                             "reason": "outcome or loss field" + (": kept to measure LGD, never an input" if lgd else "")})
            else:
                i = info[0]
                rows.append({**base, "group": i[0], "stage": 7, "reason": screen_reason(i[3], i[2])})
    # Stage 8: catalogue features with no glossary position (built at load or economy) and later derived features
    positioned = {f for r in rows for f in (r.get("final_fields") or [])} | {
        x.strip() for r in rows if r["loaded_as"] for x in r["loaded_as"].split(",")}
    for (table, field), (cls, status, use, _, _) in sorted(cat.items()):
        if status.startswith("approved") and use != "segmentation only" and f"{table}.{field}" not in positioned:
            rows.append({"field": field, "position": None, "loaded_as": f"{table}.{field}", "group": cls, "stage": 8,
                         "reason": f"added: {'known-at economy data (step 1.03)' if cls == 'economy' else 'built at load'}"
                                   f"; {use}", "final_fields": [f"{table}.{field}"], "permitted_use": use})
    for field, step in DERIVED.items():
        rows.append({"field": field, "position": None, "loaded_as": None, "group": "derived", "stage": 8,
                     "reason": f"added: derived in {step}", "final_fields": [f"derived.{field}"],
                     "permitted_use": DERIVED_USE})
    return rows


def write_tables(con, rows: list[dict]) -> pd.DataFrame:
    # feature_waterfall (one row per field) and feature_waterfall_steps (fields in, removed or added, out per stage)
    names = dict(STAGES)
    wf = pd.DataFrame([{
        "field": r["field"], "glossary_position": r["position"], "loaded_as": r["loaded_as"], "group": r["group"],
        "stage_removed": "final" if r["stage"] in (8, 9) else f"{r['stage']}: {names[r['stage']]}",
        "added_at_stage_8": r["stage"] == 8, "reason": r["reason"],
        "final_fields": ", ".join(r.get("final_fields") or []) or None, "permitted_use": r.get("permitted_use"),
    } for r in rows])
    con.execute("CREATE OR REPLACE TABLE feature_waterfall AS SELECT * FROM wf")
    glossary = [r for r in rows if r["position"] is not None]
    steps, current = [], 0
    for n, name in STAGES:
        if n == 1:
            current = len(glossary)
            steps.append((n, name, current, 0, 0, current, "the 118 fields Fannie Mae documents"))
            continue
        removed = [r for r in glossary if r["stage"] == n] if n <= 7 else []
        added = [r for r in rows if r["stage"] == 8] if n == 8 else []
        reasons = pd.Series([r["reason"].split(";")[0] for r in removed + added]).value_counts()
        out = current - len(removed) + len(added)
        note = "; ".join(f"{k} ({v})" for k, v in reasons.items()) or (
            "none removed: allowed only as last month's value" if n == 6 else "")
        if n == 7:
            unstable = sum(1 for r in glossary if r.get("unstable"))
            note += (f"; reviewed, not removed: unstable across eras (max era PSI > {MAX_ERA_PSI}) ({unstable}), "
                     "kept with treatment and checked by era")
        steps.append((n, name, current, len(removed), len(added), out, note))
        current = out
    st = pd.DataFrame(steps, columns=["stage", "name", "fields_in", "removed", "added", "fields_out", "grouped_reasons"])
    con.execute("CREATE OR REPLACE TABLE feature_waterfall_steps AS SELECT * FROM st ORDER BY stage")
    return st


def run_checks(con, rows: list[dict], steps: pd.DataFrame, checks: Checks) -> None:
    # Every glossary field once; in = out + removed - added at every stage; final set = approved catalogue + derived
    with open(LAYOUT, newline="", encoding="utf-8") as handle:
        positions = [int(g["position"]) for g in csv.DictReader(handle)]
    seen = [r["position"] for r in rows if r["position"] is not None]
    names = [r["field"] for r in rows if r["position"] is not None]
    checks.add("every_glossary_field_once", sorted(seen) == sorted(positions) and len(set(seen)) == len(seen)
               and len(set(names)) == len(names),
               f"glossary={len(positions)}, in waterfall={len(seen)}, distinct positions={len(set(seen))}, "
               f"distinct names={len(set(names))}")
    # Known answer: hand-checked fields land at their expected stage, and positions 114-118 at stage 2
    got = {r["field"]: r["stage"] for r in rows if r["position"] is not None}
    wrong = [f for f, st in KNOWN_STAGES.items() if got.get(f) != st]
    wrong += [r["field"] for r in rows if r["position"] is not None and (r["position"] >= 114) != (r["stage"] == 2)]
    checks.add("known_fields_at_expected_stage", not wrong, f"checked={len(KNOWN_STAGES)} + positions 114-118, wrong={wrong[:3]}")
    # Model lists come from permitted_use; recompute it from the catalogue for every catalogue-backed final row
    bad_use = con.execute(
        """WITH f AS (SELECT field, permitted_use, TRIM(UNNEST(STRING_SPLIT(final_fields, ','))) AS ff
                      FROM feature_waterfall WHERE stage_removed = 'final')
           SELECT COUNT(*) FROM f LEFT JOIN feature_catalogue c ON ff = c."table" || '.' || c.field
           WHERE (c.field IS NULL AND NOT ff LIKE 'derived.%')
              OR (c.field IS NOT NULL AND c.permitted_use IS DISTINCT FROM f.permitted_use)"""
    ).fetchone()[0]
    empty = [m for m in MODELS if not any(m in (r.get("permitted_use") or "") for r in rows if r["stage"] in (8, 9))]
    checks.add("final_model_use_matches_catalogue", bad_use == 0 and not empty,
               f"final fields whose permitted use differs from the catalogue={bad_use}, models with no feature={empty}")
    bad = steps[steps["stage"] > 1].query("fields_in - removed + added != fields_out")
    checks.add("fields_in_equal_out_plus_removed", bad.empty, f"stages_not_adding_up={len(bad)}")
    final = {f for r in rows if r["stage"] in (8, 9) for f in r.get("final_fields") or []}
    catalogue = {f"{t}.{f}" for t, f in con.execute(
        "SELECT \"table\", field FROM feature_catalogue WHERE status LIKE 'approved%' "
        "AND permitted_use <> 'segmentation only'").fetchall()}
    derived = {f"derived.{f}" for f in DERIVED}
    checks.add("final_set_equals_catalogue_plus_derived", final == catalogue | derived,
               f"final={len(final)}, approved catalogue={len(catalogue)}, derived={len(derived)}, "
               f"missing={sorted((catalogue | derived) - final)[:3]}, extra={sorted(final - catalogue - derived)[:3]}")


def write_chart(steps: pd.DataFrame, path: Path) -> None:
    # Waterfall bars: grey = fields kept so far, red = removed, green = added
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for _, s in steps.iterrows():
        x = s["stage"]
        if x == 1 or x == 9:
            ax.bar(x, s["fields_out"], color="#2b6cb0")
            ax.text(x, s["fields_out"], f"{s['fields_out']}", ha="center", va="bottom", fontsize=9)
        elif s["added"]:
            ax.bar(x, s["added"], bottom=s["fields_in"], color="#68a063")
            ax.text(x, s["fields_out"], f"+{s['added']}", ha="center", va="bottom", fontsize=9)
        else:
            ax.bar(x, s["removed"], bottom=s["fields_out"], color="#c53030" if s["removed"] else "#a0aec0")
            ax.text(x, s["fields_in"], f"-{s['removed']}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(steps["stage"], [n.split(" (")[0].split(":")[0] for n in steps["name"]], rotation=25, ha="right",
                  fontsize=8)
    ax.set_ylabel("Fields")
    big = steps.loc[steps["removed"].idxmax()]
    ax.set_title(f"From {steps['fields_out'].iloc[0]} glossary fields to {steps['fields_out'].iloc[-1]} final features; "
                 f"most removed at stage {big['stage']} ({big['removed']} fields)\n"
                 "Feature waterfall (red = removed, green = added)", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_doc(con, steps: pd.DataFrame, path: Path) -> None:
    # One-page plain-words summary: stages with counts and reasons, then the final features by model
    lines = ["# Feature waterfall (Module 1, step 1.22b)", "",
             "Generated by `scripts/34_build_feature_waterfall.py`. How the 118 Fannie Mae glossary fields become the "
             "features the models may use.", "", "| Stage | Fields in | Removed | Added | Fields out | Why |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {s.stage}. {s.name} | {s.fields_in} | {s.removed} | {s.added} | {s.fields_out} | {s.grouped_reasons} |"
              for s in steps.itertuples()]
    lines += ["", "## Final features by model", ""]
    finals = con.execute(
        "SELECT field, permitted_use FROM feature_waterfall WHERE stage_removed = 'final' ORDER BY field").fetchall()
    for model in MODELS:
        # 'PD application' is not a substring of 'PD behavioural', so a plain list match is exact
        names = [f for f, use in finals if model in [u.strip() for u in use.split(",")]]
        lines.append(f"- **{model}** ({len(names)}): {', '.join(names)}")
    lines += ["", "Derived features (steps 1.19 and 1.22) use only months before the one being scored; application PD "
              "uses only what is known when the loan is approved. Fields whose mix shifted between eras (max era PSI "
              f"> {MAX_ERA_PSI}) are kept with treatment and checked by era; their reason says so."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_notebook() -> None:
    # Walk-through notebook on the fixed sample database, opened read-only; executed after this script commits
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [
        md("# Feature waterfall\n\nWe follow the 118 fields Fannie Mae documents and see, stage by stage, which "
           "ones we can use in the models and why the others are left out. We read the sample database only."),
        code("import duckdb\nfrom pathlib import Path\nfrom IPython.display import Image\n\n"
             "repo = Path.cwd().parents[3] if Path.cwd().name == 'notebooks' else Path.cwd()\n"
             "con = duckdb.connect()\n"
             "import os\n"
             "db_file = os.environ.get('V5_SAMPLE_DATABASE', 'data/mortgages_sample.duckdb')\n"
             "con.execute(f\"ATTACH '{repo / db_file}' AS db (READ_ONLY)\")\n"
             "con.sql('SELECT stage, name, fields_in, removed, added, fields_out FROM db.feature_waterfall_steps').df()"),
        md("**Takeaway:** most fields never become features: they are missing from the files, not loaded, keys, or "
           "outcome fields that would leak the answer."),
        code("con.sql(\"\"\"SELECT \"group\", COUNT(*) AS fields FROM db.feature_waterfall\n"
             "           WHERE stage_removed LIKE '3:%' GROUP BY 1 ORDER BY 2 DESC\"\"\").df()"),
        md("**Takeaway:** fields not loaded are mostly empty in the files, with a few identifiers and administrative "
           "fields."),
        code("con.sql(\"\"\"SELECT field, reason FROM db.feature_waterfall\n"
             "           WHERE stage_removed LIKE '5:%' ORDER BY field\"\"\").df()"),
        md("**Takeaway:** loss and recovery amounts are kept only to measure LGD; how a loan ended is the outcome, "
           "never an input."),
        code("con.sql(\"\"\"SELECT field, reason FROM db.feature_waterfall\n"
             "           WHERE stage_removed LIKE '7:%' ORDER BY reason, field\"\"\").df()"),
        md("**Takeaway:** screening drops fields that are mostly blank, too weak, or repeat a stronger field; a shift "
           "between eras (max era PSI > 0.25) is handled by checking by era, not by dropping the field."),
        code("con.sql(\"\"\"SELECT field, reason FROM db.feature_waterfall\n"
             "           WHERE reason LIKE '%unstable across eras%' ORDER BY field\"\"\").df()"),
        code("con.sql(\"\"\"SELECT field, reason FROM db.feature_waterfall\n"
             "           WHERE stage_removed = 'final' ORDER BY added_at_stage_8, field\"\"\").df()"),
        code("Image(str(repo / 'residential_mortgages/1_data/e_model_inputs/outputs/sample/feature_waterfall.png'))"),
        md("**Takeaway:** the final set is the approved feature catalogue plus the features we derive from earlier "
           "months, so every model input is known at the time it is used."),
    ]
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {
        "name": "python3", "display_name": "Python 3", "language": "python"}}), NOTEBOOK)


def main() -> None:
    # Build the two tables and check them inside one transaction; then chart, doc and notebook (sample run)
    # The notebook runs after the database is closed, because it opens the sample database read-only
    args = parse_args()
    checks = Checks()
    output_dir = STAGE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            rows = build_waterfall(con)
            steps = write_tables(con, rows)
            print(f"Database: {'sample' if args.sample else 'full'}")
            for s in steps.itertuples():
                print(f"  {s.stage}. {s.name}: in={s.fields_in}, removed={s.removed}, added={s.added}, out={s.fields_out}")
            run_checks(con, rows, steps, checks)
            checks.finish()
            record_run(con, "1.22b", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for table in ("feature_waterfall", "feature_waterfall_steps"):
            path = output_dir / f"{table}.csv"
            con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
            paths.append(path)
        write_chart(steps, output_dir / "feature_waterfall.png")
        write_doc(con, steps, output_dir / "feature_waterfall.md")
        paths += [output_dir / "feature_waterfall.png", output_dir / "feature_waterfall.md"]
    finally:
        con.close()
    if args.sample:
        write_notebook()
        subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(NOTEBOOK)],
                       check=True, capture_output=True, cwd=NOTEBOOK.parent)
        paths.append(NOTEBOOK)
    for path in paths:
        print(f"Wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
