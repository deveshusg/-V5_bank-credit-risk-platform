import argparse
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(MODULE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd

import model_risk_common as mr
from residential_mortgages.shared import Checks, connect, record_run

MODULE_DIRS = {2: "2_probability_of_default", 3: "3_loss_and_exposure", 4: "4_ifrs9_provisions", 5: "5_capital", 6: "6_stress_testing"}
SECTIONS = ("Purpose", "Regulatory basis", "Method", "Data and population", "Key assumptions", "Limitations",
            "Alternatives considered", "Conclusion")
GAP_SEVERITY = {"Purpose": "medium", "Regulatory basis": "medium", "Method": "medium", "Data and population": "medium",
                "Key assumptions": "medium", "Limitations": "low", "Alternatives considered": "low", "Conclusion": "medium"}
REG_PATTERN = re.compile(r"(BCBS[^.;,()]*?\d{4}|CRE\d+\.\d+(?:\s*[-–]\s*\d+\.\d+)?|CRE\d+|RBC\d+(?:\.\d+)?|B5\.5\.\d+|(?<![\d.])5\.[45]\.\d+(?:\(b\))?|Appendix A)")
ASSUMPTION_WORDS = ("assum", "proxy", "simplif", "illustrative", "static balance", "held at", "flat at", "treated as", "choice", "stand in")
ALTERNATIVE_WORDS = ("alternative", "challenger", "benchmark", "instead of", "rather than", "sensitivity", "compared with")
LIMIT_WORDS = ("limitation", "warn", "too few", "thin", "not significant", "does not enter", "misses", "under-predict", "over-predict")


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 7.2 conceptual soundness")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def step_sections(readme: str, steps: list[str]) -> list[tuple[int, str]]:
    # Every '### Step X.Y' block of a module README for the given steps (script description and results), with line numbers
    # A block runs to the next heading of level 2 or 3
    lines = readme.splitlines()
    out = []
    for i, line in enumerate(lines):
        if any(line.startswith(f"### Step {s} ") for s in steps):
            j = i + 1
            while j < len(lines) and not lines[j].startswith(("## ", "### ")):
                j += 1
            out.extend((k + 1, lines[k]) for k in range(i + 1, j))
    return out


def module_regulation(readme: str) -> list[tuple[int, str]]:
    # The module's regulation section ('Regulatory framework used', 'Regulation and modelling choices', 'IFRS 9 staging rules ...')
    # Used as the fallback source of paragraphs and assumptions shared by all models of the module
    lines = readme.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("## ") and ("egulat" in line):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("## "):
                j += 1
            return [(k + 1, lines[k]) for k in range(i + 1, j)]
    return []


def sentences(block: list[tuple[int, str]]) -> list[tuple[int, str]]:
    # Split README lines into sentences, keeping each sentence's line number
    # Bullets and inline code markers are stripped
    out = []
    for n, line in block:
        text = line.strip().lstrip("-*0123456789. ").replace("**", "")
        for s in re.split(r"(?<=[.;])\s+(?=[A-Z(`])", text):
            if len(s) > 25:
                out.append((n, s.strip()))
    return out


def pick(sents: list[tuple[int, str]], words: tuple, limit: int = 8) -> list[tuple[int, str]]:
    # Sentences containing any keyword, first occurrence of each sentence only
    # Capped so the documents stay readable
    seen, out = set(), []
    for n, s in sents:
        if any(w in s.lower() for w in words) and s not in seen:
            seen.add(s)
            out.append((n, s))
    return out[:limit]


VERDICT_WORDS = {"green": "green", "approved": "green", "amber": "amber", "approved with conditions": "amber", "red": "red",
                 "not approved": "red", "not applicable": "not applicable", "benchmark only": "benchmark only"}
RANK = {"red": 3, "amber": 2, "green": 1, "not applicable": 0, "benchmark only": 0}


def verdict(block: list[tuple[int, str]]) -> tuple[str | None, int | None, str | None]:
    # The model verdict stated in the README: bold verdict words after 'verdict' or 'assessment status' on a line,
    # approval phrases mapped to colours, the worst colour across lines wins; plain words only when nothing is bold
    best = (None, None, None)
    for n, line in block:
        low = line.lower()
        pos = max(low.find("verdict"), low.find("assessment status"))
        if pos < 0:
            continue
        tail = low[pos:]
        words = re.findall(r"\*\*`?(approved with conditions|not approved|approved|green|amber|red|not applicable|benchmark only)`?\*\*", tail)
        if not words:
            plain = re.search(r"\b(approved with conditions|not approved|approved|green|amber|red|not applicable|benchmark only)\b", tail)
            words = [plain.group(1)] if plain else []
        for w in words:
            c = VERDICT_WORDS[w]
            if best[0] is None or RANK[c] > RANK[best[0]]:
                best = (c, n, line.strip().lstrip("- ").replace("**", ""))
    return best


def build(con, inv: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    # One document per tier 1-2 model, the section status table and the findings (gaps, amber / red verdicts, PD verdict criteria)
    # Each finding cites a table, column and value that exist in the database, plus the README line it came from
    docs, status, findings = [], [], []
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()}
    limits = con.execute("SELECT category, data_limit, rows, note FROM data_limits ORDER BY rows DESC LIMIT 5").df()
    (out_dir / "conceptual_soundness").mkdir(parents=True, exist_ok=True)
    for m in inv[inv.risk_tier <= 2].itertuples():
        path = REPO_ROOT / "residential_mortgages" / MODULE_DIRS[m.module] / "README.md"
        rel = path.relative_to(REPO_ROOT)
        readme = path.read_text()
        steps = [s.strip() for s in m.steps.split(",")]
        own = sentences(step_sections(readme, steps))
        intro = [(k + 1, l) for k, l in enumerate(readme.splitlines()) if k < next(i for i, x in enumerate(readme.splitlines()) if x.startswith("## "))]
        reg = sentences(module_regulation(readme)) + sentences(intro)
        n_find = 0

        def add_finding(severity, text, table, column, value, source, remediation):
            nonlocal n_find
            n_find += 1
            findings.append(dict(finding_id=mr.finding_id("7.2", m.model_id, n_find), model_id=m.model_id, source_step="7.2",
                                 severity=severity, text=text, evidence_table=table, evidence_column=column, evidence_value=str(value),
                                 evidence_source=source, owner_role=m.owner_role, remediation=remediation, status="open"))

        paras = sorted({p.replace(" ", "") for _, s in own for p in REG_PATTERN.findall(s)})
        paras_src = "model section"
        if not paras:
            paras = sorted({p.replace(" ", "") for _, s in reg for p in REG_PATTERN.findall(s)})
            paras_src = "module regulation section"
        counts = []
        for t in [x.strip() for x in m.output_tables.split(",")]:
            if t in tables:
                cols = {r[0] for r in con.execute(f"DESCRIBE {t}").fetchall()}
                n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                snaps = con.execute(f"SELECT COUNT(DISTINCT snapshot_month) FROM {t}").fetchone()[0] if "snapshot_month" in cols else None
                counts.append(f"`{t}`: {n:,} rows" + (f" over {snaps} snapshots" if snaps else ""))
        assum = pick(own + reg, ASSUMPTION_WORDS)
        alts = pick([(n, x) for n, x in own if not x.startswith("Outputs")], ALTERNATIVE_WORDS)
        lims = pick(own, LIMIT_WORDS)
        light, vline, vtext = verdict(step_sections(readme, steps))
        if light is None and m.module == 2 and "pd_model_verdict" in tables:
            r = con.execute("SELECT light, verdict FROM pd_model_verdict WHERE criterion = 'overall_model_verdict'").fetchone()
            if r:
                light, vline, vtext = r[0], None, f"Module 2 overall PD verdict `{r[1]}` ({r[0]}) in `pd_model_verdict`"
        conclusion = {"green": "Fit for purpose.", "amber": "Fit for purpose with findings; see the findings below.",
                      "red": "Not fit for purpose until the findings are remediated.",
                      "not applicable": "Rule-based calculator; conceptual soundness rests on the regulatory text and the hand-worked checks.",
                      "benchmark only": "Benchmark only; not used for a regulatory figure."}.get(light)
        content = {
            "Purpose": f"{m.name}. Uses: {m.uses}. Kind: {m.kind}. Risk tier {m.risk_tier}.",
            "Regulatory basis": (f"Paragraphs cited in the {paras_src} of `{rel}`: " + ", ".join(paras) + ".") if paras else None,
            "Method": m.method + (f" (`{rel}`, steps {m.steps})" if own else ""),
            "Data and population": "; ".join(counts) + "." if counts else None,
            "Key assumptions": "\n".join(f"- {s} (`{rel}` line {n})" for n, s in assum) or None,
            "Limitations": "\n".join([f"- {s} (`{rel}` line {n})" for n, s in lims]
                                     + [f"- Data limit ({r.category}): {r.data_limit}, {int(r.rows):,} rows; {r.note} (`data_limits`)" for r in limits.itertuples()])
                           or None,
            "Alternatives considered": "\n".join(f"- {s} (`{rel}` line {n})" for n, s in alts) or None,
            "Conclusion": (f"{conclusion} Stated verdict: {vtext}" + (f" (`{rel}` line {vline})" if vline else "")) if conclusion else None,
        }
        body = [f"# Conceptual soundness: {m.model_id} {m.name}\n", f"Module {m.module}, steps {m.steps}; owner {m.owner_role}; "
                f"validator {m.validator_role}. Written from the tables and `{rel}`; refreshed on every run.\n"]
        for sec in SECTIONS:
            text = content[sec]
            status.append(dict(model_id=m.model_id, section=sec, status="complete" if text else "gap",
                               note=None if text else "nothing recorded in the README or tables"))
            body.append(f"## {sec}\n\n{text if text else 'Gap: nothing recorded. See findings.'}\n")
            if not text:
                add_finding(GAP_SEVERITY[sec], f"Conceptual soundness gap: no {sec.lower()} recorded for {m.name}",
                            "model_inventory", "model_id", m.model_id, str(rel), f"Record the {sec.lower()} in the module README and rerun 7.2")
        if light in ("amber", "red"):
            add_finding("high" if light == "red" else "medium", f"Model verdict {light}: {vtext}", "model_inventory", "model_id", m.model_id,
                        f"{rel} line {vline}" if vline else "pd_model_verdict", "Address the stated weakness or record a compensating control and re-assess the verdict")
        if m.model_id == "M2-TTC" and "pd_model_verdict" in tables:
            for r in con.execute("SELECT criterion, value, light, note FROM pd_model_verdict WHERE light IN ('amber', 'red') AND criterion <> 'overall_model_verdict'").df().itertuples():
                add_finding("high" if r.light == "red" else "medium", f"PD approval criterion {r.criterion} is {r.light}: {r.note}",
                            "pd_model_verdict", "light", r.criterion, "pd_model_verdict", "Investigate the criterion and remediate or justify")
        found_here = [f for f in findings if f["model_id"] == m.model_id]
        if found_here:
            body.append("## Findings\n\n" + mr.markdown_table(pd.DataFrame(found_here)[["finding_id", "severity", "text", "evidence_table",
                                                                                         "evidence_value", "remediation"]]))
        p = out_dir / "conceptual_soundness" / f"{m.model_id}.md"
        p.write_text("\n".join(body))
        docs.append(p)
    return pd.DataFrame(status), pd.DataFrame(findings), docs


def run_checks(con, checks: Checks, inv, status: pd.DataFrame, findings: pd.DataFrame, docs: list[Path]) -> None:
    # Self-tests; every tier 1-2 model has a document with all sections; every gap became a finding; every cited table and column exists
    for name, ok, detail in mr.run_self_tests():
        checks.add(name, ok, detail)
    want = set(inv[inv.risk_tier <= 2].model_id)
    missing = []
    for mid in want:
        p = next((d for d in docs if d.stem == mid), None)
        text = p.read_text() if p else ""
        missing += [f"{mid}:{s}" for s in SECTIONS if f"## {s}\n" not in text]
    checks.add("every_tier_1_2_model_has_a_complete_document", len(docs) == len(want) and not missing,
               f"documents={len(docs)} for {len(want)} tier 1-2 models, missing sections={missing or 'none'}")
    gaps = status[status.status == "gap"]
    gap_findings = findings[findings.text.str.startswith("Conceptual soundness gap")] if len(findings) else findings
    checks.add("every_gap_is_a_finding", len(gaps) == len(gap_findings), f"gaps={len(gaps)}, gap findings={len(gap_findings)}")
    cols = {(r[0], r[1]) for r in con.execute("SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'main'").fetchall()}
    bad = [f"{r.evidence_table}.{r.evidence_column}" for r in findings.itertuples() if (r.evidence_table, r.evidence_column) not in cols]
    cited = {t.strip("`") for d in docs for t in re.findall(r"`([a-z0-9_]+)`: [\d,]+ rows", d.read_text())}
    tbl = {c[0] for c in cols}
    checks.add("every_cited_table_and_column_exists", not bad and cited <= tbl,
               f"finding evidence columns missing={bad or 'none'}; tables cited in documents={len(cited)}, missing={sorted(cited - tbl) or 'none'}")


def main() -> None:
    # Write the conceptual soundness documents and findings, run every check, commit, then write the summary CSV
    # Documents are written before the commit because the checks read them; tables are committed only if every check passes
    args = parse_args()
    checks = Checks()
    out = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        inv = con.execute("SELECT * FROM model_inventory").df()
        status, findings, docs = build(con, inv, out)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            for name, frame in (("conceptual_soundness", status), ("model_findings", findings)):
                con.register("frame_view", frame)
                con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame_view")
                con.unregister("frame_view")
            sev = findings.severity.value_counts().to_dict() if len(findings) else {}
            print(f"Database: {'sample' if args.sample else 'full'}; documents={len(docs)}; sections complete={int((status.status == 'complete').sum())}"
                  f"/{len(status)}; findings={len(findings)} (" + ", ".join(f"{k} {sev.get(k, 0)}" for k in mr.SEVERITIES) + ")")
            run_checks(con, checks, inv, status, findings, docs)
            checks.finish()
            record_run(con, "7.2", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        summ = status.pivot_table(index="model_id", columns="status", values="section", aggfunc="count", fill_value=0).reset_index()
        nf = findings.groupby("model_id").size().rename("findings").reset_index() if len(findings) else pd.DataFrame(columns=["model_id", "findings"])
        summ = summ.merge(nf, on="model_id", how="left").fillna({"findings": 0})
        p = out / "conceptual_soundness_summary.csv"
        summ.to_csv(p, index=False)
        print(f"Wrote {p.relative_to(REPO_ROOT)} and {len(docs)} documents under {(out / 'conceptual_soundness').relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
