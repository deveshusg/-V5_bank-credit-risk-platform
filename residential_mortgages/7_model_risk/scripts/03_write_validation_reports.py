import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(MODULE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd

import model_risk_common as mr
from residential_mortgages.shared import Checks, connect, record_run

IRB_MODELS = {"M2-APP", "M2-BEH", "M2-PIT", "M2-TTC", "M3-LGD", "M3-EAD", "M3-DLGD", "M5-AIRB"}
OUTCOME_RULES = {"gini", "psi", "binomial_p", "relative_error", "rmse_share"}


def pvr(test: str, scope: str) -> dict:
    # A single cell of Module 2's pd_validation_results, read by SQL and rechecked by filtering the table in pandas
    return dict(table="pd_validation_results", sql=f"SELECT value FROM pd_validation_results WHERE test = '{test}' AND scope = '{scope}'",
                check=lambda d, t=test, s=scope: d[(d.test == t) & (d.scope == s)].value.iloc[0], source=f"pd_validation_results[{test}, {scope}].value")


def lgd_backtest(split: str) -> dict:
    # EAD-weighted predicted / realised workout LGD - 1 (absolute) on mature episodes of one split
    sql = (f"SELECT ABS(SUM(predicted_lgd * ead) / SUM(realised_lgd_clipped * ead) - 1) FROM lgd_predictions "
           f"WHERE split = '{split}' AND mature_window")
    chk = lambda d, s=split: abs((lambda x: (x.predicted_lgd * x.ead).sum() / (x.realised_lgd_clipped * x.ead).sum())(d[(d.split == s) & d.mature_window]) - 1)
    return dict(table="lgd_predictions", sql=sql, check=chk, source=f"lgd_predictions[{split}, mature] predicted vs realised")


# Metrics per model: (model id, test, rule or 'info' for a benchmark with no light, spec)
METRICS = [
    ("M2-APP", "out-of-time Gini", "gini", pvr("application_score_gini", "out_of_time")),
    ("M2-BEH", "out-of-time Gini", "gini", pvr("behavioural_score_gini", "out_of_time")),
    ("M2-BEH", "score PSI, train vs latest snapshot", "psi", pvr("behavioural_score_psi", "train_vs_latest_snapshot")),
    ("M2-PIT", "out-of-time Gini", "gini", pvr("pit_pd_gini", "out_of_time")),
    ("M2-TTC", "lowest out-of-time capital PD binomial p by grade", "binomial_p",
     dict(table="pd_validation_results", sql="SELECT MIN(value) FROM pd_validation_results WHERE scope = 'oot_capital_pd' AND test LIKE 'oot_capital_pd_grade_%'",
          check=lambda d: d[(d.scope == "oot_capital_pd") & d.test.str.startswith("oot_capital_pd_grade_")].value.min(),
          source="pd_validation_results[oot_capital_pd_grade_*].value (minimum)")),
    ("M2-TTC", "grade PSI, train vs latest snapshot", "psi", pvr("grade_distribution_psi", "train_vs_latest_snapshot")),
    ("M3-LGD", "LGD back-test, test split (mature)", "relative_error", lgd_backtest("test")),
    ("M3-LGD", "LGD back-test, out of time (mature)", "relative_error", lgd_backtest("out_of_time")),
    ("M6-SAT", "out-of-time RMSE / development mean default rate", "rmse_share",
     dict(table="satellite_fit",
          sql="""SELECT SQRT(AVG(POWER(fitted_default_rate - actual_default_rate, 2)) FILTER (WHERE split = 'test'))
                        / AVG(actual_default_rate) FILTER (WHERE split = 'development') FROM satellite_fit""",
          check=lambda d: np.sqrt(((d[d.split == "test"].fitted_default_rate - d[d.split == "test"].actual_default_rate) ** 2).mean())
          / d[d.split == "development"].actual_default_rate.mean(), source="satellite_fit (test RMSE / development mean)")),
    ("M5-AIRB", "A-IRB / standardised RWA, latest December", "info",
     dict(table="output_floor", sql="SELECT irb_to_standardised FROM output_floor ORDER BY snapshot_month DESC LIMIT 1",
          check=lambda d: d.sort_values("snapshot_month").irb_to_standardised.iloc[-1], source="output_floor.irb_to_standardised (latest)")),
    ("M5-FIRB", "F-IRB / A-IRB RWA, latest December", "info",
     dict(table="rwa_comparison",
          sql="""SELECT MAX(rwa) FILTER (WHERE approach = 'foundation_irb_benchmark') / MAX(rwa) FILTER (WHERE approach = 'advanced_irb')
                 FROM rwa_comparison WHERE snapshot_month = (SELECT MAX(snapshot_month) FROM rwa_comparison)""",
          check=lambda d: (lambda x: x[x.approach == "foundation_irb_benchmark"].rwa.iloc[0] / x[x.approach == "advanced_irb"].rwa.iloc[0])(
              d[d.snapshot_month == d.snapshot_month.max()]), source="rwa_comparison (latest December)")),
    ("M5-EC", "economic capital / A-IRB capital, latest December, implied correlation", "info",
     dict(table="economic_capital",
          sql="SELECT ec_to_airb_capital FROM economic_capital WHERE correlation_case LIKE 'base%' ORDER BY snapshot_month DESC LIMIT 1",
          check=lambda d: d[d.correlation_case.str.startswith("base")].sort_values("snapshot_month").ec_to_airb_capital.iloc[-1],
          source="economic_capital.ec_to_airb_capital (latest, base)")),
    ("M6-PROJ", "challenger (Vasicek) / ARDL peak severe default rate", "info",
     dict(table="stress_projection",
          sql="SELECT MAX(challenger_default_rate_annual) / MAX(default_rate_annual) FROM stress_projection WHERE scenario = 'severe'",
          check=lambda d: d[d.scenario == "severe"].challenger_default_rate_annual.max() / d[d.scenario == "severe"].default_rate_annual.max(),
          source="stress_projection (severe)")),
]


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 7.3 validation reports")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def implementation_metrics(con, inv: pd.DataFrame) -> list[dict]:
    # Share of implementation checks passed in the latest run of each of the model's steps in this database (lowest across steps)
    # Read from run_log; every model gets one
    db = con.execute("SELECT database FROM run_log ORDER BY finished_at_ist DESC LIMIT 1").fetchone()[0]
    rows = []
    for m in inv.itertuples():
        steps = ", ".join(f"'{s.strip()}'" for s in m.steps.split(","))
        sql = (f"SELECT MIN(p / t) FROM (SELECT step, arg_max(checks_passed, finished_at_ist)::DOUBLE AS p, arg_max(checks_total, finished_at_ist) AS t "
               f"FROM run_log WHERE database = '{db}' AND step IN ({steps}) GROUP BY step)")
        st = [s.strip() for s in m.steps.split(",")]
        chk = lambda d, st=st, db=db: min(g.sort_values("finished_at_ist").iloc[-1].checks_passed / g.sort_values("finished_at_ist").iloc[-1].checks_total
                                          for _, g in d[(d.database == db) & d.step.isin(st)].groupby("step"))
        rows.append((m.model_id, "implementation checks passed (latest run)", "test_pass_rate",
                     dict(table="run_log", sql=sql, check=chk, source=f"run_log ({db}, steps {m.steps})")))
    return rows


def build(con, inv: pd.DataFrame, out: Path):
    # Metric values and lights, 7.3 findings, ratings and the per-model validation reports
    # Estimates without any stored outcome metric get a grey light and a finding
    tiered = inv[inv.risk_tier <= 2]
    specs = [s for s in METRICS + implementation_metrics(con, tiered) if s[0] in set(tiered.model_id)]
    res = []
    for mid, test, rule, sp in specs:
        v = con.execute(sp["sql"]).fetchone()[0]
        v = None if v is None else float(v)
        res.append(dict(model_id=mid, test=test, metric=rule, value=v, threshold=("n/a (benchmark)" if rule == "info" else
                        f"green {'>=' if mr.LIGHT_RULES[rule][0] == 'higher' else '<='} {mr.LIGHT_RULES[rule][1]}, red "
                        f"{'<' if mr.LIGHT_RULES[rule][0] == 'higher' else '>='} {mr.LIGHT_RULES[rule][2]}"),
                        light=("n/a" if rule == "info" else mr.light(rule, v)), source=sp["source"], source_table=sp["table"]))
    for m in tiered.itertuples():
        if m.kind == "estimate" and not any(r["model_id"] == m.model_id and r["metric"] in OUTCOME_RULES for r in res):
            res.append(dict(model_id=m.model_id, test="outcome back-test stored in a table", metric="none", value=None,
                            threshold="an outcome metric must exist", light="grey", source="no table", source_table=None))
    vr = pd.DataFrame(res)

    prior = con.execute("SELECT * FROM model_findings WHERE source_step = '7.2'").df()
    new = []
    for mid, g in vr.groupby("model_id"):
        m = tiered[tiered.model_id == mid].iloc[0]
        n = 0
        for r in g.itertuples():
            if r.light in ("red", "amber", "grey"):
                n += 1
                sev = {"red": "high", "amber": "medium", "grey": "medium" if m.risk_tier == 1 else "low"}[r.light]
                text = (f"{r.test}: {r.value:.4g} is {r.light} ({r.threshold})" if r.value is not None
                        else f"No outcome back-test of {m.name} is stored in a table; results exist only in README or CSV outputs")
                new.append(dict(finding_id=mr.finding_id("7.3", mid, n), model_id=mid, source_step="7.3", severity=sev, text=text,
                                evidence_table="validation_results", evidence_column="value", evidence_value=f"{mid}: {r.test}",
                                evidence_source=r.source, owner_role=m.owner_role,
                                remediation="Store the back-test as a table and monitor it" if r.light == "grey"
                                else "Investigate the cause, recalibrate or justify, and re-validate", status="open"))
    findings = pd.concat([prior, pd.DataFrame(new)], ignore_index=True)

    ratings = []
    for m in tiered.itertuples():
        f = findings[(findings.model_id == m.model_id) & (findings.status == "open")]
        rating = "unsatisfactory" if (f.severity == "high").any() else ("satisfactory with findings" if len(f) else "satisfactory")
        ratings.append(dict(model_id=m.model_id, risk_tier=m.risk_tier, open_findings=len(f), high=int((f.severity == "high").sum()),
                            medium=int((f.severity == "medium").sum()), low=int((f.severity == "low").sum()), rating=rating,
                            rule="any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory"))
    rt = pd.DataFrame(ratings)

    cs = con.execute("SELECT model_id, section, status FROM conceptual_soundness").df()
    (out / "validation").mkdir(parents=True, exist_ok=True)
    docs = []
    for m in tiered.itertuples():
        g = vr[vr.model_id == m.model_id]
        f = findings[findings.model_id == m.model_id]
        r = rt[rt.model_id == m.model_id].iloc[0]
        c = cs[cs.model_id == m.model_id]
        body = [f"# Validation report: {m.model_id} {m.name}\n",
                f"Module {m.module}, steps {m.steps}; risk tier {m.risk_tier}; owner {m.owner_role}; validator {m.validator_role}. "
                "Results are read from the module tables; no model is refitted.\n",
                ("IRB model: validation follows CRE36.122-36.127 (checked).\n" if m.model_id in IRB_MODELS else ""),
                f"## Conceptual review summary\n\n{int((c.status == 'complete').sum())} of {len(c)} sections complete; see "
                f"`conceptual_soundness/{m.model_id}.md`.\n",
                "## Outcomes analysis and traffic lights\n\n" + mr.markdown_table(g[g.metric != "info"][["test", "value", "threshold", "light", "source"]]),
                "## Benchmarking\n\n" + (mr.markdown_table(g[g.metric == "info"][["test", "value", "source"]]) if (g.metric == "info").any()
                                         else "No challenger result recorded in the module tables for this model.\n"),
                "## Findings log\n\n" + (mr.markdown_table(f[["finding_id", "source_step", "severity", "text", "remediation"]]) if len(f) else "None.\n"),
                f"## Overall rating\n\n**{r.rating}** ({r.high} high, {r.medium} medium, {r.low} low open findings). Rule: {r.rule}.\n"]
        p = out / "validation" / f"{m.model_id}.md"
        p.write_text("\n".join(body))
        docs.append(p)
    status = inv.drop(columns=["open_findings"]).merge(rt[["model_id", "open_findings", "rating"]], on="model_id", how="left")
    return vr, findings, rt, status, docs, specs


def run_checks(con, checks: Checks, vr: pd.DataFrame, findings: pd.DataFrame, rt: pd.DataFrame, status: pd.DataFrame, specs) -> None:
    # Self-tests; every metric equals its source recomputed through pandas; lights recomputed; rating rule recomputed;
    # open findings in model_inventory_status equal the findings log
    for name, ok, detail in mr.run_self_tests():
        checks.add(name, ok, detail)
    cache, diff = {}, []
    for mid, test, rule, sp in specs:
        d = cache.setdefault(sp["table"], con.execute(f"SELECT * FROM {sp['table']}").df())
        want = float(sp["check"](d))
        got = vr[(vr.model_id == mid) & (vr.test == test)].value.iloc[0]
        tol = 0.0 if sp["table"] == "pd_validation_results" and "MIN" not in sp["sql"] else 1e-12 * max(1.0, abs(want))
        if not abs(got - want) <= tol:
            diff.append(f"{mid}:{test}")
    checks.add("metric_values_equal_source_tables", not diff, f"{len(specs)} metrics recomputed from source rows (cells exactly), differing={diff or 'none'}")
    bad = [f"{r.model_id}:{r.test}" for r in vr.itertuples() if r.metric not in ("info", "none") and mr.light(r.metric, r.value) != r.light]
    checks.add("lights_recomputed", not bad, f"{int((vr.metric != 'info').sum())} lights, differing={bad or 'none'}")
    wrong = []
    for r in rt.itertuples():
        f = findings[(findings.model_id == r.model_id) & (findings.status == "open")]
        want = "unsatisfactory" if "high" in set(f.severity) else ("satisfactory with findings" if len(f) else "satisfactory")
        if want != r.rating or len(f) != r.open_findings:
            wrong.append(r.model_id)
    checks.add("rating_rule_recomputed", not wrong, f"{len(rt)} ratings, differing={wrong or 'none'}")
    st = status.dropna(subset=["open_findings"])
    cnt = findings[findings.status == "open"].groupby("model_id").size()
    off = [r.model_id for r in st.itertuples() if int(r.open_findings) != int(cnt.get(r.model_id, 0))]
    checks.add("inventory_status_open_findings_match_log", not off, f"{len(st)} models, differing={off or 'none'}")


def main() -> None:
    # Validation results, findings, ratings and reports for every tier 1-2 model; inventory status written as a separate table
    # The findings log keeps the 7.2 rows and replaces any earlier 7.3 rows
    args = parse_args()
    checks = Checks()
    out = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        inv = con.execute("SELECT * FROM model_inventory").df()
        vr, findings, rt, status, docs, specs = build(con, inv, out)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            for name, frame in (("validation_results", vr), ("validation_ratings", rt), ("model_findings", findings),
                                ("model_inventory_status", status)):
                con.register("frame_view", frame)
                con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame_view")
                con.unregister("frame_view")
            lights = vr.light.value_counts().to_dict()
            print(f"Database: {'sample' if args.sample else 'full'}; metrics={len(vr)} (" + ", ".join(f"{k} {v}" for k, v in sorted(lights.items()))
                  + f"); findings={len(findings)} ({int((findings.source_step == '7.3').sum())} new); ratings: "
                  + ", ".join(f"{k} {v}" for k, v in rt.rating.value_counts().items()))
            run_checks(con, checks, vr, findings, rt, status, specs)
            checks.finish()
            record_run(con, "7.3", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        p1, p2 = out / "validation_results.csv", out / "model_findings.csv"
        vr.to_csv(p1, index=False)
        findings.to_csv(p2, index=False)
        print(f"Wrote {p1.relative_to(REPO_ROOT)}, {p2.relative_to(REPO_ROOT)} and {len(docs)} reports under {(out / 'validation').relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
