import argparse
import math
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(MODULE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import model_risk_common as mr

sys.path.insert(0, str(REPO_ROOT / "residential_mortgages" / "2_probability_of_default"))
import pd_common  # Module 2 PSI helper, imported, not changed
from residential_mortgages.shared import Checks, connect, record_run, settings

SCORE_BAND_WIDTH = 20  # same bands as Module 2 step 2.7
# Monitoring dimensions that apply to each kind of tier 1 model; a missing one becomes a finding
REQUIRED = {"M2-APP": ("stability", "discrimination"), "M2-BEH": ("stability", "discrimination"),
            "M2-PIT": ("stability", "discrimination", "calibration"), "M2-TTC": ("stability", "discrimination", "calibration"),
            "M3-LGD": ("back-test",), "M3-EAD": ("back-test",), "M3-DLGD": ("back-test",), "M3-EL": ("level",),
            "M4-STAGE": ("back-test",), "M4-LTPD": ("back-test",), "M4-FWD": ("back-test",), "M4-ECL": ("level",),
            "M5-SA": ("level",), "M5-AIRB": ("level",), "M5-FLOOR": ("level",)}


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 7.4 monitoring dashboard")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def psi_series(con, col: str) -> pd.DataFrame:
    # PSI per snapshot against the Module 2 development baseline (model-sample train rows), with Module 2's definition:
    # 20-point behavioural or application score bands or performing grades, and pd_common.compute_psi (share floor 1e-4)
    band = f"(FLOOR({col} / {SCORE_BAND_WIDTH}.0)::INTEGER * {SCORE_BAND_WIDTH})" if col != "grade" else "grade"
    c = con.execute(f"""SELECT {band} AS band, snapshot_month, COUNT(*) AS n, COUNT(*) FILTER (WHERE in_model_sample AND split = 'train') AS nt
                        FROM pd_final WHERE {col} IS NOT NULL {"AND grade <> 'D'" if col == 'grade' else ''} GROUP BY 1, 2""").df()
    bands = sorted(c.band.unique(), key=str)
    base = c.groupby("band").nt.sum().reindex(bands, fill_value=0)
    rows = [(m, pd_common.compute_psi(base.tolist(), g.set_index("band").n.reindex(bands, fill_value=0).tolist()))
            for m, g in c.groupby("snapshot_month")]
    return pd.DataFrame(rows, columns=["snapshot_month", "value"]).sort_values("snapshot_month")


def gini_sql(expr: str, mature_end: str) -> str:
    # Gini per mature snapshot from the Mann-Whitney AUC with tied values given their average rank; higher expr = riskier
    return f"""
        WITH x AS (SELECT snapshot_month, {expr} AS v, (outcome = 'default')::INT AS y FROM pd_final
                   WHERE outcome IN ('default', 'no_default') AND snapshot_month <= DATE '{mature_end}'),
             r AS (SELECT *, AVG(rn) OVER (PARTITION BY snapshot_month, v) AS ar
                   FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY snapshot_month ORDER BY v) AS rn FROM x))
        SELECT snapshot_month, 2.0 * (SUM(ar) FILTER (WHERE y = 1) - SUM(y) * (SUM(y) + 1) / 2.0) / (SUM(y) * (COUNT(*) - SUM(y))) - 1.0 AS value
        FROM r GROUP BY 1 HAVING SUM(y) > 0 ORDER BY 1
    """


def calibration(con, col: str, mature_end: str, alternative: str = "two-sided") -> pd.DataFrame:
    # Predicted mean PD against the observed default rate per mature snapshot, two-sided exact binomial p-value
    # Counts aggregated in SQL; the test runs on the per-snapshot totals
    d = con.execute(f"""SELECT snapshot_month, COUNT(*) AS n, SUM((outcome = 'default')::INT) AS d, AVG({col}) AS p FROM pd_final
                        WHERE outcome IN ('default', 'no_default') AND snapshot_month <= DATE '{mature_end}' GROUP BY 1 ORDER BY 1""").df()
    d["value"] = [binomtest(int(k), int(n), float(p), alternative=alternative).pvalue for k, n, p in zip(d.d, d.n, d.p)]
    return d[["snapshot_month", "value"]]


def build(con, cut: str, dev_end: str, mature_end: str) -> pd.DataFrame:
    # Every monitoring series: (model, dimension, metric rule or 'info', label) and its values by snapshot or year
    # Light by the 7.1 rules where a rule exists
    parts = []

    def add(model, dim, rule, label, df):
        df = df.copy()
        parts.append(df.assign(model_id=model, dimension=dim, metric=rule, label=label))

    score_psi = psi_series(con, "behavioural_score")
    add("M2-BEH", "stability", "psi", "behavioural score PSI", score_psi)
    add("M2-PIT", "stability", "psi", "behavioural score PSI", score_psi)
    add("M2-APP", "stability", "psi", "application score PSI", psi_series(con, "application_score"))
    add("M2-TTC", "stability", "psi", "grade distribution PSI", psi_series(con, "grade"))
    add("M2-APP", "discrimination", "gini", "application score Gini", con.execute(gini_sql("-application_score", mature_end)).df())
    add("M2-BEH", "discrimination", "gini", "behavioural score Gini", con.execute(gini_sql("-behavioural_score", mature_end)).df())
    add("M2-PIT", "discrimination", "gini", "PIT PD Gini", con.execute(gini_sql("pit_pd", mature_end)).df())
    add("M2-TTC", "discrimination", "gini", "capital PD Gini", con.execute(gini_sql("capital_pd", mature_end)).df())
    add("M2-PIT", "calibration", "binomial_p", "PIT PD binomial p", calibration(con, "pit_pd", mature_end))
    # Capital PD carries a margin of conservatism: only under-prediction is a failure, so the test is one-sided
    add("M2-TTC", "calibration", "binomial_p", "capital PD binomial p (one-sided)", calibration(con, "capital_pd", mature_end, "greater"))
    add("M3-LGD", "back-test", "relative_error", "LGD predicted / realised - 1 by default year", con.execute(
        """SELECT MAKE_DATE(YEAR(default_month), 12, 1) AS snapshot_month,
                  ABS(SUM(predicted_lgd * ead) / NULLIF(SUM(realised_lgd_clipped * ead), 0) - 1) AS value
           FROM lgd_predictions WHERE mature_window GROUP BY 1 ORDER BY 1""").df())
    add("M4-STAGE", "back-test", "info", "Stage 2 / Stage 1 12-month default rate", con.execute(
        f"""SELECT s.snapshot_month, AVG((b.outcome_12m = 'default')::INT) FILTER (WHERE s.stage = 2)
                   / NULLIF(AVG((b.outcome_12m = 'default')::INT) FILTER (WHERE s.stage = 1), 0) AS value
            FROM ifrs9_stages s JOIN book_snapshots b USING (snapshot_month, loan_id)
            WHERE b.outcome_12m IN ('default', 'no_default') AND s.snapshot_month <= DATE '{mature_end}' GROUP BY 1 ORDER BY 1""").df())
    for st in (1, 2, 3):
        add("M4-ECL", "level", "info", f"Stage {st} coverage", con.execute(
            f"SELECT snapshot_month, coverage_ratio AS value FROM ecl_summary WHERE stage = {st} ORDER BY 1").df())
    add("M3-EL", "level", "info", "regulatory EL rate", con.execute(
        "SELECT snapshot_month, el_rate AS value FROM el_summary WHERE summary_level = 'portfolio' ORDER BY 1").df())
    for mid, appr in (("M5-SA", "standardised"), ("M5-AIRB", "advanced_irb"), ("M5-FLOOR", "advanced_irb_with_output_floor")):
        add(mid, "level", "info", f"RWA density ({appr.replace('_', ' ')})", con.execute(
            f"SELECT snapshot_month, rwa_density AS value FROM rwa_comparison WHERE approach = '{appr}' ORDER BY 1").df())
    mm = pd.concat(parts, ignore_index=True)
    mm["snapshot_month"] = pd.to_datetime(mm.snapshot_month)
    mm["light"] = [("n/a" if r == "info" else mr.light(r, v)) for r, v in zip(mm.metric, mm.value)]
    return mm[["model_id", "dimension", "label", "metric", "snapshot_month", "value", "light"]]


def summarise(mm: pd.DataFrame) -> pd.DataFrame:
    # Latest value and light per model and series, with the trend of the latest value against the mean of the three before
    # Trend direction follows the rule (higher better for Gini and p-values); benchmarks report up / down / flat
    rows = []
    for (mid, dim, label, rule), g in mm.dropna(subset=["value"]).groupby(["model_id", "dimension", "label", "metric"]):
        g = g.sort_values("snapshot_month")
        last, prev = g.iloc[-1], g.value.iloc[-4:-1].mean() if len(g) > 1 else np.nan
        if np.isnan(prev) or abs(last.value - prev) <= 0.05 * max(abs(prev), 1e-12):
            trend = "stable"
        elif rule == "info":
            trend = "up" if last.value > prev else "down"
        else:
            better = (last.value > prev) == (mr.LIGHT_RULES[rule][0] == "higher")
            trend = "improving" if better else "worsening"
        rows.append(dict(model_id=mid, dimension=dim, label=label, metric=rule, latest_snapshot=last.snapshot_month, latest_value=last.value,
                         latest_light=last.light, trend=trend, points=len(g), red_points=int((g.light == "red").sum())))
    return pd.DataFrame(rows)


def coverage_findings(inv: pd.DataFrame, summ: pd.DataFrame) -> pd.DataFrame:
    # One finding per tier 1 model and required monitoring dimension with no metric, saying why
    # Low severity: the model is still validated in 7.3; only ongoing monitoring is missing
    have = set(zip(summ.model_id, summ.dimension))
    why = {"M3-EAD": "the stored EAD drift (balance at default / 12 months before) is not comparable with the EAD factor (includes unpaid interest)",
           "M3-DLGD": "no downturn-period LGD back-test is stored as a table", "M4-LTPD": "the cohort back-test is written only as a CSV",
           "M4-FWD": "forward LGD and EAD paths are inputs to 4.4 and have no stored realised comparison"}
    rows, n = [], {}
    for m in inv[inv.risk_tier == 1].itertuples():
        for dim in REQUIRED.get(m.model_id, ()):
            if (m.model_id, dim) not in have:
                n[m.model_id] = n.get(m.model_id, 0) + 1
                rows.append(dict(finding_id=mr.finding_id("7.4", m.model_id, n[m.model_id]), model_id=m.model_id, source_step="7.4",
                                 severity="low", text=f"No {dim} monitoring metric: {why.get(m.model_id, 'no source table over time')}",
                                 evidence_table="monitoring_summary", evidence_column="dimension", evidence_value=f"{m.model_id}: {dim}",
                                 evidence_source="monitoring_summary", owner_role=m.owner_role,
                                 remediation=f"Store a {dim} series for {m.name} as a table and add it to 7.4", status="open"))
    return pd.DataFrame(rows)


def run_checks(con, checks: Checks, mm, summ, inv, fnd, dev_end: str, mature_end: str) -> None:
    # Self-tests; latest PSI, Gini and calibration recomputed in pandas from pd_final; lights recomputed; tier 1 coverage
    for name, ok, detail in mr.run_self_tests():
        checks.add(name, ok, detail)
    pf = con.execute("SELECT snapshot_month, behavioural_score, grade, pit_pd, outcome, in_model_sample, split FROM pd_final").df()
    pf["snapshot_month"] = pd.to_datetime(pf.snapshot_month)
    latest = pf.snapshot_month.max()
    perf = pf[pf.grade != "D"]
    e = perf[perf.in_model_sample.fillna(False) & (perf.split == "train")].grade.value_counts(normalize=True)
    a = perf[perf.snapshot_month == latest].grade.value_counts(normalize=True)
    idx = e.index.union(a.index)
    e, a = np.maximum(e.reindex(idx, fill_value=0), 1e-4), np.maximum(a.reindex(idx, fill_value=0), 1e-4)
    psi = float(((a - e) * np.log(a / e)).sum())
    got_psi = mm[(mm.label == "grade distribution PSI") & (mm.snapshot_month == latest)].value.iloc[0]
    m2 = dict(con.execute("""SELECT test, value FROM pd_validation_results WHERE scope = 'train_vs_latest_snapshot'
                             AND test IN ('behavioural_score_psi', 'grade_distribution_psi')""").fetchall())
    got_score = mm[(mm.label == "behavioural score PSI") & (mm.snapshot_month == latest)].value.iloc[0]
    mat = pf[(pf.snapshot_month == pd.Timestamp(mature_end)) & pf.outcome.isin(["default", "no_default"])]
    y = (mat.outcome == "default").to_numpy()
    ranks = mat.pit_pd.rank(method="average").to_numpy()
    gini = 2 * (ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()) - 1
    got_gini = mm[(mm.label == "PIT PD Gini") & (mm.snapshot_month == pd.Timestamp(mature_end))].value.iloc[0]
    p = binomtest(int(y.sum()), len(y), float(mat.pit_pd.mean())).pvalue
    got_p = mm[(mm.label == "PIT PD binomial p") & (mm.snapshot_month == pd.Timestamp(mature_end))].value.iloc[0]
    ok = abs(psi - got_psi) < 1e-9 and abs(gini - got_gini) < 1e-9 and abs(p - got_p) < 1e-9
    checks.add("latest_metrics_recomputed_second_way", ok,
               f"grade PSI {latest.date()}: {got_psi:.6f} vs {psi:.6f}; PIT PD Gini {mature_end}: {got_gini:.6f} vs {gini:.6f}; "
               f"binomial p {got_p:.6f} vs {p:.6f}")
    same = abs(got_score - m2["behavioural_score_psi"]) < 1e-12 and abs(got_psi - m2["grade_distribution_psi"]) < 1e-12
    checks.add("latest_psi_equals_module_2_validation", same,
               f"behavioural score PSI {got_score:.6f} vs Module 2 {m2['behavioural_score_psi']:.6f}; grade PSI {got_psi:.6f} vs {m2['grade_distribution_psi']:.6f}")
    bad = int(sum(mr.light(r, v) != l for r, v, l in zip(mm.metric, mm.value, mm.light) if r != "info"))
    checks.add("lights_recomputed", bad == 0, f"{int((mm.metric != 'info').sum())} lighted points, differing={bad}")
    req = sum(len(REQUIRED.get(m, ())) for m in inv[inv.risk_tier == 1].model_id)
    have = set(zip(summ.model_id, summ.dimension))
    covered = sum((m, d) in have for m in inv[inv.risk_tier == 1].model_id for d in REQUIRED.get(m, ()))
    checks.add("every_tier_1_dimension_has_a_metric_or_finding", covered + len(fnd) == req,
               f"required model-dimensions={req}, with a metric={covered}, with a finding={len(fnd)}")


def plot(mm: pd.DataFrame, inv: pd.DataFrame, out: Path, sample: bool) -> Path:
    # Small multiples: one panel per tier 1 model with its first monitored series over time, threshold bands where a rule exists
    tier1 = [m for m in inv[inv.risk_tier == 1].model_id if m in set(mm.model_id)]
    n = len(tier1)
    cols = 4
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.1 * rows), dpi=300, facecolor="white", squeeze=False)
    reds = 0
    for ax, mid in zip(axes.flat, tier1):
        g = mm[mm.model_id == mid]
        label = g.label.iloc[0] if not (g.metric != "info").any() else g[g.metric != "info"].label.iloc[0]
        s = g[g.label == label].sort_values("snapshot_month").dropna(subset=["value"])
        rule = s.metric.iloc[0]
        if rule != "info":
            direction, green, red, _ = mr.LIGHT_RULES[rule]
            lo, hi = min(s.value.min(), green, red) * 0.9, max(s.value.max(), green, red) * 1.1
            bands = [(green, hi, "#d9f0d3"), (red, green, "#fdebc8"), (lo, red, "#f7d4d4")] if direction == "higher" else \
                    [(lo, green, "#d9f0d3"), (green, red, "#fdebc8"), (red, hi, "#f7d4d4")]
            for a_, b_, c_ in bands:
                ax.axhspan(a_, b_, color=c_, lw=0)
            ax.set_ylim(lo, hi)
            reds += int(s.light.iloc[-1] == "red")
        ax.plot(s.snapshot_month, s.value, color="#333333", lw=1.2, marker="o", ms=2)
        ax.set_title(f"{mid}: {label}", fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"Monitoring of {n} tier 1 models: {reds} end the period in the red band", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.955 if rows > 3 else 0.93, f"Each panel: the model's first monitored series by snapshot (or default year); green / amber / red bands from "
             f"the 7.1 rules; {'sample' if sample else 'full'} database", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = out / "monitoring_dashboard.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def main() -> None:
    # Build the monitoring series and summary, add coverage findings to the log, run every check, commit, write outputs
    # All writes and checks run in one transaction
    args = parse_args()
    checks = Checks()
    cut = pd.Timestamp(settings()["data"]["data_cut_month"] + "-01")
    mature_end = str((cut - pd.DateOffset(months=12)).date())
    out = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        dev_end = str(con.execute("SELECT MAX(snapshot_month) FROM model_sample_pd WHERE split = 'train'").fetchone()[0])
        inv = con.execute("SELECT * FROM model_inventory").df()
        mm = build(con, str(cut.date()), dev_end, mature_end)
        summ = summarise(mm)
        fnd = coverage_findings(inv, summ)
        prior = con.execute("SELECT * FROM model_findings WHERE source_step <> '7.4'").df()
        findings = pd.concat([prior, fnd], ignore_index=True)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            for name, frame in (("monitoring_metrics", mm), ("monitoring_summary", summ), ("model_findings", findings)):
                con.register("frame_view", frame)
                con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame_view")
                con.unregister("frame_view")
            lights = summ.latest_light.value_counts().to_dict()
            print(f"Database: {'sample' if args.sample else 'full'}; monitoring points={len(mm):,} in {len(summ)} series; latest lights: "
                  + ", ".join(f"{k} {v}" for k, v in sorted(lights.items())) + f"; coverage findings={len(fnd)}")
            run_checks(con, checks, mm, summ, inv, fnd, dev_end, mature_end)
            checks.finish()
            record_run(con, "7.4", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        out.mkdir(parents=True, exist_ok=True)
        p1, p2 = out / "monitoring_summary.csv", out / "monitoring_report.md"
        summ.to_csv(p1, index=False)
        show = summ.assign(latest_snapshot=summ.latest_snapshot.dt.date, latest_value=summ.latest_value.round(4))
        p2.write_text(f"# Model monitoring report ({'sample' if args.sample else 'full'} database)\n\nLatest value, light and trend per monitored series; "
                      f"lights by the 7.1 rules; benchmarks and levels show `n/a`.\n\n" + mr.markdown_table(show)
                      + "\n## Monitoring gaps\n\n" + (mr.markdown_table(fnd[["finding_id", "model_id", "text"]]) if len(fnd) else "None.\n"))
        for p in (p1, p2, plot(mm, inv, out, args.sample)):
            print(f"Wrote {p.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
