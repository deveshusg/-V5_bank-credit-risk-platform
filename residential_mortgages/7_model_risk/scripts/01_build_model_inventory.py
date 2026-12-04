import argparse
import os
import textwrap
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
import pandas as pd

import model_risk_common as mr
from residential_mortgages.shared import Checks, connect, record_run

OWNER = {2: "Credit risk modelling (PD)", 3: "Credit risk modelling (LGD / EAD)", 4: "IFRS 9 provisioning",
         5: "Regulatory capital", 6: "Stress testing"}
VALIDATOR = "Independent model validation"

# The register: one entry per model in Modules 2-6, typed from the module READMEs
# (id, name, steps, scripts, kind, uses, method, input tables, output tables)
MODELS = [
    ("M2-APP", "Application scorecard", "2.1", "01_build_application_scorecard.py", "estimate", "capital, provisions",
     "WoE logistic scorecard on origination fields, loan-clustered selection", "model_sample_pd, loans_clean",
     "application_scorecard_bands, application_scorecard_fields, application_scores"),
    ("M2-BEH", "Behavioural scorecard", "2.2", "02_build_behavioural_scorecard.py", "estimate", "capital, provisions",
     "WoE logistic scorecard on payment behaviour plus the application score", "application_scores, model_sample_pd, loan_month_features",
     "behavioural_scorecard_bands, behavioural_scorecard_fields, behavioural_scores"),
    ("M2-PIT", "Point-in-time PD", "2.3", "03_build_point_in_time_pd.py", "estimate", "provisions, stress",
     "Logistic calibration of the behavioural score with house price and unemployment terms", "behavioural_scores, economy_monthly",
     "pit_pd_model, pit_pd"),
    ("M2-TTC", "Through-the-cycle PD and master rating scale", "2.4, 2.5, 2.6, 2.7",
     "04_build_through_the_cycle_pd.py, 05_check_calibration.py, 06_build_master_rating_scale.py, 07_validate_pd.py", "estimate", "capital",
     "Central-tendency anchor to the long-run default rate, 15-grade geometric master scale, margin of conservatism", "pit_pd, behavioural_scores",
     "ttc_pd_anchor, ttc_pd, master_rating_scale, rating_grades, grade_backtest, pd_validation_results, pd_final"),
    ("M3-LGD", "Workout LGD", "3.1", "01_build_workout_lgd.py", "estimate", "capital, provisions",
     "Two-stage workout LGD: cure logit and severity given no cure on discounted cash flows", "default_episodes, workout_cash_flows",
     "workout_lgd, lgd_model_terms, lgd_predictions"),
    ("M3-EAD", "Exposure at default", "3.2", "02_build_exposure_at_default.py", "estimate", "capital, provisions",
     "Balance plus unpaid-interest uplift factors by arrears segment", "book_snapshots, default_episodes", "ead_factors, loan_ead"),
    ("M3-DLGD", "Downturn and component LGD", "3.3", "03_build_downturn_lgd.py", "estimate", "capital, provisions",
     "Component LGD with a state peak-to-trough house price fall, 5% floor", "workout_lgd, lgd_model_terms, loan_ead, state_house_prices_monthly",
     "downturn_house_price_fall, lgd_components, loan_lgd"),
    ("M3-EL", "Regulatory expected loss and EL-ECL bridge", "3.4", "04_build_expected_loss.py", "calculator", "capital",
     "PD x LGD x EAD per loan, ordered bridge to the IFRS 9 12-month proxy", "pd_final, loan_lgd, loan_ead",
     "expected_loss, el_ecl_bridge, el_summary"),
    ("M4-STAGE", "IFRS 9 staging", "4.1", "01_build_staging.py", "estimate", "provisions",
     "SICR on PIT PD against the seasoning-adjusted origination PD, qualitative flags, 30-day backstop, probation",
     "pit_pd, book_snapshots, loan_month_features, default_episodes", "ifrs9_stages, stage_summary, stage_transition, sicr_seasoning_profile"),
    ("M4-LTPD", "Lifetime PD term structure", "4.2", "02_build_lifetime_pd.py", "estimate", "provisions",
     "Competing-risk development hazards scaled per loan to the 12-month PIT PD", "pit_pd, ifrs9_stages, model_sample_pd",
     "lifetime_pd_curve, loan_pd_multiplier, lifetime_pd"),
    ("M4-FWD", "Forward-looking scenarios, LGD and EAD", "4.3", "03_build_forward_lgd_ead.py", "estimate", "provisions",
     "Three weighted national scenarios; point-in-time component LGD and annuity EAD inputs",
     "lgd_model_terms, lgd_components, loan_ead, ifrs9_stages, economy_monthly", "ecl_scenarios, forward_lgd_inputs, forward_ead_inputs"),
    ("M4-ECL", "Scenario-weighted ECL", "4.4", "04_build_scenario_ecl.py", "calculator", "provisions",
     "Monthly marginal PD x LGD x EAD discounted at the note rate, 50/25/25 weights",
     "lifetime_pd, loan_pd_multiplier, forward_lgd_inputs, forward_ead_inputs, ecl_scenarios, pit_pd_model, ifrs9_stages",
     "ecl_by_loan, ecl_summary, ecl_scenario_summary"),
    ("M4-WF", "Allowance movement waterfall", "4.5", "05_build_movement_waterfall.py", "descriptive", "provisions",
     "Ordered attribution of the allowance change between snapshots", "ecl_by_loan, ifrs9_stages, forward_lgd_inputs",
     "allowance_movement, allowance_movement_summary"),
    ("M5-SA", "Standardised approach capital calculator", "5.1", "01_build_standardised_rwa.py", "calculator", "capital",
     "Whole-loan LTV risk-weight tables, defaulted net of specific provisions", "book_snapshots, ecl_by_loan, capital_ltv_bands",
     "standardised_rwa, standardised_rwa_summary, capital_requirement"),
    ("M5-FIRB", "Foundation IRB benchmark", "5.2", "02_build_foundation_irb_rwa.py", "benchmark", "capital",
     "Retail mortgage formula with the supervisory LGD for residential collateral", "pd_final, book_snapshots, master_rating_scale",
     "firb_rwa, firb_rwa_summary"),
    ("M5-AIRB", "Advanced IRB capital calculator", "5.3", "03_build_advanced_irb_rwa.py", "calculator", "capital",
     "Retail mortgage K with own PD, downturn LGD and EAD; EL against provisions",
     "pd_final, loan_lgd, loan_ead, expected_loss, forward_lgd_inputs, ecl_by_loan, master_rating_scale",
     "airb_rwa, airb_rwa_summary, el_provision_comparison"),
    ("M5-FLOOR", "Output floor and approach comparison", "5.4", "04_compare_approaches_and_output_floor.py", "calculator", "capital",
     "max(A-IRB, 72.5% x standardised) at portfolio level", "standardised_rwa, firb_rwa, airb_rwa",
     "rwa_comparison, output_floor, rwa_density_by_segment"),
    ("M5-EC", "Economic capital and RAROC", "5.5", "05_build_economic_capital.py", "estimate", "economic capital, pricing",
     "One-factor Gaussian copula simulation, Euler allocation", "airb_rwa, implied_correlation, standardised_rwa, economy_monthly",
     "economic_capital, loss_distribution, raroc_by_segment"),
    ("M6-SAT", "Stress satellite models", "6.1", "01_build_satellite_models.py", "estimate", "stress",
     "ARDL on the logit quarterly default rate, Vasicek factor link, LGD-house price link",
     "portfolio_rates_quarterly, economy_monthly, grade_backtest, workout_lgd, model_sample_pd",
     "stress_quarterly_data, stationarity_tests, satellite_models, satellite_fit, vasicek_factors, lgd_satellite"),
    ("M6-PROJ", "Five-year stress projection", "6.2", "02_project_five_year_stress.py", "estimate", "stress",
     "Grade-level projection of losses, allowance, RWA and CET1 under baseline and severe paths",
     "stress_quarterly_data, satellite_models, vasicek_factors, airb_rwa, pd_final, loan_lgd, ecl_summary, stage_summary, ecl_by_loan",
     "stress_scenarios, stress_projection, stress_reconciliation"),
    ("M6-REV", "Reverse stress test", "6.3", "03_run_reverse_stress.py", "estimate", "stress",
     "Bisection on a shock multiplier to the 4.5% CET1 minimum, Mahalanobis plausibility",
     "stress_quarterly_data, satellite_models, vasicek_factors, airb_rwa, pd_final, loan_lgd, ecl_summary, stress_projection",
     "reverse_stress_search, reverse_stress_result"),
]


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 7.1 model inventory")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def split(s: str) -> list[str]:
    # Comma-separated list to a clean Python list
    # Empty items dropped
    return [x.strip() for x in s.split(",") if x.strip()]


def build_inventory(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Inventory rows with tier, owner, last run and run status per database from run_log; dependency edges from tables
    # An edge A -> B exists when an output table of A is an input table of B
    runs = con.execute(
        """SELECT step, database, arg_max(checks_passed, finished_at_ist) AS passed, arg_max(checks_total, finished_at_ist) AS total,
                  arg_max(warnings, finished_at_ist) AS warnings, MAX(finished_at_ist) AS last_run_ist
           FROM run_log GROUP BY 1, 2"""
    ).df()
    rows = []
    for mid, name, steps, scripts, kind, uses, method, ins, outs in MODELS:
        module = int(steps.split(".")[0])
        st = split(steps)

        def status(db: str) -> str:
            r = runs[(runs.step.isin(st)) & (runs.database == db)]
            if len(r) < len(st):
                return "not run"
            return "passed" if (r.passed == r.total).all() else "failed"

        r = runs[runs.step.isin(st)]
        rows.append(dict(model_id=mid, name=name, module=module, steps=steps, scripts=scripts, output_tables=outs, input_tables=ins,
                         uses=uses, kind=kind, method=method, risk_tier=mr.tier(kind, uses), tier_rule=mr.TIER_RULE,
                         owner_role=OWNER[module], validator_role=VALIDATOR,
                         last_run_ist=r.last_run_ist.max() if len(r) else None, sample_run_status=status("sample"),
                         full_run_status=status("full"), open_findings=None))
    inv = pd.DataFrame(rows)
    out_of = {t: m for m, o in zip(inv.model_id, inv.output_tables) for t in split(o)}
    edges = sorted({(out_of[t], m, t) for m, i in zip(inv.model_id, inv.input_tables) for t in split(i) if t in out_of and out_of[t] != m})
    dep = pd.DataFrame(edges, columns=["from_model", "to_model", "via_table"])
    return inv, dep


def has_cycle(nodes: list[str], dep: pd.DataFrame) -> bool:
    # Kahn's topological sort: a cycle exists when not every node can be removed
    # Counts incoming edges per node and peels nodes with none
    edges = set(zip(dep.from_model, dep.to_model))
    indeg = {n: sum(1 for a, b in edges if b == n) for n in nodes}
    ready = [n for n, d in indeg.items() if d == 0]
    seen = 0
    while ready:
        n = ready.pop()
        seen += 1
        for a, b in edges:
            if a == n:
                indeg[b] -= 1
                if indeg[b] == 0:
                    ready.append(b)
    return seen < len(nodes)


def run_checks(con, checks: Checks, inv: pd.DataFrame, dep: pd.DataFrame) -> None:
    # Self-tests; every Module 2-6 run_log script maps to a model; every output table exists; no dependency cycle; tier rule
    for name, ok, detail in mr.run_self_tests():
        checks.add(name, ok, detail)
    logged = con.execute("""SELECT DISTINCT step, script FROM run_log WHERE TRY_CAST(SPLIT_PART(step, '.', 1) AS INTEGER) BETWEEN 2 AND 6""").fetchall()
    mapped = {(s, sc) for steps, scripts in zip(inv.steps, inv.scripts) for s, sc in zip(split(steps), split(scripts))}
    unmapped = sorted(f"{s} {sc}" for s, sc in logged if (s, sc) not in mapped)
    checks.add("every_logged_script_maps_to_a_model", not unmapped, f"{len(logged)} Module 2-6 scripts in run_log, unmapped={unmapped or 'none'}")
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()}
    missing = sorted({t for o in inv.output_tables for t in split(o)} - tables)
    missing_in = sorted({t for o in inv.input_tables for t in split(o)} - tables)
    checks.add("every_model_table_exists", not missing and not missing_in,
               f"output tables missing={missing or 'none'}; input tables missing={missing_in or 'none'}")
    cyc = has_cycle(list(inv.model_id), dep)
    checks.add("dependency_graph_has_no_cycle", not cyc and len(dep) > 0, f"{len(inv)} models, {len(dep)} edges, cycle={cyc}")
    # Tier recomputed from the stated rule text: capital or provisions use by an estimate or calculator -> 1, descriptive -> 3
    want = [1 if k in ("estimate", "calculator") and ({"capital", "provisions"} & set(split(u))) else (3 if k == "descriptive" else 2)
            for k, u in zip(inv.kind, inv.uses)]
    off = int((inv.risk_tier != want).sum())
    checks.add("tier_rule_recomputed", off == 0, f"tiers 1/2/3 = {(inv.risk_tier == 1).sum()}/{(inv.risk_tier == 2).sum()}/{(inv.risk_tier == 3).sum()}, differing={off}")


def plot(inv: pd.DataFrame, dep: pd.DataFrame, out: Path, sample: bool) -> Path:
    # Dependency graph laid out by module (columns) with arrows for table dependencies, boxes coloured by tier
    # Within a module, models are stacked in register order
    pos = {}
    for m, g in inv.groupby("module"):
        for j, mid in enumerate(g.model_id):
            pos[mid] = (m, -j)
    colours = {1: "#E45756", 2: "#F2B447", 3: "#9D9D9D"}
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=300, facecolor="white")
    for e in dep.drop_duplicates(["from_model", "to_model"]).itertuples():
        (x1, y1), (x2, y2) = pos[e.from_model], pos[e.to_model]
        ax.annotate("", xy=(x2 - 0.28, y2), xytext=(x1 + 0.28, y1), arrowprops=dict(arrowstyle="->", color="#7F7F7F", lw=0.6,
                                                                                         connectionstyle="arc3,rad=0.12"))
    for r in inv.itertuples():
        x, y = pos[r.model_id]
        ax.text(x, y, f"{r.model_id}\n" + textwrap.fill(r.name, 22), ha="center", va="center", fontsize=6.2,
                bbox=dict(boxstyle="round,pad=0.3", fc=colours[r.risk_tier], ec="black", lw=0.5, alpha=0.85))
    for m in sorted(inv.module.unique()):
        ax.text(m, 0.8, f"Module {m}", ha="center", fontsize=9, fontweight="bold")
    for t, c in colours.items():
        ax.scatter([], [], color=c, s=60, label=f"Tier {t}")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_xlim(1.5, 6.5)
    ax.set_ylim(inv.groupby("module").size().max() * -1, 1.2)
    ax.axis("off")
    n1 = int((inv.risk_tier == 1).sum())
    fig.suptitle(f"{len(inv)} models, {n1} of them tier 1, linked by {len(dep.drop_duplicates(['from_model', 'to_model']))} table dependencies",
                 x=0.04, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.04, 0.91, f"Model inventory by module; arrows run from the model that writes a table to the model that reads it; "
             f"{'sample' if sample else 'full'} database", fontsize=9)
    p = out / "model_dependencies.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def main() -> None:
    # Build the model inventory and dependency edges, run every check, commit, then write the CSV, Markdown and chart
    # All writes and checks run in one transaction
    args = parse_args()
    checks = Checks()
    out = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        inv, dep = build_inventory(con)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            for name, frame in (("model_inventory", inv), ("model_dependencies", dep)):
                con.register("frame_view", frame)
                con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame_view")
                con.unregister("frame_view")
            print(f"Database: {'sample' if args.sample else 'full'}; models={len(inv)} (tier 1/2/3 = {(inv.risk_tier == 1).sum()}/"
                  f"{(inv.risk_tier == 2).sum()}/{(inv.risk_tier == 3).sum()}), dependency edges={len(dep)}; sample run status: "
                  f"{(inv.sample_run_status == 'passed').sum()} passed; full run status: {(inv.full_run_status == 'passed').sum()} passed")
            run_checks(con, checks, inv, dep)
            checks.finish()
            record_run(con, "7.1", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        out.mkdir(parents=True, exist_ok=True)
        p1, p2 = out / "model_inventory.csv", out / "model_inventory.md"
        inv.drop(columns=["tier_rule"]).to_csv(p1, index=False)
        show = inv[["model_id", "name", "steps", "uses", "kind", "risk_tier", "owner_role", "last_run_ist", "sample_run_status", "full_run_status"]]
        p2.write_text(f"# Model inventory ({'sample' if args.sample else 'full'} database)\n\n{mr.TIER_RULE}.\n\n" + mr.markdown_table(show)
                      + "\n## Dependencies\n\n" + mr.markdown_table(dep))
        for p in (p1, p2, plot(inv, dep, out, args.sample)):
            print(f"Wrote {p.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
