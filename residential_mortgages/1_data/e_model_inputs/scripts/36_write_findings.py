import argparse
import importlib.util
import math
from datetime import date
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from residential_mortgages.shared import Checks, connect, record_run, settings

STAGE_DIR = Path(__file__).resolve().parents[1]
# What each later module takes from Module 1 (module names as in the build plan)
HANDOFF = {
    "Module 2: Probability of default": ["model_sample_pd", "book_snapshots", "loan_month_features", "feature_catalogue",
                                         "risk_driver_strength", "segmentation_tests", "default_rate_summary",
                                         "data_sufficiency"],
    "Module 3: Loss and exposure": ["model_sample_lgd", "model_sample_ead", "credit_exit_losses", "loss_rate_summary",
                                    "loss_development", "default_resolutions", "ltv_at_default", "ead_drift",
                                    "prepayment_speeds"],
    "Module 4: IFRS 9 provisions": ["monthly_hazards", "competing_risk_curves", "vintage_default_curves", "roll_rates",
                                    "thirty_day_evidence", "cure_rates_by_arrears", "default_episodes"],
    "Module 5: Capital": ["capital_ltv_bands", "implied_correlation", "default_rate_summary", "loss_rate_summary"],
    "Module 6: Stress testing": ["portfolio_rates_quarterly", "economy_correlations", "downturn_severity",
                                 "economy_monthly", "state_house_prices_monthly"],
    "Module 7: Model risk": ["monitoring_baselines", "today_vs_history", "data_limits", "lending_changes",
                             "population_waterfall", "feature_waterfall"],
}
# Each need in the `_agent/plan.md` gap table, with the tables and columns that meet it (checked, not just listed)
NEEDS = {
    "Loan-month features every month, not only December": {"loan_month_features": ["loan_id", "reporting_period",
                                                                                     "worst_arrears_6m"]},
    "Month-end books for the latest 24 months (allowance movements)": {"book_snapshots": ["snapshot_month", "balance"]},
    "Modification, deferral, forbearance flag each month (qualitative SICR, probation)": {
        "loan_months_clean": ["modified", "payment_deferral", "forbearance_plan"]},
    "Economy at origination and at each month, by state": {
        "economy_monthly": ["period", "unemployment_known_pct"], "state_house_prices_monthly": ["state", "period"],
        "loan_month_features": ["orig_unemployment_pct", "state_hpi_change_12m"]},
    "Unpaid interest at default": {"credit_exit_losses": ["unpaid_interest_estimate"]},
    "Write-offs and post-write-off recoveries": {"credit_exit_losses": ["foreclosure_writeoff"],
                                                 "loss_development": []},
    "Owner-occupied vs income-producing flag": {"loans_clean": ["occupancy", "income_producing"]},
    "Train / test / out-of-time samples for PD, LGD, EAD": {"model_sample_pd": ["split"], "model_sample_lgd": ["split"],
                                                            "model_sample_ead": ["split"]},
    "Default episodes with EAD at default, cure flag, cash flows, loss triangle": {
        "default_episodes": ["balance_at_default", "cure_month"], "workout_cash_flows": ["loan_id"],
        "loss_development": []},
    "Downturn period, long-run default rate, macro history for scenarios": {
        "default_rate_summary": ["measure", "value"], "portfolio_rates_quarterly": ["quarter", "default_rate"],
        "downturn_duration": ["episode"]},
    "Monitoring baselines": {"monitoring_baselines": ["driver", "development_share"]},
    "Data cut month on every table (for refreshes)": {"run_log": ["data_cut_month"]},
}
PLAN = REPO_ROOT / "_agent" / "plan.md"
SMOOTHING = 0.5  # added to an empty bad or good cell only, the same convention as step 1.09
WEAK_IV = 0.02


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.32 findings and hand-off")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def build_real_outcome(con, cut: date) -> None:
    # Same layout as provisional_outcome, but bad = an adjusted default episode starting within 24 months of first payment
    con.execute(
        f"""
        CREATE OR REPLACE TABLE loan_outcome_24m AS
        SELECT p.loan_id, p.acquisition_quarter, p.first_payment_date, p.window_end,
               CASE WHEN d.default_month IS NOT NULL THEN 'bad'
                    WHEN p.outcome = 'excluded' THEN 'excluded'
                    WHEN p.window_end > DATE '{cut}' THEN 'not_yet_observed'
                    ELSE 'good' END AS outcome,
               d.default_month AS first_bad_month, d.trigger AS first_bad_trigger,
               CASE WHEN d.default_month IS NULL THEN p.exclusion_reason END AS exclusion_reason,
               p.orig_upb, p.months_observed, p.unknown_arrears_months
        FROM provisional_outcome p
        LEFT JOIN (SELECT e.loan_id, MIN(e.default_month) AS default_month, arg_min(e.trigger, e.default_month) AS trigger
                   FROM default_episodes e JOIN provisional_outcome q USING (loan_id)
                   WHERE e.version = 'adjusted' AND e.default_month BETWEEN q.first_payment_date AND q.window_end
                   GROUP BY 1) d USING (loan_id)
        """
    )


def iv_from_bands(df, bad: str, good: str) -> float:
    # IV over bands, with SMOOTHING in empty cells (step 1.09 convention)
    g = df.groupby("band")[[bad, good]].sum()
    b, gd = g[bad].where(g[bad] > 0, SMOOTHING), g[good].where(g[good] > 0, SMOOTHING)
    pb, pg = b / b.sum(), gd / gd.sum()
    return float(((pg - pb) * (pg / pb).apply(math.log)).sum())


def blank_ratio(df, bad: str, good: str) -> float | None:
    # Bad rate of blank values over bad rate of filled values (None when either side is empty or has no bads)
    s = df.groupby("blank")[[bad, good]].sum()
    if not (True in s.index and False in s.index and s.loc[False].sum() and s.loc[True].sum()):
        return None
    rate = lambda k: s.loc[k, bad] / (s.loc[k, bad] + s.loc[k, good])
    return float(rate(True) / rate(False)) if rate(False) > 0 else None


def iv_and_ratio(con, field: str, numeric: bool) -> tuple:
    # One pass per field for both outcomes; numeric bands = deciles of the loans with a known outcome under either
    # outcome (not all loans), plus a blank band; categories as they are
    value = 'e.v'
    band = (f"CASE WHEN {value} IS NULL THEN 99 ELSE 1 + LEN(LIST_FILTER(c.cuts, lambda x: x < {value})) END"
            if numeric else f"COALESCE(NULLIF(TRIM(CAST({value} AS VARCHAR)), ''), 'blank')")
    cuts = (", (SELECT QUANTILE_CONT(v, [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]) AS cuts FROM e) c" if numeric else "")
    df = con.execute(
        f"""WITH e AS (SELECT l."{field}" AS v, p.outcome AS po, r.outcome AS ro
                       FROM loans_clean l JOIN provisional_outcome p USING (loan_id) JOIN loan_outcome_24m r USING (loan_id)
                       WHERE p.outcome IN ('bad', 'good') OR r.outcome IN ('bad', 'good'))
            SELECT {band} AS band, ({value} IS NULL OR TRIM(CAST({value} AS VARCHAR)) = '') AS blank,
                   COUNT(*) FILTER (WHERE po = 'bad') AS p_bad, COUNT(*) FILTER (WHERE po = 'good') AS p_good,
                   COUNT(*) FILTER (WHERE ro = 'bad') AS r_bad, COUNT(*) FILTER (WHERE ro = 'good') AS r_good
            FROM e{cuts} GROUP BY 1, 2"""
    ).df()
    return (iv_from_bands(df, "p_bad", "p_good"), iv_from_bands(df, "r_bad", "r_good"),
            blank_ratio(df, "p_bad", "p_good"), blank_ratio(df, "r_bad", "r_good"))


def build_comparison(con) -> None:
    # Per origination field: IV and blank-vs-filled ratio under the provisional and the real outcome
    # Only these two measures are recomputed; the step 1.06, 1.09 and 1.11b screens stay on the provisional outcome
    fields = con.execute(
        """SELECT d.field, c.data_type FROM data_dictionary d
           JOIN information_schema.columns c ON c.table_name = 'loans_clean' AND c.column_name = d.field
           WHERE d."table" = 'loans' AND d."group" = 'origination' ORDER BY 1"""
    ).fetchall()
    rows = []
    for field, dtype in fields:
        numeric = not any(t in dtype.upper() for t in ("VARCHAR", "DATE"))
        if "DATE" in dtype.upper():
            continue  # vintage proxies, not borrower risk (step 1.09)
        p_iv, r_iv, p_ratio, r_ratio = iv_and_ratio(con, field, numeric)
        rows.append((field, p_iv, r_iv, p_ratio, r_ratio))
    frame = pd.DataFrame(rows, columns=["field", "iv_provisional", "iv_real", "blank_vs_filled_provisional",
                                        "blank_vs_filled_real"])
    con.execute("CREATE OR REPLACE TABLE provisional_vs_real AS SELECT *, iv_real - iv_provisional AS iv_change "
                "FROM frame ORDER BY iv_real DESC")


class Facts:
    # Every number in the findings comes from a query kept here, so the check can read it again
    def __init__(self, con):
        self.con, self.items = con, []

    def get(self, sql: str):
        rows = self.con.execute(sql).fetchall()
        value = rows[0][0] if len(rows) == 1 else None  # a fact must come from exactly one row
        self.items.append((sql, value, len(rows)))
        return value


def write_findings(con, sample: bool) -> tuple[Facts, str]:
    # Findings and hand-off written from the tables; percentages are formatted from the stored fractions
    f = Facts(con)
    pct = lambda v, d=1: f"{100 * v:.{d}f}%"
    lra = f.get("SELECT value FROM default_rate_summary WHERE measure = 'long_run_average'")
    lra_x = f.get("SELECT value FROM default_rate_summary WHERE measure = 'long_run_average_without_2007_2010'")
    peak_y = f.get("SELECT YEAR(arg_max(snapshot_month, default_rate_count)) FROM default_rate_history "
                   "WHERE dimension = 'all' AND MONTH(snapshot_month) = 12")
    peak = f.get("SELECT MAX(default_rate_count) FROM default_rate_history WHERE dimension = 'all' AND MONTH(snapshot_month) = 12")
    downturns = f.get("SELECT STRING_AGG(RIGHT(measure, 4), ', ' ORDER BY measure) FROM default_rate_summary "
                      "WHERE measure LIKE 'downturn_year_%'")
    loss = f.get("SELECT SUM(net_loss) / SUM(balance_at_default) FROM credit_exit_losses WHERE NOT recent_sale_left_out")
    recent = f.get("SELECT COUNT(*) FROM credit_exit_losses WHERE recent_sale_left_out")
    to_sale = f.get("SELECT MEDIAN(months_default_to_sale) FROM credit_exit_losses")
    cure3 = f.get("SELECT SUM(share) FROM cure_rates_by_arrears WHERE months_behind_reached = 3 AND outcome LIKE 'current%'")
    cpr = f.get("SELECT cpr FROM prepayment_speeds WHERE dimension = 'era' ORDER BY opening_balance DESC LIMIT 1")
    cpr_era = f.get("SELECT value FROM prepayment_speeds WHERE dimension = 'era' ORDER BY opening_balance DESC LIMIT 1")
    loans = f.get("SELECT COUNT(*) FROM loans_clean")
    months = f.get("SELECT COUNT(*) FROM loan_months_clean")
    upb = f.get("SELECT SUM(orig_upb) FROM loans_clean")
    score_today = f.get("SELECT avg_credit_score FROM book_today_vs_precrisis ORDER BY snapshot_month DESC LIMIT 1")
    score_2006 = f.get("SELECT avg_credit_score FROM book_today_vs_precrisis ORDER BY snapshot_month LIMIT 1")
    top = f.get("SELECT STRING_AGG(field, ', ') FROM (SELECT field FROM risk_driver_strength WHERE scope = 'all' "
                "ORDER BY information_value DESC LIMIT 5)")
    top_orig = f.get("SELECT STRING_AGG(field, ', ') FROM (SELECT field FROM risk_driver_strength WHERE scope = 'all' "
                     "AND source = 'origination' ORDER BY information_value DESC LIMIT 3)")
    hpi_r = f.get("SELECT MIN(correlation) FROM economy_correlations WHERE area = 'national' AND rate = 'default_rate' "
                  "AND economy_value = 'national_hpi_change_12m'")
    avoided = f.get("SELECT SUM(avoided_defaults) FROM covid_adjustment_effect")
    later = f.get("SELECT SUM(avoided_but_defaulted_later) FROM covid_adjustment_effect")
    real_bad = f.get("SELECT AVG((outcome = 'bad')::INT) FROM loan_outcome_24m WHERE outcome IN ('bad', 'good')")
    prov_bad = f.get("SELECT AVG((outcome = 'bad')::INT) FROM provisional_outcome WHERE outcome IN ('bad', 'good')")
    limits = f.get("SELECT COUNT(*) FROM data_limits")
    psi_top = f.get("SELECT arg_max(driver, driver_psi) FROM today_vs_history")
    final = f.get("SELECT fields_out FROM feature_waterfall_steps WHERE stage = 9")
    compared = f.get("SELECT COUNT(*) FROM provisional_vs_real")
    crossed = f.get(f"SELECT COUNT(*) FROM provisional_vs_real WHERE (iv_provisional < {WEAK_IV}) <> (iv_real < {WEAK_IV})")

    lines = [
        "# Module 1 findings and hand-off", "",
        f"Written by `scripts/36_write_findings.py` from the {'sample' if sample else 'full'} database. Every number "
        "below is read from a table; nothing is typed by hand.", "",
        "## What the book is", "",
        f"- {loans:,} loans, {months:,} loan-months, original balance ${upb:,.0f}.",
        f"- The book today is stronger than before the crisis: balance-weighted credit score {score_today:.0f} against "
        f"{score_2006:.0f} in December 2006 (`book_today_vs_precrisis`).", "",
        "## How it behaves", "",
        f"- Long-run 12-month default rate {pct(lra, 2)} ({pct(lra_x, 2)} without 2007-2010); peak {pct(peak, 2)} for the "
        f"December {peak_y} book. Downturn years: {downturns} (`default_rate_summary`).",
        f"- Loans reaching 3 months behind are current again within 12 months in {pct(cure3)} of cases "
        "(`cure_rates_by_arrears`).",
        f"- Prepayment: CPR {pct(cpr)} for the largest origination era ({cpr_era}) (`prepayment_speeds`).",
        f"- Real 24-month bad rate {pct(real_bad, 2)} against the provisional {pct(prov_bad, 2)} used for early screening "
        "(`loan_outcome_24m`).",
        f"- On the real outcome we recomputed only the IV and blank-vs-filled ratio of {compared} origination fields "
        f"(`provisional_vs_real`); {crossed} of them cross the weak-IV line ({WEAK_IV}) between the two outcomes. The "
        "step 1.06, 1.09 and 1.11b screens and the feature waterfall were not rerun on the real outcome, so their "
        "verdicts rest on the provisional outcome.", "",
        "## Which features drive risk", "",
        f"- Highest information value against the 12-month default outcome on the December books: {top}; among "
        f"origination fields: {top_orig} (`risk_driver_strength`).",
        f"- {final} features in the final set (`feature_waterfall_steps`).", "",
        "## What happens after default", "",
        f"- Observed credit-exit loss ratio (net loss over balance at default, not an LGD estimate): {pct(loss)}, "
        f"leaving out {recent:,} sales in the last 6 months whose proceeds may still arrive; the sale comes a median "
        f"{to_sale:.0f} months after default (`credit_exit_losses`).", "",
        "## How it moves with the economy", "",
        f"- National house price change moves against the default rate (most negative correlation across the lags "
        f"tested {hpi_r:+.2f}; an association, not a forecast) (`economy_correlations`).",
        f"- {avoided:,} reported defaults in the COVID relief window come only from forbearance arrears and are not "
        f"defaults in the adjusted version; {later:,} of those defaulted later anyway (`covid_adjustment_effect`).", "",
        "## Data limits", "",
        f"- {limits} data limits are sized as inputs to a later margin of conservatism (`data_limits`); today's book differs most "
        f"from history in {psi_top} (`today_vs_history`).", "",
        "## Hand-off to Modules 2-7", "",
    ]
    for module, tables in HANDOFF.items():
        lines.append(f"- **{module}**: {', '.join(f'`{t}`' for t in tables)}")
    lines += ["", f"Key numbers for every module: long-run default rate {pct(lra, 2)}, downturn years {downturns}, "
                  f"credit-exit loss ratio {pct(loss)}, cure within 12 months from 3 behind {pct(cure3)}, CPR {pct(cpr)}."]
    return f, "\n".join(lines) + "\n"  # written by main only after COMMIT


def runner_steps(sample: bool) -> list[str]:
    # The ordered step list of the module runner, so this check cannot drift from it
    spec = importlib.util.spec_from_file_location("run_module_1", STAGE_DIR.parent / "00_run_module_1.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return [st for st, _ in runner.SCRIPTS if not (sample and st in runner.FULL_ONLY)]


def run_checks(con, facts: Facts, checks: Checks, sample: bool) -> None:
    # Findings numbers: one row each, read again, and key numbers matched to a second table; every plan need met
    # by tables with the needed columns and rows; the latest run of every earlier step on this database passed
    differ = sum(1 for sql, v, n in facts.items if n != 1 or v is None or con.execute(sql).fetchone()[0] != v)
    checks.add("findings_numbers_match_tables", differ == 0, f"numbers={len(facts.items)}, differing_or_missing={differ}")
    value = {sql: v for sql, v, _ in facts.items}
    second = con.execute(
        """SELECT (SELECT loans FROM population_waterfall WHERE step = 1),
                  (SELECT COUNT(*) FILTER (WHERE outcome = 'bad') / COUNT(*) FROM loan_outcome_24m
                   WHERE outcome IN ('bad', 'good')),
                  (SELECT COUNT(*) FROM feature_waterfall WHERE stage_removed = 'final')"""
    ).fetchone()
    first = (value["SELECT COUNT(*) FROM loans_clean"],
             value["SELECT AVG((outcome = 'bad')::INT) FROM loan_outcome_24m WHERE outcome IN ('bad', 'good')"],
             value["SELECT fields_out FROM feature_waterfall_steps WHERE stage = 9"])
    same = first[0] == second[0] and abs(first[1] - second[1]) < 1e-12 and first[2] == second[2]
    checks.add("key_numbers_match_a_second_table", same,
               f"loans {first[0]:,}/{second[0]:,}, real bad rate {first[1]:.6f}/{second[1]:.6f}, "
               f"final features {first[2]}/{second[2]}")
    planned = [line.split("|")[1].strip() for line in PLAN.read_text(encoding="utf-8").split("## What later modules need")[1]
               .split("\n## ")[0].splitlines() if line.startswith("| ") and not line.startswith("| Need")] if PLAN.exists() else []
    cols = {(t, c) for t, c in con.execute("SELECT table_name, column_name FROM information_schema.columns").fetchall()}
    unmapped = [n for n in planned if n not in NEEDS]
    unmet = [f"{t}.{c}" for need in NEEDS.values() for t, cs in need.items() for c in cs if (t, c) not in cols]
    tables = {t for need in NEEDS.values() for t in need} | {t for ts in HANDOFF.values() for t in ts}
    empty = [t for t in sorted(tables) if not any(tt == t for tt, _ in cols)
             or con.execute(f"SELECT COUNT(*) FROM (SELECT 1 FROM {t} LIMIT 1)").fetchone()[0] == 0]
    checks.add("every_plan_need_met_by_tables", PLAN.exists() and not unmapped and not unmet and not empty,
               f"plan needs={len(planned)}, unmapped={unmapped or 'none'}, missing columns={unmet or 'none'}, "
               f"missing or empty tables={empty or 'none'}")
    cut = settings()["data"]["data_cut_month"]
    steps = [st for st in runner_steps(sample) if st not in ("1.32", "1.33")]
    latest = dict(con.execute(
        "SELECT step, arg_max(checks_passed = checks_total, finished_at_ist) FROM run_log "
        "WHERE database = ? AND data_cut_month = ? GROUP BY 1", ["sample" if sample else "full", cut]).fetchall())
    not_passed = [st for st in steps if not latest.get(st)]
    checks.add("latest_run_passed_for_every_step", not not_passed,
               f"steps={len(steps)}, latest {'sample' if sample else 'full'} run on {cut} missing or failed: "
               f"{not_passed or 'none'}")


def main() -> None:
    # Build the real outcome and comparison and the findings text, check them inside one transaction;
    # findings.md and the CSV are written after COMMIT
    args = parse_args()
    checks = Checks()
    cut = date.fromisoformat(settings()["data"]["data_cut_month"] + "-01")
    output_dir = STAGE_DIR / "outputs" / ("sample" if args.sample else "full")
    output_dir.mkdir(parents=True, exist_ok=True)
    findings = (output_dir if args.sample else STAGE_DIR) / "findings.md"
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_real_outcome(con, cut)
            build_comparison(con)
            facts, text = write_findings(con, args.sample)
            counts = dict(con.execute("SELECT outcome, COUNT(*) FROM loan_outcome_24m GROUP BY 1").fetchall())
            print(f"Database: {'sample' if args.sample else 'full'}")
            print("Control totals: real 24-month outcome " + ", ".join(f"{k}={v:,}" for k, v in sorted(counts.items())))
            run_checks(con, facts, checks, args.sample)
            checks.finish()
            record_run(con, "1.32", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        findings.write_text(text, encoding="utf-8")
        path = output_dir / "provisional_vs_real.csv"
        con.execute(f"COPY (SELECT * FROM provisional_vs_real) TO '{path}' (HEADER)")
        for p in (path, findings):
            print(f"Wrote {p.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
