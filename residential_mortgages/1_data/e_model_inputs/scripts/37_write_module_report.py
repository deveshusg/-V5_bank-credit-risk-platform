import argparse
from decimal import Decimal
import importlib.util
import re
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, connect, now_ist, record_run, settings

MODULE_DIR = REPO_ROOT / "residential_mortgages/1_data"
TEMPLATE = Path(__file__).resolve().parents[1] / "module_report_template.md"
# Warning text is read from run_log.warning_text when the run log stores it; older runs have only the count
NO_TEXT = "warning text not logged for this run; see the script output"


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.33 module report")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def runner():
    # The module runner holds the script list and the full-only steps, so report and runner never disagree
    spec = importlib.util.spec_from_file_location("runner", MODULE_DIR / "00_run_module_1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Facts:
    # Every number in the report comes from a query kept here, so the check can read it again
    def __init__(self, con):
        self.con, self.items = con, []

    def get(self, sql: str):
        rows = self.con.execute(sql).fetchall()
        value = plain(rows[0][0]) if len(rows) == 1 else None  # a number must come from exactly one row
        self.items.append((sql, value))
        return value


def plain(value):
    # DuckDB returns DECIMAL columns as Decimal; the report works in ordinary numbers
    return float(value) if isinstance(value, Decimal) else value


def pct(v, d: int = 1) -> str:
    return f"{100 * v:.{d}f}%"


def fill_tokens(con, sample: bool) -> tuple[dict, Facts]:
    # Read every number the template needs; charts are linked relative to the report file
    f = Facts(con)
    mode = "sample" if sample else "full"
    cut = settings()["data"]["data_cut_month"]
    t = {"run.database": mode, "run.cut": cut, "run.written_ist": f"{now_ist():%Y-%m-%d %H:%M}"}
    t["book.first_year"] = str(f.get("SELECT MIN(YEAR(reporting_period)) FROM loan_months_clean"))
    t["book.last_year"] = str(f.get("SELECT MAX(YEAR(reporting_period)) FROM loan_months_clean"))
    t["book.years"] = str(int(t["book.last_year"]) - int(t["book.first_year"]) + 1)
    loans, months = f.get("SELECT COUNT(*) FROM loans"), f.get("SELECT COUNT(*) FROM loan_months")
    t["book.loans"], t["book.loan_months"] = f"{loans:,}", f"{months:,}"
    t["book.orig_upb"] = f"${f.get('SELECT SUM(orig_upb) FROM loans') / 1e9:,.2f} billion"
    mix = "SELECT {c} FROM book_today_vs_precrisis ORDER BY snapshot_month {o} LIMIT 1"
    t["mix.score_today"] = f"{f.get(mix.format(c='avg_credit_score', o='DESC')):.0f}"
    t["mix.score_2006"] = f"{f.get(mix.format(c='avg_credit_score', o='')):.0f}"
    t["mix.cashout_today"] = pct(f.get(mix.format(c="cash_out_share", o="DESC")), 0)
    t["mix.cashout_2006"] = pct(f.get(mix.format(c="cash_out_share", o="")), 0)

    summary = "SELECT value FROM default_rate_summary WHERE measure = '{}'"
    t["pd.lra"] = pct(f.get(summary.format("long_run_average")), 2)
    t["pd.lra_ex"] = pct(f.get(summary.format("long_run_average_without_2007_2010")), 2)
    dec = "FROM default_rate_history WHERE dimension = 'all' AND MONTH(snapshot_month) = 12"
    t["pd.peak"] = pct(f.get(f"SELECT MAX(default_rate_count) {dec}"), 2)
    t["pd.peak_year"] = str(f.get(f"SELECT YEAR(arg_max(snapshot_month, default_rate_count)) {dec}"))
    t["pd.bad_24m"] = pct(f.get("SELECT AVG((outcome = 'bad')::INT) FROM loan_outcome_24m "
                                "WHERE outcome IN ('bad', 'good')"), 2)
    t["prepay.cpr"] = pct(f.get("SELECT cpr FROM prepayment_speeds WHERE dimension = 'era' "
                                "ORDER BY opening_balance DESC LIMIT 1"), 0)
    t["prepay.era"] = f.get("SELECT value FROM prepayment_speeds WHERE dimension = 'era' "
                            "ORDER BY opening_balance DESC LIMIT 1")
    t["pd.downturns"] = f.get("SELECT STRING_AGG(RIGHT(measure, 4), ', ' ORDER BY measure) FROM default_rate_summary "
                              "WHERE measure LIKE 'downturn_year_%'") or "none"

    t["lgd.loss_rate"] = pct(f.get("SELECT SUM(net_loss) / SUM(balance_at_default) FROM credit_exit_losses "
                                   "WHERE NOT recent_sale_left_out"), 0)
    t["lgd.months_to_sale"] = f"{f.get('SELECT MEDIAN(months_default_to_sale) FROM credit_exit_losses'):.0f}"
    ltv = ("SELECT {c} FROM loss_rate_summary WHERE dimension = 'current LTV at default' AND value <> 'unknown' "
           "ORDER BY value {o} LIMIT 1")
    t["lgd.ltv_low"] = (f"{pct(f.get(ltv.format(c='loss_rate', o='')), 0)} at LTV "
                        f"{f.get(ltv.format(c='value', o=''))[3:]}")
    t["lgd.ltv_high"] = (f"{pct(f.get(ltv.format(c='loss_rate', o='DESC')), 0)} at "
                         f"{f.get(ltv.format(c='value', o='DESC'))[3:]}")
    t["lgd.cure_3"] = pct(f.get("SELECT SUM(share) FROM cure_rates_by_arrears WHERE months_behind_reached = 3 "
                                "AND outcome LIKE 'current%'"), 0)
    t["lgd.discount"] = pct(-f.get("SELECT MEDIAN(forced_sale_discount) FROM credit_exit_losses"), 0)

    grid = "FROM risk_grids WHERE grid = 'credit score x orig LTV'"
    score = f"SELECT SUM(defaults) / SUM(rows) AS r {grid} AND row_value <> '6: blank' GROUP BY row_value"
    low, high = f.get(f"SELECT MAX(r) FROM ({score})"), f.get(f"SELECT MIN(r) FROM ({score})")
    t["drivers.score_low"], t["drivers.score_high"] = pct(low, 1), pct(high, 2)
    t["drivers.score_spread"] = f"{low / high:.0f}"
    ltvs = f"SELECT SUM(defaults) / SUM(rows) AS r {grid} GROUP BY column_value"
    t["drivers.ltv_spread"] = f"{f.get(f'SELECT MAX(r) / MIN(r) FROM ({ltvs})'):.0f}"
    t["drivers.top"] = f.get("SELECT STRING_AGG(REPLACE(field, '_', ' '), ', ') FROM (SELECT field FROM "
                             "risk_driver_strength WHERE scope = 'all' AND source = 'behaviour' "
                             "ORDER BY information_value DESC LIMIT 3)")

    hpi_r = f.get("SELECT MIN(correlation) FROM economy_correlations WHERE area = 'national' "
                  "AND rate = 'default_rate' AND economy_value = 'national_hpi_change_12m'")
    t["econ.hpi_r"] = f"{hpi_r:+.2f}"
    t["econ.hpi_lead"] = str(f.get(
        "SELECT arg_min(economy_lead_months, correlation) FROM economy_correlations WHERE area = 'national' "
        "AND rate = 'default_rate' AND economy_value = 'national_hpi_change_12m'"))
    t["econ.covid_avoided"] = f"{f.get('SELECT SUM(avoided_defaults) FROM covid_adjustment_effect'):,}"
    t["econ.us_fall"] = pct(-f.get("SELECT fall FROM house_price_peak_to_trough WHERE state = 'US' "
                                   "AND episode = '2006-2012 cycle'"), 0)
    t["econ.neg_equity"] = pct(f.get("SELECT MAX(negative_equity_balance_share) FROM current_ltv_book "
                                     "WHERE measure = 'indexed'"), 0)
    dd = "SELECT months_above_long_run_average FROM downturn_duration WHERE episode = '{}'"
    t["cycle.months_2008"] = str(f.get(dd.format("2008")))
    t["cycle.months_2020"] = str(f.get(dd.format("2020")))
    ten_years = ("SELECT LEFT(origination_quarter, 4) AS y, SUM(cumulative_defaults) / SUM(loans) AS r "
                 "FROM vintage_default_curves WHERE months_on_book = 120 GROUP BY 1")
    t["vintage.worst_year"] = f.get(f"SELECT arg_max(y, r) FROM ({ten_years})")
    t["vintage.worst"] = pct(f.get(f"SELECT MAX(r) FROM ({ten_years})"), 0)
    t["vintage.recent"] = pct(f.get(
        "SELECT SUM(cumulative_defaults) / SUM(loans) FROM vintage_default_curves "
        "WHERE LEFT(origination_quarter, 4) BETWEEN '2010' AND '2015' AND months_on_book = 120"), 1)

    t["rep.top_shift"] = f.get("SELECT REPLACE(arg_max(driver, driver_psi), '_', ' ') FROM today_vs_history")
    t["rep.top_psi"] = f"{f.get('SELECT MAX(driver_psi) FROM today_vs_history'):.2f}"
    t["rep.thin_bands"] = str(f.get("SELECT COUNT(*) FROM today_vs_history WHERE little_history"))
    t["rep.limits"] = str(f.get("SELECT COUNT(*) FROM data_limits"))
    ms = "SELECT rate_or_mean FROM model_sample_summary WHERE sample = '{}' AND split = '{}'"
    t["samples.pd_train"] = pct(f.get(ms.format("PD", "train")), 2)
    t["samples.pd_test"] = pct(f.get(ms.format("PD", "test")), 2)
    t["samples.ead_ratio"] = pct(f.get("SELECT AVG(ead_ratio) FROM model_sample_ead"), 0)
    tde = "SELECT default_within_12_months FROM thirty_day_evidence WHERE loan_group = '{}'"
    t["ifrs9.one_behind"] = pct(f.get(tde.format("first 1 month behind")), 0)
    t["ifrs9.never"] = pct(f.get(tde.format("never behind")), 1)
    t["capital.rho"] = f"{f.get('SELECT implied_asset_correlation FROM implied_correlation'):.3f}"
    t["capital.rho_reg"] = f"{f.get('SELECT capital_asset_correlation FROM implied_correlation'):.2f}"

    t["a.evidence"] = (f"{loans:,} loans and {months:,} loan-months in all "
                       f"{f.get('SELECT COUNT(*) FROM reconciliation_by_quarter')} quarters reconciled")
    fields = f.get("SELECT COUNT(*) FROM field_leakage")
    quarantined = f.get("SELECT COUNT(*) FROM field_leakage WHERE class = 'quarantined'")
    episodes = f.get("SELECT COUNT(*) FROM default_episodes WHERE version = 'adjusted'")
    t["b.evidence"] = f"{fields} fields classified; {quarantined} quarantined for leakage"
    t["c.evidence"] = (f"{episodes:,} default episodes; long-run default rate {t['pd.lra']}; "
                       f"24-month bad rate {t['pd.bad_24m']}")
    t["d.evidence"] = (f"credit-exit loss ratio {t['lgd.loss_rate']}; cure from 3 behind {t['lgd.cure_3']}; "
                       f"CPR {t['prepay.cpr']} ({t['prepay.era']} era); house prices against defaults ({t['econ.hpi_r']})")
    features = f.get("SELECT fields_out FROM feature_waterfall_steps WHERE stage = 9")
    pd_rows = f.get("SELECT SUM(rows) FROM model_sample_summary WHERE sample = 'PD'")
    t["e.evidence"] = f"{features} final features; {pd_rows:,} PD sample rows"

    base = "c_clean_data_and_defaults/outputs/" + mode
    analytics = "d_portfolio_analytics/outputs/" + mode
    t["chart.default_rate"] = f"{base}/default_rate_history.png"
    t["chart.vintages"] = f"{base}/cumulative_default_by_vintage.png"
    t["chart.grid"] = f"{analytics}/credit_score_ltv_grid.png"
    t["chart.loss"] = f"{analytics}/loss_rate_by_ltv_at_default.png"
    t["chart.economy"] = f"{analytics}/default_rate_vs_unemployment_and_house_prices.png"
    t["chart.psi"] = f"{analytics}/today_vs_history_psi.png"

    run = runner()
    full_only = [st for st, _ in run.SCRIPTS if st in run.FULL_ONLY] if sample else []
    expected = [(st, sc) for st, sc in run.SCRIPTS if st != "1.33" and st not in full_only]
    has_text = con.execute("SELECT COUNT(*) FROM information_schema.columns WHERE table_name = 'run_log' "
                           "AND column_name = 'warning_text'").fetchone()[0] > 0
    runs = {r[0]: r[1:] for r in con.execute(
        f"""SELECT step, arg_max(checks_passed, finished_at_ist), arg_max(checks_total, finished_at_ist),
                   arg_max(warnings, finished_at_ist), MAX(finished_at_ist),
                   {'arg_max(warning_text, finished_at_ist)' if has_text else 'NULL'}
            FROM run_log WHERE database = ? AND data_cut_month = ? GROUP BY 1""", [mode, cut]).fetchall()}
    status = {st: ("Yet to be run" if st not in runs else "FAIL" if runs[st][0] != runs[st][1]
                   else "WARN" if runs[st][2] else "PASS") for st, _ in expected}
    t["trust.steps"] = str(len(expected))
    t["trust.steps_passed"] = str(sum(v in ("PASS", "WARN") for v in status.values()))
    t["trust.checks"] = f"{sum(runs[st][1] for st, _ in expected if st in runs):,}"
    t["trust.skipped"] = (f"{', '.join('step ' + st for st in full_only)} runs on the full run only" if full_only
                          else "no step was skipped")
    notes = [f"- Step {st}: {runs[st][4] or NO_TEXT}." for st, _ in expected if status[st] == "WARN"]
    t["trust.warnings"] = ("Warnings raised on the latest run of each step (none stops the run):\n\n"
                           + "\n".join(notes)) if notes else "No warnings were raised on the latest runs."
    table = ["| Step | Script | Last run (IST) | Checks passed / total | Warnings | Status |", "|---|---|---|---|---|---|"]
    for st, sc in expected:
        r = runs.get(st)
        table.append(f"| {st} | `{Path(sc).name}` | " + (f"{r[3]:%Y-%m-%d %H:%M} | {r[0]} / {r[1]} | {r[2]} | {status[st]} |"
                                                       if r else "- | - | - | Yet to be run |"))
    table += [f"| {st} | `{Path(sc).name}` | - | - | - | Full run only |" for st, sc in run.SCRIPTS if st in full_only]
    t["trust.run_table"] = "\n".join(table)
    t["trust.run_rows"] = len(table) - 2  # not a template token; read by the check
    t["open.full_run"] = ("Full-data run by the analyst: `python residential_mortgages/1_data/00_run_module_1.py` "
                          "writes `module_report_full.md`." if sample else "This is the full-data report.")
    return t, f


def run_checks(con, facts: Facts, tokens: dict, text: str, checks: Checks) -> None:
    # Every number came from one row of an existing table; key numbers agree with control totals kept elsewhere
    # (not by rereading the same SQL, and without rescanning the loan-month table); the run table covers every
    # runner script; every chart exists; no placeholder left
    missing = [sql for sql, v in facts.items if v is None]
    checks.add("report_numbers_read_from_tables", not missing, f"numbers={len(facts.items)}, missing={missing[:2] or 'none'}")
    value = dict(facts.items)
    rec_loans, rec_months, wf_loans, lra, peak, loss = con.execute(
        """SELECT (SELECT SUM(loans_loaded) FROM reconciliation_by_quarter),
                  (SELECT SUM(loan_months_loaded) FROM reconciliation_by_quarter),
                  (SELECT loans FROM population_waterfall WHERE step = 1),
                  (SELECT value FROM default_rate_summary WHERE measure = 'long_run_average'),
                  (SELECT MAX(default_rate_count) FROM default_rate_history WHERE dimension = 'all' AND MONTH(snapshot_month) = 12),
                  (SELECT SUM(net_loss) / SUM(balance_at_default) FROM credit_exit_losses)"""
    ).fetchone()
    loans, months = value["SELECT COUNT(*) FROM loans"], value["SELECT COUNT(*) FROM loan_months"]
    ok = loans == rec_loans and months == rec_months and lra is not None and 0 < lra < peak and loss is not None
    checks.add("key_numbers_match_control_totals", ok,
               f"loans {loans:,} / reconciled {rec_loans:,} / waterfall start {wf_loans:,}; loan-months {months:,} / "
               f"reconciled {rec_months:,}; long-run rate {lra:.4%} below the peak {peak:.4%}")
    run = runner()
    expected = sum(1 for st, _ in run.SCRIPTS if st != "1.33")
    checks.add("every_script_in_run_table", tokens["trust.run_rows"] == expected,
               f"runner scripts={expected}, rows in the run table={tokens['trust.run_rows']}")
    charts = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    missing = [c for c in charts if not (MODULE_DIR / c).exists()]
    checks.add("every_chart_exists", charts and not missing, f"charts={len(charts)}, missing={missing or 'none'}")
    left = re.findall(r"\{\{[^}]+\}\}", text)
    checks.add("no_placeholder_left", not left, f"left={left[:3] or 'none'}")


def main() -> None:
    # Fill the template from the database, check it and log the run inside one transaction
    args = parse_args()
    checks = Checks()
    path = MODULE_DIR / f"module_report_{'sample' if args.sample else 'full'}.md"
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            tokens, facts = fill_tokens(con, args.sample)
            text = re.sub(r"\{\{([^}]+)\}\}", lambda m: str(tokens.get(m.group(1), m.group(0))),
                          TEMPLATE.read_text(encoding="utf-8"))
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Counts: numbers read from tables={len(facts.items)}, template values={len(tokens)}, "
                  f"run table rows={tokens['trust.run_rows']}")
            run_checks(con, facts, tokens, text, checks)
            checks.finish()
            record_run(con, "1.33", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        path.write_text(text, encoding="utf-8")  # only after COMMIT
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
