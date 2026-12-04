import argparse
import os
from datetime import date
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from residential_mortgages.shared import Checks, connect, record_run, settings

DEFERRALS = {"covid_deferral": "COVID payment deferral", "payment_deferral": "payment deferral",
             "disaster_deferral": "disaster deferral"}
PLANS = {"forbearance_plan": "forbearance", "trial_plan": "trial", "repayment_plan": "repayment plan"}


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.25 forbearance")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def build_assistance_months(con) -> None:
    # One view used by the monthly table and the relief starts, so both read the same "newly modified" rule:
    # modification turning on against the last known value (blank months skipped)
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW assistance_months AS
        SELECT loan_id, reporting_period, months_behind, payment_deferral, forbearance_plan,
               COALESCE(current_upb, 0)::DOUBLE AS upb, COALESCE(upb_estimated, FALSE) AS upb_estimated,
               COALESCE(modified AND NOT LAST_VALUE(modified IGNORE NULLS) OVER (
                   PARTITION BY loan_id ORDER BY reporting_period
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), FALSE) AS newly_modified
        FROM loan_months_clean
        """
    )


def build_monthly(con) -> None:
    # Per month: loans and balance newly modified (balance also split out where it is estimated, since early
    # balances are masked), with each kind of payment deferral and each kind of plan, and the loans in
    # forbearance or COVID deferral counted once (a loan can be in both)
    cols = []
    for name, value in {**DEFERRALS}.items():
        cols += [f"COUNT(*) FILTER (WHERE payment_deferral = '{value}') AS {name}_loans",
                 f"SUM(upb) FILTER (WHERE payment_deferral = '{value}') AS {name}_balance"]
    for name, value in PLANS.items():
        cols += [f"COUNT(*) FILTER (WHERE forbearance_plan = '{value}') AS {name}_loans",
                 f"SUM(upb) FILTER (WHERE forbearance_plan = '{value}') AS {name}_balance"]
    con.execute(
        f"""
        CREATE OR REPLACE TABLE forbearance_monthly AS
        SELECT reporting_period AS month, COUNT(*) FILTER (WHERE newly_modified) AS newly_modified_loans,
               SUM(upb) FILTER (WHERE newly_modified) AS newly_modified_balance,
               SUM(upb) FILTER (WHERE newly_modified AND upb_estimated) AS newly_modified_balance_estimated,
               {', '.join(cols)},
               COUNT(*) FILTER (WHERE forbearance_plan = 'forbearance' OR payment_deferral = 'COVID payment deferral')
                   AS forbearance_or_covid_deferral_loans
        FROM assistance_months GROUP BY 1 ORDER BY 1
        """
    )


def build_relief_outcomes(con, cut: date) -> None:
    # For each loan's first modification, first deferral and first forbearance plan: arrears before and after,
    # re-default within 12 and 24 months (adjusted version; from the cure when relief came in default)
    # A window is censored (blank) when it runs past the cut, or the loan stopped reporting or left for another
    # reason before the window ended without a default; a payoff inside the window counts as no re-default
    def window(n: int) -> str:
        return f"""CASE WHEN s.measured_from IS NULL THEN NULL
                        WHEN EXISTS (SELECT 1 FROM default_episodes e WHERE e.loan_id = s.loan_id
                                     AND e.version = 'adjusted' AND e.default_month > s.measured_from
                                     AND e.default_month <= s.measured_from + INTERVAL {n} MONTH) THEN TRUE
                        WHEN f.paid_off <= s.measured_from + INTERVAL {n} MONTH THEN FALSE
                        WHEN s.measured_from + INTERVAL {n} MONTH > DATE '{cut}' THEN NULL
                        WHEN f.last_seen < s.measured_from + INTERVAL {n} MONTH THEN NULL
                        ELSE FALSE END"""
    con.execute(
        f"""
        CREATE OR REPLACE TABLE relief_outcomes AS
        WITH m AS (SELECT * FROM assistance_months),
        fate AS (SELECT loan_id, MAX(reporting_period) AS last_seen,
                        MIN(reporting_period) FILTER (WHERE is_exit_month AND exit_code = '01') AS paid_off
                 FROM loan_months_clean GROUP BY 1),
        starts AS (
            SELECT loan_id, 'modification' AS relief, MIN(reporting_period) AS start FROM m WHERE newly_modified GROUP BY 1
            UNION ALL
            SELECT loan_id, 'payment deferral', MIN(reporting_period) FROM m WHERE payment_deferral <> 'none' GROUP BY 1
            UNION ALL
            SELECT loan_id, 'forbearance plan', MIN(reporting_period) FROM m WHERE forbearance_plan = 'forbearance'
            GROUP BY 1
        )
        , placed AS (
            -- Relief granted in default is judged from the cure: until then a new default cannot start.
            -- Episodes that end without a cure (sale, payoff, still open) have no re-default window.
            SELECT s.*, e.end_reason AS episode_end, e.cure_month,
                   CASE WHEN e.loan_id IS NULL THEN s.start ELSE e.cure_month END AS measured_from
            FROM starts s
            LEFT JOIN default_episodes e ON e.loan_id = s.loan_id AND e.version = 'adjusted'
                 AND e.default_month <= s.start AND s.start <= e.end_month
        )
        SELECT s.loan_id, s.relief, s.start,
               CASE WHEN s.episode_end IS NULL THEN 'performing' ELSE 'in default' END AS status_at_start,
               s.measured_from AS redefault_measured_from,
               (SELECT MAX(months_behind) FROM m WHERE m.loan_id = s.loan_id
                  AND m.reporting_period >= s.start - INTERVAL 6 MONTH AND m.reporting_period < s.start)
                   AS worst_behind_6m_before,
               (SELECT months_behind FROM m WHERE m.loan_id = s.loan_id
                  AND m.reporting_period = s.start + INTERVAL 6 MONTH) AS behind_6m_after,
               (SELECT months_behind FROM m WHERE m.loan_id = s.loan_id
                  AND m.reporting_period = s.start + INTERVAL 12 MONTH) AS behind_12m_after,
               {window(12)} AS defaulted_within_12m,
               {window(24)} AS defaulted_within_24m
        FROM placed s LEFT JOIN fate f USING (loan_id)
        """
    )


def build_covid_effect(con, config: dict) -> None:
    # Defaults by month under both versions; avoided = reported default months in the relief window with no
    # adjusted default that month; "defaulted later anyway" = an adjusted default after the reported one
    d = config["default_definition"]
    start, end = d["covid_relief_start"] + "-01", d["covid_relief_end"] + "-01"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE covid_adjustment_effect AS
        WITH r AS (SELECT * FROM default_episodes WHERE version = 'reported'),
        a AS (SELECT * FROM default_episodes WHERE version = 'adjusted'),
        avoided AS (
            SELECT r.loan_id, r.default_month, r.balance_at_default,
                   EXISTS (SELECT 1 FROM a WHERE a.loan_id = r.loan_id AND a.default_month > r.default_month)
                       AS defaulted_later
            FROM r WHERE r.default_month BETWEEN DATE '{start}' AND DATE '{end}'
              AND NOT EXISTS (SELECT 1 FROM a WHERE a.loan_id = r.loan_id AND a.default_month = r.default_month)
        ),
        months AS (SELECT DISTINCT reporting_period AS month FROM loan_months_clean),  -- every month, zeros included
        rc AS (SELECT default_month AS month, COUNT(*) AS n FROM r GROUP BY 1),
        ac AS (SELECT default_month AS month, COUNT(*) AS n FROM a GROUP BY 1),
        vc AS (SELECT default_month AS month, COUNT(*) AS n, SUM(balance_at_default) AS b,
                      COUNT(*) FILTER (WHERE defaulted_later) AS later FROM avoided GROUP BY 1)
        SELECT m.month, COALESCE(rc.n, 0) AS reported_defaults, COALESCE(ac.n, 0) AS adjusted_defaults,
               COALESCE(vc.n, 0) AS avoided_defaults, COALESCE(vc.b, 0) AS avoided_balance,
               COALESCE(vc.later, 0) AS avoided_but_defaulted_later
        FROM months m LEFT JOIN rc USING (month) LEFT JOIN ac USING (month) LEFT JOIN vc USING (month)
        ORDER BY 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE covid_adjustment_effect_yearly AS
        SELECT YEAR(month) AS year, SUM(reported_defaults) AS reported_defaults,
               SUM(adjusted_defaults) AS adjusted_defaults, SUM(avoided_defaults) AS avoided_defaults,
               SUM(avoided_balance) AS avoided_balance, SUM(avoided_but_defaulted_later) AS avoided_but_defaulted_later
        FROM covid_adjustment_effect GROUP BY 1 ORDER BY 1
        """
    )


def run_checks(con, checks: Checks) -> None:
    # Every monthly count and balance equals a direct count of loan_months_clean; newly modified recounted with
    # a self-join instead of the window; a 12-month re-default implies a 24-month one; adjusted defaults to date
    # never above reported (adjusted can come later); the yearly table adds up to the monthly one
    direct = []
    for name, value in DEFERRALS.items():
        direct += [(f"{name}_loans", f"COUNT(*) FILTER (WHERE payment_deferral = '{value}')"),
                   (f"{name}_balance", f"SUM(COALESCE(current_upb, 0)::DOUBLE) FILTER (WHERE payment_deferral = '{value}')")]
    for name, value in PLANS.items():
        direct += [(f"{name}_loans", f"COUNT(*) FILTER (WHERE forbearance_plan = '{value}')"),
                   (f"{name}_balance", f"SUM(COALESCE(current_upb, 0)::DOUBLE) FILTER (WHERE forbearance_plan = '{value}')")]
    direct.append(("forbearance_or_covid_deferral_loans", "COUNT(DISTINCT loan_id) FILTER (WHERE forbearance_plan = "
                   "'forbearance' OR payment_deferral = 'COVID payment deferral')"))
    off = con.execute(
        f"""SELECT {', '.join(f"COUNT(*) FILTER (WHERE (f.{c} IS NULL) <> (d.{c} IS NULL) OR ABS(f.{c} - d.{c}) >= 0.01)"
                              for c, _ in direct)}
            FROM forbearance_monthly f
            FULL JOIN (SELECT reporting_period AS month, {', '.join(f'{e} AS {c}' for c, e in direct)}
                       FROM loan_months_clean GROUP BY 1) d USING (month)"""
    ).fetchone()
    wrong = {c: n for (c, _), n in zip(direct, off) if n}
    months = con.execute("SELECT COUNT(*) FROM forbearance_monthly").fetchone()[0]
    checks.add("monthly_counts_reconcile", not wrong, f"months={months}, columns checked={len(direct)}, differing={wrong or 0}")
    # newly modified recounted with LAG over the months whose flag is known (not LAST_VALUE IGNORE NULLS):
    # modified now, and the previous known flag was not modified; a loan's first known month never counts
    recount = con.execute(
        """SELECT reporting_period AS month, COUNT(*) AS n, SUM(COALESCE(current_upb, 0)::DOUBLE) AS b
           FROM (SELECT reporting_period, current_upb, modified,
                        LAG(modified) OVER (PARTITION BY loan_id ORDER BY reporting_period) AS prev
                 FROM loan_months_clean WHERE modified IS NOT NULL)
           WHERE modified AND prev IS NOT NULL AND NOT prev GROUP BY 1"""
    ).df()
    mine = con.execute("SELECT month, newly_modified_loans AS n, newly_modified_balance AS b FROM forbearance_monthly "
                       "WHERE newly_modified_loans > 0").df()
    merged = mine.merge(recount, on="month", how="outer", suffixes=("", "_re")).fillna(0)
    diff = int(((merged["n"] != merged["n_re"]) | ((merged["b"] - merged["b_re"]).abs() >= 0.01)).sum())
    checks.add("newly_modified_matches_recount", diff == 0,
               f"loans newly modified={int(merged['n'].sum()):,}, recount={int(merged['n_re'].sum()):,}, months_differing={diff}")
    bad = con.execute(
        "SELECT COUNT(*) FROM relief_outcomes WHERE defaulted_within_12m AND NOT defaulted_within_24m").fetchone()[0]
    checks.add("12m_redefault_implies_24m", bad == 0, f"rows_breaking_rule={bad}")
    above, above_monthly = con.execute(
        """SELECT COUNT(*) FILTER (WHERE cum_a > cum_r), COUNT(*) FILTER (WHERE adjusted_defaults > reported_defaults)
           FROM (SELECT *, SUM(adjusted_defaults) OVER (ORDER BY month) AS cum_a,
                           SUM(reported_defaults) OVER (ORDER BY month) AS cum_r FROM covid_adjustment_effect)"""
    ).fetchone()
    checks.add("adjusted_not_above_reported", above == 0,
               f"months where adjusted defaults to date exceed reported={above}; single months with more adjusted "
               f"than reported (defaults moved later)={above_monthly}")
    yearly_off = con.execute(
        "SELECT COUNT(*) FROM covid_adjustment_effect_yearly y JOIN (SELECT YEAR(month) AS year, SUM(avoided_defaults) AS v, "
        "SUM(reported_defaults) AS r FROM covid_adjustment_effect GROUP BY 1) m USING (year) "
        "WHERE y.avoided_defaults <> m.v OR y.reported_defaults <> m.r").fetchone()[0]
    checks.add("yearly_effect_adds_up", yearly_off == 0, f"years_differing={yearly_off}")


def write_chart(con, path: Path, sample: bool) -> None:
    # 2019-2023: loans in forbearance or COVID deferral (bars) against defaults under both versions (lines)
    rows = con.execute(
        """SELECT f.month, f.forbearance_or_covid_deferral_loans,
                  COALESCE(c.reported_defaults, 0), COALESCE(c.adjusted_defaults, 0)
           FROM forbearance_monthly f LEFT JOIN covid_adjustment_effect c USING (month)
           WHERE f.month BETWEEN DATE '2019-01-01' AND DATE '2023-12-01' ORDER BY 1"""
    ).fetchall()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar([r[0] for r in rows], [r[1] for r in rows], width=25, color="#f6e05e", label="Loans in forbearance or COVID deferral (each loan once)")
    ax.set_ylabel("Loans in relief")
    ax2 = ax.twinx()
    ax2.plot([r[0] for r in rows], [r[2] for r in rows], color="#a0aec0", lw=2, label="Defaults as reported")
    ax2.plot([r[0] for r in rows], [r[3] for r in rows], color="#c53030", lw=2, label="Defaults, COVID adjusted")
    ax2.set_ylabel("Defaults in the month")
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, frameon=False, loc="upper right")
    peak = max(rows, key=lambda r: r[2] - r[3])
    ax.set_title(f"Reported against COVID-adjusted defaults during relief: the largest monthly gap is "
                 f"{peak[2] - peak[3]:,} in {peak[0]:%b %Y}\n"
                 f"COVID relief and defaults by month, 2019-2023 ({'sample' if sample else 'full'} database)",
                 loc="left", fontsize=12)
    ax.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    # Build the three tables and check them inside one transaction; CSVs and chart after commit
    # A failed check rolls back so the earlier tables stay in place
    args = parse_args()
    checks = Checks()
    config = settings()
    cut = date.fromisoformat(config["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_assistance_months(con)
            build_monthly(con)
            build_relief_outcomes(con, cut)
            build_covid_effect(con, config)
            rel = con.execute(
                "SELECT relief, status_at_start, COUNT(*), COUNT(defaulted_within_12m), "
                "COUNT(*) FILTER (WHERE defaulted_within_12m IS NULL AND redefault_measured_from IS NOT NULL), "
                "AVG(defaulted_within_12m::INT) FROM relief_outcomes GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
            cov = con.execute("SELECT SUM(reported_defaults), SUM(adjusted_defaults), SUM(avoided_defaults), "
                              "SUM(avoided_but_defaulted_later) FROM covid_adjustment_effect").fetchone()
            print(f"Database: {'sample' if args.sample else 'full'}")
            print("Control totals: " + "; ".join(
                f"{r} ({s}) loans={n:,}, 12m window observed={o:,}, censored={c:,}, re-default 12m="
                + ("n/a" if x is None else f"{x:.1%}") for r, s, n, o, c, x in rel))
            print(f"  defaults reported={cov[0]:,}, adjusted={cov[1]:,}; avoided in the relief window={cov[2]:,}, "
                  f"of which defaulted later anyway={cov[3]:,}")
            run_checks(con, checks)
            checks.finish()
            record_run(con, "1.25", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for table in ("forbearance_monthly", "relief_outcomes", "covid_adjustment_effect", "covid_adjustment_effect_yearly"):
            path = output_dir / f"{table}.csv"
            con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
            paths.append(path)
        write_chart(con, output_dir / "covid_forbearance_and_defaults.png", args.sample)
        for path in paths + [output_dir / "covid_forbearance_and_defaults.png"]:
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
