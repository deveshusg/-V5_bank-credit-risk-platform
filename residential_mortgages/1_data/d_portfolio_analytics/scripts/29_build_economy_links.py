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
import pandas as pd

from residential_mortgages.shared import Checks, connect, record_run, settings

RATES = ["default_rate", "cure_rate", "smm_full", "loss_rate"]
ECONOMY = ["unemployment_pct", "unemployment_change_12m", "national_hpi_change_12m", "fed_funds_pct"]
LAGS_MONTHS = (0, 3, 6, 9, 12, 18, 24)
UNEMPLOYMENT_RISE = 1.5  # percentage points from trough to peak counts as a downturn
# Known-at columns and the raw series they come from, with the series name in economy_sources
KNOWN_AT = [("unemployment_known_pct", "unemployment_rate_pct", "unemployment rate"),
            ("federal_funds_known_pct", "federal_funds_rate_pct", "federal funds rate"),
            ("national_hpi_known_sa", "national_house_price_index_sa", "national house price index monthly")]


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.26 economy links")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def build_quarterly(con, cut: date) -> None:
    # Per calendar quarter, for the book and by occupancy and loan purpose: default, cure, full-payoff SMM and
    # loss rates, the average rate incentive, and the economy as known at the quarter end
    # Events are aggregated once per loan and quarter and joined, not looked up row by row. Episodes of one loan
    # do not overlap, so at most one is active at the quarter start; its cure month is the one counted
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW quarter_start AS  -- a view: ~1 in 3 loan-months on full data, streamed, not stored
        SELECT m.loan_id, CAST(m.reporting_period AS DATE) AS q_start, COALESCE(m.current_upb, 0)::DOUBLE AS balance,
               COALESCE(l.occupancy_label, 'blank') AS occupancy, COALESCE(l.loan_purpose_label, 'blank') AS loan_purpose,
               l.note_rate - e.new_loan_rate_pct AS rate_incentive,
               d.cure_month, d.loan_id IS NOT NULL AS in_default
        FROM loan_months_clean m JOIN loans_clean l USING (loan_id)
        LEFT JOIN economy_monthly e ON e.period = m.reporting_period - INTERVAL 1 MONTH
        LEFT JOIN default_episodes d ON d.loan_id = m.loan_id AND d.version = 'adjusted'
             AND d.default_month <= m.reporting_period
             AND (m.reporting_period < d.end_month OR (d.end_reason <> 'cured' AND m.reporting_period <= d.end_month))
        WHERE MONTH(m.reporting_period) IN (1, 4, 7, 10) AND NOT m.is_exit_month
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE portfolio_rates_quarterly AS
        WITH dq AS (SELECT DISTINCT loan_id, CAST(DATE_TRUNC('quarter', default_month) AS DATE) AS q_start
                    FROM default_episodes WHERE version = 'adjusted'),
        pq AS (SELECT DISTINCT loan_id, CAST(DATE_TRUNC('quarter', reporting_period) AS DATE) AS q_start
               FROM loan_months_clean WHERE is_exit_month AND exit_code = '01'),
        lq AS (SELECT loan_id, CAST(DATE_TRUNC('quarter', exit_month) AS DATE) AS q_start, SUM(net_loss) AS net_loss
               FROM credit_exit_losses GROUP BY 1, 2),
        ev AS (
            SELECT s.*, s.q_start + INTERVAL 3 MONTH AS q_end, dq.loan_id IS NOT NULL AS defaulted,
                   pq.loan_id IS NOT NULL AS paid_off, COALESCE(lq.net_loss, 0) AS net_loss
            FROM quarter_start s
            LEFT JOIN dq USING (loan_id, q_start) LEFT JOIN pq USING (loan_id, q_start) LEFT JOIN lq USING (loan_id, q_start)
        ),
        g AS (
            SELECT q_start,
                   COALESCE(CASE WHEN GROUPING(occupancy) = 0 THEN 'occupancy' END,
                            CASE WHEN GROUPING(loan_purpose) = 0 THEN 'loan_purpose' END, 'all') AS dimension,
                   COALESCE(occupancy, loan_purpose, 'all') AS value,
                   COUNT(*) FILTER (WHERE NOT in_default) AS performing_loans,
                   COUNT(*) FILTER (WHERE NOT in_default AND defaulted) AS defaults,
                   COUNT(*) FILTER (WHERE in_default) AS in_default_loans,
                   COUNT(*) FILTER (WHERE in_default AND cure_month >= q_start AND cure_month < q_end) AS cures,
                   SUM(balance) FILTER (WHERE NOT in_default) AS performing_balance,
                   SUM(balance) FILTER (WHERE NOT in_default AND paid_off) AS paid_off_balance,
                   SUM(balance) AS opening_balance, SUM(net_loss) AS net_loss,
                   AVG(rate_incentive) FILTER (WHERE NOT in_default) AS avg_rate_incentive
            FROM ev GROUP BY GROUPING SETS ((q_start), (q_start, occupancy), (q_start, loan_purpose))
        )
        SELECT YEAR(g.q_start) || 'Q' || QUARTER(g.q_start) AS quarter, g.*,
               defaults / NULLIF(performing_loans, 0) AS default_rate,
               cures / NULLIF(in_default_loans, 0) AS cure_rate,
               1 - POWER(1 - COALESCE(paid_off_balance, 0) / NULLIF(performing_balance, 0), 1 / 3) AS smm_full,  -- no payoffs = 0
               net_loss / NULLIF(opening_balance, 0) AS loss_rate,
               e.unemployment_known_pct::DOUBLE AS unemployment_pct,
               (e.unemployment_known_pct - e12.unemployment_known_pct)::DOUBLE AS unemployment_change_12m,
               (e.national_hpi_known_sa / e12.national_hpi_known_sa - 1)::DOUBLE AS national_hpi_change_12m,
               e.federal_funds_known_pct::DOUBLE AS fed_funds_pct
        FROM g
        LEFT JOIN economy_monthly e ON e.period = g.q_start + INTERVAL 2 MONTH
        LEFT JOIN economy_monthly e12 ON e12.period = g.q_start - INTERVAL 10 MONTH
        WHERE g.q_start <= DATE '{cut}'
        ORDER BY dimension, value, q_start
        """
    )


def build_correlations(con) -> None:
    # Correlation of each book rate with each economy value lagged 0-24 months (economy leading the rate),
    # plus state-level default rate against the state house price change
    q = con.execute(f"SELECT q_start, {', '.join(RATES + ECONOMY)} FROM portfolio_rates_quarterly "
                    "WHERE dimension = 'all' ORDER BY q_start").df()
    rows = []
    for lag in LAGS_MONTHS:
        shifted = q[ECONOMY].shift(lag // 3)
        for rate in RATES:
            for econ in ECONOMY:
                pair = pd.concat([q[rate], shifted[econ]], axis=1).dropna()
                r = pair.iloc[:, 0].corr(pair.iloc[:, 1]) if len(pair) > 2 else None
                rows.append(("national", rate, econ, lag, len(pair), None if pd.isna(r) else float(r)))
    state = con.execute(
        """
        WITH s AS (
            SELECT b.property_state AS state, YEAR(b.snapshot_month) AS year,
                   AVG((b.outcome_12m = 'default')::INT) AS rate
            FROM book_snapshots b WHERE MONTH(b.snapshot_month) = 12 AND b.default_status_adjusted = 'performing'
              AND b.outcome_12m IN ('default', 'no_default') GROUP BY 1, 2
        )
        SELECT s.state, CORR(s.rate, h.house_price_index_known_sa / h12.house_price_index_known_sa - 1) AS r, COUNT(*)
        FROM s
        JOIN state_house_prices_monthly h ON h.state = s.state AND h.period = MAKE_DATE(s.year + 1, 12, 1)
        JOIN state_house_prices_monthly h12 ON h12.state = s.state AND h12.period = MAKE_DATE(s.year, 12, 1)
        GROUP BY 1 HAVING COUNT(*) > 2
        """
    ).fetchall()
    # Coincident, not leading: the house price change is over the same year as the default outcome, so it was
    # not known at the snapshot; descriptive only, never a model input
    rows += [(f"state {s}", "default_rate_12m", "state_hpi_change_over_outcome_year_coincident", 0, n,
              None if r is None else float(r)) for s, r, n in state]
    # Prepayment against rates: full-payoff SMM against the average rate incentive of performing loans, by quarter
    inc = con.execute("SELECT smm_full, avg_rate_incentive FROM portfolio_rates_quarterly "
                      "WHERE dimension = 'all' ORDER BY q_start").df()
    for lag in LAGS_MONTHS:
        pair = pd.concat([inc["smm_full"], inc["avg_rate_incentive"].shift(lag // 3)], axis=1).dropna()
        r = pair.iloc[:, 0].corr(pair.iloc[:, 1]) if len(pair) > 2 else None
        rows.append(("national", "smm_full", "avg_rate_incentive", lag, len(pair), None if pd.isna(r) else float(r)))
    frame = pd.DataFrame(rows, columns=["area", "rate", "economy_value", "economy_lead_months", "quarters", "correlation"])
    con.execute("CREATE OR REPLACE TABLE economy_correlations AS SELECT * FROM frame")


def build_downturns(con) -> None:
    # National unemployment rises: from the running low, a rise of 1.5 points or more starts an episode; it ends at
    # the peak, the last month before unemployment first goes down; the next search starts from that peak.
    # House price falls come from step 1.19
    ur = con.execute("SELECT period, unemployment_rate_pct::DOUBLE FROM economy_monthly "
                     "WHERE unemployment_rate_pct IS NOT NULL AND period >= DATE '1999-01-01' ORDER BY 1").fetchall()
    rows, low, i = [], 0, 1
    while i < len(ur):
        if ur[i][1] < ur[low][1]:
            low = i
        elif ur[i][1] - ur[low][1] >= UNEMPLOYMENT_RISE:
            peak = i
            while peak + 1 < len(ur) and ur[peak + 1][1] >= ur[peak][1]:
                peak += 1
            rows.append(("unemployment rise", "US", ur[low][0], ur[peak][0], ur[peak][1] - ur[low][1],
                         (ur[peak][0].year - ur[low][0].year) * 12 + ur[peak][0].month - ur[low][0].month))
            low, i = peak, peak
        i += 1
    frame = pd.DataFrame(rows, columns=["measure", "area", "start_month", "end_month", "change", "months"])
    con.execute(
        """
        CREATE OR REPLACE TABLE downturn_severity AS
        SELECT * FROM frame
        UNION ALL
        SELECT 'house price fall (' || episode || ')', state, peak_month, trough_month, fall * 100,
               DATEDIFF('month', peak_month, trough_month)
        FROM house_price_peak_to_trough
        ORDER BY 1, 2, 3
        """
    )


def run_checks(con, cut: date, checks: Checks) -> None:
    # Every quarter 2000Q1 to the cut; rates in range; correlations in [-1, 1];
    # every known-at value equals the raw value one publication lag earlier (never used before it was published)
    expected = (cut.year - 2000) * 4 + (cut.month - 1) // 3 + 1
    missing, extra, dup = con.execute(
        f"""WITH want AS (SELECT CAST(range AS DATE) AS q_start FROM range(DATE '2000-01-01', DATE '{cut}' + INTERVAL 1 DAY,
                                                                          INTERVAL 3 MONTH)),
                 have AS (SELECT q_start, COUNT(*) AS n FROM portfolio_rates_quarterly WHERE dimension = 'all' GROUP BY 1)
            SELECT (SELECT COUNT(*) FROM want WHERE q_start NOT IN (SELECT q_start FROM have)),
                   (SELECT COUNT(*) FROM have WHERE q_start NOT IN (SELECT q_start FROM want)),
                   (SELECT COUNT(*) FROM have WHERE n > 1)""").fetchone()
    checks.add("every_quarter_has_one_row", missing == extra == dup == 0,
               f"expected quarters={expected}, missing={missing}, extra={extra}, duplicated={dup}")
    bad, blank = con.execute(
        "SELECT COUNT(*) FILTER (WHERE default_rate NOT BETWEEN 0 AND 1 OR cure_rate NOT BETWEEN 0 AND 1 "
        "OR smm_full NOT BETWEEN 0 AND 1 OR loss_rate NOT BETWEEN -1 AND 1), "
        # a rate may be blank only when its denominator is zero
        "COUNT(*) FILTER (WHERE (default_rate IS NULL AND performing_loans > 0) OR (cure_rate IS NULL AND in_default_loans > 0) "
        "OR (smm_full IS NULL AND performing_balance > 0) OR (loss_rate IS NULL AND opening_balance > 0)) "
        "FROM portfolio_rates_quarterly").fetchone()
    checks.add("rates_in_range", bad == 0 and blank == 0,
               f"rows_outside={bad}, blank_with_a_denominator={blank} (loss rate may be negative when sales beat the balance)")
    # Book defaults per quarter can never exceed the adjusted episodes starting in that quarter (loans opened
    # inside the quarter are the only gap); the share covered is printed
    over, covered = con.execute(
        """SELECT COUNT(*) FILTER (WHERE p.defaults > d.n), SUM(p.defaults) / SUM(d.n)
           FROM portfolio_rates_quarterly p JOIN (
               SELECT CAST(DATE_TRUNC('quarter', default_month) AS DATE) AS q_start, COUNT(*) AS n
               FROM default_episodes WHERE version = 'adjusted' GROUP BY 1) d USING (q_start)
           WHERE p.dimension = 'all'""").fetchone()
    checks.add("quarterly_defaults_within_episode_starts", over == 0,
               f"quarters_above={over}, defaults counted / episodes starting={covered or 0:.1%}")
    bad_r = con.execute("SELECT COUNT(*) FROM economy_correlations WHERE correlation < -1 - 1e-12 OR correlation > 1 + 1e-12"
                        ).fetchone()[0]
    checks.add("correlations_between_minus_1_and_1", bad_r == 0, f"outside={bad_r}")
    lags = dict(con.execute("SELECT series_name, publication_delay_months FROM economy_sources").fetchall())
    early = 0
    for known, raw, series in KNOWN_AT:
        early += con.execute(
            f"""SELECT COUNT(*) FROM economy_monthly k JOIN economy_monthly r
                  ON r.period = k.period - INTERVAL {int(lags[series])} MONTH
                WHERE k.{known} IS DISTINCT FROM r.{raw} AND k.period >= DATE '2000-01-01'"""
        ).fetchone()[0]
    checks.add("economy_never_used_before_publication", early == 0,
               f"known-at values differing from the raw value one publication lag earlier={early} "
               f"(lags: {', '.join(f'{s}={int(lags[s])}' for _, _, s in KNOWN_AT)} months)")


def write_chart(con, path: Path, sample: bool) -> None:
    # Quarterly default rate against unemployment and national house price change (known at the quarter)
    rows = con.execute("SELECT q_start, default_rate, unemployment_pct, national_hpi_change_12m "
                       "FROM portfolio_rates_quarterly WHERE dimension = 'all' ORDER BY 1").fetchall()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar([r[0] for r in rows], [400 * (r[1] or 0) for r in rows], width=70, color="#c53030",
           label="Quarterly default rate x 4 (%, simple annualisation)")
    ax.plot([r[0] for r in rows], [r[2] for r in rows], color="#1a202c", lw=2, label="Unemployment (%)")
    ax.plot([r[0] for r in rows], [100 * (r[3] or 0) for r in rows], color="#2b6cb0", lw=2,
            label="National house prices, change over 12 months (%)")
    ax.axhline(0, color="#4a5568", lw=0.6)
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    top = max(rows, key=lambda r: r[1] or 0)
    ax.set_title(f"Highest quarterly default rate {100 * (top[1] or 0):.2f}% in {top[0].year}Q{(top[0].month - 1) // 3 + 1}, "
                 f"with unemployment at {top[2]:.1f}% and house prices {100 * (top[3] or 0):+.1f}% over 12 months\n"
                 f"Quarterly default rate and the economy known at the time ({'sample' if sample else 'full'} database)",
                 loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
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
            build_quarterly(con, cut)
            build_correlations(con)
            build_downturns(con)
            best = con.execute(
                "SELECT rate, economy_value, economy_lead_months, correlation FROM economy_correlations "
                "WHERE area = 'national' AND rate = 'default_rate' ORDER BY ABS(correlation) DESC LIMIT 3").fetchall()
            ur = con.execute("SELECT start_month, end_month, change FROM downturn_severity "
                             "WHERE measure = 'unemployment rise'").fetchall()
            print(f"Database: {'sample' if args.sample else 'full'}")
            print("Control totals: strongest default-rate links: " +
                  "; ".join(f"{e} leading {l} months r={r:+.2f}" for _, e, l, r in best))
            print("  unemployment rises: " + "; ".join(f"{a} to {b} +{c:.1f} pts" for a, b, c in ur))
            run_checks(con, cut, checks)
            checks.finish()
            record_run(con, "1.26", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for table in ("portfolio_rates_quarterly", "economy_correlations", "downturn_severity"):
            path = output_dir / f"{table}.csv"
            con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
            paths.append(path)
        chart = output_dir / "default_rate_vs_unemployment_and_house_prices.png"
        write_chart(con, chart, args.sample)
        for path in paths + [chart]:
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
