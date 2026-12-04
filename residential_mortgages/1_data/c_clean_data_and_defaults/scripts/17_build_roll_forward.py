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

EXIT_GROUPS = {
    "paid_off": ("01",),
    "credit_exit": ("02", "03", "09", "15"),
    "other_exit": ("06", "16", "96"),
}
MAX_UNEXPLAINED = 1.0  # dollars per month


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.14 portfolio roll-forward")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def tagged_rows_sql(quarter: str) -> str:
    # Each loan-month with the loan's previous and next month, so every move in or out can be named
    # A loan is open at month end when it has a row that month that is not its exit month
    return f"""
        WITH r AS (
            SELECT loan_id, reporting_period AS m, COALESCE(current_upb, 0) AS upb, upb_estimated,
                   is_exit_month AS ex, exit_code, months_behind, months_behind_unknown, modified,
                   payment_deferral,
                   LAG(reporting_period) OVER w AS pm, LAG(is_exit_month) OVER w AS pex,
                   LAG(COALESCE(current_upb, 0)) OVER w AS pupb, LEAD(reporting_period) OVER w AS nm,
                   LAG(months_behind) OVER w AS p_behind, LAG(modified) OVER w AS p_modified,
                   LAG(upb_estimated) OVER w AS p_est
            FROM loan_months_clean
            WHERE acquisition_quarter = '{quarter}'
            WINDOW w AS (PARTITION BY loan_id ORDER BY reporting_period)
        )
        SELECT * EXCLUDE (pex),
               pm = m - INTERVAL 1 MONTH AND NOT pex AS prev_open,
               pm IS NULL AS is_new,
               pm < m - INTERVAL 1 MONTH AS is_return
        FROM r
    """


def quarter_bridge_sql(cut: date) -> str:
    # Moves into and out of the book for one acquisition quarter (staged in t_q), by month
    # Loans that stop or start a gap after month m are counted in month m + 1 with their month-m balance
    # An exit after a gap uses the exit row's balance: the pre-gap balance already left via gap_balance
    exit_cols = []
    for name, codes in EXIT_GROUPS.items():
        in_group = f"ex AND exit_code IN ({', '.join(repr(c) for c in codes)})"
        exit_cols += [
            f"COUNT(*) FILTER (WHERE {in_group}) AS exits_{name}",
            f"COALESCE(SUM(CASE WHEN prev_open THEN pupb ELSE upb END) FILTER (WHERE {in_group}), 0) AS exit_balance_{name}",
        ]
    return f"""
        WITH t AS (SELECT * FROM t_q),
        arrivals AS (
            SELECT m AS month,
                   COUNT(*) FILTER (WHERE NOT ex) AS open_loans,
                   COALESCE(SUM(upb) FILTER (WHERE NOT ex), 0) AS closing_balance,
                   COALESCE(SUM(upb) FILTER (WHERE NOT ex AND upb_estimated), 0) AS closing_balance_estimated,
                   COUNT(*) FILTER (WHERE is_new) AS new_loans,
                   COALESCE(SUM(upb) FILTER (WHERE is_new), 0) AS new_balance,
                   COUNT(*) FILTER (WHERE is_return) AS returning_loans,
                   COALESCE(SUM(upb) FILTER (WHERE is_return), 0) AS returning_balance,
                   {', '.join(exit_cols)},
                   COALESCE(SUM(GREATEST(pupb - upb, 0)) FILTER (WHERE prev_open AND NOT ex), 0) AS repayments,
                   COALESCE(SUM(GREATEST(upb - pupb, 0)) FILTER (WHERE prev_open AND NOT ex), 0) AS capitalisation,
                   -- the same moves restricted to estimated (masked) balances, so they can be read apart
                   COALESCE(SUM(upb) FILTER (WHERE is_new AND upb_estimated), 0) AS new_balance_estimated,
                   COALESCE(SUM(upb) FILTER (WHERE is_return AND upb_estimated), 0) AS returning_balance_estimated,
                   COALESCE(SUM(CASE WHEN prev_open THEN pupb ELSE upb END) FILTER (
                       WHERE ex AND CASE WHEN prev_open THEN p_est ELSE upb_estimated END), 0) AS exit_balance_estimated,
                   COALESCE(SUM(GREATEST(pupb - upb, 0)) FILTER (
                       WHERE prev_open AND NOT ex AND (upb_estimated OR p_est)), 0) AS repayments_estimated,
                   COALESCE(SUM(GREATEST(upb - pupb, 0)) FILTER (
                       WHERE prev_open AND NOT ex AND (upb_estimated OR p_est)), 0) AS capitalisation_estimated
            FROM t GROUP BY 1
        ),
        departures AS (
            SELECT CAST(m + INTERVAL 1 MONTH AS DATE) AS month,
                   COUNT(*) FILTER (WHERE nm IS NULL) AS stopped_loans,
                   COALESCE(SUM(upb) FILTER (WHERE nm IS NULL), 0) AS stopped_balance,
                   COUNT(*) FILTER (WHERE nm > m + INTERVAL 1 MONTH) AS gap_loans,
                   COALESCE(SUM(upb) FILTER (WHERE nm > m + INTERVAL 1 MONTH), 0) AS gap_balance,
                   COALESCE(SUM(upb) FILTER (WHERE upb_estimated), 0) AS stopped_gap_balance_estimated
            FROM t
            WHERE NOT ex AND (nm IS NULL OR nm > m + INTERVAL 1 MONTH) AND m < DATE '{cut}'
            GROUP BY 1
        )
        SELECT * FROM arrivals UNION ALL BY NAME SELECT * FROM departures
    """


def re_aging_sql(quarter: str) -> str:
    # Find months where a loan 2+ months behind shows 0 behind next month without new relief
    # Pass the quarter directly so the staged per-quarter table does not repeat it on every row
    return f"""
        SELECT loan_id, '{quarter}' AS acquisition_quarter, m, p_behind, YEAR(m)
        FROM t_q
        WHERE pm = m - INTERVAL 1 MONTH AND p_behind >= 2 AND months_behind = 0
          AND NOT months_behind_unknown
          AND NOT (modified AND NOT COALESCE(p_modified, FALSE))
          AND payment_deferral = 'none'
    """


def cleanup_staging(con) -> None:
    # Remove temporary and staged tables left by a run or a failed attempt
    # Safe to call in autocommit mode after commit, rollback, or a staging error
    con.execute("DROP TABLE IF EXISTS t_q")
    con.execute("DROP TABLE IF EXISTS stage_bridge_parts")
    con.execute("DROP TABLE IF EXISTS stage_re_aging_events")


def stage_quarters(con, quarters: list[str], cut: date) -> None:
    # Stage the per-quarter window pass, bridge parts, and re-aging events in autocommit mode
    # Drop t_q before each quarter so old copies are freed immediately instead of piling up
    con.execute("DROP TABLE IF EXISTS t_q")
    con.execute("DROP TABLE IF EXISTS stage_bridge_parts")
    con.execute(
        """
        CREATE OR REPLACE TABLE stage_re_aging_events (
            loan_id VARCHAR, acquisition_quarter VARCHAR, reporting_period DATE,
            months_behind_before INTEGER, year INTEGER
        )
        """
    )
    for i, quarter in enumerate(quarters):
        con.execute("DROP TABLE IF EXISTS t_q")
        con.execute(f"CREATE TEMP TABLE t_q AS {tagged_rows_sql(quarter)}")
        if i == 0:
            con.execute("CREATE TEMP TABLE stage_bridge_parts AS " + quarter_bridge_sql(cut) + " LIMIT 0")
        con.execute("INSERT INTO stage_bridge_parts BY NAME " + quarter_bridge_sql(cut))
        con.execute("INSERT INTO stage_re_aging_events " + re_aging_sql(quarter))
    con.execute("DROP TABLE IF EXISTS t_q")


def build_final_tables(con, cut: date) -> None:
    # Promote staged re-aging events and aggregate staged bridge parts into the final tables
    # Run inside the transaction so final tables appear only when every check passes
    con.execute(
        """
        CREATE OR REPLACE TABLE re_aging_events (
            loan_id VARCHAR, acquisition_quarter VARCHAR, reporting_period DATE,
            months_behind_before INTEGER, year INTEGER
        )
        """
    )
    con.execute("INSERT INTO re_aging_events SELECT * FROM stage_re_aging_events")
    # Months with only arrivals or only departures leave the other side's columns NULL; count them as 0
    sums = ", ".join(
        f"COALESCE(SUM({c}), 0) AS {c}"
        for c in [r[0] for r in con.execute("DESCRIBE stage_bridge_parts").fetchall()]
        if c != "month"
    )
    exits = " + ".join(f"exits_{n}" for n in EXIT_GROUPS)
    exit_bal = " + ".join(f"exit_balance_{n}" for n in EXIT_GROUPS)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE portfolio_roll_forward AS
        WITH months AS (
            SELECT CAST(range AS DATE) AS month
            FROM range((SELECT MIN(month) FROM stage_bridge_parts), DATE '{cut}' + INTERVAL 1 MONTH, INTERVAL 1 MONTH)
        ),
        s AS (SELECT month, {sums} FROM stage_bridge_parts GROUP BY 1),
        b AS (
            SELECT m.month, s.* EXCLUDE (month),
                   COALESCE(LAG(s.open_loans) OVER (ORDER BY m.month), 0) AS opening_loans,
                   COALESCE(LAG(s.closing_balance) OVER (ORDER BY m.month), 0) AS opening_balance
            FROM months m LEFT JOIN s USING (month)
        )
        SELECT month, opening_loans, new_loans, returning_loans, {', '.join(f'exits_{n}' for n in EXIT_GROUPS)},
               stopped_loans, gap_loans, open_loans,
               opening_loans + new_loans + returning_loans - ({exits}) - stopped_loans - gap_loans - open_loans
                   AS count_difference,
               opening_balance, new_balance, returning_balance,
               {', '.join(f'exit_balance_{n}' for n in EXIT_GROUPS)},
               stopped_balance, gap_balance, repayments, capitalisation, closing_balance, closing_balance_estimated,
               new_balance_estimated, returning_balance_estimated, exit_balance_estimated,
               stopped_gap_balance_estimated, repayments_estimated, capitalisation_estimated,
               closing_balance - (opening_balance + new_balance + returning_balance - ({exit_bal})
                                  - stopped_balance - gap_balance - repayments + capitalisation) AS unexplained_balance
        FROM b
        ORDER BY month
        """
    )


def run_checks(con, checks: Checks, quarters: list[str]) -> None:
    # Count bridge ties exactly every month; unexplained balance under $1 every month; re-aging recorded
    # The closing position is also tied to a direct count of loan_months_clean
    exits = " + ".join(f"exits_{n}" for n in EXIT_GROUPS)
    exit_bal = " + ".join(f"exit_balance_{n}" for n in EXIT_GROUPS)
    # Recompute both bridges from the component columns (not the stored difference columns)
    months, bad_counts = con.execute(
        f"""
        WITH p AS (
            SELECT *, COALESCE(LAG(open_loans) OVER (ORDER BY month), 0) AS last_month_open
            FROM portfolio_roll_forward
        )
        SELECT COUNT(*), COUNT(*) FILTER (
            WHERE opening_loans + new_loans + returning_loans - ({exits}) - stopped_loans - gap_loans <> open_loans
               OR opening_loans <> last_month_open
        ) FROM p
        """
    ).fetchone()
    direct_bad = con.execute(
        """
        SELECT COUNT(*) FROM portfolio_roll_forward p
        LEFT JOIN (SELECT reporting_period, COUNT(*) AS n, SUM(COALESCE(current_upb, 0)) AS bal
                   FROM loan_months_clean WHERE NOT is_exit_month GROUP BY 1) d ON d.reporting_period = p.month
        WHERE p.open_loans <> COALESCE(d.n, 0) OR p.closing_balance <> COALESCE(d.bal, 0)
        """
    ).fetchone()[0]
    checks.add(
        "count_bridge_ties_every_month",
        months > 0 and bad_counts == 0 and direct_bad == 0,
        f"months={months}, months_not_tying={bad_counts}, months_differing_from_direct_count={direct_bad}",
    )
    worst, worst_month = con.execute(
        f"""
        WITH u AS (
            SELECT month, closing_balance - (opening_balance + new_balance + returning_balance - ({exit_bal})
                   - stopped_balance - gap_balance - repayments + capitalisation) AS unexplained
            FROM portfolio_roll_forward
        )
        SELECT MAX(ABS(unexplained)), arg_max(month, ABS(unexplained)) FROM u
        """
    ).fetchone()
    checks.add(
        "balance_bridge_unexplained_under_1_dollar",
        float(worst) < MAX_UNEXPLAINED,
        f"largest_unexplained=${float(worst):,.2f} in {worst_month}",
    )
    # Re-aging recomputed by a different path: join each 0-behind month to the loan's row one month
    # earlier per acquisition quarter (same join, no window), then sum the discrepancies
    total = con.execute("SELECT COUNT(*) FROM re_aging_events").fetchone()[0]
    checked_total = 0
    missing = 0
    extra = 0
    for quarter in quarters:
        c_q, m_q, e_q = con.execute(
            f"""
            WITH indep AS (
                SELECT c.loan_id, c.reporting_period
                FROM (SELECT loan_id, reporting_period, modified FROM loan_months_clean
                      WHERE acquisition_quarter = '{quarter}'
                        AND months_behind = 0 AND NOT months_behind_unknown AND payment_deferral = 'none') c
                JOIN (SELECT loan_id, CAST(reporting_period + INTERVAL 1 MONTH AS DATE) AS next_rp, modified
                      FROM loan_months_clean
                      WHERE acquisition_quarter = '{quarter}' AND months_behind >= 2) p
                  ON c.loan_id = p.loan_id AND c.reporting_period = p.next_rp
                WHERE NOT (c.modified AND NOT COALESCE(p.modified, FALSE))
            )
            SELECT COUNT(*) FILTER (WHERE e.loan_id IS NOT NULL),
                   COUNT(*) FILTER (WHERE e.loan_id IS NULL),
                   COUNT(*) FILTER (WHERE i.loan_id IS NULL)
            FROM indep i FULL OUTER JOIN (
                SELECT loan_id, reporting_period FROM re_aging_events
                WHERE acquisition_quarter = '{quarter}'
            ) e
              ON i.loan_id = e.loan_id AND i.reporting_period = e.reporting_period
            """
        ).fetchone()
        checked_total += c_q
        missing += m_q
        extra += e_q
    if checked_total != total:
        extra += total - checked_total
    by_year = con.execute("SELECT year, COUNT(*) FROM re_aging_events GROUP BY 1 ORDER BY 1").fetchall()
    checks.add(
        "re_aging_events_match_independent_join",
        missing == 0 and extra == 0,
        f"events={total:,}, missing={missing}, extra={extra}"
        + (", by year: " + ", ".join(f"{y}={n}" for y, n in by_year) if by_year else ""),
    )


def write_chart(con, path: Path, sample: bool) -> None:
    # Yearly flows (not a cumulative waterfall): money in above zero, money out below zero, closing balance as a line
    # Estimated (masked) balances are hatched over the inflow bars and drawn as their own closing line
    rows = con.execute(
        f"""
        SELECT YEAR(month) AS y, SUM(new_balance + returning_balance), SUM(capitalisation), SUM(repayments),
               SUM(exit_balance_paid_off), SUM(exit_balance_credit_exit), SUM(exit_balance_other_exit),
               SUM(stopped_balance + gap_balance), arg_max(closing_balance, month),
               SUM(new_balance_estimated + returning_balance_estimated), arg_max(closing_balance_estimated, month)
        FROM portfolio_roll_forward GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    scale, unit = (1e6, "$ million") if sample else (1e9, "$ billion")
    years = [r[0] for r in rows]
    ins = [("New and returning loans", 1, "#2b6cb0"), ("Capitalised (e.g. modification)", 2, "#90cdf4")]
    outs = [("Scheduled and early repayment", 3, "#68a063"), ("Paid off", 4, "#b5d99c"),
            ("Credit exits", 5, "#c53030"), ("Other exits", 6, "#ed8936"), ("Stopped reporting or gap", 7, "#a0aec0")]
    fig, ax = plt.subplots(figsize=(13, 6))
    bottom = [0.0] * len(rows)
    for label, i, colour in ins:
        vals = [float(r[i]) / scale for r in rows]
        ax.bar(years, vals, bottom=bottom, color=colour, label=label)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.bar(years, [float(r[9]) / scale for r in rows], fill=False, hatch="///", edgecolor="#1a365d", lw=0,
           label="of which estimated (masked) balance")
    bottom = [0.0] * len(rows)
    for label, i, colour in outs:
        vals = [-float(r[i]) / scale for r in rows]
        ax.bar(years, vals, bottom=bottom, color=colour, label=label)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.plot(years, [float(r[8]) / scale for r in rows], color="#1a202c", marker="o", lw=2, label="Closing balance")
    ax.plot(years, [float(r[10]) / scale for r in rows], color="#1a202c", ls="--", lw=1.2,
            label="Closing balance estimated (masked)")
    out_totals = {label: sum(float(r[i]) for r in rows) for label, i, _ in outs}
    biggest_out = max(out_totals, key=out_totals.get)
    ax.set_ylim(min(bottom) * 1.1, None)  # room below the deepest outflow bar
    ax.axhline(0, color="#4a5568", lw=0.8)
    ax.set_ylabel(unit)
    ax.set_title(
        f"Yearly balance flows {years[0]}-{years[-1]}: largest outflow is {biggest_out.lower()} "
        f"(${out_totals[biggest_out] / scale:,.0f} {unit.split()[1]})\n"
        f"Portfolio roll-forward, yearly inflows and outflows ({'sample' if sample else 'full'} database)",
        loc="left", fontsize=12,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=4, fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    # Stage per-quarter work in autocommit mode, then promote and check inside one transaction
    # A failed check rolls back final tables, and cleanup drops staged tables on exit either way
    args = parse_args()
    checks = Checks()
    cut = date.fromisoformat(settings()["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        quarters = [r[0] for r in con.execute(
            "SELECT DISTINCT acquisition_quarter FROM loans ORDER BY 1").fetchall()]
        stage_quarters(con, quarters, cut)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_final_tables(con, cut)
            last = con.execute(
                "SELECT month, open_loans, closing_balance FROM portfolio_roll_forward ORDER BY month DESC LIMIT 1"
            ).fetchone()
            totals = con.execute(
                "SELECT SUM(new_loans), SUM(exits_paid_off), SUM(exits_credit_exit), SUM(exits_other_exit), "
                "SUM(stopped_loans), SUM(gap_loans) FROM portfolio_roll_forward"
            ).fetchone()
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(
                f"Control totals: quarters={len(quarters)}, new={totals[0]:,}, paid_off={totals[1]:,}, "
                f"credit_exits={totals[2]:,}, other_exits={totals[3]:,}, stopped={totals[4]:,}, "
                f"gaps={totals[5]:,}, open at {last[0]}={last[1]:,} (${float(last[2]):,.0f})"
            )
            run_checks(con, checks, quarters)
            checks.finish()
            record_run(con, "1.14", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        cleanup_staging(con)
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "portfolio_roll_forward.csv"
        con.execute(f"COPY (SELECT * FROM portfolio_roll_forward ORDER BY month) TO '{csv_path}' (HEADER)")
        png_path = output_dir / "balance_waterfall_by_year.png"
        write_chart(con, png_path, args.sample)
        print(f"Wrote {csv_path.relative_to(REPO_ROOT)}")
        print(f"Wrote {png_path.relative_to(REPO_ROOT)}")
    finally:
        try:
            cleanup_staging(con)
        finally:
            con.close()


if __name__ == "__main__":
    main()
