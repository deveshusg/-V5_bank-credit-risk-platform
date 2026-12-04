import argparse
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from residential_mortgages.shared import Checks, check_matches_recompute, connect, record_run

LATE_MONTHS = 6  # acquired more than 6 months after origination = late-acquired (seasoned)
CURVE_MONTHS = 120
REPORT_MONTH = 60


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.30 survivorship")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def build_tables(con) -> None:
    # Per loan, in months on book: first month seen, and end = first default (adjusted) for defaulters, else the
    # last month seen; curves: naive = every loan counted from month 0 (a biased benchmark, not an observed curve);
    # adjusted = a loan counts only from its first month seen
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE surv AS
        SELECT l.loan_id, YEAR(l.origination_month) AS vintage, h.acquisition_year, h.seasoning_months,
               DATEDIFF('month', l.origination_month, h.first_month) AS first_mob,
               DATEDIFF('month', l.origination_month, COALESCE(d.default_month, h.last_month)) AS end_mob,
               d.default_month IS NOT NULL AS defaulted, l.credit_score, l.orig_ltv
        FROM loans_clean l JOIN loan_history_flags h USING (loan_id)
        LEFT JOIN (SELECT loan_id, MIN(default_month) AS default_month FROM default_episodes
                   WHERE version = 'adjusted' GROUP BY 1) d USING (loan_id)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE left_truncation AS
        SELECT acquisition_year, COUNT(*) AS loans,
               COUNT(*) FILTER (WHERE seasoning_months > {LATE_MONTHS}) AS late_acquired_loans,
               SUM(seasoning_months) AS unseen_months, AVG(seasoning_months) AS avg_unseen_months,
               MAX(seasoning_months) AS max_unseen_months,
               COUNT(*) FILTER (WHERE vintage < 2000) AS originated_before_panel_start
        FROM surv GROUP BY 1 ORDER BY 1
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE survivorship_effect AS
        -- Counts by vintage and month first (entries at the first month seen, exits at the end month), then risk sets
        -- as running totals: no loan-by-month grid, which would be ~7 billion rows on the full data
        WITH grid AS (SELECT vintage, m FROM (SELECT DISTINCT vintage FROM surv), range(-1, {CURVE_MONTHS + 2}) t(m)),  -- vintages first
        ev AS (
            SELECT vintage, LEAST(GREATEST(end_mob, -1), {CURVE_MONTHS + 1}) AS m, COUNT(*) AS exits_all,
                   COUNT(*) FILTER (WHERE first_mob <= end_mob) AS exits_seen,
                   COUNT(*) FILTER (WHERE defaulted) AS defaults
            FROM surv GROUP BY 1, 2
        ),
        en AS (
            SELECT vintage, LEAST(GREATEST(first_mob, 0), {CURVE_MONTHS + 1}) AS m, COUNT(*) AS entries
            FROM surv WHERE first_mob <= end_mob GROUP BY 1, 2
        ),
        tot AS (SELECT vintage, COUNT(*) AS loans FROM surv GROUP BY 1),
        r AS (
            SELECT g.vintage, g.m, COALESCE(ev.defaults, 0) AS defaults,
                   t.loans - COALESCE(SUM(ev.exits_all) OVER p, 0) AS at_risk_naive,
                   SUM(COALESCE(en.entries, 0)) OVER c - COALESCE(SUM(ev.exits_seen) OVER p, 0) AS at_risk_adjusted
            FROM grid g JOIN tot t USING (vintage) LEFT JOIN ev USING (vintage, m) LEFT JOIN en USING (vintage, m)
            WINDOW c AS (PARTITION BY g.vintage ORDER BY g.m),
                   p AS (PARTITION BY g.vintage ORDER BY g.m ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ),
        c AS (SELECT * FROM r WHERE m BETWEEN 0 AND {CURVE_MONTHS})
        SELECT vintage, m AS months_on_book, at_risk_naive, at_risk_adjusted, defaults,
               1 - EXP(SUM(LN(GREATEST(1 - COALESCE(defaults / NULLIF(at_risk_naive, 0), 0), 1e-12))) OVER w)
                   AS cumulative_default_naive,
               1 - EXP(SUM(LN(GREATEST(1 - COALESCE(defaults / NULLIF(at_risk_adjusted, 0), 0), 1e-12))) OVER w)
                   AS cumulative_default_adjusted,
               at_risk_adjusted > 0 AS observed
        FROM c WINDOW w AS (PARTITION BY vintage ORDER BY m) ORDER BY 1, 2
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE late_acquired_profile AS
        SELECT CASE WHEN seasoning_months > {LATE_MONTHS} THEN 'late-acquired (over {LATE_MONTHS} months)'
                    ELSE 'normal' END AS loan_group,
               COUNT(*) AS loans, AVG(credit_score) AS avg_credit_score, AVG(orig_ltv) AS avg_orig_ltv,
               AVG(defaulted::INT) AS share_defaulted
        FROM surv GROUP BY 1 ORDER BY 1
        """
    )


def run_checks(con, checks: Checks) -> None:
    # Risk sets at months 0, 12, 60 and 120 recounted directly from the loans in one pass (the adjusted set never
    # counts months before a loan was first seen); a difference at each vintage's last observed month up to 60
    recount = " UNION ALL ".join(
        f"""SELECT vintage, {m} AS months_on_book, COUNT(*) FILTER (WHERE end_mob >= {m}),
                   COUNT(*) FILTER (WHERE first_mob <= {m} AND end_mob >= {m}) FROM surv GROUP BY 1"""
        for m in (0, 12, REPORT_MONTH, CURVE_MONTHS))
    check_matches_recompute(
        con, checks, "risk_sets_match_direct_recount",
        "SELECT vintage, months_on_book, at_risk_naive, at_risk_adjusted FROM survivorship_effect "
        f"WHERE months_on_book IN (0, 12, {REPORT_MONTH}, {CURVE_MONTHS})", recount)
    vintages, with_diff, unobserved = con.execute(
        f"""SELECT (SELECT COUNT(DISTINCT vintage) FROM surv), COUNT(*), COUNT(*) FILTER (WHERE last_seen < {REPORT_MONTH})
            FROM (SELECT vintage, MAX(months_on_book) AS last_seen FROM survivorship_effect
                  WHERE observed AND months_on_book <= {REPORT_MONTH}
                    AND cumulative_default_adjusted IS NOT NULL AND cumulative_default_naive IS NOT NULL GROUP BY 1)"""
    ).fetchone()
    # Vintages not observed to month 60 are flagged observed = false there; their comparison is at the last month seen
    checks.add("difference_for_every_vintage", vintages == with_diff,
               f"vintages={vintages}, with an observed difference={with_diff}, of which before month {REPORT_MONTH}={unobserved}")
    groups, loans = con.execute("SELECT (SELECT SUM(loans) FROM late_acquired_profile), (SELECT COUNT(*) FROM loans_clean)"
                                ).fetchone()
    checks.add("groups_add_to_all_loans", groups == loans, f"groups={groups:,}, loans={loans:,}")


def write_chart(con, path: Path, sample: bool) -> None:
    rows = con.execute(f"SELECT vintage, cumulative_default_naive, cumulative_default_adjusted FROM survivorship_effect "
                       f"WHERE months_on_book = {REPORT_MONTH} AND at_risk_adjusted > 0 ORDER BY 1").fetchall()
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = [r[0] for r in rows]
    ax.bar([v - 0.2 for v in x], [100 * r[1] for r in rows], width=0.4, color="#a0aec0",
           label="Naive (counted from month 0; biased benchmark)")
    ax.bar([v + 0.2 for v in x], [100 * r[2] for r in rows], width=0.4, color="#2b6cb0",
           label="Adjusted (counted from the first month seen)")
    ax.set_ylabel(f"Cumulative default by month {REPORT_MONTH} (%)")
    ax.legend(frameon=False)
    gap = max(rows, key=lambda r: abs(r[1] - r[2])) if rows else (None, 0, 0)
    ax.set_title(f"Largest naive-vs-adjusted gap at month {REPORT_MONTH}: {100 * abs(gap[1] - gap[2]):.2f} points "
                 f"(vintage {gap[0]}; {len(rows)} vintages observed to month {REPORT_MONTH})\n"
                 f"Default by month {REPORT_MONTH} on book, naive vs adjusted for late entry "
                 f"({'sample' if sample else 'full'} database)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    # Build the three tables and check them inside one transaction; CSVs and chart after commit
    # A failed check rolls back so the earlier tables stay in place
    args = parse_args()
    checks = Checks()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_tables(con)
            late = con.execute("SELECT SUM(late_acquired_loans), SUM(originated_before_panel_start), MAX(max_unseen_months) "
                               "FROM left_truncation").fetchone()
            diff = con.execute(f"SELECT MAX(ABS(cumulative_default_naive - cumulative_default_adjusted)), "
                               f"arg_max(vintage, ABS(cumulative_default_naive - cumulative_default_adjusted)) "
                               f"FROM survivorship_effect WHERE months_on_book = {REPORT_MONTH} "
                               f"AND at_risk_adjusted > 0").fetchone()
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Control totals: late-acquired loans={late[0]:,}, originated before 2000={late[1]:,}, longest unseen "
                  f"early life={late[2]} months; largest naive-vs-adjusted gap at month {REPORT_MONTH}={diff[0]:.3%} "
                  f"(vintage {diff[1]})")
            run_checks(con, checks)
            checks.finish()
            record_run(con, "1.30", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for table in ("left_truncation", "survivorship_effect", "late_acquired_profile"):
            path = output_dir / f"{table}.csv"
            con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
            paths.append(path)
        chart = output_dir / "survivorship_effect.png"
        write_chart(con, chart, args.sample)
        for path in paths + [chart]:
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
