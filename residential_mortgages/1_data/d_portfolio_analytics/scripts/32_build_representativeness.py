import argparse
import math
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

NUMERIC = ["credit_score", "orig_ltv", "dti", "note_rate", "orig_upb", "current_ltv_indexed", "months_on_book"]
CATEGORICAL = ["occupancy", "loan_purpose", "property_state"]
FLOOR = 0.0001
THIN = 0.01  # a band with under 1% of development rows has little history behind it


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.29 representativeness")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


DEVELOPMENT = "MONTH(b.snapshot_month) = 12 AND b.outcome_12m IN ('default', 'no_default')"


def today_month(con, cut: date):
    # Today's book = the last snapshot at or before the cut with performing loans (None if there is none)
    return con.execute(
        f"SELECT MAX(snapshot_month) FROM book_snapshots WHERE snapshot_month <= DATE '{cut}' "
        "AND default_status_adjusted = 'performing'"
    ).fetchone()[0]


def build_bands(con, today) -> None:
    # Development rows (December, performing, full outcome) and today's book (performing at the last snapshot),
    # banded on development deciles (all 10 bands kept, even when two cuts are equal) plus a blank band
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE rep_rows AS
        WITH r AS (
            SELECT {DEVELOPMENT} AS is_dev, b.snapshot_month = DATE '{today}' AS is_today,
                   l.credit_score::DOUBLE AS credit_score, l.orig_ltv::DOUBLE AS orig_ltv, l.dti::DOUBLE AS dti,
                   b.note_rate::DOUBLE AS note_rate, l.orig_upb::DOUBLE AS orig_upb, b.current_ltv_indexed,
                   b.months_on_book::DOUBLE AS months_on_book, b.occupancy, b.loan_purpose, b.property_state
            FROM book_snapshots b JOIN loans_clean l USING (loan_id)
            WHERE b.default_status_adjusted = 'performing' AND ({DEVELOPMENT} OR b.snapshot_month = DATE '{today}')
        )
        -- a row can be in both parts (a December with a full outcome that is also the last snapshot)
        SELECT 'development' AS sample_part, * EXCLUDE (is_dev, is_today) FROM r WHERE is_dev
        UNION ALL SELECT 'today', * EXCLUDE (is_dev, is_today) FROM r WHERE is_today
        """
    )
    parts = []
    for f in NUMERIC:
        parts.append(f"""
            SELECT '{f}' AS driver, sample_part,
                   CASE WHEN {f} IS NULL THEN 11 ELSE 1 + LEN(LIST_FILTER(c.cuts, lambda x: x < {f})) END AS band_order,
                   c.cuts
            FROM rep_rows, (SELECT QUANTILE_CONT({f}, [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]) AS cuts
                            FROM rep_rows WHERE sample_part = 'development' AND {f} IS NOT NULL) c""")
    for f in CATEGORICAL:
        parts.append(f"SELECT '{f}', sample_part, DENSE_RANK() OVER (ORDER BY COALESCE({f}, 'blank'))::INT, "
                     f"[COALESCE({f}, 'blank')] FROM rep_rows")
    con.execute(f"CREATE OR REPLACE TEMP TABLE rep_banded AS {' UNION ALL '.join(parts)}")
    con.execute(
        """
        CREATE OR REPLACE TABLE monitoring_baselines AS
        WITH bands AS (  -- every band of every driver, so empty bands are kept, never dropped
            SELECT DISTINCT driver, band_order FROM rep_banded
            UNION SELECT DISTINCT driver, unnest(range(1, 12))::INT FROM rep_banded
            WHERE driver IN ('credit_score', 'orig_ltv', 'dti', 'note_rate', 'orig_upb', 'current_ltv_indexed',
                             'months_on_book')
        ),
        labels AS (
            SELECT driver, band_order, ANY_VALUE(cuts) AS cuts FROM rep_banded GROUP BY 1, 2
        ),
        dev AS (SELECT driver, band_order, COUNT(*) AS n FROM rep_banded WHERE sample_part = 'development' GROUP BY 1, 2)
        SELECT b.driver, b.band_order,
               CASE WHEN b.band_order = 11 AND b.driver IN ('credit_score', 'orig_ltv', 'dti', 'note_rate', 'orig_upb',
                                                             'current_ltv_indexed', 'months_on_book') THEN 'blank'
                    WHEN len(l.cuts) = 9 THEN COALESCE(CAST(l.cuts[b.band_order - 1] AS VARCHAR), 'lowest') || ' to '
                                              || COALESCE(CAST(l.cuts[b.band_order] AS VARCHAR), 'highest')
                    ELSE CAST(l.cuts[1] AS VARCHAR) END AS band,
               COALESCE(d.n, 0) AS development_rows,
               COALESCE(d.n, 0) / SUM(COALESCE(d.n, 0)) OVER (PARTITION BY b.driver) AS development_share
        FROM bands b LEFT JOIN labels l USING (driver, band_order) LEFT JOIN dev d USING (driver, band_order)
        ORDER BY 1, 2
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE today_vs_history AS
        WITH t AS (SELECT driver, band_order, COUNT(*) AS n FROM rep_banded WHERE sample_part = 'today' GROUP BY 1, 2),
        s AS (
            SELECT m.*, COALESCE(t.n, 0) AS today_rows,
                   COALESCE(t.n, 0) / SUM(COALESCE(t.n, 0)) OVER (PARTITION BY m.driver) AS today_share
            FROM monitoring_baselines m LEFT JOIN t USING (driver, band_order)
        )
        SELECT *, DATE '{today}' AS today_snapshot, (GREATEST(today_share, {FLOOR}) - GREATEST(development_share, {FLOOR}))
                  * LN(GREATEST(today_share, {FLOOR}) / GREATEST(development_share, {FLOOR})) AS psi_contribution,
               development_share < {THIN} AND today_rows > 0 AS little_history,
               SUM((GREATEST(today_share, {FLOOR}) - GREATEST(development_share, {FLOOR}))
                   * LN(GREATEST(today_share, {FLOOR}) / GREATEST(development_share, {FLOOR})))
                   OVER (PARTITION BY driver) AS driver_psi
        FROM s ORDER BY driver, band_order
        """
    )


def build_limits_and_changes(con) -> None:
    # Descriptive inputs for a later margin of conservatism (none is derived here): category A data limits and
    # category B lending changes, each sized in loans, rows and balance, or with the reason a size is unavailable
    # One pass over the loan-month table for every monthly limit (only the few blank DTI / score loans are joined)
    con.execute(
        """
        -- per loan first, then totals: a grouped aggregate spills to disk, three COUNT(DISTINCT loan_id) over the
        -- whole history would hold ~57 million keys each in memory on the full data
        CREATE OR REPLACE TEMP TABLE lm AS
        WITH per_loan AS (
            SELECT m.loan_id,
                   COUNT(*) FILTER (WHERE months_behind_unknown) AS unk_rows,
                   SUM(COALESCE(current_upb, 0)) FILTER (WHERE months_behind_unknown)::DOUBLE AS unk_bal,
                   COUNT(*) FILTER (WHERE upb_estimated) AS est_rows,
                   SUM(current_upb) FILTER (WHERE upb_estimated)::DOUBLE AS est_bal,
                   COUNT(*) FILTER (WHERE reporting_period < DATE '2020-01-01') AS early_rows,
                   SUM(COALESCE(current_upb, 0)) FILTER (WHERE reporting_period < DATE '2020-01-01')::DOUBLE AS early_bal,
                   COUNT(*) FILTER (WHERE k.no_dti) AS no_dti_rows, COUNT(*) FILTER (WHERE k.no_score) AS no_score_rows
            FROM loan_months_clean m
            LEFT JOIN (SELECT loan_id, dti IS NULL AS no_dti, credit_score IS NULL AS no_score FROM loans_clean
                       WHERE dti IS NULL OR credit_score IS NULL) k USING (loan_id)
            GROUP BY 1
        )
        SELECT COUNT(*) FILTER (WHERE unk_rows > 0) AS unk_loans, SUM(unk_rows) AS unk_rows, SUM(unk_bal) AS unk_bal,
               COUNT(*) FILTER (WHERE est_rows > 0) AS est_loans, SUM(est_rows) AS est_rows, SUM(est_bal) AS est_bal,
               COUNT(*) FILTER (WHERE early_rows > 0) AS early_loans, SUM(early_rows) AS early_rows,
               SUM(early_bal) AS early_bal, SUM(no_dti_rows) AS no_dti_rows, SUM(no_score_rows) AS no_score_rows
        FROM per_loan
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE data_limits AS
        SELECT 'A' AS category, 'unknown arrears months' AS data_limit, unk_loans AS loans, unk_rows AS rows,
               unk_bal AS balance, 'loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0)' AS note
        FROM lm
        UNION ALL
        SELECT 'A', 'masked early balances (estimated)', est_loans, est_rows, est_bal,
               'loan-months; balance estimated from the repayment schedule (step 1.13)' FROM lm
        UNION ALL
        SELECT 'A', 'blank DTI', COUNT(*), ANY_VALUE(lm.no_dti_rows), SUM(orig_upb)::DOUBLE,
               'rows = loan-months of these loans; balance = original balance; kept as its own band'
        FROM loans_clean, lm WHERE dti IS NULL
        UNION ALL
        SELECT 'A', 'blank credit score', COUNT(*), ANY_VALUE(lm.no_score_rows), SUM(orig_upb)::DOUBLE,
               'rows = loan-months of these loans; balance = original balance; kept as its own band'
        FROM loans_clean, lm WHERE credit_score IS NULL
        UNION ALL
        SELECT 'A', 'restated origination fields (largest: ' || arg_max(field, loans_restated) || ')',
               MAX(loans_restated), SUM(loans_restated), NULL,
               'full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, '
               || 'not which loans; loans holds the corrected value'
        FROM field_leakage WHERE loans_restated > 0
        UNION ALL
        SELECT 'A', 'assistance plan and deferral fields start late', early_loans, early_rows, early_bal,
               'loan-months before 2020 where the fields did not exist yet' FROM lm
        UNION ALL
        SELECT 'A', 'estimated unpaid interest on credit exits', COUNT(DISTINCT loan_id), COUNT(*),
               SUM(balance_at_default)::DOUBLE,
               'rows = credit exits; balance = balance at default; estimate (balance x rate / 12 x months since '
               || 'last paid) totals ' || ROUND(SUM(unpaid_interest_estimate))::BIGINT
        FROM credit_exit_losses
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE lending_changes AS
        SELECT 'B' AS category, '2008-2009 tightening' AS change, '2009-01' AS start_month, '2010-12' AS end_month,
               COUNT(*) FILTER (WHERE origination_year BETWEEN 2009 AND 2010) AS loans,
               SUM(orig_upb) FILTER (WHERE origination_year BETWEEN 2009 AND 2010)::DOUBLE AS balance,
               'loans originated 2009-10; average credit score '
               || ROUND(AVG(credit_score) FILTER (WHERE origination_year BETWEEN 2006 AND 2007))
               || ' (2006-07) to ' || ROUND(AVG(credit_score) FILTER (WHERE origination_year BETWEEN 2009 AND 2010))
               || ' (2009-10), average LTV ' || ROUND(AVG(orig_ltv) FILTER (WHERE origination_year BETWEEN 2006 AND 2007))
               || ' to ' || ROUND(AVG(orig_ltv) FILTER (WHERE origination_year BETWEEN 2009 AND 2010)) AS size_note
        FROM loans_clean
        UNION ALL
        SELECT 'B', 'high-balance loans', STRFTIME(MIN(origination_month), '%Y-%m'), STRFTIME(MAX(origination_month), '%Y-%m'),
               COUNT(*), COALESCE(SUM(orig_upb), 0)::DOUBLE, 'loans above the standard conforming limit; origination dates'
        FROM loans_clean WHERE high_balance_loan = 'Y'
        UNION ALL
        SELECT 'B', 'high-LTV refinance programme', STRFTIME(MIN(origination_month), '%Y-%m'),
               STRFTIME(MAX(origination_month), '%Y-%m'), COUNT(*), COALESCE(SUM(orig_upb), 0)::DOUBLE,
               CASE WHEN COUNT(*) = 0 THEN 'hltv_refi_option = Y: none in this database, so no dates'
                    ELSE 'hltv_refi_option = Y; origination dates' END
        FROM loans_clean WHERE hltv_refi_option = 'Y'
        UNION ALL
        SELECT 'B', 'servicer transfers', STRFTIME(MIN(h.first_month), '%Y-%m'), STRFTIME(MAX(h.last_month), '%Y-%m'),
               COUNT(*), SUM(l.orig_upb)::DOUBLE,
               SUM(h.servicer_changes) || ' changes of servicer in all; dates = span of the affected loans'' history '
               || '(the month of each transfer is not kept); balance = original balance'
        FROM loan_history_flags h JOIN loans_clean l USING (loan_id) WHERE h.servicer_changes > 0
        UNION ALL
        SELECT 'B', 'COVID relief', STRFTIME(MIN(first_month), '%Y-%m'), STRFTIME(MAX(last_month), '%Y-%m'),
               COUNT(*), SUM(first_balance)::DOUBLE,
               'loans in a forbearance plan or COVID payment deferral, Mar 2020 - Dec 2022; balance at the first such month'
        FROM (SELECT loan_id, MIN(reporting_period) AS first_month, MAX(reporting_period) AS last_month,
                     arg_min(current_upb, reporting_period) AS first_balance
              FROM loan_months_clean WHERE reporting_period BETWEEN DATE '2020-03-01' AND DATE '2022-12-01'
                AND (forbearance_plan = 'forbearance' OR payment_deferral = 'COVID payment deferral') GROUP BY 1)
        """
    )


def run_checks(con, checks: Checks) -> None:
    # PSI never negative and on every band (11 for numeric drivers); every limit sized; baselines sum to 1
    bad, short = con.execute(
        f"""SELECT (SELECT COUNT(*) FROM today_vs_history WHERE psi_contribution < 0),
                   (SELECT COUNT(*) FROM (SELECT driver, COUNT(*) AS n FROM today_vs_history
                    WHERE driver IN ({', '.join(f"'{f}'" for f in NUMERIC)}) GROUP BY 1) WHERE n <> 11)"""
    ).fetchone()
    checks.add("psi_on_all_bands_and_not_negative", bad == 0 and short == 0,
               f"negative_contributions={bad}, numeric_drivers_without_11_bands={short}")
    # A size is loans, rows and balance; a missing balance must say why ('no balance'); a change with loans has dates
    unsized = con.execute("SELECT COUNT(*) FROM data_limits WHERE loans IS NULL OR rows IS NULL "
                          "OR (balance IS NULL AND note NOT LIKE '%no balance%')").fetchone()[0]
    changes = con.execute("SELECT COUNT(*) FROM lending_changes WHERE loans IS NULL OR balance IS NULL "
                          "OR (loans > 0 AND (start_month IS NULL OR end_month IS NULL))").fetchone()[0]
    checks.add("every_limit_has_a_size", unsized == 0 and changes == 0, f"data_limits_unsized={unsized}, changes_unsized={changes}")
    worst = con.execute("SELECT MAX(ABS(s - 1)) FROM (SELECT SUM(development_share) AS s FROM monitoring_baselines "
                        "GROUP BY driver)").fetchone()[0]
    checks.add("baseline_shares_sum_to_1", worst <= 1e-9, f"largest_difference={worst:.1e}")
    # Both populations present, and every driver has a finite PSI with today's shares summing to 1
    dev, today, bad_psi = con.execute(
        """SELECT (SELECT COUNT(*) FROM rep_rows WHERE sample_part = 'development'),
                  (SELECT COUNT(*) FROM rep_rows WHERE sample_part = 'today'),
                  (SELECT COUNT(*) FROM (SELECT driver, ANY_VALUE(driver_psi) AS psi, SUM(today_share) AS s
                                         FROM today_vs_history GROUP BY 1)
                   WHERE psi IS NULL OR isnan(psi) OR isinf(psi) OR ABS(s - 1) > 1e-9)"""
    ).fetchone()
    checks.add("both_populations_present_and_psi_finite", dev > 0 and today > 0 and bad_psi == 0,
               f"development_rows={dev:,}, today_rows={today:,}, drivers_with_bad_psi_or_shares={bad_psi}")
    # Occupancy PSI recomputed in Python straight from book_snapshots (not from the banded tables)
    today = con.execute("SELECT ANY_VALUE(today_snapshot) FROM today_vs_history").fetchone()[0]
    counts = con.execute(
        f"""SELECT 'development', COALESCE(occupancy, 'blank'), COUNT(*) FROM book_snapshots b
            WHERE default_status_adjusted = 'performing' AND {DEVELOPMENT} GROUP BY 1, 2
            UNION ALL SELECT 'today', COALESCE(occupancy, 'blank'), COUNT(*) FROM book_snapshots
            WHERE default_status_adjusted = 'performing' AND snapshot_month = DATE '{today}' GROUP BY 1, 2"""
    ).fetchall()
    share = {part: {} for part in ("development", "today")}
    for part, cat, n in counts:
        share[part][cat] = n
    for part in share:
        total = sum(share[part].values())
        share[part] = {k: v / total for k, v in share[part].items()}
    psi = sum((max(share["today"].get(k, 0), FLOOR) - max(share["development"].get(k, 0), FLOOR))
              * math.log(max(share["today"].get(k, 0), FLOOR) / max(share["development"].get(k, 0), FLOOR))
              for k in set(share["development"]) | set(share["today"]))
    stored = con.execute("SELECT ANY_VALUE(driver_psi) FROM today_vs_history WHERE driver = 'occupancy'").fetchone()[0]
    checks.add("occupancy_psi_matches_recompute", abs(psi - stored) < 1e-9, f"stored={stored:.6f}, recomputed={psi:.6f}")


def write_chart(con, path: Path, sample: bool) -> None:
    rows = con.execute("SELECT driver, ANY_VALUE(driver_psi) AS psi FROM today_vs_history GROUP BY 1 ORDER BY psi DESC"
                       ).fetchall()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh([r[0] for r in rows], [r[1] for r in rows],
            color=["#c53030" if r[1] > 0.25 else "#ed8936" if r[1] > 0.1 else "#68a063" for r in rows])
    ax.axvline(0.1, color="#4a5568", ls=":", lw=1)
    ax.axvline(0.25, color="#4a5568", ls="--", lw=1)
    ax.invert_yaxis()
    ax.set_xlabel("PSI, today's book against the development years (0.10 moderate, 0.25 major shift)")
    ax.set_title(f"Largest shifts from history: {rows[0][0]} (PSI {rows[0][1]:.2f}) and {rows[1][0]} (PSI {rows[1][1]:.2f})\n"
                 f"Population stability by driver ({'sample' if sample else 'full'} database)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    # Build the five tables and check them inside one transaction; CSVs and chart after commit
    # A failed check rolls back so the earlier tables stay in place
    args = parse_args()
    checks = Checks()
    cut = date.fromisoformat(settings()["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            today = today_month(con, cut)
            if today is None:
                sys.exit(f"No performing snapshot at or before the cut {cut}: nothing to compare")
            build_bands(con, today)
            build_limits_and_changes(con)
            psi = con.execute("SELECT driver, ANY_VALUE(driver_psi) FROM today_vs_history GROUP BY 1 ORDER BY 2 DESC"
                              ).fetchall()
            thin = con.execute("SELECT COUNT(*), SUM(today_share) FROM today_vs_history WHERE little_history").fetchone()
            print(f"Database: {'sample' if args.sample else 'full'}; today's book = snapshot {today}")
            for table in ("today_vs_history", "data_limits", "lending_changes", "monitoring_baselines"):
                print(f"  {table}: {con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]:,} rows")
            for r in con.execute("SELECT data_limit, loans, rows, balance FROM data_limits").fetchall():
                print(f"  limit {r[0]}: loans={r[1]:,}, rows={r[2]:,}, balance={r[3] or 0:,.0f}")
            for r in con.execute("SELECT change, start_month, end_month, loans, balance FROM lending_changes").fetchall():
                print(f"  change {r[0]} ({r[1]} to {r[2]}): loans={r[3]:,}, balance={r[4]:,.0f}")
            print("Control totals: PSI " + ", ".join(f"{d}={p:.2f}" for d, p in psi) +
                  f"; bands with little history: {thin[0]} (today's share in them summed over drivers {thin[1] or 0:.1%})")
            run_checks(con, checks)
            checks.finish()
            record_run(con, "1.29", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for table in ("today_vs_history", "data_limits", "lending_changes", "monitoring_baselines"):
            path = output_dir / f"{table}.csv"
            con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
            paths.append(path)
        chart = output_dir / "today_vs_history_psi.png"
        write_chart(con, chart, args.sample)
        for path in paths + [chart]:
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
