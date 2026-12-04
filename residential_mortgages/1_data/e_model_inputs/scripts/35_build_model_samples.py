import argparse
from datetime import date
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, connect, record_run, settings

MAX_TRAIN_TEST_GAP = 0.10  # relative difference in default rate between train and test before a warning


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.31 model samples")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def split_sql(loan_col: str, date_col: str, oot: date) -> str:
    # Fixed rule: out of time by date; otherwise the last digit of loan_id, 0-6 train and 7-9 test
    return (f"CASE WHEN {date_col} >= DATE '{oot}' THEN 'out_of_time' "
            f"WHEN RIGHT({loan_col}, 1) BETWEEN '0' AND '6' THEN 'train' ELSE 'test' END")


def build_samples(con, oot: date) -> None:
    # PD rows from the book snapshots, LGD rows from closed default episodes, EAD rows with the balance a year before
    # The same loan can be in the train or test split for early snapshots and in out_of_time for later ones: kept
    # on purpose (user decision), since out-of-time is a test over time, and its count is printed
    # Modified cures: loss rate = principal forgiven / balance at default; the interest-free (deferred) balance is
    # given alongside, not added, because it is repaid later without interest rather than lost
    con.execute(
        f"""
        CREATE OR REPLACE TABLE model_sample_pd AS
        SELECT snapshot_month, loan_id, outcome_12m AS outcome, {split_sql('loan_id', 'snapshot_month', oot)} AS split
        FROM book_snapshots
        WHERE default_status_adjusted = 'performing' AND outcome_12m IN ('default', 'no_default')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE model_sample_lgd AS
        WITH e AS (
            SELECT r.loan_id, r.episode_number, r.default_month, r.resolution, r.balance_at_default, d.end_month
            FROM default_resolutions r
            JOIN default_episodes d ON d.loan_id = r.loan_id AND d.episode_number = r.episode_number
                 AND d.version = 'adjusted'
        )
        SELECT e.loan_id, e.episode_number, e.default_month, e.resolution, e.balance_at_default,
               CASE WHEN e.resolution = 'credit exit' THEN c.loss_rate
                    WHEN e.resolution = 'cured after modification or deferral'
                        THEN COALESCE(m.principal_forgiven, 0) / NULLIF(e.balance_at_default, 0)
                    ELSE 0 END AS loss_rate,
               COALESCE(m.interest_free_balance, 0) AS interest_free_balance,
               COALESCE(m.interest_free_balance, 0) / NULLIF(e.balance_at_default, 0) AS interest_free_share,
               {split_sql('e.loan_id', 'e.default_month', oot)} AS split
        FROM e
        LEFT JOIN credit_exit_losses c ON c.loan_id = e.loan_id AND c.exit_month = e.end_month
        LEFT JOIN modification_losses m ON m.loan_id = e.loan_id AND m.episode_number = e.episode_number
        WHERE e.resolution IN ('cured', 'cured after modification or deferral', 'paid off')
           OR (e.resolution = 'credit exit' AND NOT c.recent_sale_left_out)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE model_sample_ead AS
        SELECT loan_id, episode_number, default_month, balance_at_default, balance_12m_before,
               balance_at_default / balance_12m_before AS ead_ratio,
               {split_sql('loan_id', 'default_month', oot)} AS split
        FROM ead_drift WHERE balance_12m_before > 0
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE model_sample_summary AS
        SELECT 'PD' AS sample, split, COUNT(*) AS rows, COUNT(*) FILTER (WHERE outcome = 'default') AS events,
               AVG((outcome = 'default')::INT) AS rate_or_mean, 'default rate' AS measure
        FROM model_sample_pd GROUP BY 2
        UNION ALL
        SELECT 'LGD', split, COUNT(*), COUNT(*) FILTER (WHERE loss_rate > 0), AVG(loss_rate), 'mean loss rate'
        FROM model_sample_lgd GROUP BY 2
        UNION ALL
        SELECT 'EAD', split, COUNT(*), NULL, AVG(ead_ratio), 'mean balance at default / 12 months before'
        FROM model_sample_ead GROUP BY 2
        ORDER BY 1, 2
        """
    )


def run_checks(con, oot: date, checks: Checks) -> None:
    # One loan in one split; out-of-time rows on or after the date (and no others); train and test rates close;
    # every row found in its source table
    both = con.execute(
        """SELECT COUNT(*) FROM (
               SELECT loan_id FROM (SELECT loan_id, split FROM model_sample_pd UNION ALL SELECT loan_id, split
                                    FROM model_sample_lgd UNION ALL SELECT loan_id, split FROM model_sample_ead)
               WHERE split IN ('train', 'test') GROUP BY 1 HAVING COUNT(DISTINCT split) > 1)"""
    ).fetchone()[0]
    checks.add("no_loan_in_train_and_test", both == 0, f"loans_in_both={both}")
    wrong = con.execute(
        f"""SELECT COUNT(*) FROM (
               SELECT snapshot_month AS d, split FROM model_sample_pd
               UNION ALL SELECT default_month, split FROM model_sample_lgd
               UNION ALL SELECT default_month, split FROM model_sample_ead)
            WHERE (split = 'out_of_time') <> (d >= DATE '{oot}')"""
    ).fetchone()[0]
    checks.add("out_of_time_by_date", wrong == 0, f"rows_on_the_wrong_side_of_{oot}={wrong}")
    rates = dict(con.execute("SELECT split, rate_or_mean FROM model_sample_summary WHERE sample = 'PD'").fetchall())
    train, test = rates.get("train"), rates.get("test")
    gap = abs(train - test) / train if train and test is not None else None
    detail = (f"train={train:.3%}, test={test:.3%}, relative gap={gap:.1%}" if gap is not None
              else f"train={train}, test={test}: a split is missing or has no defaults")
    if gap is not None and gap <= MAX_TRAIN_TEST_GAP:
        checks.add("train_test_default_rates_close", True, detail)
    else:
        checks.warn("train_test_default_rates_close", detail)
    # Each sample against its eligible source rows, both ways (anti-joins: a missing row, an extra row and a
    # changed value all count), plus duplicate keys
    pd_dup, pd_bad = con.execute(
        """WITH src AS (SELECT loan_id, snapshot_month, outcome_12m AS outcome FROM book_snapshots
                        WHERE default_status_adjusted = 'performing' AND outcome_12m IN ('default', 'no_default'))
           SELECT (SELECT COUNT(*) - COUNT(DISTINCT (loan_id, snapshot_month)) FROM model_sample_pd),
                  (SELECT COUNT(*) FROM (SELECT loan_id, snapshot_month, outcome FROM model_sample_pd
                                         EXCEPT ALL SELECT * FROM src))
                + (SELECT COUNT(*) FROM (SELECT * FROM src EXCEPT ALL
                                         SELECT loan_id, snapshot_month, outcome FROM model_sample_pd))""").fetchone()
    lgd_dup, lgd_bad = con.execute(
        """WITH src AS (
               SELECT r.loan_id, r.episode_number,
                      CASE WHEN r.resolution = 'credit exit' THEN c.loss_rate
                           WHEN r.resolution = 'cured after modification or deferral'
                               THEN COALESCE(m.principal_forgiven, 0) / r.balance_at_default
                           ELSE 0 END AS loss_rate
               FROM default_resolutions r
               LEFT JOIN credit_exit_losses c ON c.loan_id = r.loan_id AND c.default_month = r.default_month
               LEFT JOIN modification_losses m ON m.loan_id = r.loan_id AND m.episode_number = r.episode_number
               WHERE r.resolution IN ('cured', 'cured after modification or deferral', 'paid off')
                  OR (r.resolution = 'credit exit' AND NOT c.recent_sale_left_out))
           SELECT (SELECT COUNT(*) - COUNT(DISTINCT (loan_id, episode_number)) FROM model_sample_lgd),
                  (SELECT COUNT(*) FROM model_sample_lgd g FULL JOIN src USING (loan_id, episode_number)
                   WHERE g.loan_id IS NULL OR src.loan_id IS NULL
                      OR (g.loss_rate IS NULL) <> (src.loss_rate IS NULL) OR ABS(g.loss_rate - src.loss_rate) > 1e-12)"""
    ).fetchone()
    ead_dup, ead_bad = con.execute(
        """SELECT (SELECT COUNT(*) - COUNT(DISTINCT (loan_id, episode_number)) FROM model_sample_ead),
                  (SELECT COUNT(*) FROM model_sample_ead x
                   FULL JOIN (SELECT * FROM ead_drift WHERE balance_12m_before > 0) d USING (loan_id, episode_number)
                   WHERE x.loan_id IS NULL OR d.loan_id IS NULL
                      OR ABS(x.ead_ratio - d.balance_at_default / d.balance_12m_before) > 1e-12)""").fetchone()
    ok = pd_dup == lgd_dup == ead_dup == pd_bad == lgd_bad == ead_bad == 0
    checks.add("every_row_matches_its_source", ok,
               f"PD duplicates={pd_dup}, rows missing/extra/changed={pd_bad}; LGD duplicates={lgd_dup}, "
               f"missing/extra/changed={lgd_bad}; EAD duplicates={ead_dup}, missing/extra/changed={ead_bad}")


def main() -> None:
    # Build the four tables and check them inside one transaction; summary CSV after commit
    # A failed check rolls back so the earlier tables stay in place
    args = parse_args()
    checks = Checks()
    oot = date.fromisoformat(settings()["windows"]["out_of_time_from"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_samples(con, oot)
            left_out = con.execute(
                "SELECT COUNT(*) FILTER (WHERE resolution = 'unresolved'), COUNT(*) FILTER (WHERE resolution = 'other exit'), "
                "(SELECT COUNT(*) FROM credit_exit_losses WHERE recent_sale_left_out) FROM default_resolutions").fetchone()
            overlap = con.execute(
                "SELECT COUNT(DISTINCT loan_id) FROM model_sample_pd WHERE split = 'out_of_time' AND loan_id IN "
                "(SELECT loan_id FROM model_sample_pd WHERE split IN ('train', 'test'))").fetchone()[0]
            print(f"Database: {'sample' if args.sample else 'full'}")
            for s, split, rows, events, value, measure in con.execute("SELECT * FROM model_sample_summary").fetchall():
                ev = "" if events is None else f", events={events:,}"
                print(f"  {s} {split}: rows={rows:,}{ev}, {measure}={value:.4f}")
            print(f"  LGD left out: unresolved={left_out[0]}, other exits={left_out[1]}, recent sales={left_out[2]}")
            print(f"  loans in train/test snapshots that also appear in out-of-time snapshots (kept on purpose)={overlap:,}")
            run_checks(con, oot, checks)
            checks.finish()
            record_run(con, "1.31", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "model_sample_summary.csv"
        con.execute(f"COPY (SELECT * FROM model_sample_summary) TO '{path}' (HEADER)")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
