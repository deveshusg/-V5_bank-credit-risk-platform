import argparse
import csv
from datetime import date
from pathlib import Path
import sys

# Add the repository root to the import path when running this script directly
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, connect, record_run, settings

EXPECTED_FULL_LOANS = 57_597_528
EXPECTED_SAMPLE_LOANS = 17_275
V4_MATURE_BAD_PCT = 1.33
V4_EXCLUDED_PCT = 0.10
V4_NOT_YET_OBSERVED_PCT = 3.44
MATURE_BAD_MIN_PCT = 1.0
MATURE_BAD_MAX_PCT = 1.7
# V4 used a looser coverage rule, so excluded may sit above V4 but a large share means the rule drops too much
EXCLUDED_MAX_PCT = 1.0
NOT_YET_OBSERVED_TOL_PP = 1.0

TABLE_COMMENT = (
    "Provisional 24-month early screening outcome per loan; "
    "used only for early data screening in steps 1.06-1.11 and "
    "replaced by the real default definition in step 1.15. "
    "Loans not bad whose 24-month window ends after data_cut_month are "
    "classified as not_yet_observed even if they paid off inside the window."
)


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database execution
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Build provisional 24-month outcome table for early screening."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def data_cut_date(config: dict) -> date:
    # Convert settings data_cut_month YYYY-MM into the first-of-month calendar date
    # Split year and month components and build a date on day 1
    year_str, month_str = config["data"]["data_cut_month"].split("-")
    return date(int(year_str), int(month_str), 1)


def create_provisional_table(con) -> None:
    # Create or replace the provisional_outcome table and attach its screening notice comment
    # Define explicit column types before inserting rows one acquisition quarter at a time
    con.execute(
        """
        CREATE OR REPLACE TABLE provisional_outcome (
            loan_id VARCHAR,
            acquisition_quarter VARCHAR,
            first_payment_date DATE,
            window_end DATE,
            outcome VARCHAR,
            first_bad_month DATE,
            first_bad_trigger VARCHAR,
            exclusion_reason VARCHAR,
            orig_upb DECIMAL(12, 2),
            months_observed INTEGER,
            unknown_arrears_months INTEGER
        )
        """
    )
    con.execute(f"COMMENT ON TABLE provisional_outcome IS '{TABLE_COMMENT}'")


def insert_quarter_outcomes(con, quarter: str, cutoff_date: date) -> None:
    # Compute and insert provisional 24-month outcomes for all loans in one acquisition quarter
    # Aggregate base triggers per loan and evaluate N-to-Y modification transitions only on modified loans
    con.execute(
        """
        INSERT INTO provisional_outcome
        WITH q_loans AS (
            SELECT
                loan_id,
                acquisition_quarter,
                first_payment_date,
                CAST(first_payment_date + INTERVAL '24 months' AS DATE) AS window_end,
                orig_upb
            FROM loans
            WHERE acquisition_quarter = ?
        ),
        m_base AS (
            SELECT
                m.loan_id,
                CAST(COUNT(*) AS INTEGER) AS months_observed,
                CAST(COUNT(*) FILTER (WHERE COALESCE(m.is_dpd_unknown, FALSE)) AS INTEGER) AS unknown_arrears_months,
                MAX(m.reporting_period) AS max_rp_win,
                MIN(m.reporting_period) AS min_rp_win,
                MIN(m.reporting_period) FILTER (WHERE m.delinquency_months >= 3) AS first_arrears_month,
                MIN(m.reporting_period) FILTER (
                    WHERE m.zero_balance_code IN ('02', '03', '09', '15')
                ) AS first_credit_exit_month,
                ARG_MAX(m.zero_balance_code, m.reporting_period) FILTER (
                    WHERE m.zero_balance_code IS NOT NULL
                ) AS exit_code_win,
                ARG_MAX(m.exit_reason, m.reporting_period) FILTER (
                    WHERE m.zero_balance_code IS NOT NULL
                ) AS exit_reason_win,
                BOOL_OR(NULLIF(TRIM(m.modification_flag), '') = 'Y') AS has_mod_y
            FROM loan_months m
            JOIN q_loans ql ON m.loan_id = ql.loan_id
            WHERE m.acquisition_quarter = ?
              AND DATE_TRUNC('month', m.reporting_period) <= ?
              AND m.reporting_period >= ql.first_payment_date
              AND m.reporting_period <= ql.window_end
            GROUP BY m.loan_id
        ),
        -- Modified loans come from the same window pass, so only the lag needs a second read
        mod_loans AS (
            SELECT loan_id FROM m_base WHERE has_mod_y
        ),
        mod_lag AS (
            SELECT
                m.loan_id,
                m.reporting_period,
                NULLIF(TRIM(m.modification_flag), '') AS mod_flag,
                LAG(NULLIF(TRIM(m.modification_flag), '') IGNORE NULLS) OVER (
                    PARTITION BY m.loan_id ORDER BY m.reporting_period
                ) AS prev_mod
            FROM loan_months m
            JOIN mod_loans ml ON m.loan_id = ml.loan_id
            WHERE m.acquisition_quarter = ?
              AND DATE_TRUNC('month', m.reporting_period) <= ?
        ),
        mod_first AS (
            SELECT
                ml.loan_id,
                MIN(ml.reporting_period) FILTER (
                    WHERE ml.prev_mod = 'N' AND ml.mod_flag = 'Y'
                ) AS first_mod_month
            FROM mod_lag ml
            JOIN q_loans ql ON ml.loan_id = ql.loan_id
            WHERE ml.reporting_period >= ql.first_payment_date
              AND ml.reporting_period <= ql.window_end
            GROUP BY ml.loan_id
        ),
        combined AS (
            SELECT
                l.loan_id,
                l.acquisition_quarter,
                l.first_payment_date,
                l.window_end,
                l.orig_upb,
                COALESCE(b.months_observed, 0) AS months_observed,
                COALESCE(b.unknown_arrears_months, 0) AS unknown_arrears_months,
                b.max_rp_win,
                -- Observed without a gap, and first seen within 6 months of the first payment: Fannie Mae
                -- buys performing loans, so a short delay before acquisition cannot hide a default
                COALESCE(b.months_observed = DATEDIFF('month', b.min_rp_win, b.max_rp_win) + 1
                         AND DATEDIFF('month', l.first_payment_date, b.min_rp_win) <= 6, FALSE) AS fully_observed,
                COALESCE(DATEDIFF('month', l.first_payment_date, b.min_rp_win) > 6, FALSE) AS first_seen_late,
                b.exit_code_win,
                b.exit_reason_win,
                b.first_arrears_month,
                mf.first_mod_month,
                b.first_credit_exit_month,
                LEAST(
                    b.first_arrears_month,
                    mf.first_mod_month,
                    b.first_credit_exit_month
                ) AS first_bad_month
            FROM q_loans l
            LEFT JOIN m_base b ON l.loan_id = b.loan_id
            LEFT JOIN mod_first mf ON l.loan_id = mf.loan_id
        )
        SELECT
            loan_id,
            acquisition_quarter,
            first_payment_date,
            window_end,
            CASE
                WHEN first_bad_month IS NOT NULL THEN 'bad'
                WHEN window_end > ? THEN 'not_yet_observed'
                WHEN fully_observed AND (max_rp_win >= window_end OR exit_code_win = '01') THEN 'good'
                ELSE 'excluded'
            END AS outcome,
            first_bad_month,
            CASE
                WHEN first_bad_month IS NULL THEN NULL
                WHEN first_arrears_month = first_bad_month THEN 'arrears'
                WHEN first_mod_month = first_bad_month THEN 'modification'
                ELSE 'credit_exit'
            END AS first_bad_trigger,
            CASE
                WHEN first_bad_month IS NOT NULL THEN NULL
                WHEN window_end > ? THEN NULL
                WHEN fully_observed AND (max_rp_win >= window_end OR exit_code_win = '01') THEN NULL
                WHEN exit_code_win IN ('06', '16', '96') THEN exit_reason_win
                WHEN months_observed = 0 THEN 'no_months_in_window'
                WHEN first_seen_late THEN 'first_seen_over_6_months_after_first_payment'
                WHEN max_rp_win >= window_end OR exit_code_win = '01' THEN 'gap_in_window'
                ELSE 'stopped_before_window_end'
            END AS exclusion_reason,
            orig_upb,
            months_observed,
            unknown_arrears_months
        FROM combined
        """,
        [
            quarter,
            quarter,
            cutoff_date,
            quarter,
            cutoff_date,
            cutoff_date,
            cutoff_date,
        ],
    )


def known_answer_outcomes() -> dict[str, tuple]:
    # Run the real quarter builder on hand-made loans in an in-memory DuckDB and return each result
    # Every loan has first payment 2010-01 (window to 2012-01) except L6, whose window passes the cut
    import duckdb

    mem = duckdb.connect()
    mem.execute(
        "CREATE TABLE loans AS SELECT * FROM (VALUES "
        + ", ".join(
            f"('{lid}', '2009Q4', DATE '{fp}', 100.00::DECIMAL(12, 2))"
            for lid, fp in [
                ("L1", "2010-01-01"), ("L2", "2010-01-01"), ("L3", "2010-01-01"), ("L4", "2010-01-01"),
                ("L5", "2010-01-01"), ("L6", "2025-06-01"), ("L7", "2010-01-01"),
            ]
        )
        + ") t(loan_id, acquisition_quarter, first_payment_date, orig_upb)"
    )
    # (loan, first month, last month, skipped month, dpd>=3 month, mod Y from, exit code, exit month)
    histories = [
        ("L1", "2010-01-01", "2012-01-01", None, None, None, None, None),  # clean full window: good
        ("L2", "2010-01-01", "2012-01-01", None, "2010-08-01", "2010-06-01", None, None),  # mod before arrears
        ("L3", "2010-01-01", "2010-12-01", None, None, None, "01", "2010-12-01"),  # paid off: good
        ("L4", "2010-01-01", "2011-06-01", None, None, None, None, None),  # stops early: excluded
        ("L5", "2010-01-01", "2011-05-01", None, "2011-03-01", None, "09", "2011-05-01"),  # arrears first
        ("L6", "2025-06-01", "2025-12-01", None, None, None, None, None),  # window ends after cut
        ("L7", "2010-01-01", "2012-01-01", "2011-01-01", None, None, None, None),  # gap: excluded
    ]
    for lid, start, end, skip, dpd, mod, code, code_month in histories:
        mem.execute(
            """
            CREATE OR REPLACE TEMP TABLE h AS
            SELECT
                ? AS loan_id, '2009Q4' AS acquisition_quarter, CAST(p AS DATE) AS reporting_period,
                FALSE AS is_dpd_unknown,
                CASE WHEN CAST(? AS DATE) IS NOT NULL AND p >= CAST(? AS DATE) THEN 3 ELSE 0 END AS delinquency_months,
                CASE WHEN CAST(? AS DATE) IS NOT NULL AND p >= CAST(? AS DATE) THEN 'Y' ELSE 'N' END AS modification_flag,
                CASE WHEN p = CAST(? AS DATE) THEN CAST(? AS VARCHAR) END AS zero_balance_code,
                CASE WHEN p = CAST(? AS DATE) THEN 'reason_' || CAST(? AS VARCHAR) END AS exit_reason
            FROM generate_series(CAST(? AS DATE), CAST(? AS DATE), INTERVAL 1 MONTH) g(p)
            WHERE p IS DISTINCT FROM CAST(? AS DATE)
            """,
            [lid, dpd, dpd, mod, mod, code_month, code, code_month, code, start, end, skip],
        )
        if lid == "L1":
            mem.execute("CREATE TABLE loan_months AS SELECT * FROM h")
        else:
            mem.execute("INSERT INTO loan_months SELECT * FROM h")
    create_provisional_table(mem)
    insert_quarter_outcomes(mem, "2009Q4", date(2025, 12, 1))
    return {
        row[0]: tuple(row[1:])
        for row in mem.execute(
            "SELECT loan_id, outcome, CAST(first_bad_month AS VARCHAR), first_bad_trigger, exclusion_reason "
            "FROM provisional_outcome"
        ).fetchall()
    }


KNOWN_ANSWER = {
    "L1": ("good", None, None, None),
    "L2": ("bad", "2010-06-01", "modification", None),
    "L3": ("good", None, None, None),
    "L4": ("excluded", None, None, "stopped_before_window_end"),
    "L5": ("bad", "2011-03-01", "arrears", None),
    "L6": ("not_yet_observed", None, None, None),
    "L7": ("excluded", None, None, "gap_in_window"),
}


def build_table(con, cutoff_date: date) -> list[str]:
    # Build provisional_outcome incrementally across all acquisition quarters in loans
    # Query distinct quarters ordered chronologically and insert each quarter inside the transaction
    quarters = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT acquisition_quarter FROM loans ORDER BY acquisition_quarter"
        ).fetchall()
    ]
    create_provisional_table(con)
    for quarter in quarters:
        insert_quarter_outcomes(con, quarter, cutoff_date)
    return quarters


def fetch_summary_metrics(con) -> dict:
    # Aggregate loan counts and original UPB totals by outcome from provisional_outcome
    # Compute mature counts, rates, and balance-weighted bad rates in one summary query
    row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (WHERE outcome = 'bad'),
            COUNT(*) FILTER (WHERE outcome = 'good'),
            COUNT(*) FILTER (WHERE outcome = 'excluded'),
            COUNT(*) FILTER (WHERE outcome = 'not_yet_observed'),
            COUNT(*) FILTER (
                WHERE outcome NOT IN ('bad', 'good', 'excluded', 'not_yet_observed')
                   OR outcome IS NULL
            ),
            COALESCE(SUM(orig_upb), 0),
            COALESCE(SUM(orig_upb) FILTER (WHERE outcome = 'bad'), 0),
            COALESCE(SUM(orig_upb) FILTER (WHERE outcome = 'good'), 0)
        FROM provisional_outcome
        """
    ).fetchone()
    total_loans = row[0]
    bad = row[2]
    good = row[3]
    excluded = row[4]
    not_yet_observed = row[5]
    mature = bad + good
    mature_upb = row[8] + row[9]
    return {
        "total_loans": total_loans,
        "distinct_loans": row[1],
        "bad": bad,
        "good": good,
        "excluded": excluded,
        "not_yet_observed": not_yet_observed,
        "other_outcomes": row[6],
        "total_upb": row[7],
        "bad_upb": row[8],
        "good_upb": row[9],
        "mature": mature,
        "mature_bad_pct": (bad * 100.0 / mature) if mature else 0.0,
        "mature_bad_upb_pct": (float(row[8]) * 100.0 / float(mature_upb))
        if mature_upb
        else 0.0,
        "excluded_pct": (excluded * 100.0 / total_loans) if total_loans else 0.0,
        "not_yet_observed_pct": (not_yet_observed * 100.0 / total_loans)
        if total_loans
        else 0.0,
    }


def print_summary(sample: bool, metrics: dict) -> None:
    # Print concise database mode, row count, and balance control totals
    # Report mature counts and balance totals without dumping table rows
    mode = "sample" if sample else "full"
    print(f"Database: {mode}")
    print(
        f"Control totals: loans={metrics['total_loans']:,}, "
        f"mature={metrics['mature']:,}, "
        f"orig_upb={metrics['total_upb']:,.2f}, "
        f"bad={metrics['bad']:,}, good={metrics['good']:,}, excluded={metrics['excluded']:,}, "
        f"not_yet_observed={metrics['not_yet_observed']:,}"
    )


def audit_good_loans(con, cutoff_date: date) -> dict[str, int]:
    # Audit good loans per quarter for forbidden triggers and late-starting histories
    # Scan loan_months once per acquisition quarter with good loans to keep memory bounded
    good_quarters = [
        row[0]
        for row in con.execute(
            """
            SELECT DISTINCT acquisition_quarter
            FROM provisional_outcome
            WHERE outcome = 'good'
            ORDER BY acquisition_quarter
            """
        ).fetchall()
    ]
    totals = {
        "good_with_dpd_ge_3": 0,
        "good_with_credit_exit": 0,
        "good_with_mod_n_to_y": 0,
        "good_late_start_no_exit": 0,
        "good_not_fully_observed": 0,
    }
    for quarter in good_quarters:
        row = con.execute(
            """
            WITH good_loans AS (
                SELECT
                    loan_id,
                    first_payment_date,
                    window_end,
                    months_observed
                FROM provisional_outcome
                WHERE acquisition_quarter = ?
                  AND outcome = 'good'
            ),
            win_flags AS (
                SELECT
                    g.loan_id,
                    MAX(CASE WHEN m.delinquency_months >= 3 THEN 1 ELSE 0 END) AS has_dpd_ge_3,
                    MAX(
                        CASE
                            WHEN m.zero_balance_code IN ('02', '03', '09', '15') THEN 1
                            ELSE 0
                        END
                    ) AS has_credit_exit,
                    MAX(
                        CASE
                            WHEN NULLIF(TRIM(m.zero_balance_code), '') IS NOT NULL THEN 1
                            ELSE 0
                        END
                    ) AS has_any_exit,
                    MAX(
                        CASE
                            WHEN NULLIF(TRIM(m.modification_flag), '') = 'Y' THEN 1
                            ELSE 0
                        END
                    ) AS has_mod_y,
                    COUNT(*) AS rows_in_window,
                    MIN(m.reporting_period) AS first_row,
                    MAX(m.reporting_period) AS last_row
                FROM good_loans g
                JOIN loan_months m
                  ON g.loan_id = m.loan_id
                 AND m.acquisition_quarter = ?
                WHERE DATE_TRUNC('month', m.reporting_period) <= ?
                  AND m.reporting_period >= g.first_payment_date
                  AND m.reporting_period <= g.window_end
                GROUP BY g.loan_id
            ),
            mod_lag AS (
                SELECT
                    m.loan_id,
                    m.reporting_period,
                    NULLIF(TRIM(m.modification_flag), '') AS mod_flag,
                    LAG(NULLIF(TRIM(m.modification_flag), '') IGNORE NULLS) OVER (
                        PARTITION BY m.loan_id ORDER BY m.reporting_period
                    ) AS prev_mod
                FROM loan_months m
                JOIN win_flags wf
                  ON m.loan_id = wf.loan_id
                WHERE wf.has_mod_y = 1
                  AND m.acquisition_quarter = ?
                  AND DATE_TRUNC('month', m.reporting_period) <= ?
            ),
            mod_check AS (
                SELECT
                    ml.loan_id,
                    MAX(
                        CASE
                            WHEN ml.prev_mod = 'N' AND ml.mod_flag = 'Y' THEN 1
                            ELSE 0
                        END
                    ) AS has_mod_n_to_y
                FROM mod_lag ml
                JOIN good_loans g ON ml.loan_id = g.loan_id
                WHERE ml.reporting_period >= g.first_payment_date
                  AND ml.reporting_period <= g.window_end
                GROUP BY ml.loan_id
            )
            SELECT
                COUNT(*) FILTER (WHERE COALESCE(wf.has_dpd_ge_3, 0) = 1),
                COUNT(*) FILTER (WHERE COALESCE(wf.has_credit_exit, 0) = 1),
                COUNT(*) FILTER (WHERE COALESCE(mc.has_mod_n_to_y, 0) = 1),
                COUNT(*) FILTER (WHERE g.months_observed < 25 AND COALESCE(wf.has_any_exit, 0) = 0),
                -- recounted from loan_months: a good loan must be seen without a gap, from within 6 months of
                -- its first payment
                COUNT(*) FILTER (WHERE wf.rows_in_window IS DISTINCT FROM DATEDIFF('month', wf.first_row, wf.last_row) + 1
                                    OR DATEDIFF('month', g.first_payment_date, wf.first_row) > 6)
            FROM good_loans g
            LEFT JOIN win_flags wf ON g.loan_id = wf.loan_id
            LEFT JOIN mod_check mc ON g.loan_id = mc.loan_id
            """,
            [quarter, quarter, cutoff_date, quarter, cutoff_date],
        ).fetchone()
        totals["good_with_dpd_ge_3"] += row[0]
        totals["good_with_credit_exit"] += row[1]
        totals["good_with_mod_n_to_y"] += row[2]
        totals["good_late_start_no_exit"] += row[3]
        totals["good_not_fully_observed"] += row[4]
    return totals


def run_checks(
    con,
    sample: bool,
    cutoff_date: date,
    metrics: dict,
    checks: Checks,
) -> None:
    # Validate row counts, outcome partitions, trigger invariants, good-loan rules, and benchmark rates
    # Record each check and warning in Checks and exit before commit on any failure
    expected_loans = EXPECTED_SAMPLE_LOANS if sample else EXPECTED_FULL_LOANS
    loans_count = con.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
    checks.add(
        "row_count_per_loan",
        metrics["total_loans"] == expected_loans
        and metrics["distinct_loans"] == expected_loans
        and metrics["total_loans"] == loans_count,
        f"rows={metrics['total_loans']:,}, distinct_loan_id={metrics['distinct_loans']:,}, loans={loans_count:,}",
    )

    total = metrics["total_loans"]
    sum_outcomes = (
        metrics["bad"]
        + metrics["good"]
        + metrics["excluded"]
        + metrics["not_yet_observed"]
    )
    bad_share = metrics["bad"] * 100.0 / total if total else 0.0
    good_share = metrics["good"] * 100.0 / total if total else 0.0
    checks.add(
        "outcome_breakdown",
        sum_outcomes == total and metrics["other_outcomes"] == 0,
        f"bad={metrics['bad']:,} ({bad_share:.2f}%), "
        f"good={metrics['good']:,} ({good_share:.2f}%), "
        f"excluded={metrics['excluded']:,} ({metrics['excluded_pct']:.2f}%), "
        f"not_yet_observed={metrics['not_yet_observed']:,} ({metrics['not_yet_observed_pct']:.2f}%), "
        f"bad_rate_balance={metrics['mature_bad_upb_pct']:.2f}%",
    )

    bad_invariants = con.execute(
        """
        SELECT
            COUNT(*) FILTER (
                WHERE outcome = 'bad' AND (
                    first_bad_month IS NULL
                    OR first_bad_month < first_payment_date
                    OR first_bad_month > window_end
                    OR DATE_TRUNC('month', first_bad_month) > ?
                    OR first_bad_trigger NOT IN ('arrears', 'modification', 'credit_exit')
                    OR first_bad_trigger IS NULL
                )
            ),
            COUNT(*) FILTER (
                WHERE outcome != 'bad' AND (
                    first_bad_month IS NOT NULL OR first_bad_trigger IS NOT NULL
                )
            ),
            COUNT(*) FILTER (
                WHERE (outcome = 'excluded' AND exclusion_reason IS NULL)
                   OR (outcome != 'excluded' AND exclusion_reason IS NOT NULL)
            )
        FROM provisional_outcome
        """,
        [cutoff_date],
    ).fetchone()
    good_audit = audit_good_loans(con, cutoff_date)

    # Independent check of the earliest-trigger and coverage rules on hand-made loans with known outcomes
    got = known_answer_outcomes()
    wrong = sorted(lid for lid, want in KNOWN_ANSWER.items() if got.get(lid) != want)
    checks.add(
        "known_answer_loans",
        not wrong and len(got) == len(KNOWN_ANSWER),
        f"{len(KNOWN_ANSWER) - len(wrong)}/{len(KNOWN_ANSWER)} hand-made loans match"
        + (f"; wrong: {', '.join(f'{lid}={got.get(lid)}' for lid in wrong)}" if wrong else ""),
    )

    checks.add(
        "bad_and_good_invariants",
        bad_invariants[0] == 0
        and bad_invariants[1] == 0
        and bad_invariants[2] == 0
        and good_audit["good_with_dpd_ge_3"] == 0
        and good_audit["good_with_credit_exit"] == 0
        and good_audit["good_with_mod_n_to_y"] == 0
        and good_audit["good_not_fully_observed"] == 0,
        f"invalid_bad={bad_invariants[0]}, non_bad_with_trigger={bad_invariants[1]}, "
        f"exclusion_reason_mismatch={bad_invariants[2]}, "
        f"good_with_dpd_ge_3={good_audit['good_with_dpd_ge_3']}, "
        f"good_with_credit_exit={good_audit['good_with_credit_exit']}, "
        f"good_with_mod_n_to_y={good_audit['good_with_mod_n_to_y']}, "
        f"good_with_gap_or_late_first_month={good_audit['good_not_fully_observed']}",
    )

    # Report late-starting good loans whose early monthly rows before entry are unseen
    # Warn with the count and share of good loans having under 25 observed months and no exit code
    late_start_share = (
        good_audit["good_late_start_no_exit"] * 100.0 / metrics["good"]
        if metrics["good"]
        else 0.0
    )
    checks.warn(
        "good_late_start_loans",
        f"count={good_audit['good_late_start_no_exit']:,} ({late_start_share:.2f}% of good); "
        "good loans with fewer than 25 observed months and no exit code (first seen up to 6 months after "
        "the first payment, the usual delay before Fannie Mae buys a performing loan)",
    )

    # Compare mature bad rate, excluded share, and not-yet-observed share to the V4 10% benchmark
    # Warn rather than fail if the mature bad rate falls outside the 1.0% to 1.7% band
    rate_detail = (
        f"mature_bad={metrics['mature_bad_pct']:.2f}% (V4 {V4_MATURE_BAD_PCT:.2f}%), "
        f"excluded={metrics['excluded_pct']:.2f}% (V4 {V4_EXCLUDED_PCT:.2f}%), "
        f"not_yet_observed={metrics['not_yet_observed_pct']:.2f}% (V4 {V4_NOT_YET_OBSERVED_PCT:.2f}%)"
    )
    outside = []
    if not MATURE_BAD_MIN_PCT <= metrics["mature_bad_pct"] <= MATURE_BAD_MAX_PCT:
        outside.append(f"mature bad outside {MATURE_BAD_MIN_PCT}%-{MATURE_BAD_MAX_PCT}%")
    if metrics["excluded_pct"] > EXCLUDED_MAX_PCT:
        outside.append(f"excluded above {EXCLUDED_MAX_PCT}%")
    if abs(metrics["not_yet_observed_pct"] - V4_NOT_YET_OBSERVED_PCT) > NOT_YET_OBSERVED_TOL_PP:
        outside.append(f"not_yet_observed more than {NOT_YET_OBSERVED_TOL_PP}pp from V4")
    if outside:
        checks.warn("known_answer_rates", f"{rate_detail}; {'; '.join(outside)}")
    else:
        checks.add("known_answer_rates", True, rate_detail)

    checks.finish()


def write_counts_csv(con, sample: bool) -> Path:
    # Export annual provisional outcome counts and mature bad rates to CSV
    # Aggregate provisional_outcome by acquisition year and write rows after commit
    mode = "sample" if sample else "full"
    output_dir = (
        REPO_ROOT
        / "residential_mortgages"
        / "1_data"
        / "a_load_and_reconcile"
        / "outputs"
        / mode
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "provisional_outcome_counts.csv"

    cursor = con.execute(
        """
        SELECT
            CAST(SUBSTR(acquisition_quarter, 1, 4) AS INTEGER) AS acquisition_year,
            COUNT(*) AS loans,
            COUNT(*) FILTER (WHERE outcome = 'bad') AS bad,
            COUNT(*) FILTER (WHERE outcome = 'good') AS good,
            COUNT(*) FILTER (WHERE outcome = 'excluded') AS excluded,
            COUNT(*) FILTER (WHERE outcome = 'not_yet_observed') AS not_yet_observed,
            CASE
                WHEN COUNT(*) FILTER (WHERE outcome = 'good') > 0
                THEN ROUND(
                    COUNT(*) FILTER (WHERE outcome = 'bad') * 1.0
                    / (
                        COUNT(*) FILTER (WHERE outcome = 'bad')
                        + COUNT(*) FILTER (WHERE outcome = 'good')
                    ),
                    6
                )
                ELSE NULL
            END AS bad_rate
        FROM provisional_outcome
        GROUP BY acquisition_year
        ORDER BY acquisition_year
        """
    )
    headers = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return output_path


def main() -> None:
    # Build provisional_outcome, verify all checks, log the run, and write annual counts CSV
    # Run the entire table build and verification inside a transaction so failures roll back cleanly
    args = parse_args()
    config = settings()
    cutoff_date = data_cut_date(config)
    checks = Checks()
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_table(con, cutoff_date)
            metrics = fetch_summary_metrics(con)
            print_summary(sample=args.sample, metrics=metrics)
            run_checks(
                con,
                sample=args.sample,
                cutoff_date=cutoff_date,
                metrics=metrics,
                checks=checks,
            )
            record_run(con, "1.04b", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted table changes when a check fails or an exception occurs
            # Run ROLLBACK once before propagating the failure or exiting
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)
        output_path = write_counts_csv(con, sample=args.sample)
        print(f"Wrote {output_path.relative_to(REPO_ROOT)}")
    finally:
        # Always close the DuckDB connection so database locks are released cleanly
        # Execute close inside finally regardless of success or failure
        con.close()


if __name__ == "__main__":
    main()
