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
import duckdb
import numpy as np
import pandas as pd

from residential_mortgages.shared import Checks, connect, record_run, settings

# Rate incentive = loan rate minus the rate on new loans that month; positive means refinancing would save money
INCENTIVE_BANDS = "CASE WHEN x < -1 THEN 'a: below -1' WHEN x < 0 THEN 'b: -1 to 0' WHEN x < 1 THEN 'c: 0 to 1' " \
                  "WHEN x < 2 THEN 'd: 1 to 2' ELSE 'e: 2 and above' END"
MAX_LIFE_MONTHS = 360
# Extra principal beyond the scheduled amount, floored at 0 and capped at what was left after scheduled principal
SCHEDULED = "prior_balance * r / (POWER(1 + r, n_left) - 1)"
PARTIAL_SQL = f"GREATEST(LEAST(prior_balance - balance - {SCHEDULED}, prior_balance - {SCHEDULED}), 0)"


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.18 vintage curves, hazards and prepayment")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def aalen_johansen(at_risk: np.ndarray, d_default: np.ndarray, d_prepay: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Cumulative incidence of two competing first exits: CIF_k(t) = sum over s <= t of S(s-1) x d_k(s) / n(s)
    # S is the chance of having had neither event; censored loans simply leave the risk set
    safe = np.where(at_risk > 0, at_risk, 1)
    h_def = np.where(at_risk > 0, d_default / safe, 0.0)
    h_pre = np.where(at_risk > 0, d_prepay / safe, 0.0)
    survival_after = np.cumprod(1 - h_def - h_pre)
    survival_before = np.concatenate(([1.0], survival_after[:-1]))
    return np.cumsum(survival_before * h_def), np.cumsum(survival_before * h_pre)


def known_answer_test(checks: Checks) -> None:
    # Ten loans, all followed from month 0, no censoring: the curve must equal the plain share
    events = [(1, "d"), (2, "p"), (2, "d"), (3, "p"), (4, "p"), (4, "d"), (5, "p"), (6, "d"), (6, "p"), (7, "p")]
    months = 8
    n = np.array([sum(1 for t, _ in events if t >= m) for m in range(months)], dtype=float)
    d = np.array([sum(1 for t, k in events if t == m and k == "d") for m in range(months)], dtype=float)
    p = np.array([sum(1 for t, k in events if t == m and k == "p") for m in range(months)], dtype=float)
    cif_d, cif_p = aalen_johansen(n, d, p)
    share_d = np.cumsum(d) / len(events)
    share_p = np.cumsum(p) / len(events)
    diff = max(np.abs(cif_d - share_d).max(), np.abs(cif_p - share_p).max())
    # Partial prepayment: a normal month, a large drop (whole remaining balance) and a bad negative balance
    got = [round(row[0], 2) for row in duckdb.connect().execute(
        f"SELECT {PARTIAL_SQL} FROM (VALUES (100000.0, 99000.0, 0.005, 360), (100000.0, 0.0, 0.005, 360), "
        "(100000.0, -50000.0, 0.005, 360), (100000.0, 99950.0, 0.005, 360)) t(prior_balance, balance, r, n_left)"
    ).fetchall()]
    sched = 100000 * 0.005 / (1.005 ** 360 - 1)
    want = [round(1000 - sched, 2), round(100000 - sched, 2), round(100000 - sched, 2), 0.0]
    checks.add("known_answer_partial_prepayment", got == want, f"got {got}, expected {want}")
    checks.add("known_answer_cumulative_incidence", diff < 1e-12,
               f"10 hand-made loans without censoring: largest difference from the plain share={diff:.1e}")


def load_quarters(con, cut: date) -> list[str]:
    # Load ordered acquisition quarters from loans and validate whole tables before per-quarter work
    # Check non-blank valid quarters, non-null keys before any filter, unique loan IDs, and cut date
    quarters = [r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM loans ORDER BY 1").fetchall()]
    bad_loans_q = [q for q in quarters if q is None or not str(q).strip()]
    if bad_loans_q:
        raise RuntimeError(f"loans contains blank acquisition_quarter values: {bad_loans_q}")
    known = set(quarters)

    lc_stats = con.execute(
        "SELECT acquisition_quarter, COUNT(*) FILTER (WHERE loan_id IS NULL) "
        "FROM loans_clean GROUP BY 1"
    ).fetchall()
    bad_lc = [q for q, _ in lc_stats if q is None or not str(q).strip() or q not in known]
    if bad_lc:
        raise RuntimeError(f"loans_clean contains blank or unknown acquisition_quarter values: {bad_lc}")
    if sum(n for _, n in lc_stats):
        raise RuntimeError("loans_clean contains NULL loan_id values")
    dup_lc = con.execute("SELECT COUNT(*) - COUNT(DISTINCT loan_id) FROM loans_clean").fetchone()[0]
    if dup_lc:
        raise RuntimeError(f"loans_clean contains {dup_lc} duplicate loan_id values")

    lm_stats = con.execute(
        "SELECT acquisition_quarter, "
        "COUNT(*) FILTER (WHERE loan_id IS NULL OR reporting_period IS NULL) AS null_keys, "
        "MAX(reporting_period) AS max_rp "
        "FROM loan_months_clean GROUP BY 1"
    ).fetchall()
    bad_lm = [q for q, _, _ in lm_stats if q is None or not str(q).strip() or q not in known]
    if bad_lm:
        raise RuntimeError(f"loan_months_clean contains blank or unknown acquisition_quarter values: {bad_lm}")
    null_rows = sum(n for _, n, _ in lm_stats)
    if null_rows:
        raise RuntimeError(f"loan_months_clean contains {null_rows} rows with NULL loan_id or reporting_period")
    over_cut = [(q, mx) for q, _, mx in lm_stats if mx is not None and mx > cut]
    if over_cut:
        raise RuntimeError(f"loan_months_clean contains rows after data_cut_month {cut}: {over_cut}")

    ep_stats = con.execute(
        "SELECT acquisition_quarter, COUNT(*) FILTER (WHERE loan_id IS NULL) "
        "FROM default_episodes GROUP BY 1"
    ).fetchall()
    bad_ep = [q for q, _ in ep_stats if q is None or not str(q).strip() or q not in known]
    if bad_ep:
        raise RuntimeError(f"default_episodes contains blank or unknown acquisition_quarter values: {bad_ep}")
    if sum(n for _, n in ep_stats):
        raise RuntimeError("default_episodes contains NULL loan_id values")
    return quarters


def cleanup_staging(con) -> None:
    # Drop per-quarter temporary tables and cross-quarter staging tables
    # Safe to call in autocommit mode before staging, after commit, or on failure
    for table in (
        "q_loans",
        "q_eps",
        "q_def_months",
        "q_loan_events",
        "stage_max_period",
        "stage_event_counts",
        "stage_vintage_q",
        "stage_vintage_d",
        "stage_risk_moves",
        "stage_prepay_parts",
    ):
        con.execute(f"DROP TABLE IF EXISTS {table}")


def build_rate_lookup_sql(con) -> str:
    # Build a SQL CASE lookup from period to new_loan_rate_pct from the small economy table
    # Avoids joining 3.3B loan-months to 430 economy rows where DuckDB may flip the build side
    rows = con.execute(
        "SELECT period, new_loan_rate_pct FROM economy_monthly WHERE new_loan_rate_pct IS NOT NULL ORDER BY 1"
    ).fetchall()
    if len({r[0] for r in rows}) != len(rows):
        raise RuntimeError("economy_monthly contains duplicate period keys")
    if not rows:
        return "NULL::DOUBLE"
    whens = " ".join(f"WHEN DATE '{p:%Y-%m-%d}' THEN {repr(float(r))}::DOUBLE" for p, r in rows)
    return f"CASE p.pm {whens} ELSE NULL::DOUBLE END"


def prepayment_parts_sql(quarter: str, rate_sql: str) -> str:
    # Loan-month pairs of performing loans: opening balance, full payoffs and extra principal on continuing loans
    # Join only to per-quarter temp tables and use equality anti-join to avoid delimited CTE materialisation
    q = quarter.replace("'", "''")
    return f"""
        WITH pairs AS (
            SELECT m.loan_id, m.reporting_period AS month, m.is_exit_month, m.exit_code, m.upb_estimated,
                   LAG(m.reporting_period) OVER w AS pm, LAG(m.current_upb) OVER w AS prior_balance,
                   LAG(m.upb_estimated) OVER w AS prior_estimated, m.current_upb AS balance,
                   LAG(m.current_rate) OVER w / 1200.0 AS r, LAG(m.months_to_maturity) OVER w AS n_left
            FROM loan_months_clean m WHERE m.acquisition_quarter = '{q}'
            WINDOW w AS (PARTITION BY m.loan_id ORDER BY m.reporting_period)
        ),
        performing AS (
            SELECT p.*, l.era, l.occupancy, l.loan_purpose, l.first_time_buyer,
                   l.note_rate - ({rate_sql}) AS x
            FROM pairs p
            LEFT JOIN q_loans l ON l.loan_id = p.loan_id
            LEFT JOIN q_def_months d ON d.loan_id = p.loan_id AND d.pm = p.pm
            WHERE p.pm = p.month - INTERVAL 1 MONTH AND p.prior_balance > 0 AND d.loan_id IS NULL
        ),
        parts AS (
            SELECT *, {INCENTIVE_BANDS} AS incentive_band,
                   CASE WHEN is_exit_month AND exit_code = '01' THEN prior_balance ELSE 0 END AS payoff,
                   CASE WHEN NOT is_exit_month AND NOT upb_estimated AND NOT prior_estimated
                             AND r > 0 AND n_left > 0
                        THEN {PARTIAL_SQL}
                        ELSE 0 END AS partial,
                   NOT is_exit_month AND (upb_estimated OR prior_estimated OR r IS NULL OR n_left IS NULL)
                       AS partial_left_out
            FROM performing
        ),
        g AS (
            SELECT COALESCE(CASE WHEN GROUPING(era) = 0 THEN 'era' END,
                            CASE WHEN GROUPING(occupancy) = 0 THEN 'occupancy' END,
                            CASE WHEN GROUPING(loan_purpose) = 0 THEN 'loan_purpose' END,
                            CASE WHEN GROUPING(first_time_buyer) = 0 THEN 'first_time_buyer' END,
                            CASE WHEN GROUPING(incentive_band) = 0 THEN 'incentive_band' END) AS seg,
               GROUPING(month) = 0 AS by_month, month,
               COALESCE(era, occupancy, loan_purpose, first_time_buyer, incentive_band, CAST(month AS VARCHAR)) AS value,
               SUM(prior_balance)::DOUBLE AS opening_balance, SUM(payoff)::DOUBLE AS payoff_balance,
               SUM(partial)::DOUBLE AS partial_prepayment, COUNT(*) FILTER (WHERE partial_left_out) AS pairs_left_out
        FROM parts
        GROUP BY GROUPING SETS ((month), (era), (occupancy), (loan_purpose), (first_time_buyer), (incentive_band),
                               (month, era), (month, occupancy), (month, loan_purpose), (month, first_time_buyer))
        )
        -- era and segments pooled over all months, plus the same by calendar month ("<segment>_by_month")
        SELECT CASE WHEN seg IS NULL THEN 'month' WHEN by_month THEN seg || '_by_month' ELSE seg END AS dimension,
               value, CASE WHEN seg IS NOT NULL AND by_month THEN month END AS calendar_month,
               opening_balance, payoff_balance, partial_prepayment, pairs_left_out
        FROM g
    """


def stage_quarters(con, quarters: list[str], rate_sql: str) -> None:
    # Stage loan events, vintage summaries, hazard moves and prepayment parts one acquisition quarter at a time
    # Run in autocommit mode and drop per-quarter temp tables every iteration so memory stays bounded
    cleanup_staging(con)
    con.execute("CREATE TEMP TABLE stage_max_period (max_period DATE)")
    con.execute("CREATE TEMP TABLE stage_event_counts (event VARCHAR, cnt BIGINT)")
    con.execute(
        "CREATE TEMP TABLE stage_vintage_q (origination_quarter VARCHAR, start DATE, loans BIGINT, balance DOUBLE)"
    )
    con.execute(
        "CREATE TEMP TABLE stage_vintage_d "
        "(origination_quarter VARCHAR, mob BIGINT, defaults BIGINT, bal DOUBLE, orig_bal DOUBLE)"
    )
    con.execute(
        "CREATE TEMP TABLE stage_risk_moves "
        "(dimension VARCHAR, value VARCHAR, mob BIGINT, enter BIGINT, leave BIGINT, d BIGINT, p BIGINT)"
    )

    dim_case = (
        "CASE WHEN GROUPING(era) = 0 THEN 'era' "
        "WHEN GROUPING(occupancy) = 0 THEN 'occupancy' "
        "WHEN GROUPING(loan_purpose) = 0 THEN 'loan_purpose' "
        "WHEN GROUPING(first_time_buyer) = 0 THEN 'first_time_buyer' "
        "ELSE 'all' END"
    )
    val_case = (
        "CASE WHEN GROUPING(era) = 0 THEN era "
        "WHEN GROUPING(occupancy) = 0 THEN occupancy "
        "WHEN GROUPING(loan_purpose) = 0 THEN loan_purpose "
        "WHEN GROUPING(first_time_buyer) = 0 THEN first_time_buyer "
        "ELSE 'all' END"
    )

    for i, quarter in enumerate(quarters):
        q = quarter.replace("'", "''")
        for tbl in ("q_loans", "q_eps", "q_def_months", "q_loan_events"):
            con.execute(f"DROP TABLE IF EXISTS {tbl}")

        con.execute(
            f"""
            CREATE TEMP TABLE q_loans AS
            SELECT loan_id, origination_month, era, orig_upb::DOUBLE AS orig_upb,
                   YEAR(origination_month) || 'Q' || QUARTER(origination_month) AS origination_quarter,
                   COALESCE(occupancy_label, 'blank') AS occupancy,
                   COALESCE(loan_purpose_label, 'blank') AS loan_purpose,
                   COALESCE(NULLIF(TRIM(first_time_buyer), ''), 'blank') AS first_time_buyer,
                   note_rate
            FROM loans_clean
            WHERE acquisition_quarter = '{q}'
            """
        )
        con.execute(
            f"""
            CREATE TEMP TABLE q_eps AS
            SELECT loan_id, episode_number, default_month, balance_at_default, end_month
            FROM default_episodes
            WHERE acquisition_quarter = '{q}' AND version = 'adjusted'
            """
        )
        missing_ep = con.execute(
            "SELECT COUNT(*) FROM q_eps e LEFT JOIN q_loans l USING (loan_id) WHERE l.loan_id IS NULL"
        ).fetchone()[0]
        if missing_ep:
            raise RuntimeError(f"default_episodes quarter {quarter} has {missing_ep} rows missing from loans_clean")

        con.execute(
            """
            CREATE TEMP TABLE q_def_months AS
            SELECT DISTINCT loan_id, CAST(r AS DATE) AS pm
            FROM q_eps, range(default_month, end_month + INTERVAL 1 MONTH, INTERVAL 1 MONTH) t(r)
            WHERE default_month IS NOT NULL AND end_month >= default_month
            """
        )
        con.execute(
            f"""
            CREATE TEMP TABLE q_loan_events AS
            WITH seen AS (
                SELECT loan_id, MIN(reporting_period) AS first_month, MAX(reporting_period) AS last_month,
                       MIN(reporting_period) FILTER (WHERE is_exit_month AND exit_code = '01') AS payoff_month,
                       COUNT(*) <> COUNT(DISTINCT reporting_period) AS has_dup
                FROM loan_months_clean
                WHERE acquisition_quarter = '{q}'
                GROUP BY 1
            ),
            first_default AS (
                SELECT loan_id, default_month, balance_at_default
                FROM q_eps
                WHERE episode_number = 1
            )
            SELECT l.loan_id, l.origination_month, l.era, l.orig_upb, l.origination_quarter,
                   l.occupancy, l.loan_purpose, l.first_time_buyer,
                   DATEDIFF('month', l.origination_month, s.first_month) AS first_mob,
                   DATEDIFF('month', l.origination_month, d.default_month) AS default_mob,
                   d.balance_at_default,
                   CASE WHEN d.default_month IS NOT NULL AND d.default_month <= COALESCE(s.payoff_month, d.default_month)
                        THEN 'default'
                        WHEN s.payoff_month IS NOT NULL THEN 'prepayment' ELSE 'censored' END AS event,
                   DATEDIFF('month', l.origination_month,
                            LEAST(COALESCE(d.default_month, s.last_month), COALESCE(s.payoff_month, s.last_month),
                                  s.last_month)) AS end_mob,
                   s.last_month, s.has_dup, l.loan_id IS NULL AS missing_loan
            FROM seen s
            LEFT JOIN q_loans l USING (loan_id)
            LEFT JOIN first_default d USING (loan_id)
            """
        )
        missing_lm, dup_lm = con.execute(
            "SELECT COUNT(*) FILTER (WHERE missing_loan), COUNT(*) FILTER (WHERE has_dup) FROM q_loan_events"
        ).fetchone()
        if missing_lm:
            raise RuntimeError(f"loan_months_clean quarter {quarter} has {missing_lm} loans missing from loans_clean")
        if dup_lm:
            raise RuntimeError(f"loan_months_clean quarter {quarter} has {dup_lm} loans with duplicate reporting_period")

        con.execute("INSERT INTO stage_max_period SELECT MAX(last_month) FROM q_loan_events")
        con.execute("INSERT INTO stage_event_counts SELECT event, COUNT(*)::BIGINT FROM q_loan_events GROUP BY 1")
        con.execute(
            """
            INSERT INTO stage_vintage_q
            SELECT origination_quarter, MIN(origination_month) AS start,
                   COUNT(*)::BIGINT AS loans, SUM(orig_upb)::DOUBLE AS balance
            FROM q_loan_events
            GROUP BY 1
            """
        )
        con.execute(
            """
            INSERT INTO stage_vintage_d
            SELECT origination_quarter, default_mob AS mob,
                   COUNT(*)::BIGINT AS defaults, SUM(balance_at_default)::DOUBLE AS bal,
                   SUM(orig_upb)::DOUBLE AS orig_bal
            FROM q_loan_events
            WHERE default_mob IS NOT NULL
            GROUP BY 1, 2
            """
        )
        con.execute(
            f"""
            INSERT INTO stage_risk_moves
            WITH ends AS (
                SELECT era, occupancy, loan_purpose, first_time_buyer, first_mob, end_mob, event
                FROM q_loan_events
                WHERE end_mob >= first_mob
            )
            SELECT {dim_case} AS dimension, {val_case} AS value,
                   first_mob AS mob, COUNT(*)::BIGINT AS enter, 0::BIGINT AS leave, 0::BIGINT AS d, 0::BIGINT AS p
            FROM ends
            GROUP BY GROUPING SETS (
                (first_mob), (era, first_mob), (occupancy, first_mob),
                (loan_purpose, first_mob), (first_time_buyer, first_mob)
            )
            UNION ALL
            SELECT {dim_case} AS dimension, {val_case} AS value,
                   end_mob + 1 AS mob, 0::BIGINT, COUNT(*)::BIGINT, 0::BIGINT, 0::BIGINT
            FROM ends
            GROUP BY GROUPING SETS (
                (end_mob), (era, end_mob), (occupancy, end_mob),
                (loan_purpose, end_mob), (first_time_buyer, end_mob)
            )
            UNION ALL
            SELECT {dim_case} AS dimension, {val_case} AS value,
                   end_mob AS mob, 0::BIGINT, 0::BIGINT,
                   COUNT(*) FILTER (WHERE event = 'default')::BIGINT,
                   COUNT(*) FILTER (WHERE event = 'prepayment')::BIGINT
            FROM ends
            GROUP BY GROUPING SETS (
                (end_mob), (era, end_mob), (occupancy, end_mob),
                (loan_purpose, end_mob), (first_time_buyer, end_mob)
            )
            """
        )

        parts_sql = prepayment_parts_sql(quarter, rate_sql)
        if i == 0:
            con.execute("CREATE TEMP TABLE stage_prepay_parts AS " + parts_sql + " LIMIT 0")
        con.execute("INSERT INTO stage_prepay_parts " + parts_sql)

    for tbl in ("q_loans", "q_eps", "q_def_months", "q_loan_events"):
        con.execute(f"DROP TABLE IF EXISTS {tbl}")


def build_vintage_curves(con) -> None:
    # Cumulative share of each origination quarter's loans (and balance) that has defaulted by each month on book
    con.execute(
        """
        CREATE OR REPLACE TABLE vintage_default_curves AS
        WITH q AS (
            SELECT origination_quarter, MIN(start) AS start, SUM(loans)::BIGINT AS loans,
                   SUM(balance)::DOUBLE AS balance
            FROM stage_vintage_q GROUP BY 1
        ),
        grid AS (
            SELECT q.*, mob FROM q,
                 range(0, DATEDIFF('month', q.start, (SELECT MAX(max_period) FROM stage_max_period)) + 1) t(mob)
        ),
        d AS (
            SELECT origination_quarter, mob, SUM(defaults)::BIGINT AS defaults,
                   SUM(bal)::DOUBLE AS bal, SUM(orig_bal)::DOUBLE AS orig_bal
            FROM stage_vintage_d GROUP BY 1, 2
        )
        SELECT g.origination_quarter, g.mob AS months_on_book, g.loans, g.balance AS orig_balance,
               SUM(COALESCE(d.defaults, 0)) OVER w AS cumulative_defaults,
               SUM(COALESCE(d.defaults, 0)) OVER w / g.loans AS cumulative_default_rate,
               -- balance at default over original balance: exposure at default, reduced by amortisation
               SUM(COALESCE(d.bal, 0)) OVER w / g.balance AS cumulative_default_rate_balance,
               -- original balance of the loans that defaulted: balance-weighted incidence
               SUM(COALESCE(d.orig_bal, 0)) OVER w / g.balance AS cumulative_default_rate_orig_balance
        FROM grid g LEFT JOIN d ON d.origination_quarter = g.origination_quarter AND d.mob = g.mob
        WINDOW w AS (PARTITION BY g.origination_quarter ORDER BY g.mob)
        """
    )


def build_hazards_and_cif(con) -> None:
    # monthly_hazards: default and prepayment rates of loans still performing, by origination era and segment
    # Descriptive: pooled over outcomes up to the data cut, so not usable as features for earlier loan-months
    # competing_risk_curves: Aalen-Johansen cumulative incidence by months on book and origination era
    hazards = con.execute(
        """
        WITH by_mob AS (
            SELECT dimension, value, mob,
                   SUM(enter) AS enter, SUM(leave) AS leave, SUM(d) AS d, SUM(p) AS p
            FROM stage_risk_moves
            GROUP BY 1, 2, 3
        )
        SELECT dimension, value, mob AS months_on_book,
               SUM(enter - leave) OVER (PARTITION BY dimension, value ORDER BY mob) AS at_risk,
               d AS defaults, p AS prepayments
        FROM by_mob
        ORDER BY CASE dimension
                     WHEN 'all' THEN 0 WHEN 'era' THEN 1 WHEN 'occupancy' THEN 2
                     WHEN 'loan_purpose' THEN 3 WHEN 'first_time_buyer' THEN 4 END,
                 value, mob
        """
    ).df()
    hazards = hazards[hazards["at_risk"] > 0]
    hazards["default_rate"] = hazards["defaults"] / hazards["at_risk"]
    hazards["prepayment_rate"] = hazards["prepayments"] / hazards["at_risk"]
    con.execute("CREATE OR REPLACE TABLE monthly_hazards AS SELECT * FROM hazards")

    curves = []
    for (dimension, value), g in hazards[hazards["dimension"].isin(["all", "era"])].groupby(["dimension", "value"]):
        g = g.sort_values("months_on_book")
        cif_d, cif_p = aalen_johansen(g["at_risk"].to_numpy(float), g["defaults"].to_numpy(float),
                                      g["prepayments"].to_numpy(float))
        curves.append(pd.DataFrame({"era": value, "months_on_book": g["months_on_book"].to_numpy(),
                                    "cif_default": cif_d, "cif_prepayment": cif_p}))
    cif = pd.concat(curves, ignore_index=True)
    con.execute("CREATE OR REPLACE TABLE competing_risk_curves AS SELECT * FROM cif")


def build_prepayment_speeds(con) -> None:
    # Add the per-quarter sums, then SMM = amount / opening balance and CPR = 1 - (1 - SMM)^12
    # Expected life: months until prepayment at that speed alone (no amortisation), capped at 30 years
    con.execute(
        f"""
        CREATE OR REPLACE TABLE prepayment_speeds AS
        WITH s AS (
            SELECT dimension, value, calendar_month, SUM(opening_balance) AS opening_balance,
                   SUM(payoff_balance) AS payoff_balance,
                   SUM(partial_prepayment) AS partial_prepayment, SUM(pairs_left_out) AS pairs_left_out
            FROM stage_prepay_parts GROUP BY 1, 2, 3
        ),
        r AS (
            SELECT *, payoff_balance / opening_balance AS smm_full, partial_prepayment / opening_balance AS smm_partial,
                   (payoff_balance + partial_prepayment) / opening_balance AS smm
            FROM s
        )
        SELECT *, 1 - POWER(1 - smm_full, 12) AS cpr_full, 1 - POWER(1 - smm, 12) AS cpr,
               CASE WHEN smm > 0 THEN (1 - POWER(1 - smm, {MAX_LIFE_MONTHS})) / smm ELSE {MAX_LIFE_MONTHS} END
                   AS expected_life_months
        FROM r ORDER BY dimension, value, calendar_month
        """
    )


def run_checks(con, checks: Checks, quarters: list[str]) -> None:
    # Curves never fall; CIF default + CIF prepayment <= 1; SMM between 0 and 1;
    # final vintage defaults equal a direct count of first default episodes per origination quarter
    falls = con.execute(
        """
        SELECT
          (SELECT COUNT(*) FROM (SELECT cumulative_default_rate - LAG(cumulative_default_rate) OVER
               (PARTITION BY origination_quarter ORDER BY months_on_book) AS step FROM vintage_default_curves)
           WHERE step < 0),
          (SELECT COUNT(*) FROM (SELECT cif_default - LAG(cif_default) OVER w AS a,
                                        cif_prepayment - LAG(cif_prepayment) OVER w AS b
                                 FROM competing_risk_curves WINDOW w AS (PARTITION BY era ORDER BY months_on_book))
           WHERE a < -1e-12 OR b < -1e-12)
        """
    ).fetchone()
    checks.add("cumulative_curves_never_fall", falls == (0, 0),
               f"vintage_steps_down={falls[0]}, cif_steps_down={falls[1]}")
    over = con.execute("SELECT MAX(cif_default + cif_prepayment) FROM competing_risk_curves").fetchone()[0]
    checks.add("cif_default_plus_prepayment_at_most_1", over <= 1 + 1e-12, f"largest_sum={over:.4f}")
    bad_smm, rows, left_out = con.execute(
        "SELECT COUNT(*) FILTER (WHERE smm IS NULL OR smm < 0 OR smm > 1 OR smm_full < 0 OR smm_partial < 0), "
        "COUNT(*), MAX(pairs_left_out) FILTER (WHERE dimension = 'era') FROM prepayment_speeds"
    ).fetchone()
    checks.add("smm_between_0_and_1", bad_smm == 0 and rows > 0,
               f"rows_outside={bad_smm} (all rows={rows:,}; loan-months left out of partial prepayment "
               f"for an estimated balance or missing rate/term, largest era={left_out:,})")

    # Recompute first adjusted default episodes per origination quarter one acquisition quarter at a time
    # Verify summed episode count equals whole-table episode count so no episode crosses quarters
    stored = dict(
        con.execute("SELECT origination_quarter, MAX(cumulative_defaults) FROM vintage_default_curves GROUP BY 1").fetchall()
    )
    ep_counts: dict[str, int] = {}
    counted_episodes = 0
    for quarter in quarters:
        q = quarter.replace("'", "''")
        q_rows = con.execute(
            f"""
            SELECT YEAR(l.origination_month) || 'Q' || QUARTER(l.origination_month) AS origination_quarter,
                   COUNT(*) AS n
            FROM default_episodes e
            JOIN loans_clean l ON l.loan_id = e.loan_id AND l.acquisition_quarter = '{q}'
            WHERE e.acquisition_quarter = '{q}' AND e.version = 'adjusted' AND e.episode_number = 1
            GROUP BY 1
            """
        ).fetchall()
        for oq, n in q_rows:
            ep_counts[oq] = ep_counts.get(oq, 0) + int(n)
            counted_episodes += int(n)
    total_episodes = con.execute(
        "SELECT COUNT(*) FROM default_episodes WHERE version = 'adjusted' AND episode_number = 1"
    ).fetchone()[0]
    mismatch = sum(
        1 for oq in set(stored) | set(ep_counts)
        if int(stored.get(oq) or 0) != ep_counts.get(oq, 0)
    ) + (0 if counted_episodes == total_episodes else 1)
    checks.add("vintage_defaults_match_episodes", mismatch == 0, f"quarters_differing={mismatch}")


def write_outputs(con, output_dir: Path, sample: bool) -> list[Path]:
    # Four CSVs and two charts: cumulative default by origination year, CPR by month with eras shaded
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in ("vintage_default_curves", "monthly_hazards", "competing_risk_curves", "prepayment_speeds"):
        path = output_dir / f"{table}.csv"
        con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
        paths.append(path)

    rows = con.execute(
        """
        WITH reach AS (  -- a year is drawn only as far as every one of its quarters has been observed
            SELECT LEFT(origination_quarter, 4)::INT AS y, MIN(max_mob) AS max_mob
            FROM (SELECT origination_quarter, MAX(months_on_book) AS max_mob FROM vintage_default_curves GROUP BY 1)
            GROUP BY 1
        )
        SELECT v.y, months_on_book, SUM(cumulative_defaults) / SUM(loans) AS rate
        FROM (SELECT LEFT(origination_quarter, 4)::INT AS y, * FROM vintage_default_curves) v JOIN reach USING (y)
        WHERE months_on_book <= LEAST(120, max_mob) GROUP BY 1, 2 ORDER BY 1, 2
        """
    ).fetchall()
    fig, ax = plt.subplots(figsize=(12, 6))
    cmap = plt.get_cmap("viridis")
    years = sorted({r[0] for r in rows})
    for i, y in enumerate(years):
        pts = [(m, 100 * r) for yy, m, r in rows if yy == y]
        colour = "#c53030" if 2005 <= y <= 2008 else cmap(i / max(len(years) - 1, 1))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, lw=2.2 if 2005 <= y <= 2008 else 1)
        ax.annotate(str(y), (pts[-1][0], pts[-1][1]), fontsize=7, color=colour)
    ax.set_xlabel("Months on book")
    ax.set_ylabel("Cumulative default rate (% of loans)")
    at60 = {y: r for y, m, r in rows if m == 60}
    top = max(at60, key=at60.get) if at60 else None
    lead = (f"Highest default by 60 months on book: {top} vintage ({100 * at60[top]:.1f}%; 2005-2008 in red)"
            if top else "Vintages 2005-2008 in red")
    ax.set_title(f"{lead}\n"
                 f"Cumulative default rate by origination year, first 10 years ({'sample' if sample else 'full'} "
                 "database)", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart1 = output_dir / "cumulative_default_by_vintage.png"
    fig.savefig(chart1, dpi=150)
    plt.close(fig)

    rows = con.execute(
        "SELECT value::DATE, cpr, cpr_full FROM prepayment_speeds WHERE dimension = 'month' ORDER BY 1"
    ).fetchall()
    eras = sorted(((n, b) for n, b in settings()["eras"].items() if n != "reference_era"), key=lambda e: e[1][0])
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (name, (start, end)) in enumerate(eras):
        ax.axvspan(date(start, 1, 1), date(end, 12, 31), color="#edf2f7" if i % 2 else "#f7fafc")
        ax.text(date(start, 3, 1), 0.98, name, transform=ax.get_xaxis_transform(), fontsize=8, va="top")
    smooth = pd.Series([100 * r[1] for r in rows]).rolling(12, min_periods=1).mean()
    ax.plot([r[0] for r in rows], [100 * r[1] for r in rows], color="#a0aec0", lw=0.8, label="Monthly CPR")
    ax.plot([r[0] for r in rows], smooth, color="#2b6cb0", lw=2, label="12-month average")
    ax.set_ylabel("CPR (% of balance a year)")
    peak = int(smooth.idxmax())
    ax.set_title(f"12-month average CPR peaks at {smooth[peak]:.0f}% in {rows[peak][0]:%Y-%m}\n"
                 f"Conditional prepayment rate, full and partial ({'sample' if sample else 'full'} database)",
                 loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    chart2 = output_dir / "prepayment_speed_by_era.png"
    fig.savefig(chart2, dpi=150)
    plt.close(fig)
    return paths + [chart1, chart2]


def main() -> None:
    # Known-answer test first, stage per-quarter work in autocommit mode, then build and check in one transaction
    # A failed check rolls back so the earlier tables stay in place, and cleanup drops staged tables either way
    args = parse_args()
    checks = Checks()
    cut = date.fromisoformat(settings()["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    known_answer_test(checks)
    con = connect(sample=args.sample, read_only=False)
    try:
        quarters = load_quarters(con, cut)
        rate_sql = build_rate_lookup_sql(con)
        stage_quarters(con, quarters, rate_sql)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_vintage_curves(con)
            build_hazards_and_cif(con)
            build_prepayment_speeds(con)
            ev = dict(con.execute("SELECT event, SUM(cnt)::BIGINT FROM stage_event_counts GROUP BY 1").fetchall())
            cif = con.execute(
                "SELECT cif_default, cif_prepayment FROM competing_risk_curves WHERE era = 'all' "
                "AND months_on_book = 60").fetchone()
            cpr = dict(con.execute("SELECT value, cpr FROM prepayment_speeds WHERE dimension = 'era'").fetchall())
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Control totals: first events default={ev.get('default', 0):,}, prepayment={ev.get('prepayment', 0):,}, "
                  f"censored={ev.get('censored', 0):,}; at 60 months on book CIF default={cif[0]:.2%}, "
                  f"prepayment={cif[1]:.2%}; CPR by era: " + ", ".join(f"{k}={v:.1%}" for k, v in cpr.items()))
            run_checks(con, checks, quarters)
            checks.finish()
            record_run(con, "1.18", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        cleanup_staging(con)
        for path in write_outputs(con, output_dir, args.sample):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        try:
            cleanup_staging(con)
        finally:
            con.close()


if __name__ == "__main__":
    main()
