import argparse
from datetime import date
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
import pandas as pd

from residential_mortgages.shared import Checks, connect, record_run, settings

CYCLE_PEAK_YEARS = (2004, 2009)  # the 2006-2012 house price cycle peaked inside these years
CYCLE_TROUGH_END = 2014
OTHER_FALL = 0.10


def ltv_band_sql(expr: str) -> str:
    # Map a current LTV expression into the six reporting bands used by current_ltv_book
    # Substitute the expression into the standard LTV band thresholds
    return (
        f"CASE WHEN ({expr}) <= 60 THEN '1: <=60' "
        f"WHEN ({expr}) <= 80 THEN '2: 60-80' "
        f"WHEN ({expr}) <= 90 THEN '3: 80-90' "
        f"WHEN ({expr}) <= 100 THEN '4: 90-100' "
        f"WHEN ({expr}) <= 120 THEN '5: 100-120' "
        f"ELSE '6: >120' END"
    )


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.19 current LTV")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def load_quarters(con, cut: date) -> list[str]:
    # Validate whole-table quarters, key integrity, and cut-date bounds before per-quarter work
    # Check non-blank valid quarters and null keys before any date filter across all source tables
    quarters = [r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM loans ORDER BY 1").fetchall()]
    bad_loans_q = [q for q in quarters if q is None or not str(q).strip()]
    if bad_loans_q:
        raise RuntimeError(f"loans contains blank acquisition_quarter values: {bad_loans_q}")
    known = set(quarters)

    lc_stats = con.execute(
        "SELECT acquisition_quarter, COUNT(*) FILTER (WHERE loan_id IS NULL) FROM loans_clean GROUP BY 1"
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
    if sum(n for _, n, _ in lm_stats):
        raise RuntimeError("loan_months_clean contains NULL loan_id or reporting_period values")
    over_cut = [(q, mx) for q, _, mx in lm_stats if mx is not None and mx > cut]
    if over_cut:
        raise RuntimeError(f"loan_months_clean contains rows after data_cut_month {cut}: {over_cut}")

    for table in ("default_episodes", "workout_cash_flows"):
        stats = con.execute(
            f"SELECT acquisition_quarter, COUNT(*) FILTER (WHERE loan_id IS NULL) FROM {table} GROUP BY 1"
        ).fetchall()
        bad_q = [q for q, _ in stats if q is None or not str(q).strip() or q not in known]
        if bad_q:
            raise RuntimeError(f"{table} contains blank or unknown acquisition_quarter values: {bad_q}")
        if sum(n for _, n in stats):
            raise RuntimeError(f"{table} contains NULL loan_id values")

    dup_hpi = con.execute(
        "SELECT COUNT(*) - COUNT(DISTINCT (state, period)) FROM state_house_prices_monthly"
    ).fetchone()[0]
    if dup_hpi:
        raise RuntimeError(f"state_house_prices_monthly contains {dup_hpi} duplicate (state, period) rows")
    return quarters


def cleanup_staging(con) -> None:
    # Remove per-quarter temporary tables and cross-quarter staging tables
    # Safe to call in autocommit mode before staging, after commit, or on failure
    for table in (
        "q_loans",
        "q_scan",
        "q_seen",
        "q_def",
        "q_def_months",
        "q_exit",
        "stage_ltv_at_default",
        "stage_ltv_at_exit",
        "stage_book_parts",
        "stage_quarter_checks",
        "stage_picks",
    ):
        con.execute(f"DROP TABLE IF EXISTS {table}")


def stage_quarters(con, quarters: list[str]) -> None:
    # Stage key-date LTV tables, quarter-end book parts, and check metrics one acquisition quarter at a time
    # Run in autocommit mode and drop per-quarter temp tables every iteration so memory stays flat
    cleanup_staging(con)
    con.execute(
        """
        CREATE OR REPLACE TABLE stage_ltv_at_default (
            loan_id VARCHAR,
            episode_number INTEGER,
            default_month DATE,
            trigger VARCHAR,
            balance_at_default DOUBLE,
            indexed_property_value DOUBLE,
            downward_property_value DOUBLE,
            current_ltv_indexed DOUBLE,
            current_ltv_downward DOUBLE,
            current_ltv_known DOUBLE
        )
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE stage_ltv_at_exit (
            loan_id VARCHAR,
            exit_code VARCHAR,
            exit_month DATE,
            disposition_month DATE,
            upb_at_removal DOUBLE,
            origination_value DOUBLE,
            disposition_value_status VARCHAR,
            indexed_value_at_exit DOUBLE,
            indexed_value_at_disposition DOUBLE,
            current_ltv_indexed_at_exit DOUBLE
        )
        """
    )
    con.execute(
        "CREATE TEMP TABLE stage_book_parts "
        "(month DATE, measure VARCHAR, ltv_band VARCHAR, loans BIGINT, balance DOUBLE, neg_balance DOUBLE)"
    )
    con.execute(
        "CREATE TEMP TABLE stage_quarter_checks "
        "(quarter VARCHAR, bad_value BIGINT, loans_with_ltv BIGINT, wrong_way BIGINT, at_orig BIGINT, "
        "worst_orig_diff DOUBLE, no_index BIGINT, ltv_rows BIGINT, all_months BIGINT)"
    )
    con.execute("CREATE TEMP TABLE stage_picks (kind VARCHAR, loan_id VARCHAR, index_state VARCHAR)")

    band_indexed = ltv_band_sql("current_ltv_indexed")
    band_downward = ltv_band_sql("current_ltv_downward")

    for quarter in quarters:
        q = quarter.replace("'", "''")
        for tbl in ("q_loans", "q_scan", "q_seen", "q_def", "q_def_months", "q_exit"):
            con.execute(f"DROP TABLE IF EXISTS {tbl}")

        # Pre-join origination HPI onto this quarter's loans so the monthly pass only joins reporting HPI
        # Keep all quarter loans here to catch any monthly row missing from loans_clean
        con.execute(
            f"""
            CREATE TEMP TABLE q_loans AS
            SELECT l.loan_id,
                   l.origination_month,
                   l.orig_ltv,
                   l.orig_upb::DOUBLE AS orig_upb,
                   CASE WHEN l.orig_ltv > 0 THEN l.orig_upb::DOUBLE / (l.orig_ltv / 100.0) END AS origination_value,
                   COALESCE(s.state, 'US') AS index_state,
                   s.state IS NULL AS is_territory,
                   ho.house_price_index_sa AS ho_idx,
                   ho.house_price_index_known_sa AS ho_known_idx,
                   ho.period IS NOT NULL AS has_ho_row
            FROM loans_clean l
            LEFT JOIN (SELECT DISTINCT state FROM state_house_prices_monthly) s
                   ON s.state = l.property_state
            LEFT JOIN state_house_prices_monthly ho
                   ON ho.state = COALESCE(s.state, 'US') AND ho.period = l.origination_month
            WHERE l.acquisition_quarter = '{q}'
            """
        )

        # Collapse this quarter's monthly rows into at most ~3,745 groups for book bands and check totals
        # Non-quarter-end rows share one NULL group key so all check metrics finish in the same single scan
        con.execute(
            f"""
            CREATE TEMP TABLE q_scan AS
            WITH base AS (
                SELECT m.loan_id,
                       m.reporting_period,
                       m.current_upb::DOUBLE AS current_upb,
                       m.is_exit_month,
                       l.loan_id IS NULL AS is_missing_loan,
                       COALESCE(l.orig_ltv > 0, FALSE) AS has_ltv,
                       l.is_territory,
                       l.origination_month,
                       l.orig_ltv,
                       l.orig_upb,
                       l.origination_value,
                       l.origination_value * hm.house_price_index_sa / l.ho_idx AS indexed_property_value,
                       l.origination_value * hm.house_price_index_known_sa / l.ho_known_idx
                           AS indexed_property_value_known,
                       hm.house_price_index_sa >= l.ho_idx AS prices_rose
                FROM loan_months_clean m
                LEFT JOIN q_loans l ON l.loan_id = m.loan_id
                LEFT JOIN state_house_prices_monthly hm
                       ON hm.state = l.index_state AND hm.period = m.reporting_period
                WHERE m.acquisition_quarter = '{q}'
            ),
            calc AS (
                SELECT *,
                       100 * current_upb / indexed_property_value AS current_ltv_indexed,
                       100 * current_upb / LEAST(origination_value, indexed_property_value) AS current_ltv_downward,
                       has_ltv AND MONTH(reporting_period) IN (3, 6, 9, 12) AND NOT is_exit_month AS is_qe
                FROM base
            )
            SELECT CASE WHEN is_qe THEN reporting_period END AS q_month,
                   CASE WHEN is_qe THEN {band_indexed} END AS b_idx,
                   CASE WHEN is_qe THEN {band_downward} END AS b_down,
                   COUNT(*) FILTER (WHERE is_qe)::BIGINT AS qe_loans,
                   SUM(current_upb) FILTER (WHERE is_qe) AS qe_balance,
                   SUM(current_upb) FILTER (WHERE is_qe AND current_ltv_indexed > 100) AS neg_idx_bal,
                   SUM(current_upb) FILTER (WHERE is_qe AND current_ltv_downward > 100) AS neg_down_bal,
                   COUNT(*) FILTER (WHERE is_missing_loan)::BIGINT AS missing_loan,
                   COUNT(*) FILTER (
                       WHERE has_ltv AND prices_rose AND current_ltv_downward < current_ltv_indexed - 1e-9
                   )::BIGINT AS wrong_way,
                   COUNT(*) FILTER (WHERE has_ltv AND reporting_period = origination_month)::BIGINT AS at_orig,
                   MAX(ABS(current_ltv_indexed - orig_ltv * current_upb / orig_upb))
                       FILTER (WHERE has_ltv AND reporting_period = origination_month) AS worst_orig_diff,
                   COUNT(*) FILTER (
                       WHERE has_ltv AND (indexed_property_value IS NULL OR indexed_property_value_known IS NULL)
                   )::BIGINT AS no_index,
                   COUNT(*) FILTER (WHERE has_ltv)::BIGINT AS ltv_rows,
                   COUNT(*)::BIGINT AS all_months,
                   MIN(loan_id) FILTER (
                       WHERE has_ltv AND NOT is_territory
                         AND reporting_period = origination_month + INTERVAL 12 MONTH
                   ) AS min_state_loan_id,
                   MIN(loan_id) FILTER (
                       WHERE has_ltv AND is_territory
                         AND reporting_period = origination_month + INTERVAL 12 MONTH
                   ) AS min_terr_loan_id
            FROM calc
            GROUP BY 1, 2, 3
            """
        )

        missing_loan = con.execute("SELECT COALESCE(SUM(missing_loan), 0) FROM q_scan").fetchone()[0]
        if missing_loan:
            raise RuntimeError(f"loan_months_clean quarter {quarter} has {missing_loan} rows missing from loans_clean")

        # Verify no duplicate (loan_id, reporting_period) in this quarter and capture distinct seen loans
        # Join q_seen with q_loans to count distinct LTV-eligible loans without scanning 3.3B rows globally
        con.execute(
            f"""
            CREATE TEMP TABLE q_seen AS
            SELECT loan_id, COUNT(*) <> COUNT(DISTINCT reporting_period) AS has_dup
            FROM loan_months_clean
            WHERE acquisition_quarter = '{q}'
            GROUP BY 1
            """
        )
        dup_lm = con.execute("SELECT COUNT(*) FILTER (WHERE has_dup) FROM q_seen").fetchone()[0]
        if dup_lm:
            raise RuntimeError(f"loan_months_clean quarter {quarter} has {dup_lm} loans with duplicate reporting_period")

        bad_value, loans_with_ltv = con.execute(
            "SELECT COUNT(*) FILTER (WHERE l.origination_value <= 0 OR l.origination_value IS NULL), COUNT(*) "
            "FROM q_seen s JOIN q_loans l ON l.loan_id = s.loan_id AND l.orig_ltv > 0"
        ).fetchone()

        con.execute(
            """
            INSERT INTO stage_book_parts
            SELECT q_month, 'indexed', b_idx, qe_loans, qe_balance, neg_idx_bal
            FROM q_scan WHERE q_month IS NOT NULL
            UNION ALL
            SELECT q_month, 'downward_only', b_down, qe_loans, qe_balance, neg_down_bal
            FROM q_scan WHERE q_month IS NOT NULL
            """
        )
        con.execute(
            """
            INSERT INTO stage_quarter_checks
            SELECT ?, ?, ?,
                   COALESCE(SUM(wrong_way), 0),
                   COALESCE(SUM(at_orig), 0),
                   MAX(worst_orig_diff),
                   COALESCE(SUM(no_index), 0),
                   COALESCE(SUM(ltv_rows), 0),
                   COALESCE(SUM(all_months), 0)
            FROM q_scan
            """,
            [quarter, bad_value, loans_with_ltv],
        )
        con.execute(
            """
            INSERT INTO stage_picks
            WITH m AS (
                SELECT MIN(min_state_loan_id) AS state_id, MIN(min_terr_loan_id) AS terr_id FROM q_scan
            ),
            u AS (
                SELECT 'state' AS kind, state_id AS loan_id FROM m WHERE state_id IS NOT NULL
                UNION ALL
                SELECT 'territory' AS kind, terr_id AS loan_id FROM m WHERE terr_id IS NOT NULL
            )
            SELECT u.kind, u.loan_id, l.index_state
            FROM u JOIN q_loans l USING (loan_id)
            """
        )

        # Stage LTV at default for this quarter's adjusted episodes
        # Only probe loan_months_clean for (loan_id, default_month) pairs that actually defaulted
        con.execute(
            f"""
            CREATE TEMP TABLE q_def AS
            SELECT loan_id, episode_number, default_month, trigger, balance_at_default
            FROM default_episodes
            WHERE acquisition_quarter = '{q}' AND version = 'adjusted'
            """
        )
        if con.execute("SELECT COUNT(*) FROM q_def").fetchone()[0]:
            missing_ep = con.execute(
                "SELECT COUNT(*) FROM q_def d LEFT JOIN q_loans l USING (loan_id) WHERE l.loan_id IS NULL"
            ).fetchone()[0]
            if missing_ep:
                raise RuntimeError(f"default_episodes quarter {quarter} has {missing_ep} rows missing from loans_clean")
            con.execute(
                f"""
                CREATE TEMP TABLE q_def_months AS
                SELECT DISTINCT m.loan_id, m.reporting_period
                FROM loan_months_clean m
                JOIN q_def d ON d.loan_id = m.loan_id AND d.default_month = m.reporting_period
                WHERE m.acquisition_quarter = '{q}'
                """
            )
            con.execute(
                """
                INSERT INTO stage_ltv_at_default
                SELECT e.loan_id, e.episode_number, e.default_month, e.trigger, e.balance_at_default,
                       v.indexed_property_value,
                       LEAST(v.origination_value, v.indexed_property_value) AS downward_property_value,
                       100 * e.balance_at_default / v.indexed_property_value AS current_ltv_indexed,
                       100 * e.balance_at_default / LEAST(v.origination_value, v.indexed_property_value)
                           AS current_ltv_downward,
                       100 * e.balance_at_default / v.indexed_property_value_known AS current_ltv_known
                FROM q_def e
                LEFT JOIN (
                    SELECT dm.loan_id, dm.reporting_period,
                           l.origination_value,
                           l.origination_value * hm.house_price_index_sa / l.ho_idx AS indexed_property_value,
                           l.origination_value * hm.house_price_index_known_sa / l.ho_known_idx
                               AS indexed_property_value_known
                    FROM q_def_months dm
                    JOIN q_loans l ON l.loan_id = dm.loan_id AND l.orig_ltv > 0
                    LEFT JOIN state_house_prices_monthly hm
                           ON hm.state = l.index_state AND hm.period = dm.reporting_period
                ) v ON v.loan_id = e.loan_id AND v.reporting_period = e.default_month
                """
            )

        # Stage LTV at exit for this quarter's credit exits
        # Join against q_seen and q_loans rather than running DISTINCT over the full monthly view
        con.execute(
            f"""
            CREATE TEMP TABLE q_exit AS
            SELECT loan_id, exit_code, exit_month,
                   CAST(DATE_TRUNC('month', disposition_date) AS DATE) AS disposition_month,
                   upb_at_removal::DOUBLE AS upb_at_removal
            FROM workout_cash_flows
            WHERE acquisition_quarter = '{q}' AND exit_code IN ('02', '03', '09', '15')
            """
        )
        if con.execute("SELECT COUNT(*) FROM q_exit").fetchone()[0]:
            missing_exit = con.execute(
                "SELECT COUNT(*) FROM q_exit w LEFT JOIN q_loans l USING (loan_id) WHERE l.loan_id IS NULL"
            ).fetchone()[0]
            if missing_exit:
                raise RuntimeError(
                    f"workout_cash_flows quarter {quarter} has {missing_exit} rows missing from loans_clean"
                )
            con.execute(
                """
                INSERT INTO stage_ltv_at_exit
                SELECT w.loan_id, w.exit_code, w.exit_month, w.disposition_month, w.upb_at_removal,
                       l.origination_value,
                       CASE WHEN w.disposition_month IS NULL THEN 'no disposition date'
                            WHEN hd.house_price_index_sa IS NULL THEN 'index missing'
                            ELSE 'valued' END AS disposition_value_status,
                       l.origination_value * hx.house_price_index_sa / l.ho_idx AS indexed_value_at_exit,
                       l.origination_value * hd.house_price_index_sa / l.ho_idx AS indexed_value_at_disposition,
                       100 * w.upb_at_removal / (l.origination_value * hx.house_price_index_sa / l.ho_idx)
                           AS current_ltv_indexed_at_exit
                FROM q_exit w
                JOIN q_seen s ON s.loan_id = w.loan_id
                JOIN q_loans l ON l.loan_id = w.loan_id AND l.orig_ltv > 0 AND l.has_ho_row
                LEFT JOIN state_house_prices_monthly hx ON hx.state = l.index_state AND hx.period = w.exit_month
                LEFT JOIN state_house_prices_monthly hd ON hd.state = l.index_state AND hd.period = w.disposition_month
                """
            )

    for tbl in ("q_loans", "q_scan", "q_seen", "q_def", "q_def_months", "q_exit"):
        con.execute(f"DROP TABLE IF EXISTS {tbl}")


def create_ltv_view(con) -> None:
    # Current LTV computed on read: value at origination moved with the state house price index
    # Downward-only value: an analytical, index-based approximation of Basel CRE20.74, not the regulatory value.
    # It lowers the value whenever the index falls; CRE20.74 keeps origination value unless a supervisor requires
    # a downward revision or a property-specific event lowers it, which this data cannot identify
    con.execute(
        """
        CREATE OR REPLACE VIEW loan_months_with_ltv AS
        WITH idx_states AS (SELECT DISTINCT state FROM state_house_prices_monthly),
        loans_v AS (
            SELECT l.loan_id, l.origination_month, l.orig_ltv, l.orig_upb::DOUBLE AS orig_upb,
                   l.orig_upb::DOUBLE / (l.orig_ltv / 100.0) AS origination_value,
                   COALESCE(s.state, 'US') AS index_state
            FROM loans_clean l LEFT JOIN idx_states s ON s.state = l.property_state
            WHERE l.orig_ltv > 0
        ),
        base AS (
            SELECT m.loan_id, m.reporting_period, m.current_upb::DOUBLE AS current_upb, v.index_state,
                   v.origination_month, v.orig_ltv, v.orig_upb, v.origination_value,
                   v.origination_value * hm.house_price_index_sa / ho.house_price_index_sa AS indexed_property_value,
                   v.origination_value * hm.house_price_index_known_sa / ho.house_price_index_known_sa
                       AS indexed_property_value_known,
                   hm.house_price_index_sa >= ho.house_price_index_sa AS prices_rose
            FROM loan_months_clean m
            JOIN loans_v v USING (loan_id)
            LEFT JOIN state_house_prices_monthly hm ON hm.state = v.index_state AND hm.period = m.reporting_period
            LEFT JOIN state_house_prices_monthly ho ON ho.state = v.index_state AND ho.period = v.origination_month
        )
        SELECT *,
               100 * current_upb / indexed_property_value AS current_ltv_indexed,
               LEAST(origination_value, indexed_property_value) AS downward_property_value,
               100 * current_upb / LEAST(origination_value, indexed_property_value) AS current_ltv_downward,
               100 * current_upb / indexed_property_value_known AS current_ltv_known
        FROM base
        """
    )


def build_key_dates(con) -> None:
    # Promote the staged per-quarter key-date LTV tables inside the active transaction
    # Copy from on-disk staging tables so a failed check rolls back cleanly
    con.execute("CREATE OR REPLACE TABLE ltv_at_default AS SELECT * FROM stage_ltv_at_default")
    con.execute("CREATE OR REPLACE TABLE ltv_at_exit AS SELECT * FROM stage_ltv_at_exit")


def build_book(con) -> None:
    # Aggregate staged quarter-end band counts and balances into current_ltv_book
    # Compute balance shares and negative-equity share across bands per month and measure
    con.execute(
        """
        CREATE OR REPLACE TABLE current_ltv_book AS
        WITH agg AS (
            SELECT month, measure, ltv_band,
                   SUM(loans)::BIGINT AS loans,
                   SUM(balance) AS balance,
                   SUM(neg_balance) AS neg_balance
            FROM stage_book_parts
            GROUP BY 1, 2, 3
        )
        SELECT month, measure, ltv_band, loans, balance,
               balance / SUM(balance) OVER (PARTITION BY month, measure) AS balance_share,
               SUM(neg_balance) OVER (PARTITION BY month, measure)
                   / SUM(balance) OVER (PARTITION BY month, measure) AS negative_equity_balance_share
        FROM agg
        ORDER BY 1, 2, 3
        """
    )


def build_peak_to_trough(con) -> None:
    # Per state and US: the 2006-2012 cycle (peak in 2004-2009, trough by 2014) and any other fall over 10%
    # Months to recover = months from the trough until the index is back at the peak (blank if never)
    rows = []
    series = con.execute(
        "SELECT state, period, house_price_index_sa FROM state_house_prices_monthly "
        "WHERE house_price_index_sa IS NOT NULL ORDER BY state, period"
    ).df()
    for state, g in series.groupby("state"):
        g = g.reset_index(drop=True)
        months, idx = list(g["period"]), list(g["house_price_index_sa"])

        def record(kind: str, p: int, t: int) -> None:
            back = next((i for i in range(t, len(idx)) if idx[i] >= idx[p]), None)
            rows.append((state, kind, months[p], idx[p], months[t], idx[t], idx[t] / idx[p] - 1,
                         None if back is None else back - t))

        in_cycle = [i for i, m in enumerate(months) if CYCLE_PEAK_YEARS[0] <= m.year <= CYCLE_PEAK_YEARS[1]]
        p = max(in_cycle, key=lambda i: idx[i])
        after = [i for i in range(p, len(idx)) if months[i].year <= CYCLE_TROUGH_END]
        t = min(after, key=lambda i: idx[i])
        record("2006-2012 cycle", p, t)
        cycle_span = (p, t)
        # Other falls: running peak, fall of more than 10%, trough before prices regain the peak
        peak, i = 0, 1
        while i < len(idx):
            if idx[i] >= idx[peak]:
                peak = i
            elif idx[i] < (1 - OTHER_FALL) * idx[peak]:
                end = next((j for j in range(i, len(idx)) if idx[j] >= idx[peak]), len(idx))
                trough = min(range(i, end), key=lambda j: idx[j])
                if not (cycle_span[0] <= trough <= cycle_span[1] or cycle_span[0] <= peak <= cycle_span[1]):
                    record("other fall over 10%", peak, trough)
                peak, i = end if end < len(idx) else len(idx) - 1, end
            i += 1
    frame = pd.DataFrame(rows, columns=["state", "episode", "peak_month", "peak_index", "trough_month",
                                        "trough_index", "fall", "months_to_recover"])
    con.execute(
        "CREATE OR REPLACE TABLE house_price_peak_to_trough AS SELECT * REPLACE (CAST(peak_month AS DATE) AS peak_month, "
        "CAST(trough_month AS DATE) AS trough_month, CAST(months_to_recover AS INTEGER) AS months_to_recover) "
        "FROM frame ORDER BY state, peak_month"
    )


def run_checks(con, checks: Checks) -> None:
    # Origination value positive; downward LTV >= indexed LTV when prices rose; at origination the indexed
    # LTV equals orig LTV x balance / orig balance; every loan-month has an index; band shares sum to 100%
    bad_value, loans_with_ltv, wrong_way, at_orig, worst, no_index, rows, all_months = con.execute(
        """
        SELECT COALESCE(SUM(bad_value), 0)::BIGINT,
               COALESCE(SUM(loans_with_ltv), 0)::BIGINT,
               COALESCE(SUM(wrong_way), 0)::BIGINT,
               COALESCE(SUM(at_orig), 0)::BIGINT,
               MAX(worst_orig_diff),
               COALESCE(SUM(no_index), 0)::BIGINT,
               COALESCE(SUM(ltv_rows), 0)::BIGINT,
               COALESCE(SUM(all_months), 0)::BIGINT
        FROM stage_quarter_checks
        """
    ).fetchone()
    checks.add("origination_value_positive", bad_value == 0, f"loans={loans_with_ltv:,}, not_positive={bad_value}")
    checks.add("downward_ltv_not_below_indexed_when_prices_rose", wrong_way == 0, f"rows_breaking_rule={wrong_way:,}")
    checks.add("indexed_ltv_at_origination_month", at_orig > 0 and (worst or 0) <= 1e-6,
               f"rows_in_origination_month={at_orig:,}, largest_difference={worst or 0:.1e}")
    checks.add("every_loan_month_has_an_index", no_index == 0 and rows == all_months,
               f"loan_months={rows:,} of {all_months:,}, without_index={no_index}")
    worst_sum = con.execute(
        "SELECT MAX(ABS(s - 1)) FROM (SELECT SUM(balance_share) AS s FROM current_ltv_book GROUP BY month, measure)"
    ).fetchone()[0]
    checks.add("band_shares_sum_to_100", worst_sum <= 1e-9, f"largest_difference={worst_sum:.1e}")
    # Known answer for one loan in an indexed state and one outside the index (territory -> US): value at its
    # 13th month = origination value x index(13th month) / index(origination month), read straight from the index
    picks = con.execute(
        "SELECT kind, arg_min(loan_id, loan_id) AS loan_id, arg_min(index_state, loan_id) AS index_state "
        "FROM stage_picks GROUP BY 1 ORDER BY 1"
    ).fetchall()
    results = []
    for kind, loan, state in picks:
        orig_month, target_month, orig_upb, orig_ltv = con.execute(
            "SELECT origination_month, CAST(origination_month + INTERVAL 12 MONTH AS DATE), "
            "orig_upb::DOUBLE, orig_ltv FROM loans_clean WHERE loan_id = ?",
            [loan],
        ).fetchone()
        got, want = con.execute(
            f"""SELECT v.indexed_property_value,
                      (?::DOUBLE / (?::INTEGER / 100.0))
                      * (SELECT house_price_index_sa FROM state_house_prices_monthly
                         WHERE state = ? AND period = DATE '{target_month:%Y-%m-%d}')
                      / (SELECT house_price_index_sa FROM state_house_prices_monthly
                         WHERE state = ? AND period = DATE '{orig_month:%Y-%m-%d}')
               FROM loan_months_with_ltv v
               WHERE v.loan_id = ? AND v.reporting_period = DATE '{target_month:%Y-%m-%d}'""",
            [orig_upb, orig_ltv, state, state, loan]).fetchone()
        results.append((kind, state, got is not None and want is not None and abs(got - want) <= 1e-6 * want))
    checks.add("known_answer_index_value", all(ok for *_, ok in results) and any(k == "state" for k, *_ in results),
               ", ".join(f"{k} ({st}): {'match' if ok else 'MISMATCH'}" for k, st, ok in results)
               + ("" if any(k == "territory" for k, *_ in results) else "; no territory loan in this database"))
    no_date, failed = con.execute(
        "SELECT COUNT(*) FILTER (WHERE disposition_value_status = 'no disposition date'), "
        "COUNT(*) FILTER (WHERE disposition_value_status = 'index missing') FROM ltv_at_exit").fetchone()
    checks.add("disposition_index_found_when_date_known", failed == 0,
               f"exits_without_disposition_date={no_date}, date_known_but_no_index={failed}")
    # Known answer for the US 2006-2012 cycle, recomputed in SQL apart from the Python loop
    sql_fall, py_fall = con.execute(
        f"""WITH us AS (SELECT period, house_price_index_sa AS i FROM state_house_prices_monthly
                       WHERE state = 'US' AND house_price_index_sa IS NOT NULL),
             pk AS (SELECT arg_max(period, i) AS pm, MAX(i) AS pi FROM us
                    WHERE YEAR(period) BETWEEN {CYCLE_PEAK_YEARS[0]} AND {CYCLE_PEAK_YEARS[1]})
        SELECT (SELECT MIN(i) FROM us, pk WHERE period >= pm AND YEAR(period) <= {CYCLE_TROUGH_END}) / pi - 1,
               (SELECT fall FROM house_price_peak_to_trough WHERE state = 'US' AND episode = '2006-2012 cycle')
        FROM pk""").fetchone()
    checks.add("us_cycle_fall_matches_sql_recompute", abs(sql_fall - py_fall) <= 1e-12,
               f"sql={sql_fall:.4%}, python={py_fall:.4%}")


def write_outputs(con, output_dir: Path, sample: bool) -> list[Path]:
    # CSVs plus two charts: share of balance in negative equity over time, and the 2006-2012 fall by state
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in ("ltv_at_default", "ltv_at_exit", "current_ltv_book", "house_price_peak_to_trough"):
        path = output_dir / f"{table}.csv"
        con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
        paths.append(path)

    rows = con.execute(
        "SELECT month, ANY_VALUE(negative_equity_balance_share), "
        "SUM(balance_share) FILTER (WHERE ltv_band >= '3') FROM current_ltv_book WHERE measure = 'indexed' "
        "GROUP BY 1 ORDER BY 1"
    ).fetchall()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot([r[0] for r in rows], [100 * (r[1] or 0) for r in rows], color="#c53030", lw=2,
            label="Current LTV above 100% (negative equity)")
    ax.plot([r[0] for r in rows], [100 * (r[2] or 0) for r in rows], color="#2b6cb0", lw=1.5,
            label="Current LTV above 80%")
    ax.set_ylabel("% of book balance")
    pk = max(rows, key=lambda r: r[1] or 0)
    ax.set_title(f"Negative equity peaked at {100 * (pk[1] or 0):.1f}% of balance in {pk[0]:%b %Y}; "
                 f"{100 * (rows[-1][1] or 0):.1f}% in {rows[-1][0]:%b %Y}\n"
                 f"Indexed current LTV at quarter ends ({'sample' if sample else 'full'} database)",
                 loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    chart1 = output_dir / "negative_equity_share.png"
    fig.savefig(chart1, dpi=150)
    plt.close(fig)

    rows = con.execute(
        "SELECT state, fall FROM house_price_peak_to_trough WHERE episode = '2006-2012 cycle' ORDER BY fall"
    ).fetchall()
    fig, ax = plt.subplots(figsize=(8, 11))
    ax.barh([r[0] for r in rows], [100 * r[1] for r in rows],
            color=["#1a202c" if r[0] == "US" else "#c53030" if r[1] < -0.3 else "#a0aec0" for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Fall from peak to trough (%)")
    hardest = [r[0] for r in rows if r[0] != "US"][:4]
    ax.set_title(f"{', '.join(hardest[:-1])} and {hardest[-1]} fell hardest\n"
                 "House price index, 2006-2012 cycle (US in black, falls over 30% in red)", loc="left", fontsize=11)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart2 = output_dir / "peak_to_trough_by_state.png"
    fig.savefig(chart2, dpi=150)
    plt.close(fig)
    return paths + [chart1, chart2]


def main() -> None:
    # Stage per-quarter results in autocommit mode, then promote, check, and commit in one transaction
    # A failed staging step or check cleans up staging tables and rolls back so earlier tables stay intact
    args = parse_args()
    checks = Checks()
    cut = date.fromisoformat(settings()["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        quarters = load_quarters(con, cut)
        stage_quarters(con, quarters)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            create_ltv_view(con)
            build_key_dates(con)
            build_book(con)
            build_peak_to_trough(con)
            last = con.execute(
                "SELECT month, ANY_VALUE(negative_equity_balance_share) FROM current_ltv_book "
                "WHERE measure = 'indexed' GROUP BY 1 ORDER BY 1 DESC LIMIT 1").fetchone()
            peak = con.execute(
                "SELECT arg_max(month, s), MAX(s) FROM (SELECT month, ANY_VALUE(negative_equity_balance_share) AS s "
                "FROM current_ltv_book WHERE measure = 'indexed' GROUP BY 1)").fetchone()
            us = con.execute("SELECT peak_month, trough_month, fall, months_to_recover FROM house_price_peak_to_trough "
                             "WHERE state = 'US' AND episode = '2006-2012 cycle'").fetchone()
            med = con.execute("SELECT MEDIAN(current_ltv_indexed), COUNT(*) FROM ltv_at_default").fetchone()
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Control totals: negative equity peak {peak[1]:.1%} at {peak[0]}, now {last[1] or 0:.1%} at "
                  f"{last[0]}; US fall {us[2]:.1%} ({us[0]} to {us[1]}, {us[3]} months to recover); "
                  f"median indexed LTV at default {med[0]:.1f}% over {med[1]:,} episodes")
            run_checks(con, checks)
            checks.finish()
            record_run(con, "1.19", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        for path in write_outputs(con, output_dir, args.sample):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        try:
            cleanup_staging(con)
        finally:
            con.close()


if __name__ == "__main__":
    main()
