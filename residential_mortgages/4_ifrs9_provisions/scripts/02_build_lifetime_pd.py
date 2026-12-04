import argparse
from datetime import date
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(MODULE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

import ecl_common
from residential_mortgages.shared import Checks, check_matches_recompute, connect, record_run, settings

# Term-structure parameters: segment gate, smoothing window, hazard floor and cap, expected life, solver
# Kept in one block so the README and the printed summary quote the same values
SEGMENT_MIN_DEFAULTS = 300
SMOOTH_HALF_WINDOW = 6
MIN_WINDOW_AT_RISK = 2_000
DEFAULT_HAZARD_FLOOR = 1e-6
HAZARD_CAP_SHARE = ecl_common.HAZARD_CAP_SHARE
MAX_LIFE_MONTHS = 360
MIN_FALLBACK_LIFE_MONTHS = 12
CURVE_MAX_AGE = 720
SCALING_TOLERANCE = 1e-6
BACKTEST_HORIZONS = (24, 36)
BACKTEST_RELATIVE_WARN = 0.25
PYTHON_SPOT_CAP = 2_000

OCCUPANCY_GROUP_SQL = (
    "CASE WHEN {col} IN ('investor', 'second home') THEN 'investor or second home' ELSE 'principal residence' END"
)
STAGING_TABLES = (
    "stage_hazard_events",
    "stage_lifetime_pd_curve",
    "stage_pd_coefficients",
    "stage_book_rows",
    "stage_newton",
    "stage_loan_pd_multiplier",
    "stage_lifetime_pd",
)


def parse_args() -> argparse.Namespace:
    # Choose whether to build the lifetime PD term structure on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 4.2 lifetime PD term structure")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def cleanup_staging(con) -> None:
    # Remove intermediate staging tables left by this or an earlier failed run
    # Drop each one in autocommit mode so no old copies are held
    for tbl in STAGING_TABLES:
        con.execute(f"DROP TABLE IF EXISTS {tbl}")


def to_date(val) -> date:
    # Normalise a DuckDB date return value into a Python date
    # Return date values directly and parse anything else from its ISO text
    return val if isinstance(val, date) else date.fromisoformat(str(val)[:10])


def stage_hazard_events(con, dev_cut: date) -> None:
    # One row per loan: first reported month on book, end month on book and first exit (default, payoff, censored)
    # Restricted to calendar months up to the last development snapshot, one acquisition quarter at a time
    con.execute(
        "CREATE TABLE stage_hazard_events (loan_id VARCHAR, occupancy_group VARCHAR, first_mob BIGINT, "
        "end_mob BIGINT, event VARCHAR)"
    )
    quarters = [r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM loans_clean ORDER BY 1").fetchall()]
    occ = OCCUPANCY_GROUP_SQL.format(col="l.occupancy_label")
    for quarter in quarters:
        q = quarter.replace("'", "''")
        con.execute(
            f"""
            INSERT INTO stage_hazard_events
            WITH seen AS (
                SELECT loan_id, MIN(reporting_period) AS first_month, MAX(reporting_period) AS last_month,
                       MIN(reporting_period) FILTER (WHERE is_exit_month AND exit_code = '01') AS payoff_month
                FROM loan_months_clean
                WHERE acquisition_quarter = '{q}' AND reporting_period <= DATE '{dev_cut}'
                GROUP BY 1
            ),
            first_default AS (
                SELECT loan_id, default_month
                FROM default_episodes
                WHERE acquisition_quarter = '{q}' AND version = 'adjusted' AND episode_number = 1
                  AND default_month <= DATE '{dev_cut}'
            )
            SELECT s.loan_id, {occ},
                   DATEDIFF('month', l.origination_month, s.first_month),
                   DATEDIFF('month', l.origination_month,
                            LEAST(COALESCE(d.default_month, s.last_month), COALESCE(s.payoff_month, s.last_month),
                                  s.last_month)),
                   CASE WHEN d.default_month IS NOT NULL AND d.default_month <= COALESCE(s.payoff_month, d.default_month)
                        THEN 'default'
                        WHEN s.payoff_month IS NOT NULL THEN 'prepayment' ELSE 'censored' END
            FROM seen s
            JOIN loans_clean l USING (loan_id)
            LEFT JOIN first_default d USING (loan_id)
            """
        )


def choose_segments(con) -> bool:
    # Decide whether hazards are split by occupancy or pooled
    # Split only when both occupancy groups have at least SEGMENT_MIN_DEFAULTS development first defaults
    counts = dict(
        con.execute(
            "SELECT occupancy_group, COUNT(*) FROM stage_hazard_events "
            "WHERE event = 'default' AND end_mob >= first_mob GROUP BY 1"
        ).fetchall()
    )
    groups = ("principal residence", "investor or second home")
    return all(int(counts.get(g, 0)) >= SEGMENT_MIN_DEFAULTS for g in groups)


def segment_expr(by_occupancy: bool, col: str) -> str:
    # SQL expression giving the hazard segment of a row
    # Occupancy group when segmented, otherwise the single 'pooled' segment
    return col if by_occupancy else "'pooled'"


def hazard_counts_sql(by_occupancy: bool) -> str:
    # At-risk loans, first defaults and full payoffs by segment and month on book (way 1: entries and exits)
    # A loan is at risk from its first reported month on book to its end month; its exit counts in the end month
    seg = segment_expr(by_occupancy, "occupancy_group")
    return f"""
        WITH e AS (SELECT * FROM stage_hazard_events WHERE end_mob >= first_mob),
        moves AS (
            SELECT {seg} AS segment, first_mob AS mob, COUNT(*) AS enter, 0 AS leave, 0 AS d, 0 AS p FROM e GROUP BY 1, 2
            UNION ALL
            SELECT {seg}, end_mob + 1, 0, COUNT(*), 0, 0 FROM e GROUP BY 1, 2
            UNION ALL
            SELECT {seg}, end_mob, 0, 0, COUNT(*) FILTER (WHERE event = 'default'),
                   COUNT(*) FILTER (WHERE event = 'prepayment')
            FROM e GROUP BY 1, 2
        ),
        by_mob AS (
            SELECT segment, mob, SUM(enter) AS enter, SUM(leave) AS leave, SUM(d) AS d, SUM(p) AS p
            FROM moves GROUP BY 1, 2
        ),
        grid AS (
            SELECT s.segment, t.mob FROM (SELECT DISTINCT segment FROM by_mob) s, range(0, {CURVE_MAX_AGE} + 1) t(mob)
        ),
        running AS (
            -- every month on book of the grid, so months with no entry, exit or event keep the running at-risk count
            SELECT g.segment, g.mob,
                   SUM(COALESCE(b.enter, 0) - COALESCE(b.leave, 0)) OVER (PARTITION BY g.segment ORDER BY g.mob) AS at_risk,
                   COALESCE(b.d, 0) AS d, COALESCE(b.p, 0) AS p
            FROM grid g LEFT JOIN by_mob b ON b.segment = g.segment AND b.mob = g.mob
        )
        SELECT segment, mob::BIGINT AS months_on_book, at_risk::BIGINT AS at_risk, d::BIGINT AS defaults,
               p::BIGINT AS prepayments
        FROM running WHERE at_risk > 0
    """


def hazard_counts_expanded_sql(by_occupancy: bool) -> str:
    # Same counts a second way: expand every loan to one row per month on book at risk and count directly
    # Used only as the independent recompute of hazard_counts_sql
    seg = segment_expr(by_occupancy, "occupancy_group")
    return f"""
        SELECT {seg} AS segment, t.mob::BIGINT AS months_on_book, COUNT(*)::BIGINT AS at_risk,
               COUNT(*) FILTER (WHERE t.mob = end_mob AND event = 'default')::BIGINT AS defaults,
               COUNT(*) FILTER (WHERE t.mob = end_mob AND event = 'prepayment')::BIGINT AS prepayments
        FROM stage_hazard_events, range(first_mob, end_mob + 1) t(mob)
        WHERE end_mob >= first_mob
        GROUP BY 1, 2
    """


def smooth_curve(counts: pd.DataFrame) -> pd.DataFrame:
    # Smoothed default and full-prepayment hazards by month on book 0..CURVE_MAX_AGE for one segment
    # Centred +-6-month window ratio of summed events to summed at-risk; thin tails carry the last reliable value
    mobs = np.arange(CURVE_MAX_AGE + 1)
    c = counts.drop(columns="segment").set_index("months_on_book").reindex(mobs, fill_value=0)
    kernel = np.ones(2 * SMOOTH_HALF_WINDOW + 1)
    win = {k: np.convolve(c[k].to_numpy(float), kernel, mode="same") for k in ("at_risk", "defaults", "prepayments")}
    reliable = win["at_risk"] >= MIN_WINDOW_AT_RISK
    with np.errstate(divide="ignore", invalid="ignore"):
        h_d = pd.Series(np.where(reliable, win["defaults"] / win["at_risk"], np.nan)).ffill().bfill().to_numpy()
        h_p = pd.Series(np.where(reliable, win["prepayments"] / win["at_risk"], np.nan)).ffill().bfill().to_numpy()
        raw_d = np.where(c["at_risk"] > 0, c["defaults"] / c["at_risk"].where(c["at_risk"] > 0), np.nan)
        raw_p = np.where(c["at_risk"] > 0, c["prepayments"] / c["at_risk"].where(c["at_risk"] > 0), np.nan)
    return pd.DataFrame(
        {
            "months_on_book": mobs,
            "at_risk": c["at_risk"].to_numpy(np.int64),
            "defaults": c["defaults"].to_numpy(np.int64),
            "prepayments": c["prepayments"].to_numpy(np.int64),
            "raw_default_rate": raw_d,
            "raw_prepayment_rate": raw_p,
            "window_at_risk": win["at_risk"].astype(np.int64),
            "carried_forward": ~reliable,
            "default_hazard": np.maximum(h_d, DEFAULT_HAZARD_FLOOR),
            "prepayment_hazard": h_p,
        }
    )


def build_curve_and_coefficients(con, by_occupancy: bool) -> pd.DataFrame:
    # Stage the smoothed curve and, per segment and age, the next 12 months' hazards for the 12-month scaling
    # Coefficients hold h1..h12, p1..p12, the multiplier cap keeping each month's hazards below 1, and the baseline 12-month PD
    counts = con.execute(hazard_counts_sql(by_occupancy)).df()
    curves = []
    for seg, g in counts.groupby("segment"):
        cv = smooth_curve(g)
        cv.insert(0, "segment", seg)
        curves.append(cv)
    curve = pd.concat(curves, ignore_index=True)
    con.execute("CREATE TABLE stage_lifetime_pd_curve AS SELECT * FROM curve")

    coef = ecl_common.pd_coefficients_frame(curve, CURVE_MAX_AGE)
    con.execute("CREATE TABLE stage_pd_coefficients AS SELECT * FROM coef")
    return curve


def lifetime_path_sql(snap: date) -> str:
    # Monthly competing-risk path for every performing loan of one snapshot, summed into 12-month and lifetime PDs
    # Loan default hazard = min(m x baseline, cap); S(t) = prod(1 - h_d - h_p); marginal default = S(t - 1) x h_d(t)
    # shortcut: one row per loan per future month (about 250 per loan) is fine on the sample but heavy on a full
    # snapshot of ~20 million loans; if the full run is too slow, split each snapshot by acquisition quarter
    return f"""
        WITH l AS (
            SELECT r.snapshot_month, r.loan_id, r.stage, r.segment, r.age, r.life, u.multiplier AS m
            FROM stage_book_rows r
            JOIN stage_loan_pd_multiplier u ON u.snapshot_month = r.snapshot_month AND u.loan_id = r.loan_id
            WHERE r.snapshot_month = DATE '{snap}'
        ),
        h AS (
            SELECT l.snapshot_month, l.loan_id, t.t, l.life,
                   LEAST(l.m * c.default_hazard, {HAZARD_CAP_SHARE} * (1.0 - c.prepayment_hazard)) AS hd,
                   c.prepayment_hazard AS hp
            FROM l, range(1, GREATEST(l.life, 12) + 1) t(t), stage_lifetime_pd_curve c
            WHERE c.segment = l.segment AND c.months_on_book = l.age + t.t
        ),
        s AS (
            SELECT *, EXP(SUM(LN(1.0 - hd - hp)) OVER w - LN(1.0 - hd - hp)) AS s_prev
            FROM h
            WINDOW w AS (PARTITION BY loan_id ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        )
        SELECT snapshot_month, loan_id,
               SUM(s_prev * hd) FILTER (WHERE t <= 12) AS calibrated_12m_pd,
               SUM(s_prev * hd) FILTER (WHERE t <= LEAST(12, life)) AS pd_12m,
               SUM(s_prev * hd) FILTER (WHERE t <= LEAST(24, life)) AS cumulative_pd_24m,
               SUM(s_prev * hd) FILTER (WHERE t <= LEAST(36, life)) AS cumulative_pd_36m,
               SUM(s_prev * hd) FILTER (WHERE t <= life) AS lifetime_pd,
               SUM(s_prev * hp) FILTER (WHERE t <= life) AS lifetime_prepayment,
               MIN(s_prev * hd) AS smallest_marginal_pd,
               COUNT(*) FILTER (WHERE t <= life) AS months_projected
        FROM s
        GROUP BY 1, 2
    """


def stage_book_and_pds(con, by_occupancy: bool) -> list[date]:
    # Stage every staged loan with its segment, age, expected life and 12-month PIT PD, then solve and project
    # One snapshot at a time: Newton steps re-create a small staging table in autocommit, then the lifetime path is summed
    seg = segment_expr(by_occupancy, OCCUPANCY_GROUP_SQL.format(col="b.occupancy"))
    # Expected life: remaining contractual term; blank remaining term (some modified loans) falls back to original term less age
    con.execute(
        f"""
        CREATE TABLE stage_book_rows AS
        SELECT s.snapshot_month, s.loan_id, s.stage, {seg} AS segment, b.months_on_book AS age,
               LEAST({MAX_LIFE_MONTHS}, COALESCE(b.remaining_term,
                     GREATEST(l.loan_term - b.months_on_book, {MIN_FALLBACK_LIFE_MONTHS})))::INTEGER AS life,
               b.remaining_term IS NULL AS life_from_original_term,
               p.pit_pd::DOUBLE AS pit_pd_12m
        FROM ifrs9_stages s
        JOIN book_snapshots b ON b.snapshot_month = s.snapshot_month AND b.loan_id = s.loan_id
        JOIN loans_clean l ON l.loan_id = s.loan_id
        LEFT JOIN pit_pd p ON p.snapshot_month = s.snapshot_month AND p.loan_id = s.loan_id
        """
    )
    bad = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE stage < 3 AND (pit_pd_12m IS NULL OR pit_pd_12m <= 0 OR pit_pd_12m >= 1)), "
        f"COUNT(*) FILTER (WHERE life < 1 OR age < 0 OR age + GREATEST(life, 12) > {CURVE_MAX_AGE}) FROM stage_book_rows"
    ).fetchone()
    if bad[0] or bad[1]:
        raise ValueError(f"staged loans without a usable 12-month PIT PD={bad[0]}, outside the age/life grid={bad[1]}")

    con.execute(
        "CREATE TABLE stage_loan_pd_multiplier (snapshot_month DATE, loan_id VARCHAR, segment VARCHAR, "
        "months_on_book BIGINT, pit_pd_12m DOUBLE, baseline_12m_pd DOUBLE, multiplier DOUBLE, multiplier_capped BOOLEAN, "
        "newton_steps INTEGER, final_residual DOUBLE)"
    )
    con.execute(
        "CREATE TABLE stage_lifetime_pd (snapshot_month DATE, loan_id VARCHAR, calibrated_12m_pd DOUBLE, pd_12m DOUBLE, "
        "cumulative_pd_24m DOUBLE, cumulative_pd_36m DOUBLE, lifetime_pd DOUBLE, lifetime_prepayment DOUBLE, "
        "smallest_marginal_pd DOUBLE, months_projected BIGINT)"
    )
    snaps = [to_date(r[0]) for r in con.execute("SELECT DISTINCT snapshot_month FROM stage_book_rows ORDER BY 1").fetchall()]
    for snap in snaps:
        ecl_common.solve_pd_multipliers(
            con,
            f"SELECT loan_id, segment, age, pit_pd_12m AS target FROM stage_book_rows "
            f"WHERE snapshot_month = DATE '{snap}' AND stage < 3",
            "stage_pd_coefficients",
        )
        con.execute(
            f"""
            INSERT INTO stage_loan_pd_multiplier
            SELECT DATE '{snap}', loan_id, segment, age, target, base_12m_pd, m, m >= m_cap, steps, resid
            FROM stage_newton
            """
        )
        con.execute(f"INSERT INTO stage_lifetime_pd {lifetime_path_sql(snap)}")
    con.execute("DROP TABLE IF EXISTS stage_newton")
    return snaps


def promote_tables(con) -> None:
    # Create the three result tables from the staged rows inside the transaction
    # Stage 3 (credit-impaired) loans carry PD = 1 for 12 months and life, with no multiplier
    con.execute("CREATE OR REPLACE TABLE lifetime_pd_curve AS SELECT * FROM stage_lifetime_pd_curve ORDER BY segment, months_on_book")
    con.execute("CREATE OR REPLACE TABLE loan_pd_multiplier AS SELECT * FROM stage_loan_pd_multiplier ORDER BY snapshot_month, loan_id")
    con.execute(
        """
        CREATE OR REPLACE TABLE lifetime_pd AS
        SELECT r.snapshot_month, r.loan_id, r.stage, r.segment, r.age AS months_on_book,
               r.life AS expected_life_months, r.life_from_original_term,
               CASE WHEN r.stage = 3 THEN 1.0 ELSE r.pit_pd_12m END AS pit_pd_12m,
               CASE WHEN r.stage = 3 THEN 1.0 ELSE p.calibrated_12m_pd END AS calibrated_12m_pd,
               CASE WHEN r.stage = 3 THEN 1.0 ELSE p.pd_12m END AS pd_12m,
               CASE WHEN r.stage = 3 THEN 1.0 ELSE p.cumulative_pd_24m END AS cumulative_pd_24m,
               CASE WHEN r.stage = 3 THEN 1.0 ELSE p.cumulative_pd_36m END AS cumulative_pd_36m,
               CASE WHEN r.stage = 3 THEN 1.0 ELSE p.lifetime_pd END AS lifetime_pd,
               CASE WHEN r.stage = 3 THEN 0.0 ELSE p.lifetime_prepayment END AS lifetime_prepayment,
               p.smallest_marginal_pd
        FROM stage_book_rows r
        LEFT JOIN stage_lifetime_pd p ON p.snapshot_month = r.snapshot_month AND p.loan_id = r.loan_id
        ORDER BY r.snapshot_month, r.loan_id
        """
    )


def build_backtest(con, dev_cut: date, cut_date: date) -> pd.DataFrame:
    # Predicted vs realised cumulative default at 24 and 36 months for mature development December cohorts
    # Realised = a new adjusted default episode inside the window; interval clustered by loan for the pooled row
    frames = []
    for h in BACKTEST_HORIZONS:
        last_cohort = min(dev_cut, ecl_common.add_months(cut_date, -h))
        per_loan = f"""
            SELECT lp.snapshot_month, lp.loan_id, lp.cumulative_pd_{h}m AS pred,
                   (EXISTS (SELECT 1 FROM default_episodes d
                            WHERE d.loan_id = lp.loan_id AND d.version = 'adjusted'
                              AND d.default_month > lp.snapshot_month
                              AND d.default_month <= lp.snapshot_month + INTERVAL {h} MONTH))::INTEGER AS y
            FROM lifetime_pd lp
            WHERE lp.stage < 3 AND MONTH(lp.snapshot_month) = 12 AND lp.snapshot_month <= DATE '{last_cohort}'
        """
        cohorts = con.execute(
            f"""
            SELECT {h} AS horizon_months, CAST(snapshot_month AS VARCHAR) AS cohort, COUNT(*) AS loans,
                   SUM(y) AS defaults, AVG(pred) AS predicted, AVG(y) AS realised,
                   SQRT(GREATEST(SUM(POWER(y - pred, 2)) - POWER(SUM(y - pred), 2) / COUNT(*), 0.0)) / COUNT(*) AS std_error
            FROM ({per_loan}) GROUP BY snapshot_month ORDER BY snapshot_month
            """
        ).df()
        pooled = con.execute(
            f"""
            WITH r AS ({per_loan}),
            tot AS (SELECT COUNT(*) AS n, AVG(y - pred) AS mean_e, AVG(pred) AS predicted, AVG(y) AS realised,
                           SUM(y) AS defaults FROM r),
            g AS (SELECT loan_id, SUM(y - pred) AS e_sum, COUNT(*) AS n_g FROM r GROUP BY 1)
            SELECT {h}, 'all development cohorts', tot.n, tot.defaults, tot.predicted, tot.realised,
                   SQRT(GREATEST(SUM(POWER(g.e_sum - g.n_g * tot.mean_e, 2)), 0.0)) / tot.n
            FROM g, tot GROUP BY tot.n, tot.mean_e, tot.predicted, tot.realised, tot.defaults
            """
        ).fetchall()
        frames.append(cohorts)
        frames.append(pd.DataFrame(pooled, columns=cohorts.columns))
    bt = pd.concat(frames, ignore_index=True)
    bt["difference"] = bt["realised"] - bt["predicted"]
    bt["ci_low"] = bt["difference"] - 1.96 * bt["std_error"]
    bt["ci_high"] = bt["difference"] + 1.96 * bt["std_error"]
    bt["relative_gap"] = bt["difference"] / bt["predicted"]
    bt["within_25pct"] = bt["relative_gap"].abs() <= BACKTEST_RELATIVE_WARN
    bt["zero_inside_ci"] = (bt["ci_low"] <= 0) & (bt["ci_high"] >= 0)
    return bt


def run_checks(con, checks: Checks, by_occupancy: bool, bt: pd.DataFrame) -> None:
    # Known-answer tests, hazard recompute, keys both ways, scaling, bounds, Python path recompute, back-test
    # Each check recomputes from source rows or a separate calculation rather than re-reading its own totals
    for name, ok, detail in ecl_common.run_self_tests():
        checks.add(name, ok, detail)

    check_matches_recompute(
        con, checks, "development_hazard_counts_second_way_recompute",
        f"SELECT segment, months_on_book, at_risk, defaults, prepayments FROM lifetime_pd_curve WHERE at_risk > 0",
        hazard_counts_expanded_sql(by_occupancy),
    )

    k = con.execute(
        """
        SELECT (SELECT COUNT(*) FROM lifetime_pd), (SELECT COUNT(*) FROM ifrs9_stages),
               (SELECT COUNT(*) FROM (SELECT snapshot_month, loan_id FROM lifetime_pd GROUP BY 1, 2 HAVING COUNT(*) > 1)),
               (SELECT COUNT(*) FROM ifrs9_stages s ANTI JOIN lifetime_pd l USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM lifetime_pd l ANTI JOIN ifrs9_stages s USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM lifetime_pd l JOIN ifrs9_stages s USING (snapshot_month, loan_id) WHERE l.stage <> s.stage),
               (SELECT COUNT(*) FROM lifetime_pd WHERE lifetime_pd IS NULL OR pd_12m IS NULL)
        """
    ).fetchone()
    checks.add(
        "every_staged_loan_has_a_lifetime_pd",
        k[0] == k[1] and k[2:] == (0, 0, 0, 0, 0),
        f"lifetime_pd={k[0]:,}, ifrs9_stages={k[1]:,}, dup_keys={k[2]}, missing={k[3]}, extra={k[4]}, "
        f"stage_mismatch={k[5]}, null_pd={k[6]}",
    )

    m = con.execute(
        """
        SELECT (SELECT COUNT(*) FROM loan_pd_multiplier),
               (SELECT COUNT(*) FROM ifrs9_stages WHERE stage < 3),
               (SELECT COUNT(*) FROM ifrs9_stages s ANTI JOIN loan_pd_multiplier u USING (snapshot_month, loan_id) WHERE s.stage < 3),
               (SELECT COUNT(*) FROM loan_pd_multiplier u ANTI JOIN (SELECT * FROM ifrs9_stages WHERE stage < 3) s USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM loan_pd_multiplier WHERE NOT (multiplier > 0) OR multiplier IS NULL)
        """
    ).fetchone()
    checks.add(
        "multiplier_keys_match_performing_staged_loans",
        m[0] == m[1] and m[2:] == (0, 0, 0),
        f"multipliers={m[0]:,}, stage_1_2_rows={m[1]:,}, missing={m[2]}, extra={m[3]}, non_positive={m[4]}",
    )

    s = con.execute(
        f"""
        SELECT COUNT(*), MAX(ABS(l.calibrated_12m_pd - l.pit_pd_12m)),
               COUNT(*) FILTER (WHERE ABS(l.calibrated_12m_pd - l.pit_pd_12m) > {SCALING_TOLERANCE}),
               COUNT(*) FILTER (WHERE u.multiplier_capped), MAX(u.newton_steps)
        FROM lifetime_pd l JOIN loan_pd_multiplier u USING (snapshot_month, loan_id)
        """
    ).fetchone()
    checks.add(
        "term_structure_12m_pd_equals_pit_pd",
        s[2] == 0,
        f"checked={s[0]:,}, max_abs_diff={s[1]:.2e}, outside_{SCALING_TOLERANCE:g}={s[2]}, capped_multipliers={s[3]}, "
        f"max_newton_steps={s[4]}",
    )

    b = con.execute(
        f"""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE NOT (pd_12m BETWEEN 0 AND 1 AND lifetime_pd BETWEEN 0 AND 1)),
               COUNT(*) FILTER (WHERE lifetime_pd < pd_12m - 1e-15 OR cumulative_pd_24m < pd_12m - 1e-15
                                OR cumulative_pd_36m < cumulative_pd_24m - 1e-15 OR lifetime_pd < cumulative_pd_36m - 1e-15),
               COUNT(*) FILTER (WHERE lifetime_pd + lifetime_prepayment > 1 + 1e-12),
               COUNT(*) FILTER (WHERE stage < 3 AND smallest_marginal_pd < 0),
               COUNT(*) FILTER (WHERE stage = 3 AND (pd_12m <> 1 OR lifetime_pd <> 1)),
               COUNT(*) FILTER (WHERE expected_life_months NOT BETWEEN 1 AND {MAX_LIFE_MONTHS})
        FROM lifetime_pd
        """
    ).fetchone()
    checks.add(
        "lifetime_pd_bounds_and_order",
        b[1:] == (0, 0, 0, 0, 0, 0),
        f"checked={b[0]:,}, outside_0_1={b[1]}, not_non_decreasing={b[2]}, default_plus_prepay_over_1={b[3]}, "
        f"negative_marginals={b[4]}, stage3_not_1={b[5]}, bad_life={b[6]}",
    )

    # Independent Python recompute of the competing-risk path for a hash-random set of performing loans
    # Uses ecl_common.competing_risk_path on the stored curve and multiplier, not the SQL window sums
    spot = con.execute(
        f"""
        SELECT l.segment, l.months_on_book, l.expected_life_months, u.multiplier, l.pd_12m, l.cumulative_pd_24m,
               l.lifetime_pd, l.lifetime_prepayment
        FROM lifetime_pd l JOIN loan_pd_multiplier u USING (snapshot_month, loan_id)
        ORDER BY HASH(l.loan_id, l.snapshot_month) LIMIT {PYTHON_SPOT_CAP}
        """
    ).fetchall()
    curve = {
        seg: (g["default_hazard"].to_numpy(), g["prepayment_hazard"].to_numpy())
        for seg, g in con.execute("SELECT * FROM lifetime_pd_curve ORDER BY segment, months_on_book").df().groupby("segment")
    }
    worst = 0.0
    for seg, age, life, mult, pd12, pd24, life_pd, life_pp in spot:
        h_d, h_p = curve[seg]
        hp = h_p[age + 1 : age + life + 1]
        hd = np.minimum(mult * h_d[age + 1 : age + life + 1], HAZARD_CAP_SHARE * (1.0 - hp))
        m_d, m_p, _ = ecl_common.competing_risk_path(hd, hp)
        exp = (m_d[:12].sum(), m_d[:24].sum(), m_d.sum(), m_p.sum())
        worst = max(worst, *(abs(a - b) for a, b in zip(exp, (pd12, pd24, life_pd, life_pp))))
    checks.add(
        "lifetime_pd_python_recompute",
        worst < 1e-10,
        f"checked {len(spot):,} hash-random performing rows, max_abs_diff={worst:.2e}",
    )

    off = bt[~bt["within_25pct"]]
    summary = ", ".join(
        f"{h}m pooled predicted={r.predicted:.3%} realised={r.realised:.3%} (n={int(r.loans):,})"
        for h in BACKTEST_HORIZONS
        for r in bt[(bt.horizon_months == h) & (bt.cohort == "all development cohorts")].itertuples()
    )
    detail = f"{len(off)}/{len(bt)} rows outside +-{BACKTEST_RELATIVE_WARN:.0%} relative " \
             f"({int((~off['zero_inside_ci']).sum())} of them with zero outside the loan-clustered 95% interval); {summary}"
    if len(off):
        checks.warn("lifetime_pd_backtest_mature_development_cohorts", detail)
    else:
        checks.add("lifetime_pd_backtest_mature_development_cohorts", True, detail)


def plot_curves(con, output_dir: Path, sample: bool, latest: date) -> Path:
    # Cumulative default and prepayment by months ahead for the typical Stage 1 and Stage 2 loan of the latest snapshot
    # Typical = median age and median multiplier of the stage, projected over 360 months less age with the stored curve
    typ = con.execute(
        f"""
        SELECT l.stage, l.segment, MEDIAN(l.months_on_book)::INTEGER, MEDIAN(u.multiplier), COUNT(*)
        FROM lifetime_pd l JOIN loan_pd_multiplier u USING (snapshot_month, loan_id)
        WHERE l.snapshot_month = DATE '{latest}' AND l.stage IN (1, 2)
        GROUP BY 1, 2 ORDER BY COUNT(*) DESC
        """
    ).fetchall()
    curve = con.execute("SELECT * FROM lifetime_pd_curve ORDER BY segment, months_on_book").df()
    fig, ax = plt.subplots(figsize=(11, 6))
    results = {}
    for stage, seg, age, mult, _ in typ:
        if stage in results:
            continue
        g = curve[curve.segment == seg]
        life = MAX_LIFE_MONTHS - age
        hp = g["prepayment_hazard"].to_numpy()[age + 1 : age + life + 1]
        hd = np.minimum(mult * g["default_hazard"].to_numpy()[age + 1 : age + life + 1], HAZARD_CAP_SHARE * (1 - hp))
        m_d, m_p, _ = ecl_common.competing_risk_path(hd, hp)
        t = np.arange(1, life + 1)
        colour = "#2b6cb0" if stage == 1 else "#c53030"
        ax.plot(t, np.cumsum(m_d), color=colour, lw=2.2)
        ax.plot(t, np.cumsum(m_p), color=colour, lw=1.2, ls="--")
        ax.annotate(f"Stage {stage} default {np.sum(m_d):.1%}", (t[-1], np.sum(m_d)), color=colour, fontsize=9,
                    xytext=(4, 0), textcoords="offset points", va="center")
        ax.annotate(f"Stage {stage} prepayment {np.sum(m_p):.0%}", (t[-1], np.sum(m_p)), color=colour, fontsize=9,
                    xytext=(4, 7 if stage == 1 else -9), textcoords="offset points", va="center")
        results[stage] = (np.sum(m_d), age, mult)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Months ahead")
    ax.set_ylabel("Cumulative probability (log scale above 1%)")
    s1, s2 = results.get(1, (np.nan,) * 3), results.get(2, (np.nan,) * 3)
    ax.set_title(
        f"A typical Stage 2 loan has a {s2[0]:.1%} lifetime default probability against {s1[0]:.1%} for Stage 1\n"
        f"Cumulative default (solid) and full prepayment (dashed) as competing risks, {latest:%Y-%m} book,\n"
        f"median age and multiplier per stage ({'sample' if sample else 'full'} database)",
        loc="left", fontsize=11,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, MAX_LIFE_MONTHS + 60)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    path = output_dir / "lifetime_pd_curves.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def write_outputs(con, output_dir: Path, sample: bool, latest: date, bt: pd.DataFrame) -> list[Path]:
    # Write the curve and back-test CSVs and the chart after the transaction commits
    # CSVs come straight from the committed tables or the back-test frame
    output_dir.mkdir(parents=True, exist_ok=True)
    curve_path = output_dir / "lifetime_pd_curve.csv"
    con.execute(f"COPY (SELECT * FROM lifetime_pd_curve ORDER BY segment, months_on_book) TO '{curve_path}' (HEADER)")
    bt_path = output_dir / "lifetime_pd_backtest.csv"
    bt.to_csv(bt_path, index=False)
    return [curve_path, bt_path, plot_curves(con, output_dir, sample, latest)]


def main() -> None:
    # Build lifetime_pd_curve, loan_pd_multiplier and lifetime_pd, run every check, commit, then write outputs
    # Heavy per-snapshot work is staged in autocommit first; results and checks sit in one transaction
    args = parse_args()
    checks = Checks()
    cut_date = ecl_common.parse_month(settings()["data"]["data_cut_month"])
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")

    con = connect(sample=args.sample, read_only=False)
    try:
        dev_cut = to_date(con.execute("SELECT MAX(snapshot_month) FROM model_sample_pd WHERE split = 'train'").fetchone()[0])
        cleanup_staging(con)
        stage_hazard_events(con, dev_cut)
        by_occupancy = choose_segments(con)
        build_curve_and_coefficients(con, by_occupancy)
        snaps = stage_book_and_pds(con, by_occupancy)
        latest = snaps[-1]

        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            promote_tables(con)
            bt = build_backtest(con, dev_cut, cut_date)
            ctrl = con.execute(
                """
                SELECT COUNT(*), COUNT(DISTINCT snapshot_month), AVG(pd_12m) FILTER (WHERE stage = 1),
                       AVG(lifetime_pd) FILTER (WHERE stage = 1), AVG(pd_12m) FILTER (WHERE stage = 2),
                       AVG(lifetime_pd) FILTER (WHERE stage = 2), AVG(expected_life_months),
                       COUNT(*) FILTER (WHERE life_from_original_term)
                FROM lifetime_pd
                """
            ).fetchone()
            print(
                f"Database: {'sample' if args.sample else 'full'}; hazards fitted on calendar months up to {dev_cut} "
                f"({'by occupancy group' if by_occupancy else 'pooled'}); snapshots={ctrl[1]} up to {latest}"
            )
            print(
                f"lifetime_pd rows={ctrl[0]:,}: Stage 1 mean 12m PD={ctrl[2]:.3%}, lifetime={ctrl[3]:.3%}; "
                f"Stage 2 mean 12m PD={ctrl[4]:.3%}, lifetime={ctrl[5]:.3%}; mean expected life={ctrl[6]:.0f} months "
                f"({ctrl[7]:,} rows from original term)"
            )
            run_checks(con, checks, by_occupancy, bt)
            checks.finish()
            record_run(con, "4.2", Path(__file__).name, args.sample, checks)
            print(
                f"record_run: step=4.2 script={Path(__file__).name} db={'sample' if args.sample else 'full'} "
                f"checks={checks.passed}/{checks.total} warnings={checks.warnings}"
            )
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
            cleanup_staging(con)

        for path in write_outputs(con, output_dir, args.sample, latest, bt):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
