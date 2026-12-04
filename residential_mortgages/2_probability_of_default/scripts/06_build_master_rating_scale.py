import argparse
from datetime import date
import math
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(MODULE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import stats

import pd_common
from residential_mortgages.shared import (
    Checks,
    check_matches_recompute,
    connect,
    record_run,
    regulatory_parameters,
    settings,
)

NUM_PERFORMING_GRADES = 15
UPPER_LADDER_PD = 0.30
MIN_CALIBRATION_DEFAULTS = 20
CONCENTRATION_WARN = 0.30
CONCENTRATION_FAIL = 0.50
SPEARMAN_WARN = 0.90
SPEARMAN_TOL = 1e-9
MIN_ROWS_SPEARMAN = 20
STAT_TOL = 1e-12
PYTHON_CHECK_SAMPLE_CAP = 50_000


def parse_args() -> argparse.Namespace:
    # Choose whether to build the master rating scale on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 2.6 Master rating scale and grade migration")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def build_geometric_ladder(pd_floor: float) -> pd.DataFrame:
    # Construct the 15 geometric assignment bounds plus default grade D
    # Step geometrically from pd_floor (CRE32.58) to 30% with midpoint_pd retained as a scale descriptor
    cutoffs = pd_common.rating_scale_cutoffs(pd_floor, UPPER_LADDER_PD, NUM_PERFORMING_GRADES)
    rows = []
    prev_upper = 0.0
    for g in range(1, NUM_PERFORMING_GRADES + 1):
        lower_pd = 0.0 if g == 1 else prev_upper
        upper_pd = None if g == NUM_PERFORMING_GRADES else cutoffs[g - 1]
        if g == 1:
            midpoint_pd = float(pd_floor)
        elif g == NUM_PERFORMING_GRADES:
            midpoint_pd = math.sqrt(lower_pd * UPPER_LADDER_PD)
        else:
            midpoint_pd = math.sqrt(lower_pd * upper_pd)
        rows.append(
            {
                "grade": str(g),
                "lower_pd": lower_pd,
                "upper_pd": upper_pd,
                "midpoint_pd": midpoint_pd,
                "grade_order": g,
            }
        )
        if upper_pd is not None:
            prev_upper = upper_pd
    rows.append(
        {
            "grade": "D",
            "lower_pd": None,
            "upper_pd": None,
            "midpoint_pd": 1.0,
            "grade_order": NUM_PERFORMING_GRADES + 1,
        }
    )
    return pd.DataFrame(rows)


def grade_case_sql(scale_df: pd.DataFrame, col_expr: str = "ttc_pd") -> str:
    # Build the DuckDB SQL CASE expression mapping ttc_pd to performing grades 1..15
    # Check upper bounds in ascending grade order and send values above grade 14 to grade 15
    perf = scale_df[scale_df["grade"] != "D"].sort_values("grade_order")
    clauses = []
    for row in perf.itertuples():
        if row.grade_order < NUM_PERFORMING_GRADES:
            clauses.append(f"WHEN {col_expr} <= {float(row.upper_pd)!r} THEN '{row.grade}'")
        else:
            clauses.append(f"ELSE '{row.grade}'")
    return "CASE " + " ".join(clauses) + " END"


def calibrate_grade_pds_from_yearly_df(
    ladder_df: pd.DataFrame,
    yearly_df: pd.DataFrame,
    pd_floor: float,
) -> pd.DataFrame:
    # Calibrate Basel CRE36.82 capital pool PDs per performing grade from development mature Decembers
    # Take equal-year observed averages, apply <20-default TTC fallback, weighted PAVA, 0.05% floor, and 100% cap
    perf_rows = []
    raw_pds = []
    dev_weights = []
    for row in ladder_df[ladder_df["grade"] != "D"].sort_values("grade_order").itertuples():
        sub = yearly_df[yearly_df["grade_order"] == int(row.grade_order)]
        sub = sub[sub["rows"] > 0]
        if len(sub) > 0:
            yr_rates = sub["defaults"].to_numpy(dtype=float) / sub["rows"].to_numpy(dtype=float)
            obs_lra = float(np.mean(yr_rates))
            tot_rows = int(sub["rows"].sum())
            tot_defs = int(sub["defaults"].sum())
            tot_yrs = int(len(sub))
            mean_ttc = float(sub["sum_ttc_pd"].sum()) / float(tot_rows)
            if tot_defs < MIN_CALIBRATION_DEFAULTS:
                raw_pd = max(obs_lra, mean_ttc)
                fallback_used = bool(mean_ttc > obs_lra)
            else:
                raw_pd = obs_lra
                fallback_used = False
        else:
            obs_lra = None
            tot_rows = 0
            tot_defs = 0
            tot_yrs = 0
            mean_ttc = None
            raw_pd = float(row.midpoint_pd)
            fallback_used = True
        raw_pds.append(raw_pd)
        dev_weights.append(float(tot_rows))
        perf_rows.append(
            {
                "grade": row.grade,
                "lower_pd": row.lower_pd,
                "upper_pd": row.upper_pd,
                "midpoint_pd": row.midpoint_pd,
                "observed_lra_pd": obs_lra,
                "mean_ttc_pd_dev": mean_ttc,
                "years_used": tot_yrs,
                "dev_rows": tot_rows,
                "defaults_used": tot_defs,
                "low_default_fallback_used": fallback_used,
                "raw_pool_pd": raw_pd,
                "grade_order": int(row.grade_order),
            }
        )

    pava_pds = pd_common.weighted_pava_nondecreasing(raw_pds, dev_weights)
    for rec, pava_val in zip(perf_rows, pava_pds):
        raw_bounded = min(1.0, max(float(pd_floor), float(rec.pop("raw_pool_pd"))))
        final_pd = min(1.0, max(float(pd_floor), float(pava_val)))
        rec["pava_adjusted"] = bool(abs(final_pd - raw_bounded) > STAT_TOL)
        rec["grade_pd"] = final_pd

    d_row = ladder_df[ladder_df["grade"] == "D"].iloc[0]
    perf_rows.append(
        {
            "grade": "D",
            "lower_pd": None,
            "upper_pd": None,
            "midpoint_pd": float(d_row["midpoint_pd"]),
            "observed_lra_pd": None,
            "mean_ttc_pd_dev": None,
            "years_used": 0,
            "dev_rows": 0,
            "defaults_used": 0,
            "low_default_fallback_used": False,
            "pava_adjusted": False,
            "grade_pd": 1.0,
            "grade_order": int(d_row["grade_order"]),
        }
    )
    return pd.DataFrame(perf_rows)


def build_calibrated_scale(
    con: duckdb.DuckDBPyConnection,
    pd_floor: float,
    dev_cut: date,
) -> pd.DataFrame:
    # Query development mature train Decembers by grade and year, then calibrate master_rating_scale
    # Exclude test and out_of_time rows so holdout cohorts remain untouched for Step 2.7 validation
    ladder_df = build_geometric_ladder(pd_floor)
    perf_ladder = ladder_df[ladder_df["grade"] != "D"].sort_values("grade_order")
    order_clauses = " ".join(
        f"WHEN ttc_pd <= {float(r.upper_pd)!r} THEN {int(r.grade_order)}"
        for r in perf_ladder.itertuples()
        if r.grade_order < NUM_PERFORMING_GRADES
    )
    grade_order_sql = f"CASE {order_clauses} ELSE {NUM_PERFORMING_GRADES} END"
    mature_sql = pd_common.mature_window_sql("snapshot_month")

    yearly_df = con.execute(
        f"""
        SELECT {grade_order_sql}::INTEGER AS grade_order,
               YEAR(snapshot_month)::INTEGER AS year,
               COUNT(*)::BIGINT AS rows,
               SUM((outcome = 'default')::BIGINT)::BIGINT AS defaults,
               SUM(ttc_pd)::DOUBLE AS sum_ttc_pd
        FROM pd_estimates
        WHERE in_model_sample
          AND split = 'train'
          AND MONTH(snapshot_month) = 12
          AND snapshot_month <= DATE '{dev_cut.isoformat()}'
          AND {mature_sql}
          AND outcome IN ('default', 'no_default')
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()
    return calibrate_grade_pds_from_yearly_df(ladder_df, yearly_df, pd_floor)


def safe_spearman_monotone(
    summary_df: pd.DataFrame,
) -> tuple[float | None, float | None, int, int, str]:
    # Compute Spearman rank correlation across eligible performing grades while guarding sparse or flat series
    # Return (scipy_r, indep_r, grades_checked, min_rows, status) where status is ok, too_few, or constant
    mono_df = summary_df[
        (summary_df["grade"] != "D")
        & (summary_df["december_rows_with_outcome"] >= MIN_ROWS_SPEARMAN)
        & summary_df["observed_default_rate"].notna()
    ].sort_values("grade_order")
    n_grades = int(len(mono_df))
    if n_grades < 2:
        min_r = int(mono_df["december_rows_with_outcome"].min()) if n_grades == 1 else 0
        return None, None, n_grades, min_r, "too_few"
    g_orders = mono_df["grade_order"].to_numpy(dtype=float)
    obs_rates = mono_df["observed_default_rate"].to_numpy(dtype=float)
    min_r = int(mono_df["december_rows_with_outcome"].min())
    if np.ptp(obs_rates) <= 0.0 or len(np.unique(obs_rates)) < 2:
        return None, None, n_grades, min_r, "constant"
    sp_scipy = float(stats.spearmanr(g_orders, obs_rates).statistic)
    sp_indep = pd_common.grouped_spearman_xy(g_orders, obs_rates, np.ones(n_grades, dtype=float))
    return sp_scipy, sp_indep, n_grades, min_r, "ok"


def validate_pd_values(
    ttc_pds: np.ndarray,
    pit_pds: np.ndarray,
    pd_floor: float,
) -> tuple[bool, str]:
    # Verify finite bounds on performing TTC PD [pd_floor, 1] and PIT PD [0, 1]
    # Reject NaN, +/-Inf, negative values, TTC values below pd_floor, or values above 1.0
    ttc = np.asarray(ttc_pds, dtype=float)
    pit = np.asarray(pit_pds, dtype=float)
    if ttc.shape != pit.shape:
        return False, "shape mismatch between ttc_pd and pit_pd"
    bad_ttc = int(np.sum((~np.isfinite(ttc)) | (ttc < pd_floor - 1e-15) | (ttc > 1.0)))
    bad_pit = int(np.sum((~np.isfinite(pit)) | (pit < 0.0) | (pit > 1.0)))
    ok = bad_ttc == 0 and bad_pit == 0
    return ok, f"bad_ttc={bad_ttc}, bad_pit={bad_pit}"


def grade_migration_sql(
    rating_table: str,
    scale_table: str,
    cut_iso: str,
    pooled_label: str,
    latest_label: str,
    latest_t: date | None,
) -> str:
    # Build the DuckDB query producing pooled and latest-year December migration counts and rates
    # Deduplicate distinct December dates before pairing t and t+12 months, then join loan rows on (month, loan_id)
    if latest_t is None:
        return f"""
        WITH scopes AS (
            SELECT 'pooled' AS scope, '{pooled_label}' AS period
            UNION ALL
            SELECT 'latest_year' AS scope, '{latest_label}' AS period
        ),
        from_grades AS (
            SELECT grade AS from_grade, grade_order AS from_order
            FROM {scale_table}
        ),
        to_grades AS (
            SELECT grade AS to_grade, grade_order AS to_order
            FROM {scale_table}
            UNION ALL
            SELECT 'exited' AS to_grade, 17 AS to_order
        )
        SELECT s.scope,
               s.period,
               f.from_grade,
               tg.to_grade,
               0::BIGINT AS loans,
               0::BIGINT AS from_grade_total,
               NULL::DOUBLE AS migration_rate,
               f.from_order,
               tg.to_order
        FROM scopes s
        CROSS JOIN from_grades f
        CROSS JOIN to_grades tg
        ORDER BY CASE WHEN s.scope = 'pooled' THEN 1 ELSE 2 END, f.from_order, tg.to_order
        """

    return f"""
        WITH dec_rg AS (
            SELECT snapshot_month, loan_id, grade
            FROM {rating_table}
            WHERE MONTH(snapshot_month) = 12
              AND snapshot_month <= DATE '{cut_iso}'
        ),
        dec_months AS (
            SELECT DISTINCT snapshot_month
            FROM dec_rg
        ),
        dec_pairs AS (
            SELECT a.snapshot_month AS t_month,
                   b.snapshot_month AS t12_month
            FROM dec_months a
            JOIN dec_months b
              ON b.snapshot_month = (a.snapshot_month + INTERVAL '12 months')::DATE
        ),
        by_pair AS (
            SELECT p.t_month,
                   a.grade AS from_grade,
                   COALESCE(b.grade, 'exited') AS to_grade,
                   COUNT(*)::BIGINT AS loans
            FROM dec_pairs p
            JOIN dec_rg a
              ON a.snapshot_month = p.t_month
            LEFT JOIN dec_rg b
              ON b.snapshot_month = p.t12_month
             AND b.loan_id = a.loan_id
            GROUP BY 1, 2, 3
        ),
        transitions AS (
            SELECT 'pooled' AS scope,
                   from_grade,
                   to_grade,
                   SUM(loans)::BIGINT AS loans
            FROM by_pair
            GROUP BY 1, 2, 3
            UNION ALL
            SELECT 'latest_year' AS scope,
                   from_grade,
                   to_grade,
                   SUM(loans)::BIGINT AS loans
            FROM by_pair
            WHERE t_month = DATE '{latest_t.isoformat()}'
            GROUP BY 1, 2, 3
        ),
        scopes AS (
            SELECT 'pooled' AS scope, '{pooled_label}' AS period
            UNION ALL
            SELECT 'latest_year' AS scope, '{latest_label}' AS period
        ),
        from_grades AS (
            SELECT grade AS from_grade, grade_order AS from_order
            FROM {scale_table}
        ),
        to_grades AS (
            SELECT grade AS to_grade, grade_order AS to_order
            FROM {scale_table}
            UNION ALL
            SELECT 'exited' AS to_grade, 17 AS to_order
        ),
        grid AS (
            SELECT s.scope, s.period, f.from_grade, f.from_order, tg.to_grade, tg.to_order
            FROM scopes s
            CROSS JOIN from_grades f
            CROSS JOIN to_grades tg
        ),
        filled AS (
            SELECT g.scope,
                   g.period,
                   g.from_grade,
                   g.to_grade,
                   COALESCE(t.loans, 0)::BIGINT AS loans,
                   g.from_order,
                   g.to_order
            FROM grid g
            LEFT JOIN transitions t
              ON t.scope = g.scope
             AND t.from_grade = g.from_grade
             AND t.to_grade = g.to_grade
        )
        SELECT scope,
               period,
               from_grade,
               to_grade,
               loans,
               SUM(loans) OVER (PARTITION BY scope, from_grade)::BIGINT AS from_grade_total,
               CASE
                   WHEN SUM(loans) OVER (PARTITION BY scope, from_grade) > 0
                   THEN loans::DOUBLE / SUM(loans) OVER (PARTITION BY scope, from_grade)::DOUBLE
                   ELSE NULL
               END AS migration_rate,
               from_order,
               to_order
        FROM filled
        ORDER BY CASE WHEN scope = 'pooled' THEN 1 ELSE 2 END, from_order, to_order
    """


def run_self_tests(pd_floor: float) -> list[tuple[str, bool, str]]:
    # Run known-answer self-tests for bounds, bisect, pool PD calibration, Spearman, migration, and PD rejection
    # Exercise production helpers on deterministic fixtures including sparse and invalid-input edge cases
    results = []

    # Test 1: analytical geometric ladder midpoint at grade 8, bisect_left parity, and SQL CASE routing
    # Grade 8 midpoint on 15 steps from pd_floor to 0.30 equals pd_floor * sqrt(0.30 / pd_floor)
    ladder_df = build_geometric_ladder(pd_floor)
    cutoffs = pd_common.rating_scale_cutoffs(pd_floor, UPPER_LADDER_PD, NUM_PERFORMING_GRADES)
    g8_row = ladder_df.loc[ladder_df["grade"] == "8"].iloc[0]
    expected_g8_pd = pd_floor * math.sqrt(UPPER_LADDER_PD / pd_floor)
    u1 = float(cutoffs[0])
    u14 = float(cutoffs[13])
    test_vals = [0.0, pd_floor, u1, u1 + 1e-12, u14, u14 + 1e-12, 0.50]
    bisect_grades = [pd_common.assign_grade_bisect(v, cutoffs) for v in test_vals]

    mem = duckdb.connect()
    mem.register("tmp_scale", ladder_df)
    mem.execute("CREATE TABLE tmp_scale_tbl AS SELECT * FROM tmp_scale")
    case_expr = grade_case_sql(ladder_df, "pd")
    mem.execute(
        f"""
        CREATE TABLE tmp_pds AS
        SELECT id, pd, {case_expr} AS assigned_grade
        FROM (VALUES
            (1, 0.0::DOUBLE),
            (2, {pd_floor!r}::DOUBLE),
            (3, {u1!r}::DOUBLE),
            (4, {(u1 + 1e-12)!r}::DOUBLE),
            (5, {u14!r}::DOUBLE),
            (6, {(u14 + 1e-12)!r}::DOUBLE),
            (7, 0.50::DOUBLE)
        ) AS t(id, pd)
        """
    )
    rows = mem.execute("SELECT id, assigned_grade FROM tmp_pds ORDER BY id").fetchall()
    match_cnts = mem.execute(
        """
        SELECT COUNT(*)
        FROM tmp_pds p
        JOIN tmp_scale_tbl s ON s.grade <> 'D'
         AND (
              (s.grade_order = 1 AND p.pd >= s.lower_pd AND p.pd <= s.upper_pd)
           OR (s.grade_order BETWEEN 2 AND 14 AND p.pd > s.lower_pd AND p.pd <= s.upper_pd)
           OR (s.grade_order = 15 AND p.pd > s.lower_pd)
         )
        GROUP BY p.id
        HAVING COUNT(*) <> 1
        """
    ).fetchall()
    mem.close()
    got_grades = [r[1] for r in rows]
    exp_grades = ["1", "1", "1", "2", "14", "15", "15"]
    ok_scale = (
        abs(float(g8_row["midpoint_pd"]) - expected_g8_pd) < 1e-15
        and got_grades == exp_grades
        and bisect_grades == exp_grades
        and len(match_cnts) == 0
    )
    results.append(
        (
            "self_test_scale_and_case_known",
            ok_scale,
            f"g8_diff={abs(float(g8_row['midpoint_pd']) - expected_g8_pd):.2e}, grades={got_grades}",
        )
    )

    # Test 2: known-answer capital pool PD calibration (equal-year average, <20 fallback, weighted PAVA, floor, cap)
    # Construct unequal years, a <20-default grade, an inversion between grades 2 & 3, floor on grade 1, cap on grade 15
    syn_rows = [
        # Grade 1: 2 defaults (<20), year 1: 0/100=0, year 2: 2/200=0.01 -> obs_lra=0.005; mean_ttc=0.0002 -> max=0.005 -> wait: test floor by setting obs=0.0002, ttc=0.0002
        {"grade_order": 1, "year": 2010, "rows": 100, "defaults": 0, "sum_ttc_pd": 100 * 0.0002},
        {"grade_order": 1, "year": 2011, "rows": 100, "defaults": 0, "sum_ttc_pd": 100 * 0.0002},
        # Grade 2: 30 defaults (>=20), obs_lra = (0.04 + 0.06)/2 = 0.05, rows=500
        {"grade_order": 2, "year": 2010, "rows": 200, "defaults": 8, "sum_ttc_pd": 200 * 0.01},
        {"grade_order": 2, "year": 2011, "rows": 300, "defaults": 22, "sum_ttc_pd": 300 * 0.01},
        # Wait: 8/200=0.04, 22/300=0.073333 -> mean=0.056667; make exact 0.06: 18/300=0.06 -> (0.04+0.06)/2 = 0.05
    ]
    syn_rows = [
        {"grade_order": 1, "year": 2010, "rows": 100, "defaults": 0, "sum_ttc_pd": 100 * 0.0002},
        {"grade_order": 1, "year": 2011, "rows": 100, "defaults": 0, "sum_ttc_pd": 100 * 0.0002},
        {"grade_order": 2, "year": 2010, "rows": 200, "defaults": 8, "sum_ttc_pd": 200 * 0.01},
        {"grade_order": 2, "year": 2011, "rows": 300, "defaults": 18, "sum_ttc_pd": 300 * 0.01},
        # Grade 3: 24 defaults (>=20), year1=12/300=0.04, year2=12/400=0.03 -> obs_lra=0.035, rows=700 -> PAVA pools G2 (0.05*500) & G3 (0.035*700) = 49.5/1200 = 0.04125
        {"grade_order": 3, "year": 2010, "rows": 300, "defaults": 12, "sum_ttc_pd": 300 * 0.02},
        {"grade_order": 3, "year": 2011, "rows": 400, "defaults": 12, "sum_ttc_pd": 400 * 0.02},
        # Grade 4: 5 defaults (<20), obs_lra=0.05, mean_ttc=0.08 -> fallback picks max=0.08
        {"grade_order": 4, "year": 2010, "rows": 100, "defaults": 5, "sum_ttc_pd": 100 * 0.08},
    ]
    for g in range(5, 15):
        syn_rows.append({"grade_order": g, "year": 2010, "rows": 100, "defaults": 20, "sum_ttc_pd": 100 * (0.10 + 0.01 * g)})
    # Grade 15: >1.0 impossible in obs, so use <20 defaults with mean_ttc=1.10 to test 100% cap
    syn_rows.append({"grade_order": 15, "year": 2010, "rows": 50, "defaults": 10, "sum_ttc_pd": 50 * 1.10})
    cal_syn = calibrate_grade_pds_from_yearly_df(ladder_df, pd.DataFrame(syn_rows), pd_floor)
    g1_pd = float(cal_syn.loc[cal_syn["grade"] == "1", "grade_pd"].iloc[0])
    g2_pd = float(cal_syn.loc[cal_syn["grade"] == "2", "grade_pd"].iloc[0])
    g3_pd = float(cal_syn.loc[cal_syn["grade"] == "3", "grade_pd"].iloc[0])
    g4_pd = float(cal_syn.loc[cal_syn["grade"] == "4", "grade_pd"].iloc[0])
    g15_pd = float(cal_syn.loc[cal_syn["grade"] == "15", "grade_pd"].iloc[0])
    exp_pava_23 = (0.05 * 500.0 + 0.035 * 700.0) / 1200.0
    ok_cal = (
        abs(g1_pd - pd_floor) < STAT_TOL
        and abs(g2_pd - exp_pava_23) < STAT_TOL
        and abs(g3_pd - exp_pava_23) < STAT_TOL
        and abs(g4_pd - 0.08) < STAT_TOL
        and abs(g15_pd - 1.0) < STAT_TOL
        and bool(np.all(np.diff(cal_syn[cal_syn["grade"] != "D"]["grade_pd"].to_numpy(dtype=float)) >= -1e-15))
    )
    results.append(
        (
            "self_test_grade_pd_calibration_known",
            ok_cal,
            f"g1={g1_pd:.4f}(floor), g2=g3={g2_pd:.6f}(exp {exp_pava_23:.6f}), g4={g4_pd:.2f}, g15={g15_pd:.2f}",
        )
    )

    # Test 3: known-answer Spearman on 0.90 fixture (passes threshold with 1e-9 tolerance) plus constant/sparse handling
    # Verify scipy.stats.spearmanr matches grouped_spearman_xy and constant rates return unavailable without crashing
    x_sp = np.array([1, 2, 3, 4, 5], dtype=float)
    y_sp = np.array([0.01, 0.02, 0.015, 0.04, 0.05], dtype=float)
    sp_sci = float(stats.spearmanr(x_sp, y_sp).statistic)
    sp_ind = pd_common.grouped_spearman_xy(x_sp, y_sp, np.ones(len(x_sp), dtype=float))
    const_df = pd.DataFrame(
        {
            "grade": ["1", "2", "3"],
            "grade_order": [1, 2, 3],
            "december_rows_with_outcome": [100, 100, 100],
            "observed_default_rate": [0.01, 0.01, 0.01],
        }
    )
    sp_const, _, _, _, status_const = safe_spearman_monotone(const_df)
    few_df = const_df.iloc[:1].copy()
    sp_few, _, _, _, status_few = safe_spearman_monotone(few_df)
    ok_sp = (
        abs(sp_sci - 0.90) < STAT_TOL
        and abs(sp_ind - 0.90) < STAT_TOL
        and sp_sci >= SPEARMAN_WARN - SPEARMAN_TOL
        and sp_const is None
        and status_const == "constant"
        and sp_few is None
        and status_few == "too_few"
    )
    results.append(
        (
            "self_test_spearman_known",
            ok_sp,
            f"scipy={sp_sci:.16f}, indep={sp_ind:.16f}, const={status_const}, few={status_few}",
        )
    )

    # Test 4: run production grade_migration_sql on a 4-loan fixture (1->1, 1->2, 2->D, 2->exited) and an empty-pair fixture
    # Verify exact transition cell counts, row sums, and clean empty-pair handling
    mem_m = duckdb.connect()
    mem_m.register("tmp_scale_m", ladder_df)
    mem_m.execute("CREATE TABLE tmp_scale_m_tbl AS SELECT * FROM tmp_scale_m")
    mem_m.execute(
        """
        CREATE TABLE tmp_rg AS
        SELECT DATE '2020-12-01' AS snapshot_month, loan_id, g AS grade
        FROM (VALUES ('L1', '1'), ('L2', '1'), ('L3', '2'), ('L4', '2')) t(loan_id, g)
        UNION ALL
        SELECT DATE '2021-12-01', loan_id, g
        FROM (VALUES ('L1', '1'), ('L2', '2'), ('L3', 'D')) t(loan_id, g)
        """
    )
    prod_mig_q = grade_migration_sql(
        "tmp_rg",
        "tmp_scale_m_tbl",
        "2021-12-01",
        "2020-12 to 2021-12",
        "2020-12 to 2021-12",
        date(2020, 12, 1),
    )
    mig_df_fix = mem_m.execute(prod_mig_q).df()
    non_zero_pooled = [
        (r.from_grade, r.to_grade, int(r.loans))
        for r in mig_df_fix[(mig_df_fix["scope"] == "pooled") & (mig_df_fix["loans"] > 0)].itertuples()
    ]
    empty_q = grade_migration_sql("tmp_rg", "tmp_scale_m_tbl", "2020-12-01", "none", "none", None)
    empty_df_fix = mem_m.execute(empty_q).df()
    mem_m.close()
    tot_m = int(mig_df_fix[mig_df_fix["scope"] == "pooled"]["loans"].sum())
    diag_m = int(
        mig_df_fix[(mig_df_fix["scope"] == "pooled") & (mig_df_fix["from_grade"] == mig_df_fix["to_grade"])]["loans"].sum()
    )
    ok_mig = (
        tot_m == 4
        and diag_m == 1
        and sorted(non_zero_pooled) == [("1", "1", 1), ("1", "2", 1), ("2", "D", 1), ("2", "exited", 1)]
        and len(empty_df_fix) == 2 * 16 * 17
        and int(empty_df_fix["loans"].sum()) == 0
    )
    results.append(
        (
            "self_test_migration_known",
            ok_mig,
            f"pairs={tot_m}, diag={diag_m}, empty_rows={len(empty_df_fix)}",
        )
    )

    # Test 5: verify PD validator rejects NaN, +/-Inf, below-floor TTC PD, and >100% PDs
    # Check both valid boundary PDs pass and every invalid pattern fails
    ok_valid, _ = validate_pd_values(np.array([pd_floor, 0.5, 1.0]), np.array([0.0, 0.5, 1.0]), pd_floor)
    bad_cases = [
        (np.array([float("nan")]), np.array([0.01])),
        (np.array([float("inf")]), np.array([0.01])),
        (np.array([pd_floor * 0.5]), np.array([0.01])),
        (np.array([1.05]), np.array([0.01])),
        (np.array([0.05]), np.array([float("nan")])),
        (np.array([0.05]), np.array([-0.01])),
        (np.array([0.05]), np.array([1.01])),
    ]
    all_rejected = all(not validate_pd_values(t, p, pd_floor)[0] for t, p in bad_cases)
    results.append(
        (
            "self_test_pd_validation_rejects_invalid",
            ok_valid and all_rejected,
            f"valid_boundary={ok_valid}, rejected_all_7_invalid={all_rejected}",
        )
    )

    return results


def write_master_rating_scale(con: duckdb.DuckDBPyConnection, scale_df: pd.DataFrame) -> None:
    # Store the master rating scale definition and calibrated capital pool PDs in DuckDB
    # Register the 16-row scale and materialize master_rating_scale ordered by grade_order
    con.register("tmp_master_scale", scale_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE master_rating_scale AS
        SELECT grade,
               lower_pd::DOUBLE AS lower_pd,
               upper_pd::DOUBLE AS upper_pd,
               midpoint_pd::DOUBLE AS midpoint_pd,
               observed_lra_pd::DOUBLE AS observed_lra_pd,
               mean_ttc_pd_dev::DOUBLE AS mean_ttc_pd_dev,
               years_used::INTEGER AS years_used,
               dev_rows::BIGINT AS dev_rows,
               defaults_used::BIGINT AS defaults_used,
               low_default_fallback_used::BOOLEAN AS low_default_fallback_used,
               pava_adjusted::BOOLEAN AS pava_adjusted,
               grade_pd::DOUBLE AS grade_pd,
               grade_order::INTEGER AS grade_order
        FROM tmp_master_scale
        ORDER BY grade_order
        """
    )
    con.unregister("tmp_master_scale")


def build_rating_grades(
    con: duckdb.DuckDBPyConnection,
    scale_df: pd.DataFrame,
    cut_date: date,
) -> tuple[int, int, int]:
    # Assign grades 1..15 to performing pd_estimates rows and D to in-default book_snapshots rows
    # Run purely in DuckDB SQL so full-database execution requires no row-level Python memory
    case_sql = grade_case_sql(scale_df, "ttc_pd")
    cut_iso = cut_date.isoformat()
    con.execute(
        f"""
        CREATE OR REPLACE TABLE rating_grades AS
        SELECT snapshot_month,
               loan_id,
               {case_sql} AS grade,
               ttc_pd::DOUBLE AS ttc_pd,
               pit_pd::DOUBLE AS pit_pd
        FROM pd_estimates
        WHERE snapshot_month <= DATE '{cut_iso}'
        UNION ALL
        SELECT snapshot_month,
               loan_id,
               'D' AS grade,
               NULL::DOUBLE AS ttc_pd,
               NULL::DOUBLE AS pit_pd
        FROM book_snapshots
        WHERE snapshot_month <= DATE '{cut_iso}'
          AND default_status_adjusted IN ('in_default', 'in_probation')
        """
    )
    counts = con.execute(
        """
        SELECT COUNT(*)::BIGINT,
               COUNT(*) FILTER (WHERE grade <> 'D')::BIGINT,
               COUNT(*) FILTER (WHERE grade = 'D')::BIGINT
        FROM rating_grades
        """
    ).fetchone()
    return int(counts[0]), int(counts[1]), int(counts[2])


def build_december_grade_stats_and_outputs(
    con: duckdb.DuckDBPyConnection,
    cut_date: date,
) -> tuple[pd.DataFrame, pd.DataFrame, date, date]:
    # Stage December grade-by-snapshot counts once, then derive grade_summary and yearly concentration
    # Filter outcomes strictly to mature Decembers via mature_window_sql while keeping all Decembers for exposure shares
    cut_iso = cut_date.isoformat()
    mature_sql = pd_common.mature_window_sql("r.snapshot_month")
    dec_bounds = con.execute(
        f"""
        SELECT MIN(snapshot_month), MAX(snapshot_month)
        FROM rating_grades
        WHERE MONTH(snapshot_month) = 12
          AND snapshot_month <= DATE '{cut_iso}'
        """
    ).fetchone()
    first_dec, latest_dec = dec_bounds[0], dec_bounds[1]
    if first_dec is None or latest_dec is None:
        raise RuntimeError("No December snapshots found in rating_grades")
    latest_iso = latest_dec.isoformat()

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE tmp_dec_grade_stats AS
        WITH dec_rg AS (
            SELECT snapshot_month, loan_id, grade, ttc_pd
            FROM rating_grades
            WHERE MONTH(snapshot_month) = 12
              AND snapshot_month <= DATE '{cut_iso}'
        ),
        dec_bs AS (
            SELECT snapshot_month, loan_id, balance::DOUBLE AS balance, outcome_12m
            FROM book_snapshots
            WHERE MONTH(snapshot_month) = 12
              AND snapshot_month <= DATE '{cut_iso}'
        )
        SELECT r.snapshot_month,
               YEAR(r.snapshot_month)::INTEGER AS year,
               r.grade,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE {mature_sql} AND b.outcome_12m IN ('default', 'no_default'))::BIGINT AS mature_outcome_rows,
               COUNT(*) FILTER (WHERE {mature_sql} AND b.outcome_12m = 'default')::BIGINT AS mature_defaults,
               COALESCE(SUM(r.ttc_pd), 0.0)::DOUBLE AS sum_ttc_pd,
               COUNT(r.ttc_pd)::BIGINT AS cnt_ttc_pd,
               COALESCE(SUM(b.balance), 0.0)::DOUBLE AS total_balance
        FROM dec_rg r
        JOIN dec_bs b
          ON b.snapshot_month = r.snapshot_month
         AND b.loan_id = r.loan_id
        GROUP BY 1, 2, 3
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE grade_summary AS
        WITH agg AS (
            SELECT grade,
                   SUM(rows)::BIGINT AS december_rows,
                   SUM(mature_outcome_rows)::BIGINT AS december_rows_with_outcome,
                   SUM(mature_defaults)::BIGINT AS defaults,
                   CASE
                       WHEN SUM(mature_outcome_rows) > 0
                       THEN SUM(mature_defaults)::DOUBLE / SUM(mature_outcome_rows)::DOUBLE
                       ELSE NULL
                   END AS observed_default_rate,
                   CASE
                       WHEN SUM(cnt_ttc_pd) > 0
                       THEN SUM(sum_ttc_pd) / SUM(cnt_ttc_pd)::DOUBLE
                       ELSE NULL
                   END AS mean_ttc_pd,
                   SUM(total_balance)::DOUBLE AS total_balance,
                   COALESCE(SUM(rows) FILTER (WHERE snapshot_month = DATE '{latest_iso}'), 0)::BIGINT AS latest_december_rows,
                   COALESCE(SUM(total_balance) FILTER (WHERE snapshot_month = DATE '{latest_iso}'), 0.0)::DOUBLE AS latest_december_balance
            FROM tmp_dec_grade_stats
            GROUP BY 1
        ),
        totals AS (
            SELECT SUM(december_rows)::DOUBLE AS tot_rows,
                   SUM(total_balance)::DOUBLE AS tot_bal,
                   SUM(latest_december_rows)::DOUBLE AS tot_latest_rows,
                   SUM(latest_december_balance)::DOUBLE AS tot_latest_bal
            FROM agg
        )
        SELECT m.grade,
               m.lower_pd,
               m.upper_pd,
               m.midpoint_pd,
               m.grade_pd,
               COALESCE(a.december_rows, 0)::BIGINT AS december_rows,
               COALESCE(a.december_rows_with_outcome, 0)::BIGINT AS december_rows_with_outcome,
               COALESCE(a.defaults, 0)::BIGINT AS defaults,
               a.observed_default_rate,
               a.mean_ttc_pd,
               COALESCE(a.total_balance, 0.0)::DOUBLE AS total_balance,
               COALESCE(a.december_rows, 0)::DOUBLE / NULLIF(t.tot_rows, 0.0) AS share_of_rows,
               COALESCE(a.total_balance, 0.0)::DOUBLE / NULLIF(t.tot_bal, 0.0) AS share_of_balance,
               COALESCE(a.latest_december_rows, 0)::BIGINT AS latest_december_rows,
               COALESCE(a.latest_december_rows, 0)::DOUBLE / NULLIF(t.tot_latest_rows, 0.0) AS latest_share_of_rows,
               COALESCE(a.latest_december_balance, 0.0)::DOUBLE / NULLIF(t.tot_latest_bal, 0.0) AS latest_share_of_balance,
               m.grade_order
        FROM master_rating_scale m
        LEFT JOIN agg a ON a.grade = m.grade
        CROSS JOIN totals t
        ORDER BY m.grade_order
        """
    )
    summary_df = con.execute("SELECT * FROM grade_summary ORDER BY grade_order").df()

    conc_df = con.execute(
        """
        WITH yr_totals AS (
            SELECT year,
                   snapshot_month,
                   SUM(rows)::BIGINT AS performing_loans,
                   SUM(total_balance)::DOUBLE AS performing_balance
            FROM tmp_dec_grade_stats
            WHERE grade <> 'D'
            GROUP BY 1, 2
        ),
        shares AS (
            SELECT d.year,
                   d.snapshot_month,
                   y.performing_loans,
                   y.performing_balance,
                   d.grade,
                   d.rows::DOUBLE / NULLIF(y.performing_loans::DOUBLE, 0.0) AS loan_share,
                   d.total_balance / NULLIF(y.performing_balance, 0.0) AS balance_share
            FROM tmp_dec_grade_stats d
            JOIN yr_totals y
              ON y.year = d.year
             AND y.snapshot_month = d.snapshot_month
            WHERE d.grade <> 'D'
        )
        SELECT year,
               snapshot_month,
               MAX(performing_loans)::BIGINT AS performing_loans,
               MAX(performing_balance)::DOUBLE AS performing_balance,
               MAX(loan_share) AS max_loan_share,
               ARG_MAX(grade, loan_share) AS top_loan_grade,
               MAX(balance_share) AS max_balance_share,
               ARG_MAX(grade, balance_share) AS top_balance_grade
        FROM shares
        GROUP BY 1, 2
        ORDER BY 1
        """
    ).df()
    return summary_df, conc_df, first_dec, latest_dec


def build_grade_migration(
    con: duckdb.DuckDBPyConnection,
    cut_date: date,
) -> tuple[pd.DataFrame, date | None, date | None, date | None]:
    # Compute 12-month December-to-December grade migration matrices for pooled years and the latest year
    # Deduplicate December dates first, then join t and t+12 snapshots on (snapshot_month, loan_id)
    cut_iso = cut_date.isoformat()
    pair_bounds = con.execute(
        f"""
        WITH dec_months AS (
            SELECT DISTINCT snapshot_month
            FROM rating_grades
            WHERE MONTH(snapshot_month) = 12
              AND snapshot_month <= DATE '{cut_iso}'
        )
        SELECT MIN(a.snapshot_month), MAX(a.snapshot_month), MAX(b.snapshot_month)
        FROM dec_months a
        JOIN dec_months b
          ON b.snapshot_month = (a.snapshot_month + INTERVAL '12 months')::DATE
        """
    ).fetchone()
    first_t, latest_t, latest_t12 = pair_bounds[0], pair_bounds[1], pair_bounds[2]
    if first_t is None or latest_t is None or latest_t12 is None:
        pooled_label = "none"
        latest_label = "none"
        latest_t_use = None
        latest_t12_use = None
    else:
        pooled_label = f"{first_t:%Y-%m} to {latest_t12:%Y-%m}"
        latest_label = f"{latest_t:%Y-%m} to {latest_t12:%Y-%m}"
        latest_t_use = latest_t
        latest_t12_use = latest_t12

    mig_sql = grade_migration_sql(
        "rating_grades",
        "master_rating_scale",
        cut_iso,
        pooled_label,
        latest_label,
        latest_t_use,
    )
    con.execute(f"CREATE OR REPLACE TABLE grade_migration AS {mig_sql}")
    mig_df = con.execute("SELECT * FROM grade_migration ORDER BY CASE WHEN scope = 'pooled' THEN 1 ELSE 2 END, from_order, to_order").df()
    return mig_df, first_t, latest_t_use, latest_t12_use


def run_checks(
    con: duckdb.DuckDBPyConnection,
    checks: Checks,
    scale_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    mig_df: pd.DataFrame,
    conc_df: pd.DataFrame,
    pd_floor: float,
    cut_date: date,
    dev_cut: date,
    latest_t: date | None,
    sample: bool,
) -> float | None:
    # Execute all known-answer self-tests and independent Step 2.6 validation checks
    # Verify bounds, calibrated grade_pd, PD finiteness/range, source parity, bisect reassignment, Spearman, migration, concentration, and recount
    for name, ok, detail in run_self_tests(pd_floor):
        checks.add(name, ok, detail)

    cut_iso = cut_date.isoformat()
    mature_sql = pd_common.mature_window_sql("snapshot_month")
    cutoffs = pd_common.rating_scale_cutoffs(pd_floor, UPPER_LADDER_PD, NUM_PERFORMING_GRADES)

    # Check 1a: verify master_rating_scale bounds match closed-form ladder for all 14 cutoffs and grade_pd is monotone & bounded
    # Check lower_1 = 0, lower_g = upper_{g-1}, upper_15 IS NULL, midpoint_pd, non-decreasing grade_pd in [pd_floor, 1], and D
    stored_scale = con.execute("SELECT * FROM master_rating_scale ORDER BY grade_order").df()
    perf = stored_scale[stored_scale["grade"] != "D"].reset_index(drop=True)
    lowers = perf["lower_pd"].to_numpy(dtype=float)
    uppers_14 = perf["upper_pd"].iloc[:-1].to_numpy(dtype=float)
    mids = perf["midpoint_pd"].to_numpy(dtype=float)
    gpds = perf["grade_pd"].to_numpy(dtype=float)
    exp_uppers = np.array(cutoffs, dtype=float)
    uppers_match = bool(np.allclose(uppers_14, exp_uppers, atol=1e-15, rtol=0.0))
    contiguous = bool(
        abs(lowers[0]) == 0.0
        and np.allclose(lowers[1:], uppers_14, atol=1e-15, rtol=0.0)
        and pd.isna(perf["upper_pd"].iloc[-1])
    )
    strict_inc_bounds = bool(
        np.all(np.diff(lowers) > 0.0)
        and np.all(np.diff(uppers_14) > 0.0)
        and np.all(np.diff(mids) > 0.0)
    )
    exp_mids = np.array(
        [pd_floor]
        + [math.sqrt(float(lowers[i]) * float(uppers_14[i])) for i in range(1, NUM_PERFORMING_GRADES - 1)]
        + [math.sqrt(float(lowers[-1]) * UPPER_LADDER_PD)],
        dtype=float,
    )
    mid_match = bool(np.allclose(mids, exp_mids, atol=1e-15, rtol=0.0))
    gpd_valid = bool(
        np.all(np.isfinite(gpds))
        and np.all(gpds >= pd_floor - 1e-15)
        and np.all(gpds <= 1.0)
        and np.all(np.diff(gpds) >= -1e-15)
    )
    d_row = stored_scale[stored_scale["grade"] == "D"].iloc[0]
    d_ok = (
        pd.isna(d_row["lower_pd"])
        and pd.isna(d_row["upper_pd"])
        and abs(float(d_row["midpoint_pd"]) - 1.0) < 1e-15
        and abs(float(d_row["grade_pd"]) - 1.0) < 1e-15
    )
    checks.add(
        "scale_bounds_strict_contiguous",
        len(stored_scale) == 16 and uppers_match and contiguous and strict_inc_bounds and mid_match and gpd_valid and d_ok,
        f"grades={len(stored_scale)}, uppers_14_match={uppers_match}, contiguous={contiguous}, "
        f"mid_diff={float(np.max(np.abs(mids - exp_mids))):.2e}, grade_pd_monotone_bounded={gpd_valid}",
    )

    # Check 1b: independently recompute grade_pd from pd_estimates via Python bisect_left and PAVA
    # Avoid reusing grade_case_sql by pulling only (year, ttc_pd, outcome) or grouping by exact distinct ttc_pd
    dev_distinct = con.execute(
        f"""
        SELECT YEAR(snapshot_month)::INTEGER AS year,
               ttc_pd::DOUBLE AS ttc_pd,
               COUNT(*)::BIGINT AS rows,
               SUM((outcome = 'default')::BIGINT)::BIGINT AS defaults
        FROM pd_estimates
        WHERE in_model_sample
          AND split = 'train'
          AND MONTH(snapshot_month) = 12
          AND snapshot_month <= DATE '{dev_cut.isoformat()}'
          AND {mature_sql}
          AND outcome IN ('default', 'no_default')
        GROUP BY 1, 2
        """
    ).df()
    dev_distinct["grade_order"] = [
        int(pd_common.assign_grade_bisect(float(p), cutoffs)) for p in dev_distinct["ttc_pd"].to_numpy(dtype=float)
    ]
    dev_distinct["sum_ttc_pd"] = dev_distinct["ttc_pd"] * dev_distinct["rows"]
    recal_yearly = dev_distinct.groupby(["grade_order", "year"], as_index=False)[["rows", "defaults", "sum_ttc_pd"]].sum()
    recal_df = calibrate_grade_pds_from_yearly_df(build_geometric_ladder(pd_floor), recal_yearly, pd_floor)
    recal_mismatches = []
    max_gpd_diff = 0.0
    for s_row, r_row in zip(
        stored_scale.sort_values("grade_order").itertuples(),
        recal_df.sort_values("grade_order").itertuples(),
    ):
        g_diff = abs(float(s_row.grade_pd) - float(r_row.grade_pd))
        max_gpd_diff = max(max_gpd_diff, g_diff)
        ok_row = (
            s_row.grade == r_row.grade
            and int(s_row.years_used) == int(r_row.years_used)
            and int(s_row.dev_rows) == int(r_row.dev_rows)
            and int(s_row.defaults_used) == int(r_row.defaults_used)
            and pd_common.scale_aware_close(s_row.observed_lra_pd, r_row.observed_lra_pd, rel_tol=1e-12, abs_tol=1e-12)
            and pd_common.scale_aware_close(s_row.mean_ttc_pd_dev, r_row.mean_ttc_pd_dev, rel_tol=1e-12, abs_tol=1e-12)
            and pd_common.scale_aware_close(s_row.grade_pd, r_row.grade_pd, rel_tol=1e-12, abs_tol=1e-12)
        )
        if not ok_row:
            recal_mismatches.append(s_row.grade)
    checks.add(
        "grade_pd_recomputed_from_source",
        len(recal_mismatches) == 0,
        f"mismatched_grades={recal_mismatches or 'none'}, max_grade_pd_diff={max_gpd_diff:.2e}",
    )

    # Check 1c: verify finite and valid PD ranges across all rating_grades rows
    # Reject NULL, NaN, +/-Inf, ttc_pd < pd_floor or > 1, pit_pd < 0 or > 1, and non-null PDs on D
    range_row = con.execute(
        f"""
        SELECT COUNT(*) FILTER (
                   WHERE grade <> 'D'
                     AND (ttc_pd IS NULL OR NOT ISFINITE(ttc_pd) OR ttc_pd < {pd_floor - 1e-15!r} OR ttc_pd > 1.0)
               )::BIGINT AS bad_ttc,
               COUNT(*) FILTER (
                   WHERE grade <> 'D'
                     AND (pit_pd IS NULL OR NOT ISFINITE(pit_pd) OR pit_pd < 0.0 OR pit_pd > 1.0)
               )::BIGINT AS bad_pit,
               COUNT(*) FILTER (
                   WHERE grade = 'D' AND (ttc_pd IS NOT NULL OR pit_pd IS NOT NULL)
               )::BIGINT AS bad_d_pds,
               COUNT(*) FILTER (WHERE grade IS NULL)::BIGINT AS null_grades
        FROM rating_grades
        """
    ).fetchone()
    bad_ttc, bad_pit, bad_d_pds, null_grades = [int(v) for v in range_row]
    checks.add(
        "rating_grades_pds_finite_and_in_range",
        bad_ttc == 0 and bad_pit == 0 and bad_d_pds == 0 and null_grades == 0,
        f"bad_ttc={bad_ttc}, bad_pit={bad_pit}, bad_d_pds={bad_d_pds}, null_grades={null_grades}",
    )

    # Check 1d: two-way key parity, carried PD parity, and book_snapshots outcome parity against sources
    # Compare keys both ways (missing and extra), duplicate keys, ttc_pd/pit_pd payloads, and outcome_12m vs outcome
    parity_row = con.execute(
        f"""
        WITH dup_keys AS (
            SELECT COUNT(*)::BIGINT AS dups
            FROM (
                SELECT snapshot_month, loan_id
                FROM rating_grades
                GROUP BY 1, 2
                HAVING COUNT(*) > 1
            )
        ),
        missing_perf AS (
            SELECT COUNT(*)::BIGINT AS cnt
            FROM (
                SELECT snapshot_month, loan_id FROM pd_estimates WHERE snapshot_month <= DATE '{cut_iso}'
                EXCEPT
                SELECT snapshot_month, loan_id FROM rating_grades WHERE grade <> 'D'
            )
        ),
        extra_perf AS (
            SELECT COUNT(*)::BIGINT AS cnt
            FROM (
                SELECT snapshot_month, loan_id FROM rating_grades WHERE grade <> 'D'
                EXCEPT
                SELECT snapshot_month, loan_id FROM pd_estimates WHERE snapshot_month <= DATE '{cut_iso}'
            )
        ),
        missing_def AS (
            SELECT COUNT(*)::BIGINT AS cnt
            FROM (
                SELECT snapshot_month, loan_id FROM book_snapshots
                WHERE snapshot_month <= DATE '{cut_iso}'
                  AND default_status_adjusted IN ('in_default', 'in_probation')
                EXCEPT
                SELECT snapshot_month, loan_id FROM rating_grades WHERE grade = 'D'
            )
        ),
        extra_def AS (
            SELECT COUNT(*)::BIGINT AS cnt
            FROM (
                SELECT snapshot_month, loan_id FROM rating_grades WHERE grade = 'D'
                EXCEPT
                SELECT snapshot_month, loan_id FROM book_snapshots
                WHERE snapshot_month <= DATE '{cut_iso}'
                  AND default_status_adjusted IN ('in_default', 'in_probation')
            )
        ),
        payload_diff AS (
            SELECT COUNT(*)::BIGINT AS cnt
            FROM rating_grades r
            JOIN pd_estimates p
              ON p.snapshot_month = r.snapshot_month
             AND p.loan_id = r.loan_id
            WHERE p.snapshot_month <= DATE '{cut_iso}'
              AND (r.ttc_pd IS DISTINCT FROM p.ttc_pd OR r.pit_pd IS DISTINCT FROM p.pit_pd)
        ),
        dec_outcome_diff AS (
            SELECT COUNT(*)::BIGINT AS cnt
            FROM pd_estimates p
            JOIN book_snapshots b
              ON b.snapshot_month = p.snapshot_month
             AND b.loan_id = p.loan_id
            WHERE MONTH(p.snapshot_month) = 12
              AND p.snapshot_month <= DATE '{cut_iso}'
              AND MONTH(b.snapshot_month) = 12
              AND b.snapshot_month <= DATE '{cut_iso}'
              AND (
                   (p.outcome IS NOT NULL AND b.outcome_12m IS DISTINCT FROM p.outcome)
                OR (p.outcome IS NULL AND b.outcome_12m <> 'censored')
              )
        )
        SELECT d.dups, mp.cnt, ep.cnt, md.cnt, ed.cnt, pdiff.cnt, ocd.cnt
        FROM dup_keys d, missing_perf mp, extra_perf ep, missing_def md, extra_def ed, payload_diff pdiff, dec_outcome_diff ocd
        """
    ).fetchone()
    dups, miss_p, extra_p, miss_d, extra_d, payload_diff, outcome_diff = [int(v) for v in parity_row]
    checks.add(
        "rating_grades_keys_and_payload_parity",
        dups == 0 and miss_p == 0 and extra_p == 0 and miss_d == 0 and extra_d == 0 and payload_diff == 0 and outcome_diff == 0,
        f"dups={dups}, perf_missing={miss_p}, perf_extra={extra_p}, D_missing={miss_d}, "
        f"D_extra={extra_d}, pd_payload_diff={payload_diff}, dec_outcome_diff={outcome_diff}",
    )

    # Check 1e: independent reassignment via SQL interval join on source pd_estimates plus Python bisect_left
    # Verify every performing row falls in exactly one master_rating_scale interval and matches Python interval search
    interval_bad = int(
        con.execute(
            f"""
            SELECT COUNT(*)::BIGINT
            FROM (
                SELECT p.snapshot_month, p.loan_id, r.grade,
                       COUNT(s.grade) AS matches, MAX(s.grade) AS matched_grade
                FROM pd_estimates p
                JOIN rating_grades r
                  ON r.snapshot_month = p.snapshot_month
                 AND r.loan_id = p.loan_id
                LEFT JOIN master_rating_scale s
                  ON s.grade <> 'D'
                 AND (
                      (s.grade_order = 1 AND p.ttc_pd >= s.lower_pd AND p.ttc_pd <= s.upper_pd)
                   OR (s.grade_order BETWEEN 2 AND 14 AND p.ttc_pd > s.lower_pd AND p.ttc_pd <= s.upper_pd)
                   OR (s.grade_order = 15 AND p.ttc_pd > s.lower_pd AND p.ttc_pd <= 1.0)
                 )
                WHERE p.snapshot_month <= DATE '{cut_iso}'
                GROUP BY p.snapshot_month, p.loan_id, r.grade
                HAVING COUNT(s.grade) <> 1 OR MAX(s.grade) <> r.grade
            )
            """
        ).fetchone()[0]
    )
    n_perf = int(con.execute("SELECT COUNT(*) FROM rating_grades WHERE grade <> 'D'").fetchone()[0])
    if sample or n_perf <= PYTHON_CHECK_SAMPLE_CAP:
        py_rows = con.execute("SELECT ttc_pd::DOUBLE, grade FROM rating_grades WHERE grade <> 'D'").fetchall()
        py_scope = f"all {len(py_rows):,} performing rows"
    else:
        mod_n = max(1, n_perf // PYTHON_CHECK_SAMPLE_CAP)
        py_rows = con.execute(
            f"""
            SELECT ttc_pd::DOUBLE, grade
            FROM rating_grades
            WHERE grade <> 'D'
              AND MOD(ABS(HASH(loan_id, snapshot_month)), {mod_n}) = 0
            LIMIT {PYTHON_CHECK_SAMPLE_CAP}
            """
        ).fetchall()
        py_scope = f"hash-sample {len(py_rows):,} performing rows (mod {mod_n})"
    bisect_mismatches = sum(
        1 for pd_val, stored_g in py_rows if pd_common.assign_grade_bisect(float(pd_val), cutoffs) != stored_g
    )
    checks.add(
        "every_pd_in_exactly_one_grade",
        interval_bad == 0 and bisect_mismatches == 0 and len(py_rows) > 0,
        f"sql_interval_mismatches={interval_bad}, bisect_mismatches={bisect_mismatches} ({py_scope})",
    )

    # Check 2: observed default rate rises with grade (Spearman >= 0.9 - 1e-9 on mature grades with >= 20 rows)
    # Guard <2 eligible grades or constant rates cleanly as WARN without crashing
    sp_scipy, sp_indep, n_sp_grades, min_sp_rows, sp_status = safe_spearman_monotone(summary_df)
    if sp_status != "ok":
        checks.warn(
            "observed_rate_monotone_spearman",
            f"unavailable ({sp_status}): grades_checked={n_sp_grades}, min_rows={min_sp_rows:,}",
        )
    else:
        sp_match = math.isfinite(sp_scipy) and math.isfinite(sp_indep) and abs(sp_scipy - sp_indep) < STAT_TOL
        sp_detail = (
            f"grades_checked={n_sp_grades} (min_rows={min_sp_rows:,}), "
            f"spearman={sp_scipy:.6f} (indep={sp_indep:.6f}, threshold>={SPEARMAN_WARN:.1f})"
        )
        if not sp_match:
            checks.add("observed_rate_monotone_spearman", False, f"Spearman recompute mismatch: {sp_detail}")
        elif sp_scipy >= SPEARMAN_WARN - SPEARMAN_TOL:
            checks.add("observed_rate_monotone_spearman", True, sp_detail)
        else:
            checks.warn("observed_rate_monotone_spearman", sp_detail)

    # Check 3a: migration cells match an independent SQL recompute from rating_grades
    # Deduplicate December dates first to avoid any quadratic date-row join
    if latest_t is None:
        recomp_mig_sql = """
            WITH scopes AS (SELECT 'pooled' AS scope UNION ALL SELECT 'latest_year')
            SELECT s.scope, f.grade AS from_grade, tg.to_grade,
                   0::BIGINT AS loans, 0::BIGINT AS from_grade_total
            FROM scopes s
            CROSS JOIN master_rating_scale f
            CROSS JOIN (SELECT grade AS to_grade FROM master_rating_scale UNION ALL SELECT 'exited') tg
        """
    else:
        recomp_mig_sql = f"""
            WITH dec_rg AS (
                SELECT snapshot_month, loan_id, grade
                FROM rating_grades
                WHERE MONTH(snapshot_month) = 12
                  AND snapshot_month <= DATE '{cut_iso}'
            ),
            dec_months AS (
                SELECT DISTINCT snapshot_month FROM dec_rg
            ),
            dec_pairs AS (
                SELECT a.snapshot_month AS t_month, b.snapshot_month AS t12_month
                FROM dec_months a
                JOIN dec_months b
                  ON b.snapshot_month = (a.snapshot_month + INTERVAL '12 months')::DATE
            ),
            raw AS (
                SELECT 'pooled' AS scope, a.grade AS from_grade, COALESCE(b.grade, 'exited') AS to_grade, COUNT(*)::BIGINT AS loans
                FROM dec_pairs p
                JOIN dec_rg a ON a.snapshot_month = p.t_month
                LEFT JOIN dec_rg b ON b.snapshot_month = p.t12_month AND b.loan_id = a.loan_id
                GROUP BY 1, 2, 3
                UNION ALL
                SELECT 'latest_year' AS scope, a.grade AS from_grade, COALESCE(b.grade, 'exited') AS to_grade, COUNT(*)::BIGINT AS loans
                FROM dec_rg a
                LEFT JOIN dec_rg b ON b.snapshot_month = DATE '{(date(latest_t.year + 1, 12, 1)).isoformat()}' AND b.loan_id = a.loan_id
                WHERE a.snapshot_month = DATE '{latest_t.isoformat()}'
                GROUP BY 1, 2, 3
            ),
            grid AS (
                SELECT s.scope, f.grade AS from_grade, tg.to_grade
                FROM (VALUES ('pooled'), ('latest_year')) s(scope)
                CROSS JOIN master_rating_scale f
                CROSS JOIN (SELECT grade AS to_grade FROM master_rating_scale UNION ALL SELECT 'exited') tg
            ),
            joined AS (
                SELECT g.scope, g.from_grade, g.to_grade, COALESCE(r.loans, 0)::BIGINT AS loans
                FROM grid g
                LEFT JOIN raw r USING (scope, from_grade, to_grade)
            )
            SELECT scope, from_grade, to_grade, loans,
                   SUM(loans) OVER (PARTITION BY scope, from_grade)::BIGINT AS from_grade_total
            FROM joined
        """
    check_matches_recompute(
        con,
        checks,
        "grade_migration_matches_recompute",
        "SELECT scope, from_grade, to_grade, loans, from_grade_total FROM grade_migration",
        recomp_mig_sql,
    )

    # Check 3b: compare stored starting totals against direct counts from eligible starting December snapshots
    # Count starting grades directly before any destination (t+12m) join
    if latest_t is None:
        checks.warn("migration_starting_counts_and_diagonal", "fewer than 2 consecutive Decembers; 0 migration pairs")
    else:
        direct_starts = con.execute(
            f"""
            WITH dec_months AS (
                SELECT DISTINCT snapshot_month
                FROM rating_grades
                WHERE MONTH(snapshot_month) = 12
                  AND snapshot_month <= DATE '{cut_iso}'
            ),
            t_months AS (
                SELECT DISTINCT a.snapshot_month AS t_month
                FROM dec_months a
                JOIN dec_months b
                  ON b.snapshot_month = (a.snapshot_month + INTERVAL '12 months')::DATE
            )
            SELECT 'pooled' AS scope, r.grade AS from_grade, COUNT(*)::BIGINT AS start_cnt
            FROM rating_grades r
            JOIN t_months t ON t.t_month = r.snapshot_month
            GROUP BY 1, 2
            UNION ALL
            SELECT 'latest_year' AS scope, r.grade AS from_grade, COUNT(*)::BIGINT AS start_cnt
            FROM rating_grades r
            WHERE r.snapshot_month = DATE '{latest_t.isoformat()}'
            GROUP BY 1, 2
            """
        ).fetchall()
        start_map = {(r[0], r[1]): int(r[2]) for r in direct_starts}
        mig_row_sum_bad = 0
        mig_totals_ok = True
        diag_details = []
        for scope_key in ("pooled", "latest_year"):
            sub = mig_df[mig_df["scope"] == scope_key]
            row_sums = sub.groupby("from_grade", as_index=False).agg(
                sum_loans=("loans", "sum"),
                from_total=("from_grade_total", "first"),
                sum_rate=("migration_rate", "sum"),
            )
            for row in row_sums.itertuples():
                expected_start = start_map.get((scope_key, row.from_grade), 0)
                if int(row.sum_loans) != expected_start or int(row.from_total) != expected_start:
                    mig_row_sum_bad += 1
                if expected_start > 0 and abs(float(row.sum_rate) - 1.0) > STAT_TOL:
                    mig_row_sum_bad += 1
            tot_stored = int(sub["loans"].sum())
            diag_stored = int(sub.loc[sub["from_grade"] == sub["to_grade"], "loans"].sum())
            expected_tot = sum(cnt for (sc, _), cnt in start_map.items() if sc == scope_key)
            if tot_stored != expected_tot:
                mig_totals_ok = False
            diag_share = diag_stored / tot_stored if tot_stored > 0 else 0.0
            diag_details.append(f"{scope_key}: pairs={tot_stored:,}, diag_share={diag_share:.2%}")
        checks.add(
            "migration_starting_counts_and_diagonal",
            mig_row_sum_bad == 0 and mig_totals_ok,
            f"starting_count_mismatches={mig_row_sum_bad}; " + "; ".join(diag_details),
        )

    # Check 4a: independently recompute yearly concentration from source pd_estimates, scale bounds, and book_snapshots
    # Build performing-book denominators directly from book_snapshots rather than reusing tmp_dec_grade_stats
    conc_recomp = con.execute(
        f"""
        WITH dec_perf_denom AS (
            SELECT YEAR(snapshot_month)::INTEGER AS year,
                   snapshot_month,
                   COUNT(*)::BIGINT AS performing_loans,
                   SUM(balance)::DOUBLE AS performing_balance
            FROM book_snapshots
            WHERE MONTH(snapshot_month) = 12
              AND snapshot_month <= DATE '{cut_iso}'
              AND default_status_adjusted = 'performing'
            GROUP BY 1, 2
        ),
        dec_grade_num AS (
            SELECT YEAR(p.snapshot_month)::INTEGER AS year,
                   p.snapshot_month,
                   s.grade,
                   COUNT(*)::BIGINT AS loans,
                   SUM(b.balance)::DOUBLE AS balance
            FROM pd_estimates p
            JOIN book_snapshots b
              ON b.snapshot_month = p.snapshot_month
             AND b.loan_id = p.loan_id
            JOIN master_rating_scale s
              ON s.grade <> 'D'
             AND (
                  (s.grade_order = 1 AND p.ttc_pd >= s.lower_pd AND p.ttc_pd <= s.upper_pd)
               OR (s.grade_order BETWEEN 2 AND 14 AND p.ttc_pd > s.lower_pd AND p.ttc_pd <= s.upper_pd)
               OR (s.grade_order = 15 AND p.ttc_pd > s.lower_pd AND p.ttc_pd <= 1.0)
             )
            WHERE MONTH(p.snapshot_month) = 12
              AND p.snapshot_month <= DATE '{cut_iso}'
              AND MONTH(b.snapshot_month) = 12
              AND b.snapshot_month <= DATE '{cut_iso}'
            GROUP BY 1, 2, 3
        ),
        shares AS (
            SELECT n.year,
                   n.snapshot_month,
                   d.performing_loans,
                   d.performing_balance,
                   n.grade,
                   n.loans::DOUBLE / NULLIF(d.performing_loans::DOUBLE, 0.0) AS loan_share,
                   n.balance / NULLIF(d.performing_balance, 0.0) AS balance_share
            FROM dec_grade_num n
            JOIN dec_perf_denom d
              ON d.year = n.year
             AND d.snapshot_month = n.snapshot_month
        )
        SELECT year,
               snapshot_month,
               MAX(performing_loans)::BIGINT AS performing_loans,
               MAX(performing_balance)::DOUBLE AS performing_balance,
               MAX(loan_share) AS max_loan_share,
               ARG_MAX(grade, loan_share) AS top_loan_grade,
               MAX(balance_share) AS max_balance_share,
               ARG_MAX(grade, balance_share) AS top_balance_grade
        FROM shares
        GROUP BY 1, 2
        ORDER BY 1
        """
    ).df()
    conc_years_ok = list(conc_df["year"].astype(int)) == list(conc_recomp["year"].astype(int))
    conc_mismatch = 0
    max_conc_rel = 0.0
    if conc_years_ok:
        for c_r, r_r in zip(conc_df.itertuples(), conc_recomp.itertuples()):
            bal_rel = abs(float(c_r.performing_balance) - float(r_r.performing_balance)) / max(
                1.0, abs(float(c_r.performing_balance)), abs(float(r_r.performing_balance))
            )
            max_conc_rel = max(max_conc_rel, bal_rel)
            ok_yr = (
                int(c_r.performing_loans) == int(r_r.performing_loans)
                and str(c_r.top_loan_grade) == str(r_r.top_loan_grade)
                and str(c_r.top_balance_grade) == str(r_r.top_balance_grade)
                and pd_common.scale_aware_close(c_r.performing_balance, r_r.performing_balance, rel_tol=1e-12, abs_tol=1e-12)
                and pd_common.scale_aware_close(c_r.max_loan_share, r_r.max_loan_share, rel_tol=1e-12, abs_tol=1e-12)
                and pd_common.scale_aware_close(c_r.max_balance_share, r_r.max_balance_share, rel_tol=1e-12, abs_tol=1e-12)
            )
            if not ok_yr:
                conc_mismatch += 1
    checks.add(
        "concentration_recomputed_from_sources",
        conc_years_ok and conc_mismatch == 0 and len(conc_df) > 0,
        f"years={len(conc_df)}, year_keys_match={conc_years_ok}, mismatches={conc_mismatch}, max_bal_rel={max_conc_rel:.2e}",
    )

    # Check 4b: concentration limit across all December snapshots (WARN > 30%, FAIL > 50%)
    # Check both loan count share and balance share across performing grades 1..15
    max_loan_idx = int(conc_df["max_loan_share"].idxmax())
    max_bal_idx = int(conc_df["max_balance_share"].idxmax())
    max_loan_row = conc_df.loc[max_loan_idx]
    max_bal_row = conc_df.loc[max_bal_idx]
    max_loan_share = float(max_loan_row["max_loan_share"])
    max_bal_share = float(max_bal_row["max_balance_share"])
    over_30 = conc_df[
        (conc_df["max_loan_share"] > CONCENTRATION_WARN) | (conc_df["max_balance_share"] > CONCENTRATION_WARN)
    ]
    conc_detail = (
        f"peak_loan_share={max_loan_share:.2%} ({int(max_loan_row['year'])} G{max_loan_row['top_loan_grade']}), "
        f"peak_balance_share={max_bal_share:.2%} ({int(max_bal_row['year'])} G{max_bal_row['top_balance_grade']})"
    )
    checks.add(
        "concentration_limit_50pct",
        max_loan_share <= CONCENTRATION_FAIL and max_bal_share <= CONCENTRATION_FAIL,
        f"{conc_detail} (hard cap {CONCENTRATION_FAIL:.0%})",
    )
    if not over_30.empty:
        flagged = ", ".join(
            f"{int(r.year)}(loan={r.max_loan_share:.1%}/G{r.top_loan_grade}, bal={r.max_balance_share:.1%}/G{r.top_balance_grade})"
            for r in over_30.itertuples()
        )
        checks.warn(
            "concentration_limit_30pct",
            f"{len(over_30)} December snapshot(s) exceed {CONCENTRATION_WARN:.0%}: {flagged}",
        )
    else:
        checks.add(
            "concentration_limit_30pct",
            True,
            f"all {len(conc_df)} December snapshots <= {CONCENTRATION_WARN:.0%} ({conc_detail})",
        )

    # Check 5: independent summary recount from rating_grades + book_snapshots + pd_estimates including latest-December fields
    # Compare pooled, balance, outcome, and latest-December columns with scale-aware tolerances
    latest_dec_iso = str(conc_df["snapshot_month"].max())[:10]
    recount_sql = f"""
        WITH per_snapshot_grade AS (
            SELECT r.snapshot_month,
                   r.grade,
                   COUNT(*)::BIGINT AS snap_rows,
                   COUNT(*) FILTER (WHERE {pd_common.mature_window_sql('r.snapshot_month')} AND p.outcome IS NOT NULL)::BIGINT AS snap_outcome_rows,
                   COUNT(*) FILTER (WHERE {pd_common.mature_window_sql('r.snapshot_month')} AND p.outcome = 'default')::BIGINT AS snap_defaults,
                   COALESCE(SUM(r.ttc_pd), 0.0)::DOUBLE AS sum_ttc_pd,
                   COUNT(r.ttc_pd)::BIGINT AS cnt_ttc_pd,
                   COALESCE(SUM(b.balance), 0.0)::DOUBLE AS snap_balance
            FROM rating_grades r
            JOIN book_snapshots b
              ON b.snapshot_month = r.snapshot_month
             AND b.loan_id = r.loan_id
            LEFT JOIN pd_estimates p
              ON p.snapshot_month = r.snapshot_month
             AND p.loan_id = r.loan_id
            WHERE MONTH(r.snapshot_month) = 12
              AND r.snapshot_month <= DATE '{cut_iso}'
              AND MONTH(b.snapshot_month) = 12
              AND b.snapshot_month <= DATE '{cut_iso}'
            GROUP BY 1, 2
        ),
        by_grade AS (
            SELECT grade,
                   SUM(snap_rows)::BIGINT AS december_rows,
                   SUM(snap_outcome_rows)::BIGINT AS december_rows_with_outcome,
                   SUM(snap_defaults)::BIGINT AS defaults,
                   CASE WHEN SUM(snap_outcome_rows) > 0
                        THEN SUM(snap_defaults)::DOUBLE / SUM(snap_outcome_rows)::DOUBLE
                        ELSE NULL END AS observed_default_rate,
                   CASE WHEN SUM(cnt_ttc_pd) > 0
                        THEN SUM(sum_ttc_pd) / SUM(cnt_ttc_pd)::DOUBLE
                        ELSE NULL END AS mean_ttc_pd,
                   SUM(snap_balance)::DOUBLE AS total_balance,
                   COALESCE(SUM(snap_rows) FILTER (WHERE snapshot_month = DATE '{latest_dec_iso}'), 0)::BIGINT AS latest_december_rows,
                   COALESCE(SUM(snap_balance) FILTER (WHERE snapshot_month = DATE '{latest_dec_iso}'), 0.0)::DOUBLE AS latest_december_balance
            FROM per_snapshot_grade
            GROUP BY 1
        ),
        tot AS (
            SELECT SUM(december_rows)::DOUBLE AS tot_rows,
                   SUM(total_balance)::DOUBLE AS tot_bal,
                   SUM(latest_december_rows)::DOUBLE AS tot_latest_rows,
                   SUM(latest_december_balance)::DOUBLE AS tot_latest_bal
            FROM by_grade
        )
        SELECT m.grade,
               COALESCE(g.december_rows, 0)::BIGINT AS december_rows,
               COALESCE(g.december_rows_with_outcome, 0)::BIGINT AS december_rows_with_outcome,
               COALESCE(g.defaults, 0)::BIGINT AS defaults,
               g.observed_default_rate,
               g.mean_ttc_pd,
               m.grade_pd,
               COALESCE(g.total_balance, 0.0)::DOUBLE AS total_balance,
               COALESCE(g.december_rows, 0)::DOUBLE / NULLIF(t.tot_rows, 0.0) AS share_of_rows,
               COALESCE(g.total_balance, 0.0)::DOUBLE / NULLIF(t.tot_bal, 0.0) AS share_of_balance,
               COALESCE(g.latest_december_rows, 0)::BIGINT AS latest_december_rows,
               COALESCE(g.latest_december_rows, 0)::DOUBLE / NULLIF(t.tot_latest_rows, 0.0) AS latest_share_of_rows,
               COALESCE(g.latest_december_balance, 0.0)::DOUBLE / NULLIF(t.tot_latest_bal, 0.0) AS latest_share_of_balance
        FROM master_rating_scale m
        LEFT JOIN by_grade g ON g.grade = m.grade
        CROSS JOIN tot t
    """
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "grade_summary_matches_rating_grades_recount",
        """
        SELECT grade,
               december_rows,
               december_rows_with_outcome,
               defaults,
               observed_default_rate,
               mean_ttc_pd,
               grade_pd,
               total_balance,
               share_of_rows,
               share_of_balance,
               latest_december_rows,
               latest_share_of_rows,
               latest_share_of_balance
        FROM grade_summary
        """,
        recount_sql,
        keys=["grade"],
        values=[
            "december_rows",
            "december_rows_with_outcome",
            "defaults",
            "observed_default_rate",
            "mean_ttc_pd",
            "grade_pd",
            "total_balance",
            "share_of_rows",
            "share_of_balance",
            "latest_december_rows",
            "latest_share_of_rows",
            "latest_share_of_balance",
        ],
        rel_tol=1e-9,
        abs_tol=1e-12,
    )

    sum_row_share = float(summary_df["share_of_rows"].sum())
    sum_bal_share = float(summary_df["share_of_balance"].sum())
    sum_lat_row_share = float(summary_df["latest_share_of_rows"].sum())
    sum_lat_bal_share = float(summary_df["latest_share_of_balance"].sum())
    checks.add(
        "grade_summary_shares_and_latest_totals",
        pd_common.scale_aware_close(sum_row_share, 1.0, rel_tol=1e-9, abs_tol=1e-12)
        and pd_common.scale_aware_close(sum_bal_share, 1.0, rel_tol=1e-9, abs_tol=1e-12)
        and pd_common.scale_aware_close(sum_lat_row_share, 1.0, rel_tol=1e-9, abs_tol=1e-12)
        and pd_common.scale_aware_close(sum_lat_bal_share, 1.0, rel_tol=1e-9, abs_tol=1e-12),
        f"pooled_row={sum_row_share:.12f}, pooled_bal={sum_bal_share:.12f}, "
        f"latest_row={sum_lat_row_share:.12f}, latest_bal={sum_lat_bal_share:.12f}",
    )

    return sp_scipy


def write_grade_distribution_chart(
    summary_df: pd.DataFrame,
    first_dec: date,
    latest_dec: date,
    chart_path: Path,
) -> None:
    # Plot loan share by master rating grade comparing the latest December snapshot against pooled history
    # Derive snapshot year span directly from the plotted December book and annotate peak bars cleanly
    df = summary_df.sort_values("grade_order")
    grades = df["grade"].tolist()
    pooled_share = df["share_of_rows"].to_numpy(dtype=float)
    latest_share = df["latest_share_of_rows"].to_numpy(dtype=float)
    x = np.arange(len(grades))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bars_pool = ax.bar(x - width / 2, pooled_share, width=width, color="#94a3b8", zorder=3)
    bars_lat = ax.bar(x + width / 2, latest_share, width=width, color="#1f4e78", zorder=4)

    for b, val in zip(bars_pool, pooled_share):
        if val >= 0.015:
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 0.003,
                f"{val * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color="#475569",
                rotation=90,
            )
    for b, val in zip(bars_lat, latest_share):
        if val >= 0.015:
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 0.003,
                f"{val * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#1f4e78",
                rotation=90,
            )

    peak_pool_idx = int(np.argmax(pooled_share))
    peak_lat_idx = int(np.argmax(latest_share))
    y_max = float(max(latest_share.max(), pooled_share.max()))
    ax.annotate(
        f"Pooled Decembers\n({first_dec:%Y}-{latest_dec:%Y})",
        xy=(x[peak_pool_idx] - width / 2, pooled_share[peak_pool_idx] + 0.042),
        xytext=(-0.55, y_max * 1.14),
        fontsize=8.6,
        fontweight="bold",
        color="#475569",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9),
    )
    ax.annotate(
        f"Latest Dec ({latest_dec:%Y-%m})",
        xy=(x[peak_lat_idx] + width / 2 + 0.04, latest_share[peak_lat_idx] * 0.90),
        xytext=(min(peak_lat_idx + 1.6, len(grades) - 4.5), y_max * 1.04),
        fontsize=9.0,
        fontweight="bold",
        color="#1f4e78",
        arrowprops=dict(arrowstyle="->", color="#1f4e78", lw=0.9),
    )

    g1_5_lat = float(latest_share[:5].sum())
    g1_5_pool = float(pooled_share[:5].sum())
    ax.set_xticks(x)
    ax.set_xticklabels(grades)
    ax.set_ylim(0.0, y_max * 1.32)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_xlabel("Master rating grade (1 = lowest risk, 15 = highest performing risk, D = default/probation)")
    ax.set_ylabel("Share of open December loans")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cbd5e0")

    ax.set_title(
        f"Latest book ({latest_dec:%Y-%m}) holds {g1_5_lat:.1%} in Grades 1-5 vs {g1_5_pool:.1%} in pooled history\n"
        f"Share of December open loans ({first_dec:%Y}-{latest_dec:%Y}) by master rating grade; Grades 11-15 and D hold tail and defaulted exposures",
        loc="left",
        fontsize=10.2,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def write_observed_vs_grade_pd_chart(
    summary_df: pd.DataFrame,
    spearman_val: float | None,
    chart_path: Path,
) -> None:
    # Plot mature December observed 12-month default rate against calibrated capital grade_pd on a log scale
    # Derive title and monotonicity claim from the plotted data and point every label to its own grade value
    perf = summary_df[summary_df["grade"] != "D"].sort_values("grade_order")
    grades = perf["grade_order"].to_numpy(dtype=int)
    obs = perf["observed_default_rate"].to_numpy(dtype=float)
    gpd = perf["grade_pd"].to_numpy(dtype=float)
    mids = perf["midpoint_pd"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10.8, 5.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(grades, mids, color="#94a3b8", linewidth=1.2, linestyle=":", zorder=2)
    ax.plot(grades, gpd, color="#1f4e78", linewidth=2.2, linestyle="--", marker="s", markersize=4.8, zorder=3)
    valid = np.isfinite(obs) & (obs > 0)
    ax.plot(
        grades[valid],
        obs[valid],
        color="#1a202c",
        linewidth=2.3,
        marker="o",
        markersize=5.2,
        zorder=4,
    )

    for g, o_val in zip(grades[valid], obs[valid]):
        if g in (1, 5, 10):
            y_off = -14 if g in (1, 5) else 9
            ax.annotate(
                f"{o_val:.2%}",
                xy=(g, o_val),
                xytext=(0, y_off),
                textcoords="offset points",
                ha="center",
                fontsize=8.0,
                color="#1a202c",
                fontweight="bold",
            )

    if np.any(valid):
        last_g = int(grades[valid][-1])
        last_obs = float(obs[valid][-1])
        ax.annotate(
            f"Mature observed 12m rate ({last_obs:.1%} at G{last_g})",
            xy=(last_g, last_obs),
            xytext=(6.6, min(max(last_obs * 1.45, 0.36), 0.58)),
            fontsize=8.8,
            fontweight="bold",
            color="#1a202c",
            arrowprops=dict(arrowstyle="->", color="#1a202c", lw=0.8),
        )
    ax.annotate(
        f"Calibrated capital grade PD ({gpd[-1]:.1%} at G15)",
        xy=(15, gpd[-1]),
        xytext=(8.8, 0.015),
        fontsize=8.8,
        fontweight="bold",
        color="#1f4e78",
        arrowprops=dict(arrowstyle="->", color="#1f4e78", lw=0.8),
    )
    ax.annotate(
        f"Geometric scale midpoint ({mids[4]:.2%} at G5, {mids[-1]:.1%} at G15)",
        xy=(5, mids[4]),
        xytext=(1.2, 0.032),
        fontsize=8.2,
        color="#64748b",
        arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.7),
    )

    ax.set_yscale("log")
    ax.set_xticks(grades)
    ax.set_xlim(0.5, 15.7)
    ax.set_ylim(0.0002, 0.70)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax.set_xlabel("Master rating grade (1 = lowest risk, 15 = highest performing risk)")
    ax.set_ylabel("12-month PD / observed default rate (log scale)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", which="major", linestyle=":", alpha=0.5, color="#cbd5e0")

    obs_valid = obs[valid]
    strict_mono = len(obs_valid) == len(grades) and bool(np.all(np.diff(obs_valid) > 0.0))
    if spearman_val is None:
        headline = "Mature December observed default rate vs calibrated capital grade PD (Spearman r unavailable)"
    elif strict_mono:
        headline = f"Observed default rate rises monotonically across all {len(grades)} grades (Spearman r = {spearman_val:.3f})"
    else:
        headline = f"Observed default rate separates risk across performing grades (Spearman r = {spearman_val:.3f})"
    ax.set_title(
        f"{headline}\n"
        f"Pooled mature December observed default rate vs CRE36.82 capital grade PD (PAVA, 0.05% floor) and geometric midpoint",
        loc="left",
        fontsize=10.2,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    # Build master_rating_scale, rating_grades, grade_summary, and grade_migration, check and export
    # Commit DuckDB tables only after all validation checks pass, then write CSV and PNG outputs
    args = parse_args()
    checks = Checks()
    cut_month = settings()["data"]["data_cut_month"]
    cut_date = date.fromisoformat(cut_month + "-01")
    pd_floor = float(regulatory_parameters()["pd_floor"]["value"])
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            dev_cut = pd_common.development_cut(con)
            mature_cut = pd_common.mature_cutoff_date()
            scale_df = build_calibrated_scale(con, pd_floor, dev_cut)
            write_master_rating_scale(con, scale_df)
            rg_total, rg_perf, rg_def = build_rating_grades(con, scale_df, cut_date)
            summary_df, conc_df, first_dec, latest_dec = build_december_grade_stats_and_outputs(con, cut_date)
            mig_df, _, latest_t, _ = build_grade_migration(con, cut_date)

            print(
                f"Database: {'sample' if args.sample else 'full'} "
                f"(data_cut_month={cut_month}, dev_cut={dev_cut}, mature_cut={mature_cut})"
            )
            pava_cnt = int(scale_df["pava_adjusted"].sum())
            fb_cnt = int(scale_df["low_default_fallback_used"].sum())
            print(
                f"  master_rating_scale: {len(scale_df)} grades (1-15 performing + D; "
                f"CRE36.82 train mature Decembers; <20-default TTC fallback={fb_cnt}, PAVA adjusted={pava_cnt})"
            )
            print(f"  rating_grades rows: {rg_total:,} (performing={rg_perf:,}, grade D={rg_def:,})")
            pooled_sub = mig_df[mig_df["scope"] == "pooled"]
            latest_sub = mig_df[mig_df["scope"] == "latest_year"]
            pooled_tot = int(pooled_sub["loans"].sum())
            pooled_diag = int(pooled_sub.loc[pooled_sub["from_grade"] == pooled_sub["to_grade"], "loans"].sum())
            latest_tot = int(latest_sub["loans"].sum())
            latest_diag = int(latest_sub.loc[latest_sub["from_grade"] == latest_sub["to_grade"], "loans"].sum())
            p_diag_s = f"{pooled_diag / pooled_tot:.2%}" if pooled_tot > 0 else "n/a"
            l_diag_s = f"{latest_diag / latest_tot:.2%}" if latest_tot > 0 else "n/a"
            print(
                f"  grade_migration: pooled={pooled_tot:,} pairs (diag {p_diag_s}), "
                f"latest={latest_tot:,} pairs (diag {l_diag_s})"
            )
            yr_shares = ", ".join(
                f"{int(r.year)}={r.max_loan_share:.1%}(G{r.top_loan_grade})/{r.max_balance_share:.1%}(G{r.top_balance_grade})"
                for r in conc_df.itertuples()
            )
            print(f"  max December performing share by year (loans/bal): {yr_shares}")

            spearman_val = run_checks(
                con,
                checks,
                scale_df,
                summary_df,
                mig_df,
                conc_df,
                pd_floor,
                cut_date,
                dev_cut,
                latest_t,
                args.sample,
            )
            checks.finish()
            record_run(con, "2.6", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")

        output_dir.mkdir(parents=True, exist_ok=True)
        scale_csv = output_dir / "master_rating_scale.csv"
        summary_csv = output_dir / "grade_summary.csv"
        conc_csv = output_dir / "grade_concentration.csv"
        migration_csv = output_dir / "grade_migration.csv"
        dist_png = output_dir / "grade_distribution.png"
        obs_png = output_dir / "observed_vs_grade_pd.png"

        scale_df.drop(columns=["grade_order"]).to_csv(scale_csv, index=False)
        summary_df.drop(columns=["grade_order"]).to_csv(summary_csv, index=False)
        conc_df.to_csv(conc_csv, index=False)
        mig_df.drop(columns=["from_order", "to_order"]).to_csv(migration_csv, index=False)
        write_grade_distribution_chart(summary_df, first_dec, latest_dec, dist_png)
        write_observed_vs_grade_pd_chart(summary_df, spearman_val, obs_png)

        for path in (scale_csv, summary_csv, conc_csv, migration_csv, dist_png, obs_png):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
        print(
            f"record_run: step=2.6, script={Path(__file__).name}, "
            f"database={'sample' if args.sample else 'full'}, checks={checks.passed}/{checks.total}"
        )
    finally:
        con.close()


if __name__ == "__main__":
    main()
