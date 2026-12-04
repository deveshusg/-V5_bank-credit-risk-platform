import argparse
from dataclasses import dataclass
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from pd_common import (
    development_cut,
    grouped_spearman_xy,
    mature_cutoff_date,
    mature_window_sql,
    score_logodds_py,
    score_logodds_sql,
    test_grouped_spearman_xy_known,
)
from residential_mortgages.shared import (
    Checks,
    check_matches_recompute,
    connect,
    record_run,
    regulatory_parameters,
    settings,
)

ANCHOR_REL_TOLERANCE = 1e-7
K_REL_TOLERANCE = 1e-8
PD_RECOMPUTE_TOLERANCE = 1e-12
SPEARMAN_TOLERANCE = 1e-12
SUMMARY_RATE_TOLERANCE = 1e-10
BASEL_MIN_YEARS = 5
BASEL_PD_FLOOR_CRE32_58 = 0.0005


@dataclass(frozen=True)
class CalibrationInputs:
    a0: float
    b0: float
    target: float
    lra_dev_book: float
    lra_all_years: float
    n_dev_years: int
    n_all_years: int
    pd_floor: float
    pd_floor_label: str
    dec_df: pd.DataFrame
    dev_cut: date
    mature_date: date


def parse_args() -> argparse.Namespace:
    # Choose whether to run against the sample database or the full database
    # Configure an ArgumentParser with the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 2.4 through-the-cycle PD calibration")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def load_calibration_inputs(con, cut_date: date) -> CalibrationInputs:
    # Load the score-only Platt fit, development train December counts, LRA benchmarks, and PD floor
    # Restrict calibration inputs strictly to mature development train Decembers up to development_cut
    model_rows = con.execute(
        """
        SELECT term, coefficient
        FROM pit_pd_model
        WHERE model = 'score_only' AND kept
        """
    ).fetchall()
    params = {term: float(coef) for term, coef in model_rows}
    if "intercept" not in params or "score_logodds" not in params:
        raise RuntimeError("pit_pd_model is missing kept score_only intercept or score_logodds terms")
    a0 = params["intercept"]
    b0 = params["score_logodds"]
    if not (math.isfinite(a0) and math.isfinite(b0)) or b0 >= 0.0:
        raise RuntimeError(f"Invalid score_only parameters in pit_pd_model: a0={a0}, b0={b0}")

    dev_cut = development_cut(con)
    mature_date = mature_cutoff_date()
    if dev_cut > cut_date:
        raise RuntimeError(f"development_cut ({dev_cut}) exceeds data_cut_month ({cut_date})")
    mature_sql = mature_window_sql("snapshot_month")

    # Aggregate mature development train Decembers by year and score for equal-year TTC anchoring
    # Exclude test and out-of-time splits completely so holdout defaults never enter the anchor
    dec_df = con.execute(
        f"""
        SELECT YEAR(snapshot_month)::INTEGER AS year,
               behavioural_score::INTEGER AS behavioural_score,
               COUNT(*)::BIGINT AS rows,
               SUM((outcome = 'default')::BIGINT)::BIGINT AS defaults
        FROM pit_pd
        WHERE in_model_sample
          AND split = 'train'
          AND MONTH(snapshot_month) = 12
          AND snapshot_month <= DATE '{dev_cut}'
          AND {mature_sql}
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()
    if dec_df.empty:
        raise RuntimeError("No mature development train December snapshots found in pit_pd")

    yr_obs = (
        dec_df.groupby("year", as_index=False)[["rows", "defaults"]]
        .sum()
        .assign(rate=lambda d: d["defaults"] / d["rows"])
    )
    target = float(yr_obs["rate"].mean())
    n_dev_years = int(len(yr_obs))
    if not math.isfinite(target) or not (0.0 < target < 1.0):
        raise RuntimeError(f"Invalid development long-run average target: {target}")

    # Query development-book and all-mature-year LRAs from default_rate_history for reporting and checks
    # Keep both benchmarks strictly informational while anchoring k on the development train target
    lra_dev_row = con.execute(
        f"""
        SELECT AVG(default_rate_count), COUNT(*)
        FROM default_rate_history
        WHERE dimension = 'all'
          AND MONTH(snapshot_month) = 12
          AND snapshot_month <= DATE '{dev_cut}'
          AND {mature_sql}
        """
    ).fetchone()
    lra_all_row = con.execute(
        f"""
        SELECT AVG(default_rate_count), COUNT(*)
        FROM default_rate_history
        WHERE dimension = 'all'
          AND MONTH(snapshot_month) = 12
          AND {mature_sql}
        """
    ).fetchone()
    if lra_dev_row is None or lra_dev_row[0] is None or lra_all_row is None or lra_all_row[0] is None:
        raise RuntimeError("default_rate_history is missing mature December book rates")

    reg = regulatory_parameters()["pd_floor"]
    pd_floor = float(reg["value"])
    pd_floor_label = f"{reg['source']} {reg['paragraph']}"

    return CalibrationInputs(
        a0=a0,
        b0=b0,
        target=target,
        lra_dev_book=float(lra_dev_row[0]),
        lra_all_years=float(lra_all_row[0]),
        n_dev_years=n_dev_years,
        n_all_years=int(lra_all_row[1]),
        pd_floor=pd_floor,
        pd_floor_label=pd_floor_label,
        dec_df=dec_df,
        dev_cut=dev_cut,
        mature_date=mature_date,
    )


def build_yearly_eval(a0: float, b0: float, dec_df: pd.DataFrame):
    # Precompute year indices, linear predictors, and year weights for fast equal-weight evaluation
    # Return a closure evaluating the equal-weight average of yearly December mean pre-floor TTC PDs
    _, year_idx = np.unique(dec_df["year"].to_numpy(dtype=np.int64), return_inverse=True)
    n_years = int(year_idx.max()) + 1
    counts = dec_df["rows"].to_numpy(dtype=float)
    year_totals = np.bincount(year_idx, weights=counts, minlength=n_years)
    lo = score_logodds_py(dec_df["behavioural_score"].to_numpy(dtype=float))
    eta0 = a0 + b0 * lo

    def eval_mean_pd(k: float) -> float:
        # Evaluate the equal-weight mean across December years at intercept shift k
        # Weight each year equally by averaging yearly score-weighted expit(eta0 + k) means
        p = expit(eta0 + k)
        yr_sums = np.bincount(year_idx, weights=p * counts, minlength=n_years)
        return float(np.mean(yr_sums / year_totals))

    return eval_mean_pd


def bracket_shift(eval_mean_pd, target: float) -> tuple[float, float]:
    # Find a bracketing interval [lo, hi] where equal-weight mean PD crosses the target
    # Expand symmetric bounds exponentially until eval_mean_pd(lo) < target < eval_mean_pd(hi)
    lo, hi = -10.0, 10.0
    while eval_mean_pd(lo) >= target:
        lo *= 2.0
        if lo < -200.0:
            raise RuntimeError("Failed to bracket lower bound for intercept shift k")
    while eval_mean_pd(hi) <= target:
        hi *= 2.0
        if hi > 200.0:
            raise RuntimeError("Failed to bracket upper bound for intercept shift k")
    return lo, hi


def solve_k_brentq(eval_mean_pd, target: float) -> float:
    # Solve for the central-tendency intercept shift k using scipy.optimize.brentq
    # Verify convergence and finiteness before returning the root
    lo, hi = bracket_shift(eval_mean_pd, target)
    k_val, res = brentq(
        lambda k: eval_mean_pd(k) - target,
        lo,
        hi,
        xtol=1e-14,
        rtol=1e-14,
        maxiter=200,
        full_output=True,
    )
    if not res.converged or not math.isfinite(float(k_val)):
        raise RuntimeError(f"brentq failed to converge for intercept shift k (converged={res.converged})")
    return float(k_val)


def solve_k_bisection(eval_mean_pd, target: float, tol: float = 1e-14, max_iter: int = 200) -> float:
    # Solve for the intercept shift k independently using an explicit written-out bisection loop
    # Halve the monotone bracket until width or residual falls within tight numerical tolerance
    lo, hi = bracket_shift(eval_mean_pd, target)
    mid = 0.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val = eval_mean_pd(mid) - target
        if abs(val) < tol or 0.5 * (hi - lo) < tol:
            return float(mid)
        if val < 0.0:
            lo = mid
        else:
            hi = mid
    return float(mid)


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Run hand-made known-answer tests for equal-year k solvers and grouped tie-aware Spearman
    # Include an unequal-year, unequal-score analytical fixture that pooled weighting would fail
    results = []

    # Year 2001 (100 rows at score 600) and Year 2002 (300 rows at score 620) with a0 = -ln(30)-ln(49), b0 = -1
    # At exact shift k = ln(2), PDs are 2/51 and 1/50 so equal-year target is 151/5100 while pooled is 506/20400
    toy_df_unequal = pd.DataFrame(
        {
            "year": [2001, 2002],
            "behavioural_score": [600, 620],
            "rows": [100, 300],
        }
    )
    a0_toy = -math.log(30.0) - math.log(49.0)
    b0_toy = -1.0
    expected_k = math.log(2.0)
    equal_year_target = 0.5 * (2.0 / 51.0 + 1.0 / 50.0)
    pooled_pd_at_k = (100.0 * (2.0 / 51.0) + 300.0 * (1.0 / 50.0)) / 400.0
    eval_unequal = build_yearly_eval(a0_toy, b0_toy, toy_df_unequal)
    k_br_exact = solve_k_brentq(eval_unequal, equal_year_target)
    k_bi_exact = solve_k_bisection(eval_unequal, equal_year_target)

    # Confirm a pooled solver targeting the same equal_year_target would diverge substantially from expected_k
    # Collapse both years into one pseudo-year so pooled row weights dominate
    pooled_eval = build_yearly_eval(
        a0_toy,
        b0_toy,
        pd.DataFrame({"year": [2001, 2001], "behavioural_score": [600, 620], "rows": [100, 300]}),
    )
    k_pooled = solve_k_brentq(pooled_eval, equal_year_target)

    # Multi-score unequal-year fixture verifying brentq and bisection agree on mixed score distributions
    # Require both solvers to recover target 0.015 and match each other within 1e-12
    toy_df_mixed = pd.DataFrame(
        {
            "year": [2001, 2001, 2002, 2002],
            "behavioural_score": [560, 640, 580, 660],
            "rows": [40, 60, 50, 150],
        }
    )
    eval_mixed = build_yearly_eval(-6.8, -1.0, toy_df_mixed)
    k_br_mix = solve_k_brentq(eval_mixed, 0.015)
    k_bi_mix = solve_k_bisection(eval_mixed, 0.015)

    ok_k = (
        abs(k_br_exact - expected_k) < 1e-12
        and abs(k_bi_exact - expected_k) < 1e-12
        and abs(k_pooled - expected_k) > 0.10
        and abs(pooled_pd_at_k - equal_year_target) > 0.004
        and abs(k_br_mix - k_bi_mix) < 1e-12
        and abs(eval_mixed(k_br_mix) - 0.015) < 1e-12
    )
    results.append(
        (
            "self_test_k_solvers_equal_year_known",
            ok_k,
            f"exact_diff={abs(k_br_exact - expected_k):.2e}, pooled_gap={abs(k_pooled - expected_k):.3f}, "
            f"mixed_solver_diff={abs(k_br_mix - k_bi_mix):.2e}",
        )
    )

    ok_sp, detail_sp = test_grouped_spearman_xy_known()
    results.append(("self_test_grouped_spearman_xy", ok_sp, detail_sp))
    return results


def write_tables(
    con,
    inputs: CalibrationInputs,
    k_brentq: float,
    cut_date: date,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    # Score every performing book row in SQL into ttc_pd and record anchor metrics in ttc_pd_anchor
    # Aggregate mature December performance and non-anchor population counts for reporting and validation
    lo_sql = score_logodds_sql("behavioural_score")
    eta_sql = f"(({inputs.a0!r}) + ({k_brentq!r}) + ({inputs.b0!r}) * {lo_sql})"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE ttc_pd AS
        WITH scored AS (
            SELECT snapshot_month,
                   loan_id,
                   in_model_sample,
                   split,
                   outcome,
                   behavioural_score,
                   pit_pd,
                   (1.0 / (1.0 + EXP(-{eta_sql})))::DOUBLE AS raw_ttc_pd
            FROM pit_pd
            WHERE snapshot_month <= DATE '{cut_date}'
        )
        SELECT snapshot_month,
               loan_id,
               in_model_sample,
               split,
               outcome,
               behavioural_score,
               pit_pd,
               GREATEST(raw_ttc_pd, {inputs.pd_floor!r})::DOUBLE AS ttc_pd,
               (raw_ttc_pd < {inputs.pd_floor!r})::BOOLEAN AS floored
        FROM scored
        """
    )

    dev_anchor_df = con.execute(
        f"""
        SELECT YEAR(snapshot_month)::INTEGER AS year,
               AVG(ttc_pd) AS mean_ttc_pd_post,
               AVG((1.0 / (1.0 + EXP(-{eta_sql})))::DOUBLE) AS mean_ttc_pd_pre
        FROM ttc_pd
        WHERE in_model_sample
          AND split = 'train'
          AND MONTH(snapshot_month) = 12
          AND snapshot_month <= DATE '{inputs.dev_cut}'
          AND snapshot_month <= DATE '{inputs.mature_date}'
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    achieved_pre = float(dev_anchor_df["mean_ttc_pd_pre"].mean())
    achieved_post = float(dev_anchor_df["mean_ttc_pd_post"].mean())

    yearly_df = con.execute(
        f"""
        SELECT YEAR(snapshot_month)::INTEGER AS year,
               CASE WHEN snapshot_month <= DATE '{inputs.dev_cut}' THEN 'dev' ELSE 'oot' END AS period,
               COUNT(*)::BIGINT AS rows,
               AVG((outcome = 'default')::DOUBLE) AS observed_rate,
               AVG(pit_pd) AS mean_pit_pd,
               AVG(ttc_pd) AS mean_ttc_pd
        FROM ttc_pd
        WHERE in_model_sample
          AND MONTH(snapshot_month) = 12
          AND snapshot_month <= DATE '{inputs.mature_date}'
        GROUP BY 1, 2
        ORDER BY 1
        """
    ).df()

    counts_row = con.execute(
        f"""
        SELECT COUNT(*)::BIGINT,
               COUNT(*) FILTER (WHERE floored)::BIGINT,
               COUNT(*) FILTER (WHERE in_model_sample AND split = 'train' AND MONTH(snapshot_month) = 12
                                  AND snapshot_month <= DATE '{inputs.dev_cut}'
                                  AND snapshot_month <= DATE '{inputs.mature_date}')::BIGINT,
               COUNT(*) FILTER (WHERE in_model_sample AND split = 'test'
                                  AND snapshot_month <= DATE '{inputs.mature_date}')::BIGINT,
               COUNT(*) FILTER (WHERE in_model_sample AND split = 'out_of_time'
                                  AND snapshot_month <= DATE '{inputs.mature_date}')::BIGINT,
               COUNT(*) FILTER (WHERE in_model_sample AND snapshot_month > DATE '{inputs.mature_date}')::BIGINT,
               COUNT(*) FILTER (WHERE NOT in_model_sample)::BIGINT
        FROM ttc_pd
        """
    ).fetchone()
    counts = {
        "total_rows": int(counts_row[0]),
        "rows_floored": int(counts_row[1]),
        "anchor_rows": int(counts_row[2]),
        "test_mature_rows": int(counts_row[3]),
        "oot_mature_rows": int(counts_row[4]),
        "partial_window_rows": int(counts_row[5]),
        "non_sample_rows": int(counts_row[6]),
    }
    if counts["total_rows"] <= 0:
        raise RuntimeError("ttc_pd contains 0 scored rows")

    dev_yr_min = int(inputs.dec_df["year"].min())
    dev_yr_max = int(inputs.dec_df["year"].max())
    all_yr_min = int(yearly_df["year"].min())
    all_yr_max = int(yearly_df["year"].max())

    anchor_rows = [
        (
            "long_run_average_target",
            inputs.target,
            f"Basel CRE36.82 development train LRA across {inputs.n_dev_years} mature December snapshots ({dev_yr_min}-{dev_yr_max})",
        ),
        (
            "long_run_average_dev_book",
            inputs.lra_dev_book,
            f"informational development-period book LRA (train+test, {dev_yr_min}-{dev_yr_max}) reconciled to default_rate_history",
        ),
        (
            "long_run_average_all_years",
            inputs.lra_all_years,
            f"informational all-years mature book LRA ({all_yr_min}-{all_yr_max}, {inputs.n_all_years} Decembers) reconciled to default_rate_summary",
        ),
        (
            "intercept_shift_k",
            k_brentq,
            "additive logit intercept shift applied to score_only Platt model on development train mature Decembers",
        ),
        (
            "achieved_average_pre_floor",
            achieved_pre,
            f"equal-weight average of yearly development train mean pre-floor TTC PD ({dev_yr_min}-{dev_yr_max})",
        ),
        (
            "achieved_average_post_floor",
            achieved_post,
            f"equal-weight average of yearly development train mean floored TTC PD ({dev_yr_min}-{dev_yr_max})",
        ),
        (
            "years_used",
            float(inputs.n_dev_years),
            f"development mature December years with 12-month outcome ({dev_yr_min}-{dev_yr_max})",
        ),
        (
            "years_all_mature",
            float(inputs.n_all_years),
            f"all mature December years with 12-month outcome ({all_yr_min}-{all_yr_max})",
        ),
        (
            "rows_floored",
            float(counts["rows_floored"]),
            f"performing book rows with pre-floor TTC PD below {inputs.pd_floor:.2%} ({counts['rows_floored']:,} of {counts['total_rows']:,})",
        ),
        (
            "pd_floor",
            inputs.pd_floor,
            f"{inputs.pd_floor_label} retail mortgage PD floor ({inputs.pd_floor:.2%}); capital PD is set per grade in Step 2.6",
        ),
    ]
    con.execute(
        """
        CREATE OR REPLACE TABLE ttc_pd_anchor (
            measure VARCHAR,
            value DOUBLE,
            note VARCHAR
        )
        """
    )
    con.executemany("INSERT INTO ttc_pd_anchor VALUES (?, ?, ?)", anchor_rows)
    anchor_df = pd.DataFrame(anchor_rows, columns=["measure", "value", "note"])
    return anchor_df, yearly_df, counts


def stage_december_validation(con, inputs: CalibrationInputs, k_brentq: float) -> None:
    # Consolidate mature December validation joins into one temporary table
    # Rejoin model_sample_pd, behavioural_scores, pit_pd, and ttc_pd once instead of scanning repeatedly
    lo_b = score_logodds_sql("b.behavioural_score")
    eta_b = f"(({inputs.a0!r}) + ({k_brentq!r}) + ({inputs.b0!r}) * {lo_b})"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ttc_december_stage AS
        SELECT m.snapshot_month,
               YEAR(m.snapshot_month)::INTEGER AS year,
               m.loan_id,
               m.split,
               m.outcome,
               b.behavioural_score,
               p.pit_pd,
               (1.0 / (1.0 + EXP(-{eta_b})))::DOUBLE AS recomp_raw_ttc_pd,
               GREATEST((1.0 / (1.0 + EXP(-{eta_b})))::DOUBLE, {inputs.pd_floor!r})::DOUBLE AS recomp_ttc_pd,
               t.ttc_pd AS stored_ttc_pd
        FROM model_sample_pd m
        JOIN behavioural_scores b
          ON b.snapshot_month = m.snapshot_month AND b.loan_id = m.loan_id
        JOIN pit_pd p
          ON p.snapshot_month = m.snapshot_month AND p.loan_id = m.loan_id
        JOIN ttc_pd t
          ON t.snapshot_month = m.snapshot_month AND t.loan_id = m.loan_id
        WHERE MONTH(m.snapshot_month) = 12
          AND m.snapshot_month <= DATE '{inputs.mature_date}'
        """
    )


def run_checks(
    con,
    checks: Checks,
    inputs: CalibrationInputs,
    k_brentq: float,
    eval_mean_pd,
    yearly_df: pd.DataFrame,
    counts: dict[str, int],
    cut_date: date,
    sample: bool,
) -> tuple[float, float]:
    # Run all independent validation checks inside the transaction before COMMIT
    # Consolidate full-table SQL verification, grouped Python checks, hash-random spot checks, and December reconciliation
    for name, ok, detail in run_self_tests():
        checks.add(name, ok, detail)

    # Check 1: Basel 5-year history minimum and independent PD floor parameter sanity
    checks.add(
        "development_history_meets_basel_minimum",
        inputs.n_dev_years >= BASEL_MIN_YEARS and 0.0 < inputs.target < 1.0,
        f"dev_years={inputs.n_dev_years} (min={BASEL_MIN_YEARS}, CRE36.82), dev_train_lra={inputs.target:.4%}",
    )
    checks.add(
        "pd_floor_parameter_valid",
        0.0 < inputs.pd_floor < 0.01
        and inputs.pd_floor < inputs.target
        and abs(inputs.pd_floor - BASEL_PD_FLOOR_CRE32_58) < 1e-12,
        f"pd_floor={inputs.pd_floor:.6f} (CRE32.58={BASEL_PD_FLOOR_CRE32_58:.6f}, target={inputs.target:.6f})",
    )

    stage_december_validation(con, inputs, k_brentq)

    # Check 2: Recompute equal-weight pre-floor average on development train Decembers from source score inputs
    recomp_avg, recomp_years = con.execute(
        f"""
        WITH yearly AS (
            SELECT year,
                   AVG(recomp_raw_ttc_pd) AS yr_mean
            FROM ttc_december_stage
            WHERE split = 'train'
              AND snapshot_month <= DATE '{inputs.dev_cut}'
            GROUP BY 1
        )
        SELECT AVG(yr_mean), COUNT(*)
        FROM yearly
        """
    ).fetchone()
    recomp_avg = float(recomp_avg)
    rel_diff_target = abs(recomp_avg - inputs.target) / max(abs(inputs.target), 1e-12)
    checks.add(
        "achieved_average_matches_target_sql",
        rel_diff_target < ANCHOR_REL_TOLERANCE and int(recomp_years) == inputs.n_dev_years,
        f"recomputed={recomp_avg:.8%}, target={inputs.target:.8%}, rel_diff={rel_diff_target:.2e}, years={int(recomp_years)}",
    )

    # Check 3: Recompute intercept shift k with an explicit written-out bisection solver
    k_bisect = solve_k_bisection(eval_mean_pd, inputs.target)
    rel_diff_k = abs(k_brentq - k_bisect) / max(1.0, abs(k_brentq))
    checks.add(
        "k_recomputed_by_bisection",
        rel_diff_k < K_REL_TOLERANCE,
        f"k_brentq={k_brentq:.10f}, k_bisection={k_bisect:.10f}, rel_diff={rel_diff_k:.2e}",
    )

    # Check 4: Key and payload parity both ways (missing and extra) between ttc_pd and pit_pd
    check_matches_recompute(
        con,
        checks,
        "ttc_pd_keys_and_labels_match_pit_pd",
        """
        SELECT snapshot_month, loan_id, in_model_sample, split, outcome, behavioural_score, pit_pd
        FROM ttc_pd
        """,
        f"""
        SELECT snapshot_month, loan_id, in_model_sample, split, outcome, behavioural_score, pit_pd
        FROM pit_pd
        WHERE snapshot_month <= DATE '{cut_date}'
        """,
    )

    # Check 5: Single whole-table SQL recompute from pit_pd score inputs plus duplicate-key and bounds audit
    lo_p = score_logodds_sql("p.behavioural_score")
    sql_audit = con.execute(
        f"""
        WITH params AS (
            SELECT MAX(CASE WHEN term = 'intercept' THEN coefficient END) AS a0,
                   MAX(CASE WHEN term = 'score_logodds' THEN coefficient END) AS b0
            FROM pit_pd_model
            WHERE model = 'score_only' AND kept
        ),
        shift AS (
            SELECT value AS k
            FROM ttc_pd_anchor
            WHERE measure = 'intercept_shift_k'
        ),
        flr AS (
            SELECT value AS pd_floor
            FROM ttc_pd_anchor
            WHERE measure = 'pd_floor'
        ),
        evaluated AS (
            SELECT t.ttc_pd,
                   t.floored,
                   p.pit_pd_score_only,
                   (1.0 / (1.0 + EXP(-(params.a0 + shift.k + params.b0 * {lo_p}))))::DOUBLE AS exp_raw_ttc,
                   (1.0 / (1.0 + EXP(-(params.a0 + params.b0 * {lo_p}))))::DOUBLE AS exp_so,
                   flr.pd_floor
            FROM ttc_pd t
            JOIN pit_pd p USING (snapshot_month, loan_id)
            CROSS JOIN params
            CROSS JOIN shift
            CROSS JOIN flr
            WHERE p.snapshot_month <= DATE '{cut_date}'
        )
        SELECT COUNT(*)::BIGINT,
               COUNT(*) FILTER (WHERE floored)::BIGINT,
               COUNT(*) FILTER (WHERE exp_raw_ttc < pd_floor)::BIGINT,
               COUNT(*) FILTER (
                   WHERE ttc_pd IS NULL OR NOT ISFINITE(ttc_pd)
                      OR ttc_pd < pd_floor OR ttc_pd >= 1.0
               )::BIGINT,
               COUNT(*) FILTER (
                   WHERE ABS(ttc_pd - GREATEST(exp_raw_ttc, pd_floor)) > {PD_RECOMPUTE_TOLERANCE}
                      OR floored IS DISTINCT FROM (exp_raw_ttc < pd_floor)
                      OR ABS(pit_pd_score_only - exp_so) > {PD_RECOMPUTE_TOLERANCE}
               )::BIGINT,
               MIN(ttc_pd),
               MAX(ttc_pd)
        FROM evaluated
        """
    ).fetchone()
    dup_keys = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT 1
                FROM ttc_pd
                GROUP BY snapshot_month, loan_id
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
    )
    anchor_floored = int(
        con.execute("SELECT value FROM ttc_pd_anchor WHERE measure = 'rows_floored'").fetchone()[0]
    )
    full_sql_rows = int(sql_audit[0])
    stored_floored = int(sql_audit[1])
    exp_floored = int(sql_audit[2])
    bad_bounds = int(sql_audit[3])
    full_mismatches = int(sql_audit[4])
    min_ttc = float(sql_audit[5])
    max_ttc = float(sql_audit[6])
    checks.add(
        "ttc_pd_full_sql_recompute_and_bounds",
        full_sql_rows == counts["total_rows"]
        and bad_bounds == 0
        and full_mismatches == 0
        and stored_floored == exp_floored == anchor_floored
        and dup_keys == 0,
        f"rows={full_sql_rows:,}, bounds=[{min_ttc:.6f}, {max_ttc:.6f}), bad_bounds={bad_bounds}, "
        f"sql_mismatches={full_mismatches}, floored={stored_floored:,} (recomputed={exp_floored:,}), dup_keys={dup_keys}",
    )

    # Check 6: Recompute every distinct (behavioural_score, ttc_pd, floored) group AND a hash-random row sample in Python
    # Verify exact arithmetic from behavioural_scores inputs across both full distinct combinations and sampled rows
    grouped_pairs = con.execute(
        """
        SELECT behavioural_score::INTEGER AS behavioural_score,
               ttc_pd::DOUBLE AS ttc_pd,
               floored,
               COUNT(*)::BIGINT AS rows
        FROM ttc_pd
        GROUP BY 1, 2, 3
        ORDER BY 1 ASC, 2 ASC
        """
    ).df()
    grp_lo = score_logodds_py(grouped_pairs["behavioural_score"].to_numpy(dtype=float))
    grp_so = expit(inputs.a0 + inputs.b0 * grp_lo)
    grp_raw = expit(inputs.a0 + k_brentq + inputs.b0 * grp_lo)
    grp_ttc = np.maximum(grp_raw, inputs.pd_floor)
    grp_fl = grp_raw < inputs.pd_floor
    grp_max_diff = float(np.max(np.abs(grouped_pairs["ttc_pd"].to_numpy(dtype=float) - grp_ttc)))
    grp_fl_diff = int(np.sum(grouped_pairs["floored"].to_numpy(dtype=bool) != grp_fl))

    if sample:
        spot_df = con.execute(
            """
            SELECT b.behavioural_score, t.ttc_pd, t.floored
            FROM ttc_pd t
            JOIN behavioural_scores b USING (snapshot_month, loan_id)
            """
        ).df()
    else:
        spot_df = con.execute(
            """
            WITH picked AS (
                SELECT snapshot_month,
                       loan_id,
                       ttc_pd,
                       floored,
                       ROW_NUMBER() OVER (
                           PARTITION BY COALESCE(split, 'outside_sample')
                           ORDER BY HASH(snapshot_month, loan_id), loan_id
                       ) AS rn
                FROM ttc_pd
            )
            SELECT b.behavioural_score, p.ttc_pd, p.floored
            FROM picked p
            JOIN behavioural_scores b USING (snapshot_month, loan_id)
            WHERE p.rn <= 1000
            """
        ).df()
    spot_raw = expit(
        inputs.a0 + k_brentq + inputs.b0 * score_logodds_py(spot_df["behavioural_score"].to_numpy(dtype=float))
    )
    spot_ttc = np.maximum(spot_raw, inputs.pd_floor)
    spot_fl = spot_raw < inputs.pd_floor
    spot_max_diff = float(np.max(np.abs(spot_df["ttc_pd"].to_numpy(dtype=float) - spot_ttc)))
    spot_fl_diff = int(np.sum(spot_df["floored"].to_numpy(dtype=bool) != spot_fl))
    checks.add(
        "sql_ttc_pd_matches_python_sample_and_groups",
        grp_max_diff < PD_RECOMPUTE_TOLERANCE
        and grp_fl_diff == 0
        and spot_max_diff < PD_RECOMPUTE_TOLERANCE
        and spot_fl_diff == 0,
        f"distinct_groups={len(grouped_pairs):,} (max_diff={grp_max_diff:.2e}, fl_diff={grp_fl_diff}), "
        f"sample_rows={len(spot_df):,} ({'all' if sample else 'hash-random 1k/stratum'}, "
        f"max_diff={spot_max_diff:.2e}, fl_diff={spot_fl_diff})",
    )

    # Check 7: Rank-order preservation against score-only PIT PD from grouped counts (ties allowed only at floor)
    # Sort ascending by score-only PIT PD and guard edge cases where all or zero rows hit the floor
    grouped_pairs["pit_so"] = grp_so
    grouped_pairs = grouped_pairs.sort_values(["pit_so", "ttc_pd"], ascending=[True, True]).reset_index(drop=True)
    spearman_all = grouped_spearman_xy(
        grouped_pairs["ttc_pd"].to_numpy(dtype=float),
        grouped_pairs["pit_so"].to_numpy(dtype=float),
        grouped_pairs["rows"].to_numpy(dtype=float),
    )
    unfloored = grouped_pairs[~grouped_pairs["floored"]]
    floored_grp = grouped_pairs[grouped_pairs["floored"]]
    if len(unfloored) <= 1:
        spearman_unfloored = 1.0 if len(unfloored) == 1 else float("nan")
        strict_unfloored = True
    else:
        spearman_unfloored = grouped_spearman_xy(
            unfloored["ttc_pd"].to_numpy(dtype=float),
            unfloored["pit_so"].to_numpy(dtype=float),
            unfloored["rows"].to_numpy(dtype=float),
        )
        strict_unfloored = bool(
            np.all(np.diff(unfloored["pit_so"].to_numpy(dtype=float)) > 0.0)
            and np.all(np.diff(unfloored["ttc_pd"].to_numpy(dtype=float)) > 0.0)
        )
    floor_ties_only = bool(
        floored_grp.empty
        or (
            np.allclose(floored_grp["ttc_pd"].to_numpy(dtype=float), inputs.pd_floor, atol=1e-15)
            and (unfloored.empty or float(floored_grp["pit_so"].max()) < float(unfloored["pit_so"].min()))
        )
    )
    rank_ok = (
        strict_unfloored
        and floor_ties_only
        and (len(unfloored) <= 1 or abs(spearman_unfloored - 1.0) < SPEARMAN_TOLERANCE)
    )
    if len(unfloored) <= 1:
        checks.warn(
            "rank_order_preserved_spearman",
            f"unfloored groups={len(unfloored)}; floor_ties_only={floor_ties_only}",
        )
    else:
        checks.add(
            "rank_order_preserved_spearman",
            rank_ok,
            f"spearman_unfloored={spearman_unfloored:.12f}, spearman_all={spearman_all:.8f}, "
            f"strict_unfloored={strict_unfloored}, floor_ties_only={floor_ties_only}",
        )

    # Check 8: Recompute yearly December summary from source rows (outcome, pit_pd, score-derived TTC PD)
    # Compare rows, observed_rate, mean_pit_pd, and mean_ttc_pd without relying on stored ttc_pd
    recomp_yr_df = con.execute(
        """
        SELECT year,
               COUNT(*)::BIGINT AS rows,
               AVG((outcome = 'default')::DOUBLE) AS observed_rate,
               AVG(pit_pd) AS mean_pit_pd,
               AVG(recomp_ttc_pd) AS mean_ttc_pd
        FROM ttc_december_stage
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    merged_yr = yearly_df.merge(recomp_yr_df, on="year", how="outer", suffixes=("_s", "_r"))
    row_mismatch = int((merged_yr["rows_s"].fillna(-1) != merged_yr["rows_r"].fillna(-2)).sum())
    max_obs_diff = float((merged_yr["observed_rate_s"] - merged_yr["observed_rate_r"]).abs().max())
    max_pit_diff = float((merged_yr["mean_pit_pd_s"] - merged_yr["mean_pit_pd_r"]).abs().max())
    max_ttc_diff = float((merged_yr["mean_ttc_pd_s"] - merged_yr["mean_ttc_pd_r"]).abs().max())
    max_yr_diff = max(max_obs_diff, max_pit_diff, max_ttc_diff)
    checks.add(
        "yearly_summary_recomputed_from_sources",
        len(merged_yr) == len(yearly_df) == len(recomp_yr_df)
        and row_mismatch == 0
        and max_yr_diff < SUMMARY_RATE_TOLERANCE,
        f"years={len(merged_yr)}, row_mismatches={row_mismatch}, max_rate_diff={max_yr_diff:.2e}",
    )

    # Check 9: Independently reconcile mature December cohort counts and LRA to default_rate_history and summary
    drh_chk = con.execute(
        f"""
        WITH ms AS (
            SELECT snapshot_month,
                   COUNT(*)::BIGINT AS n,
                   SUM((outcome = 'default')::BIGINT)::BIGINT AS defs
            FROM model_sample_pd
            WHERE MONTH(snapshot_month) = 12
              AND snapshot_month <= DATE '{inputs.mature_date}'
            GROUP BY 1
        ),
        drh AS (
            SELECT snapshot_month,
                   (defaults + no_default)::BIGINT AS n,
                   defaults::BIGINT AS defs,
                   default_rate_count
            FROM default_rate_history
            WHERE dimension = 'all'
              AND MONTH(snapshot_month) = 12
              AND snapshot_month <= DATE '{inputs.mature_date}'
        )
        SELECT COUNT(*) FILTER (
                   WHERE ms.n IS DISTINCT FROM drh.n
                      OR ms.defs IS DISTINCT FROM drh.defs
                      OR ABS(ms.defs::DOUBLE / NULLIF(ms.n, 0) - drh.default_rate_count) > 1e-12
               )::BIGINT,
               COUNT(*)::BIGINT
        FROM ms
        FULL OUTER JOIN drh USING (snapshot_month)
        """
    ).fetchone()
    summary_lra_row = con.execute(
        "SELECT value FROM default_rate_summary WHERE measure = 'long_run_average'"
    ).fetchone()
    summary_lra_diff = (
        abs(float(summary_lra_row[0]) - inputs.lra_all_years) if summary_lra_row is not None else float("inf")
    )
    checks.add(
        "default_rate_history_reconciliation",
        int(drh_chk[0]) == 0 and int(drh_chk[1]) == inputs.n_all_years and summary_lra_diff < 1e-10,
        f"mature_years={int(drh_chk[1])}, mismatches={int(drh_chk[0])}, "
        f"all_years_lra={inputs.lra_all_years:.6%}, summary_diff={summary_lra_diff:.2e}",
    )

    # Check 10: Measure year-to-year stability across mature Decembers
    if len(yearly_df) < 2:
        std_pit = 0.0
        std_ttc = 0.0
        checks.warn("ttc_more_stable_than_pit", f"fewer than 2 mature December years ({len(yearly_df)})")
    else:
        std_pit = float(yearly_df["mean_pit_pd"].std(ddof=1))
        std_ttc = float(yearly_df["mean_ttc_pd"].std(ddof=1))
        stability_detail = f"std_ttc={std_ttc:.4%} vs std_pit={std_pit:.4%} across {len(yearly_df)} mature Decembers"
        if std_pit > 0.0 and std_ttc < std_pit:
            checks.add("ttc_more_stable_than_pit", True, stability_detail)
        else:
            checks.warn("ttc_more_stable_than_pit", stability_detail)
    return std_ttc, std_pit


def write_chart(
    yearly_df: pd.DataFrame,
    inputs: CalibrationInputs,
    std_ttc: float,
    std_pit: float,
    chart_path: Path,
) -> None:
    # Plot mature December observed default rate, PIT PD, and post-floor TTC PD with the dev LRA target
    # Reflect the measured volatility outcome in the title and mark the dev vs out-of-time boundary
    years = yearly_df["year"].to_numpy(dtype=int)
    obs = yearly_df["observed_rate"].to_numpy(dtype=float)
    pit = yearly_df["mean_pit_pd"].to_numpy(dtype=float)
    ttc = yearly_df["mean_ttc_pd"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11.2, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot([years[0], years[-1]], [inputs.target, inputs.target], color="#718096", linewidth=1.4, linestyle="--", zorder=1)
    ax.plot(years, obs, color="#1a202c", linewidth=2.2, marker="o", markersize=4.2, zorder=3)
    ax.plot(years, pit, color="#1f4e78", linewidth=2.2, marker="s", markersize=3.8, zorder=4)
    ax.plot(years, ttc, color="#c05621", linewidth=2.5, marker="^", markersize=4.2, zorder=5)

    y_max = float(max(obs.max(), pit.max(), ttc.max(), inputs.target))
    if int(years[-1]) > inputs.dev_cut.year:
        ax.axvline(inputs.dev_cut.year + 0.5, color="#a0aec0", linestyle=":", linewidth=1.2, zorder=1)
        ax.text(
            inputs.dev_cut.year + 0.3,
            y_max * 1.13,
            f"Dev train anchor (<= {inputs.dev_cut.year})",
            ha="right",
            va="top",
            fontsize=8.2,
            color="#4a5568",
        )
        ax.text(inputs.dev_cut.year + 0.7, y_max * 1.13, "OOT", ha="left", va="top", fontsize=8.2, color="#4a5568")

    last_x = int(years[-1])
    endpoints = sorted(
        [
            ("Observed rate", float(obs[-1]), "#1a202c"),
            (f"PIT PD (std {std_pit:.2%})", float(pit[-1]), "#1f4e78"),
            (f"TTC PD post-floor (std {std_ttc:.2%})", float(ttc[-1]), "#c05621"),
            (f"Dev train LRA ({inputs.target:.2%})", inputs.target, "#4a5568"),
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    # Enforce minimum vertical spacing between direct right-hand labels so none overlap
    # Walk from top to bottom pushing any too-close label down cleanly
    min_gap = y_max * 0.072
    placed_y: list[float] = []
    for label, yv, color in endpoints:
        y_pos = yv
        if placed_y and placed_y[-1] - y_pos < min_gap:
            y_pos = placed_y[-1] - min_gap
        placed_y.append(y_pos)
        ax.annotate(
            label,
            xy=(last_x, yv),
            xytext=(last_x + 0.55, y_pos),
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.7, alpha=0.6) if abs(y_pos - yv) > 1e-4 else None,
        )

    if 2008 in years:
        idx_08 = int(np.where(years == 2008)[0][0])
        ax.annotate(
            f"2008 crisis: {pit[idx_08]:.2%} PIT\nvs {ttc[idx_08]:.2%} TTC ({obs[idx_08]:.2%} obs)",
            xy=(2008, pit[idx_08]),
            xytext=(2010.2, obs[idx_08] * 0.90),
            fontsize=8.5,
            color="#1a202c",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#edf2f7", edgecolor="none"),
            arrowprops=dict(arrowstyle="->", color="#4a5568", lw=0.9),
        )

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.1f}%"))
    ax.set_xticks(years[::2])
    ax.set_xlim(int(years[0]) - 0.5, last_x + 7.2)
    ax.set_ylim(0.0, y_max * 1.18)
    ax.set_xlabel("Mature December snapshot year")
    ax.set_ylabel("12-month default rate / mean PD")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cbd5e0")

    if std_pit > 0.0 and std_ttc < std_pit:
        headline = f"Post-floor TTC PD is flatter than PIT PD (std {std_ttc:.2%} vs {std_pit:.2%})"
    else:
        headline = f"Post-floor TTC PD vs PIT PD across mature Decembers (std {std_ttc:.2%} vs {std_pit:.2%})"

    dev_yr_min = int(inputs.dec_df["year"].min())
    dev_yr_max = int(inputs.dec_df["year"].max())
    ax.set_title(
        f"{headline}\n"
        f"Anchored to {dev_yr_min}-{dev_yr_max} dev train LRA ({inputs.target:.2%}); "
        f"plotted across mature Decembers {years[0]}-{years[-1]} (all-years LRA {inputs.lra_all_years:.2%})",
        loc="left",
        fontsize=10.6,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    # Solve the development-train central-tendency shift, score ttc_pd in SQL, verify checks, and export outputs
    # Commit all database writes only after every check passes, then write CSVs and chart
    args = parse_args()
    checks = Checks()
    cut_month = settings()["data"]["data_cut_month"]
    cut_date = date.fromisoformat(cut_month + "-01")
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            inputs = load_calibration_inputs(con, cut_date)
            eval_mean_pd = build_yearly_eval(inputs.a0, inputs.b0, inputs.dec_df)
            k_brentq = solve_k_brentq(eval_mean_pd, inputs.target)
            anchor_df, yearly_df, counts = write_tables(con, inputs, k_brentq, cut_date)

            achieved_pre = float(anchor_df.loc[anchor_df["measure"] == "achieved_average_pre_floor", "value"].iloc[0])
            achieved_post = float(anchor_df.loc[anchor_df["measure"] == "achieved_average_post_floor", "value"].iloc[0])
            dev_yr_min = int(inputs.dec_df["year"].min())
            dev_yr_max = int(inputs.dec_df["year"].max())

            print(
                f"Database: {'sample' if args.sample else 'full'} "
                f"(data_cut_month={cut_month}, mature_cutoff={inputs.mature_date}, dev_cut={inputs.dev_cut})"
            )
            print(f"  performing book rows scored: {counts['total_rows']:,}")
            print(
                f"  scored, not in anchor: test_mature={counts['test_mature_rows']:,}, "
                f"oot_mature={counts['oot_mature_rows']:,}, partial_window={counts['partial_window_rows']:,}, "
                f"non_sample={counts['non_sample_rows']:,}"
            )
            print(f"  score_only base fit: a0={inputs.a0:.6f}, b0={inputs.b0:.6f}")
            print(
                f"  development train anchor ({dev_yr_min}-{dev_yr_max}, {inputs.n_dev_years} years, "
                f"{counts['anchor_rows']:,} rows): target={inputs.target:.4%}, k={k_brentq:+.6f}, "
                f"achieved_pre={achieved_pre:.4%}, achieved_post={achieved_post:.4%}"
            )
            print(
                f"  informational LRA benchmarks: dev_book={inputs.lra_dev_book:.4%} ({inputs.n_dev_years}y), "
                f"all_mature_years={inputs.lra_all_years:.4%} ({inputs.n_all_years}y)"
            )
            print(
                f"  PD floor ({inputs.pd_floor:.2%}, {inputs.pd_floor_label}): "
                f"floored={counts['rows_floored']:,} ({counts['rows_floored'] / counts['total_rows']:.2%})"
            )

            std_ttc, std_pit = run_checks(
                con,
                checks,
                inputs,
                k_brentq,
                eval_mean_pd,
                yearly_df,
                counts,
                cut_date,
                args.sample,
            )
            checks.finish()
            record_run(con, "2.4", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")

        output_dir.mkdir(parents=True, exist_ok=True)
        anchor_csv = output_dir / "ttc_pd_anchor.csv"
        yearly_csv = output_dir / "ttc_vs_pit_by_year.csv"
        chart_png = output_dir / "ttc_vs_pit_by_year.png"

        anchor_df.to_csv(anchor_csv, index=False)
        yearly_df[["year", "period", "rows", "observed_rate", "mean_pit_pd", "mean_ttc_pd"]].to_csv(
            yearly_csv, index=False
        )
        write_chart(yearly_df, inputs, std_ttc, std_pit, chart_png)

        for path in (anchor_csv, yearly_csv, chart_png):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
        print(
            f"record_run: step=2.4, script={Path(__file__).name}, "
            f"database={'sample' if args.sample else 'full'}, checks={checks.passed}/{checks.total}"
        )
    finally:
        con.close()


if __name__ == "__main__":
    main()
