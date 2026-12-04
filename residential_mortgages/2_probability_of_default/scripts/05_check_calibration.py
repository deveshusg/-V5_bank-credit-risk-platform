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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import stats

from pd_common import (
    check_scale_aware_recompute,
    development_cut,
    loan_bootstrap_calibration,
    mature_cutoff_date,
    mature_window_sql,
    run_calibration_shared_self_tests,
    scale_aware_close,
)
from residential_mortgages.shared import (
    Checks,
    check_matches_recompute,
    connect,
    record_run,
    settings,
)

PIT_REL_TOL = 0.20
TTC_REL_TOL = 0.10
HL_PVAL_WARN = 0.05
HL_DEC_DIFF_REL = 0.30
HL_MAX_DIFF_DECILE_COUNT = 2
BINOM_ALPHA = 0.01
REL_TOL = 1e-9
ABS_TOL = 1e-12


def parse_args() -> argparse.Namespace:
    # Choose whether to run calibration checks on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 2.5 PD calibration checks and cyclicality")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def safe_ratio_and_rel(expected: float | None, observed: float | None) -> tuple[float | None, float | None]:
    # Compute expected/observed ratio and relative difference while guarding zero or missing observed rates
    # Return (None, None) when observed is missing, non-finite, or zero instead of dividing by zero
    if expected is None or observed is None:
        return None, None
    e_f = float(expected)
    o_f = float(observed)
    if not (math.isfinite(e_f) and math.isfinite(o_f)) or o_f <= 0.0:
        return None, None
    return e_f / o_f, (e_f - o_f) / o_f


def hosmer_lemeshow_numpy(
    n: np.ndarray,
    obs: np.ndarray,
    exp: np.ndarray,
) -> tuple[float, float, int]:
    # Compute the Hosmer-Lemeshow goodness-of-fit statistic and p-value using NumPy
    # Restrict to non-degenerate cells with positive binomial variance and return NaN if fewer than 3 remain
    n_f = np.asarray(n, dtype=float)
    o_f = np.asarray(obs, dtype=float)
    e_f = np.asarray(exp, dtype=float)
    valid = (n_f > 0.0) & (e_f > 0.0) & (e_f < n_f)
    if int(np.sum(valid)) < 3:
        return float("nan"), float("nan"), 0
    n_v, o_v, e_v = n_f[valid], o_f[valid], e_f[valid]
    var = e_v * (1.0 - e_v / n_v)
    hl_stat = float(np.sum((o_v - e_v) ** 2 / var))
    df = int(len(n_v) - 2)
    p_val = float(stats.chi2.sf(hl_stat, df))
    return hl_stat, p_val, df


def hosmer_lemeshow_scipy(
    n: np.ndarray,
    obs: np.ndarray,
    exp: np.ndarray,
) -> tuple[float, float, int]:
    # Recompute Hosmer-Lemeshow independently via scipy.stats.chisquare over 2G cells
    # Filter degenerate zero-variance cells first and use ddof = G + 1 so degrees of freedom equal G - 2
    n_f = np.asarray(n, dtype=float)
    o_f = np.asarray(obs, dtype=float)
    e_f = np.asarray(exp, dtype=float)
    valid = (n_f > 0.0) & (e_f > 0.0) & (e_f < n_f)
    if int(np.sum(valid)) < 3:
        return float("nan"), float("nan"), 0
    n_v, o_v, e_v = n_f[valid], o_f[valid], e_f[valid]
    f_obs = np.concatenate([o_v, n_v - o_v])
    f_exp = np.concatenate([e_v, n_v - e_v])
    res = stats.chisquare(f_obs=f_obs, f_exp=f_exp, ddof=int(len(n_v)) + 1)
    return float(res.statistic), float(res.pvalue), int(len(n_v) - 2)


def pool_sparse_hl_groups(
    n: np.ndarray,
    obs: np.ndarray,
    exp: np.ndarray,
    min_exp: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Merge adjacent decile bins until every pooled bin has at least min_exp expected defaults
    # Greedily combine the smallest sparse bin with its lower-expected neighbor while keeping at least 3 bins
    bins = [
        [float(ni), float(oi), float(ei)]
        for ni, oi, ei in zip(n, obs, exp)
        if float(ni) > 0.0
    ]
    while len(bins) > 3 and any(b[2] < min_exp for b in bins):
        idx = min(
            (i for i, b in enumerate(bins) if b[2] < min_exp),
            key=lambda i: bins[i][2],
        )
        if idx == 0:
            nbr = 1
        elif idx == len(bins) - 1:
            nbr = idx - 1
        else:
            nbr = idx - 1 if bins[idx - 1][2] <= bins[idx + 1][2] else idx + 1
        lo, hi = min(idx, nbr), max(idx, nbr)
        merged = [
            bins[lo][0] + bins[hi][0],
            bins[lo][1] + bins[hi][1],
            bins[lo][2] + bins[hi][2],
        ]
        bins = bins[:lo] + [merged] + bins[hi + 1 :]
    if not bins:
        return np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)
    arr = np.asarray(bins, dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def binomial_decile_stats(
    n: np.ndarray,
    obs: np.ndarray,
    mean_pd: np.ndarray,
) -> pd.DataFrame:
    # Evaluate one-sided 99% binomial tests and informational normal-approximation metrics per decile
    # Guard zero-row or boundary-probability cells so exact binomtest and binom.sf never divide by zero
    rows = []
    for idx, (ni, oi, pi) in enumerate(zip(n, obs, mean_pd), start=1):
        ni_int = int(ni)
        oi_int = int(oi)
        pi_flt = float(pi)
        exp_i = ni_int * pi_flt
        if ni_int <= 0:
            p_binom = 1.0
            p_binom_sf = 1.0
            z_norm = 0.0
            p_norm = 1.0
        elif pi_flt <= 0.0:
            p_binom = 0.0 if oi_int > 0 else 1.0
            p_binom_sf = p_binom
            z_norm = float("inf") if oi_int > 0 else 0.0
            p_norm = 0.0 if oi_int > 0 else 1.0
        elif pi_flt >= 1.0:
            p_binom = 1.0
            p_binom_sf = 1.0
            z_norm = 0.0
            p_norm = 1.0
        else:
            p_binom = float(stats.binomtest(oi_int, ni_int, pi_flt, alternative="greater").pvalue)
            p_binom_sf = float(stats.binom.sf(oi_int - 1, ni_int, pi_flt)) if oi_int > 0 else 1.0
            denom = math.sqrt(exp_i * (1.0 - pi_flt))
            z_norm = (oi_int - exp_i) / denom if denom > 0.0 else 0.0
            p_norm = float(stats.norm.sf(z_norm))
        rows.append(
            {
                "decile": idx,
                "rows": ni_int,
                "obs_defaults": oi_int,
                "exp_defaults": exp_i,
                "observed_rate": (oi_int / ni_int) if ni_int > 0 else float("nan"),
                "mean_pd": pi_flt,
                "p_binom": p_binom,
                "p_binom_sf": p_binom_sf,
                "z_norm": z_norm,
                "p_norm": p_norm,
                "fail_99": p_binom < BINOM_ALPHA,
                "norm_fail_99": p_norm < BINOM_ALPHA,
            }
        )
    return pd.DataFrame(rows)


def safe_cyclicality_indexes(
    cyclicality_df: pd.DataFrame,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    # Compute yearly standard deviations and PIT/TTC cyclicality indexes while handling flat observed series
    # Return None for both indexes when fewer than 2 years exist or observed yearly volatility is zero
    if len(cyclicality_df) < 2:
        return None, None, None, None, None
    std_obs = float(cyclicality_df["observed_rate"].std(ddof=1))
    std_pit = float(cyclicality_df["mean_pit_pd"].std(ddof=1))
    std_ttc = float(cyclicality_df["mean_ttc_pd"].std(ddof=1))
    if not math.isfinite(std_obs) or std_obs <= 1e-15:
        return None, None, std_obs, std_pit, std_ttc
    return std_pit / std_obs, std_ttc / std_obs, std_obs, std_pit, std_ttc


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Run known-answer self-tests for shared helpers, HL, binomial, cyclicality, and edge-case guards
    # Verify exact analytical answers on tiny fixtures plus zero-default, flat-series, and sparse-HL edge cases
    results = list(run_calibration_shared_self_tests())

    # Known-answer 4-group HL table: n=[100]*4, E=[10,20,30,40], O=[12,18,33,37]
    # Exact HL = 4/9 + 4/16 + 9/21 + 9/24 = 1.498015873015873 and exact chi2(2) p = exp(-HL/2)
    n_hl = np.array([100, 100, 100, 100])
    e_hl = np.array([10.0, 20.0, 30.0, 40.0])
    o_hl = np.array([12, 18, 33, 37])
    exact_hl = 4.0 / 9.0 + 4.0 / 16.0 + 9.0 / 21.0 + 9.0 / 24.0
    exact_p = math.exp(-exact_hl / 2.0)
    hl_np, p_np, df_np = hosmer_lemeshow_numpy(n_hl, o_hl, e_hl)
    hl_sp, p_sp, df_sp = hosmer_lemeshow_scipy(n_hl, o_hl, e_hl)
    ok_hl = (
        df_np == 2
        and df_sp == 2
        and abs(hl_np - exact_hl) < 1e-12
        and abs(hl_sp - exact_hl) < 1e-12
        and abs(p_np - exact_p) < 1e-12
        and abs(p_sp - exact_p) < 1e-12
    )
    results.append(
        (
            "self_test_hosmer_lemeshow_known",
            ok_hl,
            f"hl_np={hl_np:.10f}, hl_sp={hl_sp:.10f}, exact={exact_hl:.10f}, p_diff={abs(p_np - exact_p):.2e}",
        )
    )

    # Known-answer binomial one-sided tail: n=20, k=4, p=0.05 compared against explicit PMF sum
    # Plus known-answer 3-year cyclicality index: PIT=1.0 and TTC=0.5 by construction
    n_b, k_b, p_b = 20, 4, 0.05
    pmf_tail = sum(
        math.comb(n_b, j) * (p_b ** j) * ((1.0 - p_b) ** (n_b - j))
        for j in range(k_b, n_b + 1)
    )
    bt_df = binomial_decile_stats(np.array([n_b]), np.array([k_b]), np.array([p_b]))
    p_bt = float(bt_df["p_binom"].iloc[0])
    p_sf = float(bt_df["p_binom_sf"].iloc[0])
    cyc_fixture = pd.DataFrame(
        {
            "observed_rate": [0.01, 0.03, 0.02],
            "mean_pit_pd": [0.01, 0.03, 0.02],
            "mean_ttc_pd": [0.015, 0.025, 0.020],
        }
    )
    idx_pit, idx_ttc, _, _, _ = safe_cyclicality_indexes(cyc_fixture)
    ok_bc = (
        abs(p_bt - pmf_tail) < 1e-12
        and abs(p_sf - pmf_tail) < 1e-12
        and idx_pit is not None
        and idx_ttc is not None
        and abs(idx_pit - 1.0) < 1e-12
        and abs(idx_ttc - 0.5) < 1e-12
    )
    results.append(
        (
            "self_test_binomial_and_cyclicality_known",
            ok_bc,
            f"binom_diff={abs(p_bt - pmf_tail):.2e}, idx_pit={idx_pit:.6f}, idx_ttc={idx_ttc:.6f}",
        )
    )

    # Known-answer edge-case fixture covering zero-default ratio, flat observed series, zero TTC std,
    # zero-variance HL cell filtering, and sparse-HL pooling
    ratio_z, rel_z = safe_ratio_and_rel(0.01, 0.0)
    flat_df = pd.DataFrame(
        {
            "observed_rate": [0.01, 0.01, 0.01],
            "mean_pit_pd": [0.01, 0.02, 0.03],
            "mean_ttc_pd": [0.01, 0.01, 0.01],
        }
    )
    f_pit, f_ttc, _, _, _ = safe_cyclicality_indexes(flat_df)
    zero_ttc_df = pd.DataFrame(
        {
            "observed_rate": [0.01, 0.03, 0.02],
            "mean_pit_pd": [0.01, 0.03, 0.02],
            "mean_ttc_pd": [0.02, 0.02, 0.02],
        }
    )
    z_pit, z_ttc, _, _, _ = safe_cyclicality_indexes(zero_ttc_df)
    hl_z, _, df_z = hosmer_lemeshow_numpy(
        np.array([100, 100, 100, 100, 100]),
        np.array([0, 12, 18, 33, 37]),
        np.array([0.0, 10.0, 20.0, 30.0, 40.0]),
    )
    pn, po, pe = pool_sparse_hl_groups(
        np.array([100, 100, 100, 100, 100]),
        np.array([2, 3, 18, 33, 37]),
        np.array([2.0, 3.0, 20.0, 30.0, 40.0]),
        min_exp=5.0,
    )
    ok_edge = (
        ratio_z is None
        and rel_z is None
        and f_pit is None
        and f_ttc is None
        and z_pit is not None
        and z_ttc == 0.0
        and df_z == 2
        and abs(hl_z - exact_hl) < 1e-12
        and len(pe) == 4
        and np.all(pe >= 5.0)
    )
    results.append(
        (
            "self_test_edge_cases_known",
            ok_edge,
            f"zero_def={ratio_z}, flat_pit={f_pit}, zero_ttc_idx={z_ttc}, pooled_bins={len(pe)}",
        )
    )
    return results


def build_pd_estimates(con, cut_date: date) -> int:
    # Build the intermediate joined Module 2 table pd_estimates from Steps 2.2-2.4 in DuckDB SQL
    # Join performing book rows up to data_cut_month; Step 2.7 later produces final capital pd_final
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pd_estimates AS
        SELECT b.snapshot_month,
               b.loan_id,
               b.in_model_sample,
               b.split,
               b.outcome,
               b.application_score,
               b.behavioural_score,
               p.pit_pd,
               t.ttc_pd
        FROM behavioural_scores b
        JOIN pit_pd p USING (snapshot_month, loan_id)
        JOIN ttc_pd t USING (snapshot_month, loan_id)
        WHERE b.snapshot_month <= DATE '{cut_date}'
        """
    )
    return int(con.execute("SELECT COUNT(*)::BIGINT FROM pd_estimates").fetchone()[0])


def fetch_decile_summary(con, where_sql: str) -> pd.DataFrame:
    # Partition mature December rows into 10 PIT PD deciles in SQL and aggregate counts and default totals
    # Keep row-level ordering inside DuckDB so full runs remain within the 16 GB RAM budget
    return con.execute(
        f"""
        WITH ranked AS (
            SELECT NTILE(10) OVER (ORDER BY pit_pd, snapshot_month, loan_id) AS decile,
                   (outcome = 'default')::INTEGER AS is_default,
                   pit_pd::DOUBLE AS pit_pd
            FROM pd_estimates
            WHERE in_model_sample
              AND {where_sql}
        )
        SELECT decile::INTEGER AS decile,
               COUNT(*)::BIGINT AS rows,
               SUM(is_default)::BIGINT AS obs_defaults,
               SUM(pit_pd)::DOUBLE AS exp_defaults,
               AVG(is_default::DOUBLE) AS observed_rate,
               AVG(pit_pd) AS mean_pd
        FROM ranked
        GROUP BY 1
        ORDER BY 1
        """
    ).df()


def tol_verdict(rel_diff: float | None, tol: float) -> str:
    # Classify a relative calibration error against single and double project tolerance thresholds
    # Return WARN when undefined, PASS within tolerance, WARN up to twice tolerance, and FAIL beyond
    if rel_diff is None or not math.isfinite(float(rel_diff)):
        return "WARN"
    a = abs(float(rel_diff))
    if a <= tol:
        return "PASS"
    if a <= 2.0 * tol:
        return "WARN"
    return "FAIL"


def _citl_row(
    test_name: str,
    scope_name: str,
    split_label: str,
    year_span: str,
    boot_res: dict,
    verdict: str,
    note_txt: str,
) -> dict:
    # Format one calibration-in-the-large result record with loan-bootstrap p-value and 95% CI note
    # Guard zero-default or empty subsets so ratio and relative difference stay None rather than dividing by zero
    obs_f = boot_res["observed_rate"]
    exp_f = boot_res["expected_rate"]
    diff = (exp_f - obs_f) if (exp_f is not None and obs_f is not None) else None
    ratio, rel_diff = safe_ratio_and_rel(exp_f, obs_f)
    ci_lo, ci_hi = boot_res["ratio_ci_lo"], boot_res["ratio_ci_hi"]
    ci_txt = f"; ratio 95% loan-boot CI [{ci_lo:.4f}, {ci_hi:.4f}] ({boot_res['method']})" if ci_lo is not None else ""
    return {
        "test": test_name,
        "scope": scope_name,
        "split": split_label,
        "year_or_decile": year_span,
        "rows": int(boot_res["rows"]),
        "expected": exp_f,
        "observed": obs_f,
        "difference": diff,
        "ratio": ratio,
        "statistic": rel_diff,
        "p_value": boot_res["p_value"],
        "verdict": verdict,
        "note": f"{note_txt} ({boot_res['loans']:,} loans){ci_txt}",
    }


def compute_calibration_and_cyclicality(
    con,
    cut_date: date,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict]:
    # Compute mature-window calibration-in-the-large, December HL/binomial deciles, and cyclicality tables
    # Aggregate coverage and split metrics in one SQL pass and run loan-level bootstrap for CITL p-values
    mature_date = mature_cutoff_date()
    dev_cut = development_cut(con)
    mature_sql = mature_window_sql("snapshot_month")

    anchor_map = dict(
        con.execute("SELECT measure, value FROM ttc_pd_anchor").fetchall()
    )
    lra_dev_train = float(anchor_map["long_run_average_target"])
    lra_row = con.execute(
        "SELECT value FROM default_rate_summary WHERE measure = 'long_run_average'"
    ).fetchone()
    if lra_row is None or lra_row[0] is None:
        raise RuntimeError("default_rate_summary is missing long_run_average")
    lra_summary = float(lra_row[0])

    # Summarize mature, incomplete-window, and non-sample performing coverage in one SQL conditional aggregate
    # Keep incomplete follow-up rows (> mature_date) strictly informational and outside calibration gates
    cov_row = con.execute(
        f"""
        SELECT COUNT(*)::BIGINT AS total_rows,
               COUNT(*) FILTER (WHERE in_model_sample AND {mature_sql})::BIGINT AS mature_sample_rows,
               COUNT(*) FILTER (WHERE in_model_sample AND NOT ({mature_sql}))::BIGINT AS incomplete_sample_rows,
               COUNT(*) FILTER (WHERE NOT in_model_sample)::BIGINT AS non_sample_rows,
               COUNT(*) FILTER (WHERE in_model_sample AND NOT ({mature_sql}) AND outcome = 'default')::BIGINT AS inc_defaults,
               COUNT(*) FILTER (WHERE in_model_sample AND NOT ({mature_sql}) AND outcome = 'no_default')::BIGINT AS inc_payoffs,
               AVG(pit_pd) FILTER (WHERE in_model_sample AND NOT ({mature_sql})) AS inc_mean_pit,
               AVG(ttc_pd) FILTER (WHERE in_model_sample AND NOT ({mature_sql})) AS inc_mean_ttc,
               MIN(snapshot_month) FILTER (WHERE in_model_sample AND NOT ({mature_sql})) AS inc_min_mo,
               MAX(snapshot_month) FILTER (WHERE in_model_sample AND NOT ({mature_sql})) AS inc_max_mo,
               COUNT(*) FILTER (WHERE in_model_sample AND split = 'out_of_time')::BIGINT AS oot_all_rows,
               AVG((outcome = 'default')::DOUBLE) FILTER (WHERE in_model_sample AND split = 'out_of_time') AS oot_all_obs,
               AVG(pit_pd) FILTER (WHERE in_model_sample AND split = 'out_of_time') AS oot_all_pit,
               MIN(YEAR(snapshot_month)) FILTER (WHERE in_model_sample AND split = 'train' AND {mature_sql})::INTEGER AS train_min_yr,
               MAX(YEAR(snapshot_month)) FILTER (WHERE in_model_sample AND split = 'train' AND {mature_sql})::INTEGER AS train_max_yr,
               MIN(YEAR(snapshot_month)) FILTER (WHERE in_model_sample AND split = 'test' AND {mature_sql})::INTEGER AS test_min_yr,
               MAX(YEAR(snapshot_month)) FILTER (WHERE in_model_sample AND split = 'test' AND {mature_sql})::INTEGER AS test_max_yr,
               MIN(snapshot_month) FILTER (WHERE in_model_sample AND split = 'out_of_time' AND {mature_sql}) AS oot_min_mo,
               MAX(snapshot_month) FILTER (WHERE in_model_sample AND split = 'out_of_time' AND {mature_sql}) AS oot_max_mo,
               MIN(YEAR(snapshot_month)) FILTER (WHERE in_model_sample AND split = 'out_of_time' AND MONTH(snapshot_month) = 12 AND {mature_sql})::INTEGER AS oot_dec_min_yr,
               MAX(YEAR(snapshot_month)) FILTER (WHERE in_model_sample AND split = 'out_of_time' AND MONTH(snapshot_month) = 12 AND {mature_sql})::INTEGER AS oot_dec_max_yr
        FROM pd_estimates
        WHERE snapshot_month <= DATE '{cut_date}'
        """
    ).fetchone()
    coverage = {
        "total_rows": int(cov_row[0]),
        "mature_sample_rows": int(cov_row[1]),
        "incomplete_sample_rows": int(cov_row[2]),
        "non_sample_rows": int(cov_row[3]),
        "inc_defaults": int(cov_row[4]),
        "inc_payoffs": int(cov_row[5]),
        "inc_mean_pit": float(cov_row[6]) if cov_row[6] is not None else None,
        "inc_mean_ttc": float(cov_row[7]) if cov_row[7] is not None else None,
        "inc_min_mo": cov_row[8],
        "inc_max_mo": cov_row[9],
        "oot_all_rows": int(cov_row[10]),
        "oot_all_obs": float(cov_row[11]) if cov_row[11] is not None else None,
        "oot_all_pit": float(cov_row[12]) if cov_row[12] is not None else None,
        "train_span": f"{cov_row[13]}-{cov_row[14]}",
        "test_span": f"{cov_row[15]}-{cov_row[16]}",
        "oot_span": f"{str(cov_row[17])[:7]} to {str(cov_row[18])[:7]}",
        "oot_dec_span": f"{cov_row[19]}-{cov_row[20]}",
        "mature_date": mature_date,
        "dev_cut": dev_cut,
        "lra_dev_train": lra_dev_train,
        "lra_summary": lra_summary,
    }

    # Aggregate yearly mature December performance for cyclicality and annual calibration tables
    # Exclude any December snapshot whose 12-month outcome window extends past data_cut_month
    cyclicality_df = con.execute(
        f"""
        SELECT YEAR(snapshot_month)::INTEGER AS year,
               COUNT(*)::BIGINT AS rows,
               AVG((outcome = 'default')::DOUBLE) AS observed_rate,
               AVG(pit_pd) AS mean_pit_pd,
               AVG(ttc_pd) AS mean_ttc_pd
        FROM pd_estimates
        WHERE in_model_sample
          AND MONTH(snapshot_month) = 12
          AND {mature_sql}
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    idx_pit, idx_ttc, std_obs, std_pit, std_ttc = safe_cyclicality_indexes(cyclicality_df)
    coverage["idx_pit"] = idx_pit
    coverage["idx_ttc"] = idx_ttc
    coverage["std_obs"] = std_obs
    coverage["std_pit"] = std_pit
    coverage["std_ttc"] = std_ttc

    measures_rows = [
        (
            "cyclicality_index_pit",
            idx_pit,
            "project diagnostic: std(yearly mature December mean pit_pd) / std(yearly observed rate)",
        ),
        (
            "cyclicality_index_ttc",
            idx_ttc,
            "project diagnostic: std(yearly mature December mean ttc_pd) / std(yearly observed rate); 0 indicates zero cycle swing",
        ),
        (
            "std_yearly_observed_rate",
            std_obs,
            f"sample standard deviation across {len(cyclicality_df)} mature December snapshot years",
        ),
        (
            "std_yearly_mean_pit_pd",
            std_pit,
            f"sample standard deviation of yearly mature December mean pit_pd across {len(cyclicality_df)} years",
        ),
        (
            "std_yearly_mean_ttc_pd",
            std_ttc,
            f"sample standard deviation of yearly mature December mean ttc_pd across {len(cyclicality_df)} years",
        ),
    ]
    measures_df = pd.DataFrame(measures_rows, columns=["measure", "value", "note"])

    # Compute calibration in the large with loan-level bootstrap p-values across mature splits
    # Gate PIT on test and mature OOT; keep train and December-only OOT PIT informational
    cal_rows: list[dict] = []
    pit_split_specs = [
        (
            "train",
            "train",
            coverage["train_span"],
            f"in_model_sample AND split = 'train' AND {mature_sql}",
            "info",
            "in-sample development training split",
        ),
        (
            "test",
            "test",
            coverage["test_span"],
            f"in_model_sample AND split = 'test' AND {mature_sql}",
            "pit_tol",
            "holdout test split (mature 12m window)",
        ),
        (
            "out_of_time",
            "out_of_time",
            coverage["oot_span"],
            f"in_model_sample AND split = 'out_of_time' AND {mature_sql}",
            "pit_tol",
            f"mature out-of-time split (<= {mature_date}; excludes incomplete 2025 follow-up)",
        ),
        (
            "out_of_time_december",
            "out_of_time",
            coverage["oot_dec_span"],
            f"in_model_sample AND split = 'out_of_time' AND MONTH(snapshot_month) = 12 AND {mature_sql}",
            "info",
            "informational December-only out-of-time slice (not a hard gate)",
        ),
    ]
    for scope_name, split_label, yr_span, where_sql, rule_kind, note_txt in pit_split_specs:
        boot = loan_bootstrap_calibration(con, "pd_estimates", where_sql, "pit_pd::DOUBLE", year_equal_weight=False)
        _, rel_diff = safe_ratio_and_rel(boot["expected_rate"], boot["observed_rate"])
        verdict = tol_verdict(rel_diff, PIT_REL_TOL) if rule_kind == "pit_tol" else "INFO"
        cal_rows.append(
            _citl_row(
                "calibration_in_the_large_pit",
                scope_name,
                split_label,
                yr_span,
                boot,
                verdict,
                note_txt,
            )
        )

    # Report TTC split diagnostics (train, test, mature out_of_time) and annual equal-weight calibration
    # Label development years as in-sample INFO and gate out-of-time years against observed December rates
    ttc_split_specs = [
        (
            "train",
            "train",
            coverage["train_span"],
            f"in_model_sample AND split = 'train' AND {mature_sql}",
            "in-sample development train TTC diagnostic",
        ),
        (
            "test",
            "test",
            coverage["test_span"],
            f"in_model_sample AND split = 'test' AND {mature_sql}",
            "holdout test TTC split diagnostic",
        ),
        (
            "out_of_time",
            "out_of_time",
            coverage["oot_span"],
            f"in_model_sample AND split = 'out_of_time' AND {mature_sql}",
            f"mature out-of-time TTC split diagnostic (<= {mature_date})",
        ),
    ]
    for scope_name, split_label, yr_span, where_sql, note_txt in ttc_split_specs:
        boot = loan_bootstrap_calibration(con, "pd_estimates", where_sql, "ttc_pd::DOUBLE", year_equal_weight=False)
        cal_rows.append(
            _citl_row(
                "calibration_in_the_large_ttc",
                scope_name,
                split_label,
                yr_span,
                boot,
                "INFO",
                note_txt,
            )
        )

    dev_years_df = cyclicality_df[cyclicality_df["year"] <= dev_cut.year]
    oot_years_df = cyclicality_df[cyclicality_df["year"] > dev_cut.year]
    dev_span = f"{int(dev_years_df['year'].min())}-{int(dev_years_df['year'].max())}" if not dev_years_df.empty else "none"
    oot_yr_span = f"{int(oot_years_df['year'].min())}-{int(oot_years_df['year'].max())}" if not oot_years_df.empty else "none"
    all_yr_span = f"{int(cyclicality_df['year'].min())}-{int(cyclicality_df['year'].max())}" if not cyclicality_df.empty else "none"

    dev_train_ttc_row = con.execute(
        f"""
        WITH yr AS (
            SELECT YEAR(snapshot_month)::INTEGER AS year,
                   COUNT(*)::BIGINT AS rows,
                   AVG(ttc_pd) AS mean_ttc_pd
            FROM pd_estimates
            WHERE in_model_sample
              AND split = 'train'
              AND MONTH(snapshot_month) = 12
              AND snapshot_month <= DATE '{dev_cut}'
              AND {mature_sql}
            GROUP BY 1
        )
        SELECT COALESCE(SUM(rows), 0)::BIGINT, AVG(mean_ttc_pd) FROM yr
        """
    ).fetchone()
    dev_train_ttc_mean = float(dev_train_ttc_row[1]) if dev_train_ttc_row and dev_train_ttc_row[1] is not None else None
    dt_ratio, dt_rel = safe_ratio_and_rel(dev_train_ttc_mean, lra_dev_train)
    cal_rows.append(
        {
            "test": "calibration_in_the_large_ttc",
            "scope": "development_train_years",
            "split": "train",
            "year_or_decile": dev_span,
            "rows": int(dev_train_ttc_row[0]) if dev_train_ttc_row else 0,
            "expected": dev_train_ttc_mean,
            "observed": lra_dev_train,
            "difference": (dev_train_ttc_mean - lra_dev_train) if dev_train_ttc_mean is not None else None,
            "ratio": dt_ratio,
            "statistic": dt_rel,
            "p_value": None,
            "verdict": "INFO",
            "note": f"in-sample Step 2.4 anchor check across {len(dev_years_df)} development train Decembers vs ttc_pd_anchor target",
        }
    )

    boot_dev_yrs = loan_bootstrap_calibration(
        con,
        "pd_estimates",
        f"in_model_sample AND MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{dev_cut}' AND {mature_sql}",
        "ttc_pd::DOUBLE",
        year_equal_weight=True,
    )
    cal_rows.append(
        _citl_row(
            "calibration_in_the_large_ttc",
            "development_years",
            "development",
            dev_span,
            boot_dev_yrs,
            "INFO",
            f"in-sample equal-weight mean across {len(dev_years_df)} development Decembers (<= {dev_cut.year}) vs observed",
        )
    )

    boot_oot_yrs = loan_bootstrap_calibration(
        con,
        "pd_estimates",
        f"in_model_sample AND MONTH(snapshot_month) = 12 AND snapshot_month > DATE '{dev_cut}' AND {mature_sql}",
        "ttc_pd::DOUBLE",
        year_equal_weight=True,
    )
    _, oot_yr_rel = safe_ratio_and_rel(boot_oot_yrs["expected_rate"], boot_oot_yrs["observed_rate"])
    cal_rows.append(
        _citl_row(
            "calibration_in_the_large_ttc",
            "out_of_time_years",
            "out_of_time",
            oot_yr_span,
            boot_oot_yrs,
            tol_verdict(oot_yr_rel, TTC_REL_TOL),
            f"out-of-time equal-weight mean across {len(oot_years_df)} mature Decembers (> {dev_cut.year}) vs observed",
        )
    )

    boot_all_yrs = loan_bootstrap_calibration(
        con,
        "pd_estimates",
        f"in_model_sample AND MONTH(snapshot_month) = 12 AND {mature_sql}",
        "ttc_pd::DOUBLE",
        year_equal_weight=True,
    )
    cal_rows.append(
        _citl_row(
            "calibration_in_the_large_ttc",
            "all_mature_years",
            "all",
            all_yr_span,
            boot_all_yrs,
            "INFO",
            f"retrospective equal-weight summary across {len(cyclicality_df)} mature Decembers (includes development + OOT)",
        )
    )

    # Record per-December-year PIT and TTC benchmarks labeled development vs out_of_time
    # Keep yearly rows informational because TTC is designed to smooth away cycle peaks and troughs
    for r in cyclicality_df.itertuples():
        obs_y = float(r.observed_rate)
        yr_int = int(r.year)
        yr_split = "development" if yr_int <= dev_cut.year else "out_of_time"
        for model_lbl, exp_y in (("pit", float(r.mean_pit_pd)), ("ttc", float(r.mean_ttc_pd))):
            diff_y = exp_y - obs_y
            ratio_y, rel_y = safe_ratio_and_rel(exp_y, obs_y)
            cal_rows.append(
                {
                    "test": f"calibration_in_the_large_{model_lbl}_by_year",
                    "scope": "december_year",
                    "split": yr_split,
                    "year_or_decile": str(yr_int),
                    "rows": int(r.rows),
                    "expected": exp_y,
                    "observed": obs_y,
                    "difference": diff_y,
                    "ratio": ratio_y,
                    "statistic": rel_y,
                    "p_value": None,
                    "verdict": "INFO",
                    "note": f"December {yr_int} ({yr_split}) {model_lbl.upper()} PD vs observed rate",
                }
            )

    # Run approximate Hosmer-Lemeshow and binomial decile tests on December snapshots (1 row per loan per year)
    # Exclude monthly intra-year repeats and incomplete follow-up months from decile significance tests
    decile_frames: dict[str, pd.DataFrame] = {}
    decile_scopes = [
        (
            "test",
            "test",
            f"split = 'test' AND MONTH(snapshot_month) = 12 AND {mature_sql}",
            f"approximate (December snapshots, 1 row/loan/year, {coverage['test_span']})",
        ),
        (
            "out_of_time_december",
            "out_of_time",
            f"split = 'out_of_time' AND MONTH(snapshot_month) = 12 AND {mature_sql}",
            f"approximate (December snapshots, 1 row/loan/year, {coverage['oot_dec_span']})",
        ),
    ]
    for scope_key, split_label, where_sql, note_txt in decile_scopes:
        dec_df = fetch_decile_summary(con, where_sql)
        if dec_df.empty:
            decile_frames[scope_key] = pd.DataFrame(
                columns=["decile", "rows", "obs_defaults", "exp_defaults", "observed_rate", "mean_pd", "p_binom", "p_binom_sf", "z_norm", "p_norm", "fail_99", "norm_fail_99"]
            )
            cal_rows.append(
                {
                    "test": "hosmer_lemeshow",
                    "scope": scope_key,
                    "split": split_label,
                    "year_or_decile": "1-10",
                    "rows": 0,
                    "expected": None,
                    "observed": None,
                    "difference": None,
                    "ratio": None,
                    "statistic": None,
                    "p_value": None,
                    "verdict": "WARN",
                    "note": f"empty decile slice ({note_txt})",
                }
            )
            cal_rows.append(
                {
                    "test": "binomial_decile_summary",
                    "scope": scope_key,
                    "split": split_label,
                    "year_or_decile": "1-10",
                    "rows": 0,
                    "expected": None,
                    "observed": None,
                    "difference": None,
                    "ratio": None,
                    "statistic": 0.0,
                    "p_value": None,
                    "verdict": "WARN",
                    "note": f"empty decile slice ({note_txt})",
                }
            )
            continue

        bin_df = binomial_decile_stats(
            dec_df["rows"].to_numpy(),
            dec_df["obs_defaults"].to_numpy(),
            dec_df["mean_pd"].to_numpy(),
        )
        merged = dec_df.merge(
            bin_df[["decile", "p_binom", "p_binom_sf", "z_norm", "p_norm", "fail_99", "norm_fail_99"]],
            on="decile",
        )
        decile_frames[scope_key] = merged

        n_arr = merged["rows"].to_numpy(dtype=float)
        o_arr = merged["obs_defaults"].to_numpy(dtype=float)
        e_arr = merged["exp_defaults"].to_numpy(dtype=float)
        hl_stat, hl_pval, hl_df = hosmer_lemeshow_numpy(n_arr, o_arr, e_arr)
        pn, po, pe = pool_sparse_hl_groups(n_arr, o_arr, e_arr, min_exp=5.0)
        pool_hl, pool_p, pool_df = hosmer_lemeshow_numpy(pn, po, pe)
        sparse_cells = int(np.sum(e_arr < 5.0))
        diff30_count = int(np.sum((e_arr > 0.0) & (np.abs(o_arr / np.where(e_arr > 0.0, e_arr, 1.0) - 1.0) > HL_DEC_DIFF_REL)))
        if not math.isfinite(hl_stat) or not math.isfinite(hl_pval):
            hl_verdict = "WARN"
        elif hl_pval < HL_PVAL_WARN and diff30_count > HL_MAX_DIFF_DECILE_COUNT:
            hl_verdict = "WARN"
        else:
            hl_verdict = "PASS"

        tot_exp = float(e_arr.sum())
        tot_obs = float(o_arr.sum())
        hl_ratio, _ = safe_ratio_and_rel(tot_obs, tot_exp)
        pool_txt = (
            f"; pooled_HL={pool_hl:.2f} (df={pool_df}, p={pool_p:.3g})"
            if math.isfinite(pool_hl)
            else ""
        )
        cal_rows.append(
            {
                "test": "hosmer_lemeshow",
                "scope": scope_key,
                "split": split_label,
                "year_or_decile": "1-10",
                "rows": int(merged["rows"].sum()),
                "expected": tot_exp,
                "observed": tot_obs,
                "difference": tot_obs - tot_exp,
                "ratio": hl_ratio,
                "statistic": hl_stat if math.isfinite(hl_stat) else None,
                "p_value": hl_pval if math.isfinite(hl_pval) else None,
                "verdict": hl_verdict,
                "note": (
                    f"{note_txt}; df={hl_df}, diff>30%={diff30_count}/10, "
                    f"sparse_cells(exp<5)={sparse_cells}{pool_txt}"
                ),
            }
        )

        for dr in merged.itertuples():
            obs_r = float(dr.observed_rate)
            exp_r = float(dr.mean_pd)
            dec_ratio, _ = safe_ratio_and_rel(obs_r, exp_r)
            cal_rows.append(
                {
                    "test": "binomial_decile",
                    "scope": scope_key,
                    "split": split_label,
                    "year_or_decile": str(int(dr.decile)),
                    "rows": int(dr.rows),
                    "expected": exp_r,
                    "observed": obs_r,
                    "difference": obs_r - exp_r,
                    "ratio": dec_ratio,
                    "statistic": float(dr.z_norm) if math.isfinite(float(dr.z_norm)) else None,
                    "p_value": float(dr.p_binom),
                    "verdict": "FAIL_99" if dr.fail_99 else "PASS",
                    "note": f"{note_txt}; obs_defaults={int(dr.obs_defaults)}, exp_defaults={float(dr.exp_defaults):.2f}",
                }
            )
        n_fail = int(merged["fail_99"].sum())
        cal_rows.append(
            {
                "test": "binomial_decile_summary",
                "scope": scope_key,
                "split": split_label,
                "year_or_decile": "1-10",
                "rows": int(merged["rows"].sum()),
                "expected": tot_exp,
                "observed": tot_obs,
                "difference": tot_obs - tot_exp,
                "ratio": hl_ratio,
                "statistic": float(n_fail),
                "p_value": float(merged["p_binom"].min()),
                "verdict": "WARN" if n_fail > 0 else "PASS",
                "note": f"{n_fail} of {len(merged)} deciles failed 99% one-sided binomial test ({note_txt})",
            }
        )

    cyc_ok = (
        idx_pit is not None
        and idx_ttc is not None
        and math.isfinite(idx_pit)
        and math.isfinite(idx_ttc)
        and idx_ttc >= 0.0
        and idx_pit > idx_ttc
    )
    for m_name, idx_val, std_pd in (
        ("cyclicality_index_pit", idx_pit, std_pit),
        ("cyclicality_index_ttc", idx_ttc, std_ttc),
    ):
        cal_rows.append(
            {
                "test": m_name,
                "scope": "december_years",
                "split": "all",
                "year_or_decile": all_yr_span,
                "rows": int(cyclicality_df["rows"].sum()) if not cyclicality_df.empty else 0,
                "expected": std_pd,
                "observed": std_obs,
                "difference": (std_pd - std_obs) if (std_pd is not None and std_obs is not None) else None,
                "ratio": idx_val,
                "statistic": idx_val,
                "p_value": None,
                "verdict": "PASS" if cyc_ok else "WARN",
                "note": "project diagnostic: std(yearly mature December mean PD) / std(yearly observed rate)",
            }
        )

    cal_df = pd.DataFrame(cal_rows)
    return cal_df, cyclicality_df, measures_df, decile_frames, coverage


def write_results_tables(
    con,
    cal_df: pd.DataFrame,
    cyclicality_df: pd.DataFrame,
    measures_df: pd.DataFrame,
) -> None:
    # Persist calibration_results, cyclicality, and cyclicality_measures using registered DataFrames
    # Apply explicit SQL column casts inside the active transaction and unregister temporary views
    con.register("tmp_cal_df", cal_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE calibration_results AS
        SELECT test::VARCHAR AS test,
               scope::VARCHAR AS scope,
               split::VARCHAR AS split,
               year_or_decile::VARCHAR AS year_or_decile,
               rows::BIGINT AS rows,
               expected::DOUBLE AS expected,
               observed::DOUBLE AS observed,
               difference::DOUBLE AS difference,
               ratio::DOUBLE AS ratio,
               statistic::DOUBLE AS statistic,
               p_value::DOUBLE AS p_value,
               verdict::VARCHAR AS verdict,
               note::VARCHAR AS note
        FROM tmp_cal_df
        """
    )
    con.unregister("tmp_cal_df")

    con.register("tmp_cyc_df", cyclicality_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE cyclicality AS
        SELECT year::INTEGER AS year,
               rows::BIGINT AS rows,
               observed_rate::DOUBLE AS observed_rate,
               mean_pit_pd::DOUBLE AS mean_pit_pd,
               mean_ttc_pd::DOUBLE AS mean_ttc_pd
        FROM tmp_cyc_df
        ORDER BY year
        """
    )
    con.unregister("tmp_cyc_df")

    con.register("tmp_meas_df", measures_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE cyclicality_measures AS
        SELECT measure::VARCHAR AS measure,
               value::DOUBLE AS value,
               note::VARCHAR AS note
        FROM tmp_meas_df
        """
    )
    con.unregister("tmp_meas_df")


def run_checks(
    con,
    checks: Checks,
    coverage: dict,
    cut_date: date,
) -> None:
    # Recompute and verify every table, stored statistic, p-value, index, and calibration gate before COMMIT
    # Read all evaluated metrics back from the written DuckDB tables and recompute from Module 1/2.1-2.4 sources
    for name, ok, detail in run_self_tests():
        checks.add(name, ok, detail)

    mature_date = coverage["mature_date"]
    dev_cut = coverage["dev_cut"]
    mature_sql = mature_window_sql("b.snapshot_month")
    mature_sql_plain = mature_window_sql("snapshot_month")

    # Check 1: Reconcile pd_estimates grain, row set, bounds, and source scores/labels across Modules 1 and 2.1-2.4
    # Enforce two-way key parity with book_snapshots, model_sample_pd, and Steps 2.2-2.4 plus finite [0, 1] PDs
    dup_months = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT snapshot_month
                FROM pd_estimates
                GROUP BY snapshot_month
                HAVING COUNT(*) <> COUNT(DISTINCT loan_id)
            )
            """
        ).fetchone()[0]
    )
    pd_floor_val = float(
        con.execute("SELECT value FROM ttc_pd_anchor WHERE measure = 'pd_floor'").fetchone()[0]
    )
    counts_row = con.execute(
        f"""
        SELECT (SELECT COUNT(*)::BIGINT FROM pd_estimates),
               (SELECT COUNT(*)::BIGINT FROM behavioural_scores WHERE snapshot_month <= DATE '{cut_date}'),
               (SELECT COUNT(*)::BIGINT FROM pit_pd WHERE snapshot_month <= DATE '{cut_date}'),
               (SELECT COUNT(*)::BIGINT FROM ttc_pd WHERE snapshot_month <= DATE '{cut_date}'),
               (SELECT COUNT(*)::BIGINT FROM book_snapshots WHERE default_status_adjusted = 'performing' AND snapshot_month <= DATE '{cut_date}')
        """
    ).fetchone()
    bad_rows = int(
        con.execute(
            f"""
            SELECT COUNT(*)::BIGINT
            FROM pd_estimates
            WHERE snapshot_month IS NULL
               OR loan_id IS NULL
               OR in_model_sample IS NULL
               OR application_score IS NULL
               OR behavioural_score IS NULL
               OR pit_pd IS NULL OR NOT ISFINITE(pit_pd) OR pit_pd < 0.0 OR pit_pd > 1.0
               OR ttc_pd IS NULL OR NOT ISFINITE(ttc_pd) OR ttc_pd < {pd_floor_val!r} OR ttc_pd > 1.0
               OR (in_model_sample <> (outcome IS NOT NULL))
               OR (in_model_sample <> (split IS NOT NULL))
            """
        ).fetchone()[0]
    )
    missing_from_pd = int(
        con.execute(
            f"""
            SELECT COUNT(*)::BIGINT
            FROM behavioural_scores b
            ANTI JOIN pd_estimates e USING (snapshot_month, loan_id)
            WHERE b.snapshot_month <= DATE '{cut_date}'
            """
        ).fetchone()[0]
    )
    extra_in_pd = int(
        con.execute(
            """
            SELECT COUNT(*)::BIGINT
            FROM pd_estimates e
            ANTI JOIN behavioural_scores b USING (snapshot_month, loan_id)
            """
        ).fetchone()[0]
    )
    grain_ok = (
        dup_months == 0
        and len({int(c) for c in counts_row}) == 1
        and bad_rows == 0
        and missing_from_pd == 0
        and extra_in_pd == 0
    )
    checks.add(
        "pd_estimates_grain_and_row_set",
        grain_ok,
        f"rows={counts_row[0]:,}, beh={counts_row[1]:,}, pit={counts_row[2]:,}, ttc={counts_row[3]:,}, "
        f"book_perf={counts_row[4]:,}, dup_months={dup_months}, invalid_or_oob={bad_rows}, "
        f"missing={missing_from_pd}, extra={extra_in_pd}",
    )

    val_mismatches = int(
        con.execute(
            """
            SELECT COUNT(*)::BIGINT
            FROM pd_estimates e
            JOIN behavioural_scores b USING (snapshot_month, loan_id)
            JOIN pit_pd p USING (snapshot_month, loan_id)
            JOIN ttc_pd t USING (snapshot_month, loan_id)
            WHERE e.in_model_sample IS DISTINCT FROM b.in_model_sample
               OR e.split IS DISTINCT FROM b.split
               OR e.outcome IS DISTINCT FROM b.outcome
               OR e.application_score IS DISTINCT FROM b.application_score
               OR e.behavioural_score IS DISTINCT FROM b.behavioural_score
               OR p.behavioural_score IS DISTINCT FROM b.behavioural_score
               OR t.behavioural_score IS DISTINCT FROM b.behavioural_score
               OR p.in_model_sample IS DISTINCT FROM b.in_model_sample
               OR p.split IS DISTINCT FROM b.split
               OR p.outcome IS DISTINCT FROM b.outcome
               OR t.in_model_sample IS DISTINCT FROM b.in_model_sample
               OR t.split IS DISTINCT FROM b.split
               OR t.outcome IS DISTINCT FROM b.outcome
               OR ABS(e.pit_pd - p.pit_pd) > 1e-15
               OR ABS(e.ttc_pd - t.ttc_pd) > 1e-15
            """
        ).fetchone()[0]
    )
    checks.add(
        "pd_estimates_values_equal_sources",
        val_mismatches == 0,
        f"row_value_mismatches_across_2_2_to_2_4={val_mismatches:,}",
    )

    check_matches_recompute(
        con,
        checks,
        "pd_estimates_labels_match_model_sample_pd",
        """
        SELECT snapshot_month, loan_id, split, outcome
        FROM pd_estimates
        WHERE in_model_sample
        """,
        f"""
        SELECT snapshot_month, loan_id, split, outcome
        FROM model_sample_pd
        WHERE snapshot_month <= DATE '{cut_date}'
        """,
    )
    app_score_mismatches = int(
        con.execute(
            """
            SELECT COUNT(*)::BIGINT
            FROM pd_estimates e
            JOIN application_scores a USING (snapshot_month, loan_id)
            WHERE e.application_score IS DISTINCT FROM a.application_score
               OR e.split IS DISTINCT FROM a.split
               OR e.outcome IS DISTINCT FROM a.outcome
            """
        ).fetchone()[0]
    )
    checks.add(
        "pd_estimates_application_score_matches_step21",
        app_score_mismatches == 0,
        f"overlapping_app_score_mismatches={app_score_mismatches:,}",
    )

    # Check 2a: Recompute every PIT and TTC split/aggregate calibration row in calibration_results from sources
    # Verify two-way key parity and scale-aware agreement on rows, expected, observed, difference, ratio, statistic
    check_scale_aware_recompute(
        con,
        checks,
        "calibration_pit_and_ttc_recomputed_sql",
        """
        SELECT test, scope, split, year_or_decile, rows, expected, observed, difference, ratio, statistic
        FROM calibration_results
        WHERE test IN ('calibration_in_the_large_pit', 'calibration_in_the_large_ttc')
        """,
        f"""
        WITH src AS (
            SELECT b.snapshot_month,
                   YEAR(b.snapshot_month)::INTEGER AS yr,
                   b.split,
                   (b.outcome = 'default')::DOUBLE AS y,
                   p.pit_pd::DOUBLE AS pit_pd,
                   t.ttc_pd::DOUBLE AS ttc_pd
            FROM behavioural_scores b
            JOIN pit_pd p USING (snapshot_month, loan_id)
            JOIN ttc_pd t USING (snapshot_month, loan_id)
            WHERE b.in_model_sample
              AND {mature_sql}
        ),
        raw_rows AS (
            SELECT 'calibration_in_the_large_pit' AS test, 'train' AS scope, 'train' AS split,
                   MIN(yr)::VARCHAR || '-' || MAX(yr)::VARCHAR AS year_or_decile,
                   COUNT(*)::BIGINT AS rows, AVG(pit_pd) AS expected, AVG(y) AS observed
            FROM src WHERE split = 'train'
            UNION ALL
            SELECT 'calibration_in_the_large_pit', 'test', 'test',
                   MIN(yr)::VARCHAR || '-' || MAX(yr)::VARCHAR,
                   COUNT(*)::BIGINT, AVG(pit_pd), AVG(y)
            FROM src WHERE split = 'test'
            UNION ALL
            SELECT 'calibration_in_the_large_pit', 'out_of_time', 'out_of_time',
                   STRFTIME(MIN(snapshot_month), '%Y-%m') || ' to ' || STRFTIME(MAX(snapshot_month), '%Y-%m'),
                   COUNT(*)::BIGINT, AVG(pit_pd), AVG(y)
            FROM src WHERE split = 'out_of_time'
            UNION ALL
            SELECT 'calibration_in_the_large_pit', 'out_of_time_december', 'out_of_time',
                   MIN(yr)::VARCHAR || '-' || MAX(yr)::VARCHAR,
                   COUNT(*)::BIGINT, AVG(pit_pd), AVG(y)
            FROM src WHERE split = 'out_of_time' AND MONTH(snapshot_month) = 12
            UNION ALL
            SELECT 'calibration_in_the_large_ttc', 'train', 'train',
                   MIN(yr)::VARCHAR || '-' || MAX(yr)::VARCHAR,
                   COUNT(*)::BIGINT, AVG(ttc_pd), AVG(y)
            FROM src WHERE split = 'train'
            UNION ALL
            SELECT 'calibration_in_the_large_ttc', 'test', 'test',
                   MIN(yr)::VARCHAR || '-' || MAX(yr)::VARCHAR,
                   COUNT(*)::BIGINT, AVG(ttc_pd), AVG(y)
            FROM src WHERE split = 'test'
            UNION ALL
            SELECT 'calibration_in_the_large_ttc', 'out_of_time', 'out_of_time',
                   STRFTIME(MIN(snapshot_month), '%Y-%m') || ' to ' || STRFTIME(MAX(snapshot_month), '%Y-%m'),
                   COUNT(*)::BIGINT, AVG(ttc_pd), AVG(y)
            FROM src WHERE split = 'out_of_time'
            UNION ALL
            SELECT 'calibration_in_the_large_ttc', 'development_train_years', 'train',
                   MIN(yr)::VARCHAR || '-' || MAX(yr)::VARCHAR,
                   SUM(rows)::BIGINT, AVG(mean_ttc), (SELECT value FROM ttc_pd_anchor WHERE measure = 'long_run_average_target')
            FROM (
                SELECT yr, COUNT(*)::BIGINT AS rows, AVG(ttc_pd) AS mean_ttc
                FROM src
                WHERE split = 'train' AND MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{dev_cut}'
                GROUP BY yr
            )
            UNION ALL
            SELECT 'calibration_in_the_large_ttc', 'development_years', 'development',
                   MIN(yr)::VARCHAR || '-' || MAX(yr)::VARCHAR,
                   SUM(rows)::BIGINT, AVG(mean_ttc), AVG(obs_r)
            FROM (
                SELECT yr, COUNT(*)::BIGINT AS rows, AVG(ttc_pd) AS mean_ttc, AVG(y) AS obs_r
                FROM src
                WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{dev_cut}'
                GROUP BY yr
            )
            UNION ALL
            SELECT 'calibration_in_the_large_ttc', 'out_of_time_years', 'out_of_time',
                   MIN(yr)::VARCHAR || '-' || MAX(yr)::VARCHAR,
                   SUM(rows)::BIGINT, AVG(mean_ttc), AVG(obs_r)
            FROM (
                SELECT yr, COUNT(*)::BIGINT AS rows, AVG(ttc_pd) AS mean_ttc, AVG(y) AS obs_r
                FROM src
                WHERE MONTH(snapshot_month) = 12 AND snapshot_month > DATE '{dev_cut}'
                GROUP BY yr
            )
            UNION ALL
            SELECT 'calibration_in_the_large_ttc', 'all_mature_years', 'all',
                   MIN(yr)::VARCHAR || '-' || MAX(yr)::VARCHAR,
                   SUM(rows)::BIGINT, AVG(mean_ttc), AVG(obs_r)
            FROM (
                SELECT yr, COUNT(*)::BIGINT AS rows, AVG(ttc_pd) AS mean_ttc, AVG(y) AS obs_r
                FROM src
                WHERE MONTH(snapshot_month) = 12
                GROUP BY yr
            )
        )
        SELECT test,
               scope,
               split,
               year_or_decile,
               rows,
               expected,
               observed,
               CASE WHEN expected IS NOT NULL AND observed IS NOT NULL THEN expected - observed END AS difference,
               CASE WHEN expected IS NOT NULL AND observed > 0.0 THEN expected / observed END AS ratio,
               CASE WHEN expected IS NOT NULL AND observed > 0.0 THEN (expected - observed) / observed END AS statistic
        FROM raw_rows
        """,
        keys=["test", "scope", "split", "year_or_decile"],
        values=["rows", "expected", "observed", "difference", "ratio", "statistic"],
        rel_tol=REL_TOL,
        abs_tol=ABS_TOL,
    )

    # Check 2b: Recompute annual December PIT and TTC rows in calibration_results from sources
    # Verify every mature December year matches source averages within scale-aware tolerance
    check_scale_aware_recompute(
        con,
        checks,
        "calibration_annual_rows_recomputed_sql",
        """
        SELECT test, scope, split, year_or_decile, rows, expected, observed, difference, ratio, statistic
        FROM calibration_results
        WHERE test IN ('calibration_in_the_large_pit_by_year', 'calibration_in_the_large_ttc_by_year')
        """,
        f"""
        WITH yr AS (
            SELECT YEAR(b.snapshot_month)::INTEGER AS yr,
                   CASE WHEN YEAR(b.snapshot_month) <= {dev_cut.year} THEN 'development' ELSE 'out_of_time' END AS split,
                   COUNT(*)::BIGINT AS rows,
                   AVG((b.outcome = 'default')::DOUBLE) AS observed,
                   AVG(p.pit_pd::DOUBLE) AS mean_pit,
                   AVG(t.ttc_pd::DOUBLE) AS mean_ttc
            FROM behavioural_scores b
            JOIN pit_pd p USING (snapshot_month, loan_id)
            JOIN ttc_pd t USING (snapshot_month, loan_id)
            WHERE b.in_model_sample
              AND MONTH(b.snapshot_month) = 12
              AND {mature_sql}
            GROUP BY 1, 2
        ),
        both_models AS (
            SELECT 'calibration_in_the_large_pit_by_year' AS test, 'december_year' AS scope, split,
                   yr::VARCHAR AS year_or_decile, rows, mean_pit AS expected, observed
            FROM yr
            UNION ALL
            SELECT 'calibration_in_the_large_ttc_by_year' AS test, 'december_year' AS scope, split,
                   yr::VARCHAR AS year_or_decile, rows, mean_ttc AS expected, observed
            FROM yr
        )
        SELECT test,
               scope,
               split,
               year_or_decile,
               rows,
               expected,
               observed,
               expected - observed AS difference,
               CASE WHEN observed > 0.0 THEN expected / observed END AS ratio,
               CASE WHEN observed > 0.0 THEN (expected - observed) / observed END AS statistic
        FROM both_models
        """,
        keys=["test", "scope", "split", "year_or_decile"],
        values=["rows", "expected", "observed", "difference", "ratio", "statistic"],
        rel_tol=REL_TOL,
        abs_tol=ABS_TOL,
    )

    # Check 2c: Recompute stored loan-bootstrap CITL p-values directly from source tables
    # Read stored p_value back from calibration_results and verify exact agreement
    stored_p_rows = con.execute(
        """
        SELECT test, scope, p_value
        FROM calibration_results
        WHERE test IN ('calibration_in_the_large_pit', 'calibration_in_the_large_ttc')
          AND p_value IS NOT NULL
        ORDER BY test, scope
        """
    ).fetchall()
    src_from = "behavioural_scores b JOIN pit_pd p USING (snapshot_month, loan_id) JOIN ttc_pd t USING (snapshot_month, loan_id)"
    boot_specs = {
        ("calibration_in_the_large_pit", "train"): (f"b.in_model_sample AND b.split = 'train' AND {mature_sql}", "p.pit_pd::DOUBLE", False),
        ("calibration_in_the_large_pit", "test"): (f"b.in_model_sample AND b.split = 'test' AND {mature_sql}", "p.pit_pd::DOUBLE", False),
        ("calibration_in_the_large_pit", "out_of_time"): (f"b.in_model_sample AND b.split = 'out_of_time' AND {mature_sql}", "p.pit_pd::DOUBLE", False),
        ("calibration_in_the_large_pit", "out_of_time_december"): (f"b.in_model_sample AND b.split = 'out_of_time' AND MONTH(b.snapshot_month) = 12 AND {mature_sql}", "p.pit_pd::DOUBLE", False),
        ("calibration_in_the_large_ttc", "train"): (f"b.in_model_sample AND b.split = 'train' AND {mature_sql}", "t.ttc_pd::DOUBLE", False),
        ("calibration_in_the_large_ttc", "test"): (f"b.in_model_sample AND b.split = 'test' AND {mature_sql}", "t.ttc_pd::DOUBLE", False),
        ("calibration_in_the_large_ttc", "out_of_time"): (f"b.in_model_sample AND b.split = 'out_of_time' AND {mature_sql}", "t.ttc_pd::DOUBLE", False),
        ("calibration_in_the_large_ttc", "development_years"): (f"b.in_model_sample AND MONTH(b.snapshot_month) = 12 AND b.snapshot_month <= DATE '{dev_cut}' AND {mature_sql}", "t.ttc_pd::DOUBLE", True),
        ("calibration_in_the_large_ttc", "out_of_time_years"): (f"b.in_model_sample AND MONTH(b.snapshot_month) = 12 AND b.snapshot_month > DATE '{dev_cut}' AND {mature_sql}", "t.ttc_pd::DOUBLE", True),
        ("calibration_in_the_large_ttc", "all_mature_years"): (f"b.in_model_sample AND MONTH(b.snapshot_month) = 12 AND {mature_sql}", "t.ttc_pd::DOUBLE", True),
    }
    p_boot_diffs = []
    for test_n, scope_n, stored_p in stored_p_rows:
        w_sql, pd_e, yr_eq = boot_specs[(test_n, scope_n)]
        re_boot = loan_bootstrap_calibration(
            con,
            src_from,
            w_sql,
            pd_e,
            outcome_expr="(b.outcome = 'default')::DOUBLE",
            loan_col="b.loan_id",
            month_col="b.snapshot_month",
            year_equal_weight=yr_eq,
        )
        if not scale_aware_close(stored_p, re_boot["p_value"], rel_tol=REL_TOL, abs_tol=ABS_TOL):
            p_boot_diffs.append((test_n, scope_n, stored_p, re_boot["p_value"]))
    checks.add(
        "calibration_bootstrap_pvalues_recomputed",
        len(stored_p_rows) == len(boot_specs) and len(p_boot_diffs) == 0,
        f"verified={len(stored_p_rows)}/{len(boot_specs)}, mismatches={len(p_boot_diffs)}",
    )

    # Check 2d: Re-read stored HL and binomial decile rows from calibration_results and recompute independently
    # Compare against explicit ROW_NUMBER() SQL deciles from source tables, SciPy chisquare, and binom.sf
    scope_where = {
        "test": f"b.split = 'test' AND MONTH(b.snapshot_month) = 12 AND {mature_sql}",
        "out_of_time_december": f"b.split = 'out_of_time' AND MONTH(b.snapshot_month) = 12 AND {mature_sql}",
    }
    dec_mismatch_count = 0
    hl_stat_ok = True
    hl_pval_ok = True
    binom_ok = True
    norm_warn_notes = []

    for scope_key, where_sql in scope_where.items():
        alt_dec = con.execute(
            f"""
            WITH ordered AS (
                SELECT ROW_NUMBER() OVER (ORDER BY p.pit_pd, b.snapshot_month, b.loan_id) AS rn,
                       COUNT(*) OVER () AS tot,
                       (b.outcome = 'default')::INTEGER AS is_default,
                       p.pit_pd::DOUBLE AS pit_pd
                FROM behavioural_scores b
                JOIN pit_pd p USING (snapshot_month, loan_id)
                WHERE b.in_model_sample AND {where_sql}
            ),
            bucketed AS (
                SELECT CASE
                           WHEN rn <= (tot % 10) * ((tot // 10) + 1)
                           THEN ((rn - 1) // ((tot // 10) + 1)) + 1
                           ELSE (tot % 10) + ((rn - 1 - (tot % 10) * ((tot // 10) + 1)) // (tot // 10)) + 1
                       END AS decile,
                       is_default,
                       pit_pd
                FROM ordered
            )
            SELECT decile::INTEGER AS decile,
                   COUNT(*)::BIGINT AS rows,
                   SUM(is_default)::BIGINT AS obs_defaults,
                   SUM(pit_pd)::DOUBLE AS exp_defaults,
                   AVG(is_default::DOUBLE) AS observed_rate,
                   AVG(pit_pd) AS mean_pd
            FROM bucketed
            GROUP BY 1
            ORDER BY 1
            """
        ).df()

        stored_hl = con.execute(
            """
            SELECT rows, expected, observed, statistic, p_value, verdict
            FROM calibration_results
            WHERE test = 'hosmer_lemeshow' AND scope = ?
            """,
            [scope_key],
        ).fetchone()
        stored_dec = con.execute(
            """
            SELECT year_or_decile::INTEGER AS decile, rows, expected, observed, p_value, verdict
            FROM calibration_results
            WHERE test = 'binomial_decile' AND scope = ?
            ORDER BY 1
            """,
            [scope_key],
        ).df()
        stored_bin_sum = con.execute(
            """
            SELECT rows, statistic, p_value, verdict
            FROM calibration_results
            WHERE test = 'binomial_decile_summary' AND scope = ?
            """,
            [scope_key],
        ).fetchone()

        if alt_dec.empty or stored_hl is None or stored_bin_sum is None or len(stored_dec) != len(alt_dec):
            dec_mismatch_count += 1
            continue

        for a_r, s_r in zip(alt_dec.itertuples(), stored_dec.itertuples()):
            if int(a_r.decile) != int(s_r.decile) or int(a_r.rows) != int(s_r.rows):
                dec_mismatch_count += 1
            if not scale_aware_close(a_r.mean_pd, s_r.expected, REL_TOL, ABS_TOL):
                dec_mismatch_count += 1
            if not scale_aware_close(a_r.observed_rate, s_r.observed, REL_TOL, ABS_TOL):
                dec_mismatch_count += 1

            oi = int(a_r.obs_defaults)
            ni = int(a_r.rows)
            pi = float(a_r.mean_pd)
            if ni <= 0 or pi >= 1.0:
                p_sf = 1.0
            elif pi <= 0.0:
                p_sf = 0.0 if oi > 0 else 1.0
            else:
                p_sf = float(stats.binom.sf(oi - 1, ni, pi)) if oi > 0 else 1.0
            exp_verdict = "FAIL_99" if p_sf < BINOM_ALPHA else "PASS"
            if not scale_aware_close(s_r.p_value, p_sf, REL_TOL, ABS_TOL) or s_r.verdict != exp_verdict:
                binom_ok = False

            if 0.0 < pi < 1.0 and ni > 0:
                exp_i = ni * pi
                denom = math.sqrt(exp_i * (1.0 - pi))
                z_n = (oi - exp_i) / denom if denom > 0.0 else 0.0
                p_n = float(stats.norm.sf(z_n))
                if (oi > exp_i and z_n < 0.0) or (oi < exp_i and z_n > 0.0):
                    norm_warn_notes.append(f"{scope_key} d{int(a_r.decile)} z-sign mismatch")
                elif exp_i >= 15.0 and abs(p_sf - p_n) >= 0.05:
                    norm_warn_notes.append(f"{scope_key} d{int(a_r.decile)} |binom-norm|={abs(p_sf - p_n):.4f}")

        n_arr = alt_dec["rows"].to_numpy(dtype=float)
        o_arr = alt_dec["obs_defaults"].to_numpy(dtype=float)
        e_arr = alt_dec["exp_defaults"].to_numpy(dtype=float)
        hl_sp, p_sp, _ = hosmer_lemeshow_scipy(n_arr, o_arr, e_arr)

        if int(stored_hl[0]) != int(n_arr.sum()):
            dec_mismatch_count += 1
        if not scale_aware_close(stored_hl[1], float(e_arr.sum()), REL_TOL, ABS_TOL):
            dec_mismatch_count += 1
        if not scale_aware_close(stored_hl[2], float(o_arr.sum()), REL_TOL, ABS_TOL):
            dec_mismatch_count += 1
        if not scale_aware_close(stored_hl[3], hl_sp if math.isfinite(hl_sp) else None, REL_TOL, ABS_TOL):
            hl_stat_ok = False
        if not scale_aware_close(stored_hl[4], p_sp if math.isfinite(p_sp) else None, REL_TOL, ABS_TOL):
            hl_pval_ok = False

        re_n_fail = int((stored_dec["verdict"] == "FAIL_99").sum())
        re_min_p = float(stored_dec["p_value"].min())
        if (
            int(stored_bin_sum[0]) != int(n_arr.sum())
            or int(round(float(stored_bin_sum[1]))) != re_n_fail
            or not scale_aware_close(stored_bin_sum[2], re_min_p, REL_TOL, ABS_TOL)
            or stored_bin_sum[3] != ("WARN" if re_n_fail > 0 else "PASS")
        ):
            binom_ok = False

    checks.add(
        "hl_deciles_and_scipy_recompute",
        dec_mismatch_count == 0 and hl_stat_ok and hl_pval_ok,
        f"dec_mismatches={dec_mismatch_count}, stored_hl_stat_ok={hl_stat_ok}, stored_hl_pval_ok={hl_pval_ok}",
    )
    checks.add(
        "binomial_decile_pvalues_and_counts_recomputed",
        binom_ok,
        f"stored_pvalues_counts_and_verdicts_match_binom_sf={binom_ok}",
    )
    if norm_warn_notes:
        checks.warn("binomial_normal_approx_info", "; ".join(norm_warn_notes))

    # Check 3: Recompute cyclicality table and stored indexes in cyclicality_measures and calibration_results
    # Restrict source December query to mature_window_sql so unmatured cohorts can never enter
    check_scale_aware_recompute(
        con,
        checks,
        "cyclicality_table_matches_sources",
        "SELECT year, rows, observed_rate, mean_pit_pd, mean_ttc_pd FROM cyclicality",
        f"""
        SELECT YEAR(b.snapshot_month)::INTEGER AS year,
               COUNT(*)::BIGINT AS rows,
               AVG((b.outcome = 'default')::DOUBLE) AS observed_rate,
               AVG(p.pit_pd::DOUBLE) AS mean_pit_pd,
               AVG(t.ttc_pd::DOUBLE) AS mean_ttc_pd
        FROM behavioural_scores b
        JOIN pit_pd p USING (snapshot_month, loan_id)
        JOIN ttc_pd t USING (snapshot_month, loan_id)
        WHERE b.in_model_sample
          AND MONTH(b.snapshot_month) = 12
          AND {mature_sql}
        GROUP BY 1
        """,
        keys=["year"],
        values=["rows", "observed_rate", "mean_pit_pd", "mean_ttc_pd"],
        rel_tol=REL_TOL,
        abs_tol=ABS_TOL,
    )

    sql_meas = con.execute(
        f"""
        WITH yr AS (
            SELECT YEAR(b.snapshot_month)::INTEGER AS year,
                   AVG((b.outcome = 'default')::DOUBLE) AS observed_rate,
                   AVG(p.pit_pd::DOUBLE) AS mean_pit_pd,
                   AVG(t.ttc_pd::DOUBLE) AS mean_ttc_pd
            FROM behavioural_scores b
            JOIN pit_pd p USING (snapshot_month, loan_id)
            JOIN ttc_pd t USING (snapshot_month, loan_id)
            WHERE b.in_model_sample
              AND MONTH(b.snapshot_month) = 12
              AND {mature_sql}
            GROUP BY 1
        )
        SELECT COUNT(*)::BIGINT,
               STDDEV_SAMP(observed_rate),
               STDDEV_SAMP(mean_pit_pd),
               STDDEV_SAMP(mean_ttc_pd)
        FROM yr
        """
    ).fetchone()
    n_cyc_yrs = int(sql_meas[0])
    re_std_obs = float(sql_meas[1]) if sql_meas[1] is not None else None
    re_std_pit = float(sql_meas[2]) if sql_meas[2] is not None else None
    re_std_ttc = float(sql_meas[3]) if sql_meas[3] is not None else None
    if n_cyc_yrs >= 2 and re_std_obs is not None and re_std_obs > 1e-15:
        re_idx_pit = re_std_pit / re_std_obs
        re_idx_ttc = re_std_ttc / re_std_obs
    else:
        re_idx_pit = None
        re_idx_ttc = None

    stored_meas = dict(con.execute("SELECT measure, value FROM cyclicality_measures").fetchall())
    stored_cal_idx = dict(
        con.execute(
            """
            SELECT test, statistic
            FROM calibration_results
            WHERE test IN ('cyclicality_index_pit', 'cyclicality_index_ttc')
            """
        ).fetchall()
    )
    meas_ok = (
        scale_aware_close(stored_meas.get("cyclicality_index_pit"), re_idx_pit, REL_TOL, ABS_TOL)
        and scale_aware_close(stored_meas.get("cyclicality_index_ttc"), re_idx_ttc, REL_TOL, ABS_TOL)
        and scale_aware_close(stored_meas.get("std_yearly_observed_rate"), re_std_obs, REL_TOL, ABS_TOL)
        and scale_aware_close(stored_meas.get("std_yearly_mean_pit_pd"), re_std_pit, REL_TOL, ABS_TOL)
        and scale_aware_close(stored_meas.get("std_yearly_mean_ttc_pd"), re_std_ttc, REL_TOL, ABS_TOL)
        and scale_aware_close(stored_cal_idx.get("cyclicality_index_pit"), re_idx_pit, REL_TOL, ABS_TOL)
        and scale_aware_close(stored_cal_idx.get("cyclicality_index_ttc"), re_idx_ttc, REL_TOL, ABS_TOL)
    )
    if re_idx_pit is None or re_idx_ttc is None:
        checks.add("cyclicality_indexes_stored_equal_recompute", meas_ok, "flat or <2y series stored consistently")
        checks.warn("cyclicality_index_defined", "observed yearly December default series is flat or <2 years; index undefined")
    else:
        checks.add(
            "cyclicality_indexes_recomputed_sql",
            meas_ok and re_idx_ttc >= 0.0 and re_idx_pit > re_idx_ttc,
            f"pit_index={re_idx_pit:.6f}, ttc_index={re_idx_ttc:.6f}, stored_tables_match={meas_ok}",
        )

    # Check 4: Enforce stored calibration gates read directly from calibration_results
    # Gate PIT on test and mature OOT, TTC on OOT mature years, and approximate December decile tests
    gated_citl = [
        ("calibration_in_the_large_pit", "test", "calibration_in_large_pit_test"),
        ("calibration_in_the_large_pit", "out_of_time", "calibration_in_large_pit_out_of_time"),
        ("calibration_in_the_large_ttc", "out_of_time_years", "calibration_in_large_ttc_out_of_time_years"),
    ]
    for test_n, scope_n, check_name in gated_citl:
        row = con.execute(
            """
            SELECT expected, observed, ratio, statistic, p_value, verdict, note
            FROM calibration_results
            WHERE test = ? AND scope = ?
            """,
            [test_n, scope_n],
        ).fetchone()
        exp_v, obs_v, rat_v, rel_v, p_v, verd_v, note_v = row
        if exp_v is None or obs_v is None or rat_v is None or rel_v is None:
            checks.warn(check_name, f"{scope_n}: undefined rate or zero observed defaults ({note_v})")
            continue
        p_txt = f", boot_p={p_v:.4f}" if p_v is not None else ""
        detail = f"{scope_n}: mean_pd={exp_v:.4%} vs observed={obs_v:.4%}, ratio={rat_v:.4f}, rel={rel_v:+.2%}{p_txt}"
        if verd_v == "PASS":
            checks.add(check_name, True, detail)
        elif verd_v == "WARN":
            checks.warn(check_name, detail)
        else:
            checks.add(check_name, False, detail)

    for scope_key in ("test", "out_of_time_december"):
        hl_row = con.execute(
            """
            SELECT statistic, p_value, verdict, note
            FROM calibration_results
            WHERE test = 'hosmer_lemeshow' AND scope = ?
            """,
            [scope_key],
        ).fetchone()
        hl_stat_v, hl_p_v, hl_verd, hl_note = hl_row
        hl_detail = (
            f"{scope_key}: HL={hl_stat_v:.2f}, p={hl_p_v:.4g}, {hl_note}"
            if hl_stat_v is not None and hl_p_v is not None
            else f"{scope_key}: {hl_note}"
        )
        if hl_verd == "WARN":
            checks.warn(f"hosmer_lemeshow_{scope_key}", hl_detail)
        else:
            checks.add(f"hosmer_lemeshow_{scope_key}", True, hl_detail)

        bin_row = con.execute(
            """
            SELECT rows, statistic, p_value, verdict, note
            FROM calibration_results
            WHERE test = 'binomial_decile_summary' AND scope = ?
            """,
            [scope_key],
        ).fetchone()
        b_rows, b_fail, b_minp, b_verd, b_note = bin_row
        n_fail = int(round(float(b_fail or 0.0)))
        bin_detail = (
            f"{scope_key}: min_p={b_minp:.4g}; {b_note}"
            if b_minp is not None
            else f"{scope_key}: {b_note}"
        )
        if b_verd == "WARN" or n_fail > 0:
            checks.warn(f"binomial_deciles_{scope_key}", bin_detail)
        else:
            checks.add(f"binomial_deciles_{scope_key}", True, bin_detail)


def write_calibration_chart(
    decile_frames: dict[str, pd.DataFrame],
    cal_df: pd.DataFrame,
    coverage: dict,
    chart_path: Path,
) -> None:
    # Plot observed default rate vs mean PIT PD by decile on December snapshots for test and OOT
    # Compute all titles, spans, and statistics dynamically from the current calibration tables
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.5), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], "test", f"Test split December snapshots ({coverage['test_span']})"),
        (axes[1], "out_of_time_december", f"Out-of-time December snapshots ({coverage['oot_dec_span']}, 1 row/loan/yr)"),
    ]
    all_vals = [
        float(decile_frames[k][["observed_rate", "mean_pd"]].to_numpy().max())
        for _, k, _ in panels
        if k in decile_frames and not decile_frames[k].empty
    ]
    max_y = max(all_vals) if all_vals else 0.10

    hl_summary = {}
    for ax, scope_key, panel_title in panels:
        df = decile_frames.get(scope_key, pd.DataFrame())
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cbd5e0")
        if df.empty:
            ax.text(0.5, 0.5, f"{panel_title}\n(no mature December rows)", transform=ax.transAxes, ha="center")
            continue

        dec = df["decile"].to_numpy(dtype=int)
        obs = df["observed_rate"].to_numpy(dtype=float)
        pit = df["mean_pd"].to_numpy(dtype=float)
        ax.plot(dec, obs, color="#1a202c", linewidth=2.2, marker="o", markersize=5.0, zorder=4)
        ax.plot(dec, pit, color="#1f4e78", linewidth=2.2, marker="s", markersize=4.5, linestyle="--", zorder=3)

        hl_row = cal_df.loc[(cal_df["test"] == "hosmer_lemeshow") & (cal_df["scope"] == scope_key)].iloc[0]
        bin_row = cal_df.loc[(cal_df["test"] == "binomial_decile_summary") & (cal_df["scope"] == scope_key)].iloc[0]
        citl_scope = "out_of_time_december" if scope_key == "out_of_time_december" else "test"
        cal_row = cal_df.loc[(cal_df["test"] == "calibration_in_the_large_pit") & (cal_df["scope"] == citl_scope)].iloc[0]
        hl_summary[scope_key] = (hl_row, bin_row, cal_row)

        p_txt = f"{hl_row['p_value']:.3g}" if pd.notna(hl_row["p_value"]) else "N/A"
        boot_txt = f"{cal_row['p_value']:.3g}" if pd.notna(cal_row["p_value"]) else "N/A"
        rel_txt = f"{cal_row['statistic']:+.1%}" if pd.notna(cal_row["statistic"]) else "N/A"
        ax.text(
            0.03,
            0.94,
            f"{panel_title}\n"
            f"Mean PIT {cal_row['expected']:.2%} vs obs {cal_row['observed']:.2%} ({rel_txt}, boot p={boot_txt})\n"
            f"HL = {hl_row['statistic']:.1f} (p = {p_txt}, approx); {int(bin_row['statistic'])}/10 binomial fails (99%)",
            transform=ax.transAxes,
            va="top",
            fontsize=8.3,
            color="#1a202c",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7fafc", edgecolor="#cbd5e0", linewidth=0.6),
        )

        y_obs_10, y_pit_10 = float(obs[-1]), float(pit[-1])
        obs_mult = 1.28 if y_obs_10 >= y_pit_10 else 0.78
        pit_mult = 0.72 if y_obs_10 >= y_pit_10 else 1.28
        ax.annotate(
            f"Observed ({y_obs_10:.2%})",
            xy=(dec[-1], y_obs_10),
            xytext=(dec[-1] - 0.55, max(y_obs_10 * obs_mult, 1e-4)),
            ha="right",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#1a202c",
            arrowprops=dict(arrowstyle="-", color="#1a202c", lw=0.7),
        )
        ax.annotate(
            f"PIT PD ({y_pit_10:.2%})",
            xy=(dec[-1], y_pit_10),
            xytext=(dec[-1] - 0.55, max(y_pit_10 * pit_mult, 1e-4)),
            ha="right",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#1f4e78",
            arrowprops=dict(arrowstyle="-", color="#1f4e78", lw=0.7),
        )

        ax.set_yscale("symlog", linthresh=0.002)
        ax.set_ylim(0.0, max(max_y * 1.45, 0.10))
        ax.set_xticks(dec)
        ax.set_xlim(0.6, 10.4)
        ax.set_xlabel("PIT PD decile (1 = lowest risk, 10 = highest risk)")

    yticks = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
    axes[0].set_yticks([y for y in yticks if y <= max(max_y * 1.45, 0.10)])
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.1f}%"))
    axes[0].set_ylabel("12-month default rate / mean PIT PD")

    if "test" in hl_summary and "out_of_time_december" in hl_summary:
        t_hl, t_bin, _ = hl_summary["test"]
        o_hl, o_bin, _ = hl_summary["out_of_time_december"]
        headline = (
            f"PIT PD passes decile fit on test (HL p = {t_hl['p_value']:.2f}, {int(t_bin['statistic'])}/10 fails) "
            f"and shows {int(o_bin['statistic'])}/10 binomial fail on OOT Decembers (HL p = {o_hl['p_value']:.3g}, approx)"
        )
    else:
        headline = "Observed 12-month default rate vs mean PIT PD across mature December deciles"

    fig.suptitle(
        f"{headline}\n"
        f"Mature December snapshots (<= {coverage['mature_date']}, 1 row/loan/yr); "
        f"{coverage['incomplete_sample_rows']:,} partial-window rows excluded",
        x=0.04,
        ha="left",
        fontsize=10.2,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def write_cyclicality_chart(
    cyclicality_df: pd.DataFrame,
    coverage: dict,
    chart_path: Path,
) -> None:
    # Plot mature December observed default rate against yearly mean PIT PD and TTC PD
    # State both cyclicality indexes dynamically in the title and right-hand line labels
    years = cyclicality_df["year"].to_numpy(dtype=int)
    obs = cyclicality_df["observed_rate"].to_numpy(dtype=float)
    pit = cyclicality_df["mean_pit_pd"].to_numpy(dtype=float)
    ttc = cyclicality_df["mean_ttc_pd"].to_numpy(dtype=float)
    idx_pit = coverage["idx_pit"]
    idx_ttc = coverage["idx_ttc"]
    lra_dev_train = coverage["lra_dev_train"]
    dev_cut = coverage["dev_cut"]

    fig, ax = plt.subplots(figsize=(11.2, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot([years[0], years[-1]], [lra_dev_train, lra_dev_train], color="#718096", linewidth=1.3, linestyle="--", zorder=1)
    ax.plot(years, obs, color="#1a202c", linewidth=2.3, marker="o", markersize=4.2, zorder=3)
    ax.plot(years, pit, color="#1f4e78", linewidth=2.2, marker="s", markersize=3.8, zorder=4)
    ax.plot(years, ttc, color="#c05621", linewidth=2.4, marker="^", markersize=4.2, zorder=5)

    y_max = float(max(obs.max(), pit.max(), ttc.max(), lra_dev_train))
    if int(years[-1]) > dev_cut.year:
        ax.axvline(dev_cut.year + 0.5, color="#a0aec0", linestyle=":", linewidth=1.2, zorder=1)
        ax.text(dev_cut.year + 0.3, y_max * 1.13, f"Development (<= {dev_cut.year})", ha="right", va="top", fontsize=8.2, color="#4a5568")
        ax.text(dev_cut.year + 0.7, y_max * 1.13, "OOT", ha="left", va="top", fontsize=8.2, color="#4a5568")

    pit_lbl = f"PIT PD (index {idx_pit:.2f})" if idx_pit is not None else "PIT PD (index N/A)"
    ttc_lbl = f"TTC PD (index {idx_ttc:.2f})" if idx_ttc is not None else "TTC PD (index N/A)"
    last_x = int(years[-1])
    endpoints = sorted(
        [
            ("Observed rate", float(obs[-1]), "#1a202c"),
            (pit_lbl, float(pit[-1]), "#1f4e78"),
            (ttc_lbl, float(ttc[-1]), "#c05621"),
            (f"Dev train LRA ({lra_dev_train:.2%})", lra_dev_train, "#4a5568"),
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    min_gap = y_max * 0.068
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
            fontsize=8.6,
            fontweight="bold",
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.7, alpha=0.6) if abs(y_pos - yv) > 1e-4 else None,
        )

    peak_idx = int(np.argmax(obs))
    peak_yr = int(years[peak_idx])
    ax.annotate(
        f"{peak_yr} peak: {obs[peak_idx]:.2%} obs\n{pit[peak_idx]:.2%} PIT vs {ttc[peak_idx]:.2%} TTC",
        xy=(peak_yr, obs[peak_idx]),
        xytext=(min(peak_yr + 2.2, last_x - 3.5), obs[peak_idx] * 0.94),
        fontsize=8.5,
        color="#1a202c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#edf2f7", edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color="#4a5568", lw=0.9),
    )

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.1f}%"))
    ax.set_xticks(years[::2])
    ax.set_xlim(int(years[0]) - 0.5, last_x + 6.6)
    ax.set_ylim(0.0, y_max * 1.18)
    ax.set_xlabel("Mature December snapshot year")
    ax.set_ylabel("12-month default rate / mean PD")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cbd5e0")

    pit_t = f"{idx_pit:.2f}" if idx_pit is not None else "N/A"
    ttc_t = f"{idx_ttc:.2f}" if idx_ttc is not None else "N/A"
    ax.set_title(
        f"PIT PD tracks the cycle (index {pit_t}) while TTC PD dampens swings (index {ttc_t})\n"
        f"Mature December performing book 12m default rate vs mean PD ({years[0]}-{years[-1]}, <= {coverage['mature_date']}; "
        f"index = std(yearly mean PD) / std(yearly observed rate))",
        loc="left",
        fontsize=9.8,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    # Build pd_estimates, evaluate mature calibration and cyclicality, verify checks, and export outputs
    # Commit DuckDB tables only if all checks pass, then write CSV and PNG files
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
            total_rows = build_pd_estimates(con, cut_date)
            cal_df, cyclicality_df, measures_df, decile_frames, coverage = compute_calibration_and_cyclicality(
                con, cut_date
            )
            write_results_tables(con, cal_df, cyclicality_df, measures_df)

            print(
                f"Database: {'sample' if args.sample else 'full'} "
                f"(data_cut_month={cut_month}, mature_cutoff={coverage['mature_date']}, dev_cut={coverage['dev_cut']})"
            )
            print(
                f"  pd_estimates rows: {total_rows:,} "
                f"(mature_sample={coverage['mature_sample_rows']:,}, "
                f"incomplete_window={coverage['incomplete_sample_rows']:,}, "
                f"non_sample={coverage['non_sample_rows']:,})"
            )
            if coverage["incomplete_sample_rows"] > 0:
                inc_obs = coverage["inc_defaults"] / coverage["incomplete_sample_rows"]
                print(
                    f"  info only - incomplete 12m window ({str(coverage['inc_min_mo'])[:7]} to {str(coverage['inc_max_mo'])[:7]}): "
                    f"rows={coverage['incomplete_sample_rows']:,} (defaults={coverage['inc_defaults']:,}, "
                    f"payoffs={coverage['inc_payoffs']:,}, obs={inc_obs:.2%}, mean_pit={coverage['inc_mean_pit']:.2%}); "
                    f"all_oot_rows={coverage['oot_all_rows']:,} (obs={coverage['oot_all_obs']:.4%}, mean_pit={coverage['oot_all_pit']:.4%}) — scored, not judged"
                )
            for row in cal_df.loc[
                cal_df["test"].isin(["calibration_in_the_large_pit", "calibration_in_the_large_ttc"])
            ].itertuples():
                exp_s = f"{row.expected:.4%}" if pd.notna(row.expected) else "N/A"
                obs_s = f"{row.observed:.4%}" if pd.notna(row.observed) else "N/A"
                rat_s = f"{row.ratio:.4f}" if pd.notna(row.ratio) else "N/A"
                rel_s = f"{row.statistic:+.2%}" if pd.notna(row.statistic) else "N/A"
                p_s = f", boot_p={row.p_value:.4f}" if pd.notna(row.p_value) else ""
                tag = "PIT" if row.test == "calibration_in_the_large_pit" else "TTC"
                print(
                    f"  {tag} calibration [{row.scope}] ({row.verdict}): rows={row.rows:,}, "
                    f"pd={exp_s}, obs={obs_s}, ratio={rat_s}, rel={rel_s}{p_s}"
                )
            pit_idx_s = f"{coverage['idx_pit']:.4f}" if coverage["idx_pit"] is not None else "N/A"
            ttc_idx_s = f"{coverage['idx_ttc']:.4f}" if coverage["idx_ttc"] is not None else "N/A"
            print(
                f"  cyclicality index: PIT={pit_idx_s}, TTC={ttc_idx_s} "
                f"(across {len(cyclicality_df)} mature December years)"
            )

            run_checks(con, checks, coverage, cut_date)
            checks.finish()
            record_run(con, "2.5", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")

        output_dir.mkdir(parents=True, exist_ok=True)
        cal_csv = output_dir / "calibration_results.csv"
        cyc_csv = output_dir / "cyclicality.csv"
        dec_png = output_dir / "calibration_by_decile.png"
        cyc_png = output_dir / "cyclicality.png"

        cal_df.to_csv(cal_csv, index=False)
        cyclicality_df.to_csv(cyc_csv, index=False)
        write_calibration_chart(decile_frames, cal_df, coverage, dec_png)
        write_cyclicality_chart(cyclicality_df, coverage, cyc_png)

        for path in (cal_csv, cyc_csv, dec_png, cyc_png):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
        print(
            f"record_run: step=2.5, script={Path(__file__).name}, "
            f"database={'sample' if args.sample else 'full'}, checks={checks.passed}/{checks.total}"
        )
    finally:
        con.close()


if __name__ == "__main__":
    main()
