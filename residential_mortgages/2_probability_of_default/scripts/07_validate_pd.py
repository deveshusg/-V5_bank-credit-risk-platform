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
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import integrate, optimize, special, stats

import pd_common
from residential_mortgages.shared import (
    Checks,
    check_matches_recompute,
    connect,
    now_ist,
    record_run,
    regulatory_parameters,
    settings,
)

GINI_GREEN = 0.50
GINI_AMBER = 0.30
GINI_DROP_GREEN_PP = 5.0
GINI_DROP_AMBER_PP = 10.0
P_GREEN = 0.05
P_AMBER = 0.01
PSI_GREEN = 0.10
PSI_AMBER = 0.25
PIT_REL_GREEN = 0.10
PIT_REL_AMBER = 0.20
SCORE_BAND_WIDTH = 20
LOW_DEFAULT_THRESHOLD = 20
PLUTO_TASCHE_CONF = 0.90
MOC_CONF = 0.95
MOC_CAT_A_RATE = 0.05
MOC_CAT_B_RATE = 0.05
MOC_A_EST_BAL_LTV_LIMIT = 0.01
MOC_A_MISSING_MACRO_LIMIT = 0.01
MOC_A_RESTATED_APP_LIMIT = 0.0
POISSON_BINOM_EXACT_MAX_N = 200_000
STAT_TOL = 1e-9
HM_SE_MAX_GAP = 0.02
ROC_MAX_AUC_DIFF = 5e-4
PYTHON_CHECK_SAMPLE_CAP = 50_000


def parse_args() -> argparse.Namespace:
    # Choose whether to run independent PD validation on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 2.7 PD validation and Module 2 report")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def traffic_light_gini(gini: float) -> str:
    # Classify discriminatory power on the Gini scale into green, amber, or red
    # Return green for Gini >= 0.50, amber for 0.30 to 0.50, and red below 0.30
    if not math.isfinite(gini):
        return "red"
    if gini >= GINI_GREEN:
        return "green"
    if gini >= GINI_AMBER:
        return "amber"
    return "red"


def traffic_light_drop(drop_pp: float) -> str:
    # Classify train-to-out-of-time Gini deterioration in percentage points
    # Return green below 5pp, amber from 5pp to 10pp, and red above 10pp
    if not math.isfinite(drop_pp):
        return "red"
    if drop_pp < GINI_DROP_GREEN_PP:
        return "green"
    if drop_pp <= GINI_DROP_AMBER_PP:
        return "amber"
    return "red"


def traffic_light_p(p_val: float) -> str:
    # Classify calibration or back-test p-values against project traffic-light thresholds
    # Return green for p >= 0.05, amber for 0.01 to 0.05, and red below 0.01
    if not math.isfinite(p_val):
        return "red"
    if p_val >= P_GREEN:
        return "green"
    if p_val >= P_AMBER:
        return "amber"
    return "red"


def traffic_light_psi(psi: float) -> str:
    # Classify Population Stability Index shifts into green, amber, or red
    # Return green below 0.10, amber from 0.10 to 0.25, and red above 0.25
    if not math.isfinite(psi):
        return "red"
    if psi < PSI_GREEN:
        return "green"
    if psi <= PSI_AMBER:
        return "amber"
    return "red"


def apply_moc_formula(
    pd_val: float,
    moc_a: float,
    moc_b: float,
    moc_c: float,
    pd_floor: float,
) -> float:
    # Apply Category A, B, and C Margin of Conservatism add-ons with regulatory floor and 100% cap
    # Scale by (1 + A + B), add C, clamp below at pd_floor (CRE32.58), and clamp above at 1.0
    val = float(pd_val) * (1.0 + float(moc_a) + float(moc_b)) + float(moc_c)
    return min(1.0, max(float(pd_floor), val))


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    # Compute the Hanley-McNeil (1982) analytical standard error of an empirical AUC
    # Evaluate Q1 and Q2 variance terms from AUC and positive/negative sample counts
    if n_pos <= 0 or n_neg <= 0:
        return 0.0
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * auc * auc) / (1.0 + auc)
    var = (auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (
        float(n_pos) * float(n_neg)
    )
    return math.sqrt(max(var, 0.0))


def auc_delong_ks_from_grouped_sql(
    con: duckdb.DuckDBPyConnection,
    grouped_sql: str,
) -> dict:
    # Compute AUC, Gini, KS, and unclustered DeLong SE in DuckDB SQL from grouped counts
    # Expect grouped_sql to return (score, defaults, goods) with higher score meaning lower default risk
    row = con.execute(
        f"""
        WITH g AS (
            SELECT score::DOUBLE AS s,
                   SUM(defaults)::DOUBLE AS b,
                   SUM(goods)::DOUBLE AS g
            FROM ({grouped_sql})
            GROUP BY 1
        ),
        c AS (
            SELECT s, b, g,
                   SUM(b) OVER () AS m,
                   SUM(g) OVER () AS n,
                   COALESCE(SUM(g) OVER (ORDER BY s ASC ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING), 0.0) AS g_above,
                   COALESCE(SUM(b) OVER (ORDER BY s ASC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0.0) AS b_below,
                   SUM(b) OVER (ORDER BY s ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_b,
                   SUM(g) OVER (ORDER BY s ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_g
            FROM g
        ),
        v AS (
            SELECT s, b, g, m, n,
                   (g_above + 0.5 * g) / NULLIF(n, 0.0) AS v10,
                   (b_below + 0.5 * b) / NULLIF(m, 0.0) AS v01,
                   ABS(cum_b / NULLIF(m, 0.0) - cum_g / NULLIF(n, 0.0)) AS ks_step
            FROM c
        ),
        theta AS (
            SELECT SUM(b * v10) / NULLIF(MAX(m), 0.0) AS auc,
                   MAX(m) AS m,
                   MAX(n) AS n,
                   MAX(ks_step) AS ks
            FROM v
        )
        SELECT COALESCE(t.m, 0)::BIGINT AS defaults,
               COALESCE(t.n, 0)::BIGINT AS goods,
               COALESCE(t.m + t.n, 0)::BIGINT AS rows,
               t.auc::DOUBLE AS auc,
               (2.0 * t.auc - 1.0)::DOUBLE AS gini,
               t.ks::DOUBLE AS ks,
               SQRT(
                   GREATEST(
                       SUM(v.b * POWER(v.v10 - t.auc, 2)) / NULLIF((t.m - 1.0) * t.m, 0.0)
                     + SUM(v.g * POWER(v.v01 - t.auc, 2)) / NULLIF((t.n - 1.0) * t.n, 0.0),
                       0.0
                   )
               )::DOUBLE AS se_delong
        FROM v
        CROSS JOIN theta t
        GROUP BY t.m, t.n, t.auc, t.ks
        """
    ).fetchone()
    if row is None or row[3] is None:
        return {
            "rows": 0,
            "defaults": 0,
            "goods": 0,
            "auc": float("nan"),
            "gini": float("nan"),
            "ks": float("nan"),
            "se_delong": float("nan"),
            "se_hm": float("nan"),
        }
    bads = int(row[0])
    goods = int(row[1])
    total_rows = int(row[2])
    auc = float(row[3])
    gini = float(row[4])
    ks = float(row[5])
    se_delong = float(row[6]) if row[6] is not None else 0.0
    se_hm = hanley_mcneil_se(auc, bads, goods)
    return {
        "rows": total_rows,
        "defaults": bads,
        "goods": goods,
        "auc": auc,
        "gini": gini,
        "ks": ks,
        "se_delong": se_delong,
        "se_hm": se_hm,
    }


def binomial_and_jeffreys_p(defaults: int, rows: int, pd_val: float) -> tuple[float, float]:
    # Compute one-sided binomial upper tail and Jeffreys Beta(D+0.5, N-D+0.5) lower-tail probability
    # Small values (< 0.01) indicate observed defaults significantly exceed the predicted PD
    if rows <= 0:
        return 1.0, 1.0
    p_clamped = min(1.0, max(0.0, float(pd_val)))
    p_binom = float(stats.binomtest(int(defaults), int(rows), p_clamped, alternative="greater").pvalue)
    p_jeffreys_lower = float(stats.beta.cdf(p_clamped, defaults + 0.5, rows - defaults + 0.5))
    return p_binom, p_jeffreys_lower


def poisson_binomial_volkova_sf(
    counts: np.ndarray,
    probs: np.ndarray,
    defaults: int,
) -> float:
    # Compute P(S >= defaults) via Volkova (1996) skewness-corrected refined normal approximation
    # Apply continuity correction and 3rd-cumulant Edgeworth adjustment for heterogeneous Bernoulli sums
    n_arr = np.asarray(counts, dtype=float)
    p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    total_n = int(np.sum(n_arr))
    if defaults <= 0:
        return 1.0
    if defaults > total_n:
        return 0.0
    mu = float(np.sum(n_arr * p_arr))
    var = float(np.sum(n_arr * p_arr * (1.0 - p_arr)))
    if var <= 1e-15:
        return 1.0 if defaults <= mu + 1e-12 else 0.0
    sigma = math.sqrt(var)
    gamma = float(np.sum(n_arr * p_arr * (1.0 - p_arr) * (1.0 - 2.0 * p_arr)))
    x = (float(defaults) - 0.5 - mu) / sigma
    cdf = float(stats.norm.cdf(x) + (gamma / (6.0 * (sigma ** 3))) * (1.0 - x * x) * stats.norm.pdf(x))
    return min(1.0, max(0.0, 1.0 - cdf))


def poisson_binomial_group_sf(
    counts: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    defaults: int,
) -> tuple[float, str]:
    # Compute exact or refined-normal P(S >= defaults) for heterogeneous grade counts and PDs
    # Use exact FFT over grouped Binomial characteristic functions up to 200k rows and Volkova RNA above
    n_arr = np.asarray(counts, dtype=np.int64)
    p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    mask = n_arr > 0
    n_arr, p_arr = n_arr[mask], p_arr[mask]
    total_n = int(np.sum(n_arr))
    if total_n == 0 or defaults <= 0:
        return 1.0, "degenerate"
    if defaults > total_n:
        return 0.0, "degenerate"
    if len(n_arr) == 1:
        pval = float(stats.binomtest(int(defaults), int(n_arr[0]), float(p_arr[0]), alternative="greater").pvalue)
        return pval, "exact_binomial"
    if total_n <= POISSON_BINOM_EXACT_MAX_N:
        m = 1 << (total_n + 1).bit_length()
        w = 2.0 * np.pi * np.fft.rfftfreq(m)
        z = np.exp(-1j * w)
        log_cf = np.zeros_like(z, dtype=np.complex128)
        for nk, pk in zip(n_arr, p_arr):
            if pk > 0.0:
                log_cf += float(nk) * np.log((1.0 - pk) + pk * z)
        pmf = np.fft.irfft(np.exp(log_cf), n=m)[: total_n + 1]
        pmf = np.maximum(pmf, 0.0)
        tot_mass = float(np.sum(pmf))
        if tot_mass > 0.0:
            pmf = pmf / tot_mass
        return min(1.0, max(0.0, float(np.sum(pmf[int(defaults) :])))), "exact_poisson_binomial_cf"
    return poisson_binomial_volkova_sf(n_arr, p_arr, int(defaults)), "volkova_refined_normal"


def pluto_tasche_upper_bound(cum_defaults: int, cum_rows: int, confidence: float = PLUTO_TASCHE_CONF) -> float:
    # Compute the Pluto-Tasche most-prudent upper PD bound in the one-period independent case
    # Invert the cumulative binomial tail across grade k and all riskier grades using Beta quantiles
    if cum_rows <= 0 or cum_defaults >= cum_rows:
        return 1.0
    if cum_defaults == 0:
        return 1.0 - (1.0 - confidence) ** (1.0 / cum_rows)
    return float(stats.beta.ppf(confidence, cum_defaults + 1, cum_rows - cum_defaults))


def t_interval_upper_diff(yearly_rates: list[float] | np.ndarray, confidence: float = MOC_CONF) -> dict:
    # Compute equal-year mean, spread, and one-sided t-interval upper margin over yearly default rates
    # Reflect cycle and within-year dependence via the empirical variance across development December years
    rates = np.asarray(yearly_rates, dtype=float)
    n_yrs = int(len(rates))
    if n_yrs == 0:
        return {"years": 0, "lra": 0.0, "sd": 0.0, "se": 0.0, "t_crit": 0.0, "upper": 0.0, "margin": 0.0}
    lra = float(np.mean(rates))
    if n_yrs < 2:
        return {"years": n_yrs, "lra": lra, "sd": 0.0, "se": 0.0, "t_crit": 0.0, "upper": lra, "margin": 0.0}
    sd = float(np.std(rates, ddof=1))
    se = sd / math.sqrt(float(n_yrs))
    t_crit = float(stats.t.ppf(confidence, df=n_yrs - 1))
    margin = max(0.0, t_crit * se)
    upper = min(1.0, lra + margin)
    return {
        "years": n_yrs,
        "lra": lra,
        "sd": sd,
        "se": se,
        "t_crit": t_crit,
        "upper": upper,
        "margin": margin,
    }


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Run known-answer self-tests for DeLong/HM, Binomial/Jeffreys, Poisson-binomial, Pluto-Tasche, PSI, and MoC
    # Verify every analytical helper and boundary guard before running production database validations
    results = []

    # Test 1: AUC, Gini, KS, DeLong SE, and Hanley-McNeil SE on a tiny 3-score grouped table
    # 20 bads and 20 goods: score 100 (15B, 5G), 200 (5B, 5G), 300 (0B, 10G) -> AUC=0.8125, Gini=0.625, KS=0.50
    mem = duckdb.connect()
    res_sql = auc_delong_ks_from_grouped_sql(
        mem,
        "SELECT * FROM (VALUES (100, 15, 5), (200, 5, 5), (300, 0, 10)) t(score, defaults, goods)",
    )
    mem.close()
    pos_scores = np.array([100.0] * 15 + [200.0] * 5)
    neg_scores = np.array([100.0] * 5 + [200.0] * 5 + [300.0] * 10)
    v10_row = np.array([np.mean((-neg_scores < -x) + 0.5 * (-neg_scores == -x)) for x in pos_scores])
    v01_row = np.array([np.mean((-pos_scores > -y) + 0.5 * (-pos_scores == -y)) for y in neg_scores])
    auc_row = float(np.mean(v10_row))
    se_row = math.sqrt(float(np.var(v10_row, ddof=1)) / 20.0 + float(np.var(v01_row, ddof=1)) / 20.0)
    hm_exp = hanley_mcneil_se(0.8125, 20, 20)
    ok_auc = (
        abs(res_sql["auc"] - 0.8125) < 1e-12
        and abs(res_sql["gini"] - 0.625) < 1e-12
        and abs(res_sql["ks"] - 0.50) < 1e-12
        and abs(auc_row - 0.8125) < 1e-12
        and abs(res_sql["se_delong"] - se_row) < 1e-12
        and abs(res_sql["se_hm"] - hm_exp) < 1e-12
    )
    results.append(
        (
            "self_test_auc_delong_hm_known",
            ok_auc,
            f"auc={res_sql['auc']:.4f} (exp 0.8125), se_delong_diff={abs(res_sql['se_delong'] - se_row):.2e}",
        )
    )

    # Test 2: Binomial upper tail and Jeffreys Beta(D+0.5, N-D+0.5) lower-tail probability (N=20, D=4, p0=0.05)
    # Compare against explicit binomial PMF sum and numerical integration of the Beta PDF on [0, p0]
    n_k, d_k, p0_k = 20, 4, 0.05
    p_binom_got, p_jeff_got = binomial_and_jeffreys_p(d_k, n_k, p0_k)
    p_binom_exp = sum(
        math.comb(n_k, j) * (p0_k ** j) * ((1.0 - p0_k) ** (n_k - j))
        for j in range(d_k, n_k + 1)
    )
    a_j, b_j = d_k + 0.5, n_k - d_k + 0.5
    beta_norm = math.exp(math.lgamma(a_j) + math.lgamma(b_j) - math.lgamma(a_j + b_j))
    p_jeff_exp, _ = integrate.quad(
        lambda x: (x ** (a_j - 1.0)) * ((1.0 - x) ** (b_j - 1.0)) / beta_norm,
        0.0,
        p0_k,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    ok_cal = abs(p_binom_got - p_binom_exp) < 1e-12 and abs(p_jeff_got - p_jeff_exp) < 1e-12
    results.append(
        (
            "self_test_binomial_jeffreys_known",
            ok_cal,
            f"binom_diff={abs(p_binom_got - p_binom_exp):.2e}, jeffreys_lower_diff={abs(p_jeff_got - p_jeff_exp):.2e}",
        )
    )

    # Test 3: Heterogeneous Poisson-binomial tail vs exact DP convolution, scipy.stats.poisson_binom, and Volkova RNA
    # Verify exact agreement on a 3-group mixed-PD book and <1e-4 accuracy for large-N Volkova approximation
    grp_n = [10, 10, 5]
    grp_p = [0.02, 0.10, 0.30]
    dp = np.array([1.0], dtype=float)
    for nk, pk in zip(grp_n, grp_p):
        pmf_k = stats.binom.pmf(np.arange(nk + 1), nk, pk)
        dp = np.convolve(dp, pmf_k)
    p_pb_dp = float(np.sum(dp[4:]))
    p_pb_cf, pb_method = poisson_binomial_group_sf(grp_n, grp_p, 4)
    p_pb_scipy = float(stats.poisson_binom(np.repeat(grp_p, grp_n)).sf(3))
    lg_n = np.array([10_000, 10_000, 5_000])
    lg_p = np.array([0.005, 0.02, 0.05])
    p_lg_cf, _ = poisson_binomial_group_sf(lg_n, lg_p, 520)
    p_lg_rna = poisson_binomial_volkova_sf(lg_n, lg_p, 520)
    ok_pb = (
        pb_method == "exact_poisson_binomial_cf"
        and abs(p_pb_cf - p_pb_dp) < 1e-12
        and abs(p_pb_cf - p_pb_scipy) < 1e-12
        and abs(p_lg_cf - p_lg_rna) < 1e-4
    )
    results.append(
        (
            "self_test_poisson_binomial_known",
            ok_pb,
            f"cf_vs_dp={abs(p_pb_cf - p_pb_dp):.2e}, cf_vs_scipy={abs(p_pb_cf - p_pb_scipy):.2e}, "
            f"rna_vs_cf={abs(p_lg_cf - p_lg_rna):.2e}",
        )
    )

    # Test 4: Pluto-Tasche textbook 3-grade low-default case at 90% confidence
    # Grades A (100, 0), B (400, 0), C (300, 2): verify monotonicity and exact Binomial CDF = 1 - 0.90
    pt_a = pluto_tasche_upper_bound(0 + 0 + 2, 100 + 400 + 300, 0.90)
    pt_b = pluto_tasche_upper_bound(0 + 2, 400 + 300, 0.90)
    pt_c = pluto_tasche_upper_bound(2, 300, 0.90)
    pt_zero = pluto_tasche_upper_bound(0, 500, 0.90)
    pt_zero_exp = 1.0 - 0.10 ** (1.0 / 500.0)
    cdf_a = float(stats.binom.cdf(2, 800, pt_a))
    cdf_b = float(stats.binom.cdf(2, 700, pt_b))
    cdf_c = float(stats.binom.cdf(2, 300, pt_c))
    ok_pt = (
        pt_a < pt_b < pt_c
        and abs(cdf_a - 0.10) < 1e-12
        and abs(cdf_b - 0.10) < 1e-12
        and abs(cdf_c - 0.10) < 1e-12
        and abs(pt_zero - pt_zero_exp) < 1e-12
    )
    results.append(
        (
            "self_test_pluto_tasche_known",
            ok_pt,
            f"A={pt_a:.5f} < B={pt_b:.5f} < C={pt_c:.5f}, max_tail_err={max(abs(cdf_a-0.1), abs(cdf_b-0.1), abs(cdf_c-0.1)):.2e}",
        )
    )

    # Test 5: Known-answer PSI on two synthetic vectors including zero-count floor
    # Verify exact sum (actual - expected) * ln(actual / expected) with 0.0001 floor
    ok_psi_base, psi_detail = pd_common.test_psi_known()
    psi_zero = pd_common.compute_psi([100, 0], [50, 50], floor=0.0001)
    psi_zero_exp = (0.5 - 1.0) * math.log(0.5 / 1.0) + (0.5 - 0.0001) * math.log(0.5 / 0.0001)
    ok_psi = ok_psi_base and abs(psi_zero - psi_zero_exp) < 1e-12
    results.append(
        (
            "self_test_psi_known",
            ok_psi,
            f"{psi_detail}; zero_band_diff={abs(psi_zero - psi_zero_exp):.2e}",
        )
    )

    # Test 6: Category C yearly t-interval MoC on 5 known annual rates
    # Verify mean, sample SD, and one-sided 95% t margin against exact hand formula
    yr_r = [0.01, 0.02, 0.01, 0.03, 0.01]
    t_res = t_interval_upper_diff(yr_r, confidence=0.95)
    exp_mean = 0.016
    exp_sd = math.sqrt(sum((x - exp_mean) ** 2 for x in yr_r) / 4.0)
    exp_margin = float(stats.t.ppf(0.95, df=4)) * exp_sd / math.sqrt(5.0)
    ok_t = abs(t_res["lra"] - exp_mean) < 1e-12 and abs(t_res["margin"] - exp_margin) < 1e-12
    results.append(
        (
            "self_test_moc_cat_c_t_interval_known",
            ok_t,
            f"margin={t_res['margin']:.6f} (exp {exp_margin:.6f})",
        )
    )

    # Test 7: Capital PD MoC formula enforces both 0.05% floor and 100% cap
    # Verify high-PD inputs (e.g. 0.95 with 10% relative MoC) clamp cleanly at 1.0 rather than exceeding 100%
    cap_hi = apply_moc_formula(0.95, 0.05, 0.05, 0.003, 0.0005)
    cap_lo = apply_moc_formula(0.0001, 0.0, 0.0, 0.0, 0.0005)
    cap_mid = apply_moc_formula(0.02, 0.05, 0.05, 0.003, 0.0005)
    ok_cap = (
        abs(cap_hi - 1.0) < 1e-12
        and abs(cap_lo - 0.0005) < 1e-12
        and abs(cap_mid - 0.025) < 1e-12
    )
    results.append(
        (
            "self_test_capital_pd_bounds_known",
            ok_cap,
            f"high_clamped={cap_hi:.4f}, low_floored={cap_lo:.4f}, mid={cap_mid:.4f}",
        )
    )
    return results


def compute_margin_of_conservatism(
    con: duckdb.DuckDBPyConnection,
    pd_floor: float,
    dev_cut: date,
    mature_cut: date,
) -> tuple[pd.DataFrame, dict, list[dict]]:
    # Derive Category A, B, and C Margin of Conservatism components under Basel CRE36.67 (project conventions)
    # Use explicit PD-relevant data flags for A, era-pooling project rule for B, and development yearly t-interval for C
    mature_sql = pd_common.mature_window_sql("p.snapshot_month")
    dev_iso = dev_cut.isoformat()

    # Category A: explicit PD-relevant flags over mature development rows and kept application field restatements
    # Measure estimated early balances / missing reported LTV, missing macro values, and restated application fields
    flag_row = con.execute(
        f"""
        SELECT COUNT(*)::BIGINT AS dev_rows,
               COUNT(DISTINCT p.loan_id)::BIGINT AS dev_loans,
               COUNT(*) FILTER (WHERE b.upb_estimated)::BIGINT AS est_bal_rows,
               COUNT(*) FILTER (WHERE f.current_ltv_known IS NULL)::BIGINT AS missing_ltv_rows,
               COUNT(*) FILTER (WHERE b.upb_estimated OR f.current_ltv_known IS NULL)::BIGINT AS est_bal_or_missing_ltv_rows,
               COUNT(*) FILTER (
                   WHERE pp.used_score_only_fallback
                      OR f.state_hpi_change_12m IS NULL
                      OR f.unemployment_change_12m IS NULL
               )::BIGINT AS missing_macro_rows,
               COUNT(*) FILTER (WHERE pp.used_score_only_fallback)::BIGINT AS fallback_rows
        FROM pd_estimates p
        JOIN book_snapshots b
          ON b.snapshot_month = p.snapshot_month
         AND b.loan_id = p.loan_id
        JOIN loan_month_features f
          ON f.loan_id = p.loan_id
         AND f.reporting_period = p.snapshot_month
        JOIN pit_pd pp
          ON pp.snapshot_month = p.snapshot_month
         AND pp.loan_id = p.loan_id
        WHERE p.in_model_sample
          AND p.snapshot_month <= DATE '{dev_iso}'
          AND {mature_sql}
        """
    ).fetchone()
    dev_rows_a = int(flag_row[0])
    est_bal_rows = int(flag_row[2])
    missing_ltv_rows = int(flag_row[3])
    est_bal_or_missing_ltv_rows = int(flag_row[4])
    missing_macro_rows = int(flag_row[5])
    fallback_rows = int(flag_row[6])

    est_bal_ltv_share = est_bal_or_missing_ltv_rows / dev_rows_a if dev_rows_a > 0 else 0.0
    missing_macro_share = missing_macro_rows / dev_rows_a if dev_rows_a > 0 else 0.0

    restate_row = con.execute(
        """
        SELECT COALESCE(SUM(o.loans_restated), 0)::BIGINT,
               (SELECT COALESCE(NULLIF(SUM(loans), 0), (SELECT COUNT(*) FROM loans)) FROM load_log)::BIGINT
        FROM origination_restatements o
        JOIN application_scorecard_fields a
          ON a.field = o.column_name
         AND a.kept
        """
    ).fetchone()
    restated_app_events = int(restate_row[0])
    full_pop_loans = int(restate_row[1])
    restated_app_share = restated_app_events / full_pop_loans if full_pop_loans > 0 else 0.0

    cat_a_triggers = []
    if est_bal_ltv_share > MOC_A_EST_BAL_LTV_LIMIT:
        cat_a_triggers.append(
            f"est_bal/missing_ltv={est_bal_ltv_share:.2%} ({est_bal_or_missing_ltv_rows:,}/{dev_rows_a:,} dev rows > {MOC_A_EST_BAL_LTV_LIMIT:.0%})"
        )
    if missing_macro_share > MOC_A_MISSING_MACRO_LIMIT:
        cat_a_triggers.append(
            f"missing_macro={missing_macro_share:.2%} ({missing_macro_rows:,}/{dev_rows_a:,} dev rows > {MOC_A_MISSING_MACRO_LIMIT:.0%})"
        )
    if restated_app_share > MOC_A_RESTATED_APP_LIMIT:
        cat_a_triggers.append(
            f"restated_kept_app_fields<={restated_app_share:.4%} ({restated_app_events:,} loan-field events / {full_pop_loans:,} loans)"
        )
    moc_a = MOC_CAT_A_RATE if cat_a_triggers else 0.0
    moc_a_note = (
        f"Project convention (CRE36.67 Category A): +{MOC_CAT_A_RATE:.0%} relative when est-bal/missing-LTV > 1%, "
        f"missing-macro > 1%, or kept-app restatements > 0% (no correction dates); "
        f"observed dev est_bal={est_bal_rows:,}, missing_ltv={missing_ltv_rows:,}, "
        f"missing_macro={missing_macro_rows:,} (fallback={fallback_rows:,}); triggered by: "
        + ("; ".join(cat_a_triggers) if cat_a_triggers else "none")
    )

    # Category B: project methodological pooling add-on across underwriting eras
    # Keep +5% relative rule for fitting one scorecard and calibration across 2000-2020 eras
    moc_b = MOC_CAT_B_RATE
    moc_b_note = (
        "Project convention (CRE36.67 Category B): +5% relative add-on for single pooled scorecard and calibration "
        "across 2000-2020 underwriting eras spanning pre-crisis, 2008 crisis, post-2008 tightening, and 2020 COVID relief"
    )

    # Category C: one-sided 95% t-interval over yearly development train mature December default rates
    # Reflect economic cycle and within-year loan dependence directly around the Step 2.4 equal-year LRA target
    yr_df = con.execute(
        f"""
        SELECT YEAR(p.snapshot_month)::INTEGER AS year,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE p.outcome = 'default')::BIGINT AS defaults
        FROM pd_estimates p
        WHERE p.in_model_sample
          AND p.split = 'train'
          AND MONTH(p.snapshot_month) = 12
          AND p.snapshot_month <= DATE '{dev_iso}'
          AND {mature_sql}
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    yr_rates = (yr_df["defaults"].to_numpy(dtype=float) / yr_df["rows"].to_numpy(dtype=float)).tolist()
    t_info = t_interval_upper_diff(yr_rates, confidence=MOC_CONF)
    years_used = int(t_info["years"])
    rows_used = int(yr_df["rows"].sum()) if not yr_df.empty else 0
    obs_defaults = int(yr_df["defaults"].sum()) if not yr_df.empty else 0
    lra = float(t_info["lra"])
    moc_c = float(t_info["margin"])
    moc_c_note = (
        f"Project convention (CRE36.67 Category C): one-sided 95% t-interval upper bound ({t_info['upper']:.6%}) "
        f"minus equal-year development train LRA ({lra:.6%}) across {years_used} mature Decembers "
        f"(<= {dev_cut:%Y-%m}; sd={t_info['sd']:.4%}, se={t_info['se']:.4%}, t_0.95={t_info['t_crit']:.4f}, "
        f"{obs_defaults:,} defaults / {rows_used:,} rows; captures year-to-year cycle and within-year loan dependence)"
    )

    moc_df = pd.DataFrame(
        [
            {
                "category": "A",
                "component": "data_deficiencies",
                "add_on_type": "relative",
                "value": moc_a,
                "years_used": years_used,
                "rows_used": dev_rows_a,
                "rationale": moc_a_note,
            },
            {
                "category": "B",
                "component": "methodological_pooling",
                "add_on_type": "relative",
                "value": moc_b,
                "years_used": years_used,
                "rows_used": dev_rows_a,
                "rationale": moc_b_note,
            },
            {
                "category": "C",
                "component": "general_estimation_error",
                "add_on_type": "additive",
                "value": moc_c,
                "years_used": years_used,
                "rows_used": rows_used,
                "rationale": moc_c_note,
            },
        ]
    )
    params = {
        "lra": lra,
        "years_used": years_used,
        "rows_used": rows_used,
        "obs_defaults": obs_defaults,
        "yr_sd": t_info["sd"],
        "yr_se": t_info["se"],
        "t_crit": t_info["t_crit"],
        "t_upper_95": t_info["upper"],
        "moc_a": moc_a,
        "moc_b": moc_b,
        "moc_c": moc_c,
        "pd_floor": pd_floor,
        "dev_rows_a": dev_rows_a,
        "est_bal_rows": est_bal_rows,
        "missing_ltv_rows": missing_ltv_rows,
        "est_bal_or_missing_ltv_rows": est_bal_or_missing_ltv_rows,
        "est_bal_ltv_share": est_bal_ltv_share,
        "missing_macro_rows": missing_macro_rows,
        "missing_macro_share": missing_macro_share,
        "restated_app_events": restated_app_events,
        "full_pop_loans": full_pop_loans,
        "restated_app_share": restated_app_share,
        "mature_cut": mature_cut,
    }
    result_rows = [
        {
            "area": "margin_of_conservatism",
            "test": "moc_category_a_data",
            "scope": "development_mature",
            "value": moc_a,
            "threshold": "0.00 or +0.05 relative (explicit PD flags)",
            "traffic_light": "amber" if moc_a > 0 else "green",
            "note": moc_a_note,
            "rows": dev_rows_a,
            "defaults": None,
            "ci_lower": None,
            "ci_upper": None,
        },
        {
            "area": "margin_of_conservatism",
            "test": "moc_category_b_method",
            "scope": "development_mature",
            "value": moc_b,
            "threshold": "+0.05 relative (era pooling)",
            "traffic_light": "amber",
            "note": moc_b_note,
            "rows": dev_rows_a,
            "defaults": None,
            "ci_lower": None,
            "ci_upper": None,
        },
        {
            "area": "margin_of_conservatism",
            "test": "moc_category_c_estimation_error",
            "scope": "development_train_lra",
            "value": moc_c,
            "threshold": "one-sided 95% yearly t-interval minus LRA",
            "traffic_light": "green" if years_used >= 5 else "amber",
            "note": moc_c_note,
            "rows": rows_used,
            "defaults": obs_defaults,
            "ci_lower": lra,
            "ci_upper": t_info["upper"],
        },
    ]
    return moc_df, params, result_rows


def compute_discrimination(
    con: duckdb.DuckDBPyConnection,
    mature_cut: date,
) -> tuple[list[dict], list[dict], dict]:
    # Evaluate mature-window AUC, Gini with loan-clustered 95% CI, KS, and train-to-OOT drops
    # Cover train, test, out_of_time, and loan-disjoint out_of_time plus yearly OOT sensitivity
    mature_sql = pd_common.mature_window_sql("snapshot_month")
    disjoint_pred = "loan_id NOT IN (SELECT DISTINCT loan_id FROM model_sample_pd WHERE split = 'train')"

    # Count non-judged rows explicitly so report and summaries disclose incomplete 2025 and non-sample slices
    cov_row = con.execute(
        f"""
        SELECT COUNT(*) FILTER (WHERE in_model_sample AND NOT ({mature_sql}))::BIGINT AS partial_sample_rows,
               COUNT(*) FILTER (WHERE NOT in_model_sample)::BIGINT AS non_sample_rows,
               COUNT(*) FILTER (WHERE NOT ({mature_sql}))::BIGINT AS incomplete_window_rows
        FROM pd_estimates
        """
    ).fetchone()
    coverage = {
        "mature_cut": mature_cut,
        "partial_sample_rows": int(cov_row[0]),
        "non_sample_rows": int(cov_row[1]),
        "incomplete_window_rows": int(cov_row[2]),
    }

    model_specs = [
        ("application_score", "application_scores", "application_score", "application_score", False, "TRUE", "months_on_book <= 24 (mature)"),
        ("application_score_all_book", "pd_estimates", "application_score", "application_score", False, "in_model_sample", "all performing model_sample_pd (mature)"),
        ("behavioural_score", "pd_estimates", "behavioural_score", "behavioural_score", False, "in_model_sample", "all performing model_sample_pd (mature)"),
        ("pit_pd", "pd_estimates", "-pit_pd", "pit_pd", True, "in_model_sample", "all performing model_sample_pd (mature)"),
        ("ttc_pd", "pd_estimates", "-ttc_pd", "ttc_pd", True, "in_model_sample", "all performing model_sample_pd (mature)"),
    ]
    split_specs = [
        ("train", "split = 'train'"),
        ("test", "split = 'test'"),
        ("out_of_time", "split = 'out_of_time'"),
        ("out_of_time_disjoint", f"split = 'out_of_time' AND {disjoint_pred}"),
    ]

    summary_rows = []
    result_rows = []
    for model_name, tbl, score_expr, pos_col, negate_ci, base_where, domain_note in model_specs:
        split_metrics = {}
        for split_label, split_pred in split_specs:
            where_sql = f"({base_where}) AND ({split_pred}) AND ({mature_sql}) AND outcome IN ('default', 'no_default')"
            m = auc_delong_ks_from_grouped_sql(
                con,
                f"""
                SELECT {score_expr} AS score,
                       COUNT(*) FILTER (WHERE outcome = 'default') AS defaults,
                       COUNT(*) FILTER (WHERE outcome <> 'default') AS goods
                FROM {tbl}
                WHERE {where_sql}
                GROUP BY 1
                """,
            )
            ci_lo, ci_hi = pd_common.loan_bootstrap_gini_ci(
                con,
                tbl,
                pos_col,
                split=None,
                where_extra=where_sql,
                n_boot=pd_common.BOOT_DRAWS,
                seed=pd_common.BOOT_SEED,
                constant_score_per_loan=(model_name == "application_score"),
            )
            if negate_ci and math.isfinite(ci_lo) and math.isfinite(ci_hi):
                ci_lo, ci_hi = -ci_hi, -ci_lo
            m["gini_ci_lower"] = float(ci_lo)
            m["gini_ci_upper"] = float(ci_hi)
            m["auc_ci_lower"] = (float(ci_lo) + 1.0) / 2.0
            m["auc_ci_upper"] = (float(ci_hi) + 1.0) / 2.0
            m["model"] = model_name
            m["table"] = tbl
            m["score_expr"] = score_expr
            m["pos_col"] = pos_col
            m["where_sql"] = where_sql
            m["split"] = split_label
            m["domain_note"] = domain_note
            split_metrics[split_label] = m
            summary_rows.append(m)

            light = traffic_light_gini(m["gini"])
            ci_note = (
                f"{domain_note}; 95% loan-clustered Gini CI [{m['gini_ci_lower']:.4f}, {m['gini_ci_upper']:.4f}]; "
                f"unclustered DeLong SE={m['se_delong']:.5f}, Hanley-McNeil SE={m['se_hm']:.5f}; "
                f"rows={m['rows']:,}, defaults={m['defaults']:,}"
            )
            result_rows.append(
                {
                    "area": "discrimination",
                    "test": f"{model_name}_auc",
                    "scope": split_label,
                    "value": m["auc"],
                    "threshold": ">= 0.75 (Gini >= 0.50)",
                    "traffic_light": light,
                    "note": ci_note,
                    "rows": m["rows"],
                    "defaults": m["defaults"],
                    "ci_lower": m["auc_ci_lower"],
                    "ci_upper": m["auc_ci_upper"],
                }
            )
            result_rows.append(
                {
                    "area": "discrimination",
                    "test": f"{model_name}_gini",
                    "scope": split_label,
                    "value": m["gini"],
                    "threshold": "green >= 0.50, amber 0.30-0.50, red < 0.30",
                    "traffic_light": light,
                    "note": ci_note,
                    "rows": m["rows"],
                    "defaults": m["defaults"],
                    "ci_lower": m["gini_ci_lower"],
                    "ci_upper": m["gini_ci_upper"],
                }
            )
            result_rows.append(
                {
                    "area": "discrimination",
                    "test": f"{model_name}_ks",
                    "scope": split_label,
                    "value": m["ks"],
                    "threshold": "diagnostic",
                    "traffic_light": light,
                    "note": f"{domain_note}; rows={m['rows']:,}, defaults={m['defaults']:,}",
                    "rows": m["rows"],
                    "defaults": m["defaults"],
                    "ci_lower": None,
                    "ci_upper": None,
                }
            )

        for oot_key, drop_test, drop_scope in (
            ("out_of_time", f"{model_name}_gini_drop_train_to_oot", "train_vs_out_of_time"),
            ("out_of_time_disjoint", f"{model_name}_gini_drop_train_to_oot_disjoint", "train_vs_out_of_time_disjoint"),
        ):
            drop_pp = (split_metrics["train"]["gini"] - split_metrics[oot_key]["gini"]) * 100.0
            drop_light = traffic_light_drop(drop_pp)
            result_rows.append(
                {
                    "area": "discrimination",
                    "test": drop_test,
                    "scope": drop_scope,
                    "value": drop_pp,
                    "threshold": "green < 5pp, amber 5-10pp, red > 10pp",
                    "traffic_light": drop_light,
                    "note": (
                        f"{domain_note}; train={split_metrics['train']['gini']:.4f}, "
                        f"{oot_key}={split_metrics[oot_key]['gini']:.4f}, drop={drop_pp:.2f}pp"
                    ),
                    "rows": split_metrics[oot_key]["rows"],
                    "defaults": split_metrics[oot_key]["defaults"],
                    "ci_lower": None,
                    "ci_upper": None,
                }
            )

    # Calendar-period sensitivity: mature out-of-time Gini by snapshot year for PIT PD and behavioural score
    # Check whether rank ordering remains stable across individual post-2020 years
    oot_years = [
        int(r[0])
        for r in con.execute(
            f"""
            SELECT DISTINCT YEAR(snapshot_month)::INTEGER AS yr
            FROM pd_estimates
            WHERE in_model_sample
              AND split = 'out_of_time'
              AND {mature_sql}
              AND outcome IN ('default', 'no_default')
            ORDER BY 1
            """
        ).fetchall()
    ]
    for yr in oot_years:
        for m_name, s_expr in (("pit_pd", "-pit_pd"), ("behavioural_score", "behavioural_score")):
            ym = auc_delong_ks_from_grouped_sql(
                con,
                f"""
                SELECT {s_expr} AS score,
                       COUNT(*) FILTER (WHERE outcome = 'default') AS defaults,
                       COUNT(*) FILTER (WHERE outcome <> 'default') AS goods
                FROM pd_estimates
                WHERE in_model_sample
                  AND split = 'out_of_time'
                  AND YEAR(snapshot_month) = {yr}
                  AND {mature_sql}
                  AND outcome IN ('default', 'no_default')
                GROUP BY 1
                """,
            )
            if ym["rows"] > 0 and ym["defaults"] > 0 and ym["goods"] > 0:
                result_rows.append(
                    {
                        "area": "discrimination_calendar",
                        "test": f"{m_name}_oot_year_{yr}_gini",
                        "scope": f"out_of_time_{yr}",
                        "value": ym["gini"],
                        "threshold": "green >= 0.50, amber 0.30-0.50, red < 0.30",
                        "traffic_light": traffic_light_gini(ym["gini"]),
                        "note": f"Mature OOT {yr}; AUC={ym['auc']:.4f}, KS={ym['ks']:.4f}, rows={ym['rows']:,}, defaults={ym['defaults']:,}",
                        "rows": ym["rows"],
                        "defaults": ym["defaults"],
                        "ci_lower": None,
                        "ci_upper": None,
                    }
                )

    return summary_rows, result_rows, coverage


def compute_calibration_and_backtest(
    con: duckdb.DuckDBPyConnection,
    dev_cut: date,
    moc_params: dict,
) -> tuple[pd.DataFrame, dict, list[dict]]:
    # Stage mature December grade-x-year counts once, then derive pool PD and capital PD back-tests
    # Back-test both published capital_pd and pre-margin grade_pd across all mature Decembers and OOT Decembers
    mature_sql = pd_common.mature_window_sql("r.snapshot_month")
    dev_iso = dev_cut.isoformat()
    moc_a = moc_params["moc_a"]
    moc_b = moc_params["moc_b"]
    moc_c = moc_params["moc_c"]
    pd_floor = moc_params["pd_floor"]

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE tmp_dec_backtest_cells AS
        SELECT YEAR(r.snapshot_month)::INTEGER AS year,
               CASE WHEN r.snapshot_month <= DATE '{dev_iso}' THEN 'development' ELSE 'out_of_time' END AS split_period,
               r.grade,
               m.grade_order::INTEGER AS grade_order,
               m.grade_pd::DOUBLE AS grade_pd,
               LEAST(1.0, GREATEST({pd_floor!r}, m.grade_pd::DOUBLE * (1.0 + {moc_a!r} + {moc_b!r}) + {moc_c!r}))::DOUBLE AS capital_pd,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE p.outcome = 'default')::BIGINT AS defaults
        FROM rating_grades r
        JOIN pd_estimates p
          ON p.snapshot_month = r.snapshot_month
         AND p.loan_id = r.loan_id
        JOIN master_rating_scale m
          ON m.grade = r.grade
        WHERE MONTH(r.snapshot_month) = 12
          AND {mature_sql}
          AND r.grade <> 'D'
          AND p.outcome IN ('default', 'no_default')
        GROUP BY 1, 2, 3, 4, 5, 6
        ORDER BY 1, 4
        """
    )
    cells_df = con.execute("SELECT * FROM tmp_dec_backtest_cells ORDER BY year, grade_order").df()

    # Build grade_backtest with both pre-margin pool PD and published capital PD metrics per cell
    bt_rows = []
    for row in cells_df.itertuples():
        n_rows = int(row.rows)
        n_defs = int(row.defaults)
        gpd = float(row.grade_pd)
        cpd = float(row.capital_pd)
        pb_pool, pj_pool = binomial_and_jeffreys_p(n_defs, n_rows, gpd)
        pb_cap, pj_cap = binomial_and_jeffreys_p(n_defs, n_rows, cpd)
        bt_rows.append(
            {
                "year": int(row.year),
                "split_period": str(row.split_period),
                "grade": str(row.grade),
                "grade_order": int(row.grade_order),
                "rows": n_rows,
                "defaults": n_defs,
                "observed_rate": n_defs / n_rows if n_rows > 0 else 0.0,
                "grade_pd": gpd,
                "expected_defaults_pool": n_rows * gpd,
                "binomial_p_pool": pb_pool,
                "jeffreys_lower_tail_p_pool": pj_pool,
                "light_pool": traffic_light_p(min(pb_pool, pj_pool)),
                "capital_pd": cpd,
                "expected_defaults_capital": n_rows * cpd,
                "binomial_p_capital": pb_cap,
                "jeffreys_lower_tail_p_capital": pj_cap,
                "light_capital": traffic_light_p(min(pb_cap, pj_cap)),
            }
        )
    bt_df = pd.DataFrame(bt_rows)

    result_rows: list[dict] = []
    summaries: dict = {}

    def _run_grade_and_year_tests(sub_df: pd.DataFrame, scope_prefix: str, pd_kind: str, pd_col: str) -> dict:
        # Summarize grade-level, year-level (Poisson-binomial), and cell-level traffic lights for one PD basis
        # Return summary counts and append structured calibration rows to result_rows
        grade_recs = []
        grp_g = (
            sub_df.groupby(["grade_order", "grade", pd_col], as_index=False)[["rows", "defaults"]]
            .sum()
            .sort_values("grade_order")
        )
        for r in grp_g.itertuples():
            n_r, n_d, pd_v = int(r.rows), int(r.defaults), float(getattr(r, pd_col))
            pb, pj = binomial_and_jeffreys_p(n_d, n_r, pd_v)
            lt = traffic_light_p(min(pb, pj))
            grade_recs.append(
                {
                    "grade": str(r.grade),
                    "grade_order": int(r.grade_order),
                    "rows": n_r,
                    "defaults": n_d,
                    "observed_rate": n_d / n_r if n_r > 0 else 0.0,
                    "pd_val": pd_v,
                    "expected_defaults": n_r * pd_v,
                    "binomial_p": pb,
                    "jeffreys_lower_tail_p": pj,
                    "light": lt,
                }
            )
            result_rows.append(
                {
                    "area": "calibration",
                    "test": f"{scope_prefix}_{pd_kind}_grade_{r.grade}",
                    "scope": f"{scope_prefix}_{pd_kind}",
                    "value": min(pb, pj),
                    "threshold": "green p >= 0.05, amber 0.01-0.05, red < 0.01",
                    "traffic_light": lt,
                    "note": (
                        f"rows={n_r:,}, defaults={n_d:,}, exp={n_r * pd_v:.2f}, obs={n_d / n_r:.4%}, "
                        f"{pd_col}={pd_v:.4%}, binom_p={pb:.4f}, jeffreys_lower_tail_p={pj:.4f}"
                    ),
                    "rows": n_r,
                    "defaults": n_d,
                    "ci_lower": pb,
                    "ci_upper": pj,
                }
            )

        g_red = sum(1 for r in grade_recs if r["light"] == "red")
        g_amb = sum(1 for r in grade_recs if r["light"] == "amber")
        g_grn = sum(1 for r in grade_recs if r["light"] == "green")
        result_rows.append(
            {
                "area": "calibration",
                "test": f"{scope_prefix}_{pd_kind}_red_grades",
                "scope": f"{scope_prefix}_{pd_kind}",
                "value": float(g_red),
                "threshold": "0 red grades",
                "traffic_light": "green" if g_red == 0 else ("amber" if g_red <= 2 else "red"),
                "note": f"green={g_grn}, amber={g_amb}, red={g_red} across {len(grade_recs)} grades ({pd_col})",
                "rows": int(sub_df["rows"].sum()),
                "defaults": int(sub_df["defaults"].sum()),
                "ci_lower": None,
                "ci_upper": None,
            }
        )

        # Annual tests using heterogeneous grade PDs (exact Poisson-binomial CF / Volkova RNA)
        year_recs = []
        for yr, ysub in sub_df.groupby("year", sort=True):
            cnts = ysub["rows"].to_numpy(dtype=np.int64)
            pds = ysub[pd_col].to_numpy(dtype=float)
            n_r = int(cnts.sum())
            n_d = int(ysub["defaults"].sum())
            exp_d = float(np.sum(cnts * pds))
            p_eff = exp_d / float(n_r) if n_r > 0 else 0.0
            pb_het, pb_method = poisson_binomial_group_sf(cnts, pds, n_d)
            pj_eff = float(stats.beta.cdf(p_eff, n_d + 0.5, n_r - n_d + 0.5)) if n_r > 0 else 1.0
            lt = traffic_light_p(min(pb_het, pj_eff))
            year_recs.append(
                {
                    "year": int(yr),
                    "rows": n_r,
                    "defaults": n_d,
                    "observed_rate": n_d / n_r if n_r > 0 else 0.0,
                    "mean_pd": p_eff,
                    "expected_defaults": exp_d,
                    "poisson_binomial_p": pb_het,
                    "poisson_binomial_method": pb_method,
                    "jeffreys_lower_tail_p": pj_eff,
                    "light": lt,
                }
            )
            result_rows.append(
                {
                    "area": "calibration",
                    "test": f"{scope_prefix}_{pd_kind}_year_{int(yr)}",
                    "scope": f"{scope_prefix}_{pd_kind}",
                    "value": min(pb_het, pj_eff),
                    "threshold": "green p >= 0.05, amber 0.01-0.05, red < 0.01",
                    "traffic_light": lt,
                    "note": (
                        f"rows={n_r:,}, defaults={n_d:,}, exp={exp_d:.2f}, obs={n_d / n_r:.4%}, "
                        f"mean_{pd_col}={p_eff:.4%}, {pb_method}_p={pb_het:.4f}, jeffreys_lower_tail_p={pj_eff:.4f}"
                    ),
                    "rows": n_r,
                    "defaults": n_d,
                    "ci_lower": pb_het,
                    "ci_upper": pj_eff,
                }
            )

        y_red = sum(1 for r in year_recs if r["light"] == "red")
        y_amb = sum(1 for r in year_recs if r["light"] == "amber")
        y_grn = sum(1 for r in year_recs if r["light"] == "green")
        result_rows.append(
            {
                "area": "calibration",
                "test": f"{scope_prefix}_{pd_kind}_red_years",
                "scope": f"{scope_prefix}_{pd_kind}",
                "value": float(y_red),
                "threshold": "0 red years",
                "traffic_light": "green" if y_red == 0 else ("amber" if y_red <= 2 else "red"),
                "note": f"green={y_grn}, amber={y_amb}, red={y_red} across {len(year_recs)} mature December years ({pd_col}; heterogeneous Poisson-binomial benchmark)",
                "rows": int(sub_df["rows"].sum()),
                "defaults": int(sub_df["defaults"].sum()),
                "ci_lower": None,
                "ci_upper": None,
            }
        )

        light_col = "light_capital" if pd_col == "capital_pd" else "light_pool"
        cell_tot = len(sub_df)
        cell_grn = int((sub_df[light_col] == "green").sum())
        cell_amb = int((sub_df[light_col] == "amber").sum())
        cell_red = int((sub_df[light_col] == "red").sum())
        cell_light = "green" if cell_red == 0 else ("amber" if cell_red / max(cell_tot, 1) <= 0.05 else "red")
        result_rows.append(
            {
                "area": "backtest",
                "test": f"{scope_prefix}_{pd_kind}_cell_red_count",
                "scope": f"{scope_prefix}_{pd_kind}",
                "value": float(cell_red),
                "threshold": "green 0 red, amber <= 5% red cells, red > 5%",
                "traffic_light": cell_light,
                "note": (
                    f"total_cells={cell_tot:,}, green={cell_grn:,} ({cell_grn / max(cell_tot, 1):.1%}), "
                    f"amber={cell_amb:,} ({cell_amb / max(cell_tot, 1):.1%}), red={cell_red:,} ({cell_red / max(cell_tot, 1):.1%})"
                ),
                "rows": int(sub_df["rows"].sum()),
                "defaults": int(sub_df["defaults"].sum()),
                "ci_lower": None,
                "ci_upper": None,
            }
        )

        return {
            "grades": grade_recs,
            "years": year_recs,
            "g_red": g_red,
            "g_amb": g_amb,
            "g_grn": g_grn,
            "y_red": y_red,
            "y_amb": y_amb,
            "y_grn": y_grn,
            "cell_tot": cell_tot,
            "cell_grn": cell_grn,
            "cell_amb": cell_amb,
            "cell_red": cell_red,
            "total_rows": int(sub_df["rows"].sum()),
            "total_defaults": int(sub_df["defaults"].sum()),
            "expected_defaults": float((sub_df["rows"] * sub_df[pd_col]).sum()),
        }

    oot_bt = bt_df[bt_df["split_period"] == "out_of_time"].copy()
    summaries["oot_capital"] = _run_grade_and_year_tests(oot_bt, "oot", "capital_pd", "capital_pd")
    summaries["oot_pool"] = _run_grade_and_year_tests(oot_bt, "oot", "pool_pd", "grade_pd")
    summaries["all_capital"] = _run_grade_and_year_tests(bt_df, "all_mature", "capital_pd", "capital_pd")
    summaries["all_pool"] = _run_grade_and_year_tests(bt_df, "all_mature", "pool_pd", "grade_pd")
    return bt_df, summaries, result_rows


def compute_stability(con: duckdb.DuckDBPyConnection, cut_date: date) -> tuple[list[dict], dict]:
    # Compute PSI of 20-point behavioural score bands and performing grade distributions
    # Compare train against out_of_time and against the latest snapshot month in pd_estimates
    cut_iso = cut_date.isoformat()
    latest_month = con.execute(
        f"SELECT MAX(snapshot_month) FROM pd_estimates WHERE snapshot_month <= DATE '{cut_iso}'"
    ).fetchone()[0]

    score_rows = con.execute(
        f"""
        WITH b AS (
            SELECT (FLOOR(behavioural_score / {SCORE_BAND_WIDTH}.0)::INTEGER * {SCORE_BAND_WIDTH}) AS band,
                   COUNT(*) FILTER (WHERE in_model_sample AND split = 'train')::BIGINT AS n_train,
                   COUNT(*) FILTER (WHERE in_model_sample AND split = 'out_of_time')::BIGINT AS n_oot,
                   COUNT(*) FILTER (WHERE snapshot_month = DATE '{latest_month.isoformat()}')::BIGINT AS n_latest
            FROM pd_estimates
            WHERE snapshot_month <= DATE '{cut_iso}'
            GROUP BY 1
        )
        SELECT band, n_train, n_oot, n_latest
        FROM b
        ORDER BY 1
        """
    ).fetchall()

    grade_rows = con.execute(
        f"""
        SELECT m.grade_order,
               m.grade,
               COUNT(*) FILTER (WHERE p.in_model_sample AND p.split = 'train')::BIGINT AS n_train,
               COUNT(*) FILTER (WHERE p.in_model_sample AND p.split = 'out_of_time')::BIGINT AS n_oot,
               COUNT(*) FILTER (WHERE p.snapshot_month = DATE '{latest_month.isoformat()}')::BIGINT AS n_latest
        FROM master_rating_scale m
        LEFT JOIN rating_grades r
          ON r.grade = m.grade
         AND r.snapshot_month <= DATE '{cut_iso}'
        LEFT JOIN pd_estimates p
          ON p.snapshot_month = r.snapshot_month
         AND p.loan_id = r.loan_id
         AND p.snapshot_month <= DATE '{cut_iso}'
        WHERE m.grade <> 'D'
        GROUP BY 1, 2
        ORDER BY 1
        """
    ).fetchall()

    psi_score_oot = pd_common.compute_psi([r[1] for r in score_rows], [r[2] for r in score_rows])
    psi_score_lat = pd_common.compute_psi([r[1] for r in score_rows], [r[3] for r in score_rows])
    psi_grade_oot = pd_common.compute_psi([r[2] for r in grade_rows], [r[3] for r in grade_rows])
    psi_grade_lat = pd_common.compute_psi([r[2] for r in grade_rows], [r[4] for r in grade_rows])

    specs = [
        ("behavioural_score_psi", "train_vs_out_of_time", psi_score_oot, sum(r[2] for r in score_rows), "20-point behavioural score bands"),
        ("behavioural_score_psi", "train_vs_latest_snapshot", psi_score_lat, sum(r[3] for r in score_rows), f"20-point behavioural score bands vs {latest_month:%Y-%m}"),
        ("grade_distribution_psi", "train_vs_out_of_time", psi_grade_oot, sum(r[3] for r in grade_rows), "performing grades 1-15"),
        ("grade_distribution_psi", "train_vs_latest_snapshot", psi_grade_lat, sum(r[4] for r in grade_rows), f"performing grades 1-15 vs {latest_month:%Y-%m}"),
    ]
    result_rows = []
    for test_name, scope, val, n_act, note in specs:
        result_rows.append(
            {
                "area": "stability",
                "test": test_name,
                "scope": scope,
                "value": val,
                "threshold": "green < 0.10, amber 0.10-0.25, red > 0.25",
                "traffic_light": traffic_light_psi(val),
                "note": note,
                "rows": int(n_act),
                "defaults": None,
                "ci_lower": None,
                "ci_upper": None,
            }
        )
    raw = {
        "latest_month": latest_month,
        "psi_score_oot": psi_score_oot,
        "psi_score_lat": psi_score_lat,
        "psi_grade_oot": psi_grade_oot,
        "psi_grade_lat": psi_grade_lat,
    }
    return result_rows, raw


def build_pd_final(
    con: duckdb.DuckDBPyConnection,
    moc_params: dict,
    cut_date: date,
) -> dict:
    # Materialize pd_final with PIT PD, intermediate TTC PD, grade, grade pool PD, margin, and capital PD
    # Apply MoC to grade_pd from master_rating_scale and clamp capital_pd cleanly to [pd_floor, 1.0]
    cut_iso = cut_date.isoformat()
    moc_a = moc_params["moc_a"]
    moc_b = moc_params["moc_b"]
    moc_c = moc_params["moc_c"]
    pd_floor = moc_params["pd_floor"]

    con.execute(
        f"""
        CREATE OR REPLACE TABLE pd_final AS
        WITH cap AS (
            SELECT p.snapshot_month,
                   p.loan_id,
                   p.in_model_sample,
                   p.split,
                   p.outcome,
                   p.application_score,
                   p.behavioural_score,
                   p.pit_pd,
                   p.ttc_pd,
                   r.grade,
                   m.grade_pd::DOUBLE AS grade_pd,
                   LEAST(
                       1.0,
                       GREATEST(
                           {pd_floor!r},
                           m.grade_pd::DOUBLE * (1.0 + {moc_a!r} + {moc_b!r}) + {moc_c!r}
                       )
                   )::DOUBLE AS capital_pd
            FROM pd_estimates p
            JOIN rating_grades r
              ON r.snapshot_month = p.snapshot_month
             AND r.loan_id = p.loan_id
            JOIN master_rating_scale m
              ON m.grade = r.grade
            WHERE r.grade <> 'D'
              AND p.snapshot_month <= DATE '{cut_iso}'
        )
        SELECT snapshot_month,
               loan_id,
               in_model_sample,
               split,
               outcome,
               application_score,
               behavioural_score,
               pit_pd,
               ttc_pd,
               grade,
               grade_pd,
               (capital_pd - grade_pd)::DOUBLE AS margin,
               capital_pd
        FROM cap
        """
    )
    row = con.execute(
        f"""
        SELECT COUNT(*)::BIGINT,
               AVG(pit_pd)::DOUBLE,
               AVG(ttc_pd)::DOUBLE,
               AVG(grade_pd)::DOUBLE,
               AVG(margin)::DOUBLE,
               AVG(capital_pd)::DOUBLE,
               MIN(capital_pd)::DOUBLE,
               MAX(capital_pd)::DOUBLE,
               AVG((capital_pd <= {pd_floor!r} + 1e-15)::INTEGER)::DOUBLE,
               AVG((capital_pd >= 1.0 - 1e-15)::INTEGER)::DOUBLE
        FROM pd_final
        """
    ).fetchone()
    return {
        "rows": int(row[0]),
        "mean_pit_pd": float(row[1]),
        "mean_ttc_pd": float(row[2]),
        "mean_grade_pd": float(row[3]),
        "mean_margin": float(row[4]),
        "mean_capital_pd": float(row[5]),
        "min_capital_pd": float(row[6]),
        "max_capital_pd": float(row[7]),
        "floored_share": float(row[8]),
        "capped_share": float(row[9]),
    }


def compute_low_default_estimates(
    con: duckdb.DuckDBPyConnection,
    moc_params: dict,
) -> tuple[pd.DataFrame, list[dict]]:
    # Estimate 90% Pluto-Tasche upper PD bounds as a one-period independent benchmark for <20-default grades
    # Accumulate mature December exposure and defaults from each low-default grade k through grade 15
    moc_a = moc_params["moc_a"]
    moc_b = moc_params["moc_b"]
    moc_c = moc_params["moc_c"]
    pd_floor = moc_params["pd_floor"]
    gs_df = con.execute(
        """
        SELECT grade,
               grade_order,
               december_rows_with_outcome::BIGINT AS rows,
               defaults::BIGINT AS defaults,
               observed_default_rate::DOUBLE AS observed_rate,
               grade_pd::DOUBLE AS grade_pd
        FROM grade_summary
        WHERE grade <> 'D'
        ORDER BY grade_order
        """
    ).df()
    ld_rows = []
    for idx in range(len(gs_df)):
        row = gs_df.iloc[idx]
        if int(row["defaults"]) < LOW_DEFAULT_THRESHOLD:
            cum_rows = int(gs_df.iloc[idx:]["rows"].sum())
            cum_defs = int(gs_df.iloc[idx:]["defaults"].sum())
            ub90 = pluto_tasche_upper_bound(cum_defs, cum_rows, confidence=PLUTO_TASCHE_CONF)
            gpd = float(row["grade_pd"])
            cpd = apply_moc_formula(gpd, moc_a, moc_b, moc_c, pd_floor)
            ld_rows.append(
                {
                    "grade": str(row["grade"]),
                    "grade_order": int(row["grade_order"]),
                    "rows": int(row["rows"]),
                    "defaults": int(row["defaults"]),
                    "observed_rate": float(row["observed_rate"]) if row["rows"] > 0 else 0.0,
                    "grade_pd": gpd,
                    "capital_pd": cpd,
                    "cumulative_rows": cum_rows,
                    "cumulative_defaults": cum_defs,
                    "pluto_tasche_90_ub": ub90,
                }
            )
    if ld_rows:
        ld_df = pd.DataFrame(ld_rows)
        note = (
            f"{len(ld_df)} grade(s) have < {LOW_DEFAULT_THRESHOLD} defaults pooled across mature Decembers "
            f"(grades {', '.join(ld_df['grade'].tolist())}); independent one-period Pluto-Tasche 90% upper bounds "
            f"(sensitivity benchmark ignoring repeat-loan/cycle dependence) range "
            f"{ld_df['pluto_tasche_90_ub'].min():.2%}-{ld_df['pluto_tasche_90_ub'].max():.2%}"
        )
        light = "amber"
    else:
        ld_df = pd.DataFrame(
            columns=[
                "grade",
                "grade_order",
                "rows",
                "defaults",
                "observed_rate",
                "grade_pd",
                "capital_pd",
                "cumulative_rows",
                "cumulative_defaults",
                "pluto_tasche_90_ub",
            ]
        )
        note = f"All 15 performing grades have >= {LOW_DEFAULT_THRESHOLD} defaults pooled"
        light = "green"

    result_rows = [
        {
            "area": "low_default",
            "test": "low_default_grades_count",
            "scope": "december_pooled",
            "value": float(len(ld_df)),
            "threshold": f"grades with < {LOW_DEFAULT_THRESHOLD} defaults pooled",
            "traffic_light": light,
            "note": note,
            "rows": int(gs_df["rows"].sum()),
            "defaults": int(gs_df["defaults"].sum()),
            "ci_lower": float(ld_df["pluto_tasche_90_ub"].min()) if not ld_df.empty else None,
            "ci_upper": float(ld_df["pluto_tasche_90_ub"].max()) if not ld_df.empty else None,
        }
    ]
    return ld_df, result_rows


def compute_model_verdict(
    con: duckdb.DuckDBPyConnection,
    disc_rows: list[dict],
    bt_summaries: dict,
    stab_raw: dict,
    moc_params: dict,
) -> pd.DataFrame:
    # Compute structured model approval criteria and overall verdict separate from script execution status
    # Evaluate OOT mature discrimination, OOT capital back-test, OOT PIT calibration, stability, and governance
    def _disc(model_name: str, split: str) -> float:
        return float(next(r for r in disc_rows if r["model"] == model_name and r["split"] == split)["gini"])

    pit_oot = _disc("pit_pd", "out_of_time")
    pit_dis = _disc("pit_pd", "out_of_time_disjoint")
    ttc_oot = _disc("ttc_pd", "out_of_time")
    app_oot = _disc("application_score", "out_of_time")
    drops = {
        m: (_disc(m, "train") - _disc(m, "out_of_time")) * 100.0
        for m in ("application_score", "behavioural_score", "pit_pd", "ttc_pd")
    }
    max_drop_model = max(drops, key=drops.get)
    max_drop_pp = drops[max_drop_model]

    # Read Step 2.5 mature OOT PIT calibration shortfall directly from calibration_results
    pit_cal_rows = con.execute(
        """
        SELECT expected, observed, statistic
        FROM calibration_results
        WHERE test = 'calibration_in_the_large_pit'
          AND scope = 'out_of_time'
        """
    ).fetchall()
    pit_cal_row = pit_cal_rows[0] if pit_cal_rows else None
    pit_rel_gap_pct = abs(float(pit_cal_row[2])) * 100.0 if pit_cal_row and pit_cal_row[2] is not None else float("nan")
    pit_cal_light = (
        "green" if pit_rel_gap_pct <= PIT_REL_GREEN * 100.0
        else ("amber" if pit_rel_gap_pct <= PIT_REL_AMBER * 100.0 else "red")
    )

    oot_cap = bt_summaries["oot_capital"]
    oot_pool = bt_summaries["oot_pool"]
    all_cap = bt_summaries["all_capital"]
    oot_cap_cell_red_pct = (oot_cap["cell_red"] / max(oot_cap["cell_tot"], 1)) * 100.0
    max_psi_oot = max(stab_raw["psi_score_oot"], stab_raw["psi_grade_oot"])
    max_psi_lat = max(stab_raw["psi_score_lat"], stab_raw["psi_grade_lat"])

    def _light_to_verdict(lt: str) -> str:
        if lt == "green":
            return "approved"
        if lt == "amber":
            return "approved with conditions"
        return "not approved"

    criteria = [
        (
            "oot_pit_pd_gini",
            pit_oot,
            ">= 0.50 green, 0.30-0.50 amber, < 0.30 red",
            traffic_light_gini(pit_oot),
            True,
            f"Mature out-of-time PIT PD Gini (disjoint={pit_dis:.4f})",
        ),
        (
            "oot_ttc_pd_gini",
            ttc_oot,
            ">= 0.50 green, 0.30-0.50 amber, < 0.30 red",
            traffic_light_gini(ttc_oot),
            True,
            f"Mature out-of-time TTC PD / behavioural score Gini",
        ),
        (
            "oot_disjoint_pit_pd_gini",
            pit_dis,
            ">= 0.50 green, 0.30-0.50 amber, < 0.30 red",
            traffic_light_gini(pit_dis),
            True,
            "Mature loan-disjoint out-of-time PIT PD Gini (unseen loans only)",
        ),
        (
            "oot_application_score_gini",
            app_oot,
            ">= 0.50 green, 0.30-0.50 amber, < 0.30 red",
            traffic_light_gini(app_oot),
            False,
            "Mature out-of-time application score Gini (MOB <= 24)",
        ),
        (
            "max_train_to_oot_gini_drop_pp",
            max_drop_pp,
            "< 5pp green, 5-10pp amber, > 10pp red",
            traffic_light_drop(max_drop_pp),
            False,
            f"Largest mature drop in {max_drop_model} ({max_drop_pp:.2f}pp); monitor era drift",
        ),
        (
            "oot_capital_pd_red_grades",
            float(oot_cap["g_red"]),
            "0 green, 1-2 amber, >= 3 red",
            "green" if oot_cap["g_red"] == 0 else ("amber" if oot_cap["g_red"] <= 2 else "red"),
            True,
            f"OOT mature December grades red under capital_pd (pool before margin had {oot_pool['g_red']} red)",
        ),
        (
            "oot_capital_pd_red_cells_pct",
            oot_cap_cell_red_pct,
            "0% green, <= 5% amber, > 5% red",
            "green" if oot_cap["cell_red"] == 0 else ("amber" if oot_cap_cell_red_pct <= 5.0 else "red"),
            True,
            f"{oot_cap['cell_red']} of {oot_cap['cell_tot']} OOT grade x year cells red under capital_pd",
        ),
        (
            "oot_pit_calibration_abs_rel_gap_pct",
            pit_rel_gap_pct,
            "<= 10% green, 10-20% amber, > 20% red",
            pit_cal_light,
            True,
            f"Mature OOT PIT shortfall vs observed (mean={float(pit_cal_row[0]):.4%} vs obs={float(pit_cal_row[1]):.4%})"
            if pit_cal_row
            else "OOT PIT calibration missing",
        ),
        (
            "all_years_capital_pd_red_grades",
            float(all_cap["g_red"]),
            "0 green, 1-2 amber, >= 3 red",
            "green" if all_cap["g_red"] == 0 else ("amber" if all_cap["g_red"] <= 2 else "red"),
            False,
            f"All-mature-years (2000-2024) grades red under capital_pd ({all_cap['g_red']} red; {all_cap['cell_red']} red cells)",
        ),
        (
            "max_psi_oot",
            max_psi_oot,
            "< 0.10 green, 0.10-0.25 amber, > 0.25 red",
            traffic_light_psi(max_psi_oot),
            True,
            "Max PSI across behavioural score and grades (train vs out_of_time)",
        ),
        (
            "max_psi_latest_snapshot",
            max_psi_lat,
            "< 0.10 green, 0.10-0.25 amber, > 0.25 red",
            traffic_light_psi(max_psi_lat),
            False,
            "Max PSI across behavioural score and grades (train vs latest snapshot)",
        ),
        (
            "external_proxy_and_data_governance",
            moc_params["est_bal_ltv_share"] * 100.0,
            "CRE36.80-82 linkage + restatement/macro vintage evidence",
            "amber",
            False,
            f"Fannie Mae proxy book; {moc_params['est_bal_ltv_share']:.2%} dev rows lack verified reported LTV; "
            f"origination restatements lack correction dates; macro uses 1m lag proxy",
        ),
    ]

    rows = []
    core_reds = 0
    any_non_green = 0
    for crit, val, thresh, lt, is_core, note in criteria:
        if lt == "red" and is_core:
            core_reds += 1
        if lt != "green":
            any_non_green += 1
        rows.append(
            {
                "criterion": crit,
                "value": float(val),
                "threshold": thresh,
                "light": lt,
                "verdict": _light_to_verdict(lt),
                "note": note,
            }
        )

    if core_reds > 0:
        overall_light = "red"
        overall_verdict = "not approved"
        overall_note = f"{core_reds} core OOT gate(s) failed (red); remediate before production use"
    elif any_non_green > 0:
        overall_light = "amber"
        overall_verdict = "approved with conditions"
        overall_note = (
            f"All core OOT discrimination, capital back-test, and OOT PSI gates pass, with {any_non_green} "
            f"amber/red monitoring conditions (OOT PIT shortfall, Gini drop, latest PSI, CRE36.80-82 proxy linkage)"
        )
    else:
        overall_light = "green"
        overall_verdict = "approved"
        overall_note = "All validation criteria passed green"

    rows.append(
        {
            "criterion": "overall_model_verdict",
            "value": float(any_non_green),
            "threshold": "0 core red + 0 non-green -> approved; 0 core red -> approved with conditions; >=1 core red -> not approved",
            "light": overall_light,
            "verdict": overall_verdict,
            "note": overall_note,
        }
    )
    return pd.DataFrame(rows)


def write_validation_tables(
    con: duckdb.DuckDBPyConnection,
    val_df: pd.DataFrame,
    bt_df: pd.DataFrame,
    moc_df: pd.DataFrame,
    ld_df: pd.DataFrame,
    verdict_df: pd.DataFrame,
) -> None:
    # Persist pd_validation_results, grade_backtest, margin_of_conservatism, low_default_estimates, and pd_model_verdict
    # Register DataFrames temporarily inside the active transaction and drop temporary views
    con.register("tmp_val_df", val_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE pd_validation_results AS
        SELECT area::VARCHAR AS area,
               test::VARCHAR AS test,
               scope::VARCHAR AS scope,
               value::DOUBLE AS value,
               threshold::VARCHAR AS threshold,
               traffic_light::VARCHAR AS traffic_light,
               note::VARCHAR AS note,
               rows::BIGINT AS rows,
               defaults::BIGINT AS defaults,
               ci_lower::DOUBLE AS ci_lower,
               ci_upper::DOUBLE AS ci_upper
        FROM tmp_val_df
        """
    )
    con.unregister("tmp_val_df")

    con.register("tmp_bt_df", bt_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE grade_backtest AS
        SELECT year::INTEGER AS year,
               split_period::VARCHAR AS split_period,
               grade::VARCHAR AS grade,
               rows::BIGINT AS rows,
               defaults::BIGINT AS defaults,
               observed_rate::DOUBLE AS observed_rate,
               grade_pd::DOUBLE AS grade_pd,
               expected_defaults_pool::DOUBLE AS expected_defaults_pool,
               binomial_p_pool::DOUBLE AS binomial_p_pool,
               jeffreys_lower_tail_p_pool::DOUBLE AS jeffreys_lower_tail_p_pool,
               light_pool::VARCHAR AS light_pool,
               capital_pd::DOUBLE AS capital_pd,
               expected_defaults_capital::DOUBLE AS expected_defaults_capital,
               binomial_p_capital::DOUBLE AS binomial_p_capital,
               jeffreys_lower_tail_p_capital::DOUBLE AS jeffreys_lower_tail_p_capital,
               light_capital::VARCHAR AS light_capital
        FROM tmp_bt_df
        ORDER BY year, grade::INTEGER
        """
    )
    con.unregister("tmp_bt_df")

    con.register("tmp_moc_df", moc_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE margin_of_conservatism AS
        SELECT category::VARCHAR AS category,
               component::VARCHAR AS component,
               add_on_type::VARCHAR AS add_on_type,
               value::DOUBLE AS value,
               years_used::INTEGER AS years_used,
               rows_used::BIGINT AS rows_used,
               rationale::VARCHAR AS rationale
        FROM tmp_moc_df
        """
    )
    con.unregister("tmp_moc_df")

    if ld_df.empty:
        con.execute(
            """
            CREATE OR REPLACE TABLE low_default_estimates (
                grade VARCHAR,
                grade_order INTEGER,
                rows BIGINT,
                defaults BIGINT,
                observed_rate DOUBLE,
                grade_pd DOUBLE,
                capital_pd DOUBLE,
                cumulative_rows BIGINT,
                cumulative_defaults BIGINT,
                pluto_tasche_90_ub DOUBLE
            )
            """
        )
    else:
        con.register("tmp_ld_df", ld_df)
        con.execute(
            """
            CREATE OR REPLACE TABLE low_default_estimates AS
            SELECT grade::VARCHAR AS grade,
                   grade_order::INTEGER AS grade_order,
                   rows::BIGINT AS rows,
                   defaults::BIGINT AS defaults,
                   observed_rate::DOUBLE AS observed_rate,
                   grade_pd::DOUBLE AS grade_pd,
                   capital_pd::DOUBLE AS capital_pd,
                   cumulative_rows::BIGINT AS cumulative_rows,
                   cumulative_defaults::BIGINT AS cumulative_defaults,
                   pluto_tasche_90_ub::DOUBLE AS pluto_tasche_90_ub
            FROM tmp_ld_df
            ORDER BY grade_order
            """
        )
        con.unregister("tmp_ld_df")

    con.register("tmp_verdict_df", verdict_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE pd_model_verdict AS
        SELECT criterion::VARCHAR AS criterion,
               value::DOUBLE AS value,
               threshold::VARCHAR AS threshold,
               light::VARCHAR AS light,
               verdict::VARCHAR AS verdict,
               note::VARCHAR AS note
        FROM tmp_verdict_df
        """
    )
    con.unregister("tmp_verdict_df")


def fetch_roc_curve_points(
    con: duckdb.DuckDBPyConnection,
    score_expr: str,
    mature_cut: date,
) -> tuple[np.ndarray, np.ndarray, float]:
    # Compute mature out-of-time ROC curve (FPR, TPR) points in DuckDB SQL from grouped scores
    # Bin continuous PD scores cleanly in log space so chart points stay under 2,000 without sorting
    mature_sql = pd_common.mature_window_sql("snapshot_month")
    del mature_cut
    if "pit_pd" in score_expr:
        bucket_expr = "-FLOOR(LN(GREATEST(pit_pd, 1e-12)) * 200.0)"
    else:
        bucket_expr = f"({score_expr})::DOUBLE"
    rows = con.execute(
        f"""
        WITH g AS (
            SELECT {bucket_expr} AS s,
                   COUNT(*) FILTER (WHERE outcome = 'default')::DOUBLE AS b,
                   COUNT(*) FILTER (WHERE outcome <> 'default')::DOUBLE AS g
            FROM pd_estimates
            WHERE in_model_sample
              AND split = 'out_of_time'
              AND {mature_sql}
              AND outcome IN ('default', 'no_default')
            GROUP BY 1
        ),
        c AS (
            SELECT s,
                   SUM(b) OVER (ORDER BY s ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) / NULLIF(SUM(b) OVER (), 0.0) AS tpr,
                   SUM(g) OVER (ORDER BY s ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) / NULLIF(SUM(g) OVER (), 0.0) AS fpr
            FROM g
        )
        SELECT fpr, tpr FROM c ORDER BY fpr, tpr
        """
    ).fetchall()
    fpr = np.array([0.0] + [float(r[0]) for r in rows] + [1.0], dtype=float)
    tpr = np.array([0.0] + [float(r[1]) for r in rows] + [1.0], dtype=float)
    roc_auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, roc_auc


def run_checks(
    con: duckdb.DuckDBPyConnection,
    checks: Checks,
    sample: bool,
    disc_rows: list[dict],
    bt_df: pd.DataFrame,
    bt_summaries: dict,
    stab_raw: dict,
    moc_params: dict,
    ld_df: pd.DataFrame,
    verdict_df: pd.DataFrame,
    cut_date: date,
    dev_cut: date,
    mature_cut: date,
) -> None:
    # Execute known-answer tests, independent source recomputes, field-by-field pd_final checks, and warnings
    # Emit PASS/FAIL checks for verification and WARN lines for amber/red model validation lights
    for name, ok, detail in run_self_tests():
        checks.add(name, ok, detail)

    # Check 2a: Independently recompute discrimination AUC, Gini, KS, and SE across all mature splits
    # On sample run full Python Mann-Whitney/DeLong; on full run SQL cross-join + 50k hash-random Python SE check
    mature_sql = pd_common.mature_window_sql("snapshot_month")
    max_auc_diff = 0.0
    max_ks_diff = 0.0
    max_se_diff = 0.0
    max_hm_gap = 0.0
    ci_valid = True
    for m in disc_rows:
        if not (
            math.isfinite(m["gini_ci_lower"])
            and math.isfinite(m["gini_ci_upper"])
            and -1.0 <= m["gini_ci_lower"] <= m["gini"] <= m["gini_ci_upper"] <= 1.0
        ):
            ci_valid = False
        if sample:
            rows = con.execute(
                f"""
                SELECT ({m['score_expr']})::DOUBLE AS score,
                       (outcome = 'default')::INTEGER AS y
                FROM {m['table']}
                WHERE {m['where_sql']}
                """
            ).fetchall()
            scores = np.array([r[0] for r in rows], dtype=float)
            y = np.array([r[1] for r in rows], dtype=np.int64)
            pos = scores[y == 1]
            neg = scores[y == 0]
            neg_r = np.sort(-neg)
            pos_r = np.sort(-pos)
            v10 = (
                np.searchsorted(neg_r, -pos, side="left")
                + 0.5 * (np.searchsorted(neg_r, -pos, side="right") - np.searchsorted(neg_r, -pos, side="left"))
            ) / len(neg)
            v01 = (
                len(pos)
                - np.searchsorted(pos_r, -neg, side="right")
                + 0.5 * (np.searchsorted(pos_r, -neg, side="right") - np.searchsorted(pos_r, -neg, side="left"))
            ) / len(pos)
            auc2 = float(np.mean(v10))
            se2 = math.sqrt(float(np.var(v10, ddof=1)) / len(pos) + float(np.var(v01, ddof=1)) / len(neg))
            uniq, inv = np.unique(scores, return_inverse=True)
            b_cnt = np.bincount(inv, weights=y, minlength=len(uniq))
            g_cnt = np.bincount(inv, weights=1 - y, minlength=len(uniq))
            ks2 = float(np.max(np.abs(np.cumsum(b_cnt) / len(pos) - np.cumsum(g_cnt) / len(neg))))
            max_se_diff = max(max_se_diff, abs(m["se_delong"] - se2))
        else:
            # On full database, run non-window cross-join SQL over distinct/binned scores
            # Bin continuous pit_pd to 5 decimals so cross-join stays compact while testing a second SQL path
            bucket = "ROUND((-pit_pd)::DOUBLE, 5)" if m["model"] == "pit_pd" else m["score_expr"]
            row2 = con.execute(
                f"""
                WITH g AS (
                    SELECT ({bucket})::DOUBLE AS score,
                           COUNT(*) FILTER (WHERE outcome = 'default')::DOUBLE AS bads,
                           COUNT(*) FILTER (WHERE outcome <> 'default')::DOUBLE AS goods
                    FROM {m['table']}
                    WHERE {m['where_sql']}
                    GROUP BY 1
                ),
                tot AS (SELECT SUM(bads) AS tb, SUM(goods) AS tg FROM g),
                auc_t AS (
                    SELECT SUM(
                        CASE WHEN gp.score > bp.score THEN 1.0
                             WHEN gp.score = bp.score THEN 0.5
                             ELSE 0.0 END * bp.bads * gp.goods
                    ) / NULLIF(MAX(t.tb) * MAX(t.tg), 0.0) AS auc
                    FROM g bp CROSS JOIN g gp CROSS JOIN tot t
                ),
                ks_t AS (
                    SELECT MAX(ABS(cb - cg)) AS ks
                    FROM (
                        SELECT a.score,
                               SUM(b.bads) / NULLIF(MAX(t.tb), 0.0) AS cb,
                               SUM(b.goods) / NULLIF(MAX(t.tg), 0.0) AS cg
                        FROM g a JOIN g b ON b.score <= a.score CROSS JOIN tot t
                        GROUP BY a.score
                    )
                )
                SELECT auc_t.auc, ks_t.ks FROM auc_t CROSS JOIN ks_t
                """
            ).fetchone()
            auc2, ks2 = float(row2[0]), float(row2[1])
        hm_se2 = hanley_mcneil_se(auc2, m["defaults"], m["goods"])
        max_auc_diff = max(max_auc_diff, abs(m["auc"] - auc2))
        max_ks_diff = max(max_ks_diff, abs(m["ks"] - ks2))
        max_hm_gap = max(max_hm_gap, abs(m["se_delong"] - hm_se2))

    if not sample:
        # On full run, also verify DeLong SE directly against Python row-level searchsorted on a 50k hash-random slice
        sub_sql = (
            f"SELECT (-pit_pd)::DOUBLE AS score, (outcome = 'default')::INTEGER AS y "
            f"FROM pd_estimates WHERE in_model_sample AND split = 'out_of_time' AND {mature_sql} "
            f"AND outcome IN ('default', 'no_default') ORDER BY HASH(snapshot_month, loan_id) LIMIT {PYTHON_CHECK_SAMPLE_CAP}"
        )
        sub_rows = con.execute(sub_sql).fetchall()
        sub_m = auc_delong_ks_from_grouped_sql(
            con,
            f"SELECT score, SUM(y) AS defaults, SUM(1 - y) AS goods FROM ({sub_sql}) GROUP BY 1",
        )
        sc_a = np.array([r[0] for r in sub_rows], dtype=float)
        y_a = np.array([r[1] for r in sub_rows], dtype=np.int64)
        pos, neg = sc_a[y_a == 1], sc_a[y_a == 0]
        neg_r, pos_r = np.sort(-neg), np.sort(-pos)
        v10 = (np.searchsorted(neg_r, -pos, side="left") + 0.5 * (np.searchsorted(neg_r, -pos, side="right") - np.searchsorted(neg_r, -pos, side="left"))) / len(neg)
        v01 = (len(pos) - np.searchsorted(pos_r, -neg, side="right") + 0.5 * (np.searchsorted(pos_r, -neg, side="right") - np.searchsorted(pos_r, -neg, side="left"))) / len(pos)
        se_py = math.sqrt(float(np.var(v10, ddof=1)) / len(pos) + float(np.var(v01, ddof=1)) / len(neg))
        max_se_diff = abs(sub_m["se_delong"] - se_py)

    auc_tol = STAT_TOL if sample else 5e-4
    checks.add(
        "discrimination_second_way_and_hm_recompute",
        max_auc_diff < auc_tol
        and max_ks_diff < auc_tol
        and max_se_diff < STAT_TOL
        and max_hm_gap <= HM_SE_MAX_GAP
        and ci_valid,
        f"max_auc_diff={max_auc_diff:.2e}, max_ks_diff={max_ks_diff:.2e}, max_delong_se_diff={max_se_diff:.2e}, "
        f"max_delong_vs_hm_se_diff={max_hm_gap:.4f} (<= {HM_SE_MAX_GAP:.2f}), loan_ci_valid={ci_valid}",
    )

    # Check 2b: Verify plotted OOT ROC curves match exact mature OOT AUC within ROC_MAX_AUC_DIFF
    # Check all four curves rendered in roc_curves.png
    max_roc_auc_diff = 0.0
    oot_map = {r["model"]: r for r in disc_rows if r["split"] == "out_of_time"}
    for m_key, expr in (
        ("pit_pd", "-pit_pd"),
        ("behavioural_score", "behavioural_score"),
        ("ttc_pd", "-ttc_pd"),
        ("application_score_all_book", "application_score"),
    ):
        _, _, roc_auc = fetch_roc_curve_points(con, expr, mature_cut)
        max_roc_auc_diff = max(max_roc_auc_diff, abs(roc_auc - oot_map[m_key]["auc"]))
    checks.add(
        "roc_curve_auc_matches_exact_oot",
        max_roc_auc_diff < ROC_MAX_AUC_DIFF,
        f"max_roc_auc_diff={max_roc_auc_diff:.2e} (< {ROC_MAX_AUC_DIFF:.1e})",
    )

    # Check 2c: Independently recompute grade, year (Poisson-binomial), and cell back-tests from pd_estimates + scale bounds
    # Reassign performing grades directly from ttc_pd bounds so a rating_grades error cannot hide
    dev_iso = dev_cut.isoformat()
    indep_cells = con.execute(
        f"""
        SELECT YEAR(p.snapshot_month)::INTEGER AS year,
               CASE WHEN p.snapshot_month <= DATE '{dev_iso}' THEN 'development' ELSE 'out_of_time' END AS split_period,
               m.grade,
               m.grade_order::INTEGER AS grade_order,
               m.grade_pd::DOUBLE AS grade_pd,
               LEAST(1.0, GREATEST({moc_params['pd_floor']!r}, m.grade_pd::DOUBLE * (1.0 + {moc_params['moc_a']!r} + {moc_params['moc_b']!r}) + {moc_params['moc_c']!r}))::DOUBLE AS capital_pd,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE p.outcome = 'default')::BIGINT AS defaults
        FROM pd_estimates p
        JOIN master_rating_scale m
          ON m.grade <> 'D'
         AND (
              (m.grade_order = 1 AND p.ttc_pd <= m.upper_pd)
           OR (m.grade_order BETWEEN 2 AND 14 AND p.ttc_pd > m.lower_pd AND p.ttc_pd <= m.upper_pd)
           OR (m.grade_order = 15 AND p.ttc_pd > m.lower_pd)
         )
        WHERE MONTH(p.snapshot_month) = 12
          AND {mature_sql}
          AND p.outcome IN ('default', 'no_default')
        GROUP BY 1, 2, 3, 4, 5, 6
        ORDER BY 1, 4
        """
    ).df()
    max_pb_diff = 0.0
    max_pj_diff = 0.0
    verdict_mismatches = 0
    cell_mismatches = 0
    indep_map = {(int(r.year), str(r.grade)): r for r in indep_cells.itertuples()}
    bt_map = {(int(r.year), str(r.grade)): r for r in bt_df.itertuples()}
    if set(indep_map.keys()) != set(bt_map.keys()):
        cell_mismatches += abs(len(indep_map) - len(bt_map)) + 1
    for k, r in bt_map.items():
        ir = indep_map.get(k)
        if ir is None or int(ir.rows) != int(r.rows) or int(ir.defaults) != int(r.defaults):
            cell_mismatches += 1
            continue
        pb_p2 = float(stats.binom.sf(int(ir.defaults) - 1, int(ir.rows), float(ir.grade_pd))) if ir.defaults > 0 else 1.0
        pj_p2 = float(special.betainc(int(ir.defaults) + 0.5, int(ir.rows) - int(ir.defaults) + 0.5, float(ir.grade_pd)))
        pb_c2 = float(stats.binom.sf(int(ir.defaults) - 1, int(ir.rows), float(ir.capital_pd))) if ir.defaults > 0 else 1.0
        pj_c2 = float(special.betainc(int(ir.defaults) + 0.5, int(ir.rows) - int(ir.defaults) + 0.5, float(ir.capital_pd)))
        max_pb_diff = max(max_pb_diff, abs(r.binomial_p_pool - pb_p2), abs(r.binomial_p_capital - pb_c2))
        max_pj_diff = max(max_pj_diff, abs(r.jeffreys_lower_tail_p_pool - pj_p2), abs(r.jeffreys_lower_tail_p_capital - pj_c2))
        if r.light_pool != traffic_light_p(min(pb_p2, pj_p2)) or r.light_capital != traffic_light_p(min(pb_c2, pj_c2)):
            verdict_mismatches += 1

    # Cross-check Poisson-binomial annual p-values against scipy.stats.poisson_binom on OOT years (or all <= 200k years)
    max_het_diff = 0.0
    for scope_key, pd_col in (("all_capital", "capital_pd"), ("all_pool", "grade_pd"), ("oot_capital", "capital_pd"), ("oot_pool", "grade_pd")):
        sub_src = indep_cells if scope_key.startswith("all_") else indep_cells[indep_cells["split_period"] == "out_of_time"]
        yr_src = {r["year"]: r for r in bt_summaries[scope_key]["years"]}
        for yr, ysub in sub_src.groupby("year", sort=True):
            cnts = ysub["rows"].to_numpy(dtype=np.int64)
            pds = ysub[pd_col].to_numpy(dtype=float)
            n_d = int(ysub["defaults"].sum())
            n_r = int(cnts.sum())
            rec = yr_src.get(int(yr))
            if rec is None or rec["rows"] != n_r or rec["defaults"] != n_d:
                cell_mismatches += 1
                continue
            if n_r <= POISSON_BINOM_EXACT_MAX_N:
                pb_sc = float(stats.poisson_binom(np.repeat(pds, cnts)).sf(n_d - 1)) if n_d > 0 else 1.0
                max_het_diff = max(max_het_diff, abs(rec["poisson_binomial_p"] - pb_sc))
            else:
                pb_rna = poisson_binomial_volkova_sf(cnts, pds, n_d)
                max_het_diff = max(max_het_diff, abs(rec["poisson_binomial_p"] - pb_rna))

    checks.add(
        "calibration_poisson_binomial_and_jeffreys_recompute",
        cell_mismatches == 0
        and verdict_mismatches == 0
        and max_pb_diff < 1e-11
        and max_pj_diff < 1e-11
        and max_het_diff < 1e-10,
        f"cell_mismatches={cell_mismatches}, verdict_mismatches={verdict_mismatches}, "
        f"max_binom_diff={max_pb_diff:.2e}, max_jeffreys_lower_diff={max_pj_diff:.2e}, max_poisson_binom_diff={max_het_diff:.2e}",
    )

    # Check 2d: Recompute PSI independently from raw pd_estimates and rating_grades rows (no reused counts)
    # Query source tables directly for score bands and grades across train, OOT, and latest snapshot
    cut_iso = cut_date.isoformat()
    latest_iso = stab_raw["latest_month"].isoformat()
    sc_src = con.execute(
        f"""
        SELECT (FLOOR(behavioural_score / {SCORE_BAND_WIDTH}.0)::INTEGER * {SCORE_BAND_WIDTH}) AS band,
               SUM(CASE WHEN in_model_sample AND split = 'train' THEN 1 ELSE 0 END)::BIGINT,
               SUM(CASE WHEN in_model_sample AND split = 'out_of_time' THEN 1 ELSE 0 END)::BIGINT,
               SUM(CASE WHEN snapshot_month = DATE '{latest_iso}' THEN 1 ELSE 0 END)::BIGINT
        FROM pd_estimates
        WHERE snapshot_month <= DATE '{cut_iso}'
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    gr_src = con.execute(
        f"""
        SELECT m.grade_order,
               SUM(CASE WHEN p.in_model_sample AND p.split = 'train' THEN 1 ELSE 0 END)::BIGINT,
               SUM(CASE WHEN p.in_model_sample AND p.split = 'out_of_time' THEN 1 ELSE 0 END)::BIGINT,
               SUM(CASE WHEN p.snapshot_month = DATE '{latest_iso}' THEN 1 ELSE 0 END)::BIGINT
        FROM master_rating_scale m
        LEFT JOIN rating_grades r
          ON r.grade = m.grade AND r.snapshot_month <= DATE '{cut_iso}'
        LEFT JOIN pd_estimates p
          ON p.snapshot_month = r.snapshot_month AND p.loan_id = r.loan_id AND p.snapshot_month <= DATE '{cut_iso}'
        WHERE m.grade <> 'D'
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    def _psi_np(exp_c: list[int], act_c: list[int]) -> float:
        pe = np.maximum(np.asarray(exp_c, dtype=float) / sum(exp_c), pd_common.PSI_FLOOR)
        pa = np.maximum(np.asarray(act_c, dtype=float) / sum(act_c), pd_common.PSI_FLOOR)
        return float(np.sum((pa - pe) * np.log(pa / pe)))

    psi_diff = max(
        abs(stab_raw["psi_score_oot"] - _psi_np([r[1] for r in sc_src], [r[2] for r in sc_src])),
        abs(stab_raw["psi_score_lat"] - _psi_np([r[1] for r in sc_src], [r[3] for r in sc_src])),
        abs(stab_raw["psi_grade_oot"] - _psi_np([r[1] for r in gr_src], [r[2] for r in gr_src])),
        abs(stab_raw["psi_grade_lat"] - _psi_np([r[1] for r in gr_src], [r[3] for r in gr_src])),
    )
    tot_match = (
        sum(r[1] for r in sc_src) == sum(r[1] for r in gr_src)
        and sum(r[2] for r in sc_src) == sum(r[2] for r in gr_src)
        and sum(r[3] for r in sc_src) == sum(r[3] for r in gr_src)
    )
    checks.add(
        "stability_psi_recomputed_from_sources",
        psi_diff < 1e-12 and tot_match,
        f"max_psi_diff={psi_diff:.2e}, train/oot/latest_totals_match={tot_match}",
    )

    # Check 2e: Recompute Category C yearly t-interval MoC and Pluto-Tasche 90% bounds independently
    # Requery development train mature December rates and run brentq for Pluto-Tasche
    yr_chk = con.execute(
        f"""
        SELECT YEAR(snapshot_month)::INTEGER AS yr,
               COUNT(*) FILTER (WHERE outcome = 'default')::DOUBLE / COUNT(*)::DOUBLE AS rate
        FROM pd_estimates
        WHERE in_model_sample
          AND split = 'train'
          AND MONTH(snapshot_month) = 12
          AND snapshot_month <= DATE '{dev_iso}'
          AND {mature_sql}
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    rates_chk = np.array([float(r[1]) for r in yr_chk], dtype=float)
    lra2 = float(np.mean(rates_chk))
    sd2 = float(np.std(rates_chk, ddof=1)) if len(rates_chk) >= 2 else 0.0
    moc_c2 = float(stats.t.ppf(MOC_CONF, df=len(rates_chk) - 1)) * sd2 / math.sqrt(len(rates_chk)) if len(rates_chk) >= 2 else 0.0
    max_pt_diff = 0.0
    for rec in ld_df.to_dict("records"):
        pt_root = optimize.brentq(
            lambda p: float(stats.binom.cdf(rec["cumulative_defaults"], rec["cumulative_rows"], p)) - (1.0 - PLUTO_TASCHE_CONF),
            1e-9,
            0.99,
        )
        max_pt_diff = max(max_pt_diff, abs(rec["pluto_tasche_90_ub"] - pt_root))
    checks.add(
        "moc_and_pluto_tasche_recompute",
        abs(moc_params["lra"] - lra2) < 1e-12
        and abs(moc_params["moc_c"] - moc_c2) < 1e-12
        and max_pt_diff < 1e-10,
        f"lra_diff={abs(moc_params['lra'] - lra2):.2e}, moc_c_diff={abs(moc_params['moc_c'] - moc_c2):.2e}, pluto_tasche_diff={max_pt_diff:.2e}",
    )

    # Check 3a: Reconcile pd_final keys, uniqueness, finite PD bounds [0.0005, 1.0], and all columns against sources
    # Verify two-way key parity, independent grade reassignment from ttc_pd, and Python formula on sample or 50k hash slice
    pd_floor = moc_params["pd_floor"]
    bounds_row = con.execute(
        f"""
        SELECT COUNT(*)::BIGINT,
               COUNT(DISTINCT (snapshot_month, loan_id))::BIGINT,
               COUNT(*) FILTER (WHERE NOT ISFINITE(pit_pd) OR pit_pd < 0.0 OR pit_pd > 1.0)::BIGINT,
               COUNT(*) FILTER (WHERE NOT ISFINITE(ttc_pd) OR ttc_pd < {pd_floor!r} - 1e-15 OR ttc_pd > 1.0)::BIGINT,
               COUNT(*) FILTER (WHERE NOT ISFINITE(grade_pd) OR grade_pd < {pd_floor!r} - 1e-15 OR grade_pd > 1.0)::BIGINT,
               COUNT(*) FILTER (WHERE NOT ISFINITE(capital_pd) OR capital_pd < {pd_floor!r} - 1e-15 OR capital_pd > 1.0)::BIGINT,
               COUNT(*) FILTER (WHERE NOT ISFINITE(margin) OR ABS(capital_pd - (grade_pd + margin)) > 1e-12)::BIGINT,
               COUNT(*) FILTER (WHERE capital_pd + 1e-15 < grade_pd)::BIGINT
        FROM pd_final
        """
    ).fetchone()
    bounds_ok = (
        int(bounds_row[0]) == int(bounds_row[1])
        and all(int(bounds_row[i]) == 0 for i in range(2, 8))
    )
    checks.add(
        "pd_final_unique_keys_and_pd_bounds",
        bounds_ok,
        f"rows={int(bounds_row[0]):,}, unique_keys={int(bounds_row[1]):,}, bad_pit={int(bounds_row[2])}, "
        f"bad_ttc={int(bounds_row[3])}, bad_grade_pd={int(bounds_row[4])}, bad_cap_pd={int(bounds_row[5])}, "
        f"bad_margin={int(bounds_row[6])}, cap_below_pool={int(bounds_row[7])}",
    )

    # Field-by-field SQL reconciliation against pd_estimates, rating_grades, and master_rating_scale
    # Reassign grade independently from ttc_pd bounds so stale rating_grades values cannot pass unnoticed
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "pd_final_reconciled_with_sources",
        """
        SELECT snapshot_month,
               loan_id,
               in_model_sample::INTEGER AS in_model_sample_i,
               application_score::DOUBLE AS application_score,
               behavioural_score::DOUBLE AS behavioural_score,
               pit_pd,
               ttc_pd,
               grade::INTEGER AS grade_i,
               grade_pd,
               margin,
               capital_pd
        FROM pd_final
        """,
        f"""
        WITH src AS (
            SELECT p.snapshot_month,
                   p.loan_id,
                   p.in_model_sample::INTEGER AS in_model_sample_i,
                   p.application_score::DOUBLE AS application_score,
                   p.behavioural_score::DOUBLE AS behavioural_score,
                   p.pit_pd,
                   p.ttc_pd,
                   m.grade_order AS grade_i,
                   m.grade_pd::DOUBLE AS grade_pd,
                   LEAST(1.0, GREATEST({pd_floor!r}, m.grade_pd::DOUBLE * (1.0 + {moc_params['moc_a']!r} + {moc_params['moc_b']!r}) + {moc_params['moc_c']!r}))::DOUBLE AS capital_pd
            FROM pd_estimates p
            JOIN master_rating_scale m
              ON m.grade <> 'D'
             AND (
                  (m.grade_order = 1 AND p.ttc_pd <= m.upper_pd)
               OR (m.grade_order BETWEEN 2 AND 14 AND p.ttc_pd > m.lower_pd AND p.ttc_pd <= m.upper_pd)
               OR (m.grade_order = 15 AND p.ttc_pd > m.lower_pd)
             )
            WHERE p.snapshot_month <= DATE '{cut_iso}'
        )
        SELECT snapshot_month,
               loan_id,
               in_model_sample_i,
               application_score,
               behavioural_score,
               pit_pd,
               ttc_pd,
               grade_i,
               grade_pd,
               (capital_pd - grade_pd)::DOUBLE AS margin,
               capital_pd
        FROM src
        """,
        keys=["snapshot_month", "loan_id"],
        values=["in_model_sample_i", "application_score", "behavioural_score", "pit_pd", "ttc_pd", "grade_i", "grade_pd", "margin", "capital_pd"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # Also verify split & outcome text parity and Python bisect_left grade reassignment
    txt_diff = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM pd_final f
            JOIN pd_estimates p USING (snapshot_month, loan_id)
            JOIN rating_grades r USING (snapshot_month, loan_id)
            WHERE f.split IS DISTINCT FROM p.split
               OR f.outcome IS DISTINCT FROM p.outcome
               OR f.grade IS DISTINCT FROM r.grade
            """
        ).fetchone()[0]
    )
    cutoffs = pd_common.rating_scale_cutoffs(pd_floor, 0.30, 15)
    gpd_map = dict(con.execute("SELECT grade, grade_pd FROM master_rating_scale WHERE grade <> 'D'").fetchall())
    py_sql = "SELECT ttc_pd, grade, grade_pd, margin, capital_pd FROM pd_final"
    if not sample:
        py_sql += f" ORDER BY HASH(snapshot_month, loan_id) LIMIT {PYTHON_CHECK_SAMPLE_CAP}"
    py_rows = con.execute(py_sql).fetchall()
    py_bad = 0
    for ttc_v, g_v, gpd_v, m_v, cap_v in py_rows:
        g_exp = pd_common.assign_grade_bisect(float(ttc_v), cutoffs)
        gpd_exp = float(gpd_map[g_exp])
        cap_exp = apply_moc_formula(gpd_exp, moc_params["moc_a"], moc_params["moc_b"], moc_params["moc_c"], pd_floor)
        m_exp = cap_exp - gpd_exp
        if (
            g_v != g_exp
            or not pd_common.scale_aware_close(gpd_v, gpd_exp, rel_tol=1e-12, abs_tol=1e-12)
            or not pd_common.scale_aware_close(cap_v, cap_exp, rel_tol=1e-12, abs_tol=1e-12)
            or not pd_common.scale_aware_close(m_v, m_exp, rel_tol=1e-12, abs_tol=1e-12)
        ):
            py_bad += 1
    checks.add(
        "pd_final_python_grade_bisect_and_labels",
        txt_diff == 0 and py_bad == 0 and len(py_rows) > 0,
        f"split_outcome_grade_text_mismatches={txt_diff}, python_checked={len(py_rows):,}, python_mismatches={py_bad}",
    )

    # Check 4: grade_backtest covers every populated grade x year cell and reconciles with independent query
    mature_r_sql = pd_common.mature_window_sql("r.snapshot_month")
    check_matches_recompute(
        con,
        checks,
        "grade_backtest_covers_all_populated_grade_years",
        "SELECT year, grade, rows, defaults FROM grade_backtest",
        f"""
        SELECT YEAR(p.snapshot_month)::INTEGER AS year,
               r.grade,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE p.outcome = 'default')::BIGINT AS defaults
        FROM rating_grades r
        JOIN pd_estimates p
          ON p.snapshot_month = r.snapshot_month
         AND p.loan_id = r.loan_id
        WHERE MONTH(p.snapshot_month) = 12
          AND {mature_r_sql}
          AND r.grade <> 'D'
          AND p.outcome IN ('default', 'no_default')
        GROUP BY 1, 2
        """,
    )

    # Check 5: pd_model_verdict carries an explicit overall verdict in the allowed domain
    ov = verdict_df.loc[verdict_df["criterion"] == "overall_model_verdict", "verdict"]
    ov_ok = len(ov) == 1 and str(ov.iloc[0]) in {"approved", "approved with conditions", "not approved"}
    checks.add(
        "model_verdict_populated",
        ov_ok,
        f"criteria={len(verdict_df) - 1}, overall_verdict={ov.iloc[0] if len(ov) == 1 else 'MISSING'}",
    )

    # Emit non-fatal validation warnings for amber/red model lights
    oot_drops = [
        r for r in disc_rows if r["split"] == "out_of_time" and r["model"] in ("application_score", "behavioural_score", "pit_pd", "ttc_pd")
    ]
    for m in oot_drops:
        tr = next(x for x in disc_rows if x["model"] == m["model"] and x["split"] == "train")
        drop_pp = (tr["gini"] - m["gini"]) * 100.0
        if drop_pp >= GINI_DROP_GREEN_PP:
            checks.warn(
                f"gini_drop_{m['model']}",
                f"mature train={tr['gini']:.4f}, out_of_time={m['gini']:.4f}, drop={drop_pp:.2f}pp ({traffic_light_drop(drop_pp)})",
            )
    oot_cap = bt_summaries["oot_capital"]
    all_cap = bt_summaries["all_capital"]
    if oot_cap["g_red"] > 0 or oot_cap["y_red"] > 0 or oot_cap["cell_red"] > 0:
        checks.warn(
            "oot_capital_pd_red_flags",
            f"OOT mature capital_pd: red_grades={oot_cap['g_red']}, red_years={oot_cap['y_red']}, red_cells={oot_cap['cell_red']}/{oot_cap['cell_tot']}",
        )
    if all_cap["g_red"] > 0:
        checks.warn(
            "all_years_capital_pd_red_grades",
            f"{all_cap['g_red']} performing grade(s) flagged red in pooled 2000-{mature_cut:%Y} capital_pd back-test",
        )
    if all_cap["y_red"] > 0:
        checks.warn(
            "all_years_capital_pd_red_years",
            f"{all_cap['y_red']} December year(s) flagged red under heterogeneous Poisson-binomial test against flat capital_pd",
        )
    if all_cap["cell_red"] > 0:
        checks.warn(
            "all_years_capital_pd_red_cells",
            f"{all_cap['cell_red']} of {all_cap['cell_tot']} grade x year cells flagged red under capital_pd",
        )
    if stab_raw["psi_score_oot"] >= PSI_GREEN:
        checks.warn(
            "stability_score_psi_oot",
            f"behavioural score PSI train vs OOT is {stab_raw['psi_score_oot']:.4f} ({traffic_light_psi(stab_raw['psi_score_oot'])})",
        )
    if stab_raw["psi_score_lat"] >= PSI_GREEN:
        checks.warn(
            "stability_score_psi_latest",
            f"behavioural score PSI train vs {stab_raw['latest_month']:%Y-%m} is {stab_raw['psi_score_lat']:.4f} ({traffic_light_psi(stab_raw['psi_score_lat'])})",
        )
    if stab_raw["psi_grade_oot"] >= PSI_GREEN:
        checks.warn(
            "stability_grade_psi_oot",
            f"performing grade PSI train vs OOT is {stab_raw['psi_grade_oot']:.4f} ({traffic_light_psi(stab_raw['psi_grade_oot'])})",
        )
    if stab_raw["psi_grade_lat"] >= PSI_GREEN:
        checks.warn(
            "stability_grade_psi_latest",
            f"performing grade PSI train vs {stab_raw['latest_month']:%Y-%m} is {stab_raw['psi_grade_lat']:.4f} ({traffic_light_psi(stab_raw['psi_grade_lat'])})",
        )


def write_roc_chart(
    con: duckdb.DuckDBPyConnection,
    disc_rows: list[dict],
    mature_cut: date,
    chart_path: Path,
) -> None:
    # Plot mature out-of-time ROC curves for PIT PD, behavioural score, TTC PD, and application score
    # Use direct labels with AUC and Gini on a clean white background without top/right spines
    oot_map = {r["model"]: r for r in disc_rows if r["split"] == "out_of_time"}
    curves = [
        ("pit_pd", "-pit_pd", "PIT PD", "#1f4e78", "-", 2.4, (0.20, 0.93), 0.31),
        ("behavioural_score", "behavioural_score", "Behavioural score", "#0f766e", "-", 2.2, (0.43, 0.77), 0.27),
        ("ttc_pd", "-ttc_pd", "TTC PD", "#d97706", "--", 2.0, (0.46, 0.67), 0.28),
        ("application_score_all_book", "application_score", "Application score (all book)", "#64748b", "-", 2.0, (0.48, 0.52), 0.30),
    ]

    fig, ax = plt.subplots(figsize=(9.0, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot([0, 1], [0, 1], linestyle=":", color="#94a3b8", linewidth=1.2, zorder=1)
    for model_key, expr, label, color, ls, lw, text_xy, target_fpr in curves:
        fpr, tpr, _ = fetch_roc_curve_points(con, expr, mature_cut)
        m = oot_map[model_key]
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, zorder=3 if ls == "-" else 4)
        idx = int(np.argmin(np.abs(fpr - target_fpr)))
        ax.annotate(
            f"{label}: AUC {m['auc']:.3f} (Gini {m['gini']:.3f})",
            xy=(fpr[idx], tpr[idx]),
            xytext=text_xy,
            fontsize=8.6,
            fontweight="bold",
            color=color,
            arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_xlabel("False positive rate (non-defaults flagged)")
    ax.set_ylabel("True positive rate (defaults captured)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle=":", alpha=0.45, color="#cbd5e0")

    pit_g = oot_map["pit_pd"]["gini"]
    app_g = oot_map["application_score_all_book"]["gini"]
    app_mob = oot_map["application_score"]["gini"]
    ax.set_title(
        f"Mature out-of-time PIT PD reaches Gini {pit_g:.3f} vs {app_g:.3f} for application score (+{pit_g - app_g:.3f})\n"
        f"Mature out-of-time performing rows <= {mature_cut:%Y-%m} (application score on MOB <= 24 achieves Gini {app_mob:.3f})",
        loc="left",
        fontsize=9.6,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def write_backtest_heatmap(bt_df: pd.DataFrame, chart_path: Path) -> None:
    # Render a grade x mature December year traffic-light heatmap for published capital_pd
    # Mark development-to-out-of-time boundary and derive headline stats directly from bt_df
    years = sorted(bt_df["year"].unique().tolist())
    grades = [str(g) for g in range(1, 16)]
    code_map = {"green": 1, "amber": 2, "red": 3}
    grid = np.zeros((len(grades), len(years)), dtype=int)
    for row in bt_df.itertuples():
        gi = grades.index(str(row.grade))
        yi = years.index(int(row.year))
        grid[gi, yi] = code_map[row.light_capital]

    cmap = ListedColormap(["#e2e8f0", "#2f855a", "#d69e2e", "#c53030"])
    fig, ax = plt.subplots(figsize=(12.0, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="auto")
    ax.set_xticks(np.arange(len(years)))
    ax.set_xticklabels([str(y) for y in years], rotation=45, ha="right", fontsize=8.0)
    ax.set_yticks(np.arange(len(grades)))
    ax.set_yticklabels([f"Grade {g}" for g in grades], fontsize=8.3)
    ax.set_xticks(np.arange(-0.5, len(years), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(grades), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    oot_years = sorted(bt_df.loc[bt_df["split_period"] == "out_of_time", "year"].unique().tolist())
    if oot_years and years[0] < oot_years[0]:
        boundary_x = years.index(oot_years[0]) - 0.5
        ax.axvline(boundary_x, color="#1a202c", linestyle="--", linewidth=1.6, zorder=5)
        ax.text(boundary_x + 0.15, -0.8, "Out-of-time", fontsize=8.4, fontweight="bold", color="#1a202c")

    n_tot = len(bt_df)
    n_grn = int((bt_df["light_capital"] == "green").sum())
    n_amb = int((bt_df["light_capital"] == "amber").sum())
    n_red = int((bt_df["light_capital"] == "red").sum())
    oot_sub = bt_df[bt_df["split_period"] == "out_of_time"]
    oot_red = int((oot_sub["light_capital"] == "red").sum())
    red_years = sorted(bt_df.loc[bt_df["light_capital"] == "red", "year"].unique().tolist())
    red_span = f"{min(red_years)}-{max(red_years)}" if red_years else "none"

    legend_handles = [
        Patch(facecolor="#2f855a", label=f"Green (p >= 0.05): {n_grn}"),
        Patch(facecolor="#d69e2e", label=f"Amber (0.01-0.05): {n_amb}"),
        Patch(facecolor="#c53030", label=f"Red (p < 0.01): {n_red}"),
        Patch(facecolor="#e2e8f0", label="No rows in cell"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=4, frameon=False, fontsize=8.6)
    ax.set_xlabel("Mature December snapshot year")
    ax.set_ylabel("Master rating grade")

    ax.set_title(
        f"Capital PD back-test: {n_grn} of {n_tot} mature cells ({n_grn / max(n_tot, 1):.1%}) green; "
        f"{oot_red} red in out-of-time ({n_red} total red across {red_span})\n"
        f"Traffic light from stricter of one-sided binomial and Jeffreys lower-tail tests against published capital_pd (pool PD + MoC)",
        loc="left",
        fontsize=9.6,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def write_validation_report(
    con: duckdb.DuckDBPyConnection,
    sample: bool,
    cut_month: str,
    dev_cut: date,
    mature_cut: date,
    moc_params: dict,
    coverage: dict,
    report_path: Path,
) -> None:
    # Generate the Module 2 validation report strictly from committed DuckDB tables
    # Include executive summary, model verdict, discrimination, OOT and full back-tests, MoC, limitations, and consumer guide
    mode = "sample" if sample else "full"
    val_df = con.execute("SELECT * FROM pd_validation_results").df()
    bt_df = con.execute("SELECT * FROM grade_backtest ORDER BY year, grade::INTEGER").df()
    moc_df = con.execute("SELECT * FROM margin_of_conservatism").df()
    ld_df = con.execute("SELECT * FROM low_default_estimates ORDER BY grade_order").df()
    verdict_df = con.execute("SELECT * FROM pd_model_verdict").df()
    pit_cal_df = con.execute(
        """
        SELECT scope, rows, expected, observed, ratio, statistic, p_value, verdict
        FROM calibration_results
        WHERE test = 'calibration_in_the_large_pit'
        """
    ).df()
    fin_stats = con.execute(
        """
        SELECT COUNT(*)::BIGINT,
               AVG(pit_pd)::DOUBLE,
               AVG(ttc_pd)::DOUBLE,
               AVG(grade_pd)::DOUBLE,
               AVG(margin)::DOUBLE,
               AVG(capital_pd)::DOUBLE,
               MIN(capital_pd)::DOUBLE,
               MAX(capital_pd)::DOUBLE
        FROM pd_final
        """
    ).fetchone()
    d_cnt = int(con.execute("SELECT COUNT(*) FROM rating_grades WHERE grade = 'D'").fetchone()[0])
    run_rows = con.execute(
        """
        WITH ranked AS (
            SELECT step, script, checks_passed, checks_total, warnings,
                   ROW_NUMBER() OVER (PARTITION BY step ORDER BY finished_at_ist DESC) AS rn
            FROM run_log
            WHERE database = ? AND step LIKE '2.%'
        )
        SELECT step, script, checks_passed, checks_total, warnings
        FROM ranked
        WHERE rn = 1
        ORDER BY step
        """,
        [mode],
    ).fetchall()

    def get_row(test_name: str, scope: str) -> pd.Series:
        return val_df[(val_df["test"] == test_name) & (val_df["scope"] == scope)].iloc[0]

    ov_row = verdict_df.loc[verdict_df["criterion"] == "overall_model_verdict"].iloc[0]
    pit_oot_r = get_row("pit_pd_gini", "out_of_time")
    pit_dis_r = get_row("pit_pd_gini", "out_of_time_disjoint")
    beh_oot_r = get_row("behavioural_score_gini", "out_of_time")
    ttc_oot_r = get_row("ttc_pd_gini", "out_of_time")
    app_oot_r = get_row("application_score_gini", "out_of_time")
    pit_oot_ks = float(get_row("pit_pd_ks", "out_of_time")["value"])
    ttc_oot_ks = float(get_row("ttc_pd_ks", "out_of_time")["value"])

    pit_oot_cal = pit_cal_df[pit_cal_df["scope"] == "out_of_time"].iloc[0]
    pit_oot_dec_cal = pit_cal_df[pit_cal_df["scope"] == "out_of_time_december"].iloc[0]

    oot_cap_df = bt_df[bt_df["split_period"] == "out_of_time"]
    oot_cap_grn = int((oot_cap_df["light_capital"] == "green").sum())
    oot_cap_amb = int((oot_cap_df["light_capital"] == "amber").sum())
    oot_cap_red = int((oot_cap_df["light_capital"] == "red").sum())
    all_cap_grn = int((bt_df["light_capital"] == "green").sum())
    all_cap_amb = int((bt_df["light_capital"] == "amber").sum())
    all_cap_red = int((bt_df["light_capital"] == "red").sum())
    oot_cap_g_red = int(get_row("oot_capital_pd_red_grades", "oot_capital_pd")["value"])
    oot_pool_g_red = int(get_row("oot_pool_pd_red_grades", "oot_pool_pd")["value"])
    all_cap_g_red = int(get_row("all_mature_capital_pd_red_grades", "all_mature_capital_pd")["value"])

    psi_s_oot = get_row("behavioural_score_psi", "train_vs_out_of_time")
    psi_s_lat = get_row("behavioural_score_psi", "train_vs_latest_snapshot")
    psi_g_oot = get_row("grade_distribution_psi", "train_vs_out_of_time")
    psi_g_lat = get_row("grade_distribution_psi", "train_vs_latest_snapshot")

    moc_a_val = float(moc_df.loc[moc_df["category"] == "A", "value"].iloc[0])
    moc_b_val = float(moc_df.loc[moc_df["category"] == "B", "value"].iloc[0])
    moc_c_val = float(moc_df.loc[moc_df["category"] == "C", "value"].iloc[0])

    min_yr, max_yr = int(bt_df["year"].min()), int(bt_df["year"].max())
    oot_min_yr = int(oot_cap_df["year"].min()) if not oot_cap_df.empty else max_yr
    oot_max_yr = int(oot_cap_df["year"].max()) if not oot_cap_df.empty else max_yr

    lines = [
        f"# Module 2 Probability of Default — Validation Report ({mode})",
        "",
        f"- **Database**: `{mode}`",
        f"- **Data cut month**: `{cut_month}` (mature 12-month outcome cutoff: `{mature_cut:%Y-%m}`; development cutoff: `{dev_cut:%Y-%m}`)",
        f"- **Generated (IST)**: `{now_ist():%Y-%m-%d %H:%M} IST`",
        f"- **Overall model verdict (separate from execution status)**: **`{ov_row['verdict'].upper()}`** (`{ov_row['light']}`) — {ov_row['note']}",
        "- **Framework**: Basel Framework (`CRE32.58`, `CRE36.67`, `CRE36.80-82`, `CRE36.122-36.126`) and IFRS 9 (`5.5.17`, `B5.5.37`, `B5.5.52`)",
        "",
        "## 1. Executive summary",
        "",
        f"- **Mature out-of-time discrimination**: Restricted to complete 12-month windows (`<= {mature_cut:%Y-%m}`), PIT PD achieves Gini **{float(pit_oot_r['value']):.4f}** (loan-clustered 95% CI `[{float(pit_oot_r['ci_lower']):.4f}, {float(pit_oot_r['ci_upper']):.4f}]`, KS **{pit_oot_ks:.4f}**, `{pit_oot_r['traffic_light']}`; loan-disjoint OOT Gini **{float(pit_dis_r['value']):.4f}**), behavioural score and TTC PD achieve Gini **{float(ttc_oot_r['value']):.4f}** (KS **{ttc_oot_ks:.4f}**, `{ttc_oot_r['traffic_light']}`), and application score (MOB <= 24) achieves Gini **{float(app_oot_r['value']):.4f}** (`{app_oot_r['traffic_light']}`).",
        f"- **Mature PIT calibration shortfall**: In Step 2.5 mature `out_of_time`, mean `pit_pd` is **{float(pit_oot_cal['expected']):.4%}** vs observed **{float(pit_oot_cal['observed']):.4%}** (**{float(pit_oot_cal['statistic']):+.2%}** relative shortfall, `boot_p={float(pit_oot_cal['p_value']):.4f}`); in `out_of_time_december`, mean `pit_pd` is **{float(pit_oot_dec_cal['expected']):.4%}** vs observed **{float(pit_oot_dec_cal['observed']):.4%}** (**{float(pit_oot_dec_cal['statistic']):+.2%}**, `boot_p={float(pit_oot_dec_cal['p_value']):.4f}`).",
        f"- **Published `capital_pd` and pre-margin `grade_pd` back-tests**: Across out-of-time mature Decembers (`{oot_min_yr}–{oot_max_yr}`, **{int(oot_cap_df['rows'].sum()):,}** rows, **{int(oot_cap_df['defaults'].sum()):,}** observed defaults vs **{float(oot_cap_df['expected_defaults_capital'].sum()):.1f}** expected under `capital_pd` and **{float(oot_cap_df['expected_defaults_pool'].sum()):.1f}** under `grade_pd`), `capital_pd` records **{oot_cap_g_red}** red grades and **{oot_cap_grn}/{len(oot_cap_df)}** green cells ({oot_cap_amb} amber, {oot_cap_red} red), while `grade_pd` records **{oot_pool_g_red}** red grades. Across all mature Decembers (`{min_yr}–{max_yr}`, **{len(bt_df)}** cells), `capital_pd` records **{all_cap_grn}** green, **{all_cap_amb}** amber, and **{all_cap_red}** red cells ({all_cap_g_red} pooled red grade).",
        f"- **Population stability**: Performing grade PSI is `{psi_g_oot['traffic_light']}` train vs OOT (**{float(psi_g_oot['value']):.4f}**) and `{psi_g_lat['traffic_light']}` train vs latest snapshot (**{float(psi_g_lat['value']):.4f}**). Behavioural score 20-point band PSI is `{psi_s_oot['traffic_light']}` vs OOT (**{float(psi_s_oot['value']):.4f}**) and `{psi_s_lat['traffic_light']}` vs latest snapshot (**{float(psi_s_lat['value']):.4f}**).",
        f"- **Margin of conservatism (`CRE36.67`, project conventions A/B/C) & `pd_final`**: Category A **+{moc_a_val:.0%}** relative (explicit data flags), Category B **+{moc_b_val:.0%}** relative (era pooling), and Category C **+{moc_c_val:.4%}** additive (one-sided 95% yearly t-interval over {int(moc_params['years_used'])} development train Decembers around LRA **{moc_params['lra']:.4%}**). Across **{int(fin_stats[0]):,}** performing `pd_final` rows, mean `capital_pd` is **{float(fin_stats[5]):.4%}** vs mean `grade_pd` **{float(fin_stats[3]):.4%}** (floored at **0.0500%**, capped at **100%**); **{d_cnt:,}** defaulted/probation rows carry grade `D` (`PD = 100%`) in `rating_grades`.",
        "",
        "## 2. Model verdict & governance (`CRE36.122–36.126`)",
        "",
        "Execution status (`PASS` in `run_log`, confirming code and data integrity checks) is separate from model approval (`pd_model_verdict`).",
        "",
        "| Criterion | Value | Threshold | Light | Verdict | Note |",
        "| --- | ---: | --- | --- | --- | --- |",
    ]
    for r in verdict_df.itertuples():
        lines.append(f"| {r.criterion} | {float(r.value):.4f} | {r.threshold} | {r.light} | {r.verdict} | {r.note} |")

    lines.extend(
        [
            "",
            "- **Governance, ownership & escalation (`CRE36.124–36.126`)**: Model Risk / Validation owns annual monitoring, external benchmark comparisons, and approval conditions; Model Development owns recalibration. Persistent out-of-time underprediction (OOT PIT gap > 20% or OOT `capital_pd` red grades >= 2 consecutive years) or OOT Gini falling below 0.30 escalates to the Model Risk Committee for recalibration or interim MoC uplift.",
            f"- **Non-judged coverage disclosure**: **{coverage['incomplete_window_rows']:,}** performing rows after `{mature_cut:%Y-%m}` (`{coverage['partial_sample_rows']:,}` partial-window sample rows + `{coverage['non_sample_rows']:,}` non-sample rows) are scored in `pd_final` but excluded from all 12-month performance tests.",
            "",
            "## 3. Discrimination (mature windows only)",
            "",
            "| Model | Split | Rows | Defaults | AUC | Gini | Loan-clustered 95% Gini CI | KS | Traffic light |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |",
        ]
    )

    model_labels = {
        "application_score": "Application score (MOB <= 24)",
        "application_score_all_book": "Application score (all performing)",
        "behavioural_score": "Behavioural score",
        "pit_pd": "PIT PD",
        "ttc_pd": "TTC PD",
    }
    for m_key, m_label in model_labels.items():
        for sp in ("train", "test", "out_of_time", "out_of_time_disjoint"):
            auc_r = get_row(f"{m_key}_auc", sp)
            gini_r = get_row(f"{m_key}_gini", sp)
            ks_r = get_row(f"{m_key}_ks", sp)
            lines.append(
                f"| {m_label} | {sp} | {int(gini_r['rows']):,} | {int(gini_r['defaults']):,} | "
                f"{float(auc_r['value']):.4f} | {float(gini_r['value']):.4f} | "
                f"[{float(gini_r['ci_lower']):.4f}, {float(gini_r['ci_upper']):.4f}] | "
                f"{float(ks_r['value']):.4f} | {gini_r['traffic_light']} |"
            )

    lines.extend(
        [
            "",
            "### Train-to-out-of-time Gini stability",
            "",
            "| Model | Train Gini | OOT Gini | Drop (pp) | OOT Disjoint Gini | Disjoint Drop (pp) | Light (OOT) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for m_key, m_label in model_labels.items():
        tr_g = float(get_row(f"{m_key}_gini", "train")["value"])
        oot_g = float(get_row(f"{m_key}_gini", "out_of_time")["value"])
        dis_g = float(get_row(f"{m_key}_gini", "out_of_time_disjoint")["value"])
        drop_r = get_row(f"{m_key}_gini_drop_train_to_oot", "train_vs_out_of_time")
        dis_drop = float(get_row(f"{m_key}_gini_drop_train_to_oot_disjoint", "train_vs_out_of_time_disjoint")["value"])
        lines.append(
            f"| {m_label} | {tr_g:.4f} | {oot_g:.4f} | {float(drop_r['value']):.2f} | {dis_g:.4f} | {dis_drop:.2f} | {drop_r['traffic_light']} |"
        )

    lines.extend(
        [
            "",
            f"![Out-of-time ROC curves](outputs/{mode}/roc_curves.png)",
            "",
            "## 4. Calibration and back-test (capital PD and pre-margin pool PD)",
            "",
            "Traffic lights apply the stricter of the one-sided Binomial / heterogeneous Poisson-binomial upper-tail test and the **Jeffreys `Beta(D+0.5, N-D+0.5)` lower-tail probability** `P(p <= PD | D, N)` (small values `< 0.01` red, `0.01–0.05` amber indicate observed defaults exceed the predicted PD).",
            "",
            f"### Out-of-time mature Decembers ({oot_min_yr}–{oot_max_yr}) by performing grade",
            "",
            "| Grade | Rows | Defaults | Obs rate | Pool PD | Pool min p | Pool light | Capital PD | Capital min p | Capital light |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
        ]
    )

    oot_by_g = (
        oot_cap_df.groupby("grade", as_index=False)
        .agg(
            rows=("rows", "sum"),
            defaults=("defaults", "sum"),
            grade_pd=("grade_pd", "max"),
            capital_pd=("capital_pd", "max"),
        )
        .assign(go=lambda d: d["grade"].astype(int))
        .sort_values("go")
    )
    for r in oot_by_g.itertuples():
        pool_r = get_row(f"oot_pool_pd_grade_{r.grade}", "oot_pool_pd")
        cap_r = get_row(f"oot_capital_pd_grade_{r.grade}", "oot_capital_pd")
        lines.append(
            f"| {r.grade} | {int(r.rows):,} | {int(r.defaults):,} | {int(r.defaults) / int(r.rows):.4%} | "
            f"{float(r.grade_pd):.4%} | {float(pool_r['value']):.4f} | {pool_r['traffic_light']} | "
            f"{float(r.capital_pd):.4%} | {float(cap_r['value']):.4f} | {cap_r['traffic_light']} |"
        )

    lines.extend(
        [
            "",
            f"### Annual heterogeneous back-test (Poisson-binomial across grade PDs, {min_yr}–{max_yr})",
            "",
            "| Year | Period | Rows | Defaults | Obs rate | Exp (pool) | Pool p | Pool light | Exp (capital) | Capital p | Capital light |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for yr, ysub in bt_df.groupby("year", sort=True):
        yr_int = int(yr)
        period = str(ysub["split_period"].iloc[0])
        n_r = int(ysub["rows"].sum())
        n_d = int(ysub["defaults"].sum())
        exp_p = float(ysub["expected_defaults_pool"].sum())
        exp_c = float(ysub["expected_defaults_capital"].sum())
        p_row = get_row(f"all_mature_pool_pd_year_{yr_int}", "all_mature_pool_pd")
        c_row = get_row(f"all_mature_capital_pd_year_{yr_int}", "all_mature_capital_pd")
        lines.append(
            f"| {yr_int} | {period} | {n_r:,} | {n_d:,} | {n_d / n_r:.4%} | {exp_p:.2f} | {float(p_row['value']):.4f} | {p_row['traffic_light']} | "
            f"{exp_c:.2f} | {float(c_row['value']):.4f} | {c_row['traffic_light']} |"
        )

    lines.extend(
        [
            "",
            f"![Back-test traffic lights heatmap](outputs/{mode}/backtest_traffic_lights.png)",
            "",
            "## 5. Stability (PSI)",
            "",
            "| Distribution | Comparison | PSI | Threshold | Traffic light |",
            "| --- | --- | ---: | --- | --- |",
            f"| Behavioural score (20-pt bands) | Train vs out-of-time | {float(psi_s_oot['value']):.4f} | < 0.10 green; 0.10-0.25 amber; > 0.25 red | {psi_s_oot['traffic_light']} |",
            f"| Behavioural score (20-pt bands) | Train vs latest snapshot | {float(psi_s_lat['value']):.4f} | < 0.10 green; 0.10-0.25 amber; > 0.25 red | {psi_s_lat['traffic_light']} |",
            f"| Master rating grades (1-15) | Train vs out-of-time | {float(psi_g_oot['value']):.4f} | < 0.10 green; 0.10-0.25 amber; > 0.25 red | {psi_g_oot['traffic_light']} |",
            f"| Master rating grades (1-15) | Train vs latest snapshot | {float(psi_g_lat['value']):.4f} | < 0.10 green; 0.10-0.25 amber; > 0.25 red | {psi_g_lat['traffic_light']} |",
            "",
            "## 6. Margin of conservatism (`CRE36.67`, project conventions) & consumer columns",
            "",
            "Categories A, B, and C are project conventions under `CRE36.67`. Final capital PD formula: `capital_pd = min(1.0, max(0.0005, grade_pd * (1 + A + B) + C))` with `margin = capital_pd - grade_pd`.",
            "",
            "| Category | Component | Type | Value | Years | Rows | Rationale |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in moc_df.itertuples():
        val_str = f"{row.value:.2%}" if row.add_on_type == "relative" else f"{row.value:.4%}"
        lines.append(
            f"| {row.category} | {row.component} | {row.add_on_type} | {val_str} | {int(row.years_used)} | {int(row.rows_used):,} | {row.rationale} |"
        )
    lines.extend(
        [
            "",
            f"`pd_final` covers **{int(fin_stats[0]):,}** performing rows: mean `pit_pd` = **{float(fin_stats[1]):.4%}**, "
            f"mean `ttc_pd` = **{float(fin_stats[2]):.4%}**, mean `grade_pd` = **{float(fin_stats[3]):.4%}**, "
            f"mean `margin` = **{float(fin_stats[4]):.4%}**, mean `capital_pd` = **{float(fin_stats[5]):.4%}** "
            f"(min = **{float(fin_stats[6]):.4%}**, max = **{float(fin_stats[7]):.4%}**).",
            "",
            "### Downstream consumer columns (Modules 3–5)",
            "",
            "- **Module 3 (LGD/EAD) & Module 5 (Basel IRB Capital)**: consume `pd_final.capital_pd` (`grade_pd` + `margin`, floored at `0.05%`, capped at `100%`), `pd_final.grade` (`1`–`15`), `pd_final.grade_pd`, and `pd_final.margin` for performing loans; and `rating_grades` (`grade = 'D'`, `PD = 1.0`) for defaulted/probation loans (`book_snapshots.default_status_adjusted IN ('in_default', 'in_probation')`).",
            "- **Module 4 (IFRS 9 ECL)**: consumes `pd_final.pit_pd` (12-month current-economy PIT PD without Basel floors or margins) together with `pit_pd_model` (macroeconomic scenario coefficients and transformations for forward-looking probability-weighted ECL).",
            "- **Grade assignment input**: `pd_final.ttc_pd` is the intermediate Step 2.4 borrower rank-order PD used to assign grades `1`–`15`.",
            "",
            "## 7. Low-default grades (Pluto-Tasche 90% independent one-period benchmark)",
            "",
        ]
    )
    if ld_df.empty:
        lines.append(f"No performing grades have fewer than {LOW_DEFAULT_THRESHOLD} defaults pooled across mature Decembers.")
    else:
        lines.extend(
            [
                "These bounds treat pooled multi-year December snapshots as an independent one-period sample and are reported as a sensitivity benchmark alongside calibrated `grade_pd` and `capital_pd`.",
                "",
                "| Grade | Pooled Dec rows | Defaults | Obs rate | Grade PD | Capital PD | Cum. rows (k..15) | Cum. defaults (k..15) | Pluto-Tasche 90% UB |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in ld_df.itertuples():
            lines.append(
                f"| {row.grade} | {int(row.rows):,} | {int(row.defaults):,} | {row.observed_rate:.4%} | "
                f"{row.grade_pd:.4%} | {row.capital_pd:.4%} | {int(row.cumulative_rows):,} | "
                f"{int(row.cumulative_defaults):,} | {row.pluto_tasche_90_ub:.4%} |"
            )

    lines.extend(
        [
            "",
            "## 8. Limitations",
            "",
            f"- **External data proxy (`CRE36.80–82`)**: Public Fannie Mae residential mortgage performance is used as a proxy for an internal bank portfolio; regulatory use requires documenting portfolio comparability with internal data as primary evidence.",
            f"- **Restated origination fields (`origination_restatements`)**: Kept application scorecard fields carry **{moc_params['restated_app_events']:,}** post-delivery loan-field restatement events across **{moc_params['full_pop_loans']:,}** full-population loans without loan-level correction dates, so approval-time provenance cannot be proved from this extract alone.",
            f"- **Macroeconomic release-vintage approximation**: `economy_monthly` and `state_house_prices_monthly` are built from single-extract FRED/FHFA series with a 1-month publication lag (`t - 1m` in `loan_month_features`) rather than point-in-time initial-release vintage archives.",
            f"- **Pooled model across underwriting eras and out-of-time PIT shortfall**: One scorecard and calibration spans 2000–2020 cohorts (Category B MoC); mature out-of-time PIT PD underpredicts observed defaults by **{float(pit_oot_cal['statistic']):+.2%}** overall (**{float(pit_oot_dec_cal['statistic']):+.2%}** in Decembers), while flat TTC `capital_pd` flags red during historical downturn years.",
            f"- **Incomplete 12-month follow-up window**: **{coverage['incomplete_window_rows']:,}** performing rows after `{mature_cut:%Y-%m}` as of `data_cut_month = {cut_month}` are scored in `pd_final` and excluded from all outcome evaluations.",
            "",
            "## 9. Regulation cited",
            "",
            "- **Basel Framework `CRE32.58`**: 0.05% PD floor for residential mortgage exposures.",
            "- **Basel Framework `CRE36.67`**: Margin of conservatism for data deficiencies, methodological choices, and estimation error (Categories A/B/C are project conventions).",
            "- **Basel Framework `CRE36.80–82`**: External data linkage and minimum 5-year historical observation period for retail PD long-run average estimation.",
            "- **Basel Framework `CRE36.122–36.126`**: Ongoing model validation, discrimination, back-testing, stability, and governance escalation.",
            "- **IFRS 9 `5.5.17`, `B5.5.37`, `B5.5.52`**: Unbiased probability-weighted forward-looking ECL measurement and 90-days-past-due default presumption.",
            "",
            "## 10. Module 2 execution log (`run_log`)",
            "",
            "| Step | Script | Checks passed / total | Warnings | Status |",
            "| --- | --- | ---: | ---: | --- |",
        ]
    )
    for step, script, passed, total, warns in run_rows:
        status = "PASS (with warnings)" if int(passed) == int(total) and int(warns) > 0 else (
            "PASS" if int(passed) == int(total) else "FAIL"
        )
        lines.append(f"| {step} | `{script}` | {int(passed)} / {int(total)} | {int(warns)} | {status} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # Run Step 2.7 validation tests, write DuckDB validation tables/pd_final/pd_model_verdict, and export artifacts
    # Commit inside one transaction only if every check passes, then export disk files after COMMIT
    args = parse_args()
    checks = Checks()
    cut_month = settings()["data"]["data_cut_month"]
    cut_date = date.fromisoformat(cut_month + "-01")
    pd_floor = float(regulatory_parameters()["pd_floor"]["value"])
    mode = "sample" if args.sample else "full"
    output_dir = MODULE_DIR / "outputs" / mode
    report_path = MODULE_DIR / f"pd_validation_report_{mode}.md"

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            dev_cut = pd_common.development_cut(con)
            mature_cut = pd_common.mature_cutoff_date()
            moc_df, moc_params, moc_results = compute_margin_of_conservatism(con, pd_floor, dev_cut, mature_cut)
            disc_rows, disc_results, coverage = compute_discrimination(con, mature_cut)
            bt_df, bt_summaries, cal_results = compute_calibration_and_backtest(con, dev_cut, moc_params)
            stab_results, stab_raw = compute_stability(con, cut_date)
            fin_stats = build_pd_final(con, moc_params, cut_date)
            moc_results.append(
                {
                    "area": "margin_of_conservatism",
                    "test": "capital_pd_mean",
                    "scope": "performing_book",
                    "value": fin_stats["mean_capital_pd"],
                    "threshold": f"in [{pd_floor:.4f}, 1.0000] and >= grade_pd",
                    "traffic_light": "green",
                    "note": (
                        f"rows={fin_stats['rows']:,}, mean_grade_pd={fin_stats['mean_grade_pd']:.6f}, "
                        f"mean_margin={fin_stats['mean_margin']:.6f}, mean_capital_pd={fin_stats['mean_capital_pd']:.6f}, "
                        f"floored={fin_stats['floored_share']:.2%}, capped={fin_stats['capped_share']:.2%}"
                    ),
                    "rows": fin_stats["rows"],
                    "defaults": None,
                    "ci_lower": fin_stats["min_capital_pd"],
                    "ci_upper": fin_stats["max_capital_pd"],
                }
            )
            ld_df, ld_results = compute_low_default_estimates(con, moc_params)
            verdict_df = compute_model_verdict(con, disc_rows, bt_summaries, stab_raw, moc_params)

            val_df = pd.DataFrame(disc_results + cal_results + stab_results + moc_results + ld_results)
            write_validation_tables(con, val_df, bt_df, moc_df, ld_df, verdict_df)

            pit_oot = next(r for r in disc_rows if r["model"] == "pit_pd" and r["split"] == "out_of_time")
            pit_dis = next(r for r in disc_rows if r["model"] == "pit_pd" and r["split"] == "out_of_time_disjoint")
            beh_oot = next(r for r in disc_rows if r["model"] == "behavioural_score" and r["split"] == "out_of_time")
            ttc_oot = next(r for r in disc_rows if r["model"] == "ttc_pd" and r["split"] == "out_of_time")
            app_oot = next(r for r in disc_rows if r["model"] == "application_score" and r["split"] == "out_of_time")
            oot_cap = bt_summaries["oot_capital"]
            oot_pool = bt_summaries["oot_pool"]
            all_cap = bt_summaries["all_capital"]
            ov_row = verdict_df.loc[verdict_df["criterion"] == "overall_model_verdict"].iloc[0]

            print(
                f"Database: {mode} (data_cut_month={cut_month}, dev_cut={dev_cut:%Y-%m}, mature_cut={mature_cut:%Y-%m})"
            )
            print(
                f"  mature OOT Gini: pit_pd={pit_oot['gini']:.4f} (disjoint={pit_dis['gini']:.4f}, KS={pit_oot['ks']:.4f}), "
                f"behavioural={beh_oot['gini']:.4f} (KS={beh_oot['ks']:.4f}), ttc_pd={ttc_oot['gini']:.4f}, "
                f"application(MOB<=24)={app_oot['gini']:.4f}"
            )
            print(
                f"  OOT mature Dec back-test ({oot_cap['total_rows']:,} rows, {oot_cap['total_defaults']:,} obs): "
                f"capital_pd exp={oot_cap['expected_defaults']:.1f} (red grades={oot_cap['g_red']}, cells={oot_cap['cell_red']}/{oot_cap['cell_tot']}); "
                f"pool_pd exp={oot_pool['expected_defaults']:.1f} (red grades={oot_pool['g_red']}, cells={oot_pool['cell_red']}/{oot_pool['cell_tot']})"
            )
            print(
                f"  all-years mature Dec back-test ({all_cap['cell_tot']:,} cells, capital_pd): "
                f"green={all_cap['cell_grn']:,}, amber={all_cap['cell_amb']:,}, red={all_cap['cell_red']:,}"
            )
            print(
                f"  stability PSI: score OOT={stab_raw['psi_score_oot']:.4f}, latest={stab_raw['psi_score_lat']:.4f}; "
                f"grade OOT={stab_raw['psi_grade_oot']:.4f}, latest={stab_raw['psi_grade_lat']:.4f}"
            )
            print(
                f"  MoC & pd_final ({fin_stats['rows']:,} rows; {coverage['incomplete_window_rows']:,} incomplete-window scored, not judged): "
                f"A=+{moc_params['moc_a']:.0%}, B=+{moc_params['moc_b']:.0%}, C=+{moc_params['moc_c']:.4%} (yearly t); "
                f"mean grade_pd={fin_stats['mean_grade_pd']:.4%} -> capital_pd={fin_stats['mean_capital_pd']:.4%}"
            )
            print(f"  low-default grades (< {LOW_DEFAULT_THRESHOLD} defaults pooled): {len(ld_df)}")
            print(f"  model verdict: {ov_row['verdict']} ({ov_row['light']}) — {ov_row['note']}")

            run_checks(
                con,
                checks,
                args.sample,
                disc_rows,
                bt_df,
                bt_summaries,
                stab_raw,
                moc_params,
                ld_df,
                verdict_df,
                cut_date,
                dev_cut,
                mature_cut,
            )
            checks.finish()
            record_run(con, "2.7", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")

        output_dir.mkdir(parents=True, exist_ok=True)
        val_csv = output_dir / "pd_validation_results.csv"
        bt_csv = output_dir / "grade_backtest.csv"
        moc_csv = output_dir / "margin_of_conservatism.csv"
        ld_csv = output_dir / "low_default_estimates.csv"
        verdict_csv = output_dir / "pd_model_verdict.csv"
        roc_png = output_dir / "roc_curves.png"
        bt_png = output_dir / "backtest_traffic_lights.png"

        val_df.to_csv(val_csv, index=False)
        bt_df.to_csv(bt_csv, index=False)
        moc_df.to_csv(moc_csv, index=False)
        ld_df.to_csv(ld_csv, index=False)
        verdict_df.to_csv(verdict_csv, index=False)
        write_roc_chart(con, disc_rows, mature_cut, roc_png)
        write_backtest_heatmap(bt_df, bt_png)
        write_validation_report(con, args.sample, cut_month, dev_cut, mature_cut, moc_params, coverage, report_path)

        print(
            f"Wrote outputs to {output_dir.relative_to(REPO_ROOT)} and {report_path.relative_to(REPO_ROOT)}"
        )
        print(
            f"record_run: step=2.7, script={Path(__file__).name}, "
            f"database={mode}, checks={checks.passed}/{checks.total}"
        )
    finally:
        con.close()


if __name__ == "__main__":
    main()
