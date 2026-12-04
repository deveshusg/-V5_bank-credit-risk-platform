from datetime import date
import math
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
PD_DIR = REPO_ROOT / "residential_mortgages" / "2_probability_of_default"
for p in (str(REPO_ROOT), str(PD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pd_common
from residential_mortgages.shared import settings

BOOT_DRAWS = 400
BOOT_SEED = 42
DEFAULT_WORKOUT_MATURITY_MONTHS = 36
MAX_EXACT_BOOT_ROWS = 200_000
HASH_BOOT_CLUSTERS = 2000


def monthly_rate(annual_rate_pct: float, add_spread_pct: float = 0.0) -> float:
    # Convert an annual percentage note rate plus optional spread to a monthly rate
    # Divide the combined annual percentage rate by 1200 to match monthly mortgage compounding
    return (float(annual_rate_pct) + float(add_spread_pct)) / 1200.0


def discount_factor(annual_rate_pct: float, months: int | float, add_spread_pct: float = 0.0) -> float:
    # Compute the single-period present-value discount factor over whole months
    # Raise (1 + monthly_rate) to the negative non-negative whole-month count
    m = max(int(round(float(months))), 0)
    r_m = monthly_rate(annual_rate_pct, add_spread_pct)
    return (1.0 + r_m) ** (-m)


def present_value(
    cash_flow: float,
    annual_rate_pct: float,
    months: int | float,
    add_spread_pct: float = 0.0,
) -> float:
    # Discount a cash flow from disposition or cure back to the default month
    # Multiply the nominal cash flow by the whole-month contractual discount factor
    return float(cash_flow) * discount_factor(annual_rate_pct, months, add_spread_pct)


def deferred_balance_lost_interest_pv(
    deferred_balance: float,
    annual_rate_pct: float,
    remaining_months: int | float,
    months_to_cure: int | float = 0,
    add_spread_pct: float = 0.0,
) -> float:
    # Compute the present value of lost interest on an interest-free deferred balance
    # Value the foregone monthly coupon annuity over remaining term and discount from cure to default
    bal = float(deferred_balance)
    if bal <= 0.0:
        return 0.0
    rem = max(int(round(float(remaining_months))), 0)
    m_cure = max(int(round(float(months_to_cure))), 0)
    r_m = monthly_rate(annual_rate_pct, add_spread_pct)
    pv_at_cure = bal * (1.0 - (1.0 + r_m) ** (-rem))
    return pv_at_cure * ((1.0 + r_m) ** (-m_cure))


def chain_ladder_factors(triangle: pd.DataFrame) -> tuple[dict[int, float], dict[int, float]]:
    # Compute volume-weighted age-to-age development factors and CDFs from a cumulative triangle
    # Sum adjacent observed period pairs across origin rows and multiply backwards for cumulative factors
    cols = sorted(int(c) for c in triangle.columns)
    if not cols:
        return {}, {}
    tri = triangle[cols]
    link_factors: dict[int, float] = {}
    for idx in range(len(cols) - 1):
        c_curr = cols[idx]
        c_next = cols[idx + 1]
        pair = tri[[c_curr, c_next]].dropna()
        denom = float(pair[c_curr].sum()) if not pair.empty else 0.0
        numer = float(pair[c_next].sum()) if not pair.empty else 0.0
        link_factors[c_curr] = (numer / denom) if denom > 0.0 else 1.0
    link_factors[cols[-1]] = 1.0

    cdf: dict[int, float] = {}
    running = 1.0
    for c in reversed(cols):
        running *= link_factors[c]
        cdf[c] = running
    return link_factors, cdf


def development_default_cut(
    con: duckdb.DuckDBPyConnection,
    table_name: str = "model_sample_lgd",
    date_col: str = "default_month",
) -> date:
    # Return the latest default month present in the development train split
    # Query MAX(default_month) where split = 'train' and raise ValueError if empty
    row = con.execute(f"SELECT MAX({date_col}) FROM {table_name} WHERE split = 'train'").fetchone()
    if not row or row[0] is None:
        raise ValueError(f"{table_name} contains no train rows for {date_col}")
    val = row[0]
    return val if isinstance(val, date) else date.fromisoformat(str(val)[:10])


def mature_lgd_cutoff_date(
    cut_month: str | None = None,
    workout_months: int = DEFAULT_WORKOUT_MATURITY_MONTHS,
) -> date:
    # Return the latest default month whose workout maturity window completes by data_cut_month
    # Subtract workout_months from settings data_cut_month using pd_common.add_months
    cfg = settings()
    cut_str = cut_month or cfg["data"]["data_cut_month"]
    cut_d = date.fromisoformat(cut_str + "-01")
    return pd_common.add_months(cut_d, -int(workout_months))


def development_train_filter_sql(
    dev_cut: date,
    date_col: str = "default_month",
    split_col: str = "split",
) -> str:
    # Build the SQL predicate selecting development train episodes up to the last train default month
    # Constrain both split = 'train' and default_month <= dev_cut
    return f"({split_col} = 'train' AND {date_col} <= DATE '{dev_cut}')"


def mature_lgd_filter_sql(
    mature_cut: date,
    date_col: str = "default_month",
) -> str:
    # Build the SQL predicate restricting LGD back-tests to mature closed default cohorts
    # Compare default_month against mature_cut using a typed DATE literal
    return f"({date_col} <= DATE '{mature_cut}')"


def check_glm_fit_valid(model, x_mat: np.ndarray | pd.DataFrame | None = None) -> None:
    # Verify that a fitted statsmodels GLM Binomial object converged with finite parameters and full rank
    # Check matrix rank, model.converged flag, and finiteness of params, bse, and pvalues
    if x_mat is not None:
        arr = np.asarray(x_mat, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite entries in GLM design matrix")
        if np.linalg.matrix_rank(arr) < arr.shape[1]:
            raise ValueError("Singular (rank-deficient) GLM design matrix")
    if not bool(getattr(model, "converged", False)):
        raise ValueError("GLM fit did not converge")
    for attr in ("params", "bse", "pvalues"):
        vals = np.asarray(getattr(model, attr), dtype=float)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"GLM fit produced non-finite {attr}")


def _weighted_spearman(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    # Compute tie-adjusted weighted Spearman rank correlation across positive-weight rows
    # Compute weighted mid-ranks for x and y separately and return weighted Pearson correlation
    mask = weights > 0.0
    xv = x[mask]
    yv = y[mask]
    wv = weights[mask]
    tot = float(wv.sum())
    if tot <= 1.0 or len(xv) <= 1:
        return float("nan")

    def midranks(vals: np.ndarray, w: np.ndarray) -> np.ndarray:
        # Compute exact weighted mid-ranks for sorted unique values
        # Map each value back to its cumulative lower weight plus half of its tied weight
        uniq, inv = np.unique(vals, return_inverse=True)
        w_u = np.bincount(inv, weights=w, minlength=len(uniq))
        cum_below = np.concatenate([[0.0], np.cumsum(w_u[:-1])])
        r_u = cum_below + (w_u + 1.0) / 2.0
        return r_u[inv]

    rx = midranks(xv, wv)
    ry = midranks(yv, wv)
    mean_r = (tot + 1.0) / 2.0
    dx = rx - mean_r
    dy = ry - mean_r
    vx = float(np.sum(wv * dx * dx))
    vy = float(np.sum(wv * dy * dy))
    denom = math.sqrt(vx * vy)
    return float(np.sum(wv * dx * dy) / denom) if denom > 0.0 else float("nan")


def _weighted_auc(y_true: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    # Compute weighted ROC AUC over binary outcomes and continuous cure probabilities
    # Sort unique score levels ascending and accumulate concordant plus half-tied weighted pairs
    mask = weights > 0.0
    yt = y_true[mask]
    sc = scores[mask]
    wt = weights[mask]
    pos_w = wt * yt
    neg_w = wt * (1.0 - yt)
    tot_pos = float(pos_w.sum())
    tot_neg = float(neg_w.sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return float("nan")
    uniq, inv = np.unique(sc, return_inverse=True)
    pos_s = np.bincount(inv, weights=pos_w, minlength=len(uniq))
    neg_s = np.bincount(inv, weights=neg_w, minlength=len(uniq))
    neg_below = np.concatenate([[0.0], np.cumsum(neg_s[:-1])])
    concordant = float(np.sum(pos_s * (neg_below + 0.5 * neg_s)))
    return concordant / (tot_pos * tot_neg)


def loan_bootstrap_lgd_metrics(
    loan_ids: np.ndarray | pd.Series,
    pred: np.ndarray | pd.Series,
    realised: np.ndarray | pd.Series,
    is_cure: np.ndarray | pd.Series | None = None,
    p_cure: np.ndarray | pd.Series | None = None,
    n_boot: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> dict:
    # Compute point estimates and loan-clustered 95% bootstrap intervals for LGD back-test metrics
    # Resample whole loans (or hash-bucketed loan clusters when huge) to account for repeat defaults
    lids = np.asarray(loan_ids)
    pr = np.asarray(pred, dtype=float)
    re = np.asarray(realised, dtype=float)
    n_rows = len(lids)
    if n_rows == 0:
        return {
            "rows": 0,
            "loans": 0,
            "mean_pred": float("nan"),
            "mean_realised": float("nan"),
            "abs_diff": float("nan"),
            "rel_diff": float("nan"),
            "abs_diff_ci_lo": float("nan"),
            "abs_diff_ci_hi": float("nan"),
            "spearman_r": float("nan"),
            "spearman_ci_lo": float("nan"),
            "spearman_ci_hi": float("nan"),
            "cure_auc": float("nan"),
            "cure_auc_ci_lo": float("nan"),
            "cure_auc_ci_hi": float("nan"),
        }

    uniq_loans, loan_inv = np.unique(lids, return_inverse=True)
    n_loans = len(uniq_loans)
    has_auc = is_cure is not None and p_cure is not None
    if has_auc:
        yc = np.asarray(is_cure, dtype=float)
        pc = np.asarray(p_cure, dtype=float)
    else:
        yc = None
        pc = None

    mean_pred = float(np.mean(pr))
    mean_real = float(np.mean(re))
    abs_diff = mean_pred - mean_real
    rel_diff = (abs_diff / mean_real) if mean_real > 0.0 else float("nan")
    rho_pt = float(spearmanr(pr, re).statistic) if len(np.unique(pr)) > 1 and len(np.unique(re)) > 1 else float("nan")
    if has_auc and np.sum(yc == 1.0) > 0 and np.sum(yc == 0.0) > 0:
        u_stat, _ = mannwhitneyu(pc[yc == 1.0], pc[yc == 0.0], alternative="greater")
        auc_pt = float(u_stat) / float(np.sum(yc == 1.0) * np.sum(yc == 0.0))
    else:
        auc_pt = float("nan")

    # Collapse huge datasets into deterministic loan-hash clusters and quantile-binned ranks for speed
    # Keep exact whole-loan resampling whenever n_rows <= MAX_EXACT_BOOT_ROWS
    if n_rows <= MAX_EXACT_BOOT_ROWS:
        cluster_inv = loan_inv
        n_clusters = n_loans
        pr_boot, re_boot = pr, re
        pc_boot = pc
    else:
        cluster_ids = np.array([hash(str(lid)) % HASH_BOOT_CLUSTERS for lid in lids], dtype=np.int64)
        _, cluster_inv = np.unique(cluster_ids, return_inverse=True)
        n_clusters = int(cluster_inv.max()) + 1
        pr_q = np.quantile(pr, np.linspace(0.0, 1.0, 501))
        re_q = np.quantile(re, np.linspace(0.0, 1.0, 501))
        pr_boot = np.searchsorted(np.unique(pr_q), pr, side="left").astype(float)
        re_boot = np.searchsorted(np.unique(re_q), re, side="left").astype(float)
        if has_auc:
            pc_q = np.quantile(pc, np.linspace(0.0, 1.0, 501))
            pc_boot = np.searchsorted(np.unique(pc_q), pc, side="left").astype(float)
        else:
            pc_boot = None

    cl_n = np.bincount(cluster_inv, minlength=n_clusters).astype(float)
    cl_pr = np.bincount(cluster_inv, weights=pr, minlength=n_clusters)
    cl_re = np.bincount(cluster_inv, weights=re, minlength=n_clusters)

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=float)
    boot_rhos = np.full(n_boot, np.nan, dtype=float)
    boot_aucs = np.full(n_boot, np.nan, dtype=float)
    for b in range(n_boot):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        cw = np.bincount(draw, minlength=n_clusters).astype(float)
        tot_w = float(np.dot(cw, cl_n))
        boot_diffs[b] = float(np.dot(cw, cl_pr) - np.dot(cw, cl_re)) / tot_w
        rw = cw[cluster_inv]
        boot_rhos[b] = _weighted_spearman(pr_boot, re_boot, rw)
        if has_auc and pc_boot is not None:
            boot_aucs[b] = _weighted_auc(yc, pc_boot, rw)

    def _ci(arr: np.ndarray) -> tuple[float, float]:
        # Compute 2.5th and 97.5th percentiles over finite bootstrap draws
        # Return (nan, nan) if no valid finite draws were produced
        fin = arr[np.isfinite(arr)]
        if len(fin) == 0:
            return float("nan"), float("nan")
        return float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))

    diff_lo, diff_hi = _ci(boot_diffs)
    rho_lo, rho_hi = _ci(boot_rhos)
    auc_lo, auc_hi = _ci(boot_aucs)
    return {
        "rows": n_rows,
        "loans": n_loans,
        "mean_pred": mean_pred,
        "mean_realised": mean_real,
        "abs_diff": abs_diff,
        "rel_diff": rel_diff,
        "abs_diff_ci_lo": diff_lo,
        "abs_diff_ci_hi": diff_hi,
        "spearman_r": rho_pt,
        "spearman_ci_lo": rho_lo,
        "spearman_ci_hi": rho_hi,
        "cure_auc": auc_pt,
        "cure_auc_ci_lo": auc_lo,
        "cure_auc_ci_hi": auc_hi,
    }


def test_discounting_known() -> tuple[bool, str]:
    # Verify monthly discounting and deferred-balance lost-interest PV against closed-form values
    # Compare helper outputs against explicit hand-calculated sums within 1e-10
    pv_base = present_value(12000.0, 6.0, 12)
    exp_base = 12000.0 / (1.005 ** 12)
    pv_plus5 = present_value(12000.0, 6.0, 12, add_spread_pct=5.0)
    exp_plus5 = 12000.0 / ((1.0 + 11.0 / 1200.0) ** 12)

    pv_def = deferred_balance_lost_interest_pv(10000.0, 6.0, remaining_months=12, months_to_cure=6)
    explicit_coupons = sum((10000.0 * 0.005) / (1.005 ** (6 + k)) for k in range(1, 13))
    ok = (
        abs(pv_base - exp_base) < 1e-10
        and abs(pv_plus5 - exp_plus5) < 1e-10
        and abs(pv_def - explicit_coupons) < 1e-10
    )
    return ok, f"pv_base={pv_base:.4f} (exp {exp_base:.4f}), pv_def={pv_def:.4f} (exp {explicit_coupons:.4f})"


def test_chain_ladder_known() -> tuple[bool, str]:
    # Verify chain_ladder_factors on a hand-made 3x3 cumulative loss triangle
    # Compare link factors 1.5 and 1.2 and CDFs 1.8 and 1.2 within 1e-12
    tri = pd.DataFrame(
        {
            1: [100.0, 200.0, 150.0],
            2: [150.0, 300.0, np.nan],
            3: [180.0, np.nan, np.nan],
        },
        index=[2018, 2019, 2020],
    )
    links, cdfs = chain_ladder_factors(tri)
    ok = (
        abs(links[1] - 1.5) < 1e-12
        and abs(links[2] - 1.2) < 1e-12
        and abs(links[3] - 1.0) < 1e-12
        and abs(cdfs[1] - 1.8) < 1e-12
        and abs(cdfs[2] - 1.2) < 1e-12
        and abs(cdfs[3] - 1.0) < 1e-12
    )
    return ok, f"f1={links[1]:.4f}, f2={links[2]:.4f}, cdf1={cdfs[1]:.4f}, cdf2={cdfs[2]:.4f}"


def test_loan_bootstrap_known() -> tuple[bool, str]:
    # Verify loan_bootstrap_lgd_metrics produces deterministic loan-clustered 95% intervals
    # Build 40 loans with two episodes each and check intervals bracket point estimates
    lids = np.repeat([f"L{i:02d}" for i in range(40)], 2)
    is_cure = np.repeat([1 if i < 25 else 0 for i in range(40)], 2)
    p_cure = np.repeat([0.85 - 0.01 * i if i < 25 else 0.30 - 0.01 * (i - 25) for i in range(40)], 2)
    realised = np.repeat([0.0 if i < 25 else 0.40 + 0.02 * (i - 25) for i in range(40)], 2)
    pred = (1.0 - p_cure) * 0.50
    r1 = loan_bootstrap_lgd_metrics(lids, pred, realised, is_cure=is_cure, p_cure=p_cure, n_boot=200, seed=42)
    r2 = loan_bootstrap_lgd_metrics(lids, pred, realised, is_cure=is_cure, p_cure=p_cure, n_boot=200, seed=42)
    ok = (
        r1["loans"] == 40
        and r1["rows"] == 80
        and r1["abs_diff_ci_lo"] <= r1["abs_diff"] <= r1["abs_diff_ci_hi"]
        and r1["spearman_ci_lo"] <= r1["spearman_r"] <= r1["spearman_ci_hi"]
        and r1["cure_auc_ci_lo"] <= r1["cure_auc"] <= r1["cure_auc_ci_hi"]
        and abs(r1["spearman_ci_lo"] - r2["spearman_ci_lo"]) < 1e-12
    )
    return ok, (
        f"diff={r1['abs_diff']:+.4f} [{r1['abs_diff_ci_lo']:+.4f}, {r1['abs_diff_ci_hi']:+.4f}], "
        f"rho={r1['spearman_r']:.4f}, auc={r1['cure_auc']:.4f}"
    )


def test_mature_dev_filters_known() -> tuple[bool, str]:
    # Verify mature and development LGD date filters on an in-memory DuckDB episode table
    # Check 36-month maturity cutoff 2022-12-01 and development train cutoff filtering
    mat_cut = mature_lgd_cutoff_date("2025-12", 36)
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE tmp_ep AS
        SELECT * FROM (VALUES
            ('train', DATE '2021-11-01'),
            ('train', DATE '2022-01-01'),
            ('test', DATE '2021-10-01'),
            ('out_of_time', DATE '2022-12-01'),
            ('out_of_time', DATE '2023-01-01')
        ) t(split, default_month)
        """
    )
    dev_sql = development_train_filter_sql(date(2021, 11, 1))
    mat_sql = mature_lgd_filter_sql(mat_cut)
    dev_cnt = int(con.execute(f"SELECT COUNT(*) FROM tmp_ep WHERE {dev_sql}").fetchone()[0])
    mat_cnt = int(con.execute(f"SELECT COUNT(*) FROM tmp_ep WHERE {mat_sql}").fetchone()[0])
    con.close()
    ok = mat_cut == date(2022, 12, 1) and dev_cnt == 1 and mat_cnt == 4
    return ok, f"mat_cut={mat_cut}, dev_cnt={dev_cnt} (exp 1), mat_cnt={mat_cnt} (exp 4)"


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Execute all known-answer self-tests for Module 3 shared helpers
    # Return (name, passed, detail) tuples ready for Checks.add registration
    tests = [
        ("self_test_discounting", test_discounting_known),
        ("self_test_chain_ladder", test_chain_ladder_known),
        ("self_test_loan_bootstrap", test_loan_bootstrap_known),
        ("self_test_mature_dev_filters", test_mature_dev_filters_known),
    ]
    return [(name, *fn()) for name, fn in tests]
