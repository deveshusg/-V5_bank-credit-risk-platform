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
from scipy.special import expit
import statsmodels.api as sm

import pd_common
from residential_mortgages.shared import (
    Checks,
    check_matches_recompute,
    connect,
    record_run,
    settings,
)

MAX_PVAL = 0.05
COEF_TOLERANCE = 1e-6
PD_RECOMPUTE_TOLERANCE = 1e-12
TRAIN_CALIB_REL_TOL = 0.02
OOS_CALIB_REL_WARN = 0.20
YEARLY_CORR_WARN = 0.50
FALLBACK_MONTH_WARN_SHARE = 0.01

# Candidate macro drivers with expected sign (+1 raises PD, -1 lowers PD) and IFRS 9 metadata
# A wrong sign or clustered p > 0.05 triggers term removal, refit, and a warning
ECON_TERMS = [
    {
        "term": "unemployment_change_12m",
        "expected_sign": 1,
        "macro_series": "economy_monthly.unemployment_known_pct",
        "transformation": "unemployment_known_pct(t - 1m) - unemployment_known_pct(t - 13m) [pp]; fallback to score_only if NULL",
    },
    {
        "term": "state_hpi_change_12m",
        "expected_sign": -1,
        "macro_series": "state_house_prices_monthly.house_price_index_known_sa",
        "transformation": "house_price_index_known_sa(t - 1m) / house_price_index_known_sa(t - 13m) - 1 [fraction]; fallback to score_only if NULL",
    },
]
ECON_TERM_META = {spec["term"]: spec for spec in ECON_TERMS}


def parse_args() -> argparse.Namespace:
    # Choose whether to run against the sample database or the full database
    # Configure an ArgumentParser with the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 2.3 point-in-time PD calibration")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def fit_clustered_logit(
    df: pd.DataFrame,
    cols: list[str],
    cluster_col: str = "loan_id",
):
    # Fit a loan-clustered statsmodels Logit model and validate convergence and matrix rank
    # Reject singular designs, non-converged optimizations, or non-finite estimates via pd_common
    x_mat = sm.add_constant(df[cols], has_constant="add")
    y = df["is_default"].to_numpy(dtype=float)
    groups = df[cluster_col].to_numpy()
    model = sm.Logit(y, x_mat).fit(disp=False, cov_type="cluster", cov_kwds={"groups": groups})
    pd_common.check_logit_fit_valid(model, x_mat)
    return model


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Run hand-made known-answer tests for score log-odds, MLE solvers, fit safety, and macro fallback
    # Verify exact closed-form 2-cell MLE, 600/620 scorecard odds, and NULL-macro score-only fallback
    results = []

    scores = np.array([600.0, 620.0])
    lo = pd_common.score_logodds_py(scores)
    exp_lo = np.array([-math.log(30.0), math.log(2.0) - math.log(30.0)])
    # With a = -2*ln(30) and b = -1, logit(PD) equals -ln(30) at 600 (PD=1/31) and -ln(60) at 620 (PD=1/61)
    # Check both shifted log-odds coordinates and inverse-logit PDs within 1e-12
    pds = expit(-2.0 * math.log(30.0) - 1.0 * lo)
    exp_pds = np.array([1.0 / 31.0, 1.0 / 61.0])
    ok_odds = bool(np.max(np.abs(lo - exp_lo)) < 1e-12 and np.max(np.abs(pds - exp_pds)) < 1e-12)
    results.append(
        (
            "self_test_score_logodds_and_pd",
            ok_odds,
            f"pd_600={pds[0]:.6f} (exp {exp_pds[0]:.6f}), pd_620={pds[1]:.6f} (exp {exp_pds[1]:.6f})",
        )
    )

    # Exact closed-form MLE on two covariate groups: x=0 has 1/10 defaults, x=1 has 2/10 defaults
    # Exact solution is intercept = ln(1/9) and slope = ln((2/8) / (1/9)) = ln(9/4)
    x_toy = np.array([0.0] * 10 + [1.0] * 10)
    y_toy = np.array([1] + [0] * 9 + [1] * 2 + [0] * 8, dtype=float)
    design_toy = sm.add_constant(x_toy, has_constant="add")
    sm_fit = sm.Logit(y_toy, design_toy).fit(disp=False)
    pd_common.check_logit_fit_valid(sm_fit, design_toy)
    glm_fit = sm.GLM(y_toy, design_toy, family=sm.families.Binomial()).fit()
    exact_beta = np.array([math.log(1.0 / 9.0), math.log(9.0 / 4.0)])
    diff_sm = float(np.max(np.abs(sm_fit.params - exact_beta)))
    diff_glm = float(np.max(np.abs(glm_fit.params - exact_beta)))
    results.append(
        (
            "self_test_logit_closed_form_mle",
            diff_sm < 1e-10 and diff_glm < 1e-10,
            f"max_diff_logit={diff_sm:.2e}, max_diff_glm={diff_glm:.2e}",
        )
    )

    ok_safety, detail_safety = pd_common.test_logit_fit_safety_known()
    results.append(("self_test_logit_fit_safety", ok_safety, detail_safety))

    # Verify missing kept macro driver uses score-only fallback PD rather than zero imputation
    # Compare non-missing and missing macro rows against exact expit values
    lo_fb = np.array([-3.4, -3.4])
    hpi_fb = np.array([0.05, np.nan])
    so_pd = expit(-6.8 - 1.0 * lo_fb)
    ec_pd = np.where(np.isnan(hpi_fb), so_pd, expit(-6.7 - 1.0 * lo_fb - 5.0 * np.nan_to_num(hpi_fb)))
    exp_ec_0 = float(expit(-6.7 - 1.0 * (-3.4) - 5.0 * 0.05))
    exp_ec_1 = float(so_pd[1])
    ok_fb = abs(float(ec_pd[0]) - exp_ec_0) < 1e-12 and abs(float(ec_pd[1]) - exp_ec_1) < 1e-12
    results.append(
        (
            "self_test_missing_macro_fallback",
            ok_fb,
            f"complete_pd={ec_pd[0]:.6f} (exp {exp_ec_0:.6f}), fallback_pd={ec_pd[1]:.6f} (exp {exp_ec_1:.6f})",
        )
    )
    return results


def stage_macro_lookup(con, cut_date: date) -> None:
    # Build a small snapshot-month by state macro lookup table matching loan_month_features timing
    # Compute 12-month changes from known-at series one month before each snapshot_month
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE pit_macro_lookup AS
        WITH months AS (
            SELECT DISTINCT snapshot_month
            FROM behavioural_scores
            WHERE snapshot_month <= DATE '{cut_date}'
        ),
        states AS (
            SELECT DISTINCT state
            FROM state_house_prices_monthly
        )
        SELECT m.snapshot_month,
               s.state AS index_state,
               (e.unemployment_known_pct - e12.unemployment_known_pct)::DOUBLE AS unemployment_change_12m,
               (h.house_price_index_known_sa / h12.house_price_index_known_sa - 1.0)::DOUBLE AS state_hpi_change_12m
        FROM months m
        CROSS JOIN states s
        LEFT JOIN economy_monthly e
          ON e.period = m.snapshot_month - INTERVAL 1 MONTH
        LEFT JOIN economy_monthly e12
          ON e12.period = m.snapshot_month - INTERVAL 13 MONTH
        LEFT JOIN state_house_prices_monthly h
          ON h.state = s.state AND h.period = m.snapshot_month - INTERVAL 1 MONTH
        LEFT JOIN state_house_prices_monthly h12
          ON h12.state = s.state AND h12.period = m.snapshot_month - INTERVAL 13 MONTH
        """
    )


def load_train_matrix(
    con,
    sample: bool,
    dev_cut: date,
    mature_date: date,
) -> tuple[pd.DataFrame, str]:
    # Stage the bounded mature development train cohort once and join loan_month_features for fitting
    # Enforce the 3,000,000-row cap on whole loans via pd_common and keep all rows including macro nulls
    base_where = (
        f"in_model_sample AND split = 'train' "
        f"AND snapshot_month <= DATE '{dev_cut}' "
        f"AND snapshot_month <= DATE '{mature_date}'"
    )
    fit_where, fit_note = pd_common.fit_subset_loans_sql(
        con,
        "behavioural_scores",
        base_where,
        sample=sample,
        max_fit_rows=pd_common.MAX_FIT_ROWS,
        loan_col="loan_id",
        stage_table="pit_fit_subset_loans",
    )
    lo_sql = pd_common.score_logodds_sql("behavioural_score")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE pit_fit_keys AS
        SELECT snapshot_month,
               loan_id,
               (outcome = 'default')::INT AS is_default,
               {lo_sql} AS score_logodds
        FROM behavioural_scores
        WHERE {fit_where}
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE pit_fit_stage AS
        SELECT k.snapshot_month,
               YEAR(k.snapshot_month)::INTEGER AS snapshot_year,
               k.loan_id,
               k.is_default,
               k.score_logodds,
               f.unemployment_change_12m::DOUBLE AS unemployment_change_12m,
               f.state_hpi_change_12m::DOUBLE AS state_hpi_change_12m
        FROM pit_fit_keys k
        LEFT JOIN loan_month_features f
          ON f.loan_id = k.loan_id
         AND f.reporting_period = k.snapshot_month
         AND f.reporting_period IN (SELECT DISTINCT snapshot_month FROM pit_fit_keys)
        """
    )
    df = con.execute(
        """
        SELECT snapshot_month,
               snapshot_year,
               loan_id,
               is_default,
               score_logodds,
               unemployment_change_12m,
               state_hpi_change_12m
        FROM pit_fit_stage
        """
    ).df()
    if df.empty:
        raise RuntimeError("No mature development train rows available to fit Step 2.3")
    return df, fit_note


def extract_fit_dict(model, terms: list[str], n_obs: int) -> dict:
    # Extract fitted intercept, coefficients, clustered standard errors, and p-values from statsmodels Logit
    # Package parameters in a plain dictionary for downstream scoring, checking, and table persistence
    return {
        "terms": list(terms),
        "n_obs": int(n_obs),
        "intercept": float(model.params["const"]),
        "coefs": {t: float(model.params[t]) for t in terms},
        "std_errors": {
            "intercept": float(model.bse["const"]),
            **{t: float(model.bse[t]) for t in terms},
        },
        "p_values": {
            "intercept": float(model.pvalues["const"]),
            **{t: float(model.pvalues[t]) for t in terms},
        },
    }


def run_lodo_stability(
    fit_df: pd.DataFrame,
    terms: list[str],
    full_fit: dict,
    kept: bool,
    model_label: str,
    checks: Checks,
) -> list[dict]:
    # Refit a model specification leaving one December development year out at a time
    # Report coefficient and clustered p-value ranges and warn when a kept macro term flips or fades
    if not terms:
        return []
    sub_all = fit_df.dropna(subset=terms).copy()
    years = sorted(int(y) for y in sub_all["snapshot_year"].unique())
    if len(years) < 2:
        return []

    per_term: dict[str, list[tuple[int, float, float]]] = {t: [] for t in terms}
    for yr in years:
        lodo_df = sub_all[sub_all["snapshot_year"] != yr]
        cols = ["score_logodds"] + terms
        m_lodo = fit_clustered_logit(lodo_df, cols, cluster_col="loan_id")
        for t in terms:
            per_term[t].append((yr, float(m_lodo.params[t]), float(m_lodo.pvalues[t])))

    rows = []
    for t in terms:
        meta = ECON_TERM_META[t]
        exp_sign = meta["expected_sign"]
        entries = per_term[t]
        coefs = [c for _, c, _ in entries]
        pvals = [p for _, _, p in entries]
        sign_flipped = any(c * exp_sign <= 0.0 for c in coefs)
        lost_sig = any(p > MAX_PVAL for p in pvals)
        worst_yr, worst_coef, worst_p = max(
            entries,
            key=lambda item: (1 if item[1] * exp_sign <= 0.0 else 0, item[2]),
        )
        fragile = sign_flipped or lost_sig
        sign_lbl = "> 0" if exp_sign > 0 else "< 0"
        if kept and fragile:
            issues = []
            if sign_flipped:
                issues.append("sign flipped")
            if lost_sig:
                issues.append(f"p > {MAX_PVAL:.2f} (max p={max(pvals):.4f} without {worst_yr})")
            note = (
                f"kept on full fit ({full_fit['coefs'][t]:+.4f}, p={full_fit['p_values'][t]:.4g}) "
                f"but fragile under LODO: {', '.join(issues)}"
            )
            checks.warn("macro_term_lodo_fragility", f"{t}: {note}")
        elif not kept:
            note = (
                f"dropped from final model; initial 2-macro LODO coef [{min(coefs):+.4f}, {max(coefs):+.4f}], "
                f"p [{min(pvals):.4g}, {max(pvals):.4g}]"
            )
        else:
            note = (
                f"stable across {len(years)} LODO refits: expected {sign_lbl}, "
                f"max p={max(pvals):.4g} (worst year dropped {worst_yr})"
            )

        rows.append(
            {
                "term": t,
                "kept": kept,
                "model_evaluated": model_label,
                "expected_sign": sign_lbl,
                "full_coef": full_fit["coefs"][t],
                "full_clustered_se": full_fit["std_errors"][t],
                "full_clustered_p": full_fit["p_values"][t],
                "years_tested": len(years),
                "min_coef": min(coefs),
                "max_coef": max(coefs),
                "min_clustered_p": min(pvals),
                "max_clustered_p": max(pvals),
                "sign_flipped": sign_flipped,
                "lost_significance": lost_sig,
                "worst_year_dropped": int(worst_yr),
                "fragile": fragile,
                "note": note,
            }
        )
    return rows


def fit_models(
    fit_df: pd.DataFrame,
    fit_note: str,
    checks: Checks,
) -> tuple[dict, dict, list[dict], list[dict]]:
    # Fit score-only and macro-adjusted Logit models with loan-clustered covariance and LODO stability
    # Fit score-only on all train rows, prune wrong-sign or p > 0.05 macro terms, and check LODO stability
    m_so = fit_clustered_logit(fit_df, ["score_logodds"], cluster_col="loan_id")
    score_only_fit = extract_fit_dict(m_so, ["score_logodds"], len(fit_df))

    active_econ = [spec["term"] for spec in ECON_TERMS]
    dropped_records: dict[str, dict] = {}
    initial_fit_dict: dict | None = None
    m_ec = None
    ec_df = fit_df

    while True:
        ec_df = fit_df.dropna(subset=active_econ) if active_econ else fit_df
        if ec_df.empty:
            raise RuntimeError("No complete-macro rows available in fit sample")
        cols = ["score_logodds"] + active_econ
        m_ec = fit_clustered_logit(ec_df, cols, cluster_col="loan_id")
        if initial_fit_dict is None:
            initial_fit_dict = extract_fit_dict(m_ec, cols, len(ec_df))

        candidates_bad = []
        for t in active_econ:
            coef_v = float(m_ec.params[t])
            p_v = float(m_ec.pvalues[t])
            exp_sign = ECON_TERM_META[t]["expected_sign"]
            if coef_v * exp_sign <= 0.0:
                dir_txt = "> 0" if exp_sign > 0 else "< 0"
                candidates_bad.append((0, abs(coef_v), t, f"dropped: wrong sign (coef={coef_v:+.4f}, expected {dir_txt})"))
            elif p_v > MAX_PVAL:
                candidates_bad.append((1, p_v, t, f"dropped: clustered p={p_v:.4f} > {MAX_PVAL:.2f}"))

        if candidates_bad:
            # Drop wrong-sign terms before insignificant terms, breaking ties by largest magnitude or p-value
            # Record dropped diagnostics and refit on complete rows for the remaining active terms
            _, _, drop_t, reason = max(candidates_bad, key=lambda item: (1 - item[0], item[1]))
            coef_v = float(m_ec.params[drop_t])
            se_v = float(m_ec.bse[drop_t])
            p_v = float(m_ec.pvalues[drop_t])
            checks.warn("economy_term_dropped", f"{drop_t} {reason}")
            dropped_records[drop_t] = {
                "model": "with_economy",
                "term": drop_t,
                "coefficient": coef_v,
                "std_error": se_v,
                "p_value": p_v,
                "kept": False,
                "macro_series": ECON_TERM_META[drop_t]["macro_series"],
                "transformation": ECON_TERM_META[drop_t]["transformation"],
                "note": reason,
            }
            active_econ.remove(drop_t)
            continue
        break

    econ_fit = extract_fit_dict(m_ec, ["score_logodds"] + active_econ, len(ec_df))
    kept_econ_terms = [t for t in econ_fit["terms"] if t != "score_logodds"]

    # Run leave-one-December-year-out stability on kept macro terms and log initial LODO for dropped terms
    # Keep fragility checks isolated to surviving macro terms while preserving full diagnostics in CSV
    stability_rows = run_lodo_stability(
        fit_df,
        kept_econ_terms,
        econ_fit,
        kept=True,
        model_label="with_economy_final",
        checks=checks,
    )
    dropped_terms = [spec["term"] for spec in ECON_TERMS if spec["term"] in dropped_records]
    if dropped_terms and initial_fit_dict is not None:
        init_rows = run_lodo_stability(
            fit_df,
            [spec["term"] for spec in ECON_TERMS],
            initial_fit_dict,
            kept=False,
            model_label="with_economy_initial_candidates",
            checks=checks,
        )
        stability_rows.extend(r for r in init_rows if r["term"] in dropped_terms)

    model_rows = [
        {
            "model": "with_economy",
            "term": "intercept",
            "coefficient": econ_fit["intercept"],
            "std_error": econ_fit["std_errors"]["intercept"],
            "p_value": econ_fit["p_values"]["intercept"],
            "kept": True,
            "macro_series": None,
            "transformation": "constant = 1 (logit intercept)",
            "note": f"with-economy logistic intercept, loan-clustered SE ({fit_note}; {econ_fit['n_obs']:,} complete-macro rows)",
        },
        {
            "model": "with_economy",
            "term": "score_logodds",
            "coefficient": econ_fit["coefs"]["score_logodds"],
            "std_error": econ_fit["std_errors"]["score_logodds"],
            "p_value": econ_fit["p_values"]["score_logodds"],
            "kept": True,
            "macro_series": "behavioural_scores.behavioural_score",
            "transformation": "(behavioural_score - 600) / 20 * ln(2) - ln(30)",
            "note": "shifted score coordinate (expected < 0; near -1 confirms 20 PDO scorecard scaling)",
        },
    ]
    for spec in ECON_TERMS:
        term = spec["term"]
        if term in dropped_records:
            model_rows.append(dropped_records[term])
        else:
            sign_label = "> 0" if spec["expected_sign"] > 0 else "< 0"
            model_rows.append(
                {
                    "model": "with_economy",
                    "term": term,
                    "coefficient": econ_fit["coefs"][term],
                    "std_error": econ_fit["std_errors"][term],
                    "p_value": econ_fit["p_values"][term],
                    "kept": True,
                    "macro_series": spec["macro_series"],
                    "transformation": spec["transformation"],
                    "note": f"expected {sign_label} and clustered p <= {MAX_PVAL:.2f}",
                }
            )

    model_rows.extend(
        [
            {
                "model": "score_only",
                "term": "intercept",
                "coefficient": score_only_fit["intercept"],
                "std_error": score_only_fit["std_errors"]["intercept"],
                "p_value": score_only_fit["p_values"]["intercept"],
                "kept": True,
                "macro_series": None,
                "transformation": "constant = 1 (logit intercept)",
                "note": f"score-only Platt calibration intercept, loan-clustered SE ({fit_note}; {score_only_fit['n_obs']:,} rows)",
            },
            {
                "model": "score_only",
                "term": "score_logodds",
                "coefficient": score_only_fit["coefs"]["score_logodds"],
                "std_error": score_only_fit["std_errors"]["score_logodds"],
                "p_value": score_only_fit["p_values"]["score_logodds"],
                "kept": True,
                "macro_series": "behavioural_scores.behavioural_score",
                "transformation": "(behavioural_score - 600) / 20 * ln(2) - ln(30)",
                "note": "shifted score coordinate; score-only Platt slope and missing-macro fallback",
            },
        ]
    )
    return score_only_fit, econ_fit, model_rows, stability_rows


def write_tables(
    con,
    model_rows: list[dict],
    score_only_fit: dict,
    econ_fit: dict,
    cut_date: date,
) -> None:
    # Persist pit_pd_model with IFRS 9 metadata and score every performing row of behavioural_scores in SQL
    # Route any row missing a kept macro driver to pit_pd_score_only instead of zero-imputing macro changes
    con.execute(
        """
        CREATE OR REPLACE TABLE pit_pd_model (
            model VARCHAR,
            term VARCHAR,
            coefficient DOUBLE,
            std_error DOUBLE,
            p_value DOUBLE,
            kept BOOLEAN,
            macro_series VARCHAR,
            transformation VARCHAR,
            note VARCHAR
        )
        """
    )
    con.executemany(
        "INSERT INTO pit_pd_model VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                r["model"],
                r["term"],
                float(r["coefficient"]),
                float(r["std_error"]),
                float(r["p_value"]),
                bool(r["kept"]),
                r["macro_series"],
                r["transformation"],
                r["note"],
            )
            for r in model_rows
        ],
    )

    kept_macro_terms = [spec["term"] for spec in ECON_TERMS if spec["term"] in econ_fit["coefs"]]
    logodds_expr = pd_common.score_logodds_sql("b.behavioural_score")
    so_eta = (
        f"({score_only_fit['intercept']!r}) + ({score_only_fit['coefs']['score_logodds']!r}) * {logodds_expr}"
    )
    ec_parts = [
        f"({econ_fit['intercept']!r})",
        f"({econ_fit['coefs']['score_logodds']!r}) * {logodds_expr}",
    ]
    for term in kept_macro_terms:
        ec_parts.append(f"({econ_fit['coefs'][term]!r}) * m.{term}")
    ec_eta = " + ".join(ec_parts)

    missing_macro_sql = (
        "(" + " OR ".join(f"m.{term} IS NULL" for term in kept_macro_terms) + ")"
        if kept_macro_terms
        else "FALSE"
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE pit_pd AS
        WITH states AS (
            SELECT DISTINCT state
            FROM state_house_prices_monthly
        ),
        scored AS (
            SELECT b.snapshot_month,
                   b.loan_id,
                   b.in_model_sample,
                   b.split,
                   b.outcome,
                   b.behavioural_score,
                   m.unemployment_change_12m,
                   m.state_hpi_change_12m,
                   {missing_macro_sql}::BOOLEAN AS used_score_only_fallback,
                   (1.0 / (1.0 + EXP(-({so_eta}))))::DOUBLE AS pit_pd_score_only,
                   (1.0 / (1.0 + EXP(-({ec_eta}))))::DOUBLE AS raw_pit_pd
            FROM behavioural_scores b
            JOIN loans l
              ON l.loan_id = b.loan_id
            LEFT JOIN states s
              ON s.state = l.property_state
            LEFT JOIN pit_macro_lookup m
              ON m.snapshot_month = b.snapshot_month
             AND m.index_state = COALESCE(s.state, 'US')
            WHERE b.snapshot_month <= DATE '{cut_date}'
        )
        SELECT snapshot_month,
               loan_id,
               in_model_sample,
               split,
               outcome,
               behavioural_score,
               unemployment_change_12m,
               state_hpi_change_12m,
               pit_pd_score_only,
               CASE
                   WHEN used_score_only_fallback THEN pit_pd_score_only
                   ELSE raw_pit_pd
               END::DOUBLE AS pit_pd,
               used_score_only_fallback
        FROM scored
        """
    )


def compute_summaries(
    con,
    mature_date: date,
    dev_cut: date,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    # Aggregate mature calibration by split, loan-disjoint OOT, yearly December tracking, and fallback counts
    # Restrict every 12-month performance figure to snapshot_month <= mature_date and track excluded rows separately
    split_df = con.execute(
        f"""
        WITH train_loans AS (
            SELECT DISTINCT loan_id
            FROM pit_pd
            WHERE in_model_sample AND split = 'train'
        ),
        mature_rows AS (
            SELECT p.split,
                   (p.outcome = 'default')::DOUBLE AS is_default,
                   p.pit_pd,
                   p.pit_pd_score_only,
                   p.loan_id,
                   (tl.loan_id IS NULL) AS is_disjoint
            FROM pit_pd p
            LEFT JOIN train_loans tl
              ON tl.loan_id = p.loan_id
            WHERE p.in_model_sample
              AND p.snapshot_month <= DATE '{mature_date}'
        )
        SELECT split,
               COUNT(*)::BIGINT AS rows,
               COUNT(DISTINCT loan_id)::BIGINT AS loans,
               SUM(is_default)::BIGINT AS defaults,
               AVG(is_default) AS observed_rate,
               AVG(pit_pd) AS mean_pit_pd,
               AVG(pit_pd_score_only) AS mean_pit_pd_score_only
        FROM mature_rows
        GROUP BY 1
        UNION ALL
        SELECT 'out_of_time_disjoint' AS split,
               COUNT(*)::BIGINT AS rows,
               COUNT(DISTINCT loan_id)::BIGINT AS loans,
               SUM(is_default)::BIGINT AS defaults,
               AVG(is_default) AS observed_rate,
               AVG(pit_pd) AS mean_pit_pd,
               AVG(pit_pd_score_only) AS mean_pit_pd_score_only
        FROM mature_rows
        WHERE split = 'out_of_time' AND is_disjoint
        ORDER BY CASE split
                     WHEN 'train' THEN 1
                     WHEN 'test' THEN 2
                     WHEN 'out_of_time' THEN 3
                     ELSE 4
                 END
        """
    ).df()

    yearly_df = con.execute(
        f"""
        SELECT YEAR(snapshot_month)::INTEGER AS year,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT AS defaults,
               AVG((outcome = 'default')::DOUBLE) AS observed_rate,
               AVG(pit_pd) AS mean_pit_pd,
               AVG(pit_pd_score_only) AS mean_pit_pd_score_only
        FROM pit_pd
        WHERE in_model_sample
          AND MONTH(snapshot_month) = 12
          AND snapshot_month <= DATE '{mature_date}'
        GROUP BY 1
        ORDER BY 1
        """
    ).df()

    fallback_df = con.execute(
        """
        SELECT snapshot_month,
               COUNT(*)::BIGINT AS total_rows,
               COUNT(*) FILTER (WHERE used_score_only_fallback)::BIGINT AS fallback_rows,
               COUNT(*) FILTER (WHERE unemployment_change_12m IS NULL)::BIGINT AS missing_unemployment,
               COUNT(*) FILTER (WHERE state_hpi_change_12m IS NULL)::BIGINT AS missing_state_hpi
        FROM pit_pd
        GROUP BY 1
        HAVING fallback_rows > 0 OR missing_unemployment > 0 OR missing_state_hpi > 0
        ORDER BY 1
        """
    ).df()

    info_row = con.execute(
        f"""
        SELECT COUNT(*) FILTER (WHERE in_model_sample AND snapshot_month > DATE '{mature_date}')::BIGINT AS partial_rows,
               COUNT(*) FILTER (WHERE NOT in_model_sample)::BIGINT AS non_sample_rows,
               COUNT(*) FILTER (WHERE in_model_sample AND snapshot_month <= DATE '{dev_cut}' AND split = 'train')::BIGINT AS dev_train_rows
        FROM pit_pd
        """
    ).fetchone()
    info = {
        "partial_rows": int(info_row[0]),
        "non_sample_rows": int(info_row[1]),
        "dev_train_rows": int(info_row[2]),
    }
    return split_df, yearly_df, fallback_df, info


def compute_series_corr(a: pd.Series, b: pd.Series) -> float:
    # Compute Pearson correlation safely across two yearly series
    # Return NaN if fewer than 2 points exist or either series is flat
    if len(a) < 2 or float(a.std(ddof=1)) <= 0.0 or float(b.std(ddof=1)) <= 0.0:
        return float("nan")
    return float(a.corr(b))


def run_checks(
    con,
    checks: Checks,
    fit_df: pd.DataFrame,
    score_only_fit: dict,
    econ_fit: dict,
    split_df: pd.DataFrame,
    yearly_df: pd.DataFrame,
    fallback_df: pd.DataFrame,
    stability_rows: list[dict],
    cut_date: date,
    mature_date: date,
    dev_cut: date,
    sample: bool,
) -> tuple[float, float, float, float]:
    # Run all independent validation checks inside the transaction before COMMIT
    # Verify self-tests, GLM parity, source macro parity, two-way keys, Python PD recompute, and mature calibration
    for name, ok, detail in run_self_tests():
        checks.add(name, ok, detail)

    kept_macro_terms = [spec["term"] for spec in ECON_TERMS if spec["term"] in econ_fit["coefs"]]

    # Check 1: Verify final Logit fits converged, have valid signs/p-values, and match Binomial GLM within 1e-6
    y_so = fit_df["is_default"].to_numpy(dtype=float)
    x_so = sm.add_constant(fit_df[["score_logodds"]], has_constant="add")
    glm_so = sm.GLM(y_so, x_so, family=sm.families.Binomial()).fit()
    sm_so_arr = np.array([score_only_fit["intercept"], score_only_fit["coefs"]["score_logodds"]])
    glm_so_arr = np.array([float(glm_so.params["const"]), float(glm_so.params["score_logodds"])])
    max_diff_so = float(np.max(np.abs(sm_so_arr - glm_so_arr)))

    ec_fit_df = fit_df.dropna(subset=kept_macro_terms) if kept_macro_terms else fit_df
    y_ec = ec_fit_df["is_default"].to_numpy(dtype=float)
    x_ec = sm.add_constant(ec_fit_df[econ_fit["terms"]], has_constant="add")
    glm_ec = sm.GLM(y_ec, x_ec, family=sm.families.Binomial()).fit()
    sm_ec_arr = np.array([econ_fit["intercept"]] + [econ_fit["coefs"][t] for t in econ_fit["terms"]])
    glm_ec_arr = np.array([float(glm_ec.params["const"])] + [float(glm_ec.params[t]) for t in econ_fit["terms"]])
    max_diff_ec = float(np.max(np.abs(sm_ec_arr - glm_ec_arr)))
    max_coef_diff = max(max_diff_ec, max_diff_so)
    checks.add(
        "coefficients_match_glm_binomial",
        max_coef_diff < COEF_TOLERANCE,
        f"max_diff_with_economy={max_diff_ec:.2e}, max_diff_score_only={max_diff_so:.2e} (tol {COEF_TOLERANCE:.0e})",
    )

    # Check 2: Verify pit_fit_stage loan_month_features macro values match pit_macro_lookup
    stage_diff = con.execute(
        """
        SELECT COUNT(*)::BIGINT,
               COUNT(*) FILTER (
                   WHERE (s.unemployment_change_12m IS NULL) <> (m.unemployment_change_12m IS NULL)
                      OR ABS(COALESCE(s.unemployment_change_12m, 0.0) - COALESCE(m.unemployment_change_12m, 0.0)) > 1e-12
                      OR (s.state_hpi_change_12m IS NULL) <> (m.state_hpi_change_12m IS NULL)
                      OR ABS(COALESCE(s.state_hpi_change_12m, 0.0) - COALESCE(m.state_hpi_change_12m, 0.0)) > 1e-12
               )::BIGINT
        FROM pit_fit_stage s
        JOIN loans l
          ON l.loan_id = s.loan_id
        LEFT JOIN (SELECT DISTINCT state FROM state_house_prices_monthly) st
          ON st.state = l.property_state
        LEFT JOIN pit_macro_lookup m
          ON m.snapshot_month = s.snapshot_month
         AND m.index_state = COALESCE(st.state, 'US')
        """
    ).fetchone()
    checks.add(
        "fit_stage_macro_matches_lookup",
        int(stage_diff[0]) == len(fit_df) and int(stage_diff[1]) == 0,
        f"fit_rows={int(stage_diff[0]):,}, macro_mismatches={int(stage_diff[1])}",
    )

    # Check 3: Two-way key and label reconciliation with behavioural_scores and whole-table SQL PD check
    check_matches_recompute(
        con,
        checks,
        "pit_pd_keys_and_labels_match_behavioural_scores",
        """
        SELECT snapshot_month, loan_id, in_model_sample, split, outcome, behavioural_score
        FROM pit_pd
        """,
        f"""
        SELECT snapshot_month, loan_id, in_model_sample, split, outcome, behavioural_score
        FROM behavioural_scores
        WHERE snapshot_month <= DATE '{cut_date}'
        """,
    )

    stored_params: dict[str, dict[str, float]] = {}
    for model_name, term, coef, kept in con.execute(
        "SELECT model, term, coefficient, kept FROM pit_pd_model"
    ).fetchall():
        if kept:
            stored_params.setdefault(model_name, {})[term] = float(coef)
    so_params = stored_params["score_only"]
    ec_params = stored_params["with_economy"]
    lo_b = pd_common.score_logodds_sql("b.behavioural_score")
    so_eta_chk = f"({so_params['intercept']!r}) + ({so_params['score_logodds']!r}) * {lo_b}"
    ec_parts_chk = [
        f"({ec_params['intercept']!r})",
        f"({ec_params['score_logodds']!r}) * {lo_b}",
    ]
    for term in kept_macro_terms:
        ec_parts_chk.append(f"({ec_params[term]!r}) * m.{term}")
    ec_eta_chk = " + ".join(ec_parts_chk)
    miss_chk = (
        "(" + " OR ".join(f"m.{term} IS NULL" for term in kept_macro_terms) + ")"
        if kept_macro_terms
        else "FALSE"
    )
    full_sql_mismatches = con.execute(
        f"""
        WITH states AS (
            SELECT DISTINCT state FROM state_house_prices_monthly
        ),
        recomp AS (
            SELECT b.snapshot_month,
                   b.loan_id,
                   m.unemployment_change_12m,
                   m.state_hpi_change_12m,
                   {miss_chk}::BOOLEAN AS exp_fb,
                   (1.0 / (1.0 + EXP(-({so_eta_chk}))))::DOUBLE AS exp_so,
                   CASE
                       WHEN {miss_chk} THEN (1.0 / (1.0 + EXP(-({so_eta_chk}))))::DOUBLE
                       ELSE (1.0 / (1.0 + EXP(-({ec_eta_chk}))))::DOUBLE
                   END AS exp_pit
            FROM behavioural_scores b
            JOIN loans l
              ON l.loan_id = b.loan_id
            LEFT JOIN states st
              ON st.state = l.property_state
            LEFT JOIN pit_macro_lookup m
              ON m.snapshot_month = b.snapshot_month
             AND m.index_state = COALESCE(st.state, 'US')
            WHERE b.snapshot_month <= DATE '{cut_date}'
        )
        SELECT COUNT(*) FILTER (
            WHERE (p.unemployment_change_12m IS NULL) <> (r.unemployment_change_12m IS NULL)
               OR ABS(COALESCE(p.unemployment_change_12m, 0.0) - COALESCE(r.unemployment_change_12m, 0.0)) > 1e-12
               OR (p.state_hpi_change_12m IS NULL) <> (r.state_hpi_change_12m IS NULL)
               OR ABS(COALESCE(p.state_hpi_change_12m, 0.0) - COALESCE(r.state_hpi_change_12m, 0.0)) > 1e-12
               OR p.used_score_only_fallback IS DISTINCT FROM r.exp_fb
               OR ABS(p.pit_pd_score_only - r.exp_so) > 1e-12
               OR ABS(p.pit_pd - r.exp_pit) > 1e-12
               OR (p.used_score_only_fallback AND ABS(p.pit_pd - p.pit_pd_score_only) > 1e-15)
        )::BIGINT
        FROM pit_pd p
        JOIN recomp r USING (snapshot_month, loan_id)
        """
    ).fetchone()[0]
    checks.add(
        "pit_pd_matches_full_sql_recompute",
        int(full_sql_mismatches) == 0,
        f"full_table_value_mismatches={int(full_sql_mismatches)}",
    )

    # Check 4: Rejoin loan_month_features and recompute PDs in Python from source drivers (all on sample, hash-random 1k/stratum on full)
    # Verify both stored macro driver parity against loan_month_features and Python expit parity within 1e-12
    if sample:
        pd_rows = con.execute(
            """
            SELECT p.snapshot_month,
                   p.loan_id,
                   b.behavioural_score,
                   f.loan_id IS NOT NULL AS has_lmf_row,
                   f.unemployment_change_12m::DOUBLE AS src_u,
                   f.state_hpi_change_12m::DOUBLE AS src_h,
                   p.unemployment_change_12m,
                   p.state_hpi_change_12m,
                   p.pit_pd_score_only,
                   p.pit_pd,
                   p.used_score_only_fallback
            FROM pit_pd p
            JOIN behavioural_scores b USING (snapshot_month, loan_id)
            LEFT JOIN loan_month_features f
              ON f.loan_id = p.loan_id AND f.reporting_period = p.snapshot_month
            """
        ).df()
    else:
        pd_rows = con.execute(
            """
            WITH picked AS (
                SELECT snapshot_month,
                       loan_id,
                       unemployment_change_12m,
                       state_hpi_change_12m,
                       pit_pd_score_only,
                       pit_pd,
                       used_score_only_fallback,
                       ROW_NUMBER() OVER (
                           PARTITION BY COALESCE(split, 'outside_sample')
                           ORDER BY HASH(snapshot_month, loan_id), loan_id
                       ) AS rn
                FROM pit_pd
            ),
            picked_sample AS (
                SELECT * FROM picked WHERE rn <= 1000
            )
            SELECT p.snapshot_month,
                   p.loan_id,
                   b.behavioural_score,
                   f.loan_id IS NOT NULL AS has_lmf_row,
                   f.unemployment_change_12m::DOUBLE AS src_u,
                   f.state_hpi_change_12m::DOUBLE AS src_h,
                   p.unemployment_change_12m,
                   p.state_hpi_change_12m,
                   p.pit_pd_score_only,
                   p.pit_pd,
                   p.used_score_only_fallback
            FROM picked_sample p
            JOIN behavioural_scores b USING (snapshot_month, loan_id)
            LEFT JOIN loan_month_features f
              ON f.loan_id = p.loan_id
             AND f.reporting_period = p.snapshot_month
             AND f.reporting_period IN (SELECT DISTINCT snapshot_month FROM picked_sample)
            """
        ).df()

    missing_lmf = int((~pd_rows["has_lmf_row"]).sum())
    u_diff = int(
        (
            (pd_rows["src_u"].isna() != pd_rows["unemployment_change_12m"].isna())
            | ((pd_rows["src_u"].fillna(0.0) - pd_rows["unemployment_change_12m"].fillna(0.0)).abs() > 1e-12)
        ).sum()
    )
    h_diff = int(
        (
            (pd_rows["src_h"].isna() != pd_rows["state_hpi_change_12m"].isna())
            | ((pd_rows["src_h"].fillna(0.0) - pd_rows["state_hpi_change_12m"].fillna(0.0)).abs() > 1e-12)
        ).sum()
    )

    lo_arr = pd_common.score_logodds_py(pd_rows["behavioural_score"].to_numpy(dtype=float))
    py_so = expit(so_params["intercept"] + so_params["score_logodds"] * lo_arr)
    ec_eta = ec_params["intercept"] + ec_params["score_logodds"] * lo_arr
    src_col_map = {
        "unemployment_change_12m": "src_u",
        "state_hpi_change_12m": "src_h",
    }
    fb_mask = np.zeros(len(pd_rows), dtype=bool)
    for term in kept_macro_terms:
        arr = pd_rows[src_col_map[term]].to_numpy(dtype=float)
        is_na = np.isnan(arr)
        fb_mask |= is_na
        ec_eta = ec_eta + ec_params[term] * np.where(is_na, 0.0, arr)
    py_ec = np.where(fb_mask, py_so, expit(ec_eta))

    max_pd_diff_so = float(np.max(np.abs(pd_rows["pit_pd_score_only"].to_numpy(dtype=float) - py_so)))
    max_pd_diff_ec = float(np.max(np.abs(pd_rows["pit_pd"].to_numpy(dtype=float) - py_ec)))
    fb_flag_diff = int((pd_rows["used_score_only_fallback"].to_numpy(dtype=bool) != fb_mask).sum())
    max_pd_diff = max(max_pd_diff_so, max_pd_diff_ec)
    checks.add(
        "sql_pd_recompute_matches_python_from_lmf",
        missing_lmf == 0
        and u_diff == 0
        and h_diff == 0
        and fb_flag_diff == 0
        and max_pd_diff < PD_RECOMPUTE_TOLERANCE,
        f"checked_rows={len(pd_rows):,} ({'all' if sample else 'hash-random 1k/stratum'}), "
        f"missing_lmf={missing_lmf}, driver_diffs=({u_diff},{h_diff}), fb_diff={fb_flag_diff}, "
        f"max_diff_pit={max_pd_diff_ec:.2e}, max_diff_score_only={max_pd_diff_so:.2e}",
    )

    # Check 5: Finite (0, 1) PD bounds, non-null flags, and 1-to-1 book_snapshots coverage
    bounds_row = con.execute(
        """
        SELECT COUNT(*)::BIGINT,
               COUNT(*) FILTER (
                   WHERE pit_pd IS NULL OR NOT ISFINITE(pit_pd) OR pit_pd <= 0.0 OR pit_pd >= 1.0
                      OR pit_pd_score_only IS NULL OR NOT ISFINITE(pit_pd_score_only)
                      OR pit_pd_score_only <= 0.0 OR pit_pd_score_only >= 1.0
                      OR used_score_only_fallback IS NULL
               )::BIGINT
        FROM pit_pd
        """
    ).fetchone()
    book_cnt = con.execute(
        f"""
        SELECT COUNT(*)::BIGINT
        FROM book_snapshots
        WHERE default_status_adjusted = 'performing'
          AND snapshot_month <= DATE '{cut_date}'
        """
    ).fetchone()[0]
    dup_months = con.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT snapshot_month
            FROM pit_pd
            GROUP BY snapshot_month
            HAVING COUNT(*) <> COUNT(DISTINCT loan_id)
        )
        """
    ).fetchone()[0]
    checks.add(
        "pd_strictly_between_0_and_1_one_row_per_book_row",
        int(bounds_row[1]) == 0 and int(bounds_row[0]) == int(book_cnt) and int(dup_months) == 0,
        f"pit_rows={bounds_row[0]:,}, book_rows={book_cnt:,}, out_of_bounds_or_null={bounds_row[1]}, dup_months={dup_months}",
    )

    # Check 6: Report monthly score-only fallback rows and warn whenever fallback exceeds 1% of a month
    for row in fallback_df.itertuples():
        if int(row.fallback_rows) > 0:
            share = float(row.fallback_rows) / float(row.total_rows)
            if share > FALLBACK_MONTH_WARN_SHARE:
                checks.warn(
                    "monthly_macro_fallback_above_1pct",
                    f"{row.snapshot_month}: fallback_rows={row.fallback_rows:,}/{row.total_rows:,} ({share:.2%}), "
                    f"missing_u={row.missing_unemployment:,}, missing_h={row.missing_state_hpi:,}",
                )

    # Check 7: Calibration on the exact population fitted (with score-only fallback if any kept macro is NULL)
    fit_lo = fit_df["score_logodds"].to_numpy(dtype=float)
    fit_so = expit(so_params["intercept"] + so_params["score_logodds"] * fit_lo)
    fit_eta = ec_params["intercept"] + ec_params["score_logodds"] * fit_lo
    fit_fb = np.zeros(len(fit_df), dtype=bool)
    for term in kept_macro_terms:
        arr = fit_df[term].to_numpy(dtype=float)
        is_na = np.isnan(arr)
        fit_fb |= is_na
        fit_eta = fit_eta + ec_params[term] * np.where(is_na, 0.0, arr)
    fit_pred = float(np.mean(np.where(fit_fb, fit_so, expit(fit_eta))))
    fit_obs = float(fit_df["is_default"].mean())
    if fit_obs <= 0.0:
        checks.warn(
            "calibration_in_large_fit_cohort",
            f"fit cohort has 0 defaults across {len(fit_df):,} rows (mean_pit_pd={fit_pred:.4%})",
        )
    else:
        fit_rel = (fit_pred - fit_obs) / fit_obs
        checks.add(
            "calibration_in_large_fit_cohort",
            abs(fit_rel) <= TRAIN_CALIB_REL_TOL,
            f"fit_cohort ({len(fit_df):,} rows) mean_pit_pd={fit_pred:.4%} vs observed={fit_obs:.4%} (rel={fit_rel:+.2%})",
        )

    # Check 8: Calibration in the large across mature splits (<= mature_date) and loan-disjoint OOT
    expected_splits = {"train", "test", "out_of_time", "out_of_time_disjoint"}
    split_map = {row.split: row for row in split_df.itertuples()}
    missing_splits = sorted(expected_splits - set(split_map.keys()))
    checks.add(
        "expected_mature_splits_present",
        len(missing_splits) == 0,
        f"present={sorted(split_map.keys())}, missing={missing_splits or 'none'}",
    )

    for sp_name in ("train", "test", "out_of_time", "out_of_time_disjoint"):
        row = split_map.get(sp_name)
        if row is None or int(row.rows) == 0:
            checks.add(f"calibration_in_large_{sp_name}", False, f"{sp_name}: 0 mature rows")
            continue
        obs = float(row.observed_rate)
        pred = float(row.mean_pit_pd)
        if int(row.defaults) == 0 or obs <= 0.0:
            checks.warn(
                f"calibration_in_large_{sp_name}",
                f"{sp_name} [mature] has 0 defaults across {row.rows:,} rows (mean_pit_pd={pred:.4%})",
            )
            continue
        rel = (pred - obs) / obs
        detail = f"{sp_name} [mature] mean_pit_pd={pred:.4%} vs observed={obs:.4%} (rel={rel:+.2%})"
        if sp_name == "train":
            tol = TRAIN_CALIB_REL_TOL if int(row.rows) == len(fit_df) else 0.05
            checks.add("calibration_in_large_train", abs(rel) <= tol, detail)
        elif abs(rel) > OOS_CALIB_REL_WARN:
            checks.warn(f"calibration_in_large_{sp_name}", detail)
        else:
            checks.add(f"calibration_in_large_{sp_name}", True, detail)

    # Check 9: Mature December yearly tracking correlation (pooled 25y plus dev vs held-out OOT diagnostics)
    corr_pit = compute_series_corr(yearly_df["mean_pit_pd"], yearly_df["observed_rate"])
    corr_so = compute_series_corr(yearly_df["mean_pit_pd_score_only"], yearly_df["observed_rate"])
    dev_yr = yearly_df[yearly_df["year"] <= dev_cut.year]
    oot_yr = yearly_df[yearly_df["year"] > dev_cut.year]
    corr_pit_dev = compute_series_corr(dev_yr["mean_pit_pd"], dev_yr["observed_rate"])
    corr_pit_oot = compute_series_corr(oot_yr["mean_pit_pd"], oot_yr["observed_rate"])

    checks.add(
        "yearly_tracking_positive_corr",
        math.isfinite(corr_pit) and corr_pit > 0.0,
        f"mature December corr observed vs pit_pd={corr_pit:.4f} across {len(yearly_df)} years "
        f"(dev={corr_pit_dev:.4f}, oot={corr_pit_oot:.4f})",
    )
    if not math.isfinite(corr_pit) or corr_pit < YEARLY_CORR_WARN:
        checks.warn(
            "yearly_tracking_corr_strength",
            f"mature December correlation={corr_pit:.4f} < {YEARLY_CORR_WARN:.2f}",
        )
    beat_detail = f"mature corr pit_pd={corr_pit:.4f} vs pit_pd_score_only={corr_so:.4f}"
    if math.isfinite(corr_pit) and math.isfinite(corr_so) and corr_pit > corr_so:
        checks.add("yearly_tracking_beats_score_only", True, beat_detail)
    else:
        checks.warn("yearly_tracking_beats_score_only", beat_detail)

    # Check 10: Verify stored model table signs and significance match specification
    econ_stored = con.execute(
        """
        SELECT term, coefficient, std_error, p_value, kept
        FROM pit_pd_model
        WHERE model = 'with_economy'
        """
    ).fetchall()
    stored_map = {t: (float(c), float(se), float(p), bool(k)) for t, c, se, p, k in econ_stored}
    sc_c, sc_se, sc_p, sc_k = stored_map["score_logodds"]
    score_ok = (
        sc_k
        and math.isfinite(sc_c)
        and math.isfinite(sc_se)
        and math.isfinite(sc_p)
        and sc_se > 0.0
        and sc_c < 0.0
    )
    econ_ok = all(
        (not kept)
        or (
            math.isfinite(coef)
            and math.isfinite(se)
            and math.isfinite(pval)
            and se > 0.0
            and coef * ECON_TERM_META[term]["expected_sign"] > 0.0
            and pval <= MAX_PVAL
        )
        for term, (coef, se, pval, kept) in stored_map.items()
        if term in ECON_TERM_META
    )
    kept_econ_summary = ", ".join(
        f"{spec['term']}={stored_map[spec['term']][0]:+.4f} ({'kept' if stored_map[spec['term']][3] else 'dropped'})"
        for spec in ECON_TERMS
    )
    checks.add(
        "kept_terms_have_expected_signs",
        score_ok and econ_ok,
        f"score_logodds={sc_c:+.4f}, {kept_econ_summary}",
    )

    lodo_ok = len(stability_rows) > 0 and all(
        math.isfinite(r["min_coef"])
        and math.isfinite(r["max_coef"])
        and math.isfinite(r["min_clustered_p"])
        and math.isfinite(r["max_clustered_p"])
        and int(r["years_tested"]) >= 2
        for r in stability_rows
    )
    checks.add(
        "lodo_stability_refits_converged",
        lodo_ok,
        f"terms_evaluated={len(stability_rows)}, years_per_term={stability_rows[0]['years_tested'] if stability_rows else 0}",
    )
    return corr_pit, corr_so, corr_pit_dev, corr_pit_oot


def write_chart(
    yearly_df: pd.DataFrame,
    corr_pit: float,
    corr_so: float,
    corr_pit_oot: float,
    dev_cut: date,
    chart_path: Path,
) -> None:
    # Plot mature December observed default rate against PIT PD (with economy) and score-only PD by year
    # Reflect measured correlations in the title and mark the development vs out-of-time split boundary
    years = yearly_df["year"].to_numpy(dtype=int)
    obs = yearly_df["observed_rate"].to_numpy(dtype=float)
    pit = yearly_df["mean_pit_pd"].to_numpy(dtype=float)
    so = yearly_df["mean_pit_pd_score_only"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11.2, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(years, obs, color="#1a202c", linewidth=2.4, marker="o", markersize=4.5, zorder=4)
    ax.plot(years, pit, color="#1f4e78", linewidth=2.3, marker="s", markersize=4.0, zorder=3)
    ax.plot(years, so, color="#718096", linewidth=1.8, linestyle="--", zorder=2)

    if int(years[-1]) > dev_cut.year:
        ax.axvline(dev_cut.year + 0.5, color="#a0aec0", linestyle=":", linewidth=1.2, zorder=1)
        y_top = float(max(obs.max(), pit.max(), so.max())) * 1.13
        ax.text(dev_cut.year + 0.3, y_top, f"Dev (<= {dev_cut.year})", ha="right", va="top", fontsize=8.2, color="#4a5568")
        ax.text(dev_cut.year + 0.7, y_top, "OOT", ha="left", va="top", fontsize=8.2, color="#4a5568")

    # Direct endpoint labels at the rightmost year spaced cleanly to avoid overlap
    # Sort endpoints vertically so adjacent labels always stay separated
    last_x = int(years[-1])
    endpoints = sorted(
        [
            ("Observed default rate", float(obs[-1]), "#1a202c"),
            (f"Score-only PD (r = {corr_so:.2f})", float(so[-1]), "#4a5568"),
            (f"PIT PD w/ economy (r = {corr_pit:.2f})", float(pit[-1]), "#1f4e78"),
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    offsets = [11, 0, -11]
    for (label, yv, color), y_off in zip(endpoints, offsets):
        ax.annotate(
            label,
            xy=(last_x, yv),
            xytext=(8, y_off),
            textcoords="offset points",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=color,
        )

    # Call out the 2008 crisis peak and 2020 pandemic year directly on the time series
    # Place non-overlapping rounded labels beside the corresponding observed points
    if 2008 in years:
        idx_08 = int(np.where(years == 2008)[0][0])
        ax.annotate(
            f"2008 peak: {obs[idx_08]:.2%} obs\nvs {pit[idx_08]:.2%} PIT ({so[idx_08]:.2%} score-only)",
            xy=(2008, obs[idx_08]),
            xytext=(2010.2, obs[idx_08] * 0.96),
            fontsize=8.5,
            color="#1a202c",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#edf2f7", edgecolor="none"),
            arrowprops=dict(arrowstyle="->", color="#4a5568", lw=0.9),
        )

    if 2020 in years:
        idx_20 = int(np.where(years == 2020)[0][0])
        ax.annotate(
            f"2020: {obs[idx_20]:.2%} obs / {pit[idx_20]:.2%} PIT",
            xy=(2020, obs[idx_20]),
            xytext=(2015.4, obs[idx_20] + 0.0055),
            fontsize=8.5,
            color="#1f4e78",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#ebf8ff", edgecolor="none"),
            arrowprops=dict(arrowstyle="->", color="#1f4e78", lw=0.9),
        )

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.1f}%"))
    ax.set_xticks(years[::2])
    ax.set_xlim(int(years[0]) - 0.5, last_x + 6.4)
    y_max = float(max(obs.max(), pit.max(), so.max()))
    ax.set_ylim(0.0, y_max * 1.20)
    ax.set_xlabel("Mature December snapshot year")
    ax.set_ylabel("12-month default rate / mean PD")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cbd5e0")

    if math.isfinite(corr_pit) and corr_pit >= 0.85 and corr_pit > corr_so:
        headline = f"PIT PD tracks the mature default cycle closely (r = {corr_pit:.2f} vs {corr_so:.2f} score-only)"
    elif math.isfinite(corr_pit) and corr_pit >= 0.50:
        headline = f"PIT PD tracks the mature default cycle moderately (r = {corr_pit:.2f} vs {corr_so:.2f} score-only)"
    else:
        headline = f"PIT PD vs score-only cycle tracking (r = {corr_pit:.2f} vs {corr_so:.2f} score-only)"

    peak_txt = ""
    if 2008 in years:
        idx_08 = int(np.where(years == 2008)[0][0])
        peak_txt = f"; 2008 peak {obs[idx_08]:.2%} obs vs {pit[idx_08]:.2%} PIT"
    oot_txt = f"; OOT r = {corr_pit_oot:.2f}" if math.isfinite(corr_pit_oot) else ""
    ax.set_title(
        f"{headline}\n"
        f"Mature December performing book ({years[0]}-{years[-1]}{oot_txt}{peak_txt})",
        loc="left",
        fontsize=10.8,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    # Fit the point-in-time PD model, score every performing book row in SQL, and verify checks in one transaction
    # Export model parameters, LODO term stability, yearly tracking CSV, and cycle chart only after COMMIT succeeds
    args = parse_args()
    checks = Checks()
    cut_month = settings()["data"]["data_cut_month"]
    cut_date = date.fromisoformat(cut_month + "-01")
    mature_date = pd_common.mature_cutoff_date()
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            dev_cut = pd_common.development_cut(con)
            stage_macro_lookup(con, cut_date)
            fit_df, fit_note = load_train_matrix(con, args.sample, dev_cut, mature_date)
            score_only_fit, econ_fit, model_rows, stability_rows = fit_models(fit_df, fit_note, checks)
            write_tables(con, model_rows, score_only_fit, econ_fit, cut_date)
            split_df, yearly_df, fallback_df, info = compute_summaries(con, mature_date, dev_cut)

            total_scored = con.execute("SELECT COUNT(*)::BIGINT FROM pit_pd").fetchone()[0]
            print(
                f"Database: {'sample' if args.sample else 'full'} "
                f"(data_cut_month={cut_month}, mature_cutoff={mature_date}, dev_cut={dev_cut})"
            )
            print(f"  performing book rows scored: {total_scored:,}")
            print(f"  fit sample (loan-clustered Logit): {fit_note}")
            print(
                f"  scored, not judged: partial_window={info['partial_rows']:,} rows, "
                f"non_sample={info['non_sample_rows']:,} rows"
            )
            for r in model_rows:
                if r["model"] == "with_economy":
                    status = "kept" if r["kept"] else "dropped"
                    print(
                        f"  with_economy {r['term']}: coef={r['coefficient']:+.6f}, "
                        f"se={r['std_error']:.6f}, p={r['p_value']:.4g} ({status})"
                    )
            for r in stability_rows:
                print(
                    f"  lodo stability {r['term']} ({'kept' if r['kept'] else 'dropped'}): "
                    f"coef=[{r['min_coef']:+.4f}, {r['max_coef']:+.4f}], "
                    f"p=[{r['min_clustered_p']:.4g}, {r['max_clustered_p']:.4g}], "
                    f"fragile={r['fragile']}"
                )
            for r in fallback_df.itertuples():
                print(
                    f"  macro nulls {r.snapshot_month}: fallback={r.fallback_rows:,}/{r.total_rows:,}, "
                    f"missing_u={r.missing_unemployment:,}, missing_h={r.missing_state_hpi:,}"
                )
            for r in split_df.itertuples():
                print(
                    f"  calibration {r.split} [mature]: rows={r.rows:,}, loans={r.loans:,}, defaults={r.defaults:,}, "
                    f"observed={r.observed_rate:.4%}, pit_pd={r.mean_pit_pd:.4%}, "
                    f"score_only={r.mean_pit_pd_score_only:.4%}"
                )

            corr_pit, corr_so, corr_pit_dev, corr_pit_oot = run_checks(
                con,
                checks,
                fit_df,
                score_only_fit,
                econ_fit,
                split_df,
                yearly_df,
                fallback_df,
                stability_rows,
                cut_date,
                mature_date,
                dev_cut,
                args.sample,
            )
            print(
                f"  yearly tracking [mature Decembers {int(yearly_df['year'].min())}-{int(yearly_df['year'].max())}]: "
                f"corr_pit={corr_pit:.4f} (dev={corr_pit_dev:.4f}, oot={corr_pit_oot:.4f}) vs corr_so={corr_so:.4f}"
            )
            checks.finish()
            record_run(con, "2.3", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")

        output_dir.mkdir(parents=True, exist_ok=True)
        model_csv = output_dir / "pit_pd_model.csv"
        yearly_csv = output_dir / "pit_pd_by_year.csv"
        stability_csv = output_dir / "pit_pd_term_stability.csv"
        chart_png = output_dir / "pit_pd_vs_observed_by_year.png"

        con.execute(
            f"""
            COPY (
                SELECT model, term, coefficient, std_error, p_value, kept, macro_series, transformation, note
                FROM pit_pd_model
                ORDER BY CASE model WHEN 'with_economy' THEN 1 ELSE 2 END,
                         CASE term
                             WHEN 'intercept' THEN 1
                             WHEN 'score_logodds' THEN 2
                             WHEN 'unemployment_change_12m' THEN 3
                             ELSE 4
                         END
            ) TO '{model_csv}' (HEADER)
            """
        )
        yearly_df[["year", "rows", "observed_rate", "mean_pit_pd", "mean_pit_pd_score_only"]].to_csv(
            yearly_csv, index=False
        )
        pd.DataFrame(stability_rows).to_csv(stability_csv, index=False)
        write_chart(yearly_df, corr_pit, corr_so, corr_pit_oot, dev_cut, chart_png)

        for path in (model_csv, yearly_csv, stability_csv, chart_png):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
        print(
            f"record_run: step=2.3, script={Path(__file__).name}, "
            f"database={'sample' if args.sample else 'full'}, checks={checks.passed}/{checks.total}"
        )
    finally:
        con.close()


if __name__ == "__main__":
    main()
