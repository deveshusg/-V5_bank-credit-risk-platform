import argparse
from datetime import date
import math
import os
from pathlib import Path
import sys
import warnings

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
PD_DIR = REPO_ROOT / "residential_mortgages" / "2_probability_of_default"
for p in (str(REPO_ROOT), str(MODULE_DIR), str(PD_DIR)):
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
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning

import loss_common
import pd_common
from residential_mortgages.shared import (
    Checks,
    connect,
    record_run,
    settings,
)

MAX_FIT_ROWS = 3_000_000
MAX_PVAL = 0.05
MIN_STAGE_DRIVERS = 2
BACKTEST_ABS_WARN = 0.10
BACKTEST_REL_WARN = 0.25
PYTHON_SPOT_CAP = 10_000
SEPARATION_COEF_LIMIT = 15.0
PLUS5_SPREAD_PCT = 5.0

STAGE1_SPECS = [
    ("ltv_ratio", -1, "current_ltv_known / 100.0"),
    ("months_behind_at_default", -1, "months_behind_at_default"),
    ("is_restructuring", 0, "trigger = 'restructuring'"),
    ("hpi_chg_12m", 1, "state_hpi_known(t-1m)/state_hpi_known(t-13m) - 1"),
    ("era_crisis", -1, "default_era = 'crisis'"),
    ("era_pandemic", 0, "default_era = 'pandemic'"),
    ("era_boom", 0, "default_era = 'boom'"),
    ("era_early2000s", 0, "default_era = 'early_2000s'"),
    ("occ_I", -1, "occupancy = 'I'"),
    ("occ_S", -1, "occupancy = 'S'"),
    ("purp_C", 0, "loan_purpose = 'C'"),
    ("purp_R", 0, "loan_purpose = 'R'"),
]

STAGE2_SPECS = [
    ("ltv_ratio", 1, "current_ltv_known / 100.0"),
    ("hpi_chg_12m", -1, "state_hpi_known(t-1m)/state_hpi_known(t-13m) - 1"),
    ("occ_I", 1, "occupancy = 'I'"),
    ("occ_S", 1, "occupancy = 'S'"),
]


def parse_args() -> argparse.Namespace:
    # Choose whether to run workout LGD on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 3.1 workout LGD")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def build_workout_lgd_table(con: duckdb.DuckDBPyConnection, cut_date: date) -> None:
    # Build the workout_lgd table and temporary driver table across all model_sample_lgd episodes
    # Compute CRE36.76 discounted cash flows in DuckDB SQL using contractual note rate and +5pp sensitivity
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE lgd_episode_drivers AS
        WITH idx_states AS (
            SELECT DISTINCT state FROM state_house_prices_monthly
        ),
        ep AS (
            SELECT g.loan_id,
                   g.episode_number,
                   g.default_month,
                   g.split,
                   dr.resolution,
                   dr.era AS default_era,
                   de.end_month,
                   dr.months_to_resolution,
                   de.months_behind_at_default,
                   de.trigger,
                   g.balance_at_default::DOUBLE AS balance_at_default,
                   COALESCE(l.note_rate::DOUBLE, 0.0) AS note_rate,
                   (l.note_rate IS NULL) AS note_rate_missing,
                   l.occupancy,
                   l.loan_purpose,
                   l.first_payment_month,
                   l.loan_term,
                   ltv.current_ltv_known::DOUBLE AS current_ltv_known,
                   COALESCE(s.state, 'US') AS index_state
            FROM model_sample_lgd g
            JOIN default_resolutions dr
              ON dr.loan_id = g.loan_id AND dr.episode_number = g.episode_number
            JOIN default_episodes de
              ON de.loan_id = g.loan_id AND de.episode_number = g.episode_number AND de.version = 'adjusted'
            JOIN ltv_at_default ltv
              ON ltv.loan_id = g.loan_id AND ltv.episode_number = g.episode_number
            JOIN loans_clean l
              ON l.loan_id = g.loan_id
            LEFT JOIN idx_states s
              ON s.state = l.property_state
            WHERE g.default_month <= DATE '{cut_date}'
        )
        SELECT ep.*,
               COALESCE(cel.proceeds_missing, FALSE) AS proceeds_missing,
               CASE
                   WHEN ep.resolution = 'credit exit' THEN
                       COALESCE(
                           cel.unpaid_interest_estimate,
                           COALESCE(ep.months_behind_at_default, 0) * ep.note_rate / 1200.0 * ep.balance_at_default,
                           0.0
                       )
                   ELSE COALESCE(ep.months_behind_at_default, 0) * ep.note_rate / 1200.0 * ep.balance_at_default
               END AS unpaid_interest,
               COALESCE(cel.total_proceeds, 0.0)::DOUBLE AS total_proceeds,
               COALESCE(cel.total_costs, 0.0)::DOUBLE AS total_costs,
               CASE
                   WHEN ep.resolution = 'credit exit'
                       THEN GREATEST(DATEDIFF('month', ep.default_month, LEAST(COALESCE(cel.disposition_date, cel.exit_month), DATE '{cut_date}')), 0)
                   ELSE GREATEST(DATEDIFF('month', ep.default_month, LEAST(ep.end_month, DATE '{cut_date}')), 0)
               END AS months_to_discount,
               COALESCE(ml.principal_forgiven, 0.0)::DOUBLE AS principal_forgiven,
               COALESCE(ml.interest_free_balance, 0.0)::DOUBLE AS interest_free_balance,
               GREATEST(DATEDIFF('month', ep.end_month, ep.first_payment_month + INTERVAL (ep.loan_term) MONTH), 0) AS remaining_term_at_cure,
               (ep.current_ltv_known / 100.0)::DOUBLE AS ltv_ratio,
               (ep.trigger = 'restructuring')::INT AS is_restructuring,
               (ep.default_era = 'crisis')::INT AS era_crisis,
               (ep.default_era = 'pandemic')::INT AS era_pandemic,
               (ep.default_era = 'boom')::INT AS era_boom,
               (ep.default_era = 'early_2000s')::INT AS era_early2000s,
               (ep.occupancy = 'I')::INT AS occ_I,
               (ep.occupancy = 'S')::INT AS occ_S,
               (ep.loan_purpose = 'C')::INT AS purp_C,
               (ep.loan_purpose = 'R')::INT AS purp_R,
               (h1.house_price_index_known_sa / NULLIF(h13.house_price_index_known_sa, 0.0) - 1.0)::DOUBLE AS hpi_chg_12m
        FROM ep
        LEFT JOIN credit_exit_losses cel
          ON cel.loan_id = ep.loan_id AND cel.exit_month = ep.end_month AND ep.resolution = 'credit exit'
        LEFT JOIN modification_losses ml
          ON ml.loan_id = ep.loan_id AND ml.episode_number = ep.episode_number
        LEFT JOIN state_house_prices_monthly h1
          ON h1.state = ep.index_state AND h1.period = ep.default_month - INTERVAL 1 MONTH
        LEFT JOIN state_house_prices_monthly h13
          ON h13.state = ep.index_state AND h13.period = ep.default_month - INTERVAL 13 MONTH
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE workout_lgd AS
        WITH calc AS (
            SELECT loan_id,
                   episode_number,
                   default_month,
                   split,
                   resolution,
                   end_month,
                   months_to_resolution,
                   months_to_discount,
                   note_rate,
                   note_rate_missing,
                   proceeds_missing,
                   FALSE AS open_flag,
                   balance_at_default,
                   unpaid_interest,
                   balance_at_default + unpaid_interest AS ead,
                   CASE
                       WHEN resolution = 'credit exit' THEN
                           total_proceeds / POWER(1.0 + note_rate / 1200.0, months_to_discount)
                       WHEN resolution = 'cured after modification or deferral' THEN
                           (balance_at_default + unpaid_interest)
                           - (
                               principal_forgiven
                               + interest_free_balance * (1.0 - POWER(1.0 + note_rate / 1200.0, -remaining_term_at_cure))
                           ) / POWER(1.0 + note_rate / 1200.0, months_to_discount)
                       ELSE balance_at_default + unpaid_interest
                   END AS discounted_recoveries,
                   CASE
                       WHEN resolution = 'credit exit' THEN
                           total_costs / POWER(1.0 + note_rate / 1200.0, months_to_discount)
                       ELSE 0.0
                   END AS discounted_costs,
                   CASE
                       WHEN resolution = 'credit exit' THEN
                           total_proceeds / POWER(1.0 + (note_rate + {PLUS5_SPREAD_PCT}) / 1200.0, months_to_discount)
                       WHEN resolution = 'cured after modification or deferral' THEN
                           (balance_at_default + unpaid_interest)
                           - (
                               principal_forgiven
                               + interest_free_balance * (1.0 - POWER(1.0 + (note_rate + {PLUS5_SPREAD_PCT}) / 1200.0, -remaining_term_at_cure))
                           ) / POWER(1.0 + (note_rate + {PLUS5_SPREAD_PCT}) / 1200.0, months_to_discount)
                       ELSE balance_at_default + unpaid_interest
                   END AS discounted_recoveries_plus5,
                   CASE
                       WHEN resolution = 'credit exit' THEN
                           total_costs / POWER(1.0 + (note_rate + {PLUS5_SPREAD_PCT}) / 1200.0, months_to_discount)
                       ELSE 0.0
                   END AS discounted_costs_plus5
            FROM lgd_episode_drivers
        )
        SELECT loan_id,
               episode_number,
               default_month,
               split,
               resolution,
               end_month,
               months_to_resolution,
               months_to_discount,
               note_rate,
               note_rate_missing,
               proceeds_missing,
               open_flag,
               balance_at_default,
               unpaid_interest,
               ead,
               discounted_recoveries,
               discounted_costs,
               1.0 - (discounted_recoveries - discounted_costs) / NULLIF(ead, 0.0) AS realised_lgd_unclipped,
               LEAST(GREATEST(1.0 - (discounted_recoveries - discounted_costs) / NULLIF(ead, 0.0), 0.0), 1.0) AS realised_lgd_clipped,
               (1.0 - (discounted_recoveries - discounted_costs) / NULLIF(ead, 0.0)) < 0.0 AS is_gain,
               1.0 - (discounted_recoveries_plus5 - discounted_costs_plus5) / NULLIF(ead, 0.0) AS realised_lgd_plus5_unclipped,
               LEAST(GREATEST(1.0 - (discounted_recoveries_plus5 - discounted_costs_plus5) / NULLIF(ead, 0.0), 0.0), 1.0) AS realised_lgd_plus5_clipped
        FROM calc
        """
    )


def load_dev_train_frame(con: duckdb.DuckDBPyConnection, dev_cut: date) -> tuple[pd.DataFrame, str]:
    # Load narrow development train episode rows for Stage 1 and Stage 2 model fitting
    # Exclude proceeds_missing episodes and cap above MAX_FIT_ROWS using whole-loan HASH(loan_id)
    base_where = f"{loss_common.development_train_filter_sql(dev_cut, 'w.default_month', 'w.split')} AND NOT w.proceeds_missing"
    total_cnt = int(
        con.execute(
            f"SELECT COUNT(*) FROM workout_lgd w WHERE {base_where}"
        ).fetchone()[0]
    )
    if total_cnt > MAX_FIT_ROWS:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE lgd_fit_loans AS
            WITH lc AS (
                SELECT w.loan_id, COUNT(*)::BIGINT AS n_rows
                FROM workout_lgd w
                WHERE {base_where}
                GROUP BY 1
            ),
            ordered AS (
                SELECT loan_id,
                       SUM(n_rows) OVER (ORDER BY HASH(loan_id), loan_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_rows
                FROM lc
            )
            SELECT loan_id FROM ordered WHERE cum_rows <= {MAX_FIT_ROWS}
            """
        )
        loan_filter = "AND w.loan_id IN (SELECT loan_id FROM lgd_fit_loans)"
        cap_note = f"capped from {total_cnt:,} to <= {MAX_FIT_ROWS:,} by whole-loan HASH(loan_id)"
    else:
        loan_filter = ""
        cap_note = f"all {total_cnt:,} development train episodes"

    df = con.execute(
        f"""
        SELECT w.loan_id,
               w.episode_number,
               (w.resolution IN ('cured', 'cured after modification or deferral', 'paid off'))::INT AS is_cure,
               w.realised_lgd_clipped,
               d.ltv_ratio,
               d.months_behind_at_default::DOUBLE AS months_behind_at_default,
               d.is_restructuring::DOUBLE AS is_restructuring,
               d.hpi_chg_12m,
               d.era_crisis::DOUBLE AS era_crisis,
               d.era_pandemic::DOUBLE AS era_pandemic,
               d.era_boom::DOUBLE AS era_boom,
               d.era_early2000s::DOUBLE AS era_early2000s,
               d.occ_I::DOUBLE AS occ_I,
               d.occ_S::DOUBLE AS occ_S,
               d.purp_C::DOUBLE AS purp_C,
               d.purp_R::DOUBLE AS purp_R
        FROM workout_lgd w
        JOIN lgd_episode_drivers d
          ON d.loan_id = w.loan_id AND d.episode_number = w.episode_number
        WHERE {base_where} {loan_filter}
        """
    ).df()
    return df, cap_note


def _fit_stage_model(
    y: np.ndarray,
    x_df: pd.DataFrame,
    groups: np.ndarray,
    is_logit: bool,
):
    # Fit one candidate loan-clustered Logit or Binomial GLM and assess numerical validity
    # Suppress trial convergence warnings while checking rank, convergence, finiteness, and extreme coefs
    x_mat = sm.add_constant(x_df, has_constant="add")
    arr = x_mat.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)) or np.linalg.matrix_rank(arr) < arr.shape[1]:
        return None, False, "singular"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            if is_logit:
                model = sm.Logit(y, x_mat).fit(disp=False, cov_type="cluster", cov_kwds={"groups": groups})
                pd_common.check_logit_fit_valid(model, x_mat)
            else:
                model = sm.GLM(y, x_mat, family=sm.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": groups}
                )
                loss_common.check_glm_fit_valid(model, x_mat)
        except Exception:
            return None, False, "non_converged"
    non_const = model.params.drop("const", errors="ignore")
    if len(non_const) > 0 and float(np.max(np.abs(non_const.to_numpy(dtype=float)))) > SEPARATION_COEF_LIMIT:
        return model, False, "quasi_separation"
    return model, True, "ok"


def select_stage_drivers(
    df: pd.DataFrame,
    y_col: str,
    specs: list[tuple[str, int, str]],
    stage_name: str,
    is_logit: bool,
) -> tuple[list[dict], float, dict[str, float], bool]:
    # Fit a loan-clustered stage regression and drop separated, wrong-sign, or insignificant drivers
    # Iterate one removal at a time until all surviving drivers satisfy sign, p <= 0.05, and convergence
    y = df[y_col].to_numpy(dtype=float)
    groups = df["loan_id"].to_numpy()
    n_rows = len(df)
    n_loans = int(df["loan_id"].nunique())
    sign_map = {name: s for name, s, _ in specs}
    sign_label = {1: "+", -1: "-", 0: "unrestricted"}

    records: dict[str, dict] = {}
    kept: list[str] = []
    for name, exp_s, _ in specs:
        col_vals = df[name].to_numpy(dtype=float)
        if np.any(~np.isfinite(col_vals)) or float(np.std(col_vals)) <= 1e-12:
            records[name] = {
                "stage": stage_name,
                "term": name,
                "expected_sign": sign_label[exp_s],
                "coefficient": None,
                "clustered_se": None,
                "p_value": None,
                "kept": False,
                "reason": "zero_variance" if np.all(np.isfinite(col_vals)) else "missing_values",
                "dev_rows": n_rows,
                "dev_loans": n_loans,
            }
        else:
            kept.append(name)

    final_model = None
    converged_ok = False
    while True:
        x_sub = df[kept].astype(float) if kept else pd.DataFrame(index=df.index)
        model, ok, status = _fit_stage_model(y, x_sub, groups, is_logit=is_logit)
        if not ok:
            if not kept:
                final_model = model
                converged_ok = False
                break
            # Identify the term whose removal restores a clean, non-separated, finite fit
            # Prefer terms with extreme parameter magnitude or non-finite estimates first
            ordered_try = sorted(
                kept,
                key=lambda k: -(
                    abs(float(model.params[k]))
                    if (model is not None and k in model.params and np.isfinite(model.params[k]))
                    else 1e9
                ),
            )
            drop_c = None
            for cand in ordered_try:
                rem = [k for k in kept if k != cand]
                _, ok_rem, _ = _fit_stage_model(y, df[rem].astype(float) if rem else pd.DataFrame(index=df.index), groups, is_logit=is_logit)
                if ok_rem:
                    drop_c = cand
                    break
            if drop_c is None:
                drop_c = ordered_try[0]
            coef_val = float(model.params[drop_c]) if (model is not None and drop_c in model.params and np.isfinite(model.params[drop_c])) else None
            records[drop_c] = {
                "stage": stage_name,
                "term": drop_c,
                "expected_sign": sign_label[sign_map[drop_c]],
                "coefficient": coef_val,
                "clustered_se": None,
                "p_value": None,
                "kept": False,
                "reason": status,
                "dev_rows": n_rows,
                "dev_loans": n_loans,
            }
            kept.remove(drop_c)
            continue

        wrong = [
            c for c in kept
            if sign_map[c] != 0 and float(model.params[c]) * sign_map[c] <= 0.0
        ]
        if wrong:
            drop_c = max(wrong, key=lambda c: abs(float(model.params[c]) / max(float(model.bse[c]), 1e-12)))
            records[drop_c] = {
                "stage": stage_name,
                "term": drop_c,
                "expected_sign": sign_label[sign_map[drop_c]],
                "coefficient": float(model.params[drop_c]),
                "clustered_se": float(model.bse[drop_c]),
                "p_value": float(model.pvalues[drop_c]),
                "kept": False,
                "reason": "wrong_sign",
                "dev_rows": n_rows,
                "dev_loans": n_loans,
            }
            kept.remove(drop_c)
            continue

        insig = [c for c in kept if float(model.pvalues[c]) > MAX_PVAL]
        if insig:
            drop_c = max(insig, key=lambda c: float(model.pvalues[c]))
            records[drop_c] = {
                "stage": stage_name,
                "term": drop_c,
                "expected_sign": sign_label[sign_map[drop_c]],
                "coefficient": float(model.params[drop_c]),
                "clustered_se": float(model.bse[drop_c]),
                "p_value": float(model.pvalues[drop_c]),
                "kept": False,
                "reason": "not_significant",
                "dev_rows": n_rows,
                "dev_loans": n_loans,
            }
            kept.remove(drop_c)
            continue

        final_model = model
        converged_ok = True
        break

    if not converged_ok or final_model is None:
        raise ValueError(f"{stage_name} failed to converge cleanly")

    intercept = float(final_model.params["const"])
    coefs = {c: float(final_model.params[c]) for c in kept}
    out_rows = [
        {
            "stage": stage_name,
            "term": "intercept",
            "expected_sign": None,
            "coefficient": intercept,
            "clustered_se": float(final_model.bse["const"]),
            "p_value": float(final_model.pvalues["const"]),
            "kept": True,
            "reason": "kept",
            "dev_rows": n_rows,
            "dev_loans": n_loans,
        }
    ]
    for name, exp_s, _ in specs:
        if name in coefs:
            out_rows.append(
                {
                    "stage": stage_name,
                    "term": name,
                    "expected_sign": sign_label[exp_s],
                    "coefficient": float(final_model.params[name]),
                    "clustered_se": float(final_model.bse[name]),
                    "p_value": float(final_model.pvalues[name]),
                    "kept": True,
                    "reason": "kept",
                    "dev_rows": n_rows,
                    "dev_loans": n_loans,
                }
            )
        else:
            out_rows.append(records[name])
    return out_rows, intercept, coefs, converged_ok


def write_terms_and_predictions(
    con: duckdb.DuckDBPyConnection,
    term_rows: list[dict],
    s1_intercept: float,
    s1_coefs: dict[str, float],
    s2_intercept: float,
    s2_coefs: dict[str, float],
    mean_cure_lgd: float,
    mature_cut: date,
) -> None:
    # Persist lgd_model_terms and score lgd_predictions across all episodes in DuckDB SQL
    # Evaluate logistic link functions for P(cure) and severity in SQL and blend with mean cure LGD
    con.execute(
        """
        CREATE OR REPLACE TABLE lgd_model_terms (
            stage VARCHAR,
            term VARCHAR,
            expected_sign VARCHAR,
            coefficient DOUBLE,
            clustered_se DOUBLE,
            p_value DOUBLE,
            kept BOOLEAN,
            reason VARCHAR,
            dev_rows INTEGER,
            dev_loans INTEGER
        )
        """
    )
    con.executemany(
        "INSERT INTO lgd_model_terms VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                r["stage"],
                r["term"],
                r["expected_sign"],
                r["coefficient"],
                r["clustered_se"],
                r["p_value"],
                r["kept"],
                r["reason"],
                r["dev_rows"],
                r["dev_loans"],
            )
            for r in term_rows
        ],
    )

    def _linear_sql(intercept: float, coefs: dict[str, float]) -> str:
        # Build the DuckDB SQL linear predictor expression from fitted intercept and coefficients
        # Default missing driver values to 0.0 only after guarding non-null fit columns
        parts = [repr(float(intercept))]
        for col, coef in coefs.items():
            parts.append(f"({repr(float(coef))} * COALESCE(d.{col}::DOUBLE, 0.0))")
        return " + ".join(parts)

    eta1_sql = _linear_sql(s1_intercept, s1_coefs)
    eta2_sql = _linear_sql(s2_intercept, s2_coefs)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE lgd_predictions AS
        WITH scored AS (
            SELECT w.loan_id,
                   w.episode_number,
                   w.default_month,
                   w.split,
                   w.resolution,
                   w.proceeds_missing,
                   {loss_common.mature_lgd_filter_sql(mature_cut, 'w.default_month')} AS mature_window,
                   1.0 / (1.0 + EXP(-GREATEST(LEAST({eta1_sql}, 500.0), -500.0))) AS p_cure,
                   1.0 / (1.0 + EXP(-GREATEST(LEAST({eta2_sql}, 500.0), -500.0))) AS severity_given_no_cure,
                   {repr(float(mean_cure_lgd))}::DOUBLE AS mean_cure_lgd,
                   w.realised_lgd_clipped,
                   w.ead
            FROM workout_lgd w
            JOIN lgd_episode_drivers d
              ON d.loan_id = w.loan_id AND d.episode_number = w.episode_number
        )
        SELECT loan_id,
               episode_number,
               default_month,
               split,
               resolution,
               proceeds_missing,
               mature_window,
               p_cure,
               severity_given_no_cure,
               mean_cure_lgd,
               LEAST(GREATEST((1.0 - p_cure) * severity_given_no_cure + p_cure * mean_cure_lgd, 0.0), 1.0) AS predicted_lgd,
               realised_lgd_clipped,
               ead
        FROM scored
        """
    )


def build_open_workout_development(con: duckdb.DuckDBPyConnection, dev_cut: date) -> tuple[int, float]:
    # Build open_workout_development by applying chain-ladder factors from development years to loss_development
    # Report both pure Chain-Ladder and Bornhuetter-Ferguson ultimate loss rates for open default balances
    dev_year_cut = dev_cut.year - 1 if dev_cut.month < 12 else dev_cut.year
    tri_rows = con.execute(
        """
        SELECT default_year::INTEGER AS default_year,
               ((months_since_default + 1) // 12)::INTEGER AS dev_year,
               cumulative_losses::DOUBLE AS cumulative_losses
        FROM loss_development
        WHERE (months_since_default + 1) % 12 = 0
        ORDER BY 1, 2
        """
    ).fetchall()
    tri_df = pd.DataFrame(tri_rows, columns=["default_year", "dev_year", "cumulative_losses"])
    tri_pivot = tri_df.pivot(index="default_year", columns="dev_year", values="cumulative_losses")
    dev_pivot = tri_pivot.loc[tri_pivot.index <= dev_year_cut]
    links, cdfs = loss_common.chain_ladder_factors(dev_pivot)

    yr_summary = con.execute(
        f"""
        WITH ld AS (
            SELECT default_year::INTEGER AS default_year,
                   MAX(months_since_default)::INTEGER AS max_months_since_default,
                   ((MAX(months_since_default) + 1) // 12)::INTEGER AS dev_year,
                   BOOL_AND(year_closed) AS year_closed,
                   MAX(cumulative_losses)::DOUBLE AS cumulative_losses_to_date
            FROM loss_development
            GROUP BY 1
        ),
        dr AS (
            SELECT YEAR(default_month)::INTEGER AS default_year,
                   COUNT(*)::INTEGER AS total_episodes,
                   COUNT(*) FILTER (WHERE resolution = 'unresolved')::INTEGER AS open_episodes,
                   SUM(balance_at_default)::DOUBLE AS total_balance,
                   COALESCE(SUM(balance_at_default) FILTER (WHERE resolution = 'unresolved'), 0.0)::DOUBLE AS open_balance
            FROM default_resolutions
            GROUP BY 1
        )
        SELECT ld.default_year,
               ld.dev_year,
               ld.max_months_since_default,
               ld.year_closed,
               (ld.default_year <= {dev_year_cut}) AS is_dev_year,
               dr.total_episodes,
               dr.open_episodes,
               dr.total_balance,
               dr.open_balance,
               ld.cumulative_losses_to_date
        FROM ld
        JOIN dr USING (default_year)
        ORDER BY 1
        """
    ).df()

    closed_dev = yr_summary[(yr_summary["is_dev_year"]) & (yr_summary["year_closed"])]
    prior_loss_rate = (
        float(closed_dev["cumulative_losses_to_date"].sum()) / float(closed_dev["total_balance"].sum())
        if not closed_dev.empty and float(closed_dev["total_balance"].sum()) > 0.0
        else 0.0
    )

    records = []
    for _, r in yr_summary.iterrows():
        dy = int(r["dev_year"])
        lf = float(links.get(dy, 1.0))
        cdf = float(cdfs.get(dy, 1.0))
        pct_dev = 1.0 / cdf if cdf > 0.0 else 1.0
        cum_loss = float(r["cumulative_losses_to_date"])
        tot_bal = float(r["total_balance"])
        open_bal = float(r["open_balance"])
        closed = bool(r["year_closed"])

        if closed:
            cl_ult = cum_loss
            bf_ult = cum_loss
        else:
            cl_ult = cum_loss * cdf
            bf_ult = cum_loss + (1.0 - pct_dev) * prior_loss_rate * tot_bal

        open_exp_cl = min(max(cl_ult - cum_loss, 0.0), open_bal) if (not closed and open_bal > 0.0) else 0.0
        open_exp_bf = min(max(bf_ult - cum_loss, 0.0), open_bal) if (not closed and open_bal > 0.0) else 0.0
        records.append(
            (
                int(r["default_year"]),
                dy,
                int(r["max_months_since_default"]),
                closed,
                bool(r["is_dev_year"]),
                int(r["total_episodes"]),
                int(r["open_episodes"]),
                tot_bal,
                open_bal,
                cum_loss,
                lf,
                cdf,
                pct_dev,
                cl_ult,
                cl_ult / tot_bal if tot_bal > 0.0 else 0.0,
                bf_ult,
                bf_ult / tot_bal if tot_bal > 0.0 else 0.0,
                open_exp_cl,
                open_exp_bf,
                open_exp_cl / open_bal if open_bal > 0.0 else None,
                open_exp_bf / open_bal if open_bal > 0.0 else None,
            )
        )

    con.execute(
        """
        CREATE OR REPLACE TABLE open_workout_development (
            default_year INTEGER,
            dev_year INTEGER,
            max_months_since_default INTEGER,
            year_closed BOOLEAN,
            is_dev_year BOOLEAN,
            total_episodes INTEGER,
            open_episodes INTEGER,
            total_balance DOUBLE,
            open_balance DOUBLE,
            cumulative_losses_to_date DOUBLE,
            link_factor DOUBLE,
            cdf_to_ultimate DOUBLE,
            pct_developed DOUBLE,
            cl_ultimate_loss DOUBLE,
            cl_ultimate_loss_rate DOUBLE,
            bf_ultimate_loss DOUBLE,
            bf_ultimate_loss_rate DOUBLE,
            open_expected_loss_cl DOUBLE,
            open_expected_loss_bf DOUBLE,
            open_ultimate_loss_rate_cl DOUBLE,
            open_ultimate_loss_rate_bf DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO open_workout_development VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        records,
    )
    open_cnt = int(yr_summary["open_episodes"].sum())
    open_bal_tot = float(yr_summary["open_balance"].sum())
    tot_open_bf = sum(rec[18] for rec in records)
    return open_cnt, (tot_open_bf / open_bal_tot if open_bal_tot > 0.0 else 0.0)


def run_checks(
    con: duckdb.DuckDBPyConnection,
    checks: Checks,
    sample: bool,
    cut_date: date,
    dev_cut: date,
    mature_cut: date,
    s1_terms: list[dict],
    s2_terms: list[dict],
) -> list[dict]:
    # Execute all seven independent verification and back-test checks inside the transaction
    # Return back-test summary rows for CSV export while registering PASS, WARN, or FAIL lines
    for name, ok, detail in loss_common.run_self_tests():
        checks.add(name, ok, detail)

    # Check 2: key parity both ways and resolution parity against model_sample_lgd and default_resolutions
    key_counts = con.execute(
        """
        SELECT (SELECT COUNT(*) - COUNT(DISTINCT (loan_id, episode_number)) FROM workout_lgd),
               (SELECT COUNT(*) FROM (SELECT loan_id, episode_number FROM model_sample_lgd EXCEPT SELECT loan_id, episode_number FROM workout_lgd)),
               (SELECT COUNT(*) FROM (SELECT loan_id, episode_number FROM workout_lgd EXCEPT SELECT loan_id, episode_number FROM model_sample_lgd)),
               (SELECT COUNT(*) FROM workout_lgd w JOIN default_resolutions dr USING (loan_id, episode_number) WHERE w.resolution <> dr.resolution),
               (SELECT COUNT(*) FROM (SELECT loan_id, episode_number FROM workout_lgd EXCEPT SELECT loan_id, episode_number FROM lgd_predictions)),
               (SELECT COUNT(*) FROM (SELECT loan_id, episode_number FROM lgd_predictions EXCEPT SELECT loan_id, episode_number FROM workout_lgd))
        """
    ).fetchone()
    checks.add(
        "workout_lgd_keys_and_resolution",
        all(int(v) == 0 for v in key_counts),
        f"dups={key_counts[0]}, missing_in_lgd={key_counts[1]}, extra_in_lgd={key_counts[2]}, "
        f"res_mismatch={key_counts[3]}, missing_pred={key_counts[4]}, extra_pred={key_counts[5]}",
    )

    # Check 3: second independent SQL recompute directly from raw workout_cash_flows and modification_losses
    recomp_sql = f"""
        SELECT g.loan_id,
               g.episode_number,
               CASE
                   WHEN g.resolution = 'credit exit' THEN
                       g.balance_at_default::DOUBLE + COALESCE(
                           g.balance_at_default::DOUBLE * l.note_rate::DOUBLE / 1200.0
                               * GREATEST(DATEDIFF('month', wcf.last_paid_date, wcf.exit_month), 0),
                           0.0
                       )
                   ELSE g.balance_at_default::DOUBLE
                        + COALESCE(de.months_behind_at_default, 0) * COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0 * g.balance_at_default::DOUBLE
               END AS ead,
               CASE
                   WHEN g.resolution = 'credit exit' THEN
                       (COALESCE(wcf.net_sales_proceeds, 0) + COALESCE(wcf.credit_enhancement_proceeds, 0)
                        + COALESCE(wcf.repurchase_make_whole_proceeds, 0) + COALESCE(wcf.other_foreclosure_proceeds, 0))::DOUBLE
                       / POWER(
                           1.0 + COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0,
                           GREATEST(DATEDIFF('month', g.default_month, LEAST(COALESCE(wcf.disposition_date, wcf.exit_month), DATE '{cut_date}')), 0)
                       )
                   WHEN g.resolution = 'cured after modification or deferral' THEN
                       (
                           g.balance_at_default::DOUBLE
                           + COALESCE(de.months_behind_at_default, 0) * COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0 * g.balance_at_default::DOUBLE
                       )
                       - (
                           COALESCE(ml.principal_forgiven, 0)::DOUBLE
                           + COALESCE(ml.interest_free_balance, 0)::DOUBLE * (
                               1.0 - POWER(
                                   1.0 + COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0,
                                   -GREATEST(DATEDIFF('month', de.end_month, l.first_payment_month + INTERVAL (l.loan_term) MONTH), 0)
                               )
                           )
                       ) / POWER(
                           1.0 + COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0,
                           GREATEST(DATEDIFF('month', g.default_month, LEAST(de.end_month, DATE '{cut_date}')), 0)
                       )
                   ELSE g.balance_at_default::DOUBLE
                        + COALESCE(de.months_behind_at_default, 0) * COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0 * g.balance_at_default::DOUBLE
               END AS discounted_recoveries,
               CASE
                   WHEN g.resolution = 'credit exit' THEN
                       (COALESCE(wcf.foreclosure_costs, 0) + COALESCE(wcf.preservation_repair_costs, 0)
                        + COALESCE(wcf.asset_recovery_costs, 0) + COALESCE(wcf.misc_holding_expenses, 0)
                        + COALESCE(wcf.holding_taxes, 0))::DOUBLE
                       / POWER(
                           1.0 + COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0,
                           GREATEST(DATEDIFF('month', g.default_month, LEAST(COALESCE(wcf.disposition_date, wcf.exit_month), DATE '{cut_date}')), 0)
                       )
                   ELSE 0.0
               END AS discounted_costs,
               CASE
                   WHEN g.resolution = 'credit exit' THEN
                       1.0 - (
                           (
                               (COALESCE(wcf.net_sales_proceeds, 0) + COALESCE(wcf.credit_enhancement_proceeds, 0)
                                + COALESCE(wcf.repurchase_make_whole_proceeds, 0) + COALESCE(wcf.other_foreclosure_proceeds, 0))::DOUBLE
                               - (COALESCE(wcf.foreclosure_costs, 0) + COALESCE(wcf.preservation_repair_costs, 0)
                                  + COALESCE(wcf.asset_recovery_costs, 0) + COALESCE(wcf.misc_holding_expenses, 0)
                                  + COALESCE(wcf.holding_taxes, 0))::DOUBLE
                           ) / POWER(
                               1.0 + COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0,
                               GREATEST(DATEDIFF('month', g.default_month, LEAST(COALESCE(wcf.disposition_date, wcf.exit_month), DATE '{cut_date}')), 0)
                           )
                       ) / NULLIF(
                           g.balance_at_default::DOUBLE + COALESCE(
                               g.balance_at_default::DOUBLE * l.note_rate::DOUBLE / 1200.0
                                   * GREATEST(DATEDIFF('month', wcf.last_paid_date, wcf.exit_month), 0),
                               0.0
                           ),
                           0.0
                       )
                   WHEN g.resolution = 'cured after modification or deferral' THEN
                       (
                           (
                               COALESCE(ml.principal_forgiven, 0)::DOUBLE
                               + COALESCE(ml.interest_free_balance, 0)::DOUBLE * (
                                   1.0 - POWER(
                                       1.0 + COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0,
                                       -GREATEST(DATEDIFF('month', de.end_month, l.first_payment_month + INTERVAL (l.loan_term) MONTH), 0)
                                   )
                               )
                           ) / POWER(
                               1.0 + COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0,
                               GREATEST(DATEDIFF('month', g.default_month, LEAST(de.end_month, DATE '{cut_date}')), 0)
                           )
                       ) / NULLIF(
                           g.balance_at_default::DOUBLE
                           + COALESCE(de.months_behind_at_default, 0) * COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0 * g.balance_at_default::DOUBLE,
                           0.0
                       )
                   ELSE 0.0
               END AS realised_lgd_unclipped
        FROM model_sample_lgd g
        JOIN default_episodes de
          ON de.loan_id = g.loan_id AND de.episode_number = g.episode_number AND de.version = 'adjusted'
        JOIN loans_clean l
          ON l.loan_id = g.loan_id
        LEFT JOIN workout_cash_flows wcf
          ON wcf.loan_id = g.loan_id AND wcf.exit_month = de.end_month AND g.resolution = 'credit exit'
        LEFT JOIN modification_losses ml
          ON ml.loan_id = g.loan_id AND ml.episode_number = g.episode_number
    """
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "realised_lgd_sql_recompute",
        "SELECT loan_id, episode_number, ead, discounted_recoveries, discounted_costs, realised_lgd_unclipped FROM workout_lgd",
        recomp_sql,
        keys=["loan_id", "episode_number"],
        values=["ead", "discounted_recoveries", "discounted_costs", "realised_lgd_unclipped"],
        rel_tol=1e-9,
        abs_tol=1e-12,
    )

    # Check 4: Python discounting recompute (all sample episodes, hash-random 10,000 on full)
    limit_sql = "" if sample else f"ORDER BY HASH(w.loan_id), w.loan_id, w.episode_number LIMIT {PYTHON_SPOT_CAP}"
    spot_rows = con.execute(
        f"""
        SELECT w.resolution,
               w.ead,
               w.note_rate,
               w.months_to_discount,
               d.total_proceeds,
               d.total_costs,
               d.principal_forgiven,
               d.interest_free_balance,
               d.remaining_term_at_cure,
               w.discounted_recoveries,
               w.discounted_costs,
               w.realised_lgd_unclipped,
               w.realised_lgd_plus5_unclipped
        FROM workout_lgd w
        JOIN lgd_episode_drivers d
          ON d.loan_id = w.loan_id AND d.episode_number = w.episode_number
        {limit_sql}
        """
    ).fetchall()
    max_disc_diff = 0.0
    for (
        res, ead, rate, m_disc, proc, cost, p_forg, def_bal, rem_m,
        st_rec, st_cost, st_lgd, st_lgd_p5,
    ) in spot_rows:
        if res == "credit exit":
            py_rec = loss_common.present_value(proc, rate, m_disc)
            py_cost = loss_common.present_value(cost, rate, m_disc)
            py_lgd = 1.0 - (py_rec - py_cost) / ead
            py_rec5 = loss_common.present_value(proc, rate, m_disc, add_spread_pct=PLUS5_SPREAD_PCT)
            py_cost5 = loss_common.present_value(cost, rate, m_disc, add_spread_pct=PLUS5_SPREAD_PCT)
            py_lgd5 = 1.0 - (py_rec5 - py_cost5) / ead
        elif res == "cured after modification or deferral":
            py_loss = loss_common.present_value(p_forg, rate, m_disc) + loss_common.deferred_balance_lost_interest_pv(
                def_bal, rate, rem_m, m_disc
            )
            py_rec = ead - py_loss
            py_cost = 0.0
            py_lgd = py_loss / ead
            py_loss5 = loss_common.present_value(
                p_forg, rate, m_disc, add_spread_pct=PLUS5_SPREAD_PCT
            ) + loss_common.deferred_balance_lost_interest_pv(
                def_bal, rate, rem_m, m_disc, add_spread_pct=PLUS5_SPREAD_PCT
            )
            py_lgd5 = py_loss5 / ead
        else:
            py_rec, py_cost, py_lgd, py_lgd5 = ead, 0.0, 0.0, 0.0

        for a, b in ((py_rec, st_rec), (py_cost, st_cost), (py_lgd, st_lgd), (py_lgd5, st_lgd_p5)):
            denom = max(1.0, abs(a), abs(b))
            max_disc_diff = max(max_disc_diff, abs(a - b) / denom)
    checks.add(
        "discounting_python_recompute",
        max_disc_diff < 1e-9,
        f"checked {len(spot_rows):,} episodes, max_rel_diff={max_disc_diff:.2e}",
    )

    # Check 5: prediction bounds in [0, 1] and minimum kept drivers per stage
    bounds = con.execute(
        """
        SELECT COUNT(*) FILTER (
                   WHERE p_cure IS NULL OR NOT ISFINITE(p_cure) OR p_cure < 0.0 OR p_cure > 1.0
                      OR severity_given_no_cure IS NULL OR NOT ISFINITE(severity_given_no_cure)
                      OR severity_given_no_cure < 0.0 OR severity_given_no_cure > 1.0
                      OR predicted_lgd IS NULL OR NOT ISFINITE(predicted_lgd)
                      OR predicted_lgd < 0.0 OR predicted_lgd > 1.0
                      OR realised_lgd_clipped < 0.0 OR realised_lgd_clipped > 1.0
               ),
               COUNT(*)
        FROM lgd_predictions
        """
    ).fetchone()
    s1_kept = [r["term"] for r in s1_terms if r["kept"] and r["term"] != "intercept"]
    s2_kept = [r["term"] for r in s2_terms if r["kept"] and r["term"] != "intercept"]
    checks.add(
        "predictions_bounded_0_1",
        int(bounds[0]) == 0,
        f"all {int(bounds[1]):,} episodes finite with p_cure, severity, predicted_lgd, realised_lgd in [0, 1]; out_of_bounds={bounds[0]}",
    )
    checks.add(
        "stage1_minimum_drivers",
        len(s1_kept) >= MIN_STAGE_DRIVERS,
        f"kept {len(s1_kept)} cure drivers ({', '.join(s1_kept) or 'none'}; minimum {MIN_STAGE_DRIVERS})",
    )
    if len(s2_kept) >= MIN_STAGE_DRIVERS:
        checks.add(
            "stage2_minimum_drivers",
            True,
            f"kept {len(s2_kept)} severity drivers ({', '.join(s2_kept)}; minimum {MIN_STAGE_DRIVERS})",
        )
    elif sample:
        checks.warn(
            "stage2_minimum_drivers",
            f"kept {len(s2_kept)} severity driver(s) ({', '.join(s2_kept) or 'intercept_only'}) at p<=0.05 on sample credit exits; full run requires >= {MIN_STAGE_DRIVERS}",
        )
    else:
        checks.add(
            "stage2_minimum_drivers",
            False,
            f"kept {len(s2_kept)} severity drivers ({', '.join(s2_kept) or 'none'}; minimum {MIN_STAGE_DRIVERS})",
        )

    # Check 6: mature closed back-tests on train (info), test, and out_of_time
    bt_rows = []
    splits_cfg = [
        ("train_mature", f"split = 'train' AND default_month <= DATE '{dev_cut}' AND mature_window AND NOT proceeds_missing", True),
        ("test_mature", "split = 'test' AND mature_window AND NOT proceeds_missing", False),
        ("out_of_time_mature", "split = 'out_of_time' AND mature_window AND NOT proceeds_missing", False),
    ]
    for label, where_sql, is_info in splits_cfg:
        sub = con.execute(
            f"""
            SELECT loan_id,
                   predicted_lgd,
                   realised_lgd_clipped,
                   (resolution IN ('cured', 'cured after modification or deferral', 'paid off'))::INT AS is_cure,
                   p_cure
            FROM lgd_predictions
            WHERE {where_sql}
            """
        ).df()
        metrics = loss_common.loan_bootstrap_lgd_metrics(
            sub["loan_id"],
            sub["predicted_lgd"],
            sub["realised_lgd_clipped"],
            is_cure=sub["is_cure"],
            p_cure=sub["p_cure"],
        )
        n_cures = int(sub["is_cure"].sum()) if not sub.empty else 0
        n_exits = int((1 - sub["is_cure"]).sum()) if not sub.empty else 0
        abs_d = metrics["abs_diff"]
        rel_d = metrics["rel_diff"]
        cal_warn = (
            math.isnan(abs_d)
            or abs(abs_d) > BACKTEST_ABS_WARN
            or (math.isfinite(rel_d) and abs(rel_d) > BACKTEST_REL_WARN)
        )
        verdict = "INFO" if is_info else ("WARN" if cal_warn else "PASS")
        bt_rows.append(
            {
                "segment": label,
                "rows": metrics["rows"],
                "loans": metrics["loans"],
                "cures": n_cures,
                "credit_exits": n_exits,
                "mean_pred_lgd": metrics["mean_pred"],
                "mean_realised_lgd": metrics["mean_realised"],
                "abs_diff": abs_d,
                "rel_diff": rel_d,
                "abs_diff_ci_lo": metrics["abs_diff_ci_lo"],
                "abs_diff_ci_hi": metrics["abs_diff_ci_hi"],
                "spearman_r": metrics["spearman_r"],
                "spearman_ci_lo": metrics["spearman_ci_lo"],
                "spearman_ci_hi": metrics["spearman_ci_hi"],
                "cure_auc": metrics["cure_auc"],
                "cure_auc_ci_lo": metrics["cure_auc_ci_lo"],
                "cure_auc_ci_hi": metrics["cure_auc_ci_hi"],
                "verdict": verdict,
            }
        )
        if not is_info:
            detail_cal = (
                f"n={metrics['rows']:,} ({metrics['loans']:,} loans), pred={metrics['mean_pred']:.4f} vs "
                f"real={metrics['mean_realised']:.4f}, diff={abs_d:+.4f} "
                f"[{metrics['abs_diff_ci_lo']:+.4f}, {metrics['abs_diff_ci_hi']:+.4f}], rel={rel_d:+.1%}"
            )
            if cal_warn:
                checks.warn(f"backtest_calibration_{label}", detail_cal)
            else:
                checks.add(f"backtest_calibration_{label}", True, detail_cal)

            rho_ok = math.isfinite(metrics["spearman_r"]) and metrics["spearman_r"] > 0.0
            detail_rank = (
                f"spearman={metrics['spearman_r']:.4f} [{metrics['spearman_ci_lo']:.4f}, {metrics['spearman_ci_hi']:.4f}], "
                f"cure_auc={metrics['cure_auc']:.4f} [{metrics['cure_auc_ci_lo']:.4f}, {metrics['cure_auc_ci_hi']:.4f}]"
            )
            if label == "test_mature":
                checks.add(
                    f"backtest_rank_{label}",
                    rho_ok and (math.isnan(metrics["cure_auc"]) or metrics["cure_auc"] > 0.50),
                    detail_rank,
                )
            elif rho_ok and (math.isnan(metrics["cure_auc"]) or metrics["cure_auc"] > 0.50):
                checks.add(f"backtest_rank_{label}", True, detail_rank)
            else:
                checks.warn(f"backtest_rank_{label}", detail_rank)

    # Record immature and missing-proceeds coverage rows for audit completeness
    # Keep excluded cohorts out of back-test gates and count them explicitly
    imm_oot = con.execute(
        """
        SELECT COUNT(*),
               COUNT(DISTINCT loan_id),
               AVG(predicted_lgd),
               AVG(realised_lgd_clipped)
        FROM lgd_predictions
        WHERE split = 'out_of_time' AND NOT mature_window AND NOT proceeds_missing
        """
    ).fetchone()
    bt_rows.append(
        {
            "segment": "out_of_time_immature_excluded",
            "rows": int(imm_oot[0]),
            "loans": int(imm_oot[1]),
            "cures": None,
            "credit_exits": None,
            "mean_pred_lgd": float(imm_oot[2]) if imm_oot[2] is not None else None,
            "mean_realised_lgd": float(imm_oot[3]) if imm_oot[3] is not None else None,
            "abs_diff": None,
            "rel_diff": None,
            "abs_diff_ci_lo": None,
            "abs_diff_ci_hi": None,
            "spearman_r": None,
            "spearman_ci_lo": None,
            "spearman_ci_hi": None,
            "cure_auc": None,
            "cure_auc_ci_lo": None,
            "cure_auc_ci_hi": None,
            "verdict": "EXCLUDED_IMMATURE",
        }
    )

    # Check 7: independent SQL recompute of chain-ladder development factors from loss_development
    dev_year_cut = dev_cut.year - 1 if dev_cut.month < 12 else dev_cut.year
    cl_sql = f"""
        WITH annual AS (
            SELECT default_year::INTEGER AS default_year,
                   ((months_since_default + 1) // 12)::INTEGER AS dev_year,
                   cumulative_losses::DOUBLE AS cum_loss
            FROM loss_development
            WHERE (months_since_default + 1) % 12 = 0
              AND default_year <= {dev_year_cut}
        ),
        pairs AS (
            SELECT dev_year,
                   cum_loss AS c1,
                   LEAD(cum_loss) OVER (PARTITION BY default_year ORDER BY dev_year) AS c2
            FROM annual
        ),
        links AS (
            SELECT dev_year,
                   CASE
                       WHEN SUM(c1) FILTER (WHERE c2 IS NOT NULL) > 0.0
                           THEN SUM(c2) FILTER (WHERE c2 IS NOT NULL) / SUM(c1) FILTER (WHERE c2 IS NOT NULL)
                       ELSE 1.0
                   END AS link_factor
            FROM pairs
            GROUP BY dev_year
        ),
        cdfs AS (
            SELECT dev_year,
                   link_factor,
                   EXP(SUM(LN(link_factor)) OVER (ORDER BY dev_year DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)) AS cdf_to_ultimate
            FROM links
        ),
        yr AS (
            SELECT default_year::INTEGER AS default_year,
                   ((MAX(months_since_default) + 1) // 12)::INTEGER AS dev_year
            FROM loss_development
            GROUP BY 1
        )
        SELECT yr.default_year,
               c.link_factor,
               c.cdf_to_ultimate
        FROM yr
        JOIN cdfs c USING (dev_year)
    """
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "chain_ladder_second_way_recompute",
        "SELECT default_year, link_factor, cdf_to_ultimate FROM open_workout_development",
        cl_sql,
        keys=["default_year"],
        values=["link_factor", "cdf_to_ultimate"],
        rel_tol=1e-9,
        abs_tol=1e-12,
    )
    return bt_rows


def write_outputs(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    sample: bool,
    bt_rows: list[dict],
    mature_cut: date,
) -> list[Path]:
    # Export workout_lgd_by_year, lgd_model_terms, lgd_backtest CSVs and workout_lgd_by_year.png after commit
    # Compute yearly averages with note_rate +5pp sensitivity and plot realised LGD alongside cure share
    output_dir.mkdir(parents=True, exist_ok=True)
    by_year = con.execute(
        """
        WITH res_yr AS (
            SELECT YEAR(default_month)::INTEGER AS default_year,
                   COUNT(*)::INTEGER AS total_episodes,
                   COUNT(*) FILTER (WHERE resolution = 'unresolved')::INTEGER AS unresolved_episodes,
                   COUNT(*) FILTER (WHERE resolution = 'other exit')::INTEGER AS other_exit_episodes
            FROM default_resolutions
            GROUP BY 1
        ),
        lgd_yr AS (
            SELECT YEAR(w.default_month)::INTEGER AS default_year,
                   COUNT(*)::INTEGER AS closed_episodes,
                   COUNT(*) FILTER (WHERE w.proceeds_missing)::INTEGER AS proceeds_missing_count,
                   COUNT(*) FILTER (WHERE w.is_gain)::INTEGER AS gains_count,
                   COUNT(*) FILTER (WHERE w.resolution = 'credit exit')::INTEGER AS credit_exits,
                   COUNT(*) FILTER (WHERE w.resolution IN ('cured', 'cured after modification or deferral', 'paid off'))::INTEGER AS cure_count,
                   AVG(w.ead) AS mean_ead,
                   AVG(w.realised_lgd_clipped) AS realised_mean_lgd,
                   AVG(w.realised_lgd_unclipped) AS realised_mean_lgd_unclipped,
                   AVG(w.realised_lgd_plus5_clipped) AS realised_mean_lgd_plus5,
                   AVG(p.predicted_lgd) AS predicted_mean_lgd
            FROM workout_lgd w
            JOIN lgd_predictions p USING (loan_id, episode_number)
            GROUP BY 1
        )
        SELECT r.default_year,
               r.total_episodes,
               COALESCE(l.closed_episodes, 0) AS closed_episodes,
               r.unresolved_episodes,
               r.other_exit_episodes,
               COALESCE(l.proceeds_missing_count, 0) AS proceeds_missing_count,
               COALESCE(l.gains_count, 0) AS gains_count,
               COALESCE(l.credit_exits, 0) AS credit_exits,
               COALESCE(l.cure_count, 0) AS cure_count,
               CASE WHEN COALESCE(l.closed_episodes, 0) > 0
                    THEN l.cure_count::DOUBLE / l.closed_episodes::DOUBLE ELSE NULL END AS cure_share,
               l.mean_ead,
               l.realised_mean_lgd,
               l.realised_mean_lgd_unclipped,
               l.realised_mean_lgd_plus5,
               l.realised_mean_lgd_plus5 - l.realised_mean_lgd AS note_rate_plus5_delta,
               l.predicted_mean_lgd
        FROM res_yr r
        LEFT JOIN lgd_yr l USING (default_year)
        ORDER BY 1
        """
    ).df()
    p_year = output_dir / "workout_lgd_by_year.csv"
    by_year.to_csv(p_year, index=False)

    p_terms = output_dir / "lgd_model_terms.csv"
    con.execute(f"COPY (SELECT * FROM lgd_model_terms) TO '{p_terms}' (HEADER)")

    p_bt = output_dir / "lgd_backtest.csv"
    pd.DataFrame(bt_rows).to_csv(p_bt, index=False)

    p_open = output_dir / "open_workout_development.csv"
    con.execute(f"COPY (SELECT * FROM open_workout_development) TO '{p_open}' (HEADER)")

    # Build two-panel chart: top panel realised LGD (+5pp sensitivity dashed), bottom panel cure share
    # Highlight immature cohorts after mature_cut so low interim loss rates are never mistaken for final losses
    plot_df = by_year[by_year["closed_episodes"] > 0].copy()
    yrs = plot_df["default_year"].to_numpy(dtype=int)
    lgd_pct = plot_df["realised_mean_lgd"].to_numpy(dtype=float) * 100.0
    lgd_p5_pct = plot_df["realised_mean_lgd_plus5"].to_numpy(dtype=float) * 100.0
    cure_pct = plot_df["cure_share"].to_numpy(dtype=float) * 100.0

    mature_mask = yrs <= mature_cut.year
    peak_idx = int(np.argmax(np.where(mature_mask, lgd_pct, -1.0)))
    peak_yr, peak_lgd = int(yrs[peak_idx]), float(lgd_pct[peak_idx])
    min_cure_idx = int(np.argmin(np.where(mature_mask, cure_pct, 999.0)))
    min_cure_yr, min_cure_val = int(yrs[min_cure_idx]), float(cure_pct[min_cure_idx])
    mature_mean_lgd = float(np.mean(lgd_pct[mature_mask])) if np.any(mature_mask) else float(np.mean(lgd_pct))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True, facecolor="white")
    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if np.any(~mature_mask):
            ax.axvspan(mature_cut.year + 0.5, yrs.max() + 0.5, color="#edf2f7", alpha=0.9, zorder=0)

    ax1.bar(yrs, lgd_pct, color=["#c53030" if m else "#a0aec0" for m in mature_mask], width=0.72, zorder=2, label="Realised LGD (note rate)")
    ax1.plot(yrs, lgd_p5_pct, color="#1a202c", ls="--", lw=1.4, marker="o", ms=3.5, zorder=3, label="Sensitivity (note rate + 5pp)")
    ax1.text(peak_yr - 0.15, peak_lgd + 2.8, f"{peak_yr}: {peak_lgd:.1f}%", ha="right", va="bottom", fontsize=8.5, fontweight="bold", color="#9b2c2c")
    ax1.set_ylabel("Mean realised LGD (%)")
    ax1.set_ylim(0, max(float(np.nanmax(lgd_p5_pct)) * 1.28, 12.0))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax1.legend(frameon=False, loc="upper left", fontsize=8.5)

    ax2.plot(yrs, cure_pct, color="#2b6cb0", lw=2.0, marker="o", ms=4.5, zorder=3)
    ax2.fill_between(yrs, cure_pct, 0, color="#ebf8ff", alpha=0.7, zorder=1)
    ax2.text(min_cure_yr, min_cure_val - 6.0, f"{min_cure_yr}: {min_cure_val:.0f}%", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#2b6cb0")
    for yr_v, cv in zip(yrs, cure_pct):
        if yr_v in (2020, 2021):
            ax2.text(yr_v, min(cv + 3.0, 102.0), f"{cv:.0f}%", ha="center", va="bottom", fontsize=8, color="#2b6cb0")
    if np.any(~mature_mask):
        ax1.text(
            (mature_cut.year + 0.5 + yrs.max() + 0.5) / 2.0,
            ax1.get_ylim()[1] * 0.92,
            "Immature\n(open cases)",
            fontsize=8, color="#4a5568", va="top", ha="center",
        )
    ax2.set_ylabel("Cure / payoff share (%)")
    ax2.set_xlabel("Default year")
    ax2.set_ylim(0, 112)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax2.set_xticks(yrs[::2] if len(yrs) > 14 else yrs)

    db_lbl = "sample" if sample else "full"
    fig.suptitle(
        f"Realised workout LGD peaked at {peak_lgd:.1f}% in {peak_yr}; mature LGD averaged {mature_mean_lgd:.1f}%",
        x=0.06, y=0.97, ha="left", fontsize=12.5, fontweight="bold", color="#1a202c",
    )
    ax1.set_title(
        f"Discounted economic LGD (CRE36.76, clipped [0, 1]; mature mean {mature_mean_lgd:.1f}%) and cure share by default year ({db_lbl} database)",
        loc="left", fontsize=9.5, color="#4a5568", pad=10,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p_chart = output_dir / "workout_lgd_by_year.png"
    fig.savefig(p_chart, dpi=300, facecolor="white")
    plt.close(fig)
    return [p_year, p_terms, p_bt, p_open, p_chart]


def main() -> None:
    # Build workout_lgd, fit the two-stage cure/severity model, run checks in one transaction, then export files
    # Roll back automatically if any check fails before COMMIT
    args = parse_args()
    checks = Checks()
    cfg = settings()
    cut_date = date.fromisoformat(cfg["data"]["data_cut_month"] + "-01")
    mature_cut = loss_common.mature_lgd_cutoff_date(cfg["data"]["data_cut_month"])
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            dev_cut = loss_common.development_default_cut(con, "model_sample_lgd", "default_month")
            build_workout_lgd_table(con, cut_date)

            dev_df, cap_note = load_dev_train_frame(con, dev_cut)
            s1_terms, s1_int, s1_coefs, _ = select_stage_drivers(
                dev_df, "is_cure", STAGE1_SPECS, "stage1_cure", is_logit=True
            )
            sev_df = dev_df[dev_df["is_cure"] == 0].copy()
            s2_terms, s2_int, s2_coefs, _ = select_stage_drivers(
                sev_df, "realised_lgd_clipped", STAGE2_SPECS, "stage2_severity", is_logit=False
            )
            cure_df = dev_df[dev_df["is_cure"] == 1]
            mean_cure_lgd = float(cure_df["realised_lgd_clipped"].mean()) if not cure_df.empty else 0.0

            all_terms = s1_terms + s2_terms
            write_terms_and_predictions(
                con, all_terms, s1_int, s1_coefs, s2_int, s2_coefs, mean_cure_lgd, mature_cut
            )
            open_cnt, open_bf_rate = build_open_workout_development(con, dev_cut)

            ctrl = con.execute(
                """
                SELECT COUNT(*),
                       COUNT(*) FILTER (WHERE proceeds_missing),
                       COUNT(*) FILTER (WHERE is_gain),
                       COUNT(*) FILTER (WHERE note_rate_missing),
                       AVG(realised_lgd_clipped),
                       AVG(realised_lgd_plus5_clipped)
                FROM workout_lgd
                """
            ).fetchone()
            excluded_res = con.execute(
                """
                SELECT COUNT(*) FILTER (WHERE resolution = 'unresolved'),
                       COUNT(*) FILTER (WHERE resolution = 'other exit'),
                       (SELECT COUNT(*) FROM credit_exit_losses WHERE recent_sale_left_out)
                FROM default_resolutions
                """
            ).fetchone()

            print(f"Database: {'sample' if args.sample else 'full'} (fit scope: {cap_note})")
            print(
                f"Control totals: closed_sample={ctrl[0]:,}, missing_proceeds={ctrl[1]:,}, gains={ctrl[2]:,}, "
                f"missing_note_rate={ctrl[3]:,}, mean_realised_lgd={ctrl[4]:.4f}, plus5pp_lgd={ctrl[5]:.4f}, "
                f"mean_cure_lgd={mean_cure_lgd:.4f}"
            )
            print(
                f"Excluded from model_sample_lgd: unresolved={excluded_res[0]:,} (BF open ultimate loss rate={open_bf_rate:.1%}), "
                f"other_exits={excluded_res[1]:,}, recent_sales={excluded_res[2]:,}; open_in_cl={open_cnt:,}"
            )
            if int(ctrl[1]) > 0:
                checks.warn(
                    "missing_proceeds_excluded_from_fit",
                    f"{int(ctrl[1]):,} credit exits with missing net_sales_proceeds excluded from fit",
                )
            if int(ctrl[3]) > 0:
                checks.warn(
                    "note_rate_missing",
                    f"{int(ctrl[3]):,} episodes missing note_rate treated as 0% discount rate",
                )

            bt_rows = run_checks(
                con, checks, args.sample, cut_date, dev_cut, mature_cut, s1_terms, s2_terms
            )
            checks.finish()
            record_run(con, "3.1", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        for path in write_outputs(con, output_dir, args.sample, bt_rows, mature_cut):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
