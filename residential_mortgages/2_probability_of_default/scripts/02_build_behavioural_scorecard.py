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
import numpy as np
import pandas as pd

import pd_common
from residential_mortgages.shared import (
    Checks,
    check_close_to_recompute,
    check_matches_recompute,
    connect,
    record_run,
    settings,
)

DECILE_PROBS = [i / 10.0 for i in range(1, 10)]
MIN_IV = 0.02
MAX_CORR = 0.70
MAX_VIF = 5.0
MAX_PVAL = 0.05
MIN_KEPT_FIELDS = 3
TRAIN_TEST_GINI_WARN_GAP = 0.10

# Behavioural candidate features: Step 2.1 application_score plus 11 lagged monthly features (no economy fields)
# Kind distinguishes continuous deciles, structural-blank recency, 0/1/2+ arrears counts, and 2-band booleans
BEHAVIOUR_SPECS = [
    ("application_score", "numeric", "continuous"),
    ("months_behind_last_month", "numeric", "arrears"),
    ("worst_arrears_6m", "numeric", "arrears"),
    ("worst_arrears_12m", "numeric", "arrears"),
    ("months_since_last_arrears", "numeric", "recency"),
    ("ever_modified", "categorical", "boolean"),
    ("ever_forbearance_12m", "categorical", "boolean"),
    ("payment_deferral_12m", "categorical", "boolean"),
    ("current_ltv_known", "numeric", "continuous"),
    ("balance_paid_down_share", "numeric", "continuous"),
    ("months_on_book", "numeric", "continuous"),
    ("rate_incentive", "numeric", "continuous"),
]


def parse_args() -> argparse.Namespace:
    # Choose whether to run against the sample database or the full database
    # Configure an ArgumentParser with the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 2.2 behavioural scorecard")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def build_feature_specs(app_score_expr: str) -> list[dict]:
    # Build metadata and SQL source expressions for all 12 candidate behavioural features
    # Map application_score to the Step 2.1 SQL expression and monthly fields to loan_month_features
    features = []
    for field, field_type, kind in BEHAVIOUR_SPECS:
        if field == "application_score":
            col_expr = app_score_expr
        elif kind == "boolean":
            col_expr = f'CAST(f."{field}" AS VARCHAR)'
        else:
            col_expr = f'f."{field}"'
        features.append(
            {
                "field": field,
                "field_type": field_type,
                "kind": kind,
                "col_expr": col_expr,
            }
        )
    return features


def stage_train_features(con, features: list[dict], mature_date: date, dev_cut: date) -> None:
    # Stage the narrow mature development-train feature matrix once as a DuckDB temp table
    # Avoid repeating the multi-billion-row loan_month_features join across 12 screening and check passes
    staged_cols = ",\n               ".join(f'{m["col_expr"]} AS "{m["field"]}"' for m in features)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE beh_train_stage AS
        SELECT m.snapshot_month,
               m.loan_id,
               (m.outcome = 'default')::INT AS is_default,
               {staged_cols}
        FROM model_sample_pd m
        JOIN loan_month_features f
          ON f.loan_id = m.loan_id AND f.reporting_period = m.snapshot_month
        JOIN loans l
          ON l.loan_id = m.loan_id
        WHERE m.split = 'train'
          AND m.snapshot_month <= DATE '{dev_cut}'
          AND m.snapshot_month <= DATE '{mature_date}'
        """
    )


def build_coarse_bands(
    con,
    features: list[dict],
    n_train: int,
    sample: bool,
) -> tuple[dict[str, list[dict]], dict[str, float], dict[str, float | None]]:
    # Coarse-class every candidate behavioural feature using SQL aggregations on beh_train_stage
    # Keep 0/1/2+ arrears bands, standalone recency blanks with 5%-of-all-rows non-blank bins, and SQL quantiles
    min_defaults = 10 if sample else 100
    bands_by_field = {}
    ivs = {}
    spearmans: dict[str, float | None] = {}

    for meta in features:
        field = meta["field"]
        kind = meta["kind"]
        col_ref = f'"{field}"'

        if kind == "boolean":
            spearmans[field] = None
            grouped = con.execute(
                f"""
                SELECT NULLIF(TRIM({col_ref}), '') AS v,
                       COUNT(*)::BIGINT AS n,
                       SUM(is_default)::BIGINT AS b
                FROM beh_train_stage
                GROUP BY 1
                ORDER BY 2 DESC, 1
                """
            ).fetchall()
            blank_rows, blank_defs = 0, 0
            val_counts = []
            for v, n, b in grouped:
                if v is None:
                    blank_rows, blank_defs = int(n), int(b)
                else:
                    val_counts.append((v, int(n), int(b)))
            bands, iv = pd_common.coarse_class_categorical(
                val_counts,
                blank_rows,
                blank_defs,
                n_train,
                min_band_share=0.0,
                min_blank_share=0.01,
            )
        elif kind == "arrears":
            grouped = con.execute(
                f"""
                SELECT CASE
                           WHEN {col_ref} IS NULL THEN -1
                           WHEN CAST({col_ref} AS DOUBLE) <= 0.0 THEN 0
                           WHEN CAST({col_ref} AS DOUBLE) <= 1.0 THEN 1
                           ELSE 2
                       END AS bucket,
                       COUNT(*)::BIGINT AS n,
                       SUM(is_default)::BIGINT AS b
                FROM beh_train_stage
                GROUP BY 1
                ORDER BY 1
                """
            ).fetchall()
            counts_map = {int(r[0]): (int(r[1]), int(r[2])) for r in grouped}
            blank_rows, blank_defs = counts_map.get(-1, (0, 0))
            intervals = [
                (None, 0.0, *counts_map.get(0, (0, 0))),
                (0.0, 1.0, *counts_map.get(1, (0, 0))),
                (1.0, None, *counts_map.get(2, (0, 0))),
            ]
            arr_vals = np.array([0.0, 1.0, 2.0], dtype=float)
            arr_cnts = np.array([intervals[i][2] for i in range(3)], dtype=np.int64)
            arr_defs = np.array([intervals[i][3] for i in range(3)], dtype=np.int64)
            rho = pd_common.grouped_spearman(arr_vals, arr_cnts, arr_defs)
            spearmans[field] = rho
            # Keep 0, 1, 2+ natural bands for arrears fields as an approved departure from the 5% share rule
            # Merge only if a band fails the minimum train default count; exempt from PAVA monotonicity merging
            bands, iv = pd_common.coarse_class_numeric(
                [0.0, 1.0],
                intervals,
                blank_rows,
                blank_defs,
                rho,
                n_train,
                min_band_share=0.0,
                min_band_defaults=min_defaults,
                min_blank_share=0.01,
                enforce_monotone=False,
            )
        else:
            # Measure the 5% band rule against all train rows and keep recency NULL always standalone
            # Compute decile cuts, Spearman direction, and bin counts strictly in SQL
            is_recency = kind == "recency"
            bands, iv, rho = pd_common.coarse_class_numeric_from_sql(
                con,
                "beh_train_stage",
                col_ref,
                "is_default",
                n_train,
                quantile_probs=DECILE_PROBS,
                min_band_share=0.05,
                min_band_defaults=min_defaults,
                min_blank_share=0.0 if is_recency else 0.01,
                enforce_monotone=True,
                always_keep_blank=is_recency,
            )
            spearmans[field] = rho

        bands_by_field[field] = bands
        ivs[field] = iv

    return bands_by_field, ivs, spearmans


def load_fit_matrix(
    con,
    features: list[dict],
    candidates: list[str],
    bands_by_field: dict[str, list[dict]],
    sample: bool,
) -> tuple[pd.DataFrame, str]:
    # Pull the WoE-transformed training matrix for the bounded fit subset into Python
    # Apply development_subset_loans, even second-to-last digit, and HASH(loan_id) 3,000,000-row hard cap
    ftype_map = {m["field"]: m["field_type"] for m in features}
    where_sql, fit_note = pd_common.fit_subset_loans_sql(
        con,
        "beh_train_stage",
        "TRUE",
        sample=sample,
        max_fit_rows=pd_common.MAX_FIT_ROWS,
        loan_col="loan_id",
        stage_table="beh_fit_subset_loans",
    )
    woe_cols = [
        f"{pd_common.sql_case_for_field(f'\"{f}\"', ftype_map[f], bands_by_field[f], value_key='woe', include_fallback=True)} AS \"{f}\""
        for f in candidates
    ]
    df = con.execute(
        f"""
        SELECT loan_id, is_default, {', '.join(woe_cols)}
        FROM beh_train_stage
        WHERE {where_sql}
        """
    ).df()
    return df, fit_note


def write_tables(
    con,
    features: list[dict],
    field_records: list[dict],
    bands_by_field: dict[str, list[dict]],
    app_score_expr: str,
    cut_date: date,
) -> None:
    # Write behavioural_scorecard_bands, behavioural_scorecard_fields, and SQL-scored behavioural_scores
    # Score every performing book_snapshots row up to data_cut_month in DuckDB SQL
    ftype_map = {m["field"]: m["field_type"] for m in features}
    expr_map = {m["field"]: m["col_expr"] for m in features}
    kept_fields = [r["field"] for r in field_records if r["kept"]]

    band_rows = [
        (
            f,
            int(b["band_order"]),
            b["band_label"],
            b["lower_bound"],
            b["upper_bound"],
            b["value_list"],
            bool(b["includes_blank"]),
            int(b["rows"]),
            int(b["defaults"]),
            float(b["bad_rate"]),
            float(b["woe"]),
            float(b["iv_contribution"]),
            float(b["coefficient"]),
            int(b["points"]),
        )
        for f in sorted(kept_fields)
        for b in bands_by_field[f]
    ]

    con.execute(
        """
        CREATE OR REPLACE TABLE behavioural_scorecard_bands (
            field VARCHAR,
            band_order INTEGER,
            band_label VARCHAR,
            lower_bound DOUBLE,
            upper_bound DOUBLE,
            value_list VARCHAR,
            includes_blank BOOLEAN,
            train_rows BIGINT,
            train_defaults BIGINT,
            bad_rate DOUBLE,
            woe DOUBLE,
            iv_contribution DOUBLE,
            coefficient DOUBLE,
            points INTEGER
        )
        """
    )
    con.executemany(
        f"INSERT INTO behavioural_scorecard_bands VALUES ({', '.join('?' * 14)})",
        band_rows,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE behavioural_scorecard_fields (
            field VARCHAR,
            iv DOUBLE,
            kept BOOLEAN,
            reason_dropped VARCHAR,
            coefficient DOUBLE,
            std_error DOUBLE,
            p_value DOUBLE,
            vif DOUBLE
        )
        """
    )
    con.executemany(
        f"INSERT INTO behavioural_scorecard_fields VALUES ({', '.join('?' * 8)})",
        [
            (
                r["field"],
                r["iv"],
                r["kept"],
                r["reason_dropped"],
                r["coefficient"],
                r["std_error"],
                r["p_value"],
                r["vif"],
            )
            for r in field_records
        ],
    )

    score_terms = [
        pd_common.sql_case_for_field(
            expr_map[f],
            ftype_map[f],
            bands_by_field[f],
            value_key="points",
            include_fallback=True,
        )
        for f in kept_fields
    ]
    beh_expr = " + ".join(f"({term})" for term in score_terms)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE behavioural_scores AS
        SELECT b.snapshot_month,
               b.loan_id,
               (m.loan_id IS NOT NULL)::BOOLEAN AS in_model_sample,
               m.split,
               m.outcome,
               {app_score_expr} AS application_score,
               ({beh_expr})::INTEGER AS behavioural_score
        FROM book_snapshots b
        LEFT JOIN model_sample_pd m
          ON m.snapshot_month = b.snapshot_month AND m.loan_id = b.loan_id
        LEFT JOIN loan_month_features f
          ON f.loan_id = b.loan_id AND f.reporting_period = b.snapshot_month
        JOIN loans l
          ON l.loan_id = b.loan_id
        WHERE b.default_status_adjusted = 'performing'
          AND b.snapshot_month <= DATE '{cut_date}'
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW beh_scored_eval AS
        SELECT s.*,
               (NOT EXISTS (
                   SELECT 1
                   FROM model_sample_pd tr
                   WHERE tr.loan_id = s.loan_id
                     AND tr.split = 'train'
               )) AS is_disjoint
        FROM behavioural_scores s
        WHERE s.in_model_sample
        """
    )


def compute_split_performance(con, mature_date: date, checks: Checks) -> pd.DataFrame:
    # Compute mature performance metrics plus loan-disjoint OOT and partial-window count only
    # Derive AUC, Gini, KS from grouped SQL and 95% intervals from 200-draw loan-level bootstrap
    mature_sql = f"snapshot_month <= DATE '{mature_date}'"
    partial_sql = f"snapshot_month > DATE '{mature_date}'"
    specs = [
        ("train", "mature", f"split = 'train' AND {mature_sql}"),
        ("test", "mature", f"split = 'test' AND {mature_sql}"),
        ("out_of_time", "mature", f"split = 'out_of_time' AND {mature_sql}"),
        ("out_of_time_disjoint", "mature", f"split = 'out_of_time' AND is_disjoint AND {mature_sql}"),
        ("out_of_time_partial", "scored, not judged (window incomplete)", f"split = 'out_of_time' AND {partial_sql}"),
    ]

    rows = []
    for label, window_tag, where_sql in specs:
        if label == "out_of_time_partial":
            n_rows = int(
                con.execute(f"SELECT COUNT(*)::BIGINT FROM beh_scored_eval WHERE {where_sql}").fetchone()[0]
            )
            rows.append(
                {
                    "split": label,
                    "window": window_tag,
                    "rows": n_rows,
                    "loans": pd.NA,
                    "defaults": pd.NA,
                    "default_rate": float("nan"),
                    "auc": float("nan"),
                    "gini": float("nan"),
                    "gini_ci_low": float("nan"),
                    "gini_ci_high": float("nan"),
                    "ks": float("nan"),
                    "application_gini": float("nan"),
                    "app_gini_ci_low": float("nan"),
                    "app_gini_ci_high": float("nan"),
                    "gini_lift": float("nan"),
                }
            )
            continue

        cnts = con.execute(
            f"""
            SELECT COUNT(*)::BIGINT,
                   COUNT(DISTINCT loan_id)::BIGINT,
                   COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT
            FROM beh_scored_eval
            WHERE {where_sql}
            """
        ).fetchone()
        n_rows, n_loans, n_defs = int(cnts[0]), int(cnts[1]), int(cnts[2])
        if n_rows == 0 or n_defs == 0 or n_defs == n_rows:
            checks.warn(
                f"degenerate_split_{label}",
                f"rows={n_rows:,}, defaults={n_defs:,}; discrimination undefined",
            )
            auc = gini = ks = ci_lo = ci_hi = app_gini = app_ci_lo = app_ci_hi = lift = float("nan")
        else:
            auc, gini, ks = pd_common.gini_ks_from_grouped_sql(
                con,
                f"""
                SELECT behavioural_score AS score,
                       COUNT(*) FILTER (WHERE outcome = 'default') AS defaults,
                       COUNT(*) FILTER (WHERE outcome <> 'default') AS goods
                FROM beh_scored_eval
                WHERE {where_sql}
                GROUP BY 1
                """,
            )
            ci_lo, ci_hi = pd_common.loan_bootstrap_gini_ci(
                con,
                "beh_scored_eval",
                "behavioural_score",
                split=None,
                where_extra=where_sql,
                n_boot=pd_common.BOOT_DRAWS,
                seed=pd_common.BOOT_SEED,
                constant_score_per_loan=False,
            )
            _, app_gini, _ = pd_common.gini_ks_from_grouped_sql(
                con,
                f"""
                SELECT application_score AS score,
                       COUNT(*) FILTER (WHERE outcome = 'default') AS defaults,
                       COUNT(*) FILTER (WHERE outcome <> 'default') AS goods
                FROM beh_scored_eval
                WHERE {where_sql}
                GROUP BY 1
                """,
            )
            app_ci_lo, app_ci_hi = pd_common.loan_bootstrap_gini_ci(
                con,
                "beh_scored_eval",
                "application_score",
                split=None,
                where_extra=where_sql,
                n_boot=pd_common.BOOT_DRAWS,
                seed=pd_common.BOOT_SEED,
                constant_score_per_loan=True,
            )
            lift = gini - app_gini

        rows.append(
            {
                "split": label,
                "window": window_tag,
                "rows": n_rows,
                "loans": n_loans,
                "defaults": n_defs,
                "default_rate": n_defs / n_rows if n_rows else float("nan"),
                "auc": auc,
                "gini": gini,
                "gini_ci_low": ci_lo,
                "gini_ci_high": ci_hi,
                "ks": ks,
                "application_gini": app_gini,
                "app_gini_ci_low": app_ci_lo,
                "app_gini_ci_high": app_ci_hi,
                "gini_lift": lift,
            }
        )

    df = pd.DataFrame(rows)
    for col in ("loans", "defaults"):
        df[col] = df[col].astype("Int64")
    return df


def run_checks(
    con,
    checks: Checks,
    features: list[dict],
    bands_by_field: dict[str, list[dict]],
    spearmans: dict[str, float | None],
    intercept: float,
    coefs: dict[str, float],
    perf: pd.DataFrame,
    app_band_defs: dict[str, list[dict]],
    app_ftype_map: dict[str, str],
    app_expr_map: dict[str, str],
    n_train: int,
    cut_date: date,
    mature_date: date,
    dev_cut: date,
    sample: bool,
) -> None:
    # Run all independent validation checks inside the transaction before COMMIT
    # Verify self-tests, population parity, all-candidate bands/WoE/IV, points, scores, and discrimination
    min_defaults = 10 if sample else 100
    ftype_map = {m["field"]: m["field_type"] for m in features}
    kind_map = {m["field"]: m["kind"] for m in features}
    expr_map = {m["field"]: m["col_expr"] for m in features}

    self_results = pd_common.run_self_tests() + pd_common.run_extended_self_tests()
    failed_self = [name for name, ok, _ in self_results if not ok]
    checks.add(
        "pd_common_self_tests",
        len(failed_self) == 0,
        f"{len(self_results) - len(failed_self)}/{len(self_results)} passed"
        + (f", failed={failed_self}" if failed_self else ""),
    )

    beh_self = pd_common.run_behavioural_self_tests()
    failed_beh_self = [name for name, ok, _ in beh_self if not ok]
    checks.add(
        "step_2_2_self_tests",
        len(failed_beh_self) == 0,
        f"{len(beh_self) - len(failed_beh_self)}/{len(beh_self)} passed"
        + (f", failed={failed_beh_self}" if failed_beh_self else ""),
    )

    # 1. Every performing book row has exactly one feature row and exactly one score
    feat_cov = con.execute(
        f"""
        SELECT COUNT(*) AS joined_rows,
               COUNT(*) FILTER (WHERE f.loan_id IS NULL) AS missing_features
        FROM book_snapshots b
        LEFT JOIN loan_month_features f
          ON f.loan_id = b.loan_id AND f.reporting_period = b.snapshot_month
        WHERE b.default_status_adjusted = 'performing'
          AND b.snapshot_month <= DATE '{cut_date}'
        """
    ).fetchone()
    book_cnt = con.execute(
        f"""
        SELECT COUNT(*)
        FROM book_snapshots
        WHERE default_status_adjusted = 'performing'
          AND snapshot_month <= DATE '{cut_date}'
        """
    ).fetchone()[0]
    checks.add(
        "performing_book_features_one_to_one",
        int(feat_cov[1]) == 0 and int(feat_cov[0]) == int(book_cnt),
        f"book_rows={book_cnt:,}, joined_rows={feat_cov[0]:,}, missing_feature_rows={feat_cov[1]:,}",
    )

    score_cov = con.execute(
        """
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE application_score IS NULL OR behavioural_score IS NULL)
        FROM behavioural_scores
        """
    ).fetchone()
    dup_months = con.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT snapshot_month
            FROM behavioural_scores
            GROUP BY snapshot_month
            HAVING COUNT(*) <> COUNT(DISTINCT loan_id)
        )
        """
    ).fetchone()[0]
    checks.add(
        "scores_cover_performing_book_once",
        int(score_cov[0]) == int(book_cnt) and int(score_cov[1]) == 0 and int(dup_months) == 0,
        f"scored_rows={score_cov[0]:,}, book_rows={book_cnt:,}, null_scores={score_cov[1]}, dup_months={dup_months}",
    )

    # 2. Model-sample keys, splits, outcomes, counts, and train staging match model_sample_pd
    check_matches_recompute(
        con,
        checks,
        "model_sample_keys_match_source",
        "SELECT snapshot_month, loan_id, split, outcome FROM behavioural_scores WHERE in_model_sample",
        f"""
        SELECT snapshot_month, loan_id, split, outcome
        FROM model_sample_pd
        WHERE snapshot_month <= DATE '{cut_date}'
        """,
    )
    check_matches_recompute(
        con,
        checks,
        "model_sample_counts_match_source",
        """
        SELECT split,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT AS defaults
        FROM behavioural_scores
        WHERE in_model_sample
        GROUP BY 1
        ORDER BY 1
        """,
        f"""
        SELECT split,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT AS defaults
        FROM model_sample_pd
        WHERE snapshot_month <= DATE '{cut_date}'
        GROUP BY 1
        ORDER BY 1
        """,
    )
    bad_sample_flags = con.execute(
        """
        SELECT COUNT(*) FILTER (WHERE in_model_sample AND (split IS NULL OR outcome IS NULL)),
               COUNT(*) FILTER (WHERE NOT in_model_sample AND (split IS NOT NULL OR outcome IS NOT NULL))
        FROM behavioural_scores
        """
    ).fetchone()
    checks.add(
        "outside_sample_split_and_outcome_null",
        bad_sample_flags[0] == 0 and bad_sample_flags[1] == 0,
        f"missing_in_sample={bad_sample_flags[0]}, populated_outside_sample={bad_sample_flags[1]}",
    )
    check_matches_recompute(
        con,
        checks,
        "stage_matches_train_source",
        "SELECT COUNT(*)::BIGINT AS rows, SUM(is_default)::BIGINT AS defaults FROM beh_train_stage",
        f"""
        SELECT COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT AS defaults
        FROM model_sample_pd
        WHERE split = 'train'
          AND snapshot_month <= DATE '{dev_cut}'
          AND snapshot_month <= DATE '{mature_date}'
        """,
    )

    # 3. All 12 screened fields: coverage, size rules, WoE/IV recompute, persistence, and monotonicity
    match_cols = [
        f"SUM(CASE WHEN {pd_common.sql_match_count_for_field(f'\"{f}\"', ftype_map[f], bands_by_field[f])} <> 1 THEN 1 ELSE 0 END)::BIGINT"
        for f in sorted(bands_by_field.keys())
    ]
    cov_row = con.execute(f"SELECT {', '.join(match_cols)} FROM beh_train_stage").fetchone()
    bad_coverage = [
        (f, int(cnt))
        for f, cnt in zip(sorted(bands_by_field.keys()), cov_row)
        if cnt != 0
    ]
    checks.add(
        "screened_bands_cover_every_row_once",
        len(bad_coverage) == 0,
        f"screened_fields={len(bands_by_field)}, fields_with_gaps_or_overlaps={bad_coverage or 'none'}",
    )

    undersized = []
    min_rows = 0.05 * n_train
    min_blank_rows = 0.01 * n_train
    for field, fb in sorted(bands_by_field.items()):
        kind = kind_map[field]
        if len(fb) <= 1:
            continue
        non_blank = [b for b in fb if b["band_label"] != "<BLANK>"]
        for b in fb:
            if b["band_label"] == "<BLANK>":
                if kind != "recency" and b["rows"] < min_blank_rows:
                    undersized.append((field, b["band_label"], b["rows"], b["defaults"]))
                continue
            if kind == "arrears":
                if b["defaults"] < min_defaults:
                    undersized.append((field, b["band_label"], b["rows"], b["defaults"]))
            elif kind == "recency":
                if len(non_blank) > 1 and (b["rows"] < min_rows or b["defaults"] < min_defaults):
                    undersized.append((field, b["band_label"], b["rows"], b["defaults"]))
            elif kind == "continuous":
                if b["rows"] < min_rows or b["defaults"] < min_defaults:
                    undersized.append((field, b["band_label"], b["rows"], b["defaults"]))
    checks.add(
        "screened_bands_size_compliant",
        len(undersized) == 0,
        f"screened_fields={len(bands_by_field)}, undersized_bands={undersized or 'none'}",
    )

    all_band_values = []
    recompute_queries = []
    for field, fb in sorted(bands_by_field.items()):
        for b in fb:
            all_band_values.append(
                f"({pd_common.sql_quote(field)}::VARCHAR, {int(b['band_order'])}::INTEGER, "
                f"{int(b['rows'])}::BIGINT, {int(b['defaults'])}::BIGINT, "
                f"{repr(float(b['bad_rate']))}::DOUBLE, {repr(float(b['woe']))}::DOUBLE, "
                f"{repr(float(b['iv_contribution']))}::DOUBLE)"
            )
        band_case = pd_common.sql_case_for_field(
            f'"{field}"', ftype_map[field], fb, value_key="band_order", include_fallback=False
        )
        recompute_queries.append(
            f"""
            (WITH raw AS (
                SELECT {band_case} AS band_order,
                       COUNT(*)::BIGINT AS train_rows,
                       SUM(is_default)::BIGINT AS train_defaults
                FROM beh_train_stage
                GROUP BY 1
            ),
            adj AS (
                SELECT band_order, train_rows, train_defaults,
                       CASE WHEN train_defaults = 0 THEN 0.5 ELSE train_defaults::DOUBLE END AS ab,
                       CASE WHEN train_rows - train_defaults = 0 THEN 0.5 ELSE (train_rows - train_defaults)::DOUBLE END AS ag
                FROM raw
            ),
            tot AS (
                SELECT SUM(ab) AS sb, SUM(ag) AS sg FROM adj
            )
            SELECT {pd_common.sql_quote(field)} AS field,
                   a.band_order,
                   a.train_rows,
                   a.train_defaults,
                   a.train_defaults::DOUBLE / a.train_rows AS bad_rate,
                   LN((a.ag / t.sg) / (a.ab / t.sb)) AS woe,
                   ((a.ag / t.sg) - (a.ab / t.sb)) * LN((a.ag / t.sg) / (a.ab / t.sb)) AS iv_contribution
            FROM adj a CROSS JOIN tot t)
            """
        )
    stored_all_sql = (
        "SELECT * FROM (VALUES "
        + ", ".join(all_band_values)
        + ") t(field, band_order, train_rows, train_defaults, bad_rate, woe, iv_contribution)"
    )
    check_close_to_recompute(
        con,
        checks,
        "screened_band_woe_iv_match_recompute",
        stored_all_sql,
        " UNION ALL ".join(recompute_queries),
        keys=["field", "band_order"],
        values=["train_rows", "train_defaults", "bad_rate", "woe", "iv_contribution"],
        tolerance=1e-9,
    )
    check_close_to_recompute(
        con,
        checks,
        "persisted_bands_match_screened",
        """
        SELECT field, band_order, train_rows, train_defaults, bad_rate, woe, iv_contribution
        FROM behavioural_scorecard_bands
        """,
        f"""
        SELECT field, band_order, train_rows, train_defaults, bad_rate, woe, iv_contribution
        FROM ({stored_all_sql})
        WHERE field IN (SELECT field FROM behavioural_scorecard_fields WHERE kept)
        """,
        keys=["field", "band_order"],
        values=["train_rows", "train_defaults", "bad_rate", "woe", "iv_contribution"],
        tolerance=1e-12,
    )

    arrears_fields = {m["field"] for m in features if m["kind"] == "arrears"}
    non_mono = []
    non_mono_arrears = []
    for field, fb in sorted(bands_by_field.items()):
        if ftype_map[field] != "numeric":
            continue
        rates = [b["bad_rate"] for b in fb if b["band_label"] != "<BLANK>"]
        if len(rates) >= 2:
            if field in arrears_fields:
                ok_mono = (
                    all(rates[i] <= rates[i + 1] + 1e-12 for i in range(len(rates) - 1))
                    or all(rates[i] >= rates[i + 1] - 1e-12 for i in range(len(rates) - 1))
                )
                if not ok_mono:
                    non_mono_arrears.append(field)
                    rate_str = ", ".join(f"{r:.4%}" for r in rates)
                    checks.warn("arrears_bands_non_monotone", f"{field} natural bands non-monotone ({rate_str})")
            else:
                increasing = (spearmans[field] or 0.0) >= 0.0
                ok_dir = (
                    all(rates[i] <= rates[i + 1] + 1e-12 for i in range(len(rates) - 1))
                    if increasing
                    else all(rates[i] >= rates[i + 1] - 1e-12 for i in range(len(rates) - 1))
                )
                if not ok_dir:
                    non_mono.append((field, "inc" if increasing else "dec"))
    checks.add(
        "numeric_bands_monotone_in_chosen_direction",
        len(non_mono) == 0,
        f"non_monotone_numeric_fields={non_mono or 'none'}, arrears_non_monotone_warned={non_mono_arrears or 'none'}",
    )

    thin_arrears = [
        f"{f}:{b['band_label']}"
        for f in sorted(arrears_fields)
        for b in bands_by_field[f]
        if not b["includes_blank"] and b["defaults"] < min_defaults
    ]
    checks.add(
        "arrears_bands_meet_minimum_defaults",
        len(thin_arrears) == 0,
        f"bands_below_{min_defaults}_defaults={len(thin_arrears)}"
        + (f" ({', '.join(thin_arrears)})" if thin_arrears else ""),
    )

    # 4. Fit convergence, finite loan-clustered estimates, and independent points recompute from WoE & coef
    kept_fit_rows = con.execute(
        """
        SELECT field, coefficient, std_error, p_value, vif
        FROM behavioural_scorecard_fields
        WHERE kept
        ORDER BY field
        """
    ).fetchall()
    bad_fit = [
        f
        for f, coef, se, pval, vif in kept_fit_rows
        if coef is None
        or se is None
        or pval is None
        or vif is None
        or not (np.isfinite(coef) and np.isfinite(se) and np.isfinite(pval) and np.isfinite(vif))
        or coef >= 0.0
        or se <= 0.0
        or pval > MAX_PVAL
        or vif > MAX_VIF
    ]
    checks.add(
        "logit_fit_converged_and_valid",
        len(kept_fit_rows) >= MIN_KEPT_FIELDS and len(bad_fit) == 0 and np.isfinite(intercept),
        f"kept_fields={len(kept_fit_rows)}, intercept={intercept:.4f}, invalid_fields={bad_fit or 'none'}",
    )

    beh_band_defs = pd_common.load_scorecard_bands(con, "behavioural_scorecard_bands")
    kept_fields = sorted(beh_band_defs.keys())
    n_kept = len(kept_fields)
    persisted_band_rows = con.execute(
        """
        SELECT field, band_order, woe, coefficient, points
        FROM behavioural_scorecard_bands
        ORDER BY field, band_order
        """
    ).fetchall()
    points_mismatches = 0
    recomputed_points_map: dict[tuple[str, int], int] = {}
    for field, order, woe_val, coef_val, stored_pts in persisted_band_rows:
        exp_pts = pd_common.points_from_woe(intercept, float(coefs[field]), float(woe_val), n_kept)
        recomputed_points_map[(field, int(order))] = exp_pts
        if int(stored_pts) != exp_pts or abs(float(coef_val) - float(coefs[field])) > 1e-12:
            points_mismatches += 1
    checks.add(
        "band_points_match_formula_recompute",
        points_mismatches == 0 and len(persisted_band_rows) > 0,
        f"bands_checked={len(persisted_band_rows)}, mismatches={points_mismatches}",
    )

    # 5. Step 2.1 application_score parity, whole-table SQL recompute, and stratified hash-random Python recompute
    app_cnt = con.execute("SELECT COUNT(*) FROM application_scores").fetchone()[0]
    app_match = con.execute(
        """
        SELECT COUNT(*) AS joined_rows,
               COUNT(*) FILTER (WHERE b.application_score IS DISTINCT FROM a.application_score) AS mismatches
        FROM behavioural_scores b
        JOIN application_scores a USING (snapshot_month, loan_id)
        """
    ).fetchone()
    checks.add(
        "application_score_matches_step_2_1",
        int(app_match[0]) == int(app_cnt) and int(app_match[1]) == 0,
        f"step_2_1_rows={app_cnt:,}, matched_rows={app_match[0]:,}, mismatches={app_match[1]}",
    )

    app_terms = [
        pd_common.sql_case_for_field(
            app_expr_map[f], app_ftype_map[f], app_band_defs[f], value_key="points", include_fallback=True
        )
        for f in sorted(app_band_defs.keys())
    ]
    indep_app_sql = "(" + " + ".join(f"({t})" for t in app_terms) + ")::INTEGER"
    indep_beh_terms = [
        pd_common.sql_case_for_field(
            expr_map[f], ftype_map[f], beh_band_defs[f], value_key="points", include_fallback=True
        )
        for f in kept_fields
    ]
    indep_beh_sql = "(" + " + ".join(f"({t})" for t in indep_beh_terms) + ")::INTEGER"
    check_matches_recompute(
        con,
        checks,
        "scores_match_persisted_bands_full_sql",
        """
        SELECT snapshot_month, loan_id, in_model_sample, split, outcome, application_score, behavioural_score
        FROM behavioural_scores
        """,
        f"""
        SELECT b.snapshot_month,
               b.loan_id,
               (m.loan_id IS NOT NULL)::BOOLEAN AS in_model_sample,
               m.split,
               m.outcome,
               {indep_app_sql} AS application_score,
               {indep_beh_sql} AS behavioural_score
        FROM book_snapshots b
        LEFT JOIN model_sample_pd m
          ON m.snapshot_month = b.snapshot_month AND m.loan_id = b.loan_id
        LEFT JOIN loan_month_features f
          ON f.loan_id = b.loan_id AND f.reporting_period = b.snapshot_month
        JOIN loans l
          ON l.loan_id = b.loan_id
        WHERE b.default_status_adjusted = 'performing'
          AND b.snapshot_month <= DATE '{cut_date}'
        """,
    )

    # Use independently recomputed points from (intercept, coef, woe) for Python row-level verification
    py_beh_bands = {}
    for f in kept_fields:
        py_beh_bands[f] = [
            {**b, "points": recomputed_points_map[(f, int(b["band_order"]))]}
            for b in beh_band_defs[f]
        ]

    app_fields = sorted(app_band_defs.keys())
    app_select = ", ".join(f'{app_expr_map[f]} AS "app__{f}"' for f in app_fields)
    beh_select_cols = [
        f'{expr_map[f]} AS "beh__{f}"'
        for f in kept_fields
        if f != "application_score"
    ]
    beh_select = (", " + ", ".join(beh_select_cols)) if beh_select_cols else ""
    if sample:
        sample_rows = con.execute(
            f"""
            SELECT s.application_score, s.behavioural_score, {app_select}{beh_select}
            FROM behavioural_scores s
            JOIN loan_month_features f
              ON f.loan_id = s.loan_id AND f.reporting_period = s.snapshot_month
            JOIN loans l
              ON l.loan_id = s.loan_id
            """
        ).fetchall()
    else:
        sample_rows = con.execute(
            f"""
            WITH picked AS (
                SELECT snapshot_month,
                       loan_id,
                       application_score,
                       behavioural_score,
                       ROW_NUMBER() OVER (
                           PARTITION BY COALESCE(split, 'outside_sample')
                           ORDER BY HASH(snapshot_month, loan_id), loan_id
                       ) AS rn
                FROM behavioural_scores
            )
            SELECT p.application_score, p.behavioural_score, {app_select}{beh_select}
            FROM picked p
            JOIN loan_month_features f
              ON f.loan_id = p.loan_id AND f.reporting_period = p.snapshot_month
            JOIN loans l
              ON l.loan_id = p.loan_id
            WHERE p.rn <= 1000
            """
        ).fetchall()

    app_mismatches = 0
    beh_mismatches = 0
    for row in sample_rows:
        sql_app = int(row[0])
        sql_beh = int(row[1])
        py_app = sum(
            pd_common.score_field_python(row[2 + i], app_band_defs[f], app_ftype_map[f])
            for i, f in enumerate(app_fields)
        )
        if sql_app != py_app:
            app_mismatches += 1
        py_beh = 0
        offset = 2 + len(app_fields)
        non_app_idx = 0
        for f in kept_fields:
            if f == "application_score":
                py_beh += pd_common.score_field_python(py_app, py_beh_bands[f], "numeric")
            else:
                py_beh += pd_common.score_field_python(
                    row[offset + non_app_idx], py_beh_bands[f], ftype_map[f]
                )
                non_app_idx += 1
        if sql_beh != py_beh:
            beh_mismatches += 1
    checks.add(
        "score_recompute_matches_sql_python",
        app_mismatches == 0 and beh_mismatches == 0 and len(sample_rows) > 0,
        f"checked_rows={len(sample_rows):,} ({'all' if sample else 'hash-random 1k/stratum'}), "
        f"app_mismatches={app_mismatches}, beh_mismatches={beh_mismatches}",
    )

    # 6. Second-way Gini & KS recompute for both behavioural and application scores on all mature splits
    mature_sql = f"snapshot_month <= DATE '{mature_date}'"
    where_map = {
        "train": ("train", mature_sql),
        "test": ("test", mature_sql),
        "out_of_time": ("out_of_time", mature_sql),
        "out_of_time_disjoint": ("out_of_time", f"is_disjoint AND {mature_sql}"),
    }
    max_beh_gini_diff = 0.0
    max_beh_ks_diff = 0.0
    max_app_gini_diff = 0.0
    for row in perf.itertuples():
        if row.split not in where_map or pd.isna(row.gini):
            continue
        base_split, extra_w = where_map[row.split]
        gini2, ks2 = pd_common.recompute_gini_ks_second_way(
            con,
            "beh_scored_eval",
            "behavioural_score",
            base_split,
            sample=sample,
            where_extra=extra_w,
        )
        app_gini2, _ = pd_common.recompute_gini_ks_second_way(
            con,
            "beh_scored_eval",
            "application_score",
            base_split,
            sample=sample,
            where_extra=extra_w,
        )
        max_beh_gini_diff = max(max_beh_gini_diff, abs(row.gini - gini2))
        max_beh_ks_diff = max(max_beh_ks_diff, abs(row.ks - ks2))
        max_app_gini_diff = max(max_app_gini_diff, abs(row.application_gini - app_gini2))
    checks.add(
        "gini_and_ks_match_second_recompute",
        max_beh_gini_diff < 1e-9 and max_beh_ks_diff < 1e-9 and max_app_gini_diff < 1e-9,
        f"method={'Python Mann-Whitney + CDF' if sample else 'grouped cross/self-join SQL'}, "
        f"max_beh_gini_diff={max_beh_gini_diff:.2e}, max_ks_diff={max_beh_ks_diff:.2e}, "
        f"max_app_gini_diff={max_app_gini_diff:.2e}",
    )

    gini_map = dict(zip(perf["split"], perf["gini"]))
    app_gini_map = dict(zip(perf["split"], perf["application_gini"]))
    train_test_gap = gini_map["train"] - gini_map["test"]
    gap_detail = f"mature train={gini_map['train']:.4f}, test={gini_map['test']:.4f}, drop={train_test_gap:.4f}"
    if train_test_gap > TRAIN_TEST_GINI_WARN_GAP:
        checks.warn("train_test_gini_gap", gap_detail)
    else:
        checks.add("train_test_gini_gap", True, gap_detail)

    oot_beh = gini_map["out_of_time"]
    oot_app = app_gini_map["out_of_time"]
    disj_beh = gini_map["out_of_time_disjoint"]
    disj_app = app_gini_map["out_of_time_disjoint"]
    lift_detail = (
        f"mature out_of_time: beh={oot_beh:.4f} vs app={oot_app:.4f} ({oot_beh - oot_app:+.4f}); "
        f"disjoint: beh={disj_beh:.4f} vs app={disj_app:.4f} ({disj_beh - disj_app:+.4f})"
    )
    if oot_beh > oot_app and disj_beh > disj_app:
        checks.add("behavioural_beats_application_oot", True, lift_detail)
    else:
        checks.warn("behavioural_beats_application_oot", lift_detail)

    # 7. Verify only the Step 2.2 candidate list (no economy fields) entered the scorecard tables
    allowed_fields = {spec[0] for spec in BEHAVIOUR_SPECS}
    used_fields = {
        r[0]
        for r in con.execute(
            "SELECT field FROM behavioural_scorecard_fields UNION SELECT field FROM behavioural_scorecard_bands"
        ).fetchall()
    }
    disallowed = sorted(used_fields - allowed_fields)
    checks.add(
        "no_disallowed_or_economy_fields",
        len(disallowed) == 0,
        f"disallowed_fields={disallowed or 'none'}",
    )


def write_chart(perf: pd.DataFrame, mature_date: date, chart_path: Path) -> None:
    # Plot mature behavioural vs application Gini across train, test, OOT, and loan-disjoint OOT
    # Support negative Gini values cleanly and label non-positive differences as Change rather than Gain
    labels = {
        "train": "Train",
        "test": "Test",
        "out_of_time": "Out-of-time\n(mature)",
        "out_of_time_disjoint": "OOT disjoint\n(unseen loans)",
    }
    order_keys = ["train", "test", "out_of_time", "out_of_time_disjoint"]
    ordered = perf.set_index("split").loc[order_keys].reset_index()

    x = np.arange(len(ordered))
    width = 0.34
    app_vals = ordered["application_gini"].to_numpy(dtype=float)
    beh_vals = ordered["gini"].to_numpy(dtype=float)
    oot_diff = float(beh_vals[2] - app_vals[2])
    disj_diff = float(beh_vals[3] - app_vals[3])

    fig, ax = plt.subplots(figsize=(10.6, 5.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bars_app = ax.bar(x - width / 2, app_vals, width, color="#718096", label="Application score")
    bars_beh = ax.bar(x + width / 2, beh_vals, width, color="#1f4e78", label="Behavioural score")

    for i, (b_a, b_b) in enumerate(zip(bars_app, bars_beh)):
        va = float(b_a.get_height())
        vb = float(b_b.get_height())
        ax.text(
            b_a.get_x() + b_a.get_width() / 2,
            va + (0.014 if va >= 0 else -0.028),
            f"{va:.3f}",
            ha="center",
            va="bottom" if va >= 0 else "top",
            fontsize=8.5,
            color="#4a5568",
            fontweight="bold",
        )
        ax.text(
            b_b.get_x() + b_b.get_width() / 2,
            vb + (0.014 if vb >= 0 else -0.028),
            f"{vb:.3f}",
            ha="center",
            va="bottom" if vb >= 0 else "top",
            fontsize=8.5,
            color="#1f4e78",
            fontweight="bold",
        )
        diff = vb - va
        prefix = "Gain" if diff > 0 else "Change"
        top_y = max(va, vb, 0.0)
        ax.text(
            x[i],
            top_y + 0.065,
            f"{prefix} {diff:+.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#1a365d",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#edf2f7", edgecolor="none"),
        )

    min_val = float(np.nanmin(np.concatenate([app_vals, beh_vals])))
    max_val = float(np.nanmax(np.concatenate([app_vals, beh_vals])))
    y_lo = min(0.0, min_val - 0.10)
    y_hi = min(1.06, max(max_val, 0.0) + 0.16)
    if min_val < 0.0:
        ax.axhline(0.0, color="#a0aec0", linewidth=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([labels[s] for s in ordered["split"]], fontsize=9.5)
    ax.set_ylabel("Gini coefficient (12-month default)", fontsize=10)
    ax.set_ylim(y_lo, y_hi)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cbd5e0")
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    headline_verb = "gains" if oot_diff > 0 else "changes by"
    ax.set_title(
        f"Behavioural scorecard {headline_verb} {oot_diff:+.2f} Gini out-of-time over the application score\n"
        f"Mature 12m windows (<= {mature_date.strftime('%Y-%m')}) on identical rows: "
        f"OOT {app_vals[2]:.3f} -> {beh_vals[2]:.3f}, disjoint OOT {app_vals[3]:.3f} -> {beh_vals[3]:.3f} ({disj_diff:+.3f})",
        loc="left",
        fontsize=11.0,
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    # Build the Step 2.2 behavioural scorecard tables and verify all checks inside one transaction
    # Export CSV tables and comparison chart only after the database transaction commits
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
            app_score_expr, app_band_defs, app_ftype_map, app_expr_map = pd_common.application_score_sql(
                con, loan_alias="l"
            )
            features = build_feature_specs(app_score_expr)
            stage_train_features(con, features, mature_date, dev_cut)

            split_counts = con.execute(
                f"""
                SELECT split,
                       (snapshot_month <= DATE '{mature_date}') AS is_mature,
                       COUNT(*)::BIGINT,
                       COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT
                FROM model_sample_pd
                WHERE snapshot_month <= DATE '{cut_date}'
                GROUP BY 1, 2
                ORDER BY CASE split WHEN 'train' THEN 1 WHEN 'test' THEN 2 ELSE 3 END, is_mature DESC
                """
            ).fetchall()
            n_train = int(con.execute("SELECT COUNT(*) FROM beh_train_stage").fetchone()[0])

            bands_by_field, ivs, spearmans = build_coarse_bands(con, features, n_train, args.sample)
            candidates = [m["field"] for m in features if ivs[m["field"]] >= MIN_IV]
            if len(candidates) < MIN_KEPT_FIELDS:
                checks.add(
                    "minimum_iv_candidates",
                    False,
                    f"only {len(candidates)} fields passed IV >= {MIN_IV}",
                )
                checks.finish()

            fit_df, fit_note = load_fit_matrix(con, features, candidates, bands_by_field, args.sample)
            field_records, intercept, coefs = pd_common.select_woe_logit(
                features,
                ivs,
                fit_df,
                candidates,
                checks,
                max_corr=MAX_CORR,
                max_vif=MAX_VIF,
                max_pval=MAX_PVAL,
                min_kept_fields=MIN_KEPT_FIELDS,
                cluster_col="loan_id",
            )
            pd_common.scale_scorecard_points(intercept, coefs, bands_by_field)
            write_tables(con, features, field_records, bands_by_field, app_score_expr, cut_date)
            perf = compute_split_performance(con, mature_date, checks)
            non_sample_rows = int(
                con.execute("SELECT COUNT(*)::BIGINT FROM behavioural_scores WHERE NOT in_model_sample").fetchone()[0]
            )

            print(
                f"Database: {'sample' if args.sample else 'full'} "
                f"(data_cut_month={cut_month}, mature_cutoff={mature_date}, dev_cut={dev_cut})"
            )
            for sp, is_mat, rows, defs in split_counts:
                if is_mat:
                    print(f"  model sample {sp} [mature]: rows={rows:,}, defaults={defs:,} ({defs / rows:.3%})")
                else:
                    print(f"  model sample {sp} [scored, not judged (window incomplete)]: rows={rows:,}")
            print(f"  non-sample performing rows [scored, not judged (censored/non-sample)]: rows={non_sample_rows:,}")
            print(f"  fit sample (loan-clustered Logit): {fit_note}")
            kept_list = [r["field"] for r in field_records if r["kept"]]
            print(f"  fields evaluated={len(features)}, kept={len(kept_list)} ({', '.join(kept_list)})")
            for r in perf.itertuples():
                if r.split == "out_of_time_partial":
                    print(f"  performance {r.split} [{r.window}]: rows={r.rows:,}")
                else:
                    print(
                        f"  performance {r.split} [{r.window}]: rows={r.rows:,}, loans={r.loans:,}, "
                        f"defaults={r.defaults:,}, rate={r.default_rate:.3%}, "
                        f"gini={r.gini:.4f} [{r.gini_ci_low:.4f}, {r.gini_ci_high:.4f}], "
                        f"ks={r.ks:.4f}, app_gini={r.application_gini:.4f} (lift={r.gini_lift:+.4f})"
                    )

            run_checks(
                con,
                checks,
                features,
                bands_by_field,
                spearmans,
                intercept,
                coefs,
                perf,
                app_band_defs,
                app_ftype_map,
                app_expr_map,
                n_train,
                cut_date,
                mature_date,
                dev_cut,
                args.sample,
            )
            checks.finish()
            record_run(con, "2.2", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")

        validated_rows = int(con.execute("SELECT COUNT(*)::BIGINT FROM behavioural_scores").fetchone()[0])
        print(f"  validated performing book rows committed: {validated_rows:,}")

        output_dir.mkdir(parents=True, exist_ok=True)
        bands_csv = output_dir / "behavioural_scorecard.csv"
        fields_csv = output_dir / "behavioural_scorecard_fields.csv"
        perf_csv = output_dir / "behavioural_score_performance.csv"
        chart_png = output_dir / "behavioural_vs_application_gini.png"

        con.execute(
            f"COPY (SELECT * FROM behavioural_scorecard_bands ORDER BY field, band_order) TO '{bands_csv}' (HEADER)"
        )
        con.execute(
            f"COPY (SELECT * FROM behavioural_scorecard_fields ORDER BY kept DESC, iv DESC, field) "
            f"TO '{fields_csv}' (HEADER)"
        )
        perf.to_csv(perf_csv, index=False)
        write_chart(perf, mature_date, chart_png)

        for path in (bands_csv, fields_csv, perf_csv, chart_png):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
        print(
            f"record_run: step=2.2, script={Path(__file__).name}, "
            f"database={'sample' if args.sample else 'full'}, checks={checks.passed}/{checks.total}"
        )
    finally:
        con.close()


if __name__ == "__main__":
    main()
