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
OOT_MIN_GINI = 0.30
TRAIN_TEST_GINI_WARN_GAP = 0.10
RESTATEMENT_GINI_WARN_DROP = 0.05
SCORE_BAND_WIDTH = 20


def parse_args() -> argparse.Namespace:
    # Choose whether to run against the sample database or the full database
    # Configure an ArgumentParser with the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 2.1 application scorecard")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def load_application_features(con) -> list[dict]:
    # Load permitted origination candidate fields for Step 2.1 from feature_catalogue and field_leakage
    # Include PD application fields plus 1.12b weak/repeating exclusions, applying impossible-value nulling
    rows = con.execute(
        """
        SELECT f.field, c.data_type, f.status, f.permitted_use, f.treatment_note
        FROM feature_catalogue f
        JOIN field_leakage fl
          ON fl."table" = f."table" AND fl.field = f.field
        JOIN information_schema.columns c
          ON c.table_schema = 'main' AND c.table_name = 'loans' AND c.column_name = f.field
        WHERE f."table" = 'loans'
          AND f.class = 'origination'
          AND fl.usable_as_feature = TRUE
          AND f.permitted_use <> 'segmentation only'
          AND (
              (f.status IN ('approved', 'approved with treatment')
               AND list_contains(list_transform(string_split(f.permitted_use, ','), lambda x: trim(x)), 'PD application'))
              OR (f.status = 'not usable'
                  AND (f.treatment_note LIKE 'too weak%' OR f.treatment_note LIKE 'repeats%'))
          )
        ORDER BY f.field
        """
    ).fetchall()
    impossible_rules = dict(
        con.execute(
            """
            SELECT field, STRING_AGG('(' || rule_description || ')', ' OR ')
            FROM impossible_values
            WHERE table_name = 'loans' AND violation_count > 0
            GROUP BY 1
            """
        ).fetchall()
    )
    features = []
    for field, dtype, status, _, note in rows:
        is_cat = "VARCHAR" in dtype.upper()
        field_type = "categorical" if is_cat else "numeric"
        col_ref = f'l."{field}"'
        came_back = status == "not usable"
        if came_back:
            cat_status = "rescreened_weak" if (note or "").startswith("too weak") else "rescreened_repeating"
        else:
            cat_status = "approved_pd_application"
        apply_imp = field in impossible_rules and (
            (note and "impossible values: treat as blank" in note) or came_back
        )
        col_expr = f"(CASE WHEN {impossible_rules[field]} THEN NULL ELSE {col_ref} END)" if apply_imp else col_ref
        features.append(
            {
                "field": field,
                "field_type": field_type,
                "col_expr": col_expr,
                "catalogue_status": cat_status,
                "came_back_from_112b": came_back,
            }
        )
    return features


def stage_populations(con, features: list[dict], cut_date: date, mature_date: date, dev_cut: date) -> None:
    # Stage the scored population and narrow development-train feature matrix once as temp tables
    # Avoid repeating multi-table joins across 27 candidate fields during screening and validation
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE app_pop AS
        SELECT m.snapshot_month,
               m.loan_id,
               m.split,
               m.outcome,
               (m.outcome = 'default')::INT AS is_default,
               (m.snapshot_month <= DATE '{mature_date}') AS is_mature
        FROM model_sample_pd m
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        WHERE b.months_on_book <= 24
          AND m.snapshot_month <= DATE '{cut_date}'
        """
    )
    staged_cols = ",\n               ".join(f'{m["col_expr"]} AS "{m["field"]}"' for m in features)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE app_train_stage AS
        SELECT p.snapshot_month,
               p.loan_id,
               p.is_default,
               {staged_cols}
        FROM app_pop p
        JOIN loans l USING (loan_id)
        WHERE p.split = 'train'
          AND p.snapshot_month <= DATE '{dev_cut}'
          AND p.is_mature
        """
    )


def build_coarse_bands(
    con,
    features: list[dict],
    n_train: int,
    sample: bool,
) -> tuple[dict[str, list[dict]], dict[str, float], dict[str, float | None]]:
    # Coarse-class every candidate feature using SQL quantile/grouped aggregations on app_train_stage
    # Never pull distinct continuous values into Python; compute Spearman direction and interval counts in SQL
    min_defaults = 10 if sample else 100
    bands_by_field = {}
    ivs = {}
    spearmans: dict[str, float | None] = {}

    for meta in features:
        field = meta["field"]
        ftype = meta["field_type"]
        col_ref = f'"{field}"'
        if ftype == "numeric":
            cuts_raw = con.execute(
                f"""
                SELECT QUANTILE_CONT(CAST({col_ref} AS DOUBLE), {DECILE_PROBS})
                FROM app_train_stage
                WHERE {col_ref} IS NOT NULL
                """
            ).fetchone()[0]
            cuts = sorted({float(c) for c in (cuts_raw or []) if c is not None})
            rho = pd_common.sql_grouped_spearman(con, "app_train_stage", col_ref, "is_default")
            spearmans[field] = rho

            bounds = (
                [(None, cuts[0])]
                + [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
                + [(cuts[-1], None)]
                if cuts
                else [(None, None)]
            )
            if cuts:
                whens = [f"WHEN CAST({col_ref} AS DOUBLE) IS NULL THEN -1"]
                for idx_c, c_val in enumerate(cuts):
                    whens.append(f"WHEN CAST({col_ref} AS DOUBLE) <= {repr(float(c_val))} THEN {idx_c}")
                whens.append(f"ELSE {len(cuts)}")
                bin_case = "CASE " + " ".join(whens) + " END"
            else:
                bin_case = f"CASE WHEN {col_ref} IS NULL THEN -1 ELSE 0 END"

            grouped = con.execute(
                f"""
                SELECT {bin_case} AS bin_id,
                       COUNT(*)::BIGINT AS n,
                       SUM(is_default)::BIGINT AS b
                FROM app_train_stage
                GROUP BY 1
                """
            ).fetchall()
            counts_map = {int(r[0]): (int(r[1]), int(r[2])) for r in grouped}
            blank_rows, blank_defs = counts_map.get(-1, (0, 0))
            intervals = [
                (lo, hi, *counts_map.get(idx_b, (0, 0)))
                for idx_b, (lo, hi) in enumerate(bounds)
            ]
            bands, iv = pd_common.coarse_class_numeric(
                cuts,
                intervals,
                blank_rows,
                blank_defs,
                rho,
                n_train,
                min_band_share=0.05,
                min_band_defaults=min_defaults,
                min_blank_share=0.01,
            )
        else:
            spearmans[field] = None
            grouped = con.execute(
                f"""
                SELECT NULLIF(TRIM(CAST({col_ref} AS VARCHAR)), '') AS v,
                       COUNT(*)::BIGINT AS n,
                       SUM(is_default)::BIGINT AS b
                FROM app_train_stage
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
                min_band_share=0.05,
                min_blank_share=0.01,
            )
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
    # Include loan_id for loan-clustered Logit standard errors and enforce the 3,000,000-row cap
    ftype_map = {m["field"]: m["field_type"] for m in features}
    where_sql, fit_note = pd_common.fit_subset_loans_sql(
        con,
        "app_train_stage",
        "TRUE",
        sample=sample,
        max_fit_rows=pd_common.MAX_FIT_ROWS,
        loan_col="loan_id",
        stage_table="app_fit_subset_loans",
    )
    woe_cols = [
        f"{pd_common.sql_case_for_field(f'\"{f}\"', ftype_map[f], bands_by_field[f], value_key='woe', include_fallback=True)} AS \"{f}\""
        for f in candidates
    ]
    df = con.execute(
        f"""
        SELECT loan_id, is_default, {', '.join(woe_cols)}
        FROM app_train_stage
        WHERE {where_sql}
        """
    ).df()
    return df, fit_note


def enrich_field_records(
    field_records: list[dict],
    features: list[dict],
    spearmans: dict[str, float | None],
) -> list[dict]:
    # Attach catalogue provenance, re-screening status, and Spearman direction to field selection records
    # Preserve the selection order (kept first, descending IV, alphabetical)
    meta_map = {m["field"]: m for m in features}
    for rec in field_records:
        m = meta_map[rec["field"]]
        rec["catalogue_status"] = m["catalogue_status"]
        rec["came_back_from_112b"] = m["came_back_from_112b"]
        rec["spearman_r"] = spearmans[rec["field"]]
    return field_records


def write_tables(
    con,
    field_records: list[dict],
    bands_by_field: dict[str, list[dict]],
) -> None:
    # Persist application_scorecard_bands and application_scorecard_fields, then SQL-score from persisted bands
    # Call pd_common.application_score_sql so scoring always compiles from the stored band table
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
        CREATE OR REPLACE TABLE application_scorecard_bands (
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
        f"INSERT INTO application_scorecard_bands VALUES ({', '.join('?' * 14)})",
        band_rows,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE application_scorecard_fields (
            field VARCHAR,
            catalogue_status VARCHAR,
            came_back_from_112b BOOLEAN,
            iv DOUBLE,
            spearman_r DOUBLE,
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
        f"INSERT INTO application_scorecard_fields VALUES ({', '.join('?' * 11)})",
        [
            (
                r["field"],
                r["catalogue_status"],
                r["came_back_from_112b"],
                r["iv"],
                r["spearman_r"],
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

    score_expr, _, _, _ = pd_common.application_score_sql(con, loan_alias="l")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE application_scores AS
        SELECT p.snapshot_month,
               p.loan_id,
               p.split,
               p.outcome,
               {score_expr} AS application_score
        FROM app_pop p
        JOIN loans l USING (loan_id)
        """
    )


def run_restatement_sensitivity(
    con,
    features: list[dict],
    ivs: dict[str, float],
    fit_df: pd.DataFrame,
    candidates: list[str],
    bands_by_field: dict[str, list[dict]],
    base_kept_fields: list[str],
    base_test_gini: float,
    checks: Checks,
) -> pd.DataFrame:
    # Refit the scorecard without orig_ltv and without credit_score one at a time to bound restatement risk
    # Score mature test rows in SQL and persist results in application_scorecard_sensitivity
    ftype_map = {m["field"]: m["field_type"] for m in features}
    expr_map = {m["field"]: m["col_expr"] for m in features}
    test_cnts = con.execute(
        """
        SELECT COUNT(*)::BIGINT,
               COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT
        FROM app_pop
        WHERE split = 'test' AND is_mature
        """
    ).fetchone()
    n_test, n_test_defs = int(test_cnts[0]), int(test_cnts[1])
    n_fit = len(fit_df)

    sens_rows = [
        {
            "scenario": "baseline",
            "excluded_field": "none",
            "kept_fields": ", ".join(base_kept_fields),
            "train_fit_rows": n_fit,
            "mature_test_rows": n_test,
            "mature_test_defaults": n_test_defs,
            "baseline_mature_test_gini": base_test_gini,
            "scenario_mature_test_gini": base_test_gini,
            "gini_change": 0.0,
            "gini_drop_pp": 0.0,
            "exceeds_5pp_warn": False,
        }
    ]

    for excl in ("orig_ltv", "credit_score"):
        sub_cands = [c for c in candidates if c != excl]
        sub_feats = [m for m in features if m["field"] != excl]
        sub_recs, sub_int, sub_coefs = pd_common.select_woe_logit(
            sub_feats,
            ivs,
            fit_df,
            sub_cands,
            checks=checks,
            max_corr=MAX_CORR,
            max_vif=MAX_VIF,
            max_pval=MAX_PVAL,
            min_kept_fields=MIN_KEPT_FIELDS,
            cluster_col="loan_id",
        )
        sub_kept = [r["field"] for r in sub_recs if r["kept"]]
        sub_bands = {f: [dict(b) for b in bands_by_field[f]] for f in sub_kept}
        pd_common.scale_scorecard_points(sub_int, sub_coefs, sub_bands)
        score_terms = [
            pd_common.sql_case_for_field(expr_map[f], ftype_map[f], sub_bands[f], value_key="points", include_fallback=True)
            for f in sorted(sub_kept)
        ]
        score_expr = " + ".join(f"({t})" for t in score_terms)
        _, scen_gini, _ = pd_common.gini_ks_from_grouped_sql(
            con,
            f"""
            SELECT ({score_expr})::INTEGER AS score,
                   COUNT(*) FILTER (WHERE p.outcome = 'default') AS defaults,
                   COUNT(*) FILTER (WHERE p.outcome <> 'default') AS goods
            FROM app_pop p
            JOIN loans l USING (loan_id)
            WHERE p.split = 'test' AND p.is_mature
            GROUP BY 1
            """,
        )
        gini_change = scen_gini - base_test_gini
        gini_drop = base_test_gini - scen_gini
        sens_rows.append(
            {
                "scenario": f"without_{excl}",
                "excluded_field": excl,
                "kept_fields": ", ".join(sub_kept),
                "train_fit_rows": n_fit,
                "mature_test_rows": n_test,
                "mature_test_defaults": n_test_defs,
                "baseline_mature_test_gini": base_test_gini,
                "scenario_mature_test_gini": scen_gini,
                "gini_change": gini_change,
                "gini_drop_pp": 100.0 * gini_drop,
                "exceeds_5pp_warn": gini_drop > RESTATEMENT_GINI_WARN_DROP,
            }
        )

    sens_df = pd.DataFrame(sens_rows)
    con.execute(
        """
        CREATE OR REPLACE TABLE application_scorecard_sensitivity (
            scenario VARCHAR,
            excluded_field VARCHAR,
            kept_fields VARCHAR,
            train_fit_rows BIGINT,
            mature_test_rows BIGINT,
            mature_test_defaults BIGINT,
            baseline_mature_test_gini DOUBLE,
            scenario_mature_test_gini DOUBLE,
            gini_change DOUBLE,
            gini_drop_pp DOUBLE,
            exceeds_5pp_warn BOOLEAN
        )
        """
    )
    con.executemany(
        f"INSERT INTO application_scorecard_sensitivity VALUES ({', '.join('?' * 11)})",
        [tuple(r) for r in sens_df.itertuples(index=False, name=None)],
    )
    return sens_df


def compute_split_performance(con, mature_date: date) -> pd.DataFrame:
    # Compute mature performance metrics plus loan-disjoint OOT; report partial-window row count only
    # Derive AUC, Gini, KS from grouped SQL and 95% intervals from 200-draw loan-level bootstrap
    mature_sql = f"snapshot_month <= DATE '{mature_date}'"
    partial_sql = f"snapshot_month > DATE '{mature_date}'"
    disjoint_sql = (
        f"{mature_sql} AND NOT EXISTS ("
        "SELECT 1 FROM model_sample_pd tr WHERE tr.loan_id = s.loan_id AND tr.split = 'train')"
    )
    specs = [
        ("train", "mature", f"split = 'train' AND {mature_sql}"),
        ("test", "mature", f"split = 'test' AND {mature_sql}"),
        ("out_of_time", "mature", f"split = 'out_of_time' AND {mature_sql}"),
        ("out_of_time_disjoint", "mature", f"split = 'out_of_time' AND {disjoint_sql}"),
        ("out_of_time_partial", "scored, not judged (window incomplete)", f"split = 'out_of_time' AND {partial_sql}"),
    ]

    rows = []
    for label, window_tag, where_sql in specs:
        if label == "out_of_time_partial":
            n_rows = int(
                con.execute(
                    f"""
                    SELECT COUNT(*)::BIGINT
                    FROM application_scores s
                    WHERE {where_sql}
                    """
                ).fetchone()[0]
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
                }
            )
            continue

        cnts = con.execute(
            f"""
            SELECT COUNT(*)::BIGINT,
                   COUNT(DISTINCT loan_id)::BIGINT,
                   COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT
            FROM application_scores s
            WHERE {where_sql}
            """
        ).fetchone()
        n_rows, n_loans, n_defs = int(cnts[0]), int(cnts[1]), int(cnts[2])
        if n_rows == 0 or n_defs == 0 or n_defs == n_rows:
            auc = gini = ks = ci_lo = ci_hi = float("nan")
        else:
            auc, gini, ks = pd_common.gini_ks_from_grouped_sql(
                con,
                f"""
                SELECT application_score AS score,
                       COUNT(*) FILTER (WHERE outcome = 'default') AS defaults,
                       COUNT(*) FILTER (WHERE outcome <> 'default') AS goods
                FROM application_scores s
                WHERE {where_sql}
                GROUP BY 1
                """,
            )
            ci_lo, ci_hi = pd_common.loan_bootstrap_gini_ci(
                con,
                "application_scores s",
                "application_score",
                split=None,
                where_extra=where_sql,
                n_boot=pd_common.BOOT_DRAWS,
                seed=pd_common.BOOT_SEED,
                constant_score_per_loan=True,
            )
        rows.append(
            {
                "split": label,
                "window": window_tag,
                "rows": n_rows,
                "loans": n_loans,
                "defaults": n_defs,
                "default_rate": n_defs / n_rows if n_rows else 0.0,
                "auc": auc,
                "gini": gini,
                "gini_ci_low": ci_lo,
                "gini_ci_high": ci_hi,
                "ks": ks,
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
    perf: pd.DataFrame,
    sens_df: pd.DataFrame,
    n_train: int,
    cut_date: date,
    mature_date: date,
    dev_cut: date,
    sample: bool,
) -> None:
    # Run all independent validation checks inside the database transaction before COMMIT
    # Verify self-tests, key/label parity, all-candidate bands, monotonicity, SQL/Python scores, Gini/KS, and sensitivity
    min_defaults = 10 if sample else 100
    ftype_map = {m["field"]: m["field_type"] for m in features}
    expr_map = {m["field"]: m["col_expr"] for m in features}

    # 1. Known-answer self-tests of pd_common helpers (base + extended incl. open-top, singular VIF, fit safety)
    self_results = pd_common.run_self_tests() + pd_common.run_extended_self_tests()
    failed_self = [name for name, ok, _ in self_results if not ok]
    checks.add(
        "pd_common_self_tests",
        len(failed_self) == 0,
        f"{len(self_results) - len(failed_self)}/{len(self_results)} passed"
        + (f", failed={failed_self}" if failed_self else ""),
    )

    # 2. Every population row scored once with exact row-by-row key, split, and outcome parity
    null_or_dup = con.execute(
        """
        SELECT COUNT(*) FILTER (WHERE application_score IS NULL),
               COUNT(*) - COUNT(DISTINCT (snapshot_month, loan_id))
        FROM application_scores
        """
    ).fetchone()
    checks.add(
        "scores_non_null_and_unique",
        null_or_dup[0] == 0 and null_or_dup[1] == 0,
        f"null_scores={null_or_dup[0]}, duplicate_keys={null_or_dup[1]}",
    )
    check_matches_recompute(
        con,
        checks,
        "scores_match_source_rows",
        "SELECT snapshot_month, loan_id, split, outcome FROM application_scores",
        f"""
        SELECT m.snapshot_month, m.loan_id, m.split, m.outcome
        FROM model_sample_pd m
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        WHERE b.months_on_book <= 24
          AND m.snapshot_month <= DATE '{cut_date}'
        """,
    )
    check_matches_recompute(
        con,
        checks,
        "population_counts_match_source",
        """
        SELECT split,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT AS defaults
        FROM application_scores
        GROUP BY 1
        ORDER BY 1
        """,
        f"""
        SELECT m.split,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE m.outcome = 'default')::BIGINT AS defaults
        FROM model_sample_pd m
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        WHERE b.months_on_book <= 24
          AND m.snapshot_month <= DATE '{cut_date}'
        GROUP BY 1
        ORDER BY 1
        """,
    )
    check_matches_recompute(
        con,
        checks,
        "stage_matches_train_source",
        "SELECT COUNT(*)::BIGINT AS rows, SUM(is_default)::BIGINT AS defaults FROM app_train_stage",
        f"""
        SELECT COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE m.outcome = 'default')::BIGINT AS defaults
        FROM model_sample_pd m
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        WHERE b.months_on_book <= 24
          AND m.split = 'train'
          AND m.snapshot_month <= DATE '{dev_cut}'
          AND m.snapshot_month <= DATE '{mature_date}'
        """,
    )

    # 3. Every screened field's bands partition train rows cleanly, meet size rules, and match WoE/IV recompute
    match_cols = [
        f"SUM(CASE WHEN {pd_common.sql_match_count_for_field(f'\"{f}\"', ftype_map[f], bands_by_field[f])} <> 1 THEN 1 ELSE 0 END)::BIGINT"
        for f in sorted(bands_by_field.keys())
    ]
    cov_row = con.execute(f"SELECT {', '.join(match_cols)} FROM app_train_stage").fetchone()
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
        if len(fb) <= 1:
            continue
        ftype = ftype_map[field]
        for b in fb:
            if b["band_label"] == "<BLANK>":
                if b["rows"] < min_blank_rows:
                    undersized.append((field, b["band_label"], b["rows"], b["defaults"]))
                continue
            if ftype == "numeric":
                if b["rows"] < min_rows or b["defaults"] < min_defaults:
                    undersized.append((field, b["band_label"], b["rows"], b["defaults"]))
            else:
                if not b.get("is_other") and b["rows"] < min_rows:
                    undersized.append((field, b["band_label"], b["rows"], b["defaults"]))
    checks.add(
        "screened_bands_size_compliant",
        len(undersized) == 0,
        f"screened_fields={len(bands_by_field)}, undersized_bands={undersized or 'none'}",
    )

    # Build stored-in-memory band table query for all screened fields and compare against fresh SQL GROUP BY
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
                FROM app_train_stage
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
        FROM application_scorecard_bands
        """,
        f"""
        SELECT field, band_order, train_rows, train_defaults, bad_rate, woe, iv_contribution
        FROM ({stored_all_sql})
        WHERE field IN (SELECT field FROM application_scorecard_fields WHERE kept)
        """,
        keys=["field", "band_order"],
        values=["train_rows", "train_defaults", "bad_rate", "woe", "iv_contribution"],
        tolerance=1e-12,
    )

    # 4. All screened numeric fields must be monotone in the exact Spearman direction chosen
    non_mono = []
    for field, fb in sorted(bands_by_field.items()):
        if ftype_map[field] != "numeric":
            continue
        rates = [b["bad_rate"] for b in fb if b["band_label"] != "<BLANK>"]
        if len(rates) >= 2:
            increasing = (spearmans[field] or 0.0) >= 0.0
            if increasing:
                ok_dir = all(rates[i] <= rates[i + 1] + 1e-12 for i in range(len(rates) - 1))
            else:
                ok_dir = all(rates[i] >= rates[i + 1] - 1e-12 for i in range(len(rates) - 1))
            if not ok_dir:
                non_mono.append((field, "inc" if increasing else "dec"))
    checks.add(
        "numeric_bands_monotone_in_chosen_direction",
        len(non_mono) == 0,
        f"non_monotone_numeric_fields={non_mono or 'none'}",
    )

    # 5. Whole-table SQL recompute from persisted bands plus stratified hash-random Python recompute
    band_defs = pd_common.load_scorecard_bands(con, "application_scorecard_bands")
    kept_fields = sorted(band_defs.keys())
    indep_terms = [
        pd_common.sql_case_for_field(expr_map[f], ftype_map[f], band_defs[f], value_key="points", include_fallback=True)
        for f in kept_fields
    ]
    indep_score_sql = "(" + " + ".join(f"({t})" for t in indep_terms) + ")::INTEGER"
    check_matches_recompute(
        con,
        checks,
        "scores_match_persisted_bands_full_sql",
        "SELECT snapshot_month, loan_id, split, outcome, application_score FROM application_scores",
        f"""
        SELECT m.snapshot_month,
               m.loan_id,
               m.split,
               m.outcome,
               {indep_score_sql} AS application_score
        FROM model_sample_pd m
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        JOIN loans l USING (loan_id)
        WHERE b.months_on_book <= 24
          AND m.snapshot_month <= DATE '{cut_date}'
        """,
    )

    raw_select = ", ".join(f'{expr_map[f]} AS "{f}"' for f in kept_fields)
    if sample:
        sample_rows = con.execute(
            f"""
            SELECT s.application_score, {raw_select}
            FROM application_scores s
            JOIN loans l USING (loan_id)
            """
        ).fetchall()
    else:
        sample_rows = con.execute(
            f"""
            WITH picked AS (
                SELECT snapshot_month,
                       loan_id,
                       application_score,
                       ROW_NUMBER() OVER (PARTITION BY split ORDER BY HASH(snapshot_month, loan_id), loan_id) AS rn
                FROM application_scores
            )
            SELECT p.application_score, {raw_select}
            FROM picked p
            JOIN loans l USING (loan_id)
            WHERE p.rn <= 1000
            """
        ).fetchall()

    mismatches = 0
    for row in sample_rows:
        sql_score = int(row[0])
        py_score = sum(
            pd_common.score_field_python(row[i + 1], band_defs[f], ftype_map[f])
            for i, f in enumerate(kept_fields)
        )
        if sql_score != py_score:
            mismatches += 1
    checks.add(
        "score_recompute_matches_sql_python",
        mismatches == 0 and len(sample_rows) > 0,
        f"checked_rows={len(sample_rows):,} ({'all' if sample else 'hash-random 1k/split'}), mismatches={mismatches}",
    )

    # 6. Second-way Gini & KS recompute on all mature splits and discrimination gates
    mature_sql = f"snapshot_month <= DATE '{mature_date}'"
    disjoint_sql = (
        f"{mature_sql} AND NOT EXISTS ("
        "SELECT 1 FROM model_sample_pd tr WHERE tr.loan_id = application_scores.loan_id AND tr.split = 'train')"
    )
    where_map = {
        "train": ("train", mature_sql),
        "test": ("test", mature_sql),
        "out_of_time": ("out_of_time", mature_sql),
        "out_of_time_disjoint": ("out_of_time", disjoint_sql),
    }
    max_gini_diff = 0.0
    max_ks_diff = 0.0
    for row in perf.itertuples():
        if row.split not in where_map:
            continue
        base_split, extra_w = where_map[row.split]
        gini2, ks2 = pd_common.recompute_gini_ks_second_way(
            con, "application_scores", "application_score", base_split, sample=sample, where_extra=extra_w
        )
        max_gini_diff = max(max_gini_diff, abs(row.gini - gini2))
        max_ks_diff = max(max_ks_diff, abs(row.ks - ks2))
    checks.add(
        "gini_ks_matches_second_recompute",
        max_gini_diff < 1e-9 and max_ks_diff < 1e-9,
        f"method={'Python Mann-Whitney' if sample else 'grouped cross-join SQL'}, "
        f"max_gini_diff={max_gini_diff:.2e}, max_ks_diff={max_ks_diff:.2e}",
    )

    gini_map = dict(zip(perf["split"], perf["gini"]))
    train_test_gap = gini_map["train"] - gini_map["test"]
    gap_detail = f"mature train={gini_map['train']:.4f}, test={gini_map['test']:.4f}, drop={train_test_gap:.4f}"
    if train_test_gap > TRAIN_TEST_GINI_WARN_GAP:
        checks.warn("train_test_gini_gap", gap_detail)
    else:
        checks.add("train_test_gini_gap", True, gap_detail)

    oot_gini = gini_map["out_of_time"]
    oot_detail = (
        f"mature out_of_time_gini={oot_gini:.4f}, disjoint={gini_map['out_of_time_disjoint']:.4f} "
        f"(threshold {OOT_MIN_GINI:.2f})"
    )
    if oot_gini >= OOT_MIN_GINI or not sample:
        checks.add("out_of_time_gini_minimum", oot_gini >= OOT_MIN_GINI, oot_detail)
    else:
        checks.warn("out_of_time_gini_minimum", oot_detail)

    # 7. Restatement sensitivity warnings when removing orig_ltv or credit_score drops mature test Gini > 5pp
    for r in sens_df.itertuples():
        if r.scenario == "baseline":
            continue
        detail = (
            f"excluded={r.excluded_field}, baseline={r.baseline_mature_test_gini:.4f}, "
            f"without={r.scenario_mature_test_gini:.4f}, drop={r.gini_drop_pp:.2f}pp"
        )
        if r.exceeds_5pp_warn:
            checks.warn(f"restatement_sensitivity_{r.excluded_field}", detail)
        else:
            checks.add(f"restatement_sensitivity_{r.excluded_field}", True, detail)

    # 8. Only permitted origination candidate fields used (catalogue PD application + 1.12b weak/repeating)
    bad_fields = con.execute(
        """
        WITH used AS (
            SELECT field FROM application_scorecard_fields
            UNION
            SELECT field FROM application_scorecard_bands
        ),
        allowed AS (
            SELECT f.field
            FROM feature_catalogue f
            JOIN field_leakage fl ON fl."table" = f."table" AND fl.field = f.field
            WHERE f."table" = 'loans'
              AND f.class = 'origination'
              AND fl.usable_as_feature = TRUE
              AND f.permitted_use <> 'segmentation only'
              AND (
                  (f.status IN ('approved', 'approved with treatment')
                   AND list_contains(list_transform(string_split(f.permitted_use, ','), lambda x: trim(x)), 'PD application'))
                  OR (f.status = 'not usable'
                      AND (f.treatment_note LIKE 'too weak%' OR f.treatment_note LIKE 'repeats%'))
              )
        )
        SELECT COUNT(*) FROM used WHERE field NOT IN (SELECT field FROM allowed)
        """
    ).fetchone()[0]
    checks.add(
        "only_permitted_application_fields_used",
        bad_fields == 0,
        f"disallowed_fields={bad_fields}",
    )


def write_chart(con, perf: pd.DataFrame, mature_date: date, chart_path: Path) -> None:
    # Plot 12-month default rate by 20-point score band across mature train, test, and out-of-time splits
    # State the >=10-row and >0-default display rule and omitted counts explicitly on the chart
    from matplotlib.ticker import FuncFormatter

    df = con.execute(
        f"""
        SELECT split,
               (FLOOR(application_score / {SCORE_BAND_WIDTH}.0) * {SCORE_BAND_WIDTH})::INTEGER AS band_start,
               COUNT(*)::BIGINT AS rows,
               COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT AS defaults
        FROM application_scores
        WHERE snapshot_month <= DATE '{mature_date}'
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()
    df["bad_rate"] = df["defaults"] / df["rows"]
    shown_mask = (df["rows"] >= 10) & (df["defaults"] > 0)
    omitted = df[~shown_mask]
    omit_rows = int(omitted["rows"].sum())
    omit_defs = int(omitted["defaults"].sum())
    plotted = df[shown_mask]
    gini_map = dict(zip(perf["split"], perf["gini"]))

    fig, ax = plt.subplots(figsize=(10.8, 6.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    styles = [
        ("train", "Train", "#1f4e78", "-", "o"),
        ("test", "Test", "#2b8cbe", "--", "s"),
        ("out_of_time", "Out-of-time (mature)", "#c53030", "-", "^"),
    ]
    for split, label, color, ls, marker in styles:
        sub = plotted[plotted["split"] == split].sort_values("band_start")
        if sub.empty:
            continue
        x_mid = sub["band_start"] + SCORE_BAND_WIDTH / 2.0
        ax.plot(
            x_mid,
            sub["bad_rate"],
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2.0,
            markersize=5,
        )
        last_x = float(x_mid.iloc[-1])
        last_y = float(sub["bad_rate"].iloc[-1])
        ax.annotate(
            f"{label} (Gini {gini_map[split]:.2f})",
            xy=(last_x, last_y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=color,
            fontweight="bold",
        )
        if split == "train":
            for idx_pt, (xv, yv) in enumerate(zip(x_mid, sub["bad_rate"])):
                y_off = 9 if idx_pt == len(x_mid) - 1 else 7
                ax.annotate(
                    f"{100 * yv:.2f}%",
                    xy=(float(xv), float(yv)),
                    xytext=(0, y_off),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=color,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8),
                )

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.2g}%"))
    ax.set_xlabel("Application score (20-point band midpoint)")
    ax.set_ylabel("12-month default rate (log scale)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4, color="#cbd5e0")
    x_min = float(plotted["band_start"].min())
    x_max = float(plotted["band_start"].max()) + SCORE_BAND_WIDTH + 68.0
    ax.set_xlim(x_min, x_max)
    ax.set_title(
        "Higher application scores separate low-risk loans from high-risk loans on mature windows\n"
        f"Mature 12m default rate (<= {mature_date.strftime('%Y-%m')}) by {SCORE_BAND_WIDTH}-pt band; "
        f"train Gini {gini_map['train']:.2f}, test {gini_map['test']:.2f}, OOT {gini_map['out_of_time']:.2f} "
        f"(disjoint {gini_map['out_of_time_disjoint']:.2f})",
        loc="left",
        fontsize=11.0,
        pad=12,
    )
    def_word = "default" if omit_defs == 1 else "defaults"
    ax.text(
        0.0,
        -0.14,
        f"Display rule: 20-pt bins with >=10 rows and >0 defaults shown; "
        f"omitted {omit_rows:,} rows ({omit_defs:,} {def_word}) across zero-default or <10-row bins.",
        transform=ax.transAxes,
        fontsize=8,
        color="#4a5568",
    )
    fig.tight_layout()
    fig.savefig(chart_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    # Build the Step 2.1 application scorecard, sensitivity table, and validation checks in one transaction
    # Export CSVs and chart only after COMMIT succeeds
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
            features = load_application_features(con)
            stage_populations(con, features, cut_date, mature_date, dev_cut)

            split_counts = con.execute(
                """
                SELECT split,
                       is_mature,
                       COUNT(*)::BIGINT,
                       SUM(is_default)::BIGINT
                FROM app_pop
                GROUP BY 1, 2
                ORDER BY CASE split WHEN 'train' THEN 1 WHEN 'test' THEN 2 ELSE 3 END, is_mature DESC
                """
            ).fetchall()
            n_train = int(con.execute("SELECT COUNT(*) FROM app_train_stage").fetchone()[0])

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
            field_records = enrich_field_records(field_records, features, spearmans)
            pd_common.scale_scorecard_points(intercept, coefs, bands_by_field)
            write_tables(con, field_records, bands_by_field)
            perf = compute_split_performance(con, mature_date)

            kept_list = [r["field"] for r in field_records if r["kept"]]
            base_test_gini = float(perf.loc[perf["split"] == "test", "gini"].iloc[0])
            sens_df = run_restatement_sensitivity(
                con,
                features,
                ivs,
                fit_df,
                candidates,
                bands_by_field,
                kept_list,
                base_test_gini,
                checks,
            )

            print(
                f"Database: {'sample' if args.sample else 'full'} "
                f"(data_cut_month={cut_month}, mature_cutoff={mature_date}, dev_cut={dev_cut})"
            )
            for sp, is_mat, rows, defs in split_counts:
                if is_mat:
                    print(f"  population {sp} [mature]: rows={rows:,}, defaults={defs:,} ({defs / rows:.3%})")
                else:
                    print(f"  population {sp} [scored, not judged (window incomplete)]: rows={rows:,}")
            rescreened_cnt = sum(1 for m in features if m["came_back_from_112b"])
            rescreened_kept = [r["field"] for r in field_records if r["kept"] and r["came_back_from_112b"]]
            print(f"  fit sample (loan-clustered Logit): {fit_note}")
            print(
                f"  fields evaluated={len(features)} (incl. {rescreened_cnt} re-admitted from 1.12b), "
                f"kept={len(kept_list)} ({', '.join(kept_list)}); "
                f"re-admitted kept={rescreened_kept or 'none'}"
            )
            for r in perf.itertuples():
                if r.split == "out_of_time_partial":
                    print(f"  performance {r.split} [{r.window}]: rows={r.rows:,}")
                else:
                    print(
                        f"  performance {r.split} [{r.window}]: rows={r.rows:,}, loans={r.loans:,}, "
                        f"defaults={r.defaults:,}, rate={r.default_rate:.3%}, "
                        f"gini={r.gini:.4f} [{r.gini_ci_low:.4f}, {r.gini_ci_high:.4f}], ks={r.ks:.4f}"
                    )
            for r in sens_df.itertuples():
                if r.scenario != "baseline":
                    print(
                        f"  sensitivity {r.scenario}: test_gini={r.scenario_mature_test_gini:.4f} "
                        f"(drop={r.gini_drop_pp:.2f}pp, kept={r.kept_fields})"
                    )

            run_checks(
                con,
                checks,
                features,
                bands_by_field,
                spearmans,
                perf,
                sens_df,
                n_train,
                cut_date,
                mature_date,
                dev_cut,
                args.sample,
            )
            checks.finish()
            record_run(con, "2.1", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")

        output_dir.mkdir(parents=True, exist_ok=True)
        bands_csv = output_dir / "application_scorecard.csv"
        fields_csv = output_dir / "application_scorecard_fields.csv"
        perf_csv = output_dir / "application_score_performance.csv"
        sens_csv = output_dir / "application_scorecard_sensitivity.csv"
        chart_png = output_dir / "application_score_bad_rate.png"

        con.execute(
            f"COPY (SELECT * FROM application_scorecard_bands ORDER BY field, band_order) TO '{bands_csv}' (HEADER)"
        )
        con.execute(
            f"COPY (SELECT * FROM application_scorecard_fields ORDER BY kept DESC, iv DESC, field) "
            f"TO '{fields_csv}' (HEADER)"
        )
        con.execute(
            f"COPY (SELECT * FROM application_scorecard_sensitivity) TO '{sens_csv}' (HEADER)"
        )
        perf.to_csv(perf_csv, index=False)
        write_chart(con, perf, mature_date, chart_png)

        for path in (bands_csv, fields_csv, perf_csv, sens_csv, chart_png):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
        print(
            f"record_run: step=2.1, script={Path(__file__).name}, "
            f"database={'sample' if args.sample else 'full'}, checks={checks.passed}/{checks.total}"
        )
    finally:
        con.close()


if __name__ == "__main__":
    main()
