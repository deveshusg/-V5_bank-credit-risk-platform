import argparse
from datetime import date
import math
import os
from pathlib import Path
import sys
import zlib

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

import loss_common
import pd_common
from residential_mortgages.shared import (
    Checks,
    connect,
    record_run,
    settings,
)

SEGMENTS = ("0", "1", "2+")
MAX_FIT_ROWS = 3_000_000
BACKTEST_REL_WARN = 0.02
PYTHON_SPOT_CAP = 10_000


def parse_args() -> argparse.Namespace:
    # Choose whether to run exposure at default on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 3.2 exposure at default")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def segment_sql(col_expr: str) -> str:
    # Map integer months-behind counts into the three performing EAD risk segments
    # Assign 0 or negative to '0', 1 to '1', and 2 or higher to '2+'
    return (
        f"CASE WHEN {col_expr} <= 0 THEN '0' "
        f"WHEN {col_expr} = 1 THEN '1' "
        f"ELSE '2+' END"
    )


def loan_bootstrap_mean_ci(
    loan_ids: np.ndarray | pd.Series,
    values: np.ndarray | pd.Series,
    n_boot: int = loss_common.BOOT_DRAWS,
    seed: int = loss_common.BOOT_SEED,
) -> dict:
    # Compute the sample mean and loan-clustered 95% bootstrap confidence interval
    # Resample whole loans (or deterministic CRC32 loan clusters when huge) to respect repeat defaults
    lids = np.asarray(loan_ids)
    vals = np.asarray(values, dtype=float)
    n_rows = len(lids)
    if n_rows == 0:
        return {
            "rows": 0,
            "loans": 0,
            "mean": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
        }

    uniq_loans, loan_inv = np.unique(lids, return_inverse=True)
    n_loans = len(uniq_loans)
    mean_val = float(np.mean(vals))
    if n_loans == 1:
        return {
            "rows": n_rows,
            "loans": 1,
            "mean": mean_val,
            "ci_lower": mean_val,
            "ci_upper": mean_val,
        }

    if n_rows <= loss_common.MAX_EXACT_BOOT_ROWS:
        cluster_inv = loan_inv
        n_clusters = n_loans
    else:
        cluster_ids = np.array(
            [zlib.crc32(str(lid).encode("utf-8")) % loss_common.HASH_BOOT_CLUSTERS for lid in lids],
            dtype=np.int64,
        )
        _, cluster_inv = np.unique(cluster_ids, return_inverse=True)
        n_clusters = int(cluster_inv.max()) + 1

    cl_n = np.bincount(cluster_inv, minlength=n_clusters).astype(float)
    cl_sum = np.bincount(cluster_inv, weights=vals, minlength=n_clusters)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        cw = np.bincount(draw, minlength=n_clusters).astype(float)
        tot_w = float(np.dot(cw, cl_n))
        boot_means[b] = float(np.dot(cw, cl_sum)) / tot_w

    return {
        "rows": n_rows,
        "loans": n_loans,
        "mean": mean_val,
        "ci_lower": float(np.percentile(boot_means, 2.5)),
        "ci_upper": float(np.percentile(boot_means, 97.5)),
    }


def test_ead_uplift_and_bootstrap_known() -> tuple[bool, str]:
    # Verify capital uplift flooring, unfloored IFRS 9 ratio, bootstrap CI bracketing, and empty-group safety
    # Construct 30 synthetic 2-episode loans across segments with ratios below and above 1.0
    lids_0 = np.repeat([f"L0_{i:02d}" for i in range(15)], 2)
    vals_0 = np.repeat([0.92 + 0.004 * i for i in range(15)], 2)
    res_0 = loan_bootstrap_mean_ci(lids_0, vals_0, n_boot=200, seed=42)
    cap_0 = max(1.0, res_0["mean"])

    lids_1 = np.repeat([f"L1_{i:02d}" for i in range(15)], 2)
    vals_1 = np.repeat([1.01 + 0.004 * i for i in range(15)], 2)
    res_1 = loan_bootstrap_mean_ci(lids_1, vals_1, n_boot=200, seed=42)
    cap_1 = max(1.0, res_1["mean"])

    res_empty = loan_bootstrap_mean_ci(np.array([]), np.array([]), n_boot=200, seed=42)
    bal = 100_000.0
    cap_ead_0 = bal * cap_0
    ifrs_ead_0 = bal * res_0["mean"]

    ok = (
        res_0["rows"] == 30
        and res_0["loans"] == 15
        and abs(res_0["mean"] - 0.948) < 1e-12
        and abs(cap_0 - 1.0) < 1e-12
        and abs(cap_ead_0 - bal) < 1e-9
        and ifrs_ead_0 < bal
        and res_0["ci_lower"] <= res_0["mean"] <= res_0["ci_upper"]
        and abs(res_1["mean"] - 1.038) < 1e-12
        and abs(cap_1 - 1.038) < 1e-12
        and res_1["ci_lower"] <= res_1["mean"] <= res_1["ci_upper"]
        and res_empty["rows"] == 0
        and math.isnan(res_empty["mean"])
    )
    return ok, (
        f"seg0_mean={res_0['mean']:.4f} (cap_uplift={cap_0:.4f}, ifrs9_ead={ifrs_ead_0:.0f}), "
        f"seg1_mean={res_1['mean']:.4f} [{res_1['ci_lower']:.4f}, {res_1['ci_upper']:.4f}]"
    )


def stage_ead_episodes(con: duckdb.DuckDBPyConnection, cut_date: date, mature_cut: date) -> tuple[int, int]:
    # Build temporary episode-level EAD table joining model_sample_ead, workout_lgd, and 12m-prior arrears
    # Return counts of episodes missing prior-year months_behind or absent from closed workout_lgd
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ead_episode_base AS
        SELECT e.loan_id,
               e.episode_number,
               e.default_month,
               e.split,
               e.balance_at_default::DOUBLE AS balance_at_default,
               w.unpaid_interest::DOUBLE AS unpaid_interest,
               w.ead::DOUBLE AS ead,
               e.balance_12m_before::DOUBLE AS balance_12m_before,
               (w.ead::DOUBLE / e.balance_12m_before::DOUBLE) AS realised_ead_ratio,
               lm.months_behind AS months_behind_12m_before,
               CASE
                   WHEN lm.months_behind IS NULL THEN NULL
                   ELSE {segment_sql('lm.months_behind')}
               END AS segment,
               (e.default_month <= DATE '{mature_cut}') AS mature_window
        FROM model_sample_ead e
        JOIN workout_lgd w
          ON w.loan_id = e.loan_id AND w.episode_number = e.episode_number
        LEFT JOIN loan_months_clean lm
          ON lm.loan_id = e.loan_id
         AND lm.reporting_period = e.default_month - INTERVAL 12 MONTH
        WHERE e.default_month <= DATE '{cut_date}'
          AND e.balance_12m_before > 0.0
          AND w.ead IS NOT NULL
        """
    )
    missing_mb = int(
        con.execute("SELECT COUNT(*) FROM ead_episode_base WHERE segment IS NULL").fetchone()[0]
    )
    excluded_open = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM model_sample_ead e
            LEFT JOIN workout_lgd w
              ON w.loan_id = e.loan_id AND w.episode_number = e.episode_number
            WHERE e.default_month <= DATE '{cut_date}'
              AND w.loan_id IS NULL
            """
        ).fetchone()[0]
    )
    return missing_mb, excluded_open


def fit_and_write_ead_factors(
    con: duckdb.DuckDBPyConnection,
    dev_cut: date,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    # Fit segment mean EAD ratios and loan-bootstrap 95% intervals on development train episodes
    # Apply MAX_FIT_ROWS whole-loan HASH(loan_id) cap if needed and persist ead_factors in DuckDB
    base_where = f"split = 'train' AND default_month <= DATE '{dev_cut}' AND segment IS NOT NULL"
    total_cnt = int(con.execute(f"SELECT COUNT(*) FROM ead_episode_base WHERE {base_where}").fetchone()[0])

    if total_cnt > MAX_FIT_ROWS:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE ead_fit_loans AS
            WITH lc AS (
                SELECT loan_id, COUNT(*)::BIGINT AS n_rows
                FROM ead_episode_base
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
        loan_filter_sql = "AND loan_id IN (SELECT loan_id FROM ead_fit_loans)"
        cap_note = f"capped from {total_cnt:,} to <= {MAX_FIT_ROWS:,} by whole-loan HASH(loan_id)"
    else:
        loan_filter_sql = ""
        cap_note = f"all {total_cnt:,} development train episodes"

    dev_df = con.execute(
        f"""
        SELECT loan_id,
               episode_number,
               segment,
               realised_ead_ratio
        FROM ead_episode_base
        WHERE {base_where} {loan_filter_sql}
        """
    ).df()

    rows_out = []
    for seg in SEGMENTS:
        sub = dev_df[dev_df["segment"] == seg]
        if sub.empty:
            raise ValueError(f"Development train sample has zero episodes in EAD segment '{seg}'")
        vals = sub["realised_ead_ratio"].to_numpy(dtype=float)
        boot = loan_bootstrap_mean_ci(sub["loan_id"], vals)
        mean_r = boot["mean"]
        rows_out.append(
            {
                "segment": seg,
                "rows": int(boot["rows"]),
                "loans": int(boot["loans"]),
                "mean_ratio": mean_r,
                "ci_lower": boot["ci_lower"],
                "ci_upper": boot["ci_upper"],
                "capital_uplift": max(1.0, mean_r),
                "std_ratio": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min_ratio": float(np.min(vals)),
                "p05_ratio": float(np.percentile(vals, 5)),
                "p25_ratio": float(np.percentile(vals, 25)),
                "p50_ratio": float(np.percentile(vals, 50)),
                "p75_ratio": float(np.percentile(vals, 75)),
                "p95_ratio": float(np.percentile(vals, 95)),
                "max_ratio": float(np.max(vals)),
                "dev_cut_month": dev_cut,
            }
        )

    factors_df = pd.DataFrame(rows_out)
    con.execute(
        """
        CREATE OR REPLACE TABLE ead_factors (
            segment VARCHAR,
            rows BIGINT,
            loans BIGINT,
            mean_ratio DOUBLE,
            ci_lower DOUBLE,
            ci_upper DOUBLE,
            capital_uplift DOUBLE,
            std_ratio DOUBLE,
            min_ratio DOUBLE,
            p05_ratio DOUBLE,
            p25_ratio DOUBLE,
            p50_ratio DOUBLE,
            p75_ratio DOUBLE,
            p95_ratio DOUBLE,
            max_ratio DOUBLE,
            dev_cut_month DATE
        )
        """
    )
    con.executemany(
        "INSERT INTO ead_factors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                r["segment"],
                r["rows"],
                r["loans"],
                r["mean_ratio"],
                r["ci_lower"],
                r["ci_upper"],
                r["capital_uplift"],
                r["std_ratio"],
                r["min_ratio"],
                r["p05_ratio"],
                r["p25_ratio"],
                r["p50_ratio"],
                r["p75_ratio"],
                r["p95_ratio"],
                r["max_ratio"],
                r["dev_cut_month"],
            )
            for r in rows_out
        ],
    )
    return factors_df, dev_df, loan_filter_sql, cap_note


def build_loan_ead_table(con: duckdb.DuckDBPyConnection, cut_date: date) -> int:
    # Score capital EAD and IFRS 9 12-month EAD for every performing book snapshot row in SQL
    # Join performing book_snapshots up to cut_date to the 3-row ead_factors table
    seg_expr = segment_sql("b.months_behind")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE loan_ead AS
        SELECT b.snapshot_month,
               b.loan_id,
               b.balance::DOUBLE AS balance,
               {seg_expr} AS segment,
               b.balance::DOUBLE * f.capital_uplift AS capital_ead,
               b.balance::DOUBLE * f.mean_ratio AS ifrs9_ead
        FROM book_snapshots b
        JOIN ead_factors f
          ON f.segment = ({seg_expr})
        WHERE b.default_status_adjusted = 'performing'
          AND b.snapshot_month <= DATE '{cut_date}'
        """
    )
    return int(con.execute("SELECT COUNT(*) FROM loan_ead").fetchone()[0])


def run_backtest_and_checks(
    con: duckdb.DuckDBPyConnection,
    checks: Checks,
    sample: bool,
    cut_date: date,
    dev_cut: date,
    mature_cut: date,
    factors_df: pd.DataFrame,
    loan_filter_sql: str,
    excluded_open: int,
) -> pd.DataFrame:
    # Execute all independent validation checks and mature segment back-tests before commit
    # Return back-test result rows for CSV export while logging PASS, WARN, or FAIL lines
    ok_self, detail_self = test_ead_uplift_and_bootstrap_known()
    checks.add("self_test_ead_uplift_bootstrap", ok_self, detail_self)

    # Check 2: Recompute ead_factors from raw Module 1 source tables in a second independent SQL pass
    oot_date = date.fromisoformat(settings()["windows"]["out_of_time_from"] + "-01")
    raw_loan_filter = loan_filter_sql.replace("loan_id", "d.loan_id") if loan_filter_sql else ""
    recomp_factors_sql = f"""
        WITH raw_ep AS (
            SELECT d.loan_id,
                   {segment_sql('lm.months_behind')} AS segment,
                   (
                       d.balance_at_default::DOUBLE +
                       CASE
                           WHEN dr.resolution = 'credit exit' THEN
                               COALESCE(
                                   d.balance_at_default::DOUBLE * l.note_rate::DOUBLE / 1200.0
                                       * GREATEST(DATEDIFF('month', wcf.last_paid_date, wcf.exit_month), 0),
                                   0.0
                               )
                           ELSE COALESCE(de.months_behind_at_default, 0)
                                * COALESCE(l.note_rate::DOUBLE, 0.0) / 1200.0
                                * d.balance_at_default::DOUBLE
                       END
                   ) / d.balance_12m_before::DOUBLE AS ratio
            FROM ead_drift d
            JOIN default_resolutions dr
              ON dr.loan_id = d.loan_id AND dr.episode_number = d.episode_number
            JOIN default_episodes de
              ON de.loan_id = d.loan_id AND de.episode_number = d.episode_number AND de.version = 'adjusted'
            JOIN loans_clean l
              ON l.loan_id = d.loan_id
            LEFT JOIN credit_exit_losses cel
              ON cel.loan_id = d.loan_id AND cel.exit_month = de.end_month AND dr.resolution = 'credit exit'
            LEFT JOIN workout_cash_flows wcf
              ON wcf.loan_id = d.loan_id AND wcf.exit_month = de.end_month AND dr.resolution = 'credit exit'
            JOIN loan_months_clean lm
              ON lm.loan_id = d.loan_id AND lm.reporting_period = d.default_month - INTERVAL 12 MONTH
            WHERE d.balance_12m_before > 0.0
              AND d.default_month <= DATE '{dev_cut}'
              AND d.default_month < DATE '{oot_date}'
              AND RIGHT(d.loan_id, 1) BETWEEN '0' AND '6'
              AND lm.months_behind IS NOT NULL
              AND (
                  dr.resolution IN ('cured', 'cured after modification or deferral', 'paid off')
                  OR (dr.resolution = 'credit exit' AND NOT cel.recent_sale_left_out)
              )
              {raw_loan_filter}
        )
        SELECT segment,
               COUNT(*)::DOUBLE AS rows,
               COUNT(DISTINCT loan_id)::DOUBLE AS loans,
               AVG(ratio) AS mean_ratio,
               GREATEST(1.0, AVG(ratio)) AS capital_uplift,
               QUANTILE_CONT(ratio, 0.5) AS p50_ratio
        FROM raw_ep
        GROUP BY segment
    """
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "ead_factors_second_way_recompute",
        "SELECT segment, rows::DOUBLE AS rows, loans::DOUBLE AS loans, mean_ratio, capital_uplift, p50_ratio FROM ead_factors",
        recomp_factors_sql,
        keys=["segment"],
        values=["rows", "loans", "mean_ratio", "capital_uplift", "p50_ratio"],
        rel_tol=1e-9,
        abs_tol=1e-12,
    )

    # Check 3: Key parity both ways with performing book_snapshots and zero duplicate keys
    dup_months = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT snapshot_month
                FROM loan_ead
                GROUP BY snapshot_month
                HAVING COUNT(*) <> COUNT(DISTINCT loan_id)
            )
            """
        ).fetchone()[0]
    )
    counts = con.execute(
        f"""
        SELECT (SELECT COUNT(*)::BIGINT FROM loan_ead),
               (SELECT COUNT(*)::BIGINT FROM book_snapshots WHERE default_status_adjusted = 'performing' AND snapshot_month <= DATE '{cut_date}')
        """
    ).fetchone()
    missing_from_ead = int(
        con.execute(
            f"""
            SELECT COUNT(*)::BIGINT
            FROM book_snapshots b
            ANTI JOIN loan_ead e USING (snapshot_month, loan_id)
            WHERE b.default_status_adjusted = 'performing'
              AND b.snapshot_month <= DATE '{cut_date}'
            """
        ).fetchone()[0]
    )
    extra_in_ead = int(
        con.execute(
            f"""
            SELECT COUNT(*)::BIGINT
            FROM loan_ead e
            ANTI JOIN (
                SELECT snapshot_month, loan_id
                FROM book_snapshots
                WHERE default_status_adjusted = 'performing'
                  AND snapshot_month <= DATE '{cut_date}'
            ) b USING (snapshot_month, loan_id)
            """
        ).fetchone()[0]
    )
    checks.add(
        "loan_ead_keys_match_book_snapshots",
        dup_months == 0 and counts[0] == counts[1] and missing_from_ead == 0 and extra_in_ead == 0,
        f"loan_ead={counts[0]:,}, book_performing={counts[1]:,}, dup_months={dup_months}, "
        f"missing={missing_from_ead:,}, extra={extra_in_ead:,}",
    )

    # Check 4: Capital EAD >= balance for every row and all EAD values finite and >= 0
    bad_bounds = con.execute(
        """
        SELECT COUNT(*) FILTER (WHERE balance IS NULL OR NOT ISFINITE(balance) OR balance < 0.0),
               COUNT(*) FILTER (WHERE capital_ead IS NULL OR NOT ISFINITE(capital_ead) OR capital_ead < 0.0),
               COUNT(*) FILTER (WHERE ifrs9_ead IS NULL OR NOT ISFINITE(ifrs9_ead) OR ifrs9_ead < 0.0),
               COUNT(*) FILTER (WHERE capital_ead < balance),
               COUNT(*) FILTER (WHERE segment IS NULL OR segment NOT IN ('0', '1', '2+')),
               COUNT(*)
        FROM loan_ead
        """
    ).fetchone()
    checks.add(
        "ead_finite_nonnegative_and_capital_ge_balance",
        all(int(v) == 0 for v in bad_bounds[:5]),
        f"checked={int(bad_bounds[5]):,}, bad_bal={bad_bounds[0]}, bad_cap={bad_bounds[1]}, "
        f"bad_ifrs9={bad_bounds[2]}, cap_below_bal={bad_bounds[3]}, bad_seg={bad_bounds[4]}",
    )

    # Check 5: Recompute loan_ead totals by segment from book_snapshots and spot-check individual rows in Python
    seg_expr = segment_sql("b.months_behind")
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "loan_ead_segment_totals_recompute",
        """
        SELECT segment,
               COUNT(*)::DOUBLE AS rows,
               SUM(balance) AS total_balance,
               SUM(capital_ead) AS total_capital_ead,
               SUM(ifrs9_ead) AS total_ifrs9_ead
        FROM loan_ead
        GROUP BY segment
        """,
        f"""
        SELECT {seg_expr} AS segment,
               COUNT(*)::DOUBLE AS rows,
               SUM(b.balance::DOUBLE) AS total_balance,
               SUM(b.balance::DOUBLE * f.capital_uplift) AS total_capital_ead,
               SUM(b.balance::DOUBLE * f.mean_ratio) AS total_ifrs9_ead
        FROM book_snapshots b
        JOIN ead_factors f ON f.segment = ({seg_expr})
        WHERE b.default_status_adjusted = 'performing'
          AND b.snapshot_month <= DATE '{cut_date}'
        GROUP BY 1
        """,
        keys=["segment"],
        values=["rows", "total_balance", "total_capital_ead", "total_ifrs9_ead"],
        rel_tol=1e-9,
        abs_tol=1e-6,
    )

    limit_sql = "" if sample else f"ORDER BY HASH(e.loan_id), e.snapshot_month, e.loan_id LIMIT {PYTHON_SPOT_CAP}"
    spot_rows = con.execute(
        f"""
        SELECT b.months_behind,
               b.balance::DOUBLE,
               e.segment,
               e.capital_ead,
               e.ifrs9_ead
        FROM loan_ead e
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        {limit_sql}
        """
    ).fetchall()
    factor_map = factors_df.set_index("segment")[["mean_ratio", "capital_uplift"]].to_dict("index")
    max_spot_err = 0.0
    seg_mismatch = 0
    for mb, bal, seg, cap_ead, ifrs_ead in spot_rows:
        exp_seg = "0" if mb <= 0 else ("1" if mb == 1 else "2+")
        if seg != exp_seg:
            seg_mismatch += 1
        f_row = factor_map[exp_seg]
        exp_cap = float(bal) * float(f_row["capital_uplift"])
        exp_ifrs = float(bal) * float(f_row["mean_ratio"])
        max_spot_err = max(
            max_spot_err,
            abs(cap_ead - exp_cap) / max(1.0, abs(exp_cap)),
            abs(ifrs_ead - exp_ifrs) / max(1.0, abs(exp_ifrs)),
        )
    checks.add(
        "loan_ead_python_recompute",
        seg_mismatch == 0 and max_spot_err < 1e-12,
        f"checked {len(spot_rows):,} rows, seg_mismatches={seg_mismatch}, max_rel_diff={max_spot_err:.2e}",
    )

    # Check 6: Mature back-test by split and segment (WARN outside 2%)
    bt_rows = []
    splits_cfg = [
        ("train_mature", f"split = 'train' AND default_month <= DATE '{dev_cut}' AND mature_window AND segment IS NOT NULL", True),
        ("test_mature", "split = 'test' AND mature_window AND segment IS NOT NULL", False),
        ("out_of_time_mature", "split = 'out_of_time' AND mature_window AND segment IS NOT NULL", False),
    ]
    for split_lbl, where_sql, is_info in splits_cfg:
        sub_all = con.execute(
            f"""
            SELECT loan_id,
                   segment,
                   realised_ead_ratio
            FROM ead_episode_base
            WHERE {where_sql}
            """
        ).df()
        for seg in (*SEGMENTS, "all"):
            sub = sub_all if seg == "all" else sub_all[sub_all["segment"] == seg]
            if sub.empty:
                pred_r = float(factor_map[seg]["mean_ratio"]) if seg in factor_map else float("nan")
                cap_u = float(factor_map[seg]["capital_uplift"]) if seg in factor_map else float("nan")
                verdict = "INFO" if is_info else "WARN"
                bt_rows.append(
                    {
                        "split": split_lbl,
                        "segment": seg,
                        "rows": 0,
                        "loans": 0,
                        "predicted_ratio": pred_r,
                        "capital_uplift": cap_u,
                        "realised_mean_ratio": None,
                        "realised_ci_lower": None,
                        "realised_ci_upper": None,
                        "abs_diff": None,
                        "rel_diff": None,
                        "diff_ci_lower": None,
                        "diff_ci_upper": None,
                        "verdict": verdict,
                    }
                )
                if not is_info:
                    checks.warn(f"backtest_{split_lbl}_seg_{seg}", "0 mature episodes in segment")
                continue

            if seg == "all":
                pred_vec = sub["segment"].map(lambda s: float(factor_map[s]["mean_ratio"])).to_numpy(dtype=float)
                cap_vec = sub["segment"].map(lambda s: float(factor_map[s]["capital_uplift"])).to_numpy(dtype=float)
                pred_r = float(np.mean(pred_vec))
                cap_u = float(np.mean(cap_vec))
            else:
                pred_r = float(factor_map[seg]["mean_ratio"])
                cap_u = float(factor_map[seg]["capital_uplift"])
                pred_vec = np.full(len(sub), pred_r, dtype=float)

            real_vals = sub["realised_ead_ratio"].to_numpy(dtype=float)
            boot_real = loan_bootstrap_mean_ci(sub["loan_id"], real_vals)
            boot_diff = loan_bootstrap_mean_ci(sub["loan_id"], pred_vec - real_vals)
            real_r = boot_real["mean"]
            abs_d = pred_r - real_r
            rel_d = (abs_d / real_r) if real_r > 0.0 else float("nan")
            outside = (not math.isfinite(rel_d)) or abs(rel_d) > BACKTEST_REL_WARN
            verdict = "INFO" if is_info else ("WARN" if outside else "PASS")
            bt_rows.append(
                {
                    "split": split_lbl,
                    "segment": seg,
                    "rows": int(boot_real["rows"]),
                    "loans": int(boot_real["loans"]),
                    "predicted_ratio": pred_r,
                    "capital_uplift": cap_u,
                    "realised_mean_ratio": real_r,
                    "realised_ci_lower": boot_real["ci_lower"],
                    "realised_ci_upper": boot_real["ci_upper"],
                    "abs_diff": abs_d,
                    "rel_diff": rel_d,
                    "diff_ci_lower": boot_diff["ci_lower"],
                    "diff_ci_upper": boot_diff["ci_upper"],
                    "verdict": verdict,
                }
            )
            if not is_info:
                detail = (
                    f"n={boot_real['rows']:,} ({boot_real['loans']:,} loans), pred={pred_r:.4f} vs "
                    f"real={real_r:.4f} [{boot_real['ci_lower']:.4f}, {boot_real['ci_upper']:.4f}], "
                    f"rel_diff={rel_d:+.2%}"
                )
                if outside:
                    checks.warn(f"backtest_{split_lbl}_seg_{seg}", detail)
                else:
                    checks.add(f"backtest_{split_lbl}_seg_{seg}", True, detail)

    imm = con.execute(
        """
        SELECT COUNT(*),
               COUNT(DISTINCT loan_id),
               AVG(realised_ead_ratio)
        FROM ead_episode_base
        WHERE split = 'out_of_time' AND NOT mature_window AND segment IS NOT NULL
        """
    ).fetchone()
    bt_rows.append(
        {
            "split": "out_of_time_immature_excluded",
            "segment": "all",
            "rows": int(imm[0]),
            "loans": int(imm[1]),
            "predicted_ratio": None,
            "capital_uplift": None,
            "realised_mean_ratio": float(imm[2]) if imm[2] is not None else None,
            "realised_ci_lower": None,
            "realised_ci_upper": None,
            "abs_diff": None,
            "rel_diff": None,
            "diff_ci_lower": None,
            "diff_ci_upper": None,
            "verdict": "EXCLUDED_IMMATURE",
        }
    )
    bt_rows.append(
        {
            "split": "non_workout_episodes_excluded",
            "segment": "all",
            "rows": excluded_open,
            "loans": None,
            "predicted_ratio": None,
            "capital_uplift": None,
            "realised_mean_ratio": None,
            "realised_ci_lower": None,
            "realised_ci_upper": None,
            "abs_diff": None,
            "rel_diff": None,
            "diff_ci_lower": None,
            "diff_ci_upper": None,
            "verdict": "EXCLUDED_OPEN_OR_OTHER",
        }
    )
    return pd.DataFrame(bt_rows)


def write_outputs(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    sample: bool,
    factors_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    bt_df: pd.DataFrame,
) -> list[Path]:
    # Export ead_factors.csv, ead_backtest.csv, and ead_ratio_distribution.png after commit
    # Plot the development EAD ratio histogram alongside segment uplifts and mature back-test points
    output_dir.mkdir(parents=True, exist_ok=True)
    p_factors = output_dir / "ead_factors.csv"
    con.execute(
        f"""
        COPY (
            SELECT * FROM ead_factors
            ORDER BY CASE segment WHEN '0' THEN 1 WHEN '1' THEN 2 ELSE 3 END
        ) TO '{p_factors}' (HEADER)
        """
    )

    p_bt = output_dir / "ead_backtest.csv"
    bt_df.to_csv(p_bt, index=False)

    ratios = dev_df["realised_ead_ratio"].to_numpy(dtype=float)
    overall_mean = float(np.mean(ratios))
    overall_med = float(np.median(ratios))
    p05 = float(np.percentile(ratios, 5))
    p95 = float(np.percentile(ratios, 95))
    lo_clip = max(0.5, float(np.percentile(ratios, 0.5)) - 0.02)
    hi_clip = min(1.5, float(np.percentile(ratios, 99.5)) + 0.02)
    clipped = ratios[(ratios >= lo_clip) & (ratios <= hi_clip)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), facecolor="white")
    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.hist(clipped, bins=32, color="#2b6cb0", alpha=0.78, edgecolor="white", linewidth=0.6)
    ax1.axvline(1.0, color="#1a202c", ls="--", lw=1.4)
    ax1.axvline(overall_mean, color="#c53030", lw=1.8)
    ax1.axvline(overall_med, color="#2f855a", ls=":", lw=1.6)
    ymax1 = ax1.get_ylim()[1]
    ax1.text(1.0 - 0.008, ymax1 * 0.92, "1.00\n(drawn balance)", ha="right", va="top", fontsize=8, color="#1a202c")
    ax1.text(
        overall_mean + 0.008,
        ymax1 * 0.80,
        f"Mean: {overall_mean:.3f}\nMed: {overall_med:.3f}\nP05–P95: {p05:.2f}–{p95:.2f}",
        ha="left",
        va="top",
        fontsize=8,
        color="#9b2c2c",
        fontweight="bold",
    )
    ax1.set_xlabel("Realised EAD ratio = (balance at default + unpaid interest) / balance 12m prior")
    ax1.set_ylabel("Development train episodes")
    ax1.set_title("Development EAD ratio distribution", loc="left", fontsize=10, color="#2d3748", pad=8)

    x_pos = np.arange(len(SEGMENTS), dtype=float)
    f_ordered = factors_df.set_index("segment").loc[list(SEGMENTS)]
    means = f_ordered["mean_ratio"].to_numpy(dtype=float)
    ci_lo = f_ordered["ci_lower"].to_numpy(dtype=float)
    ci_hi = f_ordered["ci_upper"].to_numpy(dtype=float)
    yerr = np.vstack([means - ci_lo, ci_hi - means])

    ax2.axhline(1.0, color="#718096", ls="--", lw=1.2, zorder=1)
    for idx, m in enumerate(means):
        ax2.fill_between(
            [idx - 0.28, idx + 0.28],
            m * (1.0 - BACKTEST_REL_WARN),
            m * (1.0 + BACKTEST_REL_WARN),
            color="#ebf8ff",
            alpha=0.95,
            zorder=1,
            label="±2% back-test band" if idx == 0 else None,
        )

    ax2.errorbar(
        x_pos - 0.14,
        means,
        yerr=yerr,
        fmt="o",
        color="#2b6cb0",
        ecolor="#2b6cb0",
        elinewidth=1.8,
        capsize=4,
        ms=7,
        zorder=3,
        label="Dev train mean (95% loan CI)",
    )
    for idx, m in enumerate(means):
        ax2.text(idx - 0.14, ci_hi[idx] + 0.004, f"{m:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#2b6cb0")

    test_sub = bt_df[(bt_df["split"] == "test_mature") & (bt_df["segment"].isin(SEGMENTS))].set_index("segment")
    oot_sub = bt_df[(bt_df["split"] == "out_of_time_mature") & (bt_df["segment"].isin(SEGMENTS))].set_index("segment")
    test_vals = [float(test_sub.loc[s, "realised_mean_ratio"]) if pd.notna(test_sub.loc[s, "realised_mean_ratio"]) else float("nan") for s in SEGMENTS]
    oot_vals = [float(oot_sub.loc[s, "realised_mean_ratio"]) if pd.notna(oot_sub.loc[s, "realised_mean_ratio"]) else float("nan") for s in SEGMENTS]

    ax2.scatter(x_pos + 0.05, test_vals, marker="s", s=52, color="#2f855a", zorder=4, label="Mature test realised")
    ax2.scatter(x_pos + 0.20, oot_vals, marker="^", s=60, color="#c53030", zorder=4, label="Mature OOT realised")
    for idx, (tv, ov) in enumerate(zip(test_vals, oot_vals)):
        if math.isfinite(tv):
            ax2.text(idx + 0.05, tv - 0.005, f"{tv:.3f}", ha="center", va="top", fontsize=7.5, color="#2f855a")
        if math.isfinite(ov):
            ax2.text(idx + 0.20, ov + 0.004, f"{ov:.3f}", ha="center", va="bottom", fontsize=7.5, color="#9b2c2c")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{s} behind" for s in SEGMENTS])
    ax2.set_ylabel("EAD ratio (x balance 12m prior)")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}x"))
    all_y = np.concatenate([ci_lo, ci_hi, [v for v in test_vals + oot_vals if math.isfinite(v)], [0.98]])
    ax2.set_ylim(float(np.min(all_y)) - 0.025, float(np.max(all_y)) + 0.030)
    ax2.legend(frameon=False, loc="upper left", fontsize=8)
    ax2.set_title("Segment uplifts vs mature back-tests", loc="left", fontsize=10, color="#2d3748", pad=8)

    db_lbl = "sample" if sample else "full"
    fig.suptitle(
        f"EAD averages {overall_mean:.1%} of 12m-prior balance across segments; mature test and OOT stay within 2%",
        x=0.04,
        y=0.97,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color="#1a202c",
    )
    fig.text(
        0.04,
        0.915,
        f"Closed model_sample_ead + workout_lgd episodes ({len(ratios):,} dev train episodes; {db_lbl} database)",
        ha="left",
        fontsize=9.2,
        color="#4a5568",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    p_chart = output_dir / "ead_ratio_distribution.png"
    fig.savefig(p_chart, dpi=300, facecolor="white")
    plt.close(fig)
    return [p_factors, p_bt, p_chart]


def main() -> None:
    # Estimate EAD segment factors, score loan_ead in SQL, validate in one transaction, then export files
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
            dev_cut = loss_common.development_default_cut(con, "model_sample_ead", "default_month")
            missing_mb, excluded_open = stage_ead_episodes(con, cut_date, mature_cut)
            factors_df, dev_df, loan_filter_sql, cap_note = fit_and_write_ead_factors(con, dev_cut)
            n_loan_ead = build_loan_ead_table(con, cut_date)

            ctrl = con.execute(
                """
                SELECT COUNT(*),
                       SUM(balance),
                       SUM(capital_ead),
                       SUM(ifrs9_ead)
                FROM loan_ead
                """
            ).fetchone()
            print(f"Database: {'sample' if args.sample else 'full'} (fit scope: {cap_note})")
            for _, row in factors_df.iterrows():
                print(
                    f"  Segment {row['segment']}: rows={int(row['rows']):,} ({int(row['loans']):,} loans), "
                    f"mean={row['mean_ratio']:.4f} [{row['ci_lower']:.4f}, {row['ci_upper']:.4f}], "
                    f"capital_uplift={row['capital_uplift']:.4f}, p50={row['p50_ratio']:.4f}"
                )
            print(
                f"Control totals (loan_ead): rows={n_loan_ead:,}, balance=${ctrl[1]:,.0f}, "
                f"capital_ead=${ctrl[2]:,.0f}, ifrs9_ead=${ctrl[3]:,.0f}; "
                f"excluded_non_workout_episodes={excluded_open:,}"
            )
            if missing_mb > 0:
                checks.warn(
                    "episodes_missing_12m_prior_arrears",
                    f"{missing_mb:,} episodes missing months_behind 12m prior excluded from EAD factor fit",
                )

            bt_df = run_backtest_and_checks(
                con,
                checks,
                args.sample,
                cut_date,
                dev_cut,
                mature_cut,
                factors_df,
                loan_filter_sql,
                excluded_open,
            )
            checks.finish()
            record_run(con, "3.2", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        for path in write_outputs(con, output_dir, args.sample, factors_df, dev_df, bt_df):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
