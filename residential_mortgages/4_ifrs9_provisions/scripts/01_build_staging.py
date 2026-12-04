import argparse
from datetime import date
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
PD_DIR = REPO_ROOT / "residential_mortgages" / "2_probability_of_default"
for p in (str(REPO_ROOT), str(MODULE_DIR), str(PD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

import ecl_common
import pd_common
from residential_mortgages.shared import (
    Checks,
    connect,
    record_run,
    settings,
)

# IFRS 9 SICR quantitative, backstop, probation, sensitivity, and diagnostic thresholds
# Keep every staging parameter in one central constant block
SICR_PD_RATIO_THRESHOLD = ecl_common.SICR_PD_RATIO_THRESHOLD
SICR_PD_ABS_INCREASE_THRESHOLD = ecl_common.SICR_PD_ABS_INCREASE_THRESHOLD
BACKSTOP_MONTHS_BEHIND = ecl_common.BACKSTOP_MONTHS_BEHIND
STAGE3_CURE_PROBATION_MONTHS = ecl_common.STAGE3_CURE_PROBATION_MONTHS
STAGE2_CLEAN_PROBATION_MONTHS = ecl_common.STAGE2_CLEAN_PROBATION_MONTHS
SENSITIVITY_RATIO_THRESHOLDS = ecl_common.SENSITIVITY_RATIO_THRESHOLDS
BACKSTOP_DIAGNOSTIC_WARN_SHARE = 0.30
STAGE2_VS_STAGE1_DR_MIN_RATIO = 3.0
QUARTER_BATCH_SIZE = 16
PYTHON_SPOT_CAP = 5_000

STAGING_TABLES = (
    "stage_snap_dates",
    "stage_first_pit",
    "stage_seasoning_profile",
    "stage_cure_windows",
    "stage_lmf_qual",
    "stage_ifrs9_stages",
    "stage_stage_transition",
)


def parse_args() -> argparse.Namespace:
    # Choose whether to run IFRS 9 staging on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 4.1 IFRS 9 staging")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def cleanup_staging(con) -> None:
    # Remove any intermediate staging tables left over from prior or failed runs
    # Drop each staging table safely in autocommit mode
    for tbl in STAGING_TABLES:
        con.execute(f"DROP TABLE IF EXISTS {tbl}")


def to_date(val) -> date:
    # Normalise a DuckDB date or timestamp return value into a Python date
    # Return date values directly and parse string representations otherwise
    return val if isinstance(val, date) else date.fromisoformat(str(val)[:10])


def snapshot_stage_select_sql(
    snap_month: date,
    prev1_month: date | None,
    prev2_month: date | None,
) -> str:
    # Build the SQL SELECT classifying every open loan at one snapshot month into Stage 1, 2, or 3
    # Combine adjusted default, quantitative PD ratio+delta, qualitative flags, backstop, and probations
    prev1_cte = (
        f"""
        prev1_qual AS (
            SELECT loan_id
            FROM stage_ifrs9_stages
            WHERE snapshot_month = DATE '{prev1_month}'
              AND NOT reason_default
              AND reason_qualitative
        ),
        """
        if prev1_month is not None
        else "prev1_qual AS (SELECT NULL::VARCHAR AS loan_id WHERE FALSE),"
    )
    prev2_cte = (
        f"""
        prev2_qual AS (
            SELECT loan_id
            FROM stage_ifrs9_stages
            WHERE snapshot_month = DATE '{prev2_month}'
              AND NOT reason_default
              AND reason_qualitative
        ),
        """
        if prev2_month is not None
        else "prev2_qual AS (SELECT NULL::VARCHAR AS loan_id WHERE FALSE),"
    )

    return f"""
        WITH {prev1_cte}
        {prev2_cte}
        ref_pd AS (
            SELECT b.loan_id,
                   fp.pd_orig,
                   {ecl_common.seasoning_reference_sql("fp.pd_orig", "COALESCE(sn.seasoning_logit - so.seasoning_logit, 0.0)")} AS pd_ref
            FROM book_snapshots b
            JOIN stage_first_pit fp ON fp.loan_id = b.loan_id
            LEFT JOIN stage_seasoning_profile sn ON sn.age = LEAST(GREATEST(b.months_on_book, 0), {ecl_common.SICR_SEASONING_MAX_AGE})
            LEFT JOIN stage_seasoning_profile so ON so.age = fp.age_orig
            WHERE b.snapshot_month = DATE '{snap_month}'
        ),
        cure_now AS (
            SELECT DISTINCT loan_id
            FROM stage_cure_windows
            WHERE cure_month <= DATE '{snap_month}'
              AND DATE_DIFF('month', cure_month, DATE '{snap_month}') <= {STAGE3_CURE_PROBATION_MONTHS}
        ),
        flags AS (
            SELECT b.snapshot_month,
                   b.loan_id,
                   b.balance::DOUBLE AS balance,
                   CASE WHEN b.default_status_adjusted = 'performing' THEN p.pit_pd::DOUBLE ELSE NULL END AS pd_now,
                   fp.pd_orig::DOUBLE AS pd_orig,
                   fp.pd_ref::DOUBLE AS pd_reference,
                   CASE
                       WHEN b.default_status_adjusted = 'performing' AND fp.pd_ref > 0.0
                       THEN p.pit_pd::DOUBLE / fp.pd_ref::DOUBLE
                       ELSE NULL
                   END AS pd_ratio,
                   CASE
                       WHEN b.default_status_adjusted = 'performing' AND fp.pd_ref IS NOT NULL
                       THEN p.pit_pd::DOUBLE - fp.pd_ref::DOUBLE
                       ELSE NULL
                   END AS pd_increase,
                   (b.default_status_adjusted IN ('in_default', 'in_probation')) AS is_defaulted,
                   (
                       b.default_status_adjusted = 'performing'
                       AND fp.pd_ref > 0.0
                       AND (p.pit_pd::DOUBLE / fp.pd_ref::DOUBLE) >= {repr(float(SICR_PD_RATIO_THRESHOLD))}
                       AND (p.pit_pd::DOUBLE - fp.pd_ref::DOUBLE) >= {repr(float(SICR_PD_ABS_INCREASE_THRESHOLD))}
                   ) AS r_quant,
                   (
                       b.default_status_adjusted = 'performing'
                       AND (
                           COALESCE(NULLIF(TRIM(b.forbearance_plan), ''), 'none') <> 'none'
                           OR COALESCE(lmf.ever_forbearance_12m, FALSE)
                           OR COALESCE(lmf.payment_deferral_12m, FALSE)
                           OR COALESCE(lmf.ever_modified, FALSE)
                           OR COALESCE(b.months_behind, 0) >= {BACKSTOP_MONTHS_BEHIND}
                       )
                   ) AS r_qual,
                   (
                       b.default_status_adjusted = 'performing'
                       AND COALESCE(b.months_behind, 0) >= {BACKSTOP_MONTHS_BEHIND}
                   ) AS r_back,
                   (
                       b.default_status_adjusted = 'performing'
                       AND (
                           cn.loan_id IS NOT NULL
                           OR (
                               COALESCE(b.months_behind, 0) < {BACKSTOP_MONTHS_BEHIND}
                               AND lmf.months_since_last_arrears IS NOT NULL
                               AND lmf.months_since_last_arrears BETWEEN 1 AND {STAGE2_CLEAN_PROBATION_MONTHS - 1}
                           )
                           OR p1.loan_id IS NOT NULL
                           OR p2.loan_id IS NOT NULL
                       )
                   ) AS raw_prob,
                   (b.default_status_adjusted = 'performing' AND cn.loan_id IS NOT NULL) AS in_cure_prob
            FROM book_snapshots b
            LEFT JOIN pit_pd p
              ON p.snapshot_month = b.snapshot_month AND p.loan_id = b.loan_id
            LEFT JOIN ref_pd fp
              ON fp.loan_id = b.loan_id
            LEFT JOIN stage_lmf_qual lmf
              ON lmf.loan_id = b.loan_id AND lmf.reporting_period = b.snapshot_month
            LEFT JOIN cure_now cn
              ON cn.loan_id = b.loan_id
            LEFT JOIN prev1_qual p1
              ON p1.loan_id = b.loan_id
            LEFT JOIN prev2_qual p2
              ON p2.loan_id = b.loan_id
            WHERE b.snapshot_month = DATE '{snap_month}'
        ),
        resolved AS (
            SELECT snapshot_month,
                   loan_id,
                   r_quant AS reason_quantitative,
                   r_qual AS reason_qualitative,
                   r_back AS reason_backstop,
                   is_defaulted AS reason_default,
                   (NOT is_defaulted AND (in_cure_prob OR (raw_prob AND NOT r_qual AND NOT r_back))) AS reason_probation,
                   pd_now,
                   pd_orig,
                   pd_reference,
                   pd_ratio,
                   pd_increase,
                   balance
            FROM flags
        )
        SELECT snapshot_month,
               loan_id,
               CASE
                   WHEN reason_default THEN 3
                   WHEN reason_quantitative OR reason_qualitative OR reason_backstop OR reason_probation THEN 2
                   ELSE 1
               END AS stage,
               CASE
                   WHEN reason_default THEN 'default'
                   WHEN NOT (reason_quantitative OR reason_qualitative OR reason_backstop OR reason_probation) THEN 'none'
                   ELSE CONCAT_WS(
                       ',',
                       CASE WHEN reason_quantitative THEN 'quantitative' END,
                       CASE WHEN reason_qualitative THEN 'qualitative' END,
                       CASE WHEN reason_backstop THEN 'backstop' END,
                       CASE WHEN reason_probation THEN 'probation' END
                   )
               END AS stage_reason,
               reason_quantitative,
               reason_qualitative,
               reason_backstop,
               reason_default,
               reason_probation,
               pd_now,
               pd_orig,
               pd_reference,
               pd_ratio,
               pd_increase,
               balance
        FROM resolved
    """


def stage_inputs_and_tables(con, cut_date: date, sample: bool) -> list[date]:
    # Stage loan-level IFRS 9 staging and transitions in autocommit mode before the transaction
    # Chunk loan_month_features extraction by acquisition quarter and staging by snapshot month
    cleanup_staging(con)

    con.execute(
        f"""
        CREATE OR REPLACE TABLE stage_snap_dates AS
        SELECT DISTINCT snapshot_month
        FROM book_snapshots
        WHERE snapshot_month <= DATE '{cut_date}'
        ORDER BY 1
        """
    )
    snap_dates = [to_date(r[0]) for r in con.execute("SELECT snapshot_month FROM stage_snap_dates ORDER BY 1").fetchall()]
    if not snap_dates:
        raise ValueError("book_snapshots has no snapshot months on or before data_cut_month")
    snap_set = set(snap_dates)

    con.execute(
        f"""
        CREATE OR REPLACE TABLE stage_first_pit AS
        SELECT p.loan_id,
               ARG_MIN(p.pit_pd, p.snapshot_month)::DOUBLE AS pd_orig,
               ARG_MIN(LEAST(GREATEST(b.months_on_book, 0), {ecl_common.SICR_SEASONING_MAX_AGE}), p.snapshot_month) AS age_orig
        FROM pit_pd p
        LEFT JOIN book_snapshots b USING (snapshot_month, loan_id)
        WHERE p.snapshot_month <= DATE '{cut_date}'
        GROUP BY p.loan_id
        """
    )

    # Book-wide seasoning profile: mean log-odds of PIT PD by months on book 0..12 on performing rows
    age_rows = con.execute(
        f"""
        SELECT b.months_on_book AS age, COUNT(*) AS n, AVG(LN(p.pit_pd / (1.0 - p.pit_pd))) AS mean_logit
        FROM pit_pd p
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        WHERE p.snapshot_month <= DATE '{cut_date}'
          AND b.default_status_adjusted = 'performing'
          AND b.months_on_book BETWEEN 0 AND {ecl_common.SICR_SEASONING_MAX_AGE}
        GROUP BY 1
        """
    ).fetchall()
    rows_by_age = {int(a): int(n) for a, n, _ in age_rows}
    logit_by_age = {int(a): float(m) for a, _, m in age_rows}
    prof = ecl_common.seasoning_profile(logit_by_age, rows_by_age)
    prof_df = pd.DataFrame(
        {
            "age": list(prof),
            "rows": [rows_by_age.get(a, 0) for a in prof],
            "mean_logit_pd": [logit_by_age.get(a) for a in prof],
            "seasoning_logit": list(prof.values()),
        }
    )
    prof_df["seasoning_pd_multiple_at_1pct"] = [
        ecl_common.seasoning_reference_pd(0.01, v) / 0.01 for v in prof_df["seasoning_logit"]
    ]
    con.register("prof_df_view", prof_df)
    con.execute("CREATE OR REPLACE TABLE stage_seasoning_profile AS SELECT * FROM prof_df_view")
    con.unregister("prof_df_view")

    con.execute(
        f"""
        CREATE OR REPLACE TABLE stage_cure_windows AS
        SELECT loan_id, cure_month
        FROM default_episodes
        WHERE version = 'adjusted'
          AND end_reason = 'cured'
          AND cure_month IS NOT NULL
          AND cure_month <= DATE '{cut_date}'
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE stage_lmf_qual (
            loan_id VARCHAR,
            reporting_period DATE,
            ever_forbearance_12m BOOLEAN,
            payment_deferral_12m BOOLEAN,
            ever_modified BOOLEAN,
            months_since_last_arrears BIGINT
        )
        """
    )
    if sample:
        con.execute(
            """
            INSERT INTO stage_lmf_qual
            SELECT f.loan_id,
                   f.reporting_period,
                   f.ever_forbearance_12m,
                   f.payment_deferral_12m,
                   f.ever_modified,
                   f.months_since_last_arrears
            FROM loan_month_features f
            JOIN stage_snap_dates d ON d.snapshot_month = f.reporting_period
            """
        )
    else:
        quarters = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT acquisition_quarter FROM loans_clean ORDER BY 1"
            ).fetchall()
        ]
        for idx in range(0, len(quarters), QUARTER_BATCH_SIZE):
            batch = quarters[idx : idx + QUARTER_BATCH_SIZE]
            q_list = ", ".join(pd_common.sql_quote(q) for q in batch)
            con.execute(
                f"""
                INSERT INTO stage_lmf_qual
                SELECT f.loan_id,
                       f.reporting_period,
                       f.ever_forbearance_12m,
                       f.payment_deferral_12m,
                       f.ever_modified,
                       f.months_since_last_arrears
                FROM loan_month_features f
                JOIN stage_snap_dates d ON d.snapshot_month = f.reporting_period
                WHERE f.acquisition_quarter IN ({q_list})
                """
            )

    first_select = snapshot_stage_select_sql(snap_dates[0], None, None)
    con.execute(f"CREATE OR REPLACE TABLE stage_ifrs9_stages AS {first_select} LIMIT 0")
    for snap in snap_dates:
        m1 = ecl_common.add_months(snap, -1)
        m2 = ecl_common.add_months(snap, -2)
        prev1 = m1 if m1 in snap_set else None
        prev2 = m2 if m2 in snap_set else None
        con.execute(f"INSERT INTO stage_ifrs9_stages {snapshot_stage_select_sql(snap, prev1, prev2)}")

    # Free intermediate lookback tables before computing pairwise transitions
    # Keep only stage_ifrs9_stages and stage_stage_transition for transactional promotion
    for tbl in ("stage_lmf_qual", "stage_first_pit", "stage_cure_windows", "stage_snap_dates"):
        con.execute(f"DROP TABLE IF EXISTS {tbl}")

    # Build pairwise stage transitions one snapshot pair at a time to bound memory on full scale
    # Compute both consecutive monthly transitions and consecutive December annual transitions
    pairs = build_transition_pairs(snap_dates)
    con.execute(
        """
        CREATE OR REPLACE TABLE stage_stage_transition (
            cadence VARCHAR,
            from_month DATE,
            to_month DATE,
            from_stage VARCHAR,
            to_stage VARCHAR,
            loans BIGINT,
            from_balance DOUBLE,
            to_balance DOUBLE,
            from_stage_share DOUBLE
        )
        """
    )
    for cadence, from_m, to_m in pairs:
        con.execute(
            f"""
            INSERT INTO stage_stage_transition
            WITH prev_rows AS (
                SELECT loan_id, stage, balance
                FROM stage_ifrs9_stages
                WHERE snapshot_month = DATE '{from_m}'
            ),
            curr_rows AS (
                SELECT loan_id, stage, balance
                FROM stage_ifrs9_stages
                WHERE snapshot_month = DATE '{to_m}'
            ),
            grouped AS (
                SELECT '{cadence}' AS cadence,
                       DATE '{from_m}' AS from_month,
                       DATE '{to_m}' AS to_month,
                       COALESCE(CAST(p.stage AS VARCHAR), 'new') AS from_stage,
                       COALESCE(CAST(c.stage AS VARCHAR), 'exited') AS to_stage,
                       COUNT(*)::BIGINT AS loans,
                       COALESCE(SUM(p.balance), 0.0)::DOUBLE AS from_balance,
                       COALESCE(SUM(c.balance), 0.0)::DOUBLE AS to_balance
                FROM prev_rows p
                FULL OUTER JOIN curr_rows c USING (loan_id)
                GROUP BY 4, 5
            )
            SELECT cadence,
                   from_month,
                   to_month,
                   from_stage,
                   to_stage,
                   loans,
                   from_balance,
                   to_balance,
                   loans::DOUBLE / NULLIF(SUM(loans) OVER (PARTITION BY from_stage), 0)::DOUBLE AS from_stage_share
            FROM grouped
            ORDER BY from_stage, to_stage
            """
        )

    return snap_dates


def build_transition_pairs(snap_dates: list[date]) -> list[tuple[str, date, date]]:
    # Build ordered (cadence, from_month, to_month) transition pairs from snapshot dates
    # Include consecutive 1-month pairs and consecutive 12-month December pairs
    snap_set = set(snap_dates)
    pairs: list[tuple[str, date, date]] = []
    for curr in snap_dates:
        prev_m = ecl_common.add_months(curr, -1)
        if prev_m in snap_set:
            pairs.append(("monthly", prev_m, curr))
        if curr.month == 12:
            prev_y = ecl_common.add_months(curr, -12)
            if prev_y in snap_set:
                pairs.append(("annual", prev_y, curr))
    return pairs


def promote_and_build_summary(con) -> None:
    # Promote staged tables and build stage_summary inside the active transaction
    # Use O(1) table rename so rollback preserves any prior committed tables
    con.execute("DROP TABLE IF EXISTS ifrs9_stages")
    con.execute("ALTER TABLE stage_ifrs9_stages RENAME TO ifrs9_stages")
    con.execute("DROP TABLE IF EXISTS stage_transition")
    con.execute("ALTER TABLE stage_stage_transition RENAME TO stage_transition")
    con.execute("DROP TABLE IF EXISTS sicr_seasoning_profile")
    con.execute("ALTER TABLE stage_seasoning_profile RENAME TO sicr_seasoning_profile")

    con.execute(
        """
        CREATE OR REPLACE TABLE stage_summary AS
        WITH snaps AS (
            SELECT DISTINCT snapshot_month FROM ifrs9_stages
        ),
        stages AS (
            SELECT UNNEST([1, 2, 3]) AS stage
        ),
        agg AS (
            SELECT snapshot_month,
                   stage,
                   COUNT(*)::BIGINT AS loans,
                   SUM(balance)::DOUBLE AS balance
            FROM ifrs9_stages
            GROUP BY 1, 2
        ),
        filled AS (
            SELECT sn.snapshot_month,
                   st.stage,
                   COALESCE(a.loans, 0)::BIGINT AS loans,
                   COALESCE(a.balance, 0.0)::DOUBLE AS balance
            FROM snaps sn
            CROSS JOIN stages st
            LEFT JOIN agg a
              ON a.snapshot_month = sn.snapshot_month AND a.stage = st.stage
        )
        SELECT snapshot_month,
               stage,
               loans,
               balance,
               loans::DOUBLE / NULLIF(SUM(loans) OVER (PARTITION BY snapshot_month), 0)::DOUBLE AS loan_share,
               balance::DOUBLE / NULLIF(SUM(balance) OVER (PARTITION BY snapshot_month), 0)::DOUBLE AS balance_share
        FROM filled
        ORDER BY snapshot_month, stage
        """
    )


def independent_month_recompute_sql(
    snap_month: date,
    prev1_month: date | None,
    prev2_month: date | None,
    cut_date: date,
) -> str:
    # Build an independent second-way SQL check query for one snapshot month
    # Recompute pd_orig via ROW_NUMBER, cure via EXISTS, and monthly probation via book_snapshots + lmf
    def prev_qual_exists(prev_m: date | None) -> str:
        # Express qualitative Stage 2 status at a prior consecutive snapshot month directly from source tables
        # Avoid reading ifrs9_stages so the check independently verifies the staging pipeline
        if prev_m is None:
            return "FALSE"
        return f"""
            EXISTS (
                SELECT 1
                FROM book_snapshots bp
                JOIN loan_month_features lp
                  ON lp.loan_id = bp.loan_id AND lp.reporting_period = bp.snapshot_month
                WHERE bp.snapshot_month = DATE '{prev_m}'
                  AND bp.loan_id = b.loan_id
                  AND bp.default_status_adjusted = 'performing'
                  AND (
                      COALESCE(NULLIF(TRIM(bp.forbearance_plan), ''), 'none') <> 'none'
                      OR COALESCE(lp.ever_forbearance_12m, FALSE)
                      OR COALESCE(lp.payment_deferral_12m, FALSE)
                      OR COALESCE(lp.ever_modified, FALSE)
                      OR COALESCE(bp.months_behind, 0) >= {BACKSTOP_MONTHS_BEHIND}
                  )
            )
        """

    return f"""
        WITH pit_ranked AS (
            SELECT pp.loan_id,
                   pp.pit_pd::DOUBLE AS pd_orig,
                   bo.months_on_book AS mob_orig,
                   ROW_NUMBER() OVER (PARTITION BY pp.loan_id ORDER BY pp.snapshot_month) AS rn
            FROM pit_pd pp
            LEFT JOIN book_snapshots bo
              ON bo.snapshot_month = pp.snapshot_month AND bo.loan_id = pp.loan_id
            WHERE pp.snapshot_month <= DATE '{cut_date}'
              AND pp.loan_id IN (SELECT loan_id FROM book_snapshots WHERE snapshot_month = DATE '{snap_month}')
        ),
        first_pd0 AS (
            SELECT loan_id, pd_orig, mob_orig FROM pit_ranked WHERE rn = 1
        ),
        first_pd AS (
            -- aged reference written as odds x exp(shift) / (1 + odds x exp(shift))
            SELECT f.loan_id,
                   f.pd_orig,
                   b.snapshot_month,
                   f.pd_orig * EXP(COALESCE(sn.seasoning_logit - so.seasoning_logit, 0.0))
                     / (1.0 - f.pd_orig + f.pd_orig * EXP(COALESCE(sn.seasoning_logit - so.seasoning_logit, 0.0))) AS pd_ref
            FROM first_pd0 f
            JOIN book_snapshots b ON b.loan_id = f.loan_id AND b.snapshot_month = DATE '{snap_month}'
            LEFT JOIN sicr_seasoning_profile sn
              ON sn.age = CASE WHEN b.months_on_book < 0 THEN 0 WHEN b.months_on_book > {ecl_common.SICR_SEASONING_MAX_AGE} THEN {ecl_common.SICR_SEASONING_MAX_AGE} ELSE b.months_on_book END
            LEFT JOIN sicr_seasoning_profile so
              ON so.age = CASE WHEN f.mob_orig < 0 THEN 0 WHEN f.mob_orig > {ecl_common.SICR_SEASONING_MAX_AGE} THEN {ecl_common.SICR_SEASONING_MAX_AGE} ELSE f.mob_orig END
        ),
        recomputed AS (
            SELECT b.snapshot_month,
                   b.loan_id,
                   b.balance::DOUBLE AS balance,
                   CASE WHEN b.default_status_adjusted = 'performing' THEN p.pit_pd::DOUBLE ELSE NULL END AS pd_now,
                   fp.pd_orig,
                   fp.pd_ref AS pd_reference,
                   CASE
                       WHEN b.default_status_adjusted = 'performing' AND fp.pd_ref > 0.0
                       THEN p.pit_pd::DOUBLE / fp.pd_ref
                       ELSE NULL
                   END AS pd_ratio,
                   CASE
                       WHEN b.default_status_adjusted = 'performing' AND fp.pd_ref IS NOT NULL
                       THEN p.pit_pd::DOUBLE - fp.pd_ref
                       ELSE NULL
                   END AS pd_increase,
                   (b.default_status_adjusted IN ('in_default', 'in_probation')) AS r_def,
                   (
                       b.default_status_adjusted = 'performing'
                       AND fp.pd_ref > 0.0
                       AND p.pit_pd::DOUBLE / fp.pd_ref >= {repr(float(SICR_PD_RATIO_THRESHOLD))}
                       AND p.pit_pd::DOUBLE - fp.pd_ref >= {repr(float(SICR_PD_ABS_INCREASE_THRESHOLD))}
                   ) AS r_quant,
                   (
                       b.default_status_adjusted = 'performing'
                       AND (
                           COALESCE(NULLIF(TRIM(b.forbearance_plan), ''), 'none') <> 'none'
                           OR COALESCE(lmf.ever_forbearance_12m, FALSE)
                           OR COALESCE(lmf.payment_deferral_12m, FALSE)
                           OR COALESCE(lmf.ever_modified, FALSE)
                           OR COALESCE(b.months_behind, 0) >= {BACKSTOP_MONTHS_BEHIND}
                       )
                   ) AS r_qual,
                   (
                       b.default_status_adjusted = 'performing'
                       AND COALESCE(b.months_behind, 0) >= {BACKSTOP_MONTHS_BEHIND}
                   ) AS r_back,
                   (
                       b.default_status_adjusted = 'performing'
                       AND EXISTS (
                           SELECT 1
                           FROM default_episodes de
                           WHERE de.loan_id = b.loan_id
                             AND de.version = 'adjusted'
                             AND de.end_reason = 'cured'
                             AND de.cure_month IS NOT NULL
                             AND de.cure_month <= b.snapshot_month
                             AND DATE_DIFF('month', de.cure_month, b.snapshot_month) <= {STAGE3_CURE_PROBATION_MONTHS}
                       )
                   ) AS in_cure_prob,
                   (
                       b.default_status_adjusted = 'performing'
                       AND (
                           (
                               COALESCE(b.months_behind, 0) < {BACKSTOP_MONTHS_BEHIND}
                               AND lmf.months_since_last_arrears IS NOT NULL
                               AND lmf.months_since_last_arrears BETWEEN 1 AND {STAGE2_CLEAN_PROBATION_MONTHS - 1}
                           )
                           OR ({prev_qual_exists(prev1_month)})
                           OR ({prev_qual_exists(prev2_month)})
                       )
                   ) AS in_clean_prob
            FROM book_snapshots b
            LEFT JOIN pit_pd p
              ON p.snapshot_month = b.snapshot_month AND p.loan_id = b.loan_id
            LEFT JOIN first_pd fp
              ON fp.loan_id = b.loan_id
            LEFT JOIN loan_month_features lmf
              ON lmf.loan_id = b.loan_id AND lmf.reporting_period = b.snapshot_month
            WHERE b.snapshot_month = DATE '{snap_month}'
        ),
        recomputed_final AS (
            SELECT snapshot_month,
                   loan_id,
                   r_quant,
                   r_qual,
                   r_back,
                   r_def,
                   (NOT r_def AND (in_cure_prob OR (in_clean_prob AND NOT r_qual AND NOT r_back))) AS r_prob,
                   pd_now,
                   pd_orig,
                   pd_reference,
                   pd_ratio,
                   pd_increase,
                   balance
            FROM recomputed
        ),
        recomputed_staged AS (
            SELECT *,
                   CASE
                       WHEN r_def THEN 3
                       WHEN r_quant OR r_qual OR r_back OR r_prob THEN 2
                       ELSE 1
                   END AS stage,
                   CASE
                       WHEN r_def THEN 'default'
                       WHEN NOT (r_quant OR r_qual OR r_back OR r_prob) THEN 'none'
                       ELSE CONCAT_WS(
                           ',',
                           CASE WHEN r_quant THEN 'quantitative' END,
                           CASE WHEN r_qual THEN 'qualitative' END,
                           CASE WHEN r_back THEN 'backstop' END,
                           CASE WHEN r_prob THEN 'probation' END
                       )
                   END AS stage_reason
            FROM recomputed_final
        )
        SELECT COUNT(*) AS checked,
               COUNT(*) FILTER (
                   WHERE s.stage IS DISTINCT FROM r.stage
                      OR s.stage_reason IS DISTINCT FROM r.stage_reason
                      OR s.reason_quantitative IS DISTINCT FROM r.r_quant
                      OR s.reason_qualitative IS DISTINCT FROM r.r_qual
                      OR s.reason_backstop IS DISTINCT FROM r.r_back
                      OR s.reason_default IS DISTINCT FROM r.r_def
                      OR s.reason_probation IS DISTINCT FROM r.r_prob
               ) AS stage_or_reason_diff,
               COUNT(*) FILTER (
                   WHERE (s.pd_now IS NULL) <> (r.pd_now IS NULL)
                      OR ABS(s.pd_now - r.pd_now) > 1e-12
                      OR (s.pd_orig IS NULL) <> (r.pd_orig IS NULL)
                      OR ABS(s.pd_orig - r.pd_orig) > 1e-12
                      OR (s.pd_reference IS NULL) <> (r.pd_reference IS NULL)
                      OR ABS(s.pd_reference - r.pd_reference) > 1e-12
                      OR (s.pd_ratio IS NULL) <> (r.pd_ratio IS NULL)
                      OR ABS(s.pd_ratio - r.pd_ratio) > 1e-12
                      OR (s.pd_increase IS NULL) <> (r.pd_increase IS NULL)
                      OR ABS(s.pd_increase - r.pd_increase) > 1e-12
                      OR ABS(s.balance - r.balance) > 1e-6
               ) AS numeric_diff
        FROM recomputed_staged r
        FULL OUTER JOIN ifrs9_stages s
          ON s.snapshot_month = r.snapshot_month AND s.loan_id = r.loan_id
        WHERE COALESCE(s.snapshot_month, r.snapshot_month) = DATE '{snap_month}'
    """


def run_checks(con, checks: Checks, cut_date: date, snap_dates: list[date]) -> None:
    # Run all self-tests, key parity, invariant, second-way recompute, and diagnostic checks inside the transaction
    # Register PASS/FAIL checks via Checks.add and diagnostic checks via Checks.warn when triggered
    for name, ok, detail in ecl_common.run_self_tests():
        checks.add(name, ok, detail)

    # Check 5: Every book_snapshots row staged exactly once (two-way key parity)
    parity = con.execute(
        f"""
        WITH bs AS (
            SELECT snapshot_month, loan_id
            FROM book_snapshots
            WHERE snapshot_month <= DATE '{cut_date}'
        )
        SELECT (SELECT COUNT(*) FROM (SELECT snapshot_month, loan_id FROM ifrs9_stages GROUP BY 1, 2 HAVING COUNT(*) > 1)),
               (SELECT COUNT(*) FROM ifrs9_stages),
               (SELECT COUNT(*) FROM bs),
               (SELECT COUNT(*) FROM bs ANTI JOIN ifrs9_stages USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM ifrs9_stages ANTI JOIN bs USING (snapshot_month, loan_id))
        """
    ).fetchone()
    checks.add(
        "ifrs9_stages_keys_match_book_snapshots",
        int(parity[0]) == 0 and int(parity[1]) == int(parity[2]) and int(parity[3]) == 0 and int(parity[4]) == 0,
        f"ifrs9_stages={int(parity[1]):,}, book_snapshots={int(parity[2]):,}, dup_keys={parity[0]}, "
        f"missing={parity[3]}, extra={parity[4]}",
    )

    # Check 6: Stage bounds, finite PD/balance, and internal reason-code consistency
    invariants = con.execute(
        """
        SELECT COUNT(*) FILTER (WHERE stage NOT IN (1, 2, 3) OR stage IS NULL),
               COUNT(*) FILTER (WHERE balance IS NULL OR NOT ISFINITE(balance) OR balance < 0.0),
               COUNT(*) FILTER (
                   WHERE stage IN (1, 2) AND (
                       pd_now IS NULL OR NOT ISFINITE(pd_now) OR pd_now <= 0.0 OR pd_now >= 1.0
                       OR pd_orig IS NULL OR NOT ISFINITE(pd_orig) OR pd_orig <= 0.0 OR pd_orig >= 1.0
                       OR pd_reference IS NULL OR NOT ISFINITE(pd_reference) OR pd_reference < pd_orig - 1e-15 OR pd_reference >= 1.0
                       OR pd_ratio IS NULL OR NOT ISFINITE(pd_ratio) OR pd_ratio <= 0.0
                       OR pd_increase IS NULL OR NOT ISFINITE(pd_increase)
                   )
               ),
               COUNT(*) FILTER (
                   WHERE stage = 3 AND (pd_now IS NOT NULL OR pd_ratio IS NOT NULL OR pd_increase IS NOT NULL)
               ),
               COUNT(*) FILTER (
                   WHERE (stage = 1 AND (stage_reason <> 'none' OR reason_quantitative OR reason_qualitative OR reason_backstop OR reason_default OR reason_probation))
                      OR (stage = 3 AND (stage_reason <> 'default' OR NOT reason_default OR reason_quantitative OR reason_qualitative OR reason_backstop OR reason_probation))
                      OR (stage = 2 AND (reason_default OR NOT (reason_quantitative OR reason_qualitative OR reason_backstop OR reason_probation)))
               ),
               COUNT(*)
        FROM ifrs9_stages
        """
    ).fetchone()
    checks.add(
        "ifrs9_stages_bounds_and_reason_consistency",
        all(int(invariants[i]) == 0 for i in range(5)),
        f"checked={int(invariants[5]):,}, bad_stage={invariants[0]}, bad_bal={invariants[1]}, "
        f"bad_perf_pd={invariants[2]}, bad_s3_pd={invariants[3]}, reason_mismatch={invariants[4]}",
    )

    # Check 7: Regulatory Stage 3 (default) and Stage 2 30+ DPD backstop invariants
    reg_inv = con.execute(
        f"""
        SELECT COUNT(*) FILTER (
                   WHERE (b.default_status_adjusted IN ('in_default', 'in_probation')) <> (s.stage = 3)
                      OR (b.default_status_adjusted IN ('in_default', 'in_probation') AND NOT s.reason_default)
               ),
               COUNT(*) FILTER (
                   WHERE b.default_status_adjusted = 'performing'
                     AND COALESCE(b.months_behind, 0) >= {BACKSTOP_MONTHS_BEHIND}
                     AND (s.stage <> 2 OR NOT s.reason_backstop)
               ),
               COUNT(*) FILTER (
                   WHERE b.default_status_adjusted = 'performing'
                     AND COALESCE(b.months_behind, 0) = 0
                     AND s.reason_backstop
               )
        FROM ifrs9_stages s
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        WHERE b.snapshot_month <= DATE '{cut_date}'
        """
    ).fetchone()
    checks.add(
        "ifrs9_stages_default_and_backstop_invariants",
        all(int(v) == 0 for v in reg_inv),
        f"stage3_default_mismatch={reg_inv[0]}, backstop_broken={reg_inv[1]}, false_backstop={reg_inv[2]}",
    )

    # Check 8: First performing snapshot per loan has pd_now == pd_orig and no quantitative SICR
    first_snap = con.execute(
        f"""
        WITH first_pit AS (
            SELECT loan_id, MIN(snapshot_month) AS first_month
            FROM pit_pd
            WHERE snapshot_month <= DATE '{cut_date}'
            GROUP BY 1
        )
        SELECT COUNT(*),
               COUNT(*) FILTER (
                   WHERE ABS(s.pd_now - s.pd_orig) > 1e-12
                      OR ABS(s.pd_reference - s.pd_orig) > 1e-12
                      OR ABS(s.pd_ratio - 1.0) > 1e-12
                      OR ABS(s.pd_increase) > 1e-12
                      OR s.reason_quantitative
               )
        FROM ifrs9_stages s
        JOIN first_pit fp
          ON fp.loan_id = s.loan_id AND fp.first_month = s.snapshot_month
        """
    ).fetchone()
    checks.add(
        "ifrs9_stages_first_snapshot_no_quant_sicr",
        int(first_snap[1]) == 0 and int(first_snap[0]) > 0,
        f"first_snapshots={int(first_snap[0]):,}, violations={first_snap[1]}",
    )

    # Check 8b: seasoning profile rows and mean log-odds recomputed in SQL; shift starts at 0 and never falls with age
    prof_chk = con.execute(
        f"""
        WITH r AS (
            SELECT b.months_on_book AS age, COUNT(*) AS n, AVG(LN(p.pit_pd) - LN(1.0 - p.pit_pd)) AS ml
            FROM book_snapshots b
            JOIN pit_pd p ON p.snapshot_month = b.snapshot_month AND p.loan_id = b.loan_id
            WHERE b.snapshot_month <= DATE '{cut_date}' AND b.default_status_adjusted = 'performing'
              AND b.months_on_book BETWEEN 0 AND {ecl_common.SICR_SEASONING_MAX_AGE}
            GROUP BY 1
        ),
        t AS (
            SELECT *, seasoning_logit - LAG(seasoning_logit) OVER (ORDER BY age) AS step FROM sicr_seasoning_profile
        )
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE t.rows <> COALESCE(r.n, 0) OR ABS(COALESCE(t.mean_logit_pd, 0) - COALESCE(r.ml, 0)) > 1e-9),
               COUNT(*) FILTER (WHERE t.step < 0 OR (t.age = 0 AND t.seasoning_logit <> 0)),
               MAX(t.seasoning_logit)
        FROM t LEFT JOIN r ON r.age = t.age
        """
    ).fetchone()
    checks.add(
        "sicr_seasoning_profile_recompute",
        int(prof_chk[0]) == ecl_common.SICR_SEASONING_MAX_AGE + 1 and int(prof_chk[1]) == 0 and int(prof_chk[2]) == 0,
        f"ages={prof_chk[0]}, value_diff={prof_chk[1]}, falling_or_bad_start={prof_chk[2]}, max_shift={prof_chk[3]:.3f} log-odds",
    )

    # Check 9: Independent second-way SQL recompute of every rule across all snapshot months
    snap_set = set(snap_dates)
    tot_checked = 0
    tot_stage_diff = 0
    tot_num_diff = 0
    for snap in snap_dates:
        m1 = ecl_common.add_months(snap, -1)
        m2 = ecl_common.add_months(snap, -2)
        q = independent_month_recompute_sql(snap, m1 if m1 in snap_set else None, m2 if m2 in snap_set else None, cut_date)
        n_chk, n_sd, n_nd = con.execute(q).fetchone()
        tot_checked += int(n_chk)
        tot_stage_diff += int(n_sd)
        tot_num_diff += int(n_nd)
    checks.add(
        "ifrs9_stages_second_way_sql_recompute",
        tot_checked > 0 and tot_stage_diff == 0 and tot_num_diff == 0,
        f"checked={tot_checked:,}, stage_or_reason_diff={tot_stage_diff}, numeric_diff={tot_num_diff}",
    )

    # Check 10: Python spot check using ecl_common.classify_ifrs9_stage on stratified rows
    spot_df = con.execute(
        f"""
        WITH first_pit AS (
            SELECT p.loan_id,
                   ARG_MIN(p.pit_pd, p.snapshot_month)::DOUBLE AS pd_orig,
                   ARG_MIN(b.months_on_book, p.snapshot_month) AS mob_orig
            FROM pit_pd p
            LEFT JOIN book_snapshots b USING (snapshot_month, loan_id)
            WHERE p.snapshot_month <= DATE '{cut_date}'
            GROUP BY 1
        ),
        cure_ep AS (
            SELECT loan_id, cure_month
            FROM default_episodes
            WHERE version = 'adjusted' AND end_reason = 'cured' AND cure_month IS NOT NULL
        ),
        sampled AS (
            SELECT s.snapshot_month,
                   s.loan_id,
                   s.stage,
                   s.stage_reason,
                   b.default_status_adjusted,
                   s.pd_now,
                   fp.pd_orig,
                   fp.mob_orig,
                   b.months_on_book AS mob_now,
                   b.forbearance_plan,
                   lmf.ever_forbearance_12m,
                   lmf.payment_deferral_12m,
                   lmf.ever_modified,
                   b.months_behind,
                   lmf.months_since_last_arrears,
                   EXISTS (
                       SELECT 1 FROM cure_ep ce
                       WHERE ce.loan_id = s.loan_id
                         AND ce.cure_month <= s.snapshot_month
                         AND DATE_DIFF('month', ce.cure_month, s.snapshot_month) <= {STAGE3_CURE_PROBATION_MONTHS}
                   ) AS in_cure_prob,
                   EXISTS (
                       SELECT 1 FROM ifrs9_stages sp
                       WHERE sp.loan_id = s.loan_id
                         AND sp.snapshot_month IN (s.snapshot_month - INTERVAL 1 MONTH, s.snapshot_month - INTERVAL 2 MONTH)
                         AND NOT sp.reason_default
                         AND sp.reason_qualitative
                   ) AS in_snap_qual_prob
            FROM ifrs9_stages s
            JOIN book_snapshots b USING (snapshot_month, loan_id)
            LEFT JOIN first_pit fp ON fp.loan_id = s.loan_id
            LEFT JOIN loan_month_features lmf ON lmf.loan_id = s.loan_id AND lmf.reporting_period = s.snapshot_month
            QUALIFY ROW_NUMBER() OVER (PARTITION BY s.stage, s.reason_probation ORDER BY HASH(s.loan_id, s.snapshot_month))
                    <= {PYTHON_SPOT_CAP // 4}
        )
        SELECT * FROM sampled
        """
    ).fetchdf()
    prof = dict(con.execute("SELECT age, seasoning_logit FROM sicr_seasoning_profile").fetchall())

    def age_of(m) -> int:
        return min(max(int(m), 0), ecl_common.SICR_SEASONING_MAX_AGE)

    py_mismatch = 0
    for r in spot_df.itertuples(index=False):
        in_arr_prob = (
            r.months_since_last_arrears is not None
            and pd.notna(r.months_since_last_arrears)
            and 1 <= int(r.months_since_last_arrears) <= (STAGE2_CLEAN_PROBATION_MONTHS - 1)
            and (r.months_behind is None or int(r.months_behind) < BACKSTOP_MONTHS_BEHIND)
        )
        in_clean_prob = bool(in_arr_prob or r.in_snap_qual_prob)
        pd_now = None if pd.isna(r.pd_now) else float(r.pd_now)
        pd_orig = None if pd.isna(r.pd_orig) else float(r.pd_orig)
        if pd_orig is not None and pd.notna(r.mob_orig) and pd.notna(r.mob_now):
            pd_orig = ecl_common.seasoning_reference_pd(pd_orig, prof[age_of(r.mob_now)] - prof[age_of(r.mob_orig)])
        mb = None if pd.isna(r.months_behind) else int(r.months_behind)
        st_py, rsn_py, _ = ecl_common.classify_ifrs9_stage(
            default_status_adjusted=r.default_status_adjusted,
            pd_now=pd_now,
            pd_orig=pd_orig,
            forbearance_plan=r.forbearance_plan,
            ever_forbearance_12m=bool(r.ever_forbearance_12m) if pd.notna(r.ever_forbearance_12m) else False,
            payment_deferral_12m=bool(r.payment_deferral_12m) if pd.notna(r.payment_deferral_12m) else False,
            ever_modified=bool(r.ever_modified) if pd.notna(r.ever_modified) else False,
            months_behind=mb,
            in_cure_probation=bool(r.in_cure_prob),
            in_clean_probation=in_clean_prob,
        )
        if int(r.stage) != st_py or str(r.stage_reason) != rsn_py:
            py_mismatch += 1
    checks.add(
        "ifrs9_stages_python_spot_recompute",
        len(spot_df) > 0 and py_mismatch == 0,
        f"spot_rows={len(spot_df):,}, mismatches={py_mismatch}",
    )

    # Check 11: stage_summary matches independent recompute from ifrs9_stages
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "stage_summary_matches_ifrs9_stages",
        """
        SELECT snapshot_month,
               stage,
               loans::DOUBLE AS loans,
               balance,
               loan_share,
               balance_share
        FROM stage_summary
        """,
        """
        WITH snaps AS (SELECT DISTINCT snapshot_month FROM ifrs9_stages),
        stages AS (SELECT UNNEST([1, 2, 3]) AS stage),
        agg AS (
            SELECT snapshot_month, stage, COUNT(*)::DOUBLE AS loans, SUM(balance)::DOUBLE AS balance
            FROM ifrs9_stages
            GROUP BY 1, 2
        ),
        filled AS (
            SELECT sn.snapshot_month,
                   st.stage,
                   COALESCE(a.loans, 0.0) AS loans,
                   COALESCE(a.balance, 0.0) AS balance
            FROM snaps sn
            CROSS JOIN stages st
            LEFT JOIN agg a ON a.snapshot_month = sn.snapshot_month AND a.stage = st.stage
        )
        SELECT snapshot_month,
               stage,
               loans,
               balance,
               loans / NULLIF(SUM(loans) OVER (PARTITION BY snapshot_month), 0.0) AS loan_share,
               balance / NULLIF(SUM(balance) OVER (PARTITION BY snapshot_month), 0.0) AS balance_share
        FROM filled
        """,
        keys=["snapshot_month", "stage"],
        values=["loans", "balance", "loan_share", "balance_share"],
        rel_tol=1e-12,
        abs_tol=1e-9,
    )

    # Check 12: stage_transition reconciles to opening and closing stage_summary and intersection totals
    trans_check = con.execute(
        """
        WITH from_tot AS (
            SELECT cadence,
                   from_month AS snapshot_month,
                   CAST(from_stage AS INTEGER) AS stage,
                   SUM(loans)::BIGINT AS loans,
                   SUM(from_balance)::DOUBLE AS balance,
                   SUM(loans) FILTER (WHERE to_stage IN ('1', '2', '3'))::BIGINT AS retained_loans
            FROM stage_transition
            WHERE from_stage IN ('1', '2', '3')
            GROUP BY 1, 2, 3
        ),
        to_tot AS (
            SELECT cadence,
                   to_month AS snapshot_month,
                   CAST(to_stage AS INTEGER) AS stage,
                   SUM(loans)::BIGINT AS loans,
                   SUM(to_balance)::DOUBLE AS balance
            FROM stage_transition
            WHERE to_stage IN ('1', '2', '3')
            GROUP BY 1, 2, 3
        ),
        from_miss AS (
            SELECT COUNT(*) AS n
            FROM from_tot f
            JOIN stage_summary s USING (snapshot_month, stage)
            WHERE f.loans <> s.loans
               OR ABS(f.balance - s.balance) > GREATEST(1e-6, 1e-10 * GREATEST(ABS(f.balance), ABS(s.balance)))
        ),
        to_miss AS (
            SELECT COUNT(*) AS n
            FROM to_tot t
            JOIN stage_summary s USING (snapshot_month, stage)
            WHERE t.loans <> s.loans
               OR ABS(t.balance - s.balance) > GREATEST(1e-6, 1e-10 * GREATEST(ABS(t.balance), ABS(s.balance)))
        ),
        share_miss AS (
            SELECT COUNT(*) AS n
            FROM (
                SELECT cadence, from_month, to_month, from_stage, SUM(from_stage_share) AS tot_sh
                FROM stage_transition
                GROUP BY 1, 2, 3, 4
                HAVING ABS(SUM(from_stage_share) - 1.0) > 1e-9
            )
        )
        SELECT (SELECT COUNT(*) FROM stage_transition),
               (SELECT n FROM from_miss),
               (SELECT n FROM to_miss),
               (SELECT n FROM share_miss)
        """
    ).fetchone()
    # Independently verify retained-loan totals (loans present in both snapshots) on a representative annual & monthly pair
    pairs = build_transition_pairs(snap_dates)
    retained_diff = 0
    for cadence, from_m, to_m in (pairs[:1] + pairs[-2:]):
        diff_n = con.execute(
            f"""
            WITH direct_ret AS (
                SELECT CAST(p.stage AS VARCHAR) AS from_stage,
                       COUNT(*)::BIGINT AS ret_loans,
                       SUM(p.balance)::DOUBLE AS ret_from_bal,
                       SUM(c.balance)::DOUBLE AS ret_to_bal
                FROM ifrs9_stages p
                JOIN ifrs9_stages c
                  ON c.loan_id = p.loan_id
                 AND c.snapshot_month = DATE '{to_m}'
                WHERE p.snapshot_month = DATE '{from_m}'
                GROUP BY 1
            ),
            stored_ret AS (
                SELECT from_stage,
                       SUM(loans)::BIGINT AS ret_loans,
                       SUM(from_balance)::DOUBLE AS ret_from_bal,
                       SUM(to_balance)::DOUBLE AS ret_to_bal
                FROM stage_transition
                WHERE cadence = '{cadence}'
                  AND from_month = DATE '{from_m}'
                  AND to_month = DATE '{to_m}'
                  AND from_stage IN ('1', '2', '3')
                  AND to_stage IN ('1', '2', '3')
                GROUP BY 1
            )
            SELECT COUNT(*)
            FROM direct_ret d
            FULL OUTER JOIN stored_ret s USING (from_stage)
            WHERE COALESCE(d.ret_loans, -1) <> COALESCE(s.ret_loans, -1)
               OR ABS(COALESCE(d.ret_from_bal, 0.0) - COALESCE(s.ret_from_bal, 0.0)) > 1e-6
               OR ABS(COALESCE(d.ret_to_bal, 0.0) - COALESCE(s.ret_to_bal, 0.0)) > 1e-6
            """
        ).fetchone()[0]
        retained_diff += int(diff_n)
    checks.add(
        "stage_transition_reconciles_to_summary",
        int(trans_check[0]) > 0
        and int(trans_check[1]) == 0
        and int(trans_check[2]) == 0
        and int(trans_check[3]) == 0
        and retained_diff == 0,
        f"rows={int(trans_check[0]):,}, pairs={len(pairs)}, from_mismatch={trans_check[1]}, "
        f"to_mismatch={trans_check[2]}, share_mismatch={trans_check[3]}, retained_mismatch={retained_diff}",
    )

    # Diagnostic 1 (WARN, not FAIL): Share of Stage 2 loans already 30+ DPD before quantitative SICR flagged them
    diag_back = con.execute(
        """
        WITH loan_firsts AS (
            SELECT loan_id,
                   MIN(snapshot_month) FILTER (WHERE stage = 2) AS first_s2,
                   MIN(snapshot_month) FILTER (WHERE stage = 2 AND reason_quantitative) AS first_quant,
                   MIN(snapshot_month) FILTER (WHERE stage = 2 AND reason_backstop) AS first_30dpd
            FROM ifrs9_stages
            GROUP BY 1
        )
        SELECT COUNT(*) FILTER (WHERE first_s2 IS NOT NULL) AS loans_s2,
               COUNT(*) FILTER (WHERE first_quant IS NOT NULL) AS loans_quant,
               COUNT(*) FILTER (WHERE first_quant IS NOT NULL AND first_30dpd IS NOT NULL AND first_30dpd < first_quant) AS loans_30dpd_before_quant,
               COUNT(*) FILTER (WHERE first_quant IS NOT NULL AND first_30dpd IS NOT NULL AND first_30dpd <= first_quant) AS loans_30dpd_at_or_before_quant,
               (SELECT COUNT(*) FROM ifrs9_stages WHERE stage = 2 AND reason_backstop AND NOT reason_quantitative) AS s2_backstop_only_rows,
               (SELECT COUNT(*) FROM ifrs9_stages WHERE stage = 2) AS s2_rows
        FROM loan_firsts
        """
    ).fetchone()
    loans_s2 = int(diag_back[0])
    loans_quant = int(diag_back[1])
    loans_before = int(diag_back[2])
    loans_at_or_before = int(diag_back[3])
    s2_back_only = int(diag_back[4])
    s2_rows = int(diag_back[5])
    share_before_s2 = (loans_before / loans_s2) if loans_s2 > 0 else 0.0
    share_before_quant = (loans_before / loans_quant) if loans_quant > 0 else 0.0
    detail_back = (
        f"30dpd_before_quant={loans_before:,}/{loans_s2:,} Stage 2 loans ({share_before_s2:.2%}), "
        f"{loans_before:,}/{loans_quant:,} quant loans ({share_before_quant:.2%}), "
        f"at_or_before={loans_at_or_before:,}, row_backstop_without_quant={s2_back_only:,}/{s2_rows:,}"
    )
    if share_before_s2 > BACKSTOP_DIAGNOSTIC_WARN_SHARE:
        checks.warn("diagnostic_backstop_does_the_work", detail_back)
    else:
        checks.add("diagnostic_backstop_does_the_work", True, detail_back)

    # Diagnostic 2 (WARN, not FAIL): 12-month default rate by stage on mature snapshots (Stage 2 >= 3x Stage 1)
    mature_cut = pd_common.mature_cutoff_date()
    dr_rows = con.execute(
        f"""
        SELECT s.stage,
               COUNT(*) FILTER (WHERE b.outcome_12m IN ('default', 'no_default'))::BIGINT AS mature_rows,
               COUNT(*) FILTER (WHERE b.outcome_12m = 'default')::BIGINT AS defaults
        FROM ifrs9_stages s
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        WHERE s.snapshot_month <= DATE '{mature_cut}'
          AND s.stage IN (1, 2)
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    dr_map = {int(st): (int(mr), int(df)) for st, mr, df in dr_rows}
    mr1, df1 = dr_map.get(1, (0, 0))
    mr2, df2 = dr_map.get(2, (0, 0))
    dr1 = (df1 / mr1) if mr1 > 0 else 0.0
    dr2 = (df2 / mr2) if mr2 > 0 else 0.0
    ratio_21 = (dr2 / dr1) if dr1 > 0.0 else 0.0
    detail_dr = (
        f"mature_up_to={mature_cut}, stage1={dr1:.3%} ({df1:,}/{mr1:,}), "
        f"stage2={dr2:.3%} ({df2:,}/{mr2:,}), ratio={ratio_21:.2f}x"
    )
    if dr1 <= 0.0 or ratio_21 < STAGE2_VS_STAGE1_DR_MIN_RATIO:
        checks.warn("diagnostic_mature_default_rate_separation", detail_dr)
    else:
        checks.add("diagnostic_mature_default_rate_separation", True, detail_dr)


def compute_sensitivity_df(con, cut_date: date, latest_snap: date) -> pd.DataFrame:
    # Measure Stage 2 loan and balance shares across quantitative PD ratio thresholds 1.5, 2.0, and 3.0
    # Hold the 0.5pp absolute PD increase, qualitative, backstop, and probation rules constant
    mature_cut = pd_common.mature_cutoff_date()
    rows = []
    for ratio_thr in SENSITIVITY_RATIO_THRESHOLDS:
        res = con.execute(
            f"""
            WITH eval AS (
                SELECT s.snapshot_month,
                       s.balance,
                       b.outcome_12m,
                       s.reason_default,
                       s.reason_qualitative,
                       s.reason_backstop,
                       s.reason_probation,
                       (
                           NOT s.reason_default
                           AND s.pd_ratio IS NOT NULL
                           AND s.pd_ratio >= {repr(float(ratio_thr))}
                           AND s.pd_increase >= {repr(float(SICR_PD_ABS_INCREASE_THRESHOLD))}
                       ) AS quant_hit
                FROM ifrs9_stages s
                JOIN book_snapshots b USING (snapshot_month, loan_id)
                WHERE s.snapshot_month <= DATE '{cut_date}'
            ),
            staged AS (
                SELECT *,
                       CASE
                           WHEN reason_default THEN 3
                           WHEN quant_hit OR reason_qualitative OR reason_backstop OR reason_probation THEN 2
                           ELSE 1
                       END AS sim_stage
                FROM eval
            )
            SELECT 'all_snapshots' AS scope,
                   COUNT(*)::BIGINT AS total_loans,
                   SUM(balance)::DOUBLE AS total_balance,
                   COUNT(*) FILTER (WHERE sim_stage = 2)::BIGINT AS stage2_loans,
                   COALESCE(SUM(balance) FILTER (WHERE sim_stage = 2), 0.0)::DOUBLE AS stage2_balance,
                   COUNT(*) FILTER (WHERE sim_stage = 2 AND quant_hit)::BIGINT AS quant_triggered_loans,
                   COUNT(*) FILTER (
                       WHERE sim_stage = 2 AND quant_hit AND NOT reason_qualitative AND NOT reason_backstop AND NOT reason_probation
                   )::BIGINT AS quant_only_stage2_loans,
                   COUNT(*) FILTER (WHERE sim_stage = 2 AND snapshot_month <= DATE '{mature_cut}' AND outcome_12m IN ('default', 'no_default'))::BIGINT AS s2_mature_rows,
                   COUNT(*) FILTER (WHERE sim_stage = 2 AND snapshot_month <= DATE '{mature_cut}' AND outcome_12m = 'default')::BIGINT AS s2_mature_defaults
            FROM staged
            UNION ALL
            SELECT 'latest_snapshot' AS scope,
                   COUNT(*)::BIGINT,
                   SUM(balance)::DOUBLE,
                   COUNT(*) FILTER (WHERE sim_stage = 2)::BIGINT,
                   COALESCE(SUM(balance) FILTER (WHERE sim_stage = 2), 0.0)::DOUBLE,
                   COUNT(*) FILTER (WHERE sim_stage = 2 AND quant_hit)::BIGINT,
                   COUNT(*) FILTER (
                       WHERE sim_stage = 2 AND quant_hit AND NOT reason_qualitative AND NOT reason_backstop AND NOT reason_probation
                   )::BIGINT,
                   NULL::BIGINT,
                   NULL::BIGINT
            FROM staged
            WHERE snapshot_month = DATE '{latest_snap}'
            """
        ).fetchall()
        for r in rows_from_sens(ratio_thr, res):
            rows.append(r)
    return pd.DataFrame(rows)


def rows_from_sens(ratio_thr: float, res: list[tuple]) -> list[dict]:
    # Format raw SQL sensitivity tuples into structured dictionary rows
    # Compute loan share, balance share, and mature 12-month Stage 2 default rate
    out = []
    for scope, tot_n, tot_b, s2_n, s2_b, q_trig, q_only, mat_n, mat_d in res:
        tot_n = int(tot_n)
        tot_b = float(tot_b or 0.0)
        s2_n = int(s2_n)
        s2_b = float(s2_b or 0.0)
        dr = (int(mat_d) / int(mat_n)) if mat_n and int(mat_n) > 0 else float("nan")
        out.append(
            {
                "scope": scope,
                "ratio_threshold": float(ratio_thr),
                "abs_increase_threshold": float(SICR_PD_ABS_INCREASE_THRESHOLD),
                "total_loans": tot_n,
                "total_balance": tot_b,
                "stage2_loans": s2_n,
                "stage2_loan_share": (s2_n / tot_n) if tot_n > 0 else 0.0,
                "stage2_balance": s2_b,
                "stage2_balance_share": (s2_b / tot_b) if tot_b > 0.0 else 0.0,
                "quant_triggered_loans": int(q_trig),
                "quant_only_stage2_loans": int(q_only),
                "stage2_mature_default_rate": dr,
            }
        )
    return out


def plot_stage_mix(sum_df: pd.DataFrame, output_dir: Path, sample: bool) -> Path:
    # Plot Stage 1, Stage 2, and Stage 3 balance shares across annual Decembers and trailing 24 months
    # Use a two-panel layout with direct labels, white background, and top/right spines removed
    df = sum_df.copy()
    df["snapshot_month"] = pd.to_datetime(df["snapshot_month"])
    piv = df.pivot(index="snapshot_month", columns="stage", values="balance_share").fillna(0.0).sort_index()
    for st in (1, 2, 3):
        if st not in piv.columns:
            piv[st] = 0.0
    piv = piv[[1, 2, 3]]

    dec_piv = piv[piv.index.month == 12]
    latest_date = piv.index.max()
    trail_start = latest_date - pd.DateOffset(months=23)
    mon_piv = piv[piv.index >= trail_start]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.2), dpi=300, facecolor="white", gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    colors = {1: "#2b6cb0", 2: "#dd6b20", 3: "#c53030"}
    labels = {1: "Stage 1 (12m ECL)", 2: "Stage 2 (SICR)", 3: "Stage 3 (Credit-impaired)"}

    # Plot stacked Stage 2 + Stage 3 elevated-risk shares and Stage 1 residual in two aligned views
    # Highlight crisis and pandemic peaks with direct annotations on the annual panel
    for ax, sub, title_lbl in (
        (ax1, dec_piv, "Annual December snapshots (2000–2025)"),
        (ax2, mon_piv, f"Trailing 24 monthly snapshots ({mon_piv.index.min():%Y-%m} to {latest_date:%Y-%m})"),
    ):
        x = np.arange(len(sub))
        s1 = sub[1].to_numpy()
        s2 = sub[2].to_numpy()
        s3 = sub[3].to_numpy()
        ax.stackplot(x, s3, s2, s1, colors=[colors[3], colors[2], colors[1]], alpha=0.88)
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(0.0, 1.0)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(title_lbl, loc="left", fontsize=10.0, fontweight="bold", color="#2d3748", pad=8)

    # Format annual x-ticks cleanly every 5 years plus latest year
    # Keep tick labels sparse so dates never overlap
    dec_dates = list(dec_piv.index)
    dec_ticks = [i for i, d in enumerate(dec_dates) if d.year % 5 == 0 or i == len(dec_dates) - 1]
    ax1.set_xticks(dec_ticks)
    ax1.set_xticklabels([dec_dates[i].strftime("%Y") for i in dec_ticks], fontsize=8.5)

    mon_dates = list(mon_piv.index)
    mon_ticks = [i for i in range(0, len(mon_dates), 4)]
    if len(mon_dates) - 1 not in mon_ticks:
        mon_ticks.append(len(mon_dates) - 1)
    ax2.set_xticks(mon_ticks)
    ax2.set_xticklabels([mon_dates[i].strftime("%Y-%m") for i in mon_ticks], fontsize=8.0, rotation=25, ha="right")

    # Direct labels inside the Stage 1 region and peak Stage 2+3 callouts on the annual panel
    # Avoid legends by labelling stages and key crisis peaks directly on the figure
    ax1.text(len(dec_dates) * 0.50, 0.72, labels[1], color="white", fontsize=9.5, fontweight="bold", ha="center")
    elev_dec = (dec_piv[2] + dec_piv[3]).to_numpy()
    peak_idx = int(np.argmax(elev_dec))
    peak_dt = dec_dates[peak_idx]
    ax1.annotate(
        f"Peak Stage 2+3: {elev_dec[peak_idx]:.1%} ({peak_dt:%Y-%m})",
        xy=(peak_idx, elev_dec[peak_idx]),
        xytext=(max(peak_idx - 2, 1), min(elev_dec[peak_idx] + 0.14, 0.88)),
        arrowprops={"arrowstyle": "->", "color": "#1a202c", "lw": 0.9},
        fontsize=8.5,
        fontweight="bold",
        color="#1a202c",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cbd5e0", "alpha": 0.92},
    )
    if date(2020, 12, 1) in [d.date() for d in dec_dates]:
        i20 = [d.date() for d in dec_dates].index(date(2020, 12, 1))
        ax1.annotate(
            f"COVID 2020-12: {elev_dec[i20]:.1%}",
            xy=(i20, elev_dec[i20]),
            xytext=(max(i20 - 5, 1), min(elev_dec[i20] + 0.18, 0.82)),
            arrowprops={"arrowstyle": "->", "color": "#1a202c", "lw": 0.9},
            fontsize=8.3,
            color="#1a202c",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cbd5e0", "alpha": 0.92},
        )

    last_s3 = float(mon_piv[3].iloc[-1])
    last_s2 = float(mon_piv[2].iloc[-1])
    last_s1 = float(mon_piv[1].iloc[-1])
    x_end = len(mon_dates) - 1
    ax2.text(x_end * 0.45, 0.58, f"Stage 1: {last_s1:.1%} latest", color="white", fontsize=9.0, fontweight="bold", ha="center")
    ax2.annotate(
        f"Stage 2: {last_s2:.1%}\nStage 3: {last_s3:.1%}",
        xy=(x_end, last_s3 + last_s2 * 0.5),
        xytext=(max(x_end - 11, 0), min(last_s3 + last_s2 + 0.18, 0.48)),
        arrowprops={"arrowstyle": "->", "color": "#1a202c", "lw": 0.9},
        fontsize=8.5,
        fontweight="bold",
        color="#1a202c",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cbd5e0", "alpha": 0.92},
    )

    db_lbl = "sample" if sample else "full"
    fig.suptitle(
        f"Stage 2 + Stage 3 balance share peaked at {elev_dec[peak_idx]:.1%} in {peak_dt:%Y-%m} and stands at {last_s2 + last_s3:.1%} in {latest_date:%Y-%m}",
        x=0.04,
        y=0.98,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        color="#1a202c",
    )
    fig.text(
        0.04,
        0.925,
        f"IFRS 9 stage mix by balance across December and trailing monthly snapshots ({db_lbl} database; PIT PD ratio >= 2x & +0.5pp, 30+ DPD backstop, probation)",
        fontsize=8.8,
        color="#4a5568",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    p_chart = output_dir / "stage_mix_by_month.png"
    fig.savefig(p_chart, dpi=300, facecolor="white")
    plt.close(fig)
    return p_chart


def write_outputs(con, output_dir: Path, sample: bool, cut_date: date, latest_snap: date) -> list[Path]:
    # Export CSV summaries, sensitivity results, and the stage-mix chart after COMMIT
    # Ensure output directory exists and write all four Step 4.1 output artefacts
    output_dir.mkdir(parents=True, exist_ok=True)
    sum_df = con.execute("SELECT * FROM stage_summary ORDER BY snapshot_month, stage").fetchdf()
    trans_df = con.execute(
        "SELECT * FROM stage_transition ORDER BY cadence, from_month, to_month, from_stage, to_stage"
    ).fetchdf()
    sens_df = compute_sensitivity_df(con, cut_date, latest_snap)

    p_sum = output_dir / "stage_summary.csv"
    p_trans = output_dir / "stage_transition.csv"
    p_sens = output_dir / "stage2_threshold_sensitivity.csv"
    p_season = output_dir / "sicr_seasoning_profile.csv"
    con.execute("SELECT * FROM sicr_seasoning_profile ORDER BY age").fetchdf().to_csv(p_season, index=False)
    sum_df.to_csv(p_sum, index=False)
    trans_df.to_csv(p_trans, index=False)
    sens_df.to_csv(p_sens, index=False)
    p_chart = plot_stage_mix(sum_df, output_dir, sample)
    return [p_sum, p_trans, p_sens, p_season, p_chart]


def main() -> None:
    # Build ifrs9_stages, stage_summary, and stage_transition, validate all checks, and export outputs
    # Stage large per-snapshot tables in autocommit first, then promote and verify inside one transaction
    args = parse_args()
    checks = Checks()
    cfg = settings()
    cut_date = ecl_common.parse_month(cfg["data"]["data_cut_month"])
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")

    con = connect(sample=args.sample, read_only=False)
    try:
        snap_dates = stage_inputs_and_tables(con, cut_date, args.sample)
        latest_snap = snap_dates[-1]

        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            promote_and_build_summary(con)

            ctrl = con.execute(
                """
                SELECT COUNT(*),
                       COUNT(DISTINCT snapshot_month),
                       COUNT(*) FILTER (WHERE stage = 1),
                       COUNT(*) FILTER (WHERE stage = 2),
                       COUNT(*) FILTER (WHERE stage = 3),
                       SUM(balance),
                       SUM(balance) FILTER (WHERE stage = 1),
                       SUM(balance) FILTER (WHERE stage = 2),
                       SUM(balance) FILTER (WHERE stage = 3)
                FROM ifrs9_stages
                """
            ).fetchone()
            latest_ctrl = con.execute(
                f"""
                SELECT stage, loans, balance, loan_share, balance_share
                FROM stage_summary
                WHERE snapshot_month = DATE '{latest_snap}'
                ORDER BY stage
                """
            ).fetchall()

            print(
                f"Database: {'sample' if args.sample else 'full'} (snapshots: {int(ctrl[1])} up to {latest_snap}, "
                f"rows={int(ctrl[0]):,}, balance=${ctrl[5]:,.0f})"
            )
            print(
                f"Pooled stage rows: S1={int(ctrl[2]):,}, S2={int(ctrl[3]):,}, S3={int(ctrl[4]):,} | "
                f"balance: S1=${ctrl[6]:,.0f}, S2=${ctrl[7]:,.0f}, S3=${ctrl[8]:,.0f}"
            )
            print(
                f"Latest snapshot ({latest_snap}): "
                + ", ".join(
                    f"S{int(st)}={int(ln):,} (${bal:,.0f}, {bsh:.2%} bal)"
                    for st, ln, bal, _, bsh in latest_ctrl
                )
            )

            run_checks(con, checks, cut_date, snap_dates)
            checks.finish()
            record_run(con, "4.1", Path(__file__).name, args.sample, checks)
            print(
                f"record_run: step=4.1 script={Path(__file__).name} db={'sample' if args.sample else 'full'} "
                f"checks={checks.passed}/{checks.total} warnings={checks.warnings}"
            )
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
                cleanup_staging(con)

        for path in write_outputs(con, output_dir, args.sample, cut_date, latest_snap):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
