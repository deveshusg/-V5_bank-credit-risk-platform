import argparse
from datetime import date
import math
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
    regulatory_parameters,
    settings,
)

MIN_OCCUPANCY_EXITS = 30
PYTHON_SPOT_CAP = 10_000
MIN_DOWNTURN_YEAR_EPISODES_SAMPLE = 10
MIN_DOWNTURN_YEAR_EPISODES_FULL = 100


def parse_args() -> argparse.Namespace:
    # Choose whether to run downturn and component LGD on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 3.3 downturn and component LGD")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def compute_component_lgd_scalar(
    property_value: float,
    hpi_fall: float,
    forced_sale_discount: float,
    costs_over_ead: float,
    ead: float,
    p_no_cure: float,
    lgd_floor: float,
    apply_stress: bool,
) -> tuple[float, float, bool]:
    # Evaluate the component LGD formula for a single loan with optional house price stress and floor
    # Return unfloored LGD, floored LGD, and floored indicator while handling zero EAD safely
    if ead <= 0.0:
        unfloored = 0.0
    else:
        used_value = property_value * (1.0 - hpi_fall) if apply_stress else property_value
        severity = max(0.0, 1.0 - used_value * (1.0 - forced_sale_discount) / ead + costs_over_ead)
        unfloored = min(1.0, max(0.0, p_no_cure * severity))
    if apply_stress:
        floored = unfloored < lgd_floor
        final_lgd = max(lgd_floor, unfloored)
    else:
        floored = False
        final_lgd = unfloored
    return unfloored, final_lgd, floored


def test_component_lgd_known() -> tuple[bool, str]:
    # Verify the component LGD formula against four hand-calculated loan cases
    # Test positive severity, 5% floor binding at low LTV, 1.0 cap at extreme LTV, and zero EAD
    u1, f1, fl1 = compute_component_lgd_scalar(100_000.0, 0.25, 0.40, 0.10, 90_000.0, 0.50, 0.05, True)
    u1_pit, f1_pit, fl1_pit = compute_component_lgd_scalar(100_000.0, 0.25, 0.40, 0.10, 90_000.0, 0.40, 0.05, False)
    u2, f2, fl2 = compute_component_lgd_scalar(400_000.0, 0.20, 0.40, 0.10, 100_000.0, 0.20, 0.05, True)
    u3, f3, fl3 = compute_component_lgd_scalar(50_000.0, 0.50, 0.40, 0.20, 100_000.0, 0.98, 0.05, True)
    u4, f4, fl4 = compute_component_lgd_scalar(200_000.0, 0.30, 0.40, 0.10, 0.0, 0.30, 0.05, True)

    exp_pit = 0.40 * (1.0 - 100_000.0 * 0.60 / 90_000.0 + 0.10)
    ok = (
        abs(u1 - 0.30) < 1e-12
        and abs(f1 - 0.30) < 1e-12
        and not fl1
        and abs(u1_pit - exp_pit) < 1e-12
        and abs(f1_pit - exp_pit) < 1e-12
        and not fl1_pit
        and abs(u2 - 0.0) < 1e-12
        and abs(f2 - 0.05) < 1e-12
        and fl2
        and abs(u3 - 1.0) < 1e-12
        and abs(f3 - 1.0) < 1e-12
        and not fl3
        and abs(u4 - 0.0) < 1e-12
        and abs(f4 - 0.05) < 1e-12
        and fl4
    )
    return ok, f"normal={f1:.4f}, pit={f1_pit:.4f}, floored={f2:.4f}, capped={f3:.4f}, zero_ead={f4:.4f}"


def peak_to_trough_sql(cut_date: date, source_table: str = "state_house_prices_monthly") -> str:
    # Build the SQL query computing maximum peak-to-trough known-at HPI fall per state over 2000 to cut_date
    # Use running-peak window maximums and apply the national US fall whenever a state fall is smaller
    return f"""
        WITH hpi AS (
            SELECT state,
                   period,
                   house_price_index_known_sa::DOUBLE AS idx
            FROM {source_table}
            WHERE period BETWEEN DATE '2000-01-01' AND DATE '{cut_date}'
              AND house_price_index_known_sa IS NOT NULL
        ),
        running_pk AS (
            SELECT state,
                   period,
                   idx,
                   MAX(idx) OVER (
                       PARTITION BY state
                       ORDER BY period
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS run_peak
            FROM hpi
        ),
        dd AS (
            SELECT state,
                   period AS trough_period,
                   idx AS trough_index,
                   run_peak AS peak_index,
                   1.0 - idx / NULLIF(run_peak, 0.0) AS fall
            FROM running_pk
        ),
        worst AS (
            SELECT state,
                   trough_period,
                   trough_index,
                   peak_index,
                   fall,
                   ROW_NUMBER() OVER (PARTITION BY state ORDER BY fall DESC, trough_period ASC) AS rn
            FROM dd
        ),
        best_per_state AS (
            SELECT w.state,
                   (
                       SELECT MIN(h.period)
                       FROM hpi h
                       WHERE h.state = w.state
                         AND h.period <= w.trough_period
                         AND h.idx = w.peak_index
                   ) AS peak_period,
                   w.peak_index,
                   w.trough_period,
                   w.trough_index,
                   w.fall
            FROM worst w
            WHERE w.rn = 1
        ),
        us_row AS (
            SELECT fall AS us_fall
            FROM best_per_state
            WHERE state = 'US'
        )
        SELECT b.state,
               b.peak_period,
               b.peak_index,
               b.trough_period,
               b.trough_index,
               b.fall,
               GREATEST(b.fall, u.us_fall) AS used,
               (b.fall < u.us_fall) AS national_fallback_applied
        FROM best_per_state b
        CROSS JOIN us_row u
        ORDER BY b.state
    """


def test_peak_to_trough_known() -> tuple[bool, str]:
    # Verify peak-to-trough SQL logic and national floor rule on a synthetic three-state HPI table
    # Check ST1 retains its 40% fall while ST2 lifts from 10% up to the 20% US fall
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE tmp_hpi AS
        SELECT * FROM (VALUES
            ('US', DATE '2006-01-01', 200.0),
            ('US', DATE '2008-01-01', 160.0),
            ('US', DATE '2012-01-01', 180.0),
            ('ST1', DATE '2006-01-01', 250.0),
            ('ST1', DATE '2009-01-01', 150.0),
            ('ST1', DATE '2012-01-01', 210.0),
            ('ST2', DATE '2007-01-01', 100.0),
            ('ST2', DATE '2008-01-01', 90.0),
            ('ST2', DATE '2011-01-01', 110.0)
        ) t(state, period, house_price_index_known_sa)
        """
    )
    rows = {
        r[0]: r
        for r in con.execute(peak_to_trough_sql(date(2025, 12, 1), "tmp_hpi")).fetchall()
    }
    con.close()
    st1, st2, us = rows["ST1"], rows["ST2"], rows["US"]
    ok = (
        abs(us[5] - 0.20) < 1e-12
        and abs(us[6] - 0.20) < 1e-12
        and abs(st1[5] - 0.40) < 1e-12
        and abs(st1[6] - 0.40) < 1e-12
        and not bool(st1[7])
        and abs(st2[5] - 0.10) < 1e-12
        and abs(st2[6] - 0.20) < 1e-12
        and bool(st2[7])
        and st1[1] == date(2006, 1, 1)
        and st1[3] == date(2009, 1, 1)
    )
    return ok, f"US={us[5]:.2f}, ST1={st1[5]:.2f}->used={st1[6]:.2f}, ST2={st2[5]:.2f}->used={st2[6]:.2f}"


def build_downturn_house_price_fall(con: duckdb.DuckDBPyConnection, cut_date: date) -> float:
    # Build downturn_house_price_fall from state known-at HPI series over 2000 to cut_date
    # Store each state's peak, trough, fall, and conservative used fall max(state_fall, us_fall)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE downturn_house_price_fall AS
        {peak_to_trough_sql(cut_date)}
        """
    )
    us_fall = float(
        con.execute("SELECT fall FROM downturn_house_price_fall WHERE state = 'US'").fetchone()[0]
    )
    return us_fall


def build_lgd_components(
    con: duckdb.DuckDBPyConnection,
    dev_cut: date,
    lgd_floor: float,
) -> tuple[bool, bool]:
    # Estimate forced-sale discount and costs/EAD medians from development train closed credit exits
    # Use occupancy segments when every occupancy group has >= 30 exits, otherwise fall back to pooled
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE dev_credit_exit_base AS
        SELECT w.loan_id,
               w.episode_number,
               COALESCE(l.occupancy_label, 'blank') AS occupancy,
               CASE
                   WHEN cel.forced_sale_discount IS NOT NULL
                       THEN LEAST(GREATEST(-cel.forced_sale_discount::DOUBLE, 0.0), 1.0)
                   ELSE NULL
               END AS fsd,
               CASE
                   WHEN cel.balance_at_default > 0.0
                       THEN GREATEST(cel.total_costs::DOUBLE / cel.balance_at_default::DOUBLE, 0.0)
                   ELSE NULL
               END AS cost_ratio
        FROM workout_lgd w
        JOIN default_episodes de
          ON de.loan_id = w.loan_id
         AND de.episode_number = w.episode_number
         AND de.version = 'adjusted'
        JOIN credit_exit_losses cel
          ON cel.loan_id = w.loan_id
         AND cel.exit_month = de.end_month
        JOIN loans_clean l
          ON l.loan_id = w.loan_id
        WHERE w.split = 'train'
          AND w.default_month <= DATE '{dev_cut}'
          AND w.resolution = 'credit exit'
          AND NOT w.proceeds_missing
        """
    )

    occ_groups = ("principal residence", "investor", "second home")
    fsd_counts = dict(
        con.execute(
            """
            SELECT occupancy, COUNT(*)
            FROM dev_credit_exit_base
            WHERE fsd IS NOT NULL
            GROUP BY occupancy
            """
        ).fetchall()
    )
    cost_counts = dict(
        con.execute(
            """
            SELECT occupancy, COUNT(*)
            FROM dev_credit_exit_base
            WHERE cost_ratio IS NOT NULL
            GROUP BY occupancy
            """
        ).fetchall()
    )
    fsd_by_occ = all(int(fsd_counts.get(occ, 0)) >= MIN_OCCUPANCY_EXITS for occ in occ_groups)
    cost_by_occ = all(int(cost_counts.get(occ, 0)) >= MIN_OCCUPANCY_EXITS for occ in occ_groups)

    fsd_occ_rows = con.execute(
        """
        SELECT occupancy, MEDIAN(fsd), COUNT(*)::BIGINT
        FROM dev_credit_exit_base
        WHERE fsd IS NOT NULL
        GROUP BY occupancy
        ORDER BY occupancy
        """
    ).fetchall()
    fsd_pool = con.execute(
        """
        SELECT 'pooled', MEDIAN(fsd), COUNT(*)::BIGINT
        FROM dev_credit_exit_base
        WHERE fsd IS NOT NULL
        """
    ).fetchone()

    cost_occ_rows = con.execute(
        """
        SELECT occupancy, MEDIAN(cost_ratio), COUNT(*)::BIGINT
        FROM dev_credit_exit_base
        WHERE cost_ratio IS NOT NULL
        GROUP BY occupancy
        ORDER BY occupancy
        """
    ).fetchall()
    cost_pool = con.execute(
        """
        SELECT 'pooled', MEDIAN(cost_ratio), COUNT(*)::BIGINT
        FROM dev_credit_exit_base
        WHERE cost_ratio IS NOT NULL
        """
    ).fetchone()

    records = []
    fsd_note = (
        f"dev train property-sale median (-credit_exit_losses.forced_sale_discount); "
        f"threshold >= {MIN_OCCUPANCY_EXITS} per occupancy -> {'by occupancy' if fsd_by_occ else 'pooled'}"
    )
    for seg, val, cnt in [*fsd_occ_rows, fsd_pool]:
        used = (seg in occ_groups) if fsd_by_occ else (seg == "pooled")
        records.append(("forced_sale_discount", str(seg), float(val), int(cnt), "median", bool(used), fsd_note))

    cost_note = (
        f"dev train credit-exit median (total_costs / balance_at_default); "
        f"threshold >= {MIN_OCCUPANCY_EXITS} per occupancy -> {'by occupancy' if cost_by_occ else 'pooled'}"
    )
    for seg, val, cnt in [*cost_occ_rows, cost_pool]:
        used = (seg in occ_groups) if cost_by_occ else (seg == "pooled")
        records.append(("costs_over_ead", str(seg), float(val), int(cnt), "median", bool(used), cost_note))

    records.append(
        (
            "lgd_floor",
            "all",
            float(lgd_floor),
            0,
            "regulatory_floor",
            True,
            "Basel CRE32.59 residential mortgage 5% LGD floor from regulatory_parameters.toml",
        )
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE lgd_components (
            parameter VARCHAR,
            segment VARCHAR,
            value DOUBLE,
            rows_used BIGINT,
            aggregation VARCHAR,
            used_for_scoring BOOLEAN,
            note VARCHAR
        )
        """
    )
    con.executemany(
        "INSERT INTO lgd_components VALUES (?, ?, ?, ?, ?, ?, ?)",
        records,
    )
    return fsd_by_occ, cost_by_occ


def build_cure_linear_sql(
    terms: dict[str, float],
    stressed: bool,
) -> str:
    # Compile Stage 1 cure linear predictor SQL for performing book_snapshots rows
    # Apply stressed LTV and suppress temporary pandemic relief when computing downturn cure odds
    if "intercept" not in terms:
        raise ValueError("lgd_model_terms missing kept intercept for stage1_cure")
    parts = [repr(float(terms["intercept"]))]
    ltv_expr = (
        "(COALESCE(b.current_ltv_known, 0.0)::DOUBLE / 100.0) / GREATEST(1.0 - hpi_fall, 1e-6)"
        if stressed
        else "(COALESCE(b.current_ltv_known, 0.0)::DOUBLE / 100.0)"
    )
    term_sql = {
        "ltv_ratio": ltv_expr,
        "months_behind_at_default": "COALESCE(b.months_behind, 0)::DOUBLE",
        "is_restructuring": "0.0",
        "hpi_chg_12m": "COALESCE(hchg.hpi_chg_12m, 0.0)",
        "era_crisis": "(YEAR(b.snapshot_month) BETWEEN 2007 AND 2009)::DOUBLE",
        "era_pandemic": "0.0" if stressed else "(YEAR(b.snapshot_month) IN (2020, 2021))::DOUBLE",
        "era_boom": "(YEAR(b.snapshot_month) BETWEEN 2004 AND 2006)::DOUBLE",
        "era_early2000s": "(YEAR(b.snapshot_month) BETWEEN 2000 AND 2003)::DOUBLE",
        "occ_I": "(b.occupancy = 'investor')::DOUBLE",
        "occ_S": "(b.occupancy = 'second home')::DOUBLE",
        "purp_C": "(b.loan_purpose = 'cash-out refinance')::DOUBLE",
        "purp_R": "(b.loan_purpose = 'rate-term refinance')::DOUBLE",
    }
    for term_name, coef in terms.items():
        if term_name == "intercept":
            continue
        if term_name not in term_sql:
            raise ValueError(f"Unsupported stage1_cure term in lgd_model_terms: {term_name}")
        parts.append(f"({repr(float(coef))} * ({term_sql[term_name]}))")
    return " + ".join(parts)


def build_loan_lgd_table(
    con: duckdb.DuckDBPyConnection,
    cut_date: date,
    latest_snap: date,
    lgd_floor: float,
    terms: dict[str, float],
    fsd_by_occ: bool,
    cost_by_occ: bool,
) -> None:
    # Build loan_lgd in DuckDB SQL across performing December books and the latest snapshot month
    # Join loan_ead, state downturn falls, and lgd_components, then apply component and floor formulas
    eta_dt_sql = build_cure_linear_sql(terms, stressed=True)
    eta_pit_sql = build_cure_linear_sql(terms, stressed=False)
    fsd_seg_expr = "b.occupancy" if fsd_by_occ else "'pooled'"
    cost_seg_expr = "b.occupancy" if cost_by_occ else "'pooled'"

    con.execute(
        f"""
        CREATE OR REPLACE TABLE loan_lgd AS
        WITH us_fall AS (
            SELECT used AS us_used_fall
            FROM downturn_house_price_fall
            WHERE state = 'US'
        ),
        snap_dates AS (
            SELECT DISTINCT snapshot_month
            FROM book_snapshots
            WHERE default_status_adjusted = 'performing'
              AND snapshot_month <= DATE '{cut_date}'
              AND (MONTH(snapshot_month) = 12 OR snapshot_month = DATE '{latest_snap}')
        ),
        state_hpi_chg AS (
            SELECT h1.state,
                   sd.snapshot_month,
                   (h1.house_price_index_known_sa / NULLIF(h13.house_price_index_known_sa, 0.0) - 1.0)::DOUBLE AS hpi_chg_12m
            FROM snap_dates sd
            JOIN state_house_prices_monthly h1
              ON h1.period = sd.snapshot_month - INTERVAL 1 MONTH
            LEFT JOIN state_house_prices_monthly h13
              ON h13.state = h1.state
             AND h13.period = sd.snapshot_month - INTERVAL 13 MONTH
        ),
        fsd_pool AS (
            SELECT value AS val FROM lgd_components WHERE parameter = 'forced_sale_discount' AND segment = 'pooled'
        ),
        cost_pool AS (
            SELECT value AS val FROM lgd_components WHERE parameter = 'costs_over_ead' AND segment = 'pooled'
        ),
        base AS (
            SELECT b.snapshot_month,
                   b.loan_id,
                   b.occupancy,
                   b.balance::DOUBLE AS balance,
                   b.current_ltv_known::DOUBLE AS current_ltv_known,
                   CASE
                       WHEN b.balance > 0.0 AND b.current_ltv_known > 0.0
                           THEN 100.0 * b.balance::DOUBLE / b.current_ltv_known::DOUBLE
                       ELSE 0.0
                   END AS known_property_value,
                   COALESCE(hf.used, uf.us_used_fall) AS hpi_fall,
                   COALESCE(fsd_seg.value, fp.val) AS forced_sale_discount,
                   COALESCE(cost_seg.value, cp.val) AS costs_over_ead,
                   CASE
                       WHEN {'TRUE' if fsd_by_occ else 'FALSE'} AND fsd_seg.segment IS NOT NULL
                           THEN fsd_seg.segment
                       ELSE 'pooled'
                   END AS fsd_segment,
                   CASE
                       WHEN {'TRUE' if cost_by_occ else 'FALSE'} AND cost_seg.segment IS NOT NULL
                           THEN cost_seg.segment
                       ELSE 'pooled'
                   END AS cost_segment,
                   e.capital_ead::DOUBLE AS capital_ead,
                   e.ifrs9_ead::DOUBLE AS ifrs9_ead,
                   hchg.hpi_chg_12m
            FROM book_snapshots b
            JOIN loan_ead e
              ON e.snapshot_month = b.snapshot_month
             AND e.loan_id = b.loan_id
            CROSS JOIN us_fall uf
            CROSS JOIN fsd_pool fp
            CROSS JOIN cost_pool cp
            LEFT JOIN downturn_house_price_fall hf
              ON hf.state = b.property_state
            LEFT JOIN state_hpi_chg hchg
              ON hchg.state = COALESCE(hf.state, 'US')
             AND hchg.snapshot_month = b.snapshot_month
            LEFT JOIN lgd_components fsd_seg
              ON fsd_seg.parameter = 'forced_sale_discount'
             AND fsd_seg.segment = {fsd_seg_expr}
             AND fsd_seg.used_for_scoring
            LEFT JOIN lgd_components cost_seg
              ON cost_seg.parameter = 'costs_over_ead'
             AND cost_seg.segment = {cost_seg_expr}
             AND cost_seg.used_for_scoring
            WHERE b.default_status_adjusted = 'performing'
              AND b.snapshot_month <= DATE '{cut_date}'
              AND (MONTH(b.snapshot_month) = 12 OR b.snapshot_month = DATE '{latest_snap}')
        ),
        calc AS (
            SELECT b.snapshot_month,
                   b.loan_id,
                   b.known_property_value,
                   b.hpi_fall AS downturn_hpi_fall,
                   b.known_property_value * (1.0 - b.hpi_fall) AS stressed_property_value,
                   b.forced_sale_discount,
                   b.costs_over_ead,
                   b.capital_ead,
                   b.ifrs9_ead,
                   b.fsd_segment || '|' || b.cost_segment AS component_segment,
                   1.0 - 1.0 / (1.0 + EXP(-GREATEST(LEAST({eta_dt_sql}, 500.0), -500.0))) AS p_no_cure_downturn,
                   1.0 - 1.0 / (1.0 + EXP(-GREATEST(LEAST({eta_pit_sql}, 500.0), -500.0))) AS p_no_cure_pit
            FROM base b
        ),
        lgds AS (
            SELECT snapshot_month,
                   loan_id,
                   p_no_cure_downturn,
                   p_no_cure_pit,
                   known_property_value,
                   downturn_hpi_fall,
                   stressed_property_value,
                   forced_sale_discount,
                   costs_over_ead,
                   capital_ead,
                   ifrs9_ead,
                   component_segment,
                   CASE
                       WHEN capital_ead <= 0.0 THEN 0.0
                       ELSE LEAST(
                           1.0,
                           GREATEST(
                               0.0,
                               p_no_cure_downturn * GREATEST(
                                   0.0,
                                   1.0 - stressed_property_value * (1.0 - forced_sale_discount) / capital_ead + costs_over_ead
                               )
                           )
                       )
                   END AS downturn_lgd_before_floor,
                   CASE
                       WHEN ifrs9_ead <= 0.0 THEN 0.0
                       ELSE LEAST(
                           1.0,
                           GREATEST(
                               0.0,
                               p_no_cure_pit * GREATEST(
                                   0.0,
                                   1.0 - known_property_value * (1.0 - forced_sale_discount) / ifrs9_ead + costs_over_ead
                               )
                           )
                       )
                   END AS pit_lgd
            FROM calc
        )
        SELECT snapshot_month,
               loan_id,
               GREATEST({repr(float(lgd_floor))}::DOUBLE, downturn_lgd_before_floor) AS capital_lgd,
               pit_lgd,
               downturn_lgd_before_floor,
               (downturn_lgd_before_floor < {repr(float(lgd_floor))}::DOUBLE) AS floored,
               p_no_cure_downturn,
               p_no_cure_pit,
               known_property_value,
               downturn_hpi_fall,
               stressed_property_value,
               forced_sale_discount,
               costs_over_ead,
               capital_ead,
               ifrs9_ead,
               component_segment
        FROM lgds
        ORDER BY snapshot_month, loan_id
        """
    )


def find_worst_3yr_downturn(
    con: duckdb.DuckDBPyConnection,
    sample: bool,
    mature_cut: date,
) -> tuple[int, int, float, float, int]:
    # Identify the worst 3 consecutive default years and long-run average realised LGD from workout_lgd
    # Return start_year, end_year, 3yr_mean_lgd, mature_lra_lgd, and 3yr_episode_count
    min_yr_n = MIN_DOWNTURN_YEAR_EPISODES_SAMPLE if sample else MIN_DOWNTURN_YEAR_EPISODES_FULL
    yr_df = con.execute(
        """
        SELECT YEAR(default_month)::INTEGER AS default_year,
               COUNT(*)::INTEGER AS n,
               AVG(realised_lgd_clipped) AS mean_lgd
        FROM workout_lgd
        WHERE NOT proceeds_missing
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    mature_lra = float(
        con.execute(
            f"""
            SELECT AVG(realised_lgd_clipped)
            FROM workout_lgd
            WHERE NOT proceeds_missing
              AND default_month <= DATE '{mature_cut}'
            """
        ).fetchone()[0]
    )

    eligible = yr_df[yr_df["n"] >= min_yr_n].reset_index(drop=True)
    if len(eligible) < 3:
        eligible = yr_df.reset_index(drop=True)

    best_start, best_end, best_mean, best_n = -1, -1, -1.0, 0
    for idx in range(len(eligible) - 2):
        sub = eligible.iloc[idx : idx + 3]
        if int(sub["default_year"].iloc[2]) - int(sub["default_year"].iloc[0]) != 2:
            continue
        mean_3yr = float(sub["mean_lgd"].mean())
        if mean_3yr > best_mean:
            best_mean = mean_3yr
            best_start = int(sub["default_year"].iloc[0])
            best_end = int(sub["default_year"].iloc[2])
            best_n = int(sub["n"].sum())

    if best_start < 0:
        raise ValueError("Unable to identify 3 consecutive default years in workout_lgd")
    ep_3yr_mean = float(
        con.execute(
            f"""
            SELECT AVG(realised_lgd_clipped)
            FROM workout_lgd
            WHERE NOT proceeds_missing
              AND YEAR(default_month) BETWEEN {best_start} AND {best_end}
            """
        ).fetchone()[0]
    )
    return best_start, best_end, ep_3yr_mean, mature_lra, best_n


def run_checks(
    con: duckdb.DuckDBPyConnection,
    checks: Checks,
    sample: bool,
    cut_date: date,
    dev_cut: date,
    mature_cut: date,
    latest_snap: date,
    lgd_floor: float,
    terms: dict[str, float],
    fsd_by_occ: bool,
    cost_by_occ: bool,
) -> tuple[int, int, float, float]:
    # Run all independent recompute, key-parity, bounds, and CRE36.83 downturn checks inside the transaction
    # Return worst 3-year downturn window and benchmarks for reporting and charting
    ok_comp, detail_comp = test_component_lgd_known()
    checks.add("self_test_component_lgd_formula", ok_comp, detail_comp)

    ok_ptt, detail_ptt = test_peak_to_trough_known()
    checks.add("self_test_peak_to_trough_hpi", ok_ptt, detail_ptt)

    # Check 3: Recompute peak-to-trough falls by an independent self-join SQL query
    second_ptt_sql = f"""
        WITH hpi AS (
            SELECT state, period, house_price_index_known_sa::DOUBLE AS idx
            FROM state_house_prices_monthly
            WHERE period BETWEEN DATE '2000-01-01' AND DATE '{cut_date}'
              AND house_price_index_known_sa IS NOT NULL
        ),
        pairs AS (
            SELECT a.state,
                   a.period AS peak_period,
                   b.period AS trough_period,
                   1.0 - b.idx / a.idx AS fall,
                   ROW_NUMBER() OVER (
                       PARTITION BY a.state
                       ORDER BY (1.0 - b.idx / a.idx) DESC, b.period ASC, a.period ASC
                   ) AS rn
            FROM hpi a
            JOIN hpi b
              ON b.state = a.state
             AND b.period >= a.period
        ),
        best AS (
            SELECT state, peak_period, trough_period, fall
            FROM pairs
            WHERE rn = 1
        ),
        us AS (
            SELECT fall AS us_fall FROM best WHERE state = 'US'
        )
        SELECT b.state,
               b.peak_period,
               b.trough_period,
               b.fall,
               GREATEST(b.fall, u.us_fall) AS used
        FROM best b
        CROSS JOIN us u
    """
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "downturn_hpi_fall_second_way_recompute",
        "SELECT state, peak_period, trough_period, fall, used FROM downturn_house_price_fall",
        second_ptt_sql,
        keys=["state"],
        values=["fall", "used"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    date_diff = int(
        con.execute(
            f"""
            SELECT COUNT(*)
            FROM downturn_house_price_fall s
            FULL OUTER JOIN ({second_ptt_sql}) r USING (state)
            WHERE s.peak_period IS DISTINCT FROM r.peak_period
               OR s.trough_period IS DISTINCT FROM r.trough_period
            """
        ).fetchone()[0]
    )
    checks.add(
        "downturn_hpi_peak_trough_dates_match",
        date_diff == 0,
        f"peak/trough period mismatches across 52 places={date_diff}",
    )

    # Check 4: Recompute lgd_components directly from raw workout_cash_flows and ltv_at_exit
    raw_comp_sql = f"""
        WITH raw_exits AS (
            SELECT COALESCE(l.occupancy_label, 'blank') AS occupancy,
                   LEAST(GREATEST(-(wcf.net_sales_proceeds::DOUBLE / NULLIF(x.indexed_value_at_disposition, 0.0) - 1.0), 0.0), 1.0) AS fsd,
                   CASE
                       WHEN de.balance_at_default > 0.0 THEN
                           GREATEST(
                               (
                                   COALESCE(wcf.foreclosure_costs, 0)
                                   + COALESCE(wcf.preservation_repair_costs, 0)
                                   + COALESCE(wcf.asset_recovery_costs, 0)
                                   + COALESCE(wcf.misc_holding_expenses, 0)
                                   + COALESCE(wcf.holding_taxes, 0)
                               )::DOUBLE / de.balance_at_default::DOUBLE,
                               0.0
                           )
                       ELSE NULL
                   END AS cost_ratio,
                   wcf.exit_code,
                   wcf.net_sales_proceeds
            FROM model_sample_lgd g
            JOIN default_resolutions dr
              ON dr.loan_id = g.loan_id AND dr.episode_number = g.episode_number
            JOIN default_episodes de
              ON de.loan_id = g.loan_id AND de.episode_number = g.episode_number AND de.version = 'adjusted'
            JOIN workout_cash_flows wcf
              ON wcf.loan_id = g.loan_id AND wcf.exit_month = de.end_month
            JOIN loans_clean l
              ON l.loan_id = g.loan_id
            LEFT JOIN ltv_at_exit x
              ON x.loan_id = g.loan_id AND x.exit_month = de.end_month
            WHERE g.split = 'train'
              AND g.default_month <= DATE '{dev_cut}'
              AND dr.resolution = 'credit exit'
              AND wcf.net_sales_proceeds IS NOT NULL
        ),
        fsd_rows AS (
            SELECT 'forced_sale_discount' AS parameter, occupancy AS segment,
                   MEDIAN(fsd) AS value, COUNT(*)::DOUBLE AS rows_used
            FROM raw_exits
            WHERE exit_code IN ('02', '03', '09') AND fsd IS NOT NULL
            GROUP BY occupancy
            UNION ALL
            SELECT 'forced_sale_discount', 'pooled',
                   MEDIAN(fsd), COUNT(*)::DOUBLE
            FROM raw_exits
            WHERE exit_code IN ('02', '03', '09') AND fsd IS NOT NULL
        ),
        cost_rows AS (
            SELECT 'costs_over_ead' AS parameter, occupancy AS segment,
                   MEDIAN(cost_ratio) AS value, COUNT(*)::DOUBLE AS rows_used
            FROM raw_exits
            WHERE cost_ratio IS NOT NULL
            GROUP BY occupancy
            UNION ALL
            SELECT 'costs_over_ead', 'pooled',
                   MEDIAN(cost_ratio), COUNT(*)::DOUBLE
            FROM raw_exits
            WHERE cost_ratio IS NOT NULL
        )
        SELECT * FROM fsd_rows
        UNION ALL
        SELECT * FROM cost_rows
    """
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "lgd_components_second_way_recompute",
        "SELECT parameter, segment, value, rows_used::DOUBLE AS rows_used FROM lgd_components WHERE parameter <> 'lgd_floor'",
        raw_comp_sql,
        keys=["parameter", "segment"],
        values=["value", "rows_used"],
        rel_tol=1e-9,
        abs_tol=1e-12,
    )

    # Check 5: Two-way key parity between loan_lgd and performing December + latest book_snapshots
    key_counts = con.execute(
        f"""
        WITH target_book AS (
            SELECT snapshot_month, loan_id
            FROM book_snapshots
            WHERE default_status_adjusted = 'performing'
              AND snapshot_month <= DATE '{cut_date}'
              AND (MONTH(snapshot_month) = 12 OR snapshot_month = DATE '{latest_snap}')
        )
        SELECT (SELECT COUNT(*) FROM (SELECT snapshot_month FROM loan_lgd GROUP BY snapshot_month HAVING COUNT(*) <> COUNT(DISTINCT loan_id))),
               (SELECT COUNT(*) FROM loan_lgd),
               (SELECT COUNT(*) FROM target_book),
               (SELECT COUNT(*) FROM target_book b ANTI JOIN loan_lgd l USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM loan_lgd l ANTI JOIN target_book b USING (snapshot_month, loan_id))
        """
    ).fetchone()
    checks.add(
        "loan_lgd_keys_match_book_snapshots",
        int(key_counts[0]) == 0 and int(key_counts[1]) == int(key_counts[2]) and int(key_counts[3]) == 0 and int(key_counts[4]) == 0,
        f"loan_lgd={int(key_counts[1]):,}, target_book={int(key_counts[2]):,}, "
        f"dup_months={key_counts[0]}, missing={key_counts[3]}, extra={key_counts[4]}",
    )

    # Check 6: Finite [0, 1] bounds, 5% Basel capital floor, and monotonicity vs PIT LGD
    bad = con.execute(
        f"""
        SELECT COUNT(*) FILTER (
                   WHERE capital_lgd IS NULL OR NOT ISFINITE(capital_lgd) OR capital_lgd < {repr(float(lgd_floor))} OR capital_lgd > 1.0
               ),
               COUNT(*) FILTER (
                   WHERE pit_lgd IS NULL OR NOT ISFINITE(pit_lgd) OR pit_lgd < 0.0 OR pit_lgd > 1.0
               ),
               COUNT(*) FILTER (
                   WHERE downturn_lgd_before_floor IS NULL OR NOT ISFINITE(downturn_lgd_before_floor)
                      OR downturn_lgd_before_floor < 0.0 OR downturn_lgd_before_floor > 1.0
               ),
               COUNT(*) FILTER (
                   WHERE p_no_cure_downturn IS NULL OR NOT ISFINITE(p_no_cure_downturn)
                      OR p_no_cure_downturn < 0.0 OR p_no_cure_downturn > 1.0
                      OR p_no_cure_pit IS NULL OR NOT ISFINITE(p_no_cure_pit)
                      OR p_no_cure_pit < 0.0 OR p_no_cure_pit > 1.0
               ),
               COUNT(*) FILTER (
                   WHERE ABS(capital_lgd - GREATEST({repr(float(lgd_floor))}::DOUBLE, downturn_lgd_before_floor)) > 1e-12
                      OR floored <> (downturn_lgd_before_floor < {repr(float(lgd_floor))}::DOUBLE)
               ),
               COUNT(*) FILTER (WHERE downturn_lgd_before_floor < pit_lgd - 1e-12),
               COUNT(*)
        FROM loan_lgd
        """
    ).fetchone()
    checks.add(
        "loan_lgd_finite_bounds_and_floor",
        all(int(v) == 0 for v in bad[:6]),
        f"checked={int(bad[6]):,}, bad_cap={bad[0]}, bad_pit={bad[1]}, bad_dt={bad[2]}, "
        f"bad_pcure={bad[3]}, floor_mismatch={bad[4]}, dt_below_pit={bad[5]}",
    )

    # Check 7: Full-book SQL aggregate recompute from source tables
    eta_dt_sql = build_cure_linear_sql(terms, stressed=True)
    eta_pit_sql = build_cure_linear_sql(terms, stressed=False)
    fsd_seg_expr = "b.occupancy" if fsd_by_occ else "'pooled'"
    cost_seg_expr = "b.occupancy" if cost_by_occ else "'pooled'"
    recomp_sql = f"""
        WITH us_fall AS (
            SELECT used AS us_used_fall FROM downturn_house_price_fall WHERE state = 'US'
        ),
        snap_dates AS (
            SELECT DISTINCT snapshot_month
            FROM book_snapshots
            WHERE default_status_adjusted = 'performing'
              AND snapshot_month <= DATE '{cut_date}'
              AND (MONTH(snapshot_month) = 12 OR snapshot_month = DATE '{latest_snap}')
        ),
        state_hpi_chg AS (
            SELECT h1.state,
                   sd.snapshot_month,
                   (h1.house_price_index_known_sa / NULLIF(h13.house_price_index_known_sa, 0.0) - 1.0)::DOUBLE AS hpi_chg_12m
            FROM snap_dates sd
            JOIN state_house_prices_monthly h1
              ON h1.period = sd.snapshot_month - INTERVAL 1 MONTH
            LEFT JOIN state_house_prices_monthly h13
              ON h13.state = h1.state AND h13.period = sd.snapshot_month - INTERVAL 13 MONTH
        ),
        fsd_pool AS (
            SELECT value AS val FROM lgd_components WHERE parameter = 'forced_sale_discount' AND segment = 'pooled'
        ),
        cost_pool AS (
            SELECT value AS val FROM lgd_components WHERE parameter = 'costs_over_ead' AND segment = 'pooled'
        ),
        src AS (
            SELECT b.snapshot_month,
                   CASE
                       WHEN b.balance > 0.0 AND b.current_ltv_known > 0.0
                           THEN 100.0 * b.balance::DOUBLE / b.current_ltv_known::DOUBLE
                       ELSE 0.0
                   END AS prop_val,
                   COALESCE(hf.used, uf.us_used_fall) AS hpi_fall,
                   COALESCE(fsd_seg.value, fp.val) AS fsd,
                   COALESCE(cost_seg.value, cp.val) AS cost_r,
                   e.capital_ead::DOUBLE AS capital_ead,
                   e.ifrs9_ead::DOUBLE AS ifrs9_ead,
                   1.0 - 1.0 / (1.0 + EXP(-GREATEST(LEAST({eta_dt_sql}, 500.0), -500.0))) AS pnc_dt,
                   1.0 - 1.0 / (1.0 + EXP(-GREATEST(LEAST({eta_pit_sql}, 500.0), -500.0))) AS pnc_pit
            FROM book_snapshots b
            JOIN loan_ead e USING (snapshot_month, loan_id)
            CROSS JOIN us_fall uf
            CROSS JOIN fsd_pool fp
            CROSS JOIN cost_pool cp
            LEFT JOIN downturn_house_price_fall hf ON hf.state = b.property_state
            LEFT JOIN state_hpi_chg hchg
              ON hchg.state = COALESCE(hf.state, 'US') AND hchg.snapshot_month = b.snapshot_month
            LEFT JOIN lgd_components fsd_seg
              ON fsd_seg.parameter = 'forced_sale_discount' AND fsd_seg.segment = {fsd_seg_expr} AND fsd_seg.used_for_scoring
            LEFT JOIN lgd_components cost_seg
              ON cost_seg.parameter = 'costs_over_ead' AND cost_seg.segment = {cost_seg_expr} AND cost_seg.used_for_scoring
            WHERE b.default_status_adjusted = 'performing'
              AND b.snapshot_month <= DATE '{cut_date}'
              AND (MONTH(b.snapshot_month) = 12 OR b.snapshot_month = DATE '{latest_snap}')
        ),
        row_lgd AS (
            SELECT snapshot_month,
                   CASE WHEN capital_ead <= 0.0 THEN 0.0
                        ELSE LEAST(1.0, pnc_dt * GREATEST(0.0, 1.0 - (prop_val * (1.0 - hpi_fall)) * (1.0 - fsd) / capital_ead + cost_r))
                   END AS dt_lgd,
                   CASE WHEN ifrs9_ead <= 0.0 THEN 0.0
                        ELSE LEAST(1.0, pnc_pit * GREATEST(0.0, 1.0 - prop_val * (1.0 - fsd) / ifrs9_ead + cost_r))
                   END AS pit_lgd
            FROM src
        )
        SELECT snapshot_month,
               COUNT(*)::DOUBLE AS rows,
               SUM(GREATEST({repr(float(lgd_floor))}::DOUBLE, dt_lgd)) AS sum_capital_lgd,
               SUM(pit_lgd) AS sum_pit_lgd,
               SUM(dt_lgd) AS sum_dt_lgd
        FROM row_lgd
        GROUP BY snapshot_month
    """
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "loan_lgd_sql_recompute",
        """
        SELECT snapshot_month,
               COUNT(*)::DOUBLE AS rows,
               SUM(capital_lgd) AS sum_capital_lgd,
               SUM(pit_lgd) AS sum_pit_lgd,
               SUM(downturn_lgd_before_floor) AS sum_dt_lgd
        FROM loan_lgd
        GROUP BY snapshot_month
        """,
        recomp_sql,
        keys=["snapshot_month"],
        values=["rows", "sum_capital_lgd", "sum_pit_lgd", "sum_dt_lgd"],
        rel_tol=1e-9,
        abs_tol=1e-9,
    )

    # Check 8: Python recompute from raw source columns (all sample rows, hash-random 10,000 on full)
    limit_sql = "" if sample else f"ORDER BY HASH(l.loan_id), l.snapshot_month, l.loan_id LIMIT {PYTHON_SPOT_CAP}"
    spot_df = con.execute(
        f"""
        WITH idx_states AS (
            SELECT DISTINCT state FROM state_house_prices_monthly
        )
        SELECT l.snapshot_month,
               YEAR(l.snapshot_month)::INTEGER AS snap_yr,
               b.balance::DOUBLE AS balance,
               b.current_ltv_known::DOUBLE AS current_ltv_known,
               b.months_behind::DOUBLE AS months_behind,
               b.occupancy,
               b.loan_purpose,
               b.property_state,
               e.capital_ead::DOUBLE AS capital_ead,
               e.ifrs9_ead::DOUBLE AS ifrs9_ead,
               COALESCE(h1.house_price_index_known_sa / NULLIF(h13.house_price_index_known_sa, 0.0) - 1.0, 0.0) AS hpi_chg_12m,
               l.capital_lgd,
               l.pit_lgd,
               l.downturn_lgd_before_floor,
               l.floored
        FROM loan_lgd l
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        JOIN loan_ead e USING (snapshot_month, loan_id)
        LEFT JOIN idx_states s ON s.state = b.property_state
        LEFT JOIN state_house_prices_monthly h1
          ON h1.state = COALESCE(s.state, 'US') AND h1.period = l.snapshot_month - INTERVAL 1 MONTH
        LEFT JOIN state_house_prices_monthly h13
          ON h13.state = COALESCE(s.state, 'US') AND h13.period = l.snapshot_month - INTERVAL 13 MONTH
        {limit_sql}
        """
    ).df()

    fall_map = dict(con.execute("SELECT state, used FROM downturn_house_price_fall").fetchall())
    us_fall_val = float(fall_map["US"])
    fsd_map = dict(
        con.execute(
            "SELECT segment, value FROM lgd_components WHERE parameter = 'forced_sale_discount' AND used_for_scoring"
        ).fetchall()
    )
    cost_map = dict(
        con.execute(
            "SELECT segment, value FROM lgd_components WHERE parameter = 'costs_over_ead' AND used_for_scoring"
        ).fetchall()
    )
    fsd_default = float(
        con.execute(
            "SELECT value FROM lgd_components WHERE parameter = 'forced_sale_discount' AND segment = 'pooled'"
        ).fetchone()[0]
    )
    cost_default = float(
        con.execute(
            "SELECT value FROM lgd_components WHERE parameter = 'costs_over_ead' AND segment = 'pooled'"
        ).fetchone()[0]
    )

    bal = spot_df["balance"].to_numpy(dtype=float)
    ltv = np.nan_to_num(spot_df["current_ltv_known"].to_numpy(dtype=float), nan=0.0)
    mb = np.nan_to_num(spot_df["months_behind"].to_numpy(dtype=float), nan=0.0)
    yr = spot_df["snap_yr"].to_numpy(dtype=int)
    occ = spot_df["occupancy"].to_numpy()
    purp = spot_df["loan_purpose"].to_numpy()
    st = spot_df["property_state"].to_numpy()
    cap_ead = spot_df["capital_ead"].to_numpy(dtype=float)
    ifrs_ead = spot_df["ifrs9_ead"].to_numpy(dtype=float)
    hchg = np.nan_to_num(spot_df["hpi_chg_12m"].to_numpy(dtype=float), nan=0.0)

    prop_val = np.where((bal > 0.0) & (ltv > 0.0), 100.0 * bal / np.where(ltv > 0.0, ltv, 1.0), 0.0)
    hpi_fall_arr = np.array([fall_map.get(s, us_fall_val) for s in st], dtype=float)
    fsd_arr = np.array([fsd_map.get(o, fsd_default) if fsd_by_occ else fsd_default for o in occ], dtype=float)
    cost_arr = np.array([cost_map.get(o, cost_default) if cost_by_occ else cost_default for o in occ], dtype=float)

    ltv_ratio_pit = ltv / 100.0
    ltv_ratio_dt = ltv_ratio_pit / np.maximum(1.0 - hpi_fall_arr, 1e-6)
    driver_vecs_pit = {
        "ltv_ratio": ltv_ratio_pit,
        "months_behind_at_default": mb,
        "is_restructuring": np.zeros(len(spot_df), dtype=float),
        "hpi_chg_12m": hchg,
        "era_crisis": ((yr >= 2007) & (yr <= 2009)).astype(float),
        "era_pandemic": np.isin(yr, [2020, 2021]).astype(float),
        "era_boom": ((yr >= 2004) & (yr <= 2006)).astype(float),
        "era_early2000s": ((yr >= 2000) & (yr <= 2003)).astype(float),
        "occ_I": (occ == "investor").astype(float),
        "occ_S": (occ == "second home").astype(float),
        "purp_C": (purp == "cash-out refinance").astype(float),
        "purp_R": (purp == "rate-term refinance").astype(float),
    }
    driver_vecs_dt = dict(driver_vecs_pit)
    driver_vecs_dt["ltv_ratio"] = ltv_ratio_dt
    driver_vecs_dt["era_pandemic"] = np.zeros(len(spot_df), dtype=float)

    eta_pit = np.full(len(spot_df), float(terms["intercept"]), dtype=float)
    eta_dt = np.full(len(spot_df), float(terms["intercept"]), dtype=float)
    for k, c in terms.items():
        if k == "intercept":
            continue
        eta_pit += float(c) * driver_vecs_pit[k]
        eta_dt += float(c) * driver_vecs_dt[k]

    pnc_pit = 1.0 - 1.0 / (1.0 + np.exp(-np.clip(eta_pit, -500.0, 500.0)))
    pnc_dt = 1.0 - 1.0 / (1.0 + np.exp(-np.clip(eta_dt, -500.0, 500.0)))

    stressed_val = prop_val * (1.0 - hpi_fall_arr)
    sev_dt = np.where(cap_ead > 0.0, np.maximum(0.0, 1.0 - stressed_val * (1.0 - fsd_arr) / np.where(cap_ead > 0.0, cap_ead, 1.0) + cost_arr), 0.0)
    sev_pit = np.where(ifrs_ead > 0.0, np.maximum(0.0, 1.0 - prop_val * (1.0 - fsd_arr) / np.where(ifrs_ead > 0.0, ifrs_ead, 1.0) + cost_arr), 0.0)

    py_dt = np.where(cap_ead > 0.0, np.clip(pnc_dt * sev_dt, 0.0, 1.0), 0.0)
    py_cap = np.maximum(lgd_floor, py_dt)
    py_pit = np.where(ifrs_ead > 0.0, np.clip(pnc_pit * sev_pit, 0.0, 1.0), 0.0)
    py_fl = py_dt < lgd_floor

    max_py_diff = float(
        max(
            np.max(np.abs(py_cap - spot_df["capital_lgd"].to_numpy(dtype=float))),
            np.max(np.abs(py_pit - spot_df["pit_lgd"].to_numpy(dtype=float))),
            np.max(np.abs(py_dt - spot_df["downturn_lgd_before_floor"].to_numpy(dtype=float))),
        )
    )
    fl_mismatches = int(np.sum(py_fl != spot_df["floored"].to_numpy(dtype=bool)))
    checks.add(
        "loan_lgd_python_recompute",
        max_py_diff < 1e-12 and fl_mismatches == 0,
        f"checked {len(spot_df):,} rows from source columns, max_abs_diff={max_py_diff:.2e}, floor_flag_mismatches={fl_mismatches}",
    )

    # Check 9 & 10: CRE36.83 downturn validation against long-run average and worst 3 consecutive years
    port_means = con.execute(
        """
        SELECT AVG(downturn_lgd_before_floor),
               AVG(capital_lgd),
               AVG(pit_lgd)
        FROM loan_lgd
        """
    ).fetchone()
    mean_dt, mean_cap, mean_pit = float(port_means[0]), float(port_means[1]), float(port_means[2])
    worst_s, worst_e, worst_3yr_real, mature_lra, worst_n = find_worst_3yr_downturn(con, sample, mature_cut)

    checks.add(
        "downturn_lgd_ge_long_run_average",
        mean_dt >= mature_lra,
        f"portfolio mean downturn_lgd={mean_dt:.4f} (capital_lgd={mean_cap:.4f}, pit_lgd={mean_pit:.4f}) "
        f"vs mature workout LRA={mature_lra:.4f}",
    )
    dt_detail = (
        f"portfolio mean downturn_lgd={mean_dt:.4f} (capital_lgd={mean_cap:.4f}) vs "
        f"worst 3yr ({worst_s}-{worst_e}, n={worst_n:,}) realised LGD={worst_3yr_real:.4f}"
    )
    if mean_dt < worst_3yr_real:
        checks.warn("downturn_lgd_vs_worst_3yr_realised", dt_detail)
    else:
        checks.add("downturn_lgd_vs_worst_3yr_realised", True, dt_detail)

    return worst_s, worst_e, worst_3yr_real, mature_lra


def write_outputs(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    sample: bool,
    lgd_floor: float,
    worst_start: int,
    worst_end: int,
    worst_3yr_real: float,
    mature_lra: float,
) -> list[Path]:
    # Export downturn_house_price_fall.csv, downturn_lgd_by_year.csv, and lgd_capital_vs_pit.png
    # Join yearly performing capital vs PIT LGD averages with realised workout LGD by default year
    output_dir.mkdir(parents=True, exist_ok=True)
    p_hpi = output_dir / "downturn_house_price_fall.csv"
    con.execute(
        f"""
        COPY (
            SELECT state,
                   peak_period,
                   peak_index,
                   trough_period,
                   trough_index,
                   fall,
                   used,
                   national_fallback_applied
            FROM downturn_house_price_fall
            ORDER BY fall DESC, state ASC
        ) TO '{p_hpi}' (HEADER)
        """
    )

    by_year = con.execute(
        f"""
        WITH snap_yr AS (
            SELECT l.snapshot_month,
                   YEAR(l.snapshot_month)::INTEGER AS year,
                   COUNT(*)::BIGINT AS performing_loans,
                   SUM(b.balance::DOUBLE) AS total_balance,
                   SUM(l.capital_ead) AS total_capital_ead,
                   SUM(l.ifrs9_ead) AS total_ifrs9_ead,
                   AVG(b.current_ltv_known::DOUBLE) AS mean_current_ltv,
                   AVG(l.p_no_cure_downturn) AS mean_p_no_cure_downturn,
                   AVG(l.p_no_cure_pit) AS mean_p_no_cure_pit,
                   AVG(l.downturn_lgd_before_floor) AS mean_downturn_lgd_before_floor,
                   AVG(l.capital_lgd) AS mean_capital_lgd,
                   SUM(l.capital_lgd * l.capital_ead) / NULLIF(SUM(l.capital_ead), 0.0) AS ead_weighted_capital_lgd,
                   AVG(l.floored::DOUBLE) AS share_floored,
                   AVG(l.pit_lgd) AS mean_pit_lgd,
                   SUM(l.pit_lgd * l.ifrs9_ead) / NULLIF(SUM(l.ifrs9_ead), 0.0) AS ead_weighted_pit_lgd
            FROM loan_lgd l
            JOIN book_snapshots b USING (snapshot_month, loan_id)
            GROUP BY 1, 2
        ),
        real_yr AS (
            SELECT YEAR(default_month)::INTEGER AS year,
                   COUNT(*)::BIGINT AS closed_workout_episodes,
                   AVG(realised_lgd_clipped) AS realised_mean_lgd,
                   SUM(realised_lgd_clipped * ead) / NULLIF(SUM(ead), 0.0) AS realised_ead_weighted_lgd
            FROM workout_lgd
            WHERE NOT proceeds_missing
            GROUP BY 1
        )
        SELECT COALESCE(s.snapshot_month, MAKE_DATE(r.year, 12, 1)) AS snapshot_month,
               COALESCE(s.year, r.year) AS year,
               s.performing_loans,
               s.total_balance,
               s.total_capital_ead,
               s.total_ifrs9_ead,
               s.mean_current_ltv,
               s.mean_p_no_cure_downturn,
               s.mean_p_no_cure_pit,
               s.mean_downturn_lgd_before_floor,
               s.mean_capital_lgd,
               s.ead_weighted_capital_lgd,
               s.share_floored,
               s.mean_pit_lgd,
               s.ead_weighted_pit_lgd,
               r.closed_workout_episodes,
               r.realised_mean_lgd,
               r.realised_ead_weighted_lgd,
               (COALESCE(s.year, r.year) BETWEEN {worst_start} AND {worst_end}) AS in_worst_3yr_downturn
        FROM snap_yr s
        FULL OUTER JOIN real_yr r ON s.year = r.year AND MONTH(s.snapshot_month) = 12
        ORDER BY 2, 1
        """
    ).df()
    p_yr = output_dir / "downturn_lgd_by_year.csv"
    by_year.to_csv(p_yr, index=False)

    # Plot December capital vs PIT LGD against realised workout LGD by default year
    # Shade the worst 3-year downturn default window and annotate key levels directly
    dec_df = by_year[by_year["snapshot_month"].dt.month == 12].copy()
    dec_df = dec_df[dec_df["performing_loans"].notna()].sort_values("year")
    yrs = dec_df["year"].to_numpy(dtype=int)
    cap_pct = dec_df["mean_capital_lgd"].to_numpy(dtype=float) * 100.0
    dt_pct = dec_df["mean_downturn_lgd_before_floor"].to_numpy(dtype=float) * 100.0
    pit_pct = dec_df["mean_pit_lgd"].to_numpy(dtype=float) * 100.0

    real_df = by_year[by_year["realised_mean_lgd"].notna()].sort_values("year")
    r_yrs = real_df["year"].to_numpy(dtype=int)
    r_pct = real_df["realised_mean_lgd"].to_numpy(dtype=float) * 100.0

    fig, ax = plt.subplots(figsize=(11.5, 5.8), facecolor="white")
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.axvspan(worst_start - 0.5, worst_end + 0.5, color="#fff5f5", alpha=0.95, zorder=0)
    ax.bar(r_yrs, r_pct, width=0.66, color="#cbd5e0", alpha=0.85, zorder=1, label="Realised workout LGD (by default year)")
    ax.plot(yrs, cap_pct, color="#c53030", lw=2.3, marker="o", ms=4.5, zorder=4, label="Capital LGD (downturn + 5% floor)")
    ax.plot(yrs, dt_pct, color="#dd6b20", lw=1.4, ls=":", zorder=3, label="Downturn LGD before floor")
    ax.plot(yrs, pit_pct, color="#2b6cb0", lw=2.2, marker="s", ms=4.0, zorder=4, label="IFRS 9 PIT LGD (unfloored)")

    ax.axhline(lgd_floor * 100.0, color="#4a5568", ls="--", lw=1.1, zorder=2)
    ax.axhline(mature_lra * 100.0, color="#718096", ls="-.", lw=1.1, zorder=2)

    ax.text(yrs[0] - 0.3, lgd_floor * 100.0 + 0.4, f"5% Basel floor", fontsize=8, color="#4a5568", va="bottom", ha="left")
    ax.text(yrs[-1] + 0.3, mature_lra * 100.0 + 0.4, f"Mature workout LRA ({mature_lra * 100.0:.1f}%)", fontsize=8, color="#4a5568", va="bottom", ha="right")
    ax.text(
        (worst_start + worst_end) / 2.0,
        max(float(np.max(r_pct)), float(np.max(cap_pct))) * 1.07,
        f"Worst 3yr defaults ({worst_start}–{worst_end})\nRealised {worst_3yr_real * 100.0:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#9b2c2c",
    )

    last_yr = int(yrs[-1])
    ax.text(last_yr + 0.25, float(cap_pct[-1]), f" {cap_pct[-1]:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#c53030")
    ax.text(last_yr + 0.25, float(pit_pct[-1]), f" {pit_pct[-1]:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#2b6cb0")

    peak_cap_idx = int(np.argmax(cap_pct))
    if yrs[peak_cap_idx] != last_yr:
        pk_x = float(yrs[peak_cap_idx]) + (0.25 if peak_cap_idx == 0 else 0.0)
        pk_ha = "left" if peak_cap_idx == 0 else "center"
        ax.text(
            pk_x,
            float(cap_pct[peak_cap_idx]) + 1.0,
            f"{int(yrs[peak_cap_idx])}: {cap_pct[peak_cap_idx]:.1f}%",
            ha=pk_ha,
            va="bottom",
            fontsize=8.2,
            color="#c53030",
        )

    ax.set_ylabel("LGD (%)")
    ax.set_xlabel("Snapshot December / Default year")
    ymax = max(float(np.max(r_pct)), float(np.max(cap_pct))) * 1.24
    ax.set_ylim(0.0, ymax)
    ax.set_xlim(min(int(yrs.min()), int(r_yrs.min())) - 0.8, last_yr + 1.8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xticks(yrs[::2] if len(yrs) > 14 else yrs)
    ax.legend(frameon=False, loc="upper right", fontsize=8.3)

    port_cap = float(np.average(cap_pct, weights=dec_df["performing_loans"]))
    port_pit = float(np.average(pit_pct, weights=dec_df["performing_loans"]))
    db_lbl = "sample" if sample else "full"
    fig.suptitle(
        f"Capital LGD averages {port_cap:.1f}% across Decembers vs {port_pit:.1f}% PIT LGD ({cap_pct[-1]:.1f}% vs {pit_pct[-1]:.1f}% in {last_yr})",
        x=0.05,
        y=0.97,
        ha="left",
        fontsize=12.0,
        fontweight="bold",
        color="#1a202c",
    )
    ax.set_title(
        f"Component downturn LGD (CRE36.83, 5% floor CRE32.59) vs unfloored IFRS 9 PIT LGD and realised workout LGD ({db_lbl} database)",
        loc="left",
        fontsize=9.2,
        color="#4a5568",
        pad=10,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p_chart = output_dir / "lgd_capital_vs_pit.png"
    fig.savefig(p_chart, dpi=300, facecolor="white")
    plt.close(fig)
    return [p_hpi, p_yr, p_chart]


def main() -> None:
    # Compute HPI downturn falls, component parameters, and loan_lgd in one transaction, then export outputs
    # Roll back automatically if any validation or CRE36.83 check fails before COMMIT
    args = parse_args()
    checks = Checks()
    cfg = settings()
    reg = regulatory_parameters()
    lgd_floor = float(reg["mortgage_lgd_floor"]["value"])
    cut_date = date.fromisoformat(cfg["data"]["data_cut_month"] + "-01")
    mature_cut = loss_common.mature_lgd_cutoff_date(cfg["data"]["data_cut_month"])
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            dev_cut = loss_common.development_default_cut(con, "model_sample_lgd", "default_month")
            latest_snap_val = con.execute(
                f"SELECT MAX(snapshot_month) FROM book_snapshots WHERE default_status_adjusted = 'performing' AND snapshot_month <= DATE '{cut_date}'"
            ).fetchone()[0]
            latest_snap = latest_snap_val if isinstance(latest_snap_val, date) else date.fromisoformat(str(latest_snap_val)[:10])

            us_fall = build_downturn_house_price_fall(con, cut_date)
            fsd_by_occ, cost_by_occ = build_lgd_components(con, dev_cut, lgd_floor)
            terms = dict(
                con.execute(
                    "SELECT term, coefficient FROM lgd_model_terms WHERE stage = 'stage1_cure' AND kept"
                ).fetchall()
            )
            build_loan_lgd_table(con, cut_date, latest_snap, lgd_floor, terms, fsd_by_occ, cost_by_occ)

            ctrl = con.execute(
                f"""
                SELECT COUNT(*),
                       COUNT(DISTINCT snapshot_month),
                       COUNT(*) FILTER (WHERE floored),
                       AVG(capital_lgd),
                       AVG(downturn_lgd_before_floor),
                       AVG(pit_lgd),
                       AVG(capital_lgd) FILTER (WHERE snapshot_month = DATE '{latest_snap}'),
                       AVG(pit_lgd) FILTER (WHERE snapshot_month = DATE '{latest_snap}')
                FROM loan_lgd
                """
            ).fetchone()
            hpi_top = con.execute(
                "SELECT state, fall, used FROM downturn_house_price_fall ORDER BY fall DESC LIMIT 1"
            ).fetchone()
            comp_used = con.execute(
                "SELECT parameter, segment, value, rows_used FROM lgd_components WHERE used_for_scoring AND parameter <> 'lgd_floor' ORDER BY 1, 2"
            ).fetchall()

            print(
                f"Database: {'sample' if args.sample else 'full'} (snapshots: {int(ctrl[1])} months up to {latest_snap}, "
                f"rows={int(ctrl[0]):,})"
            )
            print(
                f"Downturn HPI falls: US={us_fall:.2%}, max={hpi_top[0]} {hpi_top[1]:.2%} (used {hpi_top[2]:.2%}); "
                f"components: " + ", ".join(f"{p}[{s}]={v:.4f} (n={n:,})" for p, s, v, n in comp_used)
            )
            print(
                f"Control totals (loan_lgd): mean_capital_lgd={ctrl[3]:.4f}, mean_downturn_before_floor={ctrl[4]:.4f}, "
                f"mean_pit_lgd={ctrl[5]:.4f}, floored={int(ctrl[2]):,}/{int(ctrl[0]):,} ({int(ctrl[2])/int(ctrl[0]):.1%}); "
                f"latest ({latest_snap}) cap={ctrl[6]:.4f}, pit={ctrl[7]:.4f}"
            )

            worst_s, worst_e, worst_3yr_real, mature_lra = run_checks(
                con,
                checks,
                args.sample,
                cut_date,
                dev_cut,
                mature_cut,
                latest_snap,
                lgd_floor,
                terms,
                fsd_by_occ,
                cost_by_occ,
            )
            checks.finish()
            record_run(con, "3.3", Path(__file__).name, args.sample, checks)
            print(
                f"record_run: step=3.3 script={Path(__file__).name} db={'sample' if args.sample else 'full'} "
                f"checks={checks.passed}/{checks.total} warnings={checks.warnings}"
            )
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        for path in write_outputs(
            con, output_dir, args.sample, lgd_floor, worst_s, worst_e, worst_3yr_real, mature_lra
        ):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
