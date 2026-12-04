import argparse
from collections import defaultdict
import csv
from datetime import date
from decimal import Decimal
import math
import os
from pathlib import Path
import sys
import textwrap

# Add the repository root to the import path and point the matplotlib cache inside the repo
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data/tmp/matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

from residential_mortgages.shared import Checks, connect, record_run, settings

ORIGINATION_NUMERIC_FIELDS = [
    "credit_score",
    "co_borrower_credit_score",
    "orig_ltv",
    "orig_cltv",
    "dti",
    "note_rate",
    "orig_upb",
    "loan_term",
    "mi_pct",
    "num_borrowers",
    "num_units",
]

MONTHLY_DISCRETE_FIELDS = [
    "loan_age",
    "months_to_maturity",
    "delinquency_months",
]

MONTHLY_CONTINUOUS_FIELDS = [
    "current_rate",
    "current_upb",
]

MONTHLY_NUMERIC_FIELDS = [
    "current_rate",
    "current_upb",
    "loan_age",
    "months_to_maturity",
    "delinquency_months",
]

CATEGORICAL_FIELDS = [
    "channel",
    "loan_purpose",
    "property_type",
    "occupancy",
    "num_units",
    "first_time_buyer",
    "amortization_type",
    "interest_only",
    "mi_type",
    "property_valuation_method",
    "high_balance_loan",
    "relocation_mortgage",
]

TARGET_PERCENTILES = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
PERCENTILE_LABELS = ["p1", "p5", "p25", "p50", "p75", "p95", "p99"]
CURRENT_RATE_BIN_WIDTH = 0.001
CURRENT_UPB_BIN_WIDTH = 100.0
SHARE_TOLERANCE = 1e-9
CHECK_TOLERANCE = 1e-6

IMPOSSIBLE_RULES = [
    {
        "rule_name": "credit_score_out_of_range",
        "table_name": "loans",
        "field": "credit_score",
        "rule_description": "credit_score < 300 OR credit_score > 850",
        "evaluated_cond": "credit_score IS NOT NULL",
        "violation_cond": "credit_score IS NOT NULL AND (credit_score < 300 OR credit_score > 850)",
        "value_expr": "CAST(credit_score AS DOUBLE)",
    },
    {
        "rule_name": "ltv_out_of_range",
        "table_name": "loans",
        "field": "orig_ltv",
        "rule_description": "orig_ltv <= 0 OR orig_ltv > 150",
        "evaluated_cond": "orig_ltv IS NOT NULL",
        "violation_cond": "orig_ltv IS NOT NULL AND (orig_ltv <= 0 OR orig_ltv > 150)",
        "value_expr": "CAST(orig_ltv AS DOUBLE)",
    },
    {
        "rule_name": "cltv_below_ltv",
        "table_name": "loans",
        "field": "orig_cltv",
        "rule_description": "orig_cltv < orig_ltv",
        "evaluated_cond": "orig_cltv IS NOT NULL AND orig_ltv IS NOT NULL",
        "violation_cond": "orig_cltv IS NOT NULL AND orig_ltv IS NOT NULL AND orig_cltv < orig_ltv",
        "value_expr": "CAST(orig_cltv AS DOUBLE)",
    },
    {
        "rule_name": "dti_out_of_range",
        "table_name": "loans",
        "field": "dti",
        "rule_description": "dti <= 0 OR dti > 100",
        "evaluated_cond": "dti IS NOT NULL",
        "violation_cond": "dti IS NOT NULL AND (dti <= 0 OR dti > 100)",
        "value_expr": "CAST(dti AS DOUBLE)",
    },
    {
        "rule_name": "note_rate_out_of_range",
        "table_name": "loans",
        "field": "note_rate",
        "rule_description": "note_rate <= 0 OR note_rate > 20",
        "evaluated_cond": "note_rate IS NOT NULL",
        "violation_cond": "note_rate IS NOT NULL AND (note_rate <= 0 OR note_rate > 20)",
        "value_expr": "CAST(note_rate AS DOUBLE)",
    },
    {
        "rule_name": "orig_upb_non_positive",
        "table_name": "loans",
        "field": "orig_upb",
        "rule_description": "orig_upb <= 0",
        "evaluated_cond": "orig_upb IS NOT NULL",
        "violation_cond": "orig_upb IS NOT NULL AND orig_upb <= 0",
        "value_expr": "CAST(orig_upb AS DOUBLE)",
    },
    {
        "rule_name": "loan_term_out_of_range",
        "table_name": "loans",
        "field": "loan_term",
        "rule_description": "loan_term < 60 OR loan_term > 480",
        "evaluated_cond": "loan_term IS NOT NULL",
        "violation_cond": "loan_term IS NOT NULL AND (loan_term < 60 OR loan_term > 480)",
        "value_expr": "CAST(loan_term AS DOUBLE)",
    },
    {
        "rule_name": "current_upb_negative",
        "table_name": "loan_months",
        "field": "current_upb",
        "rule_description": "current_upb < 0",
        "evaluated_cond": "current_upb IS NOT NULL",
        "violation_cond": "current_upb IS NOT NULL AND current_upb < 0",
        "value_expr": "CAST(current_upb AS DOUBLE)",
    },
]


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database execution
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Profile origination and monthly numeric fields, categorical mix, and impossible values."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def data_cut_date(config: dict) -> date:
    # Convert settings data_cut_month YYYY-MM into the first-of-month calendar date
    # Split year and month components and return a date on day 1
    year_str, month_str = config["data"]["data_cut_month"].split("-")
    return date(int(year_str), int(month_str), 1)


def merge_moments(
    acc: tuple[int, float, float, float],
    n_b: int,
    mean_b: float,
    m2_b: float,
    m3_b: float,
) -> tuple[int, float, float, float]:
    # Combine central moments (count, mean, M2, M3) from two disjoint batches using Pebay formulas
    # Update total count, mean, second central sum, and third central sum without raw power overflow
    if n_b == 0:
        return acc
    n_a, mean_a, m2_a, m3_a = acc
    if n_a == 0:
        return (n_b, mean_b, m2_b, m3_b)
    n = n_a + n_b
    delta = mean_b - mean_a
    delta2 = delta * delta
    delta3 = delta2 * delta
    mean = mean_a + delta * (n_b / n)
    m2 = m2_a + m2_b + delta2 * (n_a * n_b / n)
    m3 = (
        m3_a
        + m3_b
        + delta3 * (n_a * n_b * (n_a - n_b) / (n * n))
        + 3.0 * delta * (n_a * m2_b - n_b * m2_a) / n
    )
    return (n, mean, m2, m3)


def compute_sample_skewness(n: int, m2: float, m3: float) -> float | None:
    # Compute sample skewness from merged central moments matching DuckDB SKEWNESS
    # Guard against fewer than three values or zero variance by returning None
    if n <= 2 or m2 <= 0.0:
        return None
    s = math.sqrt(m2 / (n - 1))
    return (n / ((n - 1) * (n - 2))) * (m3 / (s**3))


def format_numeric_label(value: float) -> str:
    # Format a numeric spike value concisely for table strings and chart annotations
    # Render integers without decimals and keep non-integer decimal precision compact
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    return f"{value:,.3f}".rstrip("0").rstrip(".")


def quantiles_from_value_counts(val_counts: dict[float, int]) -> dict[str, float]:
    # Compute exact Type-7 linear-interpolated percentiles from discrete value counts
    # Sort distinct values once and locate flanking ranks in the cumulative count array
    non_null = sum(val_counts.values())
    if non_null == 0:
        return {label: math.nan for label in PERCENTILE_LABELS}

    items = sorted(val_counts.items(), key=lambda pair: pair[0])
    vals = np.array([val for val, _ in items], dtype=float)
    cnts = np.array([cnt for _, cnt in items], dtype=np.int64)
    cum = np.cumsum(cnts)

    pct_values: dict[str, float] = {}
    for prob, label in zip(TARGET_PERCENTILES, PERCENTILE_LABELS):
        h = prob * (non_null - 1)
        lo_idx = int(math.floor(h))
        frac = h - lo_idx
        hi_idx = min(lo_idx + 1, non_null - 1)
        v_lo = vals[int(np.searchsorted(cum, lo_idx, side="right"))]
        v_hi = vals[int(np.searchsorted(cum, hi_idx, side="right"))]
        pct_values[label] = float((1.0 - frac) * v_lo + frac * v_hi)
    return pct_values


def quantiles_from_histogram_bins(
    bin_counts: dict[tuple[int, int], int], bin_width: float
) -> dict[str, float]:
    # Compute percentiles from merged fine-width histogram bins with an exact point mass at zero
    # Keep exact zeros unsmoothed while linearly interpolating within non-zero fixed-width bins
    non_null = sum(bin_counts.values())
    if non_null == 0:
        return {label: math.nan for label in PERCENTILE_LABELS}

    ordered_bins = sorted(bin_counts.items(), key=lambda pair: pair[0])
    pct_values: dict[str, float] = {}
    for prob, label in zip(TARGET_PERCENTILES, PERCENTILE_LABELS):
        target = prob * non_null
        cum = 0
        chosen = math.nan
        for (bin_idx, is_nonzero_in_bin), cnt in ordered_bins:
            if cum + cnt > target or cum + cnt == non_null:
                if is_nonzero_in_bin == 0:
                    chosen = 0.0
                else:
                    frac = (target - cum) / cnt if cnt > 0 else 0.0
                    chosen = float(bin_idx * bin_width + frac * bin_width)
                break
            cum += cnt
        pct_values[label] = chosen
    return pct_values


def exact_profile_from_counts(
    field: str, total_rows: int, val_counts: dict[float, int]
) -> dict:
    # Derive exact quantiles, moments, tail shares, and top-5 spike flags from merged value counts
    # Sort distinct observed values once, compute cumulative counts, and evaluate neighbour ratios
    non_null = sum(val_counts.values())
    blanks = total_rows - non_null
    blank_share = blanks / total_rows if total_rows > 0 else 0.0

    items = sorted(val_counts.items(), key=lambda pair: pair[0])
    vals = np.array([val for val, _ in items], dtype=float)
    cnts = np.array([cnt for _, cnt in items], dtype=np.int64)
    pct_values = quantiles_from_value_counts(val_counts)

    # Compute exact mean and sample skewness directly from weighted deviations
    # Multiply each distinct value deviation by its exact count to prevent loss of precision
    mean_val = float(np.sum(vals * cnts) / non_null)
    diffs = vals - mean_val
    m2 = float(np.sum(cnts * (diffs**2)))
    m3 = float(np.sum(cnts * (diffs**3)))
    skew_val = compute_sample_skewness(non_null, m2, m3)

    bottom_cnt = int(np.sum(cnts[vals <= pct_values["p1"]]))
    top_cnt = int(np.sum(cnts[vals >= pct_values["p99"]]))
    bottom_share = bottom_cnt / non_null
    top_share = top_cnt / non_null

    # Rank the 5 most frequent values and flag spikes exceeding 3x the two-neighbour average
    # Missing neighbours at distribution boundaries contribute 0.0 to the two-neighbour average
    ranked = sorted(
        [(idx, float(vals[idx]), int(cnts[idx])) for idx in range(len(vals))],
        key=lambda item: (-item[2], item[1]),
    )[:5]

    top_slots = []
    spike_labels = []
    spike_count = 0
    for idx, val, cnt in ranked:
        share = cnt / non_null
        left_cnt = int(cnts[idx - 1]) if idx > 0 else 0
        right_cnt = int(cnts[idx + 1]) if idx + 1 < len(vals) else 0
        avg_neighbour = (left_cnt + right_cnt) / 2.0
        is_spike = len(vals) > 1 and (avg_neighbour == 0.0 or cnt > 3.0 * avg_neighbour)
        if is_spike:
            spike_count += 1
            spike_labels.append(format_numeric_label(val))
        top_slots.append((val, share, is_spike))

    while len(top_slots) < 5:
        top_slots.append((None, None, None))

    return {
        "table_name": "loans",
        "field": field,
        "quantile_method": "exact",
        "rows": total_rows,
        "non_null_count": non_null,
        "blanks": blanks,
        "blank_share": blank_share,
        "mean": mean_val,
        "skew": skew_val,
        **pct_values,
        "bottom_1pct_share": bottom_share,
        "top_1pct_share": top_share,
        "top_slots": top_slots,
        "spike_count": spike_count,
        "spike_values": "; ".join(spike_labels),
    }


def validate_table_integrity(con) -> dict:
    # Check whole-table partition coverage, non-null keys, and duplicate keys before any date filter
    # Verify blank quarters, orphan quarters, null keys, and cross- and within-quarter duplicates
    loans_row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE loan_id IS NULL),
            COUNT(*) FILTER (WHERE NULLIF(TRIM(acquisition_quarter), '') IS NULL),
            COUNT(loan_id) - COUNT(DISTINCT loan_id)
        FROM loans
        """
    ).fetchone()
    quarters = [
        row[0]
        for row in con.execute(
            """
            SELECT DISTINCT acquisition_quarter
            FROM loans
            WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
            ORDER BY acquisition_quarter
            """
        ).fetchall()
    ]
    lm_row = con.execute(
        """
        WITH loan_quarters AS (
            SELECT DISTINCT acquisition_quarter
            FROM loans
            WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
        )
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE NULLIF(TRIM(m.acquisition_quarter), '') IS NULL),
            COUNT(*) FILTER (
                WHERE NULLIF(TRIM(m.acquisition_quarter), '') IS NOT NULL
                  AND lq.acquisition_quarter IS NULL
            ),
            COUNT(*) FILTER (WHERE m.loan_id IS NULL),
            COUNT(*) FILTER (WHERE m.reporting_period IS NULL)
        FROM loan_months m
        LEFT JOIN loan_quarters lq
          ON m.acquisition_quarter = lq.acquisition_quarter
        """
    ).fetchone()

    # Per quarter: duplicate (loan_id, month) keys, and monthly rows whose loan is not a loans row of
    # that same quarter. With unique loans.loan_id this also catches a loan split across quarters,
    # without a whole-table GROUP BY loan_id over billions of monthly rows.
    within_q_dups = 0
    wrong_q_rows = 0
    for quarter in quarters:
        dup_cnt, wrong_cnt = con.execute(
            """
            SELECT
                (SELECT COALESCE(SUM(cnt - 1), 0)
                 FROM (
                     SELECT loan_id, reporting_period, COUNT(*) AS cnt
                     FROM loan_months
                     WHERE acquisition_quarter = $q
                       AND loan_id IS NOT NULL
                       AND reporting_period IS NOT NULL
                     GROUP BY loan_id, reporting_period
                     HAVING COUNT(*) > 1
                 )),
                (SELECT COUNT(*)
                 FROM loan_months
                 WHERE acquisition_quarter = $q
                   AND loan_id IS NOT NULL
                   AND loan_id NOT IN (
                       SELECT loan_id FROM loans
                       WHERE acquisition_quarter = $q AND loan_id IS NOT NULL
                   ))
            """,
            {"q": quarter},
        ).fetchone()
        within_q_dups += int(dup_cnt)
        wrong_q_rows += int(wrong_cnt)

    return {
        "quarters": quarters,
        "loans_total_rows": int(loans_row[0]),
        "loans_null_loan_id": int(loans_row[1]),
        "loans_blank_quarter": int(loans_row[2]),
        "loans_dup_loan_id": int(loans_row[3]),
        "lm_total_rows": int(lm_row[0]),
        "lm_blank_quarter": int(lm_row[1]),
        "lm_orphan_quarter": int(lm_row[2]),
        "lm_null_loan_id": int(lm_row[3]),
        "lm_null_rp": int(lm_row[4]),
        "lm_wrong_quarter_rows": wrong_q_rows,
        "lm_within_q_dups": within_q_dups,
    }


def collect_loans_data(
    con,
) -> tuple[int, Decimal, dict[str, dict[float, int]], dict[str, dict[str, list]], dict[str, dict]]:
    # Two whole-table passes over loans (57.6M rows on full) instead of 23 queries per quarter:
    # one for totals and rule counts, one GROUPING SETS pass for every numeric and categorical field
    num_counts: dict[str, dict[float, int]] = {
        field: defaultdict(int) for field in ORIGINATION_NUMERIC_FIELDS
    }
    cat_counts: dict[str, dict[str, list]] = {
        field: defaultdict(lambda: [0, Decimal("0.00")]) for field in CATEGORICAL_FIELDS
    }
    loan_rules = [r for r in IMPOSSIBLE_RULES if r["table_name"] == "loans"]

    rule_exprs = ", ".join(
        f'COUNT(*) FILTER (WHERE {r["evaluated_cond"]}), '
        f'COUNT(*) FILTER (WHERE {r["violation_cond"]}), '
        f'MIN({r["value_expr"]}) FILTER (WHERE {r["violation_cond"]}), '
        f'MAX({r["value_expr"]}) FILTER (WHERE {r["violation_cond"]})'
        for r in loan_rules
    )
    header = con.execute(
        f"SELECT COUNT(*), COALESCE(SUM(orig_upb), 0), {rule_exprs} FROM loans"
    ).fetchone()
    total_loans = int(header[0])
    total_orig_upb = Decimal(str(header[1]))
    rule_acc = {}
    for idx, rule in enumerate(loan_rules):
        eval_cnt, viol_cnt, v_min, v_max = header[2 + idx * 4 : 2 + idx * 4 + 4]
        rule_acc[rule["rule_name"]] = {
            "rule": rule,
            "rows_evaluated": int(eval_cnt),
            "violation_count": int(viol_cnt),
            "min_val": float(v_min) if v_min is not None else None,
            "max_val": float(v_max) if v_max is not None else None,
        }

    # GROUPING(field) = 0 marks the grouping set a row belongs to; a NULL value with GROUPING = 0 is a
    # real blank. num_units is both numeric and categorical, so it is grouped once.
    fields = list(dict.fromkeys(ORIGINATION_NUMERIC_FIELDS + CATEGORICAL_FIELDS))
    select_cols = ", ".join(
        f'"{f}", CAST("{f}" AS VARCHAR), GROUPING("{f}")' for f in fields
    )
    sets = ", ".join(f'("{f}")' for f in fields)
    rows = con.execute(
        f"""
        SELECT {select_cols}, COUNT(*), COALESCE(SUM(orig_upb), 0)
        FROM loans
        GROUP BY GROUPING SETS ({sets})
        """
    ).fetchall()
    for row in rows:
        cnt_int = int(row[-2])
        upb_dec = Decimal(str(row[-1]))
        for i, field in enumerate(fields):
            val, val_str, grouped_out = row[i * 3 : i * 3 + 3]
            if grouped_out:
                continue
            if field in ORIGINATION_NUMERIC_FIELDS and val is not None:
                num_counts[field][float(val)] += cnt_int
            if field in CATEGORICAL_FIELDS:
                cat_key = "(missing)" if val is None else val_str
                cat_counts[field][cat_key][0] += cnt_int
                cat_counts[field][cat_key][1] += upb_dec
            break

    return total_loans, total_orig_upb, num_counts, cat_counts, rule_acc


def collect_monthly_data(
    con, quarters: list[str], cutoff_date: date, sample: bool
) -> tuple[int, int, list[dict], dict[str, dict]]:
    # Profile monthly numeric fields and current_upb < 0 violations one quarter at a time up to cutoff
    # Merge exact counts for discrete integer fields and fine-bin histograms for continuous fields on full
    cut_cond = "DATE_TRUNC('month', reporting_period) <= ?"

    col_exprs = ", ".join(
        f'COUNT("{c}") FILTER (WHERE {cut_cond}), '
        f'AVG("{c}") FILTER (WHERE {cut_cond}), '
        f'VAR_POP("{c}") FILTER (WHERE {cut_cond}), '
        f'SKEWNESS("{c}") FILTER (WHERE {cut_cond})'
        for c in MONTHLY_NUMERIC_FIELDS
    )

    monthly_rule = [r for r in IMPOSSIBLE_RULES if r["table_name"] == "loan_months"][0]
    pass1_query = f"""
        SELECT
            COUNT(*) FILTER (WHERE DATE_TRUNC('month', reporting_period) > ?) AS after_cut,
            COUNT(*) FILTER (WHERE {cut_cond}) AS q_rows,
            COUNT(*) FILTER (WHERE {cut_cond} AND {monthly_rule["evaluated_cond"]}) AS rule_eval,
            COUNT(*) FILTER (WHERE {cut_cond} AND {monthly_rule["violation_cond"]}) AS rule_viol,
            MIN({monthly_rule["value_expr"]}) FILTER (WHERE {cut_cond} AND {monthly_rule["violation_cond"]}) AS rule_min,
            MAX({monthly_rule["value_expr"]}) FILTER (WHERE {cut_cond} AND {monthly_rule["violation_cond"]}) AS rule_max,
            {col_exprs}
        FROM loan_months
        WHERE acquisition_quarter = ?
    """
    num_cut_params = 1 + 5 + 4 * len(MONTHLY_NUMERIC_FIELDS)

    moments_acc = {field: (0, 0.0, 0.0, 0.0) for field in MONTHLY_NUMERIC_FIELDS}
    discrete_counts: dict[str, dict[float, int]] = {
        field: defaultdict(int) for field in MONTHLY_DISCRETE_FIELDS
    }
    rate_counts: dict[float, int] = defaultdict(int)
    upb_bins: dict[tuple[int, int], int] = defaultdict(int)

    rule_acc = {
        monthly_rule["rule_name"]: {
            "rule": monthly_rule,
            "rows_evaluated": 0,
            "violation_count": 0,
            "min_val": None,
            "max_val": None,
        }
    }

    total_rows = 0
    total_after_cut = 0

    for quarter in quarters:
        params = [cutoff_date] * num_cut_params + [quarter]
        row = con.execute(pass1_query, params).fetchone()
        total_after_cut += int(row[0])
        total_rows += int(row[1])

        m_rule = rule_acc[monthly_rule["rule_name"]]
        m_rule["rows_evaluated"] += int(row[2])
        m_rule["violation_count"] += int(row[3])
        if row[4] is not None:
            fmin = float(row[4])
            if m_rule["min_val"] is None or fmin < m_rule["min_val"]:
                m_rule["min_val"] = fmin
        if row[5] is not None:
            fmax = float(row[5])
            if m_rule["max_val"] is None or fmax > m_rule["max_val"]:
                m_rule["max_val"] = fmax

        offset = 6
        for idx, field in enumerate(MONTHLY_NUMERIC_FIELDS):
            n_q, mean_q, var_q, skew_q = row[offset + idx * 4 : offset + idx * 4 + 4]
            n_int = int(n_q)
            if n_int > 0 and mean_q is not None:
                m2_q = float(var_q) * n_int if var_q is not None else 0.0
                if (
                    n_int > 2
                    and skew_q is not None
                    and math.isfinite(float(skew_q))
                    and m2_q > 0.0
                ):
                    s_q = math.sqrt(m2_q / (n_int - 1))
                    m3_q = float(skew_q) * ((n_int - 1) * (n_int - 2) / n_int) * (s_q**3)
                else:
                    m3_q = 0.0
                moments_acc[field] = merge_moments(
                    moments_acc[field], n_int, float(mean_q), m2_q, m3_q
                )

        # One GROUPING SETS pass per quarter gives exact counts for the discrete fields and, on full,
        # the 0.001% rate and $100 balance histograms (exact zero bin kept apart), instead of 5 scans
        group_cols = [f'"{f}"' for f in MONTHLY_DISCRETE_FIELDS]
        if not sample:
            group_cols += [
                "CAST(ROUND(current_rate, 3) AS DOUBLE)",
                "CAST(FLOOR(current_upb / $bin) AS BIGINT)",
                "CASE WHEN current_upb = 0 THEN 0 ELSE 1 END",
            ]
        aliased = [f"{expr} AS g{i}" for i, expr in enumerate(group_cols)]
        grouping = [f"GROUPING(g{i})" for i in range(len(group_cols))]
        sets = [f"(g{i})" for i in range(len(MONTHLY_DISCRETE_FIELDS))]
        if not sample:
            n_d = len(MONTHLY_DISCRETE_FIELDS)
            sets += [f"(g{n_d})", f"(g{n_d + 1}, g{n_d + 2})"]
        q_params = {"q": quarter, "cut": cutoff_date}
        if not sample:
            q_params["bin"] = CURRENT_UPB_BIN_WIDTH
        q_rows = con.execute(
            f"""
            SELECT {", ".join(aliased)}, {", ".join(grouping)}, COUNT(*)
            FROM loan_months
            WHERE acquisition_quarter = $q
              AND DATE_TRUNC('month', reporting_period) <= $cut
            GROUP BY GROUPING SETS ({", ".join(sets)})
            """,
            q_params,
        ).fetchall()
        n_g = len(group_cols)
        for row in q_rows:
            vals, flags, cnt = row[:n_g], row[n_g : 2 * n_g], int(row[-1])
            set_idx = flags.index(0)
            if set_idx < len(MONTHLY_DISCRETE_FIELDS):
                if vals[set_idx] is not None:
                    discrete_counts[MONTHLY_DISCRETE_FIELDS[set_idx]][float(vals[set_idx])] += cnt
            elif set_idx == len(MONTHLY_DISCRETE_FIELDS):
                if vals[set_idx] is not None:
                    rate_counts[float(vals[set_idx])] += cnt
            elif vals[set_idx] is not None:
                upb_bins[(int(vals[set_idx]), int(vals[set_idx + 1]))] += cnt

    merged_pcts: dict[str, dict[str, float]] = {}
    quantile_methods: dict[str, str] = {}
    for field in MONTHLY_DISCRETE_FIELDS:
        merged_pcts[field] = quantiles_from_value_counts(discrete_counts[field])
        quantile_methods[field] = "exact_counts_merged"

    probs_sql = ", ".join(str(p) for p in TARGET_PERCENTILES)
    if sample:
        for field in MONTHLY_CONTINUOUS_FIELDS:
            q_row = con.execute(
                f"""
                SELECT QUANTILE_CONT(CAST("{field}" AS DOUBLE), [{probs_sql}])
                FROM loan_months
                WHERE {cut_cond}
                """,
                [cutoff_date],
            ).fetchone()[0]
            merged_pcts[field] = {
                label: float(val) for label, val in zip(PERCENTILE_LABELS, q_row)
            }
            quantile_methods[field] = "exact"
    else:
        merged_pcts["current_rate"] = quantiles_from_value_counts(rate_counts)
        quantile_methods["current_rate"] = "merged_histogram_0.001"
        merged_pcts["current_upb"] = quantiles_from_histogram_bins(
            upb_bins, CURRENT_UPB_BIN_WIDTH
        )
        quantile_methods["current_upb"] = "merged_histogram_100"

    # Compute exact tail shares for discrete fields from merged counts and continuous fields via Pass 2
    # Reuse the single cutoff filter condition so post-cutoff months never enter tail shares
    bottom_counts = {field: 0 for field in MONTHLY_NUMERIC_FIELDS}
    top_counts = {field: 0 for field in MONTHLY_NUMERIC_FIELDS}
    for field in MONTHLY_DISCRETE_FIELDS:
        p1_val = merged_pcts[field]["p1"]
        p99_val = merged_pcts[field]["p99"]
        for val, cnt in discrete_counts[field].items():
            if val <= p1_val:
                bottom_counts[field] += cnt
            if val >= p99_val:
                top_counts[field] += cnt

    tail_exprs = ", ".join(
        f'COUNT(*) FILTER (WHERE {cut_cond} AND "{f}" IS NOT NULL AND CAST("{f}" AS DOUBLE) <= ?), '
        f'COUNT(*) FILTER (WHERE {cut_cond} AND "{f}" IS NOT NULL AND CAST("{f}" AS DOUBLE) >= ?)'
        for f in MONTHLY_CONTINUOUS_FIELDS
    )
    pass2_query = f"""
        SELECT {tail_exprs}
        FROM loan_months
        WHERE acquisition_quarter = ?
    """
    for quarter in quarters:
        params = []
        for field in MONTHLY_CONTINUOUS_FIELDS:
            params.extend([cutoff_date, merged_pcts[field]["p1"]])
            params.extend([cutoff_date, merged_pcts[field]["p99"]])
        params.append(quarter)
        row = con.execute(pass2_query, params).fetchone()
        for idx, field in enumerate(MONTHLY_CONTINUOUS_FIELDS):
            bottom_counts[field] += int(row[idx * 2])
            top_counts[field] += int(row[idx * 2 + 1])

    monthly_profiles = []
    for field in MONTHLY_NUMERIC_FIELDS:
        n_total, mean_val, m2, m3 = moments_acc[field]
        blanks = total_rows - n_total
        blank_share = blanks / total_rows if total_rows > 0 else 0.0
        skew_val = compute_sample_skewness(n_total, m2, m3)
        pcts = merged_pcts[field]
        monthly_profiles.append(
            {
                "table_name": "loan_months",
                "field": field,
                "quantile_method": quantile_methods[field],
                "rows": total_rows,
                "non_null_count": n_total,
                "blanks": blanks,
                "blank_share": blank_share,
                "mean": mean_val,
                "skew": skew_val,
                **pcts,
                "bottom_1pct_share": bottom_counts[field] / n_total if n_total > 0 else 0.0,
                "top_1pct_share": top_counts[field] / n_total if n_total > 0 else 0.0,
                "top_slots": [(None, None, None)] * 5,
                "spike_count": None,
                "spike_values": None,
            }
        )

    return total_rows, total_after_cut, monthly_profiles, rule_acc


def build_category_rows(
    total_loans: int,
    total_orig_upb: Decimal,
    cat_counts: dict[str, dict[str, list]],
) -> list[tuple]:
    # Convert accumulated category counts and UPB sums into ordered rows for category_mix
    # Compute loan and balance shares in double precision and sort by descending loan count
    total_upb_float = float(total_orig_upb)
    rows = []
    for field in CATEGORICAL_FIELDS:
        items = sorted(
            cat_counts[field].items(),
            key=lambda pair: (-pair[1][0], pair[0]),
        )
        for cat_val, (cnt, upb_dec) in items:
            loan_share = cnt / total_loans if total_loans > 0 else 0.0
            bal_share = float(upb_dec) / total_upb_float if total_upb_float > 0.0 else 0.0
            rows.append(
                (
                    field,
                    cat_val,
                    cat_val == "(missing)",
                    cnt,
                    loan_share,
                    upb_dec,
                    bal_share,
                )
            )
    return rows


def build_impossible_rows(rule_acc: dict[str, dict]) -> list[tuple]:
    # Format accumulated rule violation counts and bounds in canonical rule order
    # Compute violation_share over rows_evaluated for each of the 8 impossible-value rules
    rows = []
    for rule in IMPOSSIBLE_RULES:
        acc = rule_acc[rule["rule_name"]]
        eval_cnt = acc["rows_evaluated"]
        viol_cnt = acc["violation_count"]
        viol_share = viol_cnt / eval_cnt if eval_cnt > 0 else 0.0
        rows.append(
            (
                rule["rule_name"],
                rule["table_name"],
                rule["field"],
                rule["rule_description"],
                eval_cnt,
                viol_cnt,
                viol_share,
                acc["min_val"],
                acc["max_val"],
            )
        )
    return rows


def write_tables(
    con,
    field_profiles: list[dict],
    category_rows: list[tuple],
    impossible_rows: list[tuple],
) -> None:
    # Create or replace field_profile, category_mix, and impossible_values in the active transaction
    # Insert all validated profiling rows with explicit column schemas so reruns are idempotent
    con.execute(
        """
        CREATE OR REPLACE TABLE field_profile (
            table_name VARCHAR,
            field VARCHAR,
            quantile_method VARCHAR,
            rows BIGINT,
            non_null_count BIGINT,
            blanks BIGINT,
            blank_share DOUBLE,
            mean DOUBLE,
            skew DOUBLE,
            p1 DOUBLE,
            p5 DOUBLE,
            p25 DOUBLE,
            p50 DOUBLE,
            p75 DOUBLE,
            p95 DOUBLE,
            p99 DOUBLE,
            bottom_1pct_share DOUBLE,
            top_1pct_share DOUBLE,
            top1_value DOUBLE,
            top1_share DOUBLE,
            top1_is_spike BOOLEAN,
            top2_value DOUBLE,
            top2_share DOUBLE,
            top2_is_spike BOOLEAN,
            top3_value DOUBLE,
            top3_share DOUBLE,
            top3_is_spike BOOLEAN,
            top4_value DOUBLE,
            top4_share DOUBLE,
            top4_is_spike BOOLEAN,
            top5_value DOUBLE,
            top5_share DOUBLE,
            top5_is_spike BOOLEAN,
            spike_count INTEGER,
            spike_values VARCHAR
        )
        """
    )
    fp_tuples = []
    for prof in field_profiles:
        flat_spikes = []
        for val, share, flag in prof["top_slots"]:
            flat_spikes.extend([val, share, flag])
        fp_tuples.append(
            (
                prof["table_name"],
                prof["field"],
                prof["quantile_method"],
                prof["rows"],
                prof["non_null_count"],
                prof["blanks"],
                prof["blank_share"],
                prof["mean"],
                prof["skew"],
                prof["p1"],
                prof["p5"],
                prof["p25"],
                prof["p50"],
                prof["p75"],
                prof["p95"],
                prof["p99"],
                prof["bottom_1pct_share"],
                prof["top_1pct_share"],
                *flat_spikes,
                prof["spike_count"],
                prof["spike_values"],
            )
        )
    con.executemany(
        "INSERT INTO field_profile VALUES (" + ", ".join(["?"] * 35) + ")",
        fp_tuples,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE category_mix (
            field VARCHAR,
            value VARCHAR,
            is_missing BOOLEAN,
            loans BIGINT,
            loan_share DOUBLE,
            orig_upb DECIMAL(18, 2),
            balance_share DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO category_mix VALUES (?, ?, ?, ?, ?, ?, ?)",
        category_rows,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE impossible_values (
            rule_name VARCHAR,
            table_name VARCHAR,
            field VARCHAR,
            rule_description VARCHAR,
            rows_evaluated BIGINT,
            violation_count BIGINT,
            violation_share DOUBLE,
            min_violating_value DOUBLE,
            max_violating_value DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO impossible_values VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        impossible_rows,
    )


def run_checks(
    con,
    pre_scan: dict,
    quarters: list[str],
    cutoff_date: date,
    sample: bool,
    checks: Checks,
) -> None:
    # Verify integrity, cutoff compliance, coverage, ordering, and independent source recomputation
    # Recompute percentiles, category shares, and impossible-value counts from loans and loan_months
    integrity_issues = (
        pre_scan["loans_null_loan_id"]
        + pre_scan["loans_blank_quarter"]
        + pre_scan["lm_blank_quarter"]
        + pre_scan["lm_orphan_quarter"]
        + pre_scan["lm_null_loan_id"]
        + pre_scan["lm_null_rp"]
        + pre_scan["loans_dup_loan_id"]
        + pre_scan["lm_wrong_quarter_rows"]
        + pre_scan["lm_within_q_dups"]
    )
    checks.add(
        "table_partition_and_keys",
        len(quarters) > 0 and integrity_issues == 0,
        f"quarters={len(quarters)}, loans_null_id={pre_scan['loans_null_loan_id']}, "
        f"blank_q={pre_scan['loans_blank_quarter'] + pre_scan['lm_blank_quarter']}, "
        f"orphan_q={pre_scan['lm_orphan_quarter']}, lm_null_id={pre_scan['lm_null_loan_id']}, "
        f"lm_null_rp={pre_scan['lm_null_rp']}, loans_dup_id={pre_scan['loans_dup_loan_id']}, "
        f"lm_wrong_quarter_rows={pre_scan['lm_wrong_quarter_rows']}, lm_dup_keys={pre_scan['lm_within_q_dups']}",
    )

    cut_cond = "DATE_TRUNC('month', reporting_period) <= ?"
    source_loans_total = int(con.execute("SELECT COUNT(*) FROM loans").fetchone()[0])
    source_loans_upb = Decimal(
        str(con.execute("SELECT COALESCE(SUM(orig_upb), 0) FROM loans").fetchone()[0])
    )
    lm_cut_row = con.execute(
        f"""
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE {cut_cond}),
            COUNT(*) FILTER (WHERE DATE_TRUNC('month', reporting_period) > ?)
        FROM loan_months
        """,
        [cutoff_date, cutoff_date],
    ).fetchone()
    source_lm_total = int(lm_cut_row[0])
    source_lm_le_cut = int(lm_cut_row[1])
    source_lm_after_cut = int(lm_cut_row[2])

    stored_loans_rows = {
        int(r[0])
        for r in con.execute(
            "SELECT DISTINCT rows FROM field_profile WHERE table_name = 'loans'"
        ).fetchall()
    }
    stored_lm_rows = {
        int(r[0])
        for r in con.execute(
            "SELECT DISTINCT rows FROM field_profile WHERE table_name = 'loan_months'"
        ).fetchall()
    }
    checks.add(
        "reporting_period_cutoff",
        stored_loans_rows == {source_loans_total}
        and stored_lm_rows == {source_lm_le_cut}
        and source_lm_le_cut + source_lm_after_cut == source_lm_total,
        f"rows_after_cutoff={source_lm_after_cut:,}, monthly_rows_profiled={source_lm_le_cut:,}",
    )

    expected_fp = {
        ("loans", f) for f in ORIGINATION_NUMERIC_FIELDS
    } | {
        ("loan_months", f) for f in MONTHLY_NUMERIC_FIELDS
    }
    fp_rows = con.execute(
        """
        SELECT
            table_name,
            field,
            quantile_method,
            rows,
            non_null_count,
            blanks,
            mean,
            skew,
            p1,
            p5,
            p25,
            p50,
            p75,
            p95,
            p99,
            bottom_1pct_share,
            top_1pct_share
        FROM field_profile
        """
    ).fetchall()
    actual_fp = {(row[0], row[1]) for row in fp_rows}
    cat_fields_present = {
        row[0]
        for row in con.execute("SELECT DISTINCT field FROM category_mix").fetchall()
    }
    missing_fp = sorted(expected_fp - actual_fp)
    missing_cat = sorted(set(CATEGORICAL_FIELDS) - cat_fields_present)
    checks.add(
        "every_listed_field_profiled",
        len(fp_rows) == len(expected_fp)
        and not missing_fp
        and not missing_cat,
        f"numeric={len(actual_fp)}/{len(expected_fp)}, categorical={len(cat_fields_present)}/{len(CATEGORICAL_FIELDS)}",
    )

    bad_order = []
    for row in fp_rows:
        pcts = list(row[8:15])
        if any(v is None or not math.isfinite(v) for v in pcts):
            bad_order.append(f"{row[0]}.{row[1]}(null)")
        elif not all(pcts[i] <= pcts[i + 1] for i in range(len(pcts) - 1)):
            bad_order.append(f"{row[0]}.{row[1]}")
    checks.add(
        "percentiles_in_order",
        not bad_order,
        f"checked={len(fp_rows)}, out_of_order={len(bad_order)}",
    )

    # Independently recompute field_profile stats and percentiles directly from source rows
    # Use direct QUANTILE_CONT on loans and sample loan_months, and quarter-merged SQL checks on full
    probs_sql = ", ".join(str(p) for p in TARGET_PERCENTILES)
    fp_mismatches: list[str] = []
    max_pct_diff = 0.0

    # Full only: one pass per quarter sums counts, sums, tails and quantile rank bounds for all five
    # monthly fields (was one pass per quarter per field). The rank bound is widened by the histogram
    # bin width, so it bounds each stored quantile's value error by that width ($100 for current_upb,
    # exact for the others).
    full_audit: dict[str, list] = {}
    if not sample:
        stored = {row[1]: [float(x) for x in row[8:15]] for row in fp_rows if row[0] == "loan_months"}
        exprs: list[str] = ["COUNT(*) FILTER (WHERE " + cut_cond + ")"]
        params: list = [cutoff_date]
        for fld in MONTHLY_NUMERIC_FIELDS:
            s_pcts = stored[fld]
            bin_tol = CURRENT_UPB_BIN_WIDTH if fld == "current_upb" else 0.0
            val = f'CAST("{fld}" AS DOUBLE)'
            nn = f'{cut_cond} AND "{fld}" IS NOT NULL'
            exprs += [
                f'COUNT("{fld}") FILTER (WHERE {cut_cond})',
                f"COALESCE(SUM({val}) FILTER (WHERE {cut_cond}), 0.0)",
                f"COUNT(*) FILTER (WHERE {nn} AND {val} <= ?)",
                f"COUNT(*) FILTER (WHERE {nn} AND {val} >= ?)",
            ]
            params += [cutoff_date, cutoff_date, cutoff_date, s_pcts[0], cutoff_date, s_pcts[6]]
            for sp in s_pcts:
                exprs += [
                    f"COUNT(*) FILTER (WHERE {nn} AND {val} < ?)",
                    f"COUNT(*) FILTER (WHERE {nn} AND {val} <= ?)",
                ]
                params += [cutoff_date, sp - bin_tol, cutoff_date, sp + bin_tol]
        audit_sql = f"SELECT {', '.join(exprs)} FROM loan_months WHERE acquisition_quarter = ?"
        n_p = len(TARGET_PERCENTILES)
        per_field = 4 + 2 * n_p
        for fld in MONTHLY_NUMERIC_FIELDS:
            full_audit[fld] = [0, 0, 0.0, 0, 0, [0] * n_p, [0] * n_p]
        for quarter in quarters:
            res = con.execute(audit_sql, params + [quarter]).fetchone()
            for f_i, fld in enumerate(MONTHLY_NUMERIC_FIELDS):
                acc = full_audit[fld]
                base = 1 + f_i * per_field
                acc[0] += int(res[0])
                acc[1] += int(res[base])
                acc[2] += float(res[base + 1])
                acc[3] += int(res[base + 2])
                acc[4] += int(res[base + 3])
                for p_i in range(n_p):
                    acc[5][p_i] += int(res[base + 4 + p_i * 2])
                    acc[6][p_i] += int(res[base + 5 + p_i * 2])

    for row in fp_rows:
        (
            tbl,
            fld,
            q_method,
            s_rows,
            s_nn,
            s_blanks,
            s_mean,
            s_skew,
            *s_rest,
        ) = row
        s_pcts = [float(x) for x in s_rest[:7]]
        s_bot_share = float(s_rest[7])
        s_top_share = float(s_rest[8])

        if tbl == "loans" or sample:
            where_clause = "" if tbl == "loans" else f"WHERE {cut_cond}"
            params_base = [] if tbl == "loans" else [cutoff_date]
            src_row = con.execute(
                f"""
                SELECT
                    COUNT(*),
                    COUNT("{fld}"),
                    AVG(CAST("{fld}" AS DOUBLE)),
                    SKEWNESS(CAST("{fld}" AS DOUBLE)),
                    QUANTILE_CONT(CAST("{fld}" AS DOUBLE), [{probs_sql}]),
                    COUNT(*) FILTER (WHERE "{fld}" IS NOT NULL AND CAST("{fld}" AS DOUBLE) <= ?),
                    COUNT(*) FILTER (WHERE "{fld}" IS NOT NULL AND CAST("{fld}" AS DOUBLE) >= ?)
                FROM "{tbl}"
                {where_clause}
                """,
                [s_pcts[0], s_pcts[6]] + params_base,
            ).fetchone()
            r_rows = int(src_row[0])
            r_nn = int(src_row[1])
            r_blanks = r_rows - r_nn
            r_mean = float(src_row[2]) if src_row[2] is not None else math.nan
            r_skew = float(src_row[3]) if src_row[3] is not None else None
            r_pcts = [float(x) for x in src_row[4]]
            r_bot = int(src_row[5]) / r_nn if r_nn > 0 else 0.0
            r_top = int(src_row[6]) / r_nn if r_nn > 0 else 0.0

            if int(s_rows) != r_rows or int(s_nn) != r_nn or int(s_blanks) != r_blanks:
                fp_mismatches.append(f"{tbl}.{fld}(counts)")
                continue
            if abs(float(s_mean) - r_mean) > CHECK_TOLERANCE:
                fp_mismatches.append(f"{tbl}.{fld}(mean)")
            if r_skew is not None and (
                s_skew is None or abs(float(s_skew) - r_skew) > 1e-5
            ):
                fp_mismatches.append(f"{tbl}.{fld}(skew)")
            for p_lbl, sp, rp in zip(PERCENTILE_LABELS, s_pcts, r_pcts):
                diff = abs(sp - rp)
                max_pct_diff = max(max_pct_diff, diff)
                if diff > CHECK_TOLERANCE:
                    fp_mismatches.append(f"{tbl}.{fld}({p_lbl})")
            if (
                abs(s_bot_share - r_bot) > CHECK_TOLERANCE
                or abs(s_top_share - r_top) > CHECK_TOLERANCE
            ):
                fp_mismatches.append(f"{tbl}.{fld}(tails)")
        else:
            # On full loan_months, sums come from one per-quarter audit pass over all monthly fields
            r_rows, r_nn, r_sum, r_bot_cnt, r_top_cnt, lt_cnts, le_cnts = full_audit[fld]

            r_mean = r_sum / r_nn if r_nn > 0 else math.nan
            r_bot = r_bot_cnt / r_nn if r_nn > 0 else 0.0
            r_top = r_top_cnt / r_nn if r_nn > 0 else 0.0
            if int(s_rows) != r_rows or int(s_nn) != r_nn or int(s_blanks) != (r_rows - r_nn):
                fp_mismatches.append(f"{tbl}.{fld}(counts)")
                continue
            if abs(float(s_mean) - r_mean) > 1e-5:
                fp_mismatches.append(f"{tbl}.{fld}(mean)")
            if abs(s_bot_share - r_bot) > CHECK_TOLERANCE or abs(s_top_share - r_top) > CHECK_TOLERANCE:
                fp_mismatches.append(f"{tbl}.{fld}(tails)")
            for p_lbl, prob, lt_c, le_c in zip(
                PERCENTILE_LABELS, TARGET_PERCENTILES, lt_cnts, le_cnts
            ):
                frac_lt = lt_c / r_nn if r_nn > 0 else 0.0
                frac_le = le_c / r_nn if r_nn > 0 else 0.0
                step_tol = (1.0 / r_nn if r_nn > 0 else 0.0) + 1e-12
                if frac_lt > prob + step_tol or frac_le < prob - step_tol:
                    fp_mismatches.append(f"{tbl}.{fld}({p_lbl})")

    checks.add(
        "field_profile_recomputed",
        not fp_mismatches,
        f"fields={len(fp_rows)}, mismatches={len(fp_mismatches)}, max_pct_diff={max_pct_diff:.2e}"
        + ("" if sample else ", monthly quantiles: rank-bound check within bin width")
        + (f" [{', '.join(fp_mismatches[:5])}]" if fp_mismatches else ""),
    )

    # Independently recompute every category_mix row from loans and verify per-field share sums
    # Compare stored counts, UPB sums, loan shares, and balance shares per (field, value)
    stored_cat_rows = con.execute(
        """
        SELECT field, value, is_missing, loans, loan_share, orig_upb, balance_share
        FROM category_mix
        """
    ).fetchall()
    stored_cat_map = {
        (row[0], row[1]): (
            bool(row[2]),
            int(row[3]),
            float(row[4]),
            Decimal(str(row[5])),
            float(row[6]),
        )
        for row in stored_cat_rows
    }
    expected_cat_map: dict[tuple[str, str], tuple[bool, int, float, Decimal, float]] = {}
    total_upb_float = float(source_loans_upb)
    for field in CATEGORICAL_FIELDS:
        src_cats = con.execute(
            f"""
            SELECT
                COALESCE(CAST("{field}" AS VARCHAR), '(missing)') AS cat_val,
                COUNT(*),
                COALESCE(SUM(orig_upb), 0)
            FROM loans
            GROUP BY cat_val
            """
        ).fetchall()
        for cat_val, cnt, upb in src_cats:
            cnt_int = int(cnt)
            upb_dec = Decimal(str(upb))
            ls = cnt_int / source_loans_total if source_loans_total > 0 else 0.0
            bs = float(upb_dec) / total_upb_float if total_upb_float > 0.0 else 0.0
            expected_cat_map[(field, cat_val)] = (
                cat_val == "(missing)",
                cnt_int,
                ls,
                upb_dec,
                bs,
            )

    cat_mismatches = 0
    if set(stored_cat_map.keys()) != set(expected_cat_map.keys()):
        cat_mismatches += abs(len(stored_cat_map) - len(expected_cat_map)) + 1
    else:
        for key, exp in expected_cat_map.items():
            sto = stored_cat_map[key]
            if (
                sto[0] != exp[0]
                or sto[1] != exp[1]
                or sto[3] != exp[3]
                or abs(sto[2] - exp[2]) > 1e-12
                or abs(sto[4] - exp[4]) > 1e-12
            ):
                cat_mismatches += 1

    cat_sums = con.execute(
        """
        SELECT
            field,
            SUM(loans) AS sum_loans,
            SUM(loan_share) AS sum_loan_share,
            SUM(orig_upb) AS sum_upb,
            SUM(balance_share) AS sum_balance_share
        FROM category_mix
        GROUP BY field
        ORDER BY field
        """
    ).fetchall()
    max_loan_dev = 0.0
    max_bal_dev = 0.0
    bad_totals = 0
    for field, sum_loans, sum_ls, sum_upb, sum_bs in cat_sums:
        l_dev = abs(float(sum_ls) - 1.0)
        b_dev = abs(float(sum_bs) - 1.0)
        max_loan_dev = max(max_loan_dev, l_dev)
        max_bal_dev = max(max_bal_dev, b_dev)
        if (
            int(sum_loans) != source_loans_total
            or Decimal(str(sum_upb)) != source_loans_upb
            or l_dev > SHARE_TOLERANCE
            or b_dev > SHARE_TOLERANCE
        ):
            bad_totals += 1
    checks.add(
        "category_shares_sum_to_one",
        len(cat_sums) == len(CATEGORICAL_FIELDS) and bad_totals == 0 and cat_mismatches == 0,
        f"fields={len(cat_sums)}, row_mismatches={cat_mismatches}, "
        f"max_loan_share_dev={max_loan_dev:.2e}, max_balance_share_dev={max_bal_dev:.2e}, tol={SHARE_TOLERANCE:.0e}",
    )

    # Independently recompute all 8 impossible-value rule counts and bounds from source tables
    # Fail if any stored count, share, or violating bound differs from source rows
    imp_rows = con.execute(
        """
        SELECT
            rule_name,
            table_name,
            field,
            rows_evaluated,
            violation_count,
            violation_share,
            min_violating_value,
            max_violating_value
        FROM impossible_values
        """
    ).fetchall()
    imp_map = {r[0]: r for r in imp_rows}
    imp_mismatches: list[str] = []

    for rule in IMPOSSIBLE_RULES:
        r_name = rule["rule_name"]
        if r_name not in imp_map:
            imp_mismatches.append(f"{r_name}(missing)")
            continue
        _, tbl, fld, s_eval, s_viol, s_share, s_min, s_max = imp_map[r_name]
        if tbl == "loans":
            rec = con.execute(
                f"""
                SELECT
                    COUNT(*) FILTER (WHERE {rule["evaluated_cond"]}),
                    COUNT(*) FILTER (WHERE {rule["violation_cond"]}),
                    MIN({rule["value_expr"]}) FILTER (WHERE {rule["violation_cond"]}),
                    MAX({rule["value_expr"]}) FILTER (WHERE {rule["violation_cond"]})
                FROM loans
                """
            ).fetchone()
            r_eval, r_viol = int(rec[0]), int(rec[1])
            r_min = float(rec[2]) if rec[2] is not None else None
            r_max = float(rec[3]) if rec[3] is not None else None
        else:
            # One whole-table pass (the build sums per quarter, so this is a different path)
            rec = con.execute(
                f"""
                SELECT
                    COUNT(*) FILTER (WHERE {cut_cond} AND {rule["evaluated_cond"]}),
                    COUNT(*) FILTER (WHERE {cut_cond} AND {rule["violation_cond"]}),
                    MIN({rule["value_expr"]}) FILTER (WHERE {cut_cond} AND {rule["violation_cond"]}),
                    MAX({rule["value_expr"]}) FILTER (WHERE {cut_cond} AND {rule["violation_cond"]})
                FROM loan_months
                """,
                [cutoff_date] * 4,
            ).fetchone()
            r_eval, r_viol = int(rec[0]), int(rec[1])
            r_min = float(rec[2]) if rec[2] is not None else None
            r_max = float(rec[3]) if rec[3] is not None else None

        r_share = r_viol / r_eval if r_eval > 0 else 0.0
        min_match = (s_min is None and r_min is None) or (
            s_min is not None and r_min is not None and abs(float(s_min) - r_min) <= 1e-9
        )
        max_match = (s_max is None and r_max is None) or (
            s_max is not None and r_max is not None and abs(float(s_max) - r_max) <= 1e-9
        )
        if (
            int(s_eval) != r_eval
            or int(s_viol) != r_viol
            or abs(float(s_share) - r_share) > 1e-12
            or not min_match
            or not max_match
        ):
            imp_mismatches.append(r_name)

    total_violations = sum(int(r[4]) for r in imp_rows)
    checks.add(
        "impossible_values_recorded",
        len(imp_rows) == len(IMPOSSIBLE_RULES) and not imp_mismatches,
        f"rules={len(imp_rows)}/{len(IMPOSSIBLE_RULES)}, total_violations={total_violations:,}, "
        f"mismatches={len(imp_mismatches)}",
    )

    # Emit one WARN line for every impossible-value rule with non-zero violations
    # Keep values untouched in source tables as required for early review
    for rule_name, tbl, fld, eval_cnt, viol_cnt, viol_share, _, _ in imp_rows:
        if viol_cnt > 0:
            checks.warn(
                f"impossible_{rule_name}",
                f"table={tbl}, field={fld}, count={viol_cnt:,} ({viol_share * 100:.4f}% of {eval_cnt:,})",
            )

    checks.finish()


def export_csv(con, query: str, output_path: Path) -> Path:
    # Execute a read query against committed tables and write results to CSV
    # Stream header names from cursor description followed by all fetched rows
    cursor = con.execute(query)
    headers = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return output_path


def aggregate_histogram_bars(
    field: str, val_counts: dict[float, int], prof: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, set[int], str]:
    # Bin exact field value counts into readable bars and locate highlighted spike bin indices
    # Choose discrete bars for low-cardinality fields and tight domain bins for continuous fields
    non_null = prof["non_null_count"]
    p1, p99 = prof["p1"], prof["p99"]
    spike_vals = [
        val
        for val, _, is_spike in prof["top_slots"]
        if val is not None and is_spike
    ]

    if field in ("num_borrowers", "num_units", "mi_pct"):
        items = sorted(val_counts.items())
        centers = np.array([v for v, _ in items], dtype=float)
        shares = np.array([c * 100.0 / non_null for _, c in items], dtype=float)
        width = 0.55 if field in ("num_borrowers", "num_units") else 1.8
        widths = np.full_like(centers, width)
        spike_idx = {
            i for i, c in enumerate(centers) if any(abs(c - sv) < 1e-6 for sv in spike_vals)
        }
        return centers, shares, widths, 0.0, spike_idx, ""

    if field in ("orig_ltv", "orig_cltv", "dti"):
        max_x = 120 if field == "orig_cltv" else (105 if field == "orig_ltv" else 70)
        lo_x = max(0, int(math.floor(p1)) - 2) if field != "dti" else 0
        xs = np.arange(lo_x, max_x + 1, dtype=float)
        shares = np.array(
            [val_counts.get(float(x), 0) * 100.0 / non_null for x in xs], dtype=float
        )
        widths = np.full_like(xs, 0.85)
        spike_idx = {
            i for i, x in enumerate(xs) if any(abs(x - sv) < 1e-6 for sv in spike_vals)
        }
        return xs, shares, widths, 0.0, spike_idx, ""

    if field == "loan_term":
        bins: dict[float, int] = defaultdict(int)
        for v, c in val_counts.items():
            b = round(v / 12.0) * 12.0
            bins[b] += c
        centers = np.array(sorted(bins.keys()), dtype=float)
        shares = np.array([bins[b] * 100.0 / non_null for b in centers], dtype=float)
        widths = np.full_like(centers, 9.0)
        spike_idx = {
            i for i, c in enumerate(centers) if any(abs(c - sv) < 6.0 for sv in spike_vals)
        }
        return centers, shares, widths, 0.0, spike_idx, ""

    if field in ("credit_score", "co_borrower_credit_score"):
        lo_x = max(300.0, math.floor(p1 / 20.0) * 20.0 - 40.0)
        hi_x = 850.0
        step = 5.0
        edges = np.arange(lo_x, hi_x + step, step)
        centers = edges[:-1] + step / 2.0
        counts_arr = np.zeros(len(centers), dtype=np.int64)
        tail_left = 0
        for v, c in val_counts.items():
            if v < lo_x:
                tail_left += c
            else:
                idx = min(int((v - lo_x) // step), len(centers) - 1)
                counts_arr[idx] += c
        shares = counts_arr * 100.0 / non_null
        widths = np.full_like(centers, step * 0.88)
        tail_note = f"<{int(lo_x)}: {tail_left * 100.0 / non_null:.2f}%" if tail_left > 0 else ""
        return centers, shares, widths, 0.0, set(), tail_note

    if field == "note_rate":
        lo_x = math.floor(p1 * 4.0) / 4.0 - 0.25
        hi_x = math.ceil(p99 * 4.0) / 4.0 + 0.25
        step = 0.125
        centers = np.arange(lo_x, hi_x + step * 0.5, step)
        counts_arr = np.zeros(len(centers), dtype=np.int64)
        for v, c in val_counts.items():
            idx = int(round((v - lo_x) / step))
            if 0 <= idx < len(centers):
                counts_arr[idx] += c
        shares = counts_arr * 100.0 / non_null
        widths = np.full_like(centers, step * 0.82)
        spike_idx = {
            i for i, c in enumerate(centers) if any(abs(c - sv) < 1e-4 for sv in spike_vals)
        }
        return centers, shares, widths, 0.0, spike_idx, ""

    # Bin orig_upb in $10k buckets in thousands up to p99 + cushion so round limits stand out
    # Group amounts beyond the upper display bound into a compact right-tail caption
    step_k = 10.0
    max_k = math.ceil(p99 / 10000.0 / 5.0) * 50.0 + 20.0
    edges = np.arange(0.0, max_k + step_k, step_k)
    centers = edges[:-1] + step_k / 2.0
    counts_arr = np.zeros(len(centers), dtype=np.int64)
    tail_right = 0
    for v, c in val_counts.items():
        vk = v / 1000.0
        if vk >= max_k:
            tail_right += c
        else:
            idx = max(0, min(int(vk // step_k), len(centers) - 1))
            counts_arr[idx] += c
    shares = counts_arr * 100.0 / non_null
    widths = np.full_like(centers, step_k * 0.85)
    spike_idx = {
        i
        for i, c in enumerate(centers)
        if any(abs(c - (sv / 1000.0)) <= step_k * 0.55 for sv in spike_vals)
    }
    tail_note = f">=${int(max_k)}k: {tail_right * 100.0 / non_null:.1f}%" if tail_right > 0 else ""
    return centers, shares, widths, 1000.0, spike_idx, tail_note


def plot_origination_histograms(
    sample: bool,
    total_loans: int,
    num_counts: dict[str, dict[float, int]],
    orig_profiles: list[dict],
    output_path: Path,
) -> Path:
    # Render a 4x3 small-multiples figure of all 11 origination numeric distributions with spikes labelled
    # Highlight flagged spike bars in orange, draw median lines, and reserve panel 12 for the chart key
    profile_map = {p["field"]: p for p in orig_profiles}
    nice_titles = {
        "credit_score": "Borrower Credit Score",
        "co_borrower_credit_score": "Co-Borrower Credit Score",
        "orig_ltv": "Original LTV (%)",
        "orig_cltv": "Original CLTV (%)",
        "dti": "Debt-to-Income (%)",
        "note_rate": "Note Rate (%)",
        "orig_upb": "Original UPB ($k)",
        "loan_term": "Loan Term (months)",
        "mi_pct": "MI Coverage (%)",
        "num_borrowers": "Number of Borrowers",
        "num_units": "Number of Units",
    }

    fig, axes = plt.subplots(4, 3, figsize=(15.5, 13.5))
    fig.patch.set_facecolor("white")
    axes_flat = axes.ravel()

    blue_bar = "#5b8db8"
    orange_spike = "#d95f02"

    for idx, field in enumerate(ORIGINATION_NUMERIC_FIELDS):
        ax = axes_flat[idx]
        ax.set_facecolor("white")
        prof = profile_map[field]
        centers, shares, widths, scale_div, spike_idx, tail_note = aggregate_histogram_bars(
            field, num_counts[field], prof
        )
        colors = [
            orange_spike if i in spike_idx else blue_bar for i in range(len(centers))
        ]
        ax.bar(
            centers,
            shares,
            width=widths,
            color=colors,
            edgecolor="white",
            linewidth=0.3,
            zorder=2,
        )

        # Draw median reference line up to the distribution peak so it never cuts through bar labels
        # Annotate median, mean, and blank rate in the cleaner upper corner for each shape
        med_x = prof["p50"] / scale_div if scale_div > 0 else prof["p50"]
        mean_x = prof["mean"] / scale_div if scale_div > 0 else prof["mean"]
        ymax = float(np.max(shares)) if len(shares) > 0 else 1.0
        ax.plot(
            [med_x, med_x],
            [0.0, ymax * 1.04],
            color="#222222",
            linestyle="--",
            linewidth=1.0,
            zorder=3,
        )

        ax.set_ylim(0.0, ymax * (1.58 if field in ("note_rate", "orig_upb") else 1.28))
        ax.set_title(nice_titles[field], fontsize=10, fontweight="bold", loc="left", color="#1a1a1a", pad=6)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0 if ymax >= 4 else 1))
        ax.tick_params(labelsize=8.2, colors="#333333")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.6, zorder=1)

        if field in ("num_borrowers", "num_units"):
            ax.set_xticks([1, 2, 3, 4])
        elif field == "loan_term":
            ax.set_xticks([120, 180, 240, 300, 360])
            ax.set_xlim(95.0, 385.0)

        # Label every flagged spike without any count cap, staggering tight neighbours with leader lines
        # Use exact top-5 shares from field_profile and prevent overlap across bars and median lines
        spike_candidates = []
        for val, share, is_spike in prof["top_slots"]:
            if val is not None and is_spike:
                sx = val / scale_div if scale_div > 0 else val
                b_idx = int(np.argmin(np.abs(centers - sx)))
                if field == "orig_upb":
                    bar_h = float(np.max(shares[max(0, b_idx - 1) : min(len(shares), b_idx + 2)]))
                else:
                    bar_h = float(shares[b_idx])
                spike_candidates.append((sx, bar_h, share * 100.0))
        spike_candidates.sort(key=lambda item: item[0])

        xlim_lo, xlim_hi = ax.get_xlim()
        x_span = max(xlim_hi - xlim_lo, 1.0)
        ylim_hi = ax.get_ylim()[1]
        min_dx = x_span * (0.165 if field in ("note_rate", "orig_upb") else 0.10)
        min_dy = ylim_hi * (0.14 if field in ("note_rate", "orig_upb") else 0.145)

        # Spread horizontally tight clusters monotonically before vertical tier assignment
        # Keep label x-order identical to spike x-order so leader lines never cross
        target_xs = [item[0] for item in spike_candidates]
        if field in ("note_rate", "orig_upb") and len(target_xs) > 1:
            pad_margin = x_span * 0.08
            cluster_dx = x_span * 0.095
            for _ in range(12):
                for i in range(len(target_xs) - 1):
                    gap = target_xs[i + 1] - target_xs[i]
                    if gap < cluster_dx:
                        push = (cluster_dx - gap) * 0.5
                        target_xs[i] -= push
                        target_xs[i + 1] += push
                for i in range(len(target_xs)):
                    target_xs[i] = max(xlim_lo + pad_margin, min(xlim_hi - pad_margin, target_xs[i]))

        placed_labels: list[tuple[float, float]] = []

        for idx_s, (sx, bar_h, exact_pct) in enumerate(spike_candidates):
            if field == "orig_upb":
                lbl = f"${int(round(sx))}k\n({exact_pct:.1f}%)"
            elif field == "note_rate":
                lbl = f"{sx:.3f}%\n({exact_pct:.1f}%)"
            else:
                lbl = f"{format_numeric_label(sx)} ({exact_pct:.1f}%)"

            lx = target_xs[idx_s]
            ha = "center"
            base_y = bar_h + ymax * 0.03
            if field in ("orig_ltv", "orig_cltv") and abs(sx - med_x) < 1.0:
                lx = sx - x_span * 0.045
                ha = "right"
                base_y = max(bar_h + ymax * 0.14, ymax * 0.42)
            elif field in ("orig_ltv", "orig_cltv") and abs(sx - 90.0) < 1.0:
                # Lift LTV/CLTV 90 above the adjacent 95 bar so its label never crosses bar 95
                lx = sx - x_span * 0.015
                base_y = max(bar_h + ymax * 0.34, ymax * 0.62)
            elif field in ("note_rate", "orig_upb"):
                base_y = max(bar_h + ymax * 0.06, ymax * 1.06 if abs(lx - med_x) < x_span * 0.06 else bar_h + ymax * 0.06)

            ly = base_y
            placed = False
            for tier in range(8):
                try_y = base_y + tier * min_dy
                if try_y > ylim_hi * 0.87:
                    continue
                if not any(
                    abs(lx - px) < min_dx and abs(try_y - py) < min_dy * 0.95
                    for px, py in placed_labels
                ):
                    ly = try_y
                    placed = True
                    break
            if not placed:
                ly = min(ylim_hi * 0.86, base_y + min_dy)

            placed_labels.append((lx, ly))
            use_arrow = abs(lx - sx) > x_span * 0.015 or (ly - bar_h) > ymax * 0.10
            if use_arrow:
                ax.annotate(
                    lbl,
                    xy=(sx, bar_h),
                    xytext=(lx, ly),
                    ha=ha,
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color="#9e3d00",
                    arrowprops=dict(arrowstyle="-", color="#9e3d00", lw=0.75, alpha=0.8),
                    zorder=4,
                )
            else:
                ax.text(
                    lx,
                    ly,
                    lbl,
                    ha=ha,
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#9e3d00",
                    zorder=4,
                )

        if scale_div == 1000.0:
            stats_lines = [
                f"Med: ${int(round(med_x)):,}k",
                f"Mean: ${int(round(mean_x)):,}k",
            ]
        else:
            stats_lines = [
                f"Med: {format_numeric_label(med_x)}",
                f"Mean: {format_numeric_label(mean_x)}",
            ]
        if prof["blank_share"] > 0.0005:
            stats_lines.append(f"Blank: {prof['blank_share'] * 100:.1f}%")
        if tail_note:
            stats_lines.append(tail_note)
        right_box = field in ("orig_upb", "num_units")
        ax.text(
            0.98 if right_box else 0.02,
            0.95,
            "\n".join(stats_lines),
            transform=ax.transAxes,
            ha="right" if right_box else "left",
            va="top",
            fontsize=7.6,
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#dddddd", alpha=0.9),
        )

    # Use panel 12 for a clean visual legend and key spike takeaways
    # Turn off axes borders so the summary panel acts as an annotation block
    legend_ax = axes_flat[11]
    legend_ax.set_facecolor("white")
    legend_ax.axis("off")
    ltv_80_share = num_counts["orig_ltv"].get(80.0, 0) * 100.0 / profile_map["orig_ltv"]["non_null_count"]
    ltv_95_share = num_counts["orig_ltv"].get(95.0, 0) * 100.0 / profile_map["orig_ltv"]["non_null_count"]
    term_360_share = num_counts["loan_term"].get(360.0, 0) * 100.0 / profile_map["loan_term"]["non_null_count"]
    units_1_share = num_counts["num_units"].get(1.0, 0) * 100.0 / profile_map["num_units"]["non_null_count"]
    legend_ax.text(
        0.05,
        0.90,
        "How to read these distributions",
        fontsize=10.5,
        fontweight="bold",
        color="#1a1a1a",
        va="top",
    )
    legend_ax.bar([0.09], [0.06], width=0.06, bottom=0.73, color=blue_bar, transform=legend_ax.transAxes)
    legend_ax.text(0.15, 0.76, "Share of non-null loans (%)", transform=legend_ax.transAxes, fontsize=8.8, va="center", color="#222222")
    legend_ax.bar([0.09], [0.06], width=0.06, bottom=0.63, color=orange_spike, transform=legend_ax.transAxes)
    legend_ax.text(0.15, 0.66, "Flagged top-5 spike (>3x neighbour avg)", transform=legend_ax.transAxes, fontsize=8.8, va="center", color="#9e3d00", fontweight="bold")
    legend_ax.plot([0.06, 0.12], [0.56, 0.56], color="#222222", linestyle="--", linewidth=1.2, transform=legend_ax.transAxes)
    legend_ax.text(0.15, 0.56, "Median (p50)", transform=legend_ax.transAxes, fontsize=8.8, va="center", color="#222222")

    # Computed from the data so the chart never claims a spike pattern the database does not have
    no_spike = [f for f in ORIGINATION_NUMERIC_FIELDS if profile_map[f]["spike_count"] == 0]
    spike_fields = len(ORIGINATION_NUMERIC_FIELDS) - len(no_spike)
    summary_text = (
        f"Key concentration findings:\n"
        f"- LTV 80% ({ltv_80_share:.1f}%) and 95% ({ltv_95_share:.1f}%) reflect\n"
        f"  MI and down-payment thresholds.\n"
        f"- 360-month term accounts for {term_360_share:.1f}% of loans.\n"
        f"- Single-unit properties are {units_1_share:.1f}% of loans.\n"
        + "\n  ".join(textwrap.wrap(f"- No flagged spikes: {', '.join(no_spike) if no_spike else 'none'}.", 48))
    )
    legend_ax.text(
        0.05,
        0.44,
        summary_text,
        transform=legend_ax.transAxes,
        fontsize=8.6,
        va="top",
        color="#333333",
        linespacing=1.4,
    )

    mode_label = "sample" if sample else "full"
    fig.suptitle(
        f"{spike_fields} of {len(ORIGINATION_NUMERIC_FIELDS)} origination fields have flagged spikes; "
        f"LTV 80% holds {ltv_80_share:.1f}% of loans, LTV 95% {ltv_95_share:.1f}%, 360-month terms {term_360_share:.1f}%",
        fontsize=12.5,
        fontweight="bold",
        x=0.04,
        y=0.975,
        ha="left",
        color="#1a1a1a",
    )
    fig.text(
        0.04,
        0.952,
        f"Exact distributions of all 11 numeric origination fields across {total_loans:,} loans ({mode_label} database); top-5 spikes (>3x neighbour average) highlighted",
        fontsize=9.5,
        ha="left",
        color="#555555",
    )

    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.04, wspace=0.22, hspace=0.38)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path


def print_summary(
    sample: bool,
    quarters: list[str],
    total_loans: int,
    total_orig_upb: Decimal,
    total_months: int,
    field_profile_rows: int,
    category_mix_rows: int,
    impossible_rows: int,
) -> None:
    # Print concise database mode, row counts, and control totals before validation checks
    # Keep stdout brief with no raw table dumps
    mode = "sample" if sample else "full"
    print(f"Database: {mode}")
    print(
        f"Control totals: quarters={len(quarters)}, loans={total_loans:,}, "
        f"orig_upb=${float(total_orig_upb):,.2f}, loan_months={total_months:,}, "
        f"field_profile_rows={field_profile_rows}, category_mix_rows={category_mix_rows}, "
        f"impossible_rules={impossible_rows}"
    )


def main() -> None:
    # Build field_profile, category_mix, and impossible_values, validate checks, and export outputs
    # Wrap database writes, validation checks, and run_log inside one transaction
    args = parse_args()
    config = settings()
    cutoff_date = data_cut_date(config)
    checks = Checks()

    stage_dir = Path(__file__).resolve().parents[1]
    mode_folder = "sample" if args.sample else "full"
    output_dir = stage_dir / "outputs" / mode_folder
    output_dir.mkdir(parents=True, exist_ok=True)

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            pre_scan = validate_table_integrity(con)
            quarters = pre_scan["quarters"]
            total_loans, total_orig_upb, num_counts, cat_counts, loan_rules_acc = (
                collect_loans_data(con)
            )
            orig_profiles = [
                exact_profile_from_counts(field, total_loans, num_counts[field])
                for field in ORIGINATION_NUMERIC_FIELDS
            ]
            total_months, after_cut, monthly_profiles, month_rules_acc = (
                collect_monthly_data(con, quarters, cutoff_date, args.sample)
            )

            all_profiles = orig_profiles + monthly_profiles
            category_rows = build_category_rows(total_loans, total_orig_upb, cat_counts)
            merged_rules_acc = {**loan_rules_acc, **month_rules_acc}
            impossible_rows = build_impossible_rows(merged_rules_acc)

            write_tables(con, all_profiles, category_rows, impossible_rows)

            print_summary(
                args.sample,
                quarters,
                total_loans,
                total_orig_upb,
                total_months,
                len(all_profiles),
                len(category_rows),
                len(impossible_rows),
            )
            run_checks(
                con,
                pre_scan,
                quarters,
                cutoff_date,
                args.sample,
                checks,
            )
            record_run(con, "1.08", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted tables if any check fails or an exception is raised
            # Keep the database consistent when validation aborts execution
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)

        fp_csv = export_csv(
            con,
            """
            SELECT *
            FROM field_profile
            ORDER BY CASE WHEN table_name = 'loans' THEN 0 ELSE 1 END, field
            """,
            output_dir / "field_profile.csv",
        )
        cm_csv = export_csv(
            con,
            """
            SELECT field, value, is_missing, loans, loan_share, orig_upb, balance_share
            FROM category_mix
            ORDER BY field, loans DESC, value
            """,
            output_dir / "category_mix.csv",
        )
        iv_csv = export_csv(
            con,
            """
            SELECT *
            FROM impossible_values
            ORDER BY table_name, field, rule_name
            """,
            output_dir / "impossible_values.csv",
        )
        png_path = plot_origination_histograms(
            args.sample,
            total_loans,
            num_counts,
            orig_profiles,
            output_dir / "origination_field_histograms.png",
        )

        print(f"Wrote {fp_csv.relative_to(REPO_ROOT)}")
        print(f"Wrote {cm_csv.relative_to(REPO_ROOT)}")
        print(f"Wrote {iv_csv.relative_to(REPO_ROOT)}")
        print(f"Wrote {png_path.relative_to(REPO_ROOT)}")
    finally:
        # Close the DuckDB connection cleanly so file locks are always released
        # Run close inside finally regardless of success or error
        con.close()


if __name__ == "__main__":
    main()
