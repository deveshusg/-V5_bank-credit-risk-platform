import argparse
import csv
from datetime import date
import math
import os
from pathlib import Path
from statistics import NormalDist
import sys

# Add the repository root to the import path and set a writable matplotlib cache path
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from residential_mortgages.shared import Checks, connect, record_run, settings

Z_95 = NormalDist().inv_cdf(0.975)

SCORE_BANDS = [
    ("<620", 1),
    ("620-679", 2),
    ("680-719", 3),
    ("720-759", 4),
    ("760+", 5),
    ("blank", 6),
]
SCORE_BAND_ORDER = dict(SCORE_BANDS)

LTV_BANDS = [
    ("<=60", 1),
    ("60-80", 2),
    ("80-90", 3),
    ("90-95", 4),
    (">95", 5),
    ("blank", 6),
]
LTV_BAND_ORDER = dict(LTV_BANDS)

PURPOSE_LABELS = {
    "P": "purchase",
    "R": "rate-term refinance",
    "C": "cash-out refinance",
    "U": "refinance (unspecified)",
    "blank": "blank",
}
PURPOSE_ORDER = {"C": 1, "P": 2, "R": 3, "U": 4, "blank": 5}

OCCUPANCY_LABELS = {
    "P": "owner-occupied",
    "I": "investor",
    "S": "second home",
    "U": "unknown",
    "blank": "blank",
}
OCCUPANCY_ORDER = {"I": 1, "P": 2, "S": 3, "U": 4, "blank": 5}

PURPOSE_COMPARISONS = [
    ("C", "P", "cash-out refinance vs purchase"),
    ("R", "P", "rate-term refinance vs purchase"),
    ("C", "R", "cash-out refinance vs rate-term refinance"),
]

OCCUPANCY_COMPARISONS = [
    ("I", "P", "investor vs owner-occupied"),
    ("S", "P", "second home vs owner-occupied"),
    ("I", "S", "investor vs second home"),
]

SCORE_BAND_SQL = """
    CASE
        WHEN l.credit_score IS NULL THEN 'blank'
        WHEN l.credit_score < 620 THEN '<620'
        WHEN l.credit_score <= 679 THEN '620-679'
        WHEN l.credit_score <= 719 THEN '680-719'
        WHEN l.credit_score <= 759 THEN '720-759'
        ELSE '760+'
    END
"""

LTV_BAND_SQL = """
    CASE
        WHEN l.orig_ltv IS NULL THEN 'blank'
        WHEN l.orig_ltv <= 60 THEN '<=60'
        WHEN l.orig_ltv <= 80 THEN '60-80'
        WHEN l.orig_ltv <= 90 THEN '80-90'
        WHEN l.orig_ltv <= 95 THEN '90-95'
        ELSE '>95'
    END
"""


def parse_args() -> argparse.Namespace:
    # Parse command line arguments to select sample or full database mode
    # Configure an ArgumentParser with a boolean --sample flag
    parser = argparse.ArgumentParser(
        description="Run provisional risk story checks by purpose/score and occupancy/LTV."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def data_cut_date(config: dict) -> date:
    # Convert settings data_cut_month YYYY-MM into a first-of-month calendar date
    # Split year and month components and construct a date on day 1
    year_str, month_str = config["data"]["data_cut_month"].split("-")
    return date(int(year_str), int(month_str), 1)


def wilson_interval(bad_count: int, total_count: int) -> tuple[float, float, float]:
    # Compute the sample bad rate and 95% Wilson score confidence interval
    # Evaluate the score-test center and half-width and clamp bounds to [0, 1]
    if total_count <= 0:
        raise ValueError("total_count must be positive for Wilson interval calculation")
    p_hat = bad_count / total_count
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / total_count
    center = (p_hat + z2 / (2.0 * total_count)) / denom
    radical = math.sqrt((p_hat * (1.0 - p_hat) / total_count) + (z2 / (4.0 * total_count * total_count)))
    half_width = (Z_95 * radical) / denom
    lower = max(0.0, min(p_hat, center - half_width))
    upper = min(1.0, max(p_hat, center + half_width))
    return p_hat, lower, upper


def pre_scan_inputs(con) -> dict:
    # Validate whole-table key integrity and baseline mature totals before quarter iteration
    # Query loans and provisional_outcome separately to verify keys, quarters, and mature counts
    loans_row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (
                WHERE loan_id IS NULL
                   OR acquisition_quarter IS NULL
                   OR TRIM(acquisition_quarter) = ''
            )
        FROM loans
        """
    ).fetchone()
    prov_row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (
                WHERE loan_id IS NULL
                   OR acquisition_quarter IS NULL
                   OR TRIM(acquisition_quarter) = ''
            ),
            COUNT(*) FILTER (WHERE outcome IN ('bad', 'good')),
            COUNT(*) FILTER (WHERE outcome = 'bad'),
            COUNT(*) FILTER (WHERE outcome = 'good'),
            COALESCE(SUM(orig_upb) FILTER (WHERE outcome IN ('bad', 'good')), 0),
            COALESCE(SUM(orig_upb) FILTER (WHERE outcome = 'bad'), 0)
        FROM provisional_outcome
        """
    ).fetchone()
    loan_quarters = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT acquisition_quarter FROM loans ORDER BY acquisition_quarter"
        ).fetchall()
    ]
    prov_quarters = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT acquisition_quarter FROM provisional_outcome ORDER BY acquisition_quarter"
        ).fetchall()
    ]
    return {
        "loans_rows": int(loans_row[0]),
        "loans_distinct": int(loans_row[1]),
        "loans_bad_keys": int(loans_row[2]),
        "prov_rows": int(prov_row[0]),
        "prov_distinct": int(prov_row[1]),
        "prov_bad_keys": int(prov_row[2]),
        "mature_loans": int(prov_row[3]),
        "mature_bad": int(prov_row[4]),
        "mature_good": int(prov_row[5]),
        "mature_upb": float(prov_row[6]),
        "mature_bad_upb": float(prov_row[7]),
        "loan_quarters": loan_quarters,
        "prov_quarters": prov_quarters,
    }


def collect_band_aggregates(con, quarters: list[str]) -> tuple[dict, dict]:
    # Aggregate mature and bad loan counts and UPB across bands one quarter at a time
    # Run grouped queries per acquisition_quarter so full-database memory remains bounded
    purpose_acc: dict[tuple[str, str], dict] = {}
    occupancy_acc: dict[tuple[str, str], dict] = {}

    purpose_sql = f"""
        SELECT
            {SCORE_BAND_SQL} AS score_band,
            COALESCE(NULLIF(TRIM(l.loan_purpose), ''), 'blank') AS loan_purpose,
            COUNT(*) AS mature_loans,
            COUNT(*) FILTER (WHERE p.outcome = 'bad') AS bad_loans,
            COUNT(*) FILTER (WHERE p.outcome = 'good') AS good_loans,
            COALESCE(SUM(l.orig_upb), 0) AS mature_orig_upb,
            COALESCE(SUM(l.orig_upb) FILTER (WHERE p.outcome = 'bad'), 0) AS bad_orig_upb
        FROM loans l
        JOIN provisional_outcome p ON l.loan_id = p.loan_id
        WHERE l.acquisition_quarter = ?
          AND p.acquisition_quarter = ?
          AND p.outcome IN ('bad', 'good')
        GROUP BY 1, 2
    """

    occupancy_sql = f"""
        SELECT
            {LTV_BAND_SQL} AS ltv_band,
            COALESCE(NULLIF(TRIM(l.occupancy), ''), 'blank') AS occupancy,
            COUNT(*) AS mature_loans,
            COUNT(*) FILTER (WHERE p.outcome = 'bad') AS bad_loans,
            COUNT(*) FILTER (WHERE p.outcome = 'good') AS good_loans,
            COALESCE(SUM(l.orig_upb), 0) AS mature_orig_upb,
            COALESCE(SUM(l.orig_upb) FILTER (WHERE p.outcome = 'bad'), 0) AS bad_orig_upb
        FROM loans l
        JOIN provisional_outcome p ON l.loan_id = p.loan_id
        WHERE l.acquisition_quarter = ?
          AND p.acquisition_quarter = ?
          AND p.outcome IN ('bad', 'good')
        GROUP BY 1, 2
    """

    for quarter in quarters:
        for band, purpose, m_cnt, b_cnt, g_cnt, m_upb, b_upb in con.execute(
            purpose_sql, [quarter, quarter]
        ).fetchall():
            bucket = purpose_acc.setdefault(
                (band, purpose),
                {
                    "mature_loans": 0,
                    "bad_loans": 0,
                    "good_loans": 0,
                    "mature_orig_upb": 0.0,
                    "bad_orig_upb": 0.0,
                },
            )
            bucket["mature_loans"] += int(m_cnt)
            bucket["bad_loans"] += int(b_cnt)
            bucket["good_loans"] += int(g_cnt)
            bucket["mature_orig_upb"] += float(m_upb)
            bucket["bad_orig_upb"] += float(b_upb)

        for band, occupancy, m_cnt, b_cnt, g_cnt, m_upb, b_upb in con.execute(
            occupancy_sql, [quarter, quarter]
        ).fetchall():
            bucket = occupancy_acc.setdefault(
                (band, occupancy),
                {
                    "mature_loans": 0,
                    "bad_loans": 0,
                    "good_loans": 0,
                    "mature_orig_upb": 0.0,
                    "bad_orig_upb": 0.0,
                },
            )
            bucket["mature_loans"] += int(m_cnt)
            bucket["bad_loans"] += int(b_cnt)
            bucket["good_loans"] += int(g_cnt)
            bucket["mature_orig_upb"] += float(m_upb)
            bucket["bad_orig_upb"] += float(b_upb)

    return purpose_acc, occupancy_acc


def build_purpose_rows(purpose_acc: dict[tuple[str, str], dict]) -> list[tuple]:
    # Build sorted output records for story_purpose_by_score with 95% Wilson intervals
    # Attach display labels, band ordering, bad rates, and UPB-weighted bad rates
    rows: list[tuple] = []
    sorted_keys = sorted(
        purpose_acc.keys(),
        key=lambda item: (
            SCORE_BAND_ORDER.get(item[0], 99),
            PURPOSE_ORDER.get(item[1], 99),
            item[1],
        ),
    )
    for band, purpose in sorted_keys:
        stats = purpose_acc[(band, purpose)]
        m_cnt = stats["mature_loans"]
        b_cnt = stats["bad_loans"]
        g_cnt = stats["good_loans"]
        rate, ci_low, ci_high = wilson_interval(b_cnt, m_cnt)
        m_upb = stats["mature_orig_upb"]
        b_upb = stats["bad_orig_upb"]
        upb_rate = b_upb / m_upb if m_upb > 0 else 0.0
        rows.append(
            (
                band,
                SCORE_BAND_ORDER.get(band, 99),
                purpose,
                PURPOSE_LABELS.get(purpose, purpose),
                m_cnt,
                b_cnt,
                g_cnt,
                rate,
                ci_low,
                ci_high,
                round(m_upb, 2),
                round(b_upb, 2),
                upb_rate,
            )
        )
    return rows


def build_occupancy_rows(occupancy_acc: dict[tuple[str, str], dict]) -> list[tuple]:
    # Build sorted output records for story_occupancy_by_ltv with 95% Wilson intervals
    # Attach display labels, band ordering, bad rates, and UPB-weighted bad rates
    rows: list[tuple] = []
    sorted_keys = sorted(
        occupancy_acc.keys(),
        key=lambda item: (
            LTV_BAND_ORDER.get(item[0], 99),
            OCCUPANCY_ORDER.get(item[1], 99),
            item[1],
        ),
    )
    for band, occ in sorted_keys:
        stats = occupancy_acc[(band, occ)]
        m_cnt = stats["mature_loans"]
        b_cnt = stats["bad_loans"]
        g_cnt = stats["good_loans"]
        rate, ci_low, ci_high = wilson_interval(b_cnt, m_cnt)
        m_upb = stats["mature_orig_upb"]
        b_upb = stats["bad_orig_upb"]
        upb_rate = b_upb / m_upb if m_upb > 0 else 0.0
        rows.append(
            (
                band,
                LTV_BAND_ORDER.get(band, 99),
                occ,
                OCCUPANCY_LABELS.get(occ, occ),
                m_cnt,
                b_cnt,
                g_cnt,
                rate,
                ci_low,
                ci_high,
                round(m_upb, 2),
                round(b_upb, 2),
                upb_rate,
            )
        )
    return rows


def build_comparison_rows(
    purpose_acc: dict[tuple[str, str], dict],
    occupancy_acc: dict[tuple[str, str], dict],
) -> list[tuple]:
    # Evaluate real-effect vs mix-effect verdicts for pairwise group comparisons across bands
    # Compare group A minus group B bad rates in each populated band and require uniform sign
    comparison_rows: list[tuple] = []

    configs = [
        (
            "loan_purpose",
            "credit_score",
            [b for b, _ in SCORE_BANDS],
            PURPOSE_LABELS,
            PURPOSE_COMPARISONS,
            purpose_acc,
        ),
        (
            "occupancy",
            "orig_ltv",
            [b for b, _ in LTV_BANDS],
            OCCUPANCY_LABELS,
            OCCUPANCY_COMPARISONS,
            occupancy_acc,
        ),
    ]

    for dimension, stratified_by, ordered_bands, labels_map, pairs, acc in configs:
        observed_bands = [
            b for b in ordered_bands if any(band == b for band, _ in acc.keys())
        ]
        for grp_a, grp_b, label in pairs:
            tot_a_m = sum(v["mature_loans"] for (b, g), v in acc.items() if g == grp_a)
            tot_a_b = sum(v["bad_loans"] for (b, g), v in acc.items() if g == grp_a)
            tot_b_m = sum(v["mature_loans"] for (b, g), v in acc.items() if g == grp_b)
            tot_b_b = sum(v["bad_loans"] for (b, g), v in acc.items() if g == grp_b)

            rate_a_all = tot_a_b / tot_a_m if tot_a_m > 0 else 0.0
            rate_b_all = tot_b_b / tot_b_m if tot_b_m > 0 else 0.0
            overall_gap = rate_a_all - rate_b_all

            gaps: list[float] = []
            details: list[str] = []
            for band in observed_bands:
                va = acc.get((band, grp_a))
                vb = acc.get((band, grp_b))
                if va is None or vb is None or va["mature_loans"] == 0 or vb["mature_loans"] == 0:
                    details.append(f"{band}:n/a")
                    continue
                gap = (va["bad_loans"] / va["mature_loans"]) - (vb["bad_loans"] / vb["mature_loans"])
                gaps.append(gap)
                details.append(f"{band}:{gap * 100.0:+.2f}pp")

            comparable = len(gaps)
            pos_cnt = sum(1 for g in gaps if g > 0.0)
            neg_cnt = sum(1 for g in gaps if g < 0.0)
            zero_cnt = sum(1 for g in gaps if g == 0.0)

            # A same-sign gap only counts as a real effect when both groups are seen in every observed band
            if comparable < len(observed_bands):
                verdict = "inconclusive"
            elif comparable > 0 and (pos_cnt == comparable or neg_cnt == comparable):
                verdict = "real effect"
            else:
                verdict = "mix effect"

            min_gap = min(gaps) if gaps else 0.0
            max_gap = max(gaps) if gaps else 0.0

            comparison_rows.append(
                (
                    dimension,
                    stratified_by,
                    label,
                    grp_a,
                    labels_map.get(grp_a, grp_a),
                    grp_b,
                    labels_map.get(grp_b, grp_b),
                    tot_a_m,
                    tot_a_b,
                    rate_a_all,
                    tot_b_m,
                    tot_b_b,
                    rate_b_all,
                    overall_gap,
                    len(observed_bands),
                    comparable,
                    pos_cnt,
                    neg_cnt,
                    zero_cnt,
                    min_gap,
                    max_gap,
                    verdict,
                    "; ".join(details),
                )
            )

    return comparison_rows


def write_tables(
    con,
    purpose_rows: list[tuple],
    occupancy_rows: list[tuple],
    comparison_rows: list[tuple],
) -> None:
    # Create or replace the three risk story tables inside the active DuckDB transaction
    # Insert sorted rows for story_purpose_by_score, story_occupancy_by_ltv, and story_comparisons
    con.execute(
        """
        CREATE OR REPLACE TABLE story_purpose_by_score (
            score_band VARCHAR,
            score_band_order INTEGER,
            loan_purpose VARCHAR,
            loan_purpose_label VARCHAR,
            mature_loans BIGINT,
            bad_loans BIGINT,
            good_loans BIGINT,
            bad_rate DOUBLE,
            ci_lower_95 DOUBLE,
            ci_upper_95 DOUBLE,
            mature_orig_upb DECIMAL(18, 2),
            bad_orig_upb DECIMAL(18, 2),
            bad_rate_upb DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO story_purpose_by_score VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        purpose_rows,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE story_occupancy_by_ltv (
            ltv_band VARCHAR,
            ltv_band_order INTEGER,
            occupancy VARCHAR,
            occupancy_label VARCHAR,
            mature_loans BIGINT,
            bad_loans BIGINT,
            good_loans BIGINT,
            bad_rate DOUBLE,
            ci_lower_95 DOUBLE,
            ci_upper_95 DOUBLE,
            mature_orig_upb DECIMAL(18, 2),
            bad_orig_upb DECIMAL(18, 2),
            bad_rate_upb DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO story_occupancy_by_ltv VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        occupancy_rows,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE story_comparisons (
            dimension VARCHAR,
            stratified_by VARCHAR,
            comparison VARCHAR,
            group_a VARCHAR,
            group_a_label VARCHAR,
            group_b VARCHAR,
            group_b_label VARCHAR,
            group_a_mature_loans BIGINT,
            group_a_bad_loans BIGINT,
            group_a_overall_bad_rate DOUBLE,
            group_b_mature_loans BIGINT,
            group_b_bad_loans BIGINT,
            group_b_overall_bad_rate DOUBLE,
            overall_gap DOUBLE,
            total_bands INTEGER,
            comparable_bands INTEGER,
            positive_bands INTEGER,
            negative_bands INTEGER,
            zero_bands INTEGER,
            min_band_gap DOUBLE,
            max_band_gap DOUBLE,
            verdict VARCHAR,
            band_detail VARCHAR
        )
        """
    )
    con.executemany(
        "INSERT INTO story_comparisons VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        comparison_rows,
    )


def recompute_source_band_cells(con, quarters: list[str]) -> tuple[dict, dict]:
    # Recompute every band and group cell independently from source loans and provisional_outcome
    # Run separate per-quarter queries with explicit range predicates and CASE indicators
    purpose_src: dict[tuple[str, str], dict] = {}
    occupancy_src: dict[tuple[str, str], dict] = {}

    purpose_check_sql = """
        SELECT
            CASE
                WHEN l.credit_score IS NULL THEN 'blank'
                WHEN l.credit_score < 620 THEN '<620'
                WHEN l.credit_score BETWEEN 620 AND 679 THEN '620-679'
                WHEN l.credit_score BETWEEN 680 AND 719 THEN '680-719'
                WHEN l.credit_score BETWEEN 720 AND 759 THEN '720-759'
                ELSE '760+'
            END AS score_band,
            COALESCE(NULLIF(TRIM(l.loan_purpose), ''), 'blank') AS loan_purpose,
            COUNT(*) AS mature_loans,
            SUM(CASE WHEN p.outcome = 'bad' THEN 1 ELSE 0 END) AS bad_loans,
            SUM(CASE WHEN p.outcome = 'good' THEN 1 ELSE 0 END) AS good_loans,
            COALESCE(SUM(l.orig_upb), 0) AS mature_orig_upb,
            COALESCE(SUM(CASE WHEN p.outcome = 'bad' THEN l.orig_upb ELSE 0 END), 0) AS bad_orig_upb
        FROM provisional_outcome p
        INNER JOIN loans l ON p.loan_id = l.loan_id
        WHERE p.acquisition_quarter = ?
          AND l.acquisition_quarter = ?
          AND p.outcome IN ('bad', 'good')
        GROUP BY 1, 2
    """

    occupancy_check_sql = """
        SELECT
            CASE
                WHEN l.orig_ltv IS NULL THEN 'blank'
                WHEN l.orig_ltv <= 60 THEN '<=60'
                WHEN l.orig_ltv > 60 AND l.orig_ltv <= 80 THEN '60-80'
                WHEN l.orig_ltv > 80 AND l.orig_ltv <= 90 THEN '80-90'
                WHEN l.orig_ltv > 90 AND l.orig_ltv <= 95 THEN '90-95'
                ELSE '>95'
            END AS ltv_band,
            COALESCE(NULLIF(TRIM(l.occupancy), ''), 'blank') AS occupancy,
            COUNT(*) AS mature_loans,
            SUM(CASE WHEN p.outcome = 'bad' THEN 1 ELSE 0 END) AS bad_loans,
            SUM(CASE WHEN p.outcome = 'good' THEN 1 ELSE 0 END) AS good_loans,
            COALESCE(SUM(l.orig_upb), 0) AS mature_orig_upb,
            COALESCE(SUM(CASE WHEN p.outcome = 'bad' THEN l.orig_upb ELSE 0 END), 0) AS bad_orig_upb
        FROM provisional_outcome p
        INNER JOIN loans l ON p.loan_id = l.loan_id
        WHERE p.acquisition_quarter = ?
          AND l.acquisition_quarter = ?
          AND p.outcome IN ('bad', 'good')
        GROUP BY 1, 2
    """

    for quarter in quarters:
        for band, grp, m_cnt, b_cnt, g_cnt, m_upb, b_upb in con.execute(
            purpose_check_sql, [quarter, quarter]
        ).fetchall():
            bucket = purpose_src.setdefault(
                (band, grp),
                {
                    "mature_loans": 0,
                    "bad_loans": 0,
                    "good_loans": 0,
                    "mature_orig_upb": 0.0,
                    "bad_orig_upb": 0.0,
                },
            )
            bucket["mature_loans"] += int(m_cnt)
            bucket["bad_loans"] += int(b_cnt)
            bucket["good_loans"] += int(g_cnt)
            bucket["mature_orig_upb"] += float(m_upb)
            bucket["bad_orig_upb"] += float(b_upb)

        for band, grp, m_cnt, b_cnt, g_cnt, m_upb, b_upb in con.execute(
            occupancy_check_sql, [quarter, quarter]
        ).fetchall():
            bucket = occupancy_src.setdefault(
                (band, grp),
                {
                    "mature_loans": 0,
                    "bad_loans": 0,
                    "good_loans": 0,
                    "mature_orig_upb": 0.0,
                    "bad_orig_upb": 0.0,
                },
            )
            bucket["mature_loans"] += int(m_cnt)
            bucket["bad_loans"] += int(b_cnt)
            bucket["good_loans"] += int(g_cnt)
            bucket["mature_orig_upb"] += float(m_upb)
            bucket["bad_orig_upb"] += float(b_upb)

    return purpose_src, occupancy_src


def check_cells_against_source(
    con,
    table_name: str,
    band_col: str,
    group_col: str,
    expected_cells: dict[tuple[str, str], dict],
    checks: Checks,
) -> None:
    # Compare every stored band/group cell against source-recomputed counts, rates, and Wilson bounds
    # Fail on any missing, extra, duplicate, or mismatched loans, bad, rate, UPB, or CI bound
    stored_rows = con.execute(
        f"""
        SELECT
            {band_col},
            {group_col},
            mature_loans,
            bad_loans,
            good_loans,
            bad_rate,
            ci_lower_95,
            ci_upper_95,
            mature_orig_upb,
            bad_orig_upb,
            bad_rate_upb
        FROM {table_name}
        """
    ).fetchall()

    stored_map: dict[tuple[str, str], tuple] = {}
    dup_keys = 0
    for row in stored_rows:
        key = (row[0], row[1])
        if key in stored_map:
            dup_keys += 1
        stored_map[key] = row

    missing = set(expected_cells.keys()) - set(stored_map.keys())
    extra = set(stored_map.keys()) - set(expected_cells.keys())
    mismatches = 0

    for key, src in expected_cells.items():
        row = stored_map.get(key)
        if row is None:
            continue
        exp_m = src["mature_loans"]
        exp_b = src["bad_loans"]
        exp_g = src["good_loans"]
        exp_rate, exp_low, exp_high = wilson_interval(exp_b, exp_m)
        exp_m_upb = round(src["mature_orig_upb"], 2)
        exp_b_upb = round(src["bad_orig_upb"], 2)
        exp_upb_rate = src["bad_orig_upb"] / src["mature_orig_upb"] if src["mature_orig_upb"] > 0 else 0.0

        ok_cell = (
            int(row[2]) == exp_m
            and int(row[3]) == exp_b
            and int(row[4]) == exp_g
            and abs(float(row[5]) - exp_rate) <= 1e-9
            and abs(float(row[6]) - exp_low) <= 1e-9
            and abs(float(row[7]) - exp_high) <= 1e-9
            and abs(float(row[8]) - exp_m_upb) < 0.05
            and abs(float(row[9]) - exp_b_upb) < 0.05
            and abs(float(row[10]) - exp_upb_rate) <= 1e-9
        )
        if not ok_cell:
            mismatches += 1

    all_ok = (
        len(expected_cells) > 0
        and len(missing) == 0
        and len(extra) == 0
        and dup_keys == 0
        and mismatches == 0
    )
    checks.add(
        f"source_cells_match_{table_name}",
        all_ok,
        f"cells={len(expected_cells)}, missing={len(missing)}, extra={len(extra)}, "
        f"dup_keys={dup_keys}, mismatches={mismatches}",
    )


def run_independent_checks(con, pre_scan: dict, checks: Checks) -> None:
    # Independently verify key integrity, source cell counts, Wilson bounds, and comparison verdicts
    # Recompute band/group cells from source loans and validate bounds and verdicts in DuckDB SQL
    key_ok = (
        pre_scan["loans_bad_keys"] == 0
        and pre_scan["prov_bad_keys"] == 0
        and pre_scan["loans_rows"] == pre_scan["loans_distinct"]
        and pre_scan["prov_rows"] == pre_scan["prov_distinct"]
        and pre_scan["loans_rows"] == pre_scan["prov_rows"]
        and pre_scan["loan_quarters"] == pre_scan["prov_quarters"]
    )
    checks.add(
        "key_integrity",
        key_ok,
        f"loans={pre_scan['loans_rows']:,}, provisional_outcome={pre_scan['prov_rows']:,}, "
        f"quarters={len(pre_scan['loan_quarters'])}, bad_keys={pre_scan['loans_bad_keys'] + pre_scan['prov_bad_keys']}",
    )

    purpose_src, occupancy_src = recompute_source_band_cells(con, pre_scan["loan_quarters"])
    check_cells_against_source(
        con, "story_purpose_by_score", "score_band", "loan_purpose", purpose_src, checks
    )
    check_cells_against_source(
        con, "story_occupancy_by_ltv", "ltv_band", "occupancy", occupancy_src, checks
    )

    # Recompute mature loan counts, bad counts, and UPB independently from provisional_outcome
    # Compare against sums across all bands in both story tables
    p_sums = con.execute(
        """
        SELECT
            COALESCE(SUM(mature_loans), 0),
            COALESCE(SUM(bad_loans), 0),
            COALESCE(SUM(good_loans), 0),
            COALESCE(SUM(mature_orig_upb), 0),
            COALESCE(SUM(bad_orig_upb), 0)
        FROM story_purpose_by_score
        """
    ).fetchone()
    p_match = (
        int(p_sums[0]) == pre_scan["mature_loans"]
        and int(p_sums[1]) == pre_scan["mature_bad"]
        and int(p_sums[2]) == pre_scan["mature_good"]
        and abs(float(p_sums[3]) - pre_scan["mature_upb"]) < 0.05
        and abs(float(p_sums[4]) - pre_scan["mature_bad_upb"]) < 0.05
    )
    checks.add(
        "purpose_band_totals_match_mature",
        p_match,
        f"table_mature={int(p_sums[0]):,} vs provisional_mature={pre_scan['mature_loans']:,}, "
        f"bad={int(p_sums[1]):,} vs {pre_scan['mature_bad']:,}",
    )

    o_sums = con.execute(
        """
        SELECT
            COALESCE(SUM(mature_loans), 0),
            COALESCE(SUM(bad_loans), 0),
            COALESCE(SUM(good_loans), 0),
            COALESCE(SUM(mature_orig_upb), 0),
            COALESCE(SUM(bad_orig_upb), 0)
        FROM story_occupancy_by_ltv
        """
    ).fetchone()
    o_match = (
        int(o_sums[0]) == pre_scan["mature_loans"]
        and int(o_sums[1]) == pre_scan["mature_bad"]
        and int(o_sums[2]) == pre_scan["mature_good"]
        and abs(float(o_sums[3]) - pre_scan["mature_upb"]) < 0.05
        and abs(float(o_sums[4]) - pre_scan["mature_bad_upb"]) < 0.05
    )
    checks.add(
        "occupancy_band_totals_match_mature",
        o_match,
        f"table_mature={int(o_sums[0]):,} vs provisional_mature={pre_scan['mature_loans']:,}, "
        f"bad={int(o_sums[1]):,} vs {pre_scan['mature_bad']:,}",
    )

    # Independently recompute 95% Wilson bounds in SQL and verify containment on every row
    # Check both tables for rate containment, [0, 1] bounds, and sub-1e-9 SQL-vs-Python match
    z = Z_95
    z2 = z * z
    for tbl_name in ("story_purpose_by_score", "story_occupancy_by_ltv"):
        ci_row = con.execute(
            f"""
            WITH recomputed AS (
                SELECT
                    mature_loans,
                    bad_loans,
                    good_loans,
                    bad_rate,
                    ci_lower_95,
                    ci_upper_95,
                    bad_loans * 1.0 / mature_loans AS p_sql,
                    (
                        (bad_loans * 1.0 / mature_loans) + ({z2} / (2.0 * mature_loans))
                        - {z} * SQRT(
                            ((bad_loans * 1.0 / mature_loans) * (1.0 - bad_loans * 1.0 / mature_loans) / mature_loans)
                            + ({z2} / (4.0 * mature_loans * mature_loans))
                        )
                    ) / (1.0 + {z2} / mature_loans) AS low_sql,
                    (
                        (bad_loans * 1.0 / mature_loans) + ({z2} / (2.0 * mature_loans))
                        + {z} * SQRT(
                            ((bad_loans * 1.0 / mature_loans) * (1.0 - bad_loans * 1.0 / mature_loans) / mature_loans)
                            + ({z2} / (4.0 * mature_loans * mature_loans))
                        )
                    ) / (1.0 + {z2} / mature_loans) AS high_sql
                FROM {tbl_name}
            )
            SELECT
                COUNT(*),
                COUNT(*) FILTER (
                    WHERE mature_loans <= 0
                       OR bad_loans + good_loans != mature_loans
                       OR ci_lower_95 < 0.0
                       OR ci_upper_95 > 1.0
                       OR ci_lower_95 > bad_rate
                       OR bad_rate > ci_upper_95
                       OR ci_lower_95 >= ci_upper_95
                       OR ABS(bad_rate - p_sql) > 1e-9
                       OR ABS(ci_lower_95 - GREATEST(0.0, LEAST(p_sql, low_sql))) > 1e-9
                       OR ABS(ci_upper_95 - LEAST(1.0, GREATEST(p_sql, high_sql))) > 1e-9
                )
            FROM recomputed
            """
        ).fetchone()
        n_cells, n_bad_ci = int(ci_row[0]), int(ci_row[1])
        checks.add(
            f"wilson_intervals_{tbl_name}",
            n_cells > 0 and n_bad_ci == 0,
            f"cells={n_cells}, invalid_or_mismatch={n_bad_ci}",
        )

    # Independently recompute pairwise verdicts in DuckDB SQL from the story tables
    # Verify every comparison has a valid verdict matching the independent SQL calculation
    verdict_row = con.execute(
        """
        WITH purpose_bands AS (
            SELECT
                a.loan_purpose AS grp_a,
                b.loan_purpose AS grp_b,
                COUNT(*) AS comp_bands,
                COUNT(*) FILTER (WHERE a.bad_rate - b.bad_rate > 0) AS pos_bands,
                COUNT(*) FILTER (WHERE a.bad_rate - b.bad_rate < 0) AS neg_bands
            FROM story_purpose_by_score a
            JOIN story_purpose_by_score b
              ON a.score_band = b.score_band
             AND a.loan_purpose != b.loan_purpose
            GROUP BY 1, 2
        ),
        occ_bands AS (
            SELECT
                a.occupancy AS grp_a,
                b.occupancy AS grp_b,
                COUNT(*) AS comp_bands,
                COUNT(*) FILTER (WHERE a.bad_rate - b.bad_rate > 0) AS pos_bands,
                COUNT(*) FILTER (WHERE a.bad_rate - b.bad_rate < 0) AS neg_bands
            FROM story_occupancy_by_ltv a
            JOIN story_occupancy_by_ltv b
              ON a.ltv_band = b.ltv_band
             AND a.occupancy != b.occupancy
            GROUP BY 1, 2
        ),
        band_totals AS (
            SELECT 'loan_purpose' AS dimension, COUNT(DISTINCT score_band) AS sql_total FROM story_purpose_by_score
            UNION ALL
            SELECT 'occupancy', COUNT(DISTINCT ltv_band) FROM story_occupancy_by_ltv
        ),
        joined AS (
            SELECT
                c.*,
                bt.sql_total,
                -- no shared band gives no join row: count it as 0 (a valid "inconclusive" comparison)
                COALESCE(pb.comp_bands, ob.comp_bands, 0) AS sql_comp,
                COALESCE(pb.pos_bands, ob.pos_bands, 0) AS sql_pos,
                COALESCE(pb.neg_bands, ob.neg_bands, 0) AS sql_neg,
                CASE
                    WHEN COALESCE(pb.comp_bands, 0) + COALESCE(ob.comp_bands, 0) < bt.sql_total THEN 'inconclusive'
                    WHEN COALESCE(pb.comp_bands, ob.comp_bands) > 0
                     AND (
                         COALESCE(pb.pos_bands, ob.pos_bands) = COALESCE(pb.comp_bands, ob.comp_bands)
                         OR COALESCE(pb.neg_bands, ob.neg_bands) = COALESCE(pb.comp_bands, ob.comp_bands)
                     ) THEN 'real effect'
                    ELSE 'mix effect'
                END AS sql_verdict
            FROM story_comparisons c
            LEFT JOIN purpose_bands pb
              ON c.dimension = 'loan_purpose' AND c.group_a = pb.grp_a AND c.group_b = pb.grp_b
            LEFT JOIN occ_bands ob
              ON c.dimension = 'occupancy' AND c.group_a = ob.grp_a AND c.group_b = ob.grp_b
            JOIN band_totals bt ON bt.dimension = c.dimension
        )
        SELECT
            COUNT(*),
            COUNT(*) FILTER (
                WHERE verdict NOT IN ('real effect', 'mix effect', 'inconclusive')
                   OR comparable_bands < 0 OR (comparable_bands = 0 AND verdict <> 'inconclusive')
                   OR total_bands != sql_total
                   OR comparable_bands != sql_comp
                   OR positive_bands != sql_pos
                   OR negative_bands != sql_neg
                   OR verdict != sql_verdict
            )
        FROM joined
        """
    ).fetchone()
    comp_cnt, comp_err = int(verdict_row[0]), int(verdict_row[1])
    expected_comparisons = len(PURPOSE_COMPARISONS) + len(OCCUPANCY_COMPARISONS)
    checks.add(
        "comparisons_have_verdicts",
        comp_cnt == expected_comparisons and comp_err == 0,
        f"comparisons={comp_cnt}/{expected_comparisons}, sql_mismatches={comp_err}",
    )


def export_csvs(con, output_dir: Path) -> tuple[Path, Path, Path]:
    # Export the three risk story tables as ordered UTF-8 CSV files
    # Query the committed DuckDB tables so CSVs reflect exact validated contents
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "story_purpose_by_score",
            "ORDER BY score_band_order, mature_loans DESC, loan_purpose",
            output_dir / "story_purpose_by_score.csv",
        ),
        (
            "story_occupancy_by_ltv",
            "ORDER BY ltv_band_order, mature_loans DESC, occupancy",
            output_dir / "story_occupancy_by_ltv.csv",
        ),
        (
            "story_comparisons",
            "ORDER BY dimension, group_a, group_b",
            output_dir / "story_comparisons.csv",
        ),
    ]
    paths: list[Path] = []
    for table_name, order_sql, csv_path in specs:
        cursor = con.execute(f"SELECT * FROM {table_name} {order_sql}")
        headers = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)
        paths.append(csv_path)
    return paths[0], paths[1], paths[2]


def plot_series_with_clipped_arrows(
    ax,
    pts: list[tuple],
    x_map: dict[str, int],
    offset: float,
    color: str,
    marker: str,
    label: str,
    y_cap: float,
) -> list[tuple[float, float, int, float, str, str, str]]:
    # Plot one rate series with full lower intervals and upward arrows where upper bounds hit y_cap
    # Draw unclipped caps via errorbar and draw open-top stems plus arrowheads for clipped cells
    xs = [x_map[r[0]] + offset for r in pts]
    ys = [r[6] * 100.0 for r in pts]

    # Plot the connecting line and markers once so all points share one legend entry
    # Keep markers above gridlines and error stems clean at zorder=3
    ax.plot(
        xs,
        ys,
        f"-{marker}",
        color=color,
        linewidth=1.8,
        markersize=5.5,
        alpha=0.92,
        label=label,
        zorder=3,
    )

    clipped: list[tuple[float, float, int, float, str, str, str]] = []
    for x_val, y_val, row in zip(xs, ys, pts):
        low_pct = row[7] * 100.0
        upper_pct = row[8] * 100.0
        err_low = max(0.0, y_val - low_pct)

        if upper_pct <= y_cap:
            err_high = max(0.0, upper_pct - y_val)
            ax.errorbar(
                [x_val],
                [y_val],
                yerr=[[err_low], [err_high]],
                fmt="none",
                ecolor=color,
                capsize=3.0,
                elinewidth=1.1,
                alpha=0.92,
                zorder=3,
            )
        else:
            # Draw lower bound cap separately so the clipped upper stem ends in an arrow, not a cap
            # Extend the stem to the top of the axis and place an upward arrowhead at y_cap
            if err_low > 0.0:
                ax.errorbar(
                    [x_val],
                    [y_val],
                    yerr=[[err_low], [0.0]],
                    fmt="none",
                    ecolor=color,
                    capsize=3.0,
                    elinewidth=1.1,
                    alpha=0.92,
                    zorder=3,
                )
            else:
                ax.plot(
                    [x_val - 0.055, x_val + 0.055],
                    [y_val, y_val],
                    color=color,
                    linewidth=1.1,
                    alpha=0.92,
                    zorder=3,
                )
            ax.plot(
                [x_val, x_val],
                [y_val, y_cap * 0.965],
                color=color,
                linewidth=1.2,
                alpha=0.92,
                zorder=3,
            )
            ax.annotate(
                "",
                xy=(x_val, y_cap),
                xytext=(x_val, y_cap * 0.90),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", color=color, lw=1.2),
                annotation_clip=False,
                zorder=4,
            )
            clipped.append((x_val, y_val, int(row[4]), upper_pct, color, row[2], row[0]))

    return clipped


def build_chart(con, sample: bool, mature_loans: int, output_dir: Path) -> Path:
    # Render risk_story_checks.png comparing purpose by score and occupancy by LTV
    # Plot full 95% Wilson error bars, upward arrows for axis-cut intervals, and comparison verdicts
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "risk_story_checks.png"

    purpose_rows = con.execute(
        """
        SELECT score_band, score_band_order, loan_purpose, loan_purpose_label,
               mature_loans, bad_loans, bad_rate, ci_lower_95, ci_upper_95
        FROM story_purpose_by_score
        ORDER BY score_band_order, loan_purpose
        """
    ).fetchall()
    occupancy_rows = con.execute(
        """
        SELECT ltv_band, ltv_band_order, occupancy, occupancy_label,
               mature_loans, bad_loans, bad_rate, ci_lower_95, ci_upper_95
        FROM story_occupancy_by_ltv
        ORDER BY ltv_band_order, occupancy
        """
    ).fetchall()
    comp_rows = con.execute(
        """
        SELECT dimension, comparison, overall_gap, comparable_bands, total_bands, verdict, group_a, group_b
        FROM story_comparisons
        """
    ).fetchall()
    verdict_map = {(r[0], r[6], r[7]): r for r in comp_rows}

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15.4, 6.8))
    fig.patch.set_facecolor("white")

    # Configure left panel: loan purpose bad rates across credit score bands
    # Cap y-axis using cells with n >= 30 and mark every clipped cell with an arrow and upper bound
    ax_left.set_facecolor("white")
    score_bands = [
        b
        for b, _ in SCORE_BANDS
        if any(r[0] == b for r in purpose_rows)
    ]
    score_x = {b: idx for idx, b in enumerate(score_bands)}
    purpose_styles = [
        ("C", "Cash-out refinance (C)", "#c0392b", "o", -0.14),
        ("P", "Purchase (P)", "#1f4e79", "s", 0.0),
        ("R", "Rate-term refinance (R)", "#1b9e77", "^", 0.14),
    ]

    well_sized_left = [
        r[8] * 100.0 for r in purpose_rows if r[2] in ("C", "P", "R") and r[4] >= 30
    ]
    left_y_cap = max(max(well_sized_left, default=12.0) * 1.18, 6.0)
    label_bg = dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none", alpha=0.88)

    left_clipped: list[tuple[float, float, int, float, str, str, str]] = []
    for code, label, color, marker, offset in purpose_styles:
        pts = [r for r in purpose_rows if r[2] == code]
        left_clipped.extend(
            plot_series_with_clipped_arrows(
                ax_left, pts, score_x, offset, color, marker, label, left_y_cap
            )
        )
        xs = [score_x[r[0]] + offset for r in pts]
        ys = [r[6] * 100.0 for r in pts]
        for x_val, y_val, row in zip(xs, ys, pts):
            band = row[0]
            upper_pct = row[8] * 100.0
            if upper_pct > left_y_cap:
                continue
            if band == "<620":
                va = "bottom" if code != "P" else "top"
                dy = 0.35 if va == "bottom" else -0.45
                dx = -0.05 if code == "C" else (0.08 if code == "R" else 0.0)
                ax_left.text(
                    x_val + dx,
                    y_val + dy,
                    f"{y_val:.1f}%",
                    ha="center",
                    va=va,
                    fontsize=7.6,
                    fontweight="bold" if code in ("C", "P") else "normal",
                    color=color,
                    bbox=label_bg,
                    zorder=4,
                )
            elif band == "620-679" and code == "C":
                ax_left.text(
                    x_val - 0.05,
                    y_val + 0.45,
                    f"{y_val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color=color,
                    bbox=label_bg,
                    zorder=4,
                )
            elif band == "760+" and code in ("C", "P"):
                va = "bottom" if code == "P" else "top"
                dy = 0.55 if code == "P" else -0.40
                ax_left.text(
                    x_val,
                    y_val + dy,
                    f"{y_val:.1f}%",
                    ha="center",
                    va=va,
                    fontsize=7.6,
                    fontweight="bold",
                    color=color,
                    bbox=label_bg,
                    zorder=4,
                )

    # Annotate every axis-cut Wilson interval in Panel A without overlapping adjacent stems
    # Place left-offset clipped labels to the left and right-offset clipped labels to the right
    for idx_clip, (x_val, y_val, n_loans, upper_pct, color, code, band) in enumerate(left_clipped):
        band_center = score_x[band]
        is_right = x_val > band_center
        ha = "left" if is_right else "right"
        x_txt = x_val + (0.08 if is_right else -0.08)
        y_txt = left_y_cap * (0.87 - 0.14 * (idx_clip % 2))
        ax_left.text(
            x_txt,
            y_txt,
            f"{code}: {y_val:.0f}% (n={n_loans})\ninterval to {upper_pct:.1f}%",
            ha=ha,
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=color,
            bbox=label_bg,
            zorder=5,
        )

    ax_left.set_xticks(range(len(score_bands)))
    ax_left.set_xticklabels(score_bands, fontsize=9.0)
    ax_left.set_xlim(-0.5, len(score_bands) - 0.15 if left_clipped else len(score_bands) - 0.5)
    ax_left.set_xlabel("Origination credit score band", fontsize=9.5, color="#222222")
    ax_left.set_ylabel("Provisional 24-month bad rate (%)", fontsize=9.5, color="#222222")
    ax_left.set_ylim(-0.7, left_y_cap)
    # Whole-percent ticks so the axis labels match the plotted values
    ax_left.yaxis.set_major_locator(mtick.MaxNLocator(integer=True))
    ax_left.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_left.grid(axis="y", color="#eeeeee", linewidth=0.8, zorder=0)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.set_title(
        "A. Loan purpose within credit score bands",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        color="#1a1a1a",
        pad=8,
    )
    ax_left.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 0.99),
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=8.1,
    )

    c_vs_p = verdict_map[("loan_purpose", "C", "P")]
    r_vs_p = verdict_map[("loan_purpose", "R", "P")]
    left_callout = (
        f"Verdicts across {c_vs_p[3]} comparable bands:\n"
        f"• Cash-out vs Purchase: {c_vs_p[5].upper()} ({c_vs_p[2] * 100:+.2f}pp overall)\n"
        f"• Rate-term vs Purchase: {r_vs_p[5].upper()} ({r_vs_p[2] * 100:+.2f}pp overall)"
    )
    ax_left.text(
        0.48,
        0.74,
        left_callout,
        transform=ax_left.transAxes,
        ha="center",
        va="top",
        fontsize=7.8,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fafafa", edgecolor="#cccccc"),
        zorder=5,
    )

    # Configure right panel: occupancy bad rates across original LTV bands
    # Cap y-axis using cells with n >= 30 and mark every clipped interval with an arrow and bound
    ax_right.set_facecolor("white")
    ltv_bands = [
        b
        for b, _ in LTV_BANDS
        if any(r[0] == b for r in occupancy_rows)
    ]
    ltv_x = {b: idx for idx, b in enumerate(ltv_bands)}
    occ_styles = [
        ("I", "Investor (I)", "#c0392b", "o", -0.14),
        ("P", "Owner-occupied (P)", "#1f4e79", "s", 0.0),
        ("S", "Second home (S)", "#6a51a3", "^", 0.14),
    ]

    well_sized_upper = [
        r[8] * 100.0 for r in occupancy_rows if r[4] >= 30
    ]
    right_y_cap = max(max(well_sized_upper, default=10.0) * 1.22, 8.0)

    right_clipped: list[tuple[float, float, int, float, str, str, str]] = []
    for code, label, color, marker, offset in occ_styles:
        pts = [r for r in occupancy_rows if r[2] == code]
        right_clipped.extend(
            plot_series_with_clipped_arrows(
                ax_right, pts, ltv_x, offset, color, marker, label, right_y_cap
            )
        )
        xs = [ltv_x[r[0]] + offset for r in pts]
        ys = [r[6] * 100.0 for r in pts]
        for x_val, y_val, row in zip(xs, ys, pts):
            upper_pct = row[8] * 100.0
            if upper_pct > right_y_cap:
                continue
            if code in ("I", "P") or row[0] == "80-90":
                va = "bottom" if code == "I" else "top"
                dy = 0.28 if va == "bottom" else -0.40
                ax_right.text(
                    x_val,
                    y_val + dy,
                    f"{y_val:.1f}%",
                    ha="center",
                    va=va,
                    fontsize=7.6,
                    fontweight="bold" if code in ("I", "P") else "normal",
                    color=color,
                    bbox=label_bg,
                    zorder=4,
                )

    for idx_clip, (x_val, y_val, n_loans, upper_pct, color, code, band) in enumerate(right_clipped):
        band_center = ltv_x[band]
        is_right = x_val >= band_center
        ha = "left" if is_right else "right"
        x_txt = x_val + (0.08 if is_right else -0.08)
        y_txt = right_y_cap * (0.87 - 0.14 * (idx_clip % 2))
        ax_right.text(
            x_txt,
            y_txt,
            f"{y_val:.1f}% (n={n_loans})\ninterval to {upper_pct:.1f}%",
            ha=ha,
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=color,
            bbox=label_bg,
            zorder=5,
        )

    ax_right.set_xticks(range(len(ltv_bands)))
    ax_right.set_xticklabels(ltv_bands, fontsize=9.0)
    ax_right.set_xlim(-0.45, len(ltv_bands) - 0.35)
    ax_right.set_xlabel("Original LTV band (%)", fontsize=9.5, color="#222222")
    ax_right.set_ylabel("Provisional 24-month bad rate (%)", fontsize=9.5, color="#222222")
    ax_right.set_ylim(-0.4, right_y_cap)
    ax_right.yaxis.set_major_locator(mtick.MaxNLocator(integer=True))
    ax_right.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_right.grid(axis="y", color="#eeeeee", linewidth=0.8, zorder=0)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)
    ax_right.set_title(
        "B. Occupancy within original LTV bands",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        color="#1a1a1a",
        pad=8,
    )
    ax_right.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.1)

    i_vs_p = verdict_map[("occupancy", "I", "P")]
    s_vs_p = verdict_map[("occupancy", "S", "P")]
    right_callout = (
        f"Verdicts across comparable bands:\n"
        f"• Investor vs Owner-occ ({i_vs_p[3]}/{i_vs_p[4]}):\n"
        f"  {i_vs_p[5].upper()} ({i_vs_p[2] * 100:+.2f}pp overall)\n"
        f"• Second home vs Owner-occ ({s_vs_p[3]}/{s_vs_p[4]}):\n"
        f"  {s_vs_p[5].upper()} ({s_vs_p[2] * 100:+.2f}pp overall)"
    )
    ax_right.text(
        0.02,
        0.74,
        right_callout,
        transform=ax_right.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fafafa", edgecolor="#cccccc"),
        zorder=5,
    )

    mode_label = "sample" if sample else "full"
    title_str = (
        f"Cash-out vs purchase: {c_vs_p[5]}; investor vs owner-occupied: {i_vs_p[5]} (descriptive association, not causal)"
    )
    fig.suptitle(
        title_str,
        fontsize=12.5,
        fontweight="bold",
        x=0.04,
        y=0.97,
        ha="left",
        color="#1a1a1a",
    )
    fig.text(
        0.04,
        0.925,
        f"Provisional 24-month bad rates (%) with 95% Wilson intervals across {mature_loans:,} mature loans ({mode_label} database; screening only, rerun in step 1.32)",
        fontsize=9.2,
        ha="left",
        color="#555555",
    )

    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.11, wspace=0.20)
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    return png_path


def print_summary(
    sample: bool,
    quarters: list[str],
    pre_scan: dict,
    comparison_rows: list[tuple],
) -> None:
    # Print concise database mode, control totals, and pairwise comparison verdicts
    # Keep stdout compact with no raw table dumps before check lines
    mode = "sample" if sample else "full"
    bad_rate_pct = (
        (pre_scan["mature_bad"] * 100.0 / pre_scan["mature_loans"])
        if pre_scan["mature_loans"] > 0
        else 0.0
    )
    print(f"Database: {mode}")
    print(
        f"Control totals: quarters={len(quarters)}, loans={pre_scan['loans_rows']:,}, "
        f"mature_loans={pre_scan['mature_loans']:,}, mature_bad={pre_scan['mature_bad']:,} "
        f"({bad_rate_pct:.2f}%), mature_orig_upb=${pre_scan['mature_upb']:,.2f}"
    )
    for row in comparison_rows:
        print(
            f"Story [{row[0]}]: {row[2]} -> {row[21]} "
            f"(overall={row[13] * 100.0:+.2f}pp, bands={row[16]}+/{row[17]}-/{row[18]}= "
            f"with {row[15]} of {row[14]} bands comparable)"
        )


def main() -> None:
    # Run risk story checks across mature loans, persist tables, validate, and export outputs
    # Wrap database writes, independent checks, and run_log inside one commit-on-pass transaction
    args = parse_args()
    config = settings()
    _ = data_cut_date(config)
    checks = Checks()

    stage_dir = Path(__file__).resolve().parents[1]
    mode_folder = "sample" if args.sample else "full"
    output_dir = stage_dir / "outputs" / mode_folder

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            pre_scan = pre_scan_inputs(con)
            quarters = pre_scan["loan_quarters"]
            purpose_acc, occupancy_acc = collect_band_aggregates(con, quarters)

            purpose_rows = build_purpose_rows(purpose_acc)
            occupancy_rows = build_occupancy_rows(occupancy_acc)
            comparison_rows = build_comparison_rows(purpose_acc, occupancy_acc)

            write_tables(con, purpose_rows, occupancy_rows, comparison_rows)
            print_summary(args.sample, quarters, pre_scan, comparison_rows)
            run_independent_checks(con, pre_scan, checks)
            checks.finish()
            record_run(con, "1.11b", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted table writes if any check fails or an error occurs
            # Keep the database unchanged when validation aborts execution
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)

        p_csv, o_csv, c_csv = export_csvs(con, output_dir)
        png_path = build_chart(con, args.sample, pre_scan["mature_loans"], output_dir)
        print(f"Wrote {p_csv.relative_to(REPO_ROOT)}")
        print(f"Wrote {o_csv.relative_to(REPO_ROOT)}")
        print(f"Wrote {c_csv.relative_to(REPO_ROOT)}")
        print(f"Wrote {png_path.relative_to(REPO_ROOT)}")
    finally:
        # Close the DuckDB connection cleanly so file locks always release
        # Run close inside finally regardless of success or error
        con.close()


if __name__ == "__main__":
    main()
