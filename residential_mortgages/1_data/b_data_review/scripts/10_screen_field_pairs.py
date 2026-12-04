import argparse
import csv
from datetime import date, timedelta
import math
import os
from pathlib import Path
import sys

# Add the repository root to the import path and set a writable matplotlib cache path
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data/tmp/matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np

from residential_mortgages.shared import (
    Checks,
    check_close_to_recompute,
    check_matches_recompute,
    connect,
    record_run,
    settings,
)

EPOCH_DATE = date(1970, 1, 1)
DECILE_PROBS = [i / 10.0 for i in range(1, 10)]
RARE_CATEGORY_SHARE = 0.005
ZERO_CELL_SMOOTHING = 0.5
IV_LEAKAGE_THRESHOLD = 0.5
IV_WEAK_THRESHOLD = 0.02
CORR_HIGH_THRESHOLD = 0.7
VIF_HIGH_THRESHOLD = 10.0
CRAMER_STRONG_THRESHOLD = 0.5
RECONCILIATION_TOL = 1e-8


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database execution
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Screen origination field pairs via WoE/IV, correlations, Cramer's V, and VIF."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def register_view(con) -> None:
    # Step 1.09 runs before step 1.12a rebuilds field_leakage, so on a first full run the register still has its
    # delivered layout (field_name, source_object, field_class); read either layout through one temp view
    cols = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'field_leakage'").fetchall()}
    if "field" in cols:
        con.execute('CREATE OR REPLACE TEMP VIEW leakage_register AS '
                    'SELECT field, "table", class, usable_as_feature FROM field_leakage')
    else:
        con.execute("""CREATE OR REPLACE TEMP VIEW leakage_register AS
                       SELECT field_name AS field,
                              CASE source_object WHEN 'loans_table' THEN 'loans' ELSE 'loan_months' END AS "table",
                              field_class AS class, usable_as_feature FROM field_leakage""")


def load_origination_fields(con) -> dict[str, list[str]]:
    # Read usable origination fields from the leakage register and split them by SQL type
    # The register is the single allowlist, so a field quarantined there is never screened
    register_view(con)
    rows = con.execute(
        """
        SELECT d.field, c.data_type
        FROM leakage_register d
        JOIN information_schema.columns c
          ON c.table_name = 'loans' AND c.column_name = d.field AND c.table_schema = 'main'
        WHERE d."table" = 'loans' AND d.class = 'origination' AND d.usable_as_feature
        ORDER BY c.ordinal_position
        """
    ).fetchall()
    numeric_fields = [f for f, t in rows if "DATE" not in t.upper() and "VARCHAR" not in t.upper()]
    date_fields = [f for f, t in rows if "DATE" in t.upper()]
    categorical_fields = [f for f, t in rows if "VARCHAR" in t.upper()]
    return {
        "numeric": numeric_fields,
        "date": date_fields,
        "categorical": categorical_fields,
        "all": numeric_fields + date_fields + categorical_fields,
    }


def validate_base_tables(con, fields: dict[str, list[str]]) -> dict:
    # Verify key uniqueness, quarter completeness, and leakage rules before scanning
    # Check loans and provisional_outcome over whole tables once
    loans_row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE loan_id IS NULL),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (WHERE NULLIF(TRIM(acquisition_quarter), '') IS NULL)
        FROM loans
        """
    ).fetchone()

    po_row = con.execute(
        """
        WITH loan_quarters AS (
            SELECT DISTINCT acquisition_quarter
            FROM loans
            WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
        )
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE p.loan_id IS NULL),
            COUNT(DISTINCT p.loan_id),
            COUNT(*) FILTER (WHERE NULLIF(TRIM(p.acquisition_quarter), '') IS NULL),
            COUNT(*) FILTER (
                WHERE NULLIF(TRIM(p.acquisition_quarter), '') IS NOT NULL
                  AND lq.acquisition_quarter IS NULL
            ),
            COUNT(*) FILTER (WHERE p.outcome = 'bad'),
            COUNT(*) FILTER (WHERE p.outcome = 'good')
        FROM provisional_outcome p
        LEFT JOIN loan_quarters lq
          ON p.acquisition_quarter = lq.acquisition_quarter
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

    return {
        "quarters": quarters,
        "loans_total": int(loans_row[0]),
        "loans_null_id": int(loans_row[1]),
        "loans_distinct_id": int(loans_row[2]),
        "loans_blank_quarter": int(loans_row[3]),
        "po_total": int(po_row[0]),
        "po_null_id": int(po_row[1]),
        "po_distinct_id": int(po_row[2]),
        "po_blank_quarter": int(po_row[3]),
        "po_orphan_quarter": int(po_row[4]),
        "mature_bad": int(po_row[5]),
        "mature_good": int(po_row[6]),
        "mature_total": int(po_row[5]) + int(po_row[6]),
        "origination_field_count": len(fields["all"]),
    }


def collect_mature_histograms(
    con, quarters: list[str], fields: dict[str, list[str]]
) -> tuple[dict, dict, dict, dict, dict]:
    # Aggregate mature bad and good counts by field value one acquisition quarter at a time
    # Use GROUPING SETS inside each quarter so full-database memory stays small and bounded
    num_cols = fields["numeric"]
    date_cols = fields["date"]
    cat_cols = fields["categorical"]

    num_hist: dict[str, dict[float, list[int]]] = {c: {} for c in num_cols}
    num_blanks: dict[str, list[int]] = {c: [0, 0] for c in num_cols}
    date_hist: dict[str, dict[int, list[int]]] = {c: {} for c in date_cols}
    date_blanks: dict[str, list[int]] = {c: [0, 0] for c in date_cols}
    cat_hist: dict[str, dict[str, list[int]]] = {c: {} for c in cat_cols}

    # Group columns into compact batches for DuckDB GROUPING SETS queries
    # Batch numeric, date, and categorical groups separately so type casts remain homogeneous
    cat_batches = [cat_cols[i : i + 6] for i in range(0, len(cat_cols), 6)]

    def build_num_query(cols: list[str]) -> str:
        # Construct a GROUPING SETS query for numeric columns cast to DOUBLE
        # Emit column index, cast value, bad count, and good count per distinct value
        col_aliases = [f'CAST(l."{c}" AS DOUBLE) AS v{idx}' for idx, c in enumerate(cols)]
        g_case = (
            "CASE "
            + " ".join(f"WHEN GROUPING(v{idx}) = 0 THEN {idx}" for idx in range(len(cols)))
            + " END"
        )
        v_coalesce = "COALESCE(" + ", ".join(f"v{idx}" for idx in range(len(cols))) + ")"
        g_sets = ", ".join(f"(v{idx})" for idx in range(len(cols)))
        return f"""
            WITH q_data AS (
                SELECT {', '.join(col_aliases)}, p.outcome
                FROM loans l
                LEFT JOIN provisional_outcome p
                  ON l.loan_id = p.loan_id AND p.acquisition_quarter = ?
                WHERE l.acquisition_quarter = ?
            )
            SELECT
                {g_case} AS col_idx,
                {v_coalesce} AS val,
                COUNT(*) FILTER (WHERE outcome = 'bad') AS bad_cnt,
                COUNT(*) FILTER (WHERE outcome = 'good') AS good_cnt,
                COUNT(*) AS all_cnt
            FROM q_data
            GROUP BY GROUPING SETS ({g_sets})
        """

    def build_date_query(cols: list[str]) -> str:
        # Construct a GROUPING SETS query for date columns converted to days since epoch
        # Preserve exact chronological ordering and null counts per date field
        col_aliases = [
            f"DATEDIFF('day', DATE '1970-01-01', l.\"{c}\") AS v{idx}"
            for idx, c in enumerate(cols)
        ]
        g_case = (
            "CASE "
            + " ".join(f"WHEN GROUPING(v{idx}) = 0 THEN {idx}" for idx in range(len(cols)))
            + " END"
        )
        v_coalesce = "COALESCE(" + ", ".join(f"v{idx}" for idx in range(len(cols))) + ")"
        g_sets = ", ".join(f"(v{idx})" for idx in range(len(cols)))
        return f"""
            WITH q_data AS (
                SELECT {', '.join(col_aliases)}, p.outcome
                FROM loans l
                LEFT JOIN provisional_outcome p
                  ON l.loan_id = p.loan_id AND p.acquisition_quarter = ?
                WHERE l.acquisition_quarter = ?
            )
            SELECT
                {g_case} AS col_idx,
                {v_coalesce} AS val,
                COUNT(*) FILTER (WHERE outcome = 'bad') AS bad_cnt,
                COUNT(*) FILTER (WHERE outcome = 'good') AS good_cnt,
                COUNT(*) AS all_cnt
            FROM q_data
            GROUP BY GROUPING SETS ({g_sets})
        """

    def build_cat_query(cols: list[str]) -> str:
        # Construct a GROUPING SETS query for categorical fields normalized with <BLANK>
        # Trim whitespace and map empty strings to <BLANK> before counting outcomes
        col_aliases = [
            f"COALESCE(NULLIF(TRIM(l.\"{c}\"), ''), '<BLANK>') AS v{idx}"
            for idx, c in enumerate(cols)
        ]
        g_case = (
            "CASE "
            + " ".join(f"WHEN GROUPING(v{idx}) = 0 THEN {idx}" for idx in range(len(cols)))
            + " END"
        )
        v_coalesce = "COALESCE(" + ", ".join(f"v{idx}" for idx in range(len(cols))) + ")"
        g_sets = ", ".join(f"(v{idx})" for idx in range(len(cols)))
        return f"""
            WITH q_data AS (
                SELECT {', '.join(col_aliases)}, p.outcome
                FROM loans l
                JOIN provisional_outcome p ON l.loan_id = p.loan_id
                WHERE l.acquisition_quarter = ?
                  AND p.acquisition_quarter = ?
                  AND p.outcome IN ('bad', 'good')
            )
            SELECT
                {g_case} AS col_idx,
                {v_coalesce} AS val,
                COUNT(*) FILTER (WHERE outcome = 'bad') AS bad_cnt,
                COUNT(*) FILTER (WHERE outcome = 'good') AS good_cnt
            FROM q_data
            GROUP BY GROUPING SETS ({g_sets})
        """

    num_sql = build_num_query(num_cols) if num_cols else None
    date_sql = build_date_query(date_cols) if date_cols else None
    cat_sqls = [(batch, build_cat_query(batch)) for batch in cat_batches]

    for quarter in quarters:
        if num_sql is not None:
            for col_idx, val, bad_cnt, good_cnt, all_cnt in con.execute(
                num_sql, [quarter, quarter]
            ).fetchall():
                col = num_cols[int(col_idx)]
                if val is None:
                    num_blanks[col][0] += int(bad_cnt)
                    num_blanks[col][1] += int(good_cnt)
                else:
                    key = float(val)
                    pair = num_hist[col].setdefault(key, [0, 0, 0])
                    pair[0] += int(bad_cnt)
                    pair[1] += int(good_cnt)
                    pair[2] += int(all_cnt)

        if date_sql is not None:
            for col_idx, val, bad_cnt, good_cnt, all_cnt in con.execute(
                date_sql, [quarter, quarter]
            ).fetchall():
                col = date_cols[int(col_idx)]
                if val is None:
                    date_blanks[col][0] += int(bad_cnt)
                    date_blanks[col][1] += int(good_cnt)
                else:
                    key = int(val)
                    pair = date_hist[col].setdefault(key, [0, 0, 0])
                    pair[0] += int(bad_cnt)
                    pair[1] += int(good_cnt)
                    pair[2] += int(all_cnt)

        for batch, sql in cat_sqls:
            for col_idx, val, bad_cnt, good_cnt in con.execute(
                sql, [quarter, quarter]
            ).fetchall():
                col = batch[int(col_idx)]
                pair = cat_hist[col].setdefault(str(val), [0, 0])
                pair[0] += int(bad_cnt)
                pair[1] += int(good_cnt)

    return num_hist, num_blanks, date_hist, date_blanks, cat_hist


def quantiles_from_histogram(hist: dict[float | int, list[int]]) -> list[float]:
    # Compute exact Type-7 deciles matching DuckDB QUANTILE_CONT from a value-count map
    # Counts are all loans (index 2), so cutpoints are full-population deciles, not mature-only
    if not hist:
        return []
    items = sorted(hist.items(), key=lambda pair: pair[0])
    vals = np.array([k for k, _ in items], dtype=float)
    cnts = np.array([v[2] for _, v in items], dtype=np.int64)
    cum = np.cumsum(cnts)
    total = int(cum[-1])
    if total == 0:
        return []
    cuts: list[float] = []
    for prob in DECILE_PROBS:
        pos = prob * (total - 1)
        lo = int(math.floor(pos))
        frac = pos - lo
        hi = min(lo + 1, total - 1)
        v_lo = vals[int(np.searchsorted(cum, lo, side="right"))]
        v_hi = vals[int(np.searchsorted(cum, hi, side="right"))]
        cuts.append(float((1.0 - frac) * v_lo + frac * v_hi))
    return cuts


def format_num_cut(value: float) -> str:
    # Format numeric decile cutpoints concisely without trailing decimal noise
    # Render exact integers cleanly and keep compact general precision for decimals
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6g}"


def format_date_cut(days_since_epoch: float) -> str:
    # Convert epoch-day decile cutpoints back into ISO calendar date strings
    # Round to nearest whole day and offset from 1970-01-01
    return (EPOCH_DATE + timedelta(days=int(round(days_since_epoch)))).isoformat()


def score_woe_bands(
    field: str,
    field_type: str,
    band_entries: list[tuple[int, str, int, int]],
    check_monotonic: bool,
) -> tuple[dict, list[dict]]:
    # Compute band bad rates, smoothed WoE, band IV, total IV, and monotonicity for one field
    # Add 0.5 to zero cells and normalize adjusted counts so IV is guaranteed non-negative
    non_empty = [
        (order, label, bad, good)
        for order, label, bad, good in band_entries
        if (bad + good) > 0
    ]
    adj_bad = [
        float(bad) + (ZERO_CELL_SMOOTHING if bad == 0 else 0.0)
        for _, _, bad, _ in non_empty
    ]
    adj_good = [
        float(good) + (ZERO_CELL_SMOOTHING if good == 0 else 0.0)
        for _, _, _, good in non_empty
    ]
    sum_adj_bad = sum(adj_bad)
    sum_adj_good = sum(adj_good)

    woe_rows: list[dict] = []
    total_iv = 0.0
    total_bad = 0
    total_good = 0

    for (order, label, bad, good), a_b, a_g in zip(non_empty, adj_bad, adj_good):
        loans = bad + good
        total_bad += bad
        total_good += good
        bad_rate = bad / loans
        p_bad = a_b / sum_adj_bad
        p_good = a_g / sum_adj_good
        woe = math.log(p_good / p_bad)
        band_iv = (p_good - p_bad) * woe
        total_iv += band_iv
        woe_rows.append(
            {
                "field": field,
                "band_order": order,
                "band": label,
                "loans": loans,
                "bad": bad,
                "good": good,
                "bad_rate": bad_rate,
                "woe": woe,
                "band_iv": band_iv,
            }
        )

    # Check monotonicity only across ordered non-blank bands when at least two exist
    # Require non-decreasing or non-increasing bad rates across consecutive ordered bands
    monotonic = "no"
    if check_monotonic:
        ordered_rates = [
            row["bad_rate"] for row in woe_rows if row["band"] != "<BLANK>"
        ]
        if len(ordered_rates) >= 2:
            non_dec = all(
                ordered_rates[i] <= ordered_rates[i + 1]
                for i in range(len(ordered_rates) - 1)
            )
            non_inc = all(
                ordered_rates[i] >= ordered_rates[i + 1]
                for i in range(len(ordered_rates) - 1)
            )
            if non_dec or non_inc:
                monotonic = "yes"

    if total_iv > IV_LEAKAGE_THRESHOLD:
        iv_flag = "leakage_check"
    elif total_iv < IV_WEAK_THRESHOLD:
        iv_flag = "weak"
    else:
        iv_flag = "predictive"

    iv_row = {
        "field": field,
        "field_type": field_type,
        "iv": total_iv,
        "bands": len(woe_rows),
        "monotonic": monotonic,
        "iv_flag": iv_flag,
        "mature_loans": total_bad + total_good,
        "bad_loans": total_bad,
        "good_loans": total_good,
    }
    return iv_row, woe_rows


def build_iv_and_woe(
    fields: dict[str, list[str]],
    num_hist: dict,
    num_blanks: dict,
    date_hist: dict,
    date_blanks: dict,
    cat_hist: dict,
    mature_total: int,
) -> tuple[list[dict], list[dict]]:
    # Build field_information_value and field_woe_bands across all origination fields
    # Bin numeric and date fields by deciles and pool categorical values below 0.5% into other
    iv_rows: list[dict] = []
    woe_rows: list[dict] = []

    def bin_ordered_field(
        col: str,
        field_type: str,
        hist: dict,
        blanks: list[int],
        formatter,
    ) -> None:
        # Bin one numeric or date field into deduplicated decile bands plus a blank band
        # Group all non-null values by cutpoint index and compute WoE and IV metrics
        cuts_raw = quantiles_from_histogram(hist)
        cuts = sorted(set(cuts_raw))
        buckets: dict[int, list[int]] = {}
        for val, (bad_cnt, good_cnt, _all_cnt) in hist.items():
            idx = 0
            while idx < len(cuts) and float(val) > cuts[idx]:
                idx += 1
            pair = buckets.setdefault(idx, [0, 0])
            pair[0] += bad_cnt
            pair[1] += good_cnt

        entries: list[tuple[int, str, int, int]] = []
        if not cuts:
            if 0 in buckets:
                b_cnt, g_cnt = buckets[0]
                only_val = formatter(next(iter(hist.keys())))
                entries.append((1, f"01: = {only_val}", b_cnt, g_cnt))
        else:
            for idx in range(len(cuts) + 1):
                if idx not in buckets:
                    continue
                b_cnt, g_cnt = buckets[idx]
                if idx == 0:
                    label = f"{idx + 1:02d}: <= {formatter(cuts[0])}"
                elif idx == len(cuts):
                    label = f"{idx + 1:02d}: > {formatter(cuts[-1])}"
                else:
                    label = f"{idx + 1:02d}: ({formatter(cuts[idx - 1])}, {formatter(cuts[idx])}]"
                entries.append((idx + 1, label, b_cnt, g_cnt))

        if blanks[0] + blanks[1] > 0:
            entries.append((99, "<BLANK>", blanks[0], blanks[1]))

        iv_row, f_woe = score_woe_bands(col, field_type, entries, check_monotonic=True)
        iv_rows.append(iv_row)
        woe_rows.extend(f_woe)

    for col in fields["numeric"]:
        bin_ordered_field(col, "numeric", num_hist[col], num_blanks[col], format_num_cut)

    for col in fields["date"]:
        bin_ordered_field(col, "date", date_hist[col], date_blanks[col], format_date_cut)

    for col in fields["categorical"]:
        counts_map = cat_hist[col]
        threshold = RARE_CATEGORY_SHARE * mature_total
        kept: list[tuple[str, int, int]] = []
        other_bad = 0
        other_good = 0
        blank_pair: tuple[int, int] | None = None

        for val, (bad_cnt, good_cnt) in counts_map.items():
            if val == "<BLANK>":
                blank_pair = (bad_cnt, good_cnt)
            elif (bad_cnt + good_cnt) < threshold:
                other_bad += bad_cnt
                other_good += good_cnt
            else:
                kept.append((val, bad_cnt, good_cnt))

        kept.sort(key=lambda item: (-(item[1] + item[2]), item[0]))
        entries = [
            (idx + 1, val, bad_cnt, good_cnt)
            for idx, (val, bad_cnt, good_cnt) in enumerate(kept)
        ]
        if other_bad + other_good > 0:
            entries.append((98, "other", other_bad, other_good))
        if blank_pair is not None and (blank_pair[0] + blank_pair[1]) > 0:
            entries.append((99, "<BLANK>", blank_pair[0], blank_pair[1]))

        iv_row, f_woe = score_woe_bands(col, "categorical", entries, check_monotonic=False)
        iv_rows.append(iv_row)
        woe_rows.extend(f_woe)

    iv_rows.sort(key=lambda row: (-row["iv"], row["field"]))
    return iv_rows, woe_rows


def build_subset_temp_table(
    con,
    sample: bool,
    quarters: list[str],
    cols: list[str],
    table_name: str,
    as_double: bool,
) -> None:
    # Materialise the correlation subset in a bounded temp table one quarter at a time
    # Join loans against development_subset_loans on full or read all sample loans on sample
    if as_double:
        col_defs = ", ".join(f'"{c}" DOUBLE' for c in cols)
        select_exprs = ", ".join(f'CAST(l."{c}" AS DOUBLE)' for c in cols)
    else:
        col_defs = ", ".join(f'"{c}" VARCHAR' for c in cols)
        select_exprs = ", ".join(
            f"COALESCE(NULLIF(TRIM(l.\"{c}\"), ''), '<BLANK>')" for c in cols
        )

    con.execute(f"CREATE OR REPLACE TEMP TABLE {table_name} ({col_defs})")
    if sample:
        con.execute(f"INSERT INTO {table_name} SELECT {select_exprs} FROM loans l")
    else:
        for quarter in quarters:
            con.execute(
                f"""
                INSERT INTO {table_name}
                SELECT {select_exprs}
                FROM loans l
                JOIN development_subset_loans d ON l.loan_id = d.loan_id
                WHERE l.acquisition_quarter = ?
                """,
                [quarter],
            )


def corr_from_grouped_counts(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float, int]:
    # Compute exact Pearson and tie-averaged Spearman correlations from grouped (x, y, count) arrays
    # Avoid window sorts over millions of rows while matching pairwise scipy/pandas output exactly
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    total_n = float(np.sum(w))
    if total_n <= 1.0:
        return 0.0, 0.0, int(total_n)

    mx = float(np.sum(w * x) / total_n)
    my = float(np.sum(w * y) / total_n)
    dx = x - mx
    dy = y - my
    denom_p = math.sqrt(float(np.sum(w * dx * dx)) * float(np.sum(w * dy * dy)))
    pearson = float(np.sum(w * dx * dy) / denom_p) if denom_p > 0.0 else 0.0

    # Assign exact mid-ranks to each unique value of x and y using weighted cumulative counts
    # Compute Pearson correlation on those mid-ranks to obtain exact tie-corrected Spearman rho
    _, inv_x = np.unique(x, return_inverse=True)
    wx = np.bincount(inv_x, weights=w)
    cx = np.cumsum(wx)
    rx = (cx - wx + (wx + 1.0) / 2.0)[inv_x]

    _, inv_y = np.unique(y, return_inverse=True)
    wy = np.bincount(inv_y, weights=w)
    cy = np.cumsum(wy)
    ry = (cy - wy + (wy + 1.0) / 2.0)[inv_y]

    mean_rank = (total_n + 1.0) / 2.0
    drx = rx - mean_rank
    dry = ry - mean_rank
    denom_s = math.sqrt(float(np.sum(w * drx * drx)) * float(np.sum(w * dry * dry)))
    spearman = float(np.sum(w * drx * dry) / denom_s) if denom_s > 0.0 else 0.0

    pearson = max(-1.0, min(1.0, pearson))
    spearman = max(-1.0, min(1.0, spearman))
    return pearson, spearman, int(total_n)


def compute_numeric_correlations_and_vif(
    con, sample: bool, quarters: list[str], num_cols: list[str]
) -> tuple[list[dict], list[dict], np.ndarray]:
    # Compute pairwise Pearson and Spearman correlations and derive VIF from matrix inversion
    # Build the numeric subset once, aggregate (x, y) frequencies per pair, and invert R
    build_subset_temp_table(
        con, sample, quarters, num_cols, "subset_num", as_double=True
    )

    n_cols = len(num_cols)
    pearson_mat = np.eye(n_cols, dtype=float)
    corr_rows: list[dict] = []

    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            col_a = num_cols[i]
            col_b = num_cols[j]
            # fetchnumpy keeps millions of distinct (x, y) pairs as three arrays, not Python tuples
            grouped = con.execute(
                f"""
                SELECT "{col_a}" AS x, "{col_b}" AS y, COUNT(*) AS w
                FROM subset_num
                WHERE "{col_a}" IS NOT NULL AND "{col_b}" IS NOT NULL
                GROUP BY 1, 2
                """
            ).fetchnumpy()
            pearson_r, spearman_r, n_loans = corr_from_grouped_counts(
                grouped["x"], grouped["y"], grouped["w"]
            )
            pearson_mat[i, j] = pearson_r
            pearson_mat[j, i] = pearson_r
            corr_rows.append(
                {
                    "field_a": col_a,
                    "field_b": col_b,
                    "n_loans": n_loans,
                    "pearson_r": pearson_r,
                    "spearman_r": spearman_r,
                    "high_correlation": (
                        abs(pearson_r) > CORR_HIGH_THRESHOLD
                        or abs(spearman_r) > CORR_HIGH_THRESHOLD
                    ),
                }
            )

    con.execute("DROP TABLE IF EXISTS subset_num")

    corr_rows.sort(
        key=lambda r: (
            -max(abs(r["pearson_r"]), abs(r["spearman_r"])),
            r["field_a"],
            r["field_b"],
        )
    )

    # Invert the Pearson correlation matrix directly when positive definite, else project to PD
    # Guarantee every diagonal VIF is finite and >= 1.0 even under pairwise missingness
    min_eig = float(np.linalg.eigvalsh(pearson_mat).min())
    matrix_source = "pairwise_pearson"
    vif_mat = pearson_mat
    if min_eig <= 1e-8:
        matrix_source = "nearest_pd_pearson"
        eigvals, eigvecs = np.linalg.eigh(pearson_mat)
        eigvals = np.maximum(eigvals, 1e-4)
        pd_mat = eigvecs @ np.diag(eigvals) @ eigvecs.T
        diag_sqrt = np.sqrt(np.diag(pd_mat))
        vif_mat = pd_mat / np.outer(diag_sqrt, diag_sqrt)
        np.fill_diagonal(vif_mat, 1.0)

    inv_mat = np.linalg.inv(vif_mat)
    vifs = np.diag(inv_mat)
    vif_rows: list[dict] = []
    for col, vif_val in zip(num_cols, vifs):
        vif_f = float(vif_val)
        r_sq = 1.0 - (1.0 / vif_f) if vif_f >= 1.0 else 0.0
        vif_rows.append(
            {
                "field": col,
                "vif": vif_f,
                "r_squared": r_sq,
                "high_vif": vif_f > VIF_HIGH_THRESHOLD,
                "matrix_source": matrix_source,
            }
        )
    vif_rows.sort(key=lambda r: (-r["vif"], r["field"]))
    return corr_rows, vif_rows, pearson_mat


def cramers_v_from_contingency(triples: list[tuple[str, str, int]]) -> tuple[float, float, int, int, int]:
    # Calculate chi-square and Cramer's V across a sparse list of (cat_a, cat_b, count) tuples
    # Return 0.0 when either variable is constant so zero-variance fields never divide by zero
    total_n = sum(cnt for _, _, cnt in triples)
    uniq_a = sorted({a for a, _, _ in triples})
    uniq_b = sorted({b for _, b, _ in triples})
    r = len(uniq_a)
    c = len(uniq_b)
    if total_n == 0 or r <= 1 or c <= 1:
        return 0.0, 0.0, r, c, total_n

    idx_a = {val: idx for idx, val in enumerate(uniq_a)}
    idx_b = {val: idx for idx, val in enumerate(uniq_b)}
    mat = np.zeros((r, c), dtype=float)
    for a, b, cnt in triples:
        mat[idx_a[a], idx_b[b]] += cnt

    row_sums = mat.sum(axis=1, keepdims=True)
    col_sums = mat.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / float(total_n)
    chi2 = float(np.sum(((mat - expected) ** 2) / expected))
    denom = float(total_n * min(r - 1, c - 1))
    v = math.sqrt(max(0.0, chi2 / denom)) if denom > 0.0 else 0.0
    v = min(1.0, max(0.0, v))
    return v, chi2, r, c, total_n


def compute_categorical_associations(
    con, sample: bool, quarters: list[str], cat_cols: list[str]
) -> list[dict]:
    # Compute Cramer's V for every pair of categorical origination fields on the analysis subset
    # Materialise normalized categorical strings once, then aggregate each pair's contingency table
    build_subset_temp_table(
        con, sample, quarters, cat_cols, "subset_cat", as_double=False
    )

    assoc_rows: list[dict] = []
    n_cols = len(cat_cols)
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            col_a = cat_cols[i]
            col_b = cat_cols[j]
            triples = con.execute(
                f"""
                SELECT "{col_a}", "{col_b}", COUNT(*)
                FROM subset_cat
                GROUP BY 1, 2
                """
            ).fetchall()
            v, chi2, r, c, total_n = cramers_v_from_contingency(triples)
            assoc_rows.append(
                {
                    "field_a": col_a,
                    "field_b": col_b,
                    "n_loans": total_n,
                    "levels_a": r,
                    "levels_b": c,
                    "chi_square": chi2,
                    "cramers_v": v,
                    "strong_association": v > CRAMER_STRONG_THRESHOLD,
                }
            )

    con.execute("DROP TABLE IF EXISTS subset_cat")
    assoc_rows.sort(key=lambda r: (-r["cramers_v"], r["field_a"], r["field_b"]))
    return assoc_rows


def write_database_tables(
    con,
    iv_rows: list[dict],
    woe_rows: list[dict],
    corr_rows: list[dict],
    assoc_rows: list[dict],
    vif_rows: list[dict],
) -> None:
    # Create or replace all five Step 1.09 screening tables inside the open transaction
    # Define explicit DuckDB schemas so reruns are completely idempotent
    con.execute(
        """
        CREATE OR REPLACE TABLE field_information_value (
            field VARCHAR,
            field_type VARCHAR,
            iv DOUBLE,
            bands INTEGER,
            monotonic VARCHAR,
            iv_flag VARCHAR,
            mature_loans BIGINT,
            bad_loans BIGINT,
            good_loans BIGINT
        )
        """
    )
    con.executemany(
        "INSERT INTO field_information_value VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                r["field"],
                r["field_type"],
                r["iv"],
                r["bands"],
                r["monotonic"],
                r["iv_flag"],
                r["mature_loans"],
                r["bad_loans"],
                r["good_loans"],
            )
            for r in iv_rows
        ],
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE field_woe_bands (
            field VARCHAR,
            band_order INTEGER,
            band VARCHAR,
            loans BIGINT,
            bad BIGINT,
            good BIGINT,
            bad_rate DOUBLE,
            woe DOUBLE,
            band_iv DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO field_woe_bands VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                r["field"],
                r["band_order"],
                r["band"],
                r["loans"],
                r["bad"],
                r["good"],
                r["bad_rate"],
                r["woe"],
                r["band_iv"],
            )
            for r in woe_rows
        ],
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE field_correlations (
            field_a VARCHAR,
            field_b VARCHAR,
            n_loans BIGINT,
            pearson_r DOUBLE,
            spearman_r DOUBLE,
            high_correlation BOOLEAN
        )
        """
    )
    con.executemany(
        "INSERT INTO field_correlations VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                r["field_a"],
                r["field_b"],
                r["n_loans"],
                r["pearson_r"],
                r["spearman_r"],
                r["high_correlation"],
            )
            for r in corr_rows
        ],
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE field_association (
            field_a VARCHAR,
            field_b VARCHAR,
            n_loans BIGINT,
            levels_a INTEGER,
            levels_b INTEGER,
            chi_square DOUBLE,
            cramers_v DOUBLE,
            strong_association BOOLEAN
        )
        """
    )
    con.executemany(
        "INSERT INTO field_association VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                r["field_a"],
                r["field_b"],
                r["n_loans"],
                r["levels_a"],
                r["levels_b"],
                r["chi_square"],
                r["cramers_v"],
                r["strong_association"],
            )
            for r in assoc_rows
        ],
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE field_vif (
            field VARCHAR,
            vif DOUBLE,
            r_squared DOUBLE,
            high_vif BOOLEAN,
            matrix_source VARCHAR,
            vif_complete_cases DOUBLE,
            complete_case_loans BIGINT
        )
        """
    )
    con.executemany(
        "INSERT INTO field_vif VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                r["field"],
                r["vif"],
                r["r_squared"],
                r["high_vif"],
                r["matrix_source"],
                r["vif_complete_cases"],
                r["complete_case_loans"],
            )
            for r in vif_rows
        ],
    )


def pair_base(sample: bool) -> str:
    # Loans used for pair statistics: every sample loan, or the development subset on full data
    # Same base as build_subset_temp_table so the recompute checks compare like with like
    if sample:
        return "loans"
    return "loans JOIN development_subset_loans USING (loan_id)"


def complete_case_vif(con, sample: bool, num_cols: list[str]) -> tuple[dict[str, float | None], int]:
    # VIF on loans where every numeric field is present, shown beside the pairwise version
    # Pairwise VIF uses more loans per pair; complete cases use one consistent set of loans
    all_present = " AND ".join(f'"{c}" IS NOT NULL' for c in num_cols)
    pairs = [(i, j) for i in range(len(num_cols)) for j in range(i + 1, len(num_cols))]
    corr_exprs = ", ".join(
        f'CORR(CAST("{num_cols[i]}" AS DOUBLE), CAST("{num_cols[j]}" AS DOUBLE))' for i, j in pairs
    )
    row = con.execute(
        f"SELECT COUNT(*), {corr_exprs} FROM {pair_base(sample)} WHERE {all_present}"
    ).fetchone()
    complete_loans = int(row[0])
    matrix = np.eye(len(num_cols), dtype=float)
    for (i, j), value in zip(pairs, row[1:]):
        matrix[i, j] = matrix[j, i] = float("nan") if value is None else float(value)
    if complete_loans <= len(num_cols) or np.isnan(matrix).any():
        return {col: None for col in num_cols}, complete_loans
    try:
        vifs = np.diag(np.linalg.inv(matrix))
    except np.linalg.LinAlgError:
        return {col: None for col in num_cols}, complete_loans
    return {col: float(v) for col, v in zip(num_cols, vifs)}, complete_loans


def check_against_sql_recompute(con, fields: dict[str, list[str]], sample: bool, checks: Checks) -> None:
    # Recompute every stored pair statistic and WoE band count in plain SQL, apart from the build
    # Fail on any correlation, rank correlation or Cramer's V difference above 1e-9, or any band count difference
    base = pair_base(sample)
    num_cols, date_cols, cat_cols = fields["numeric"], fields["date"], fields["categorical"]

    # Pearson with SQL CORR; Spearman as CORR of mid-ranks (tied values share their average rank)
    pair_sql = " UNION ALL ".join(
        f"""SELECT * FROM (
            WITH p AS (
                SELECT CAST("{a}" AS DOUBLE) AS x, CAST("{b}" AS DOUBLE) AS y
                FROM {base} WHERE "{a}" IS NOT NULL AND "{b}" IS NOT NULL
            ), r AS (
                SELECT x, y,
                       RANK() OVER (ORDER BY x) + (COUNT(*) OVER (PARTITION BY x) - 1) / 2.0 AS rx,
                       RANK() OVER (ORDER BY y) + (COUNT(*) OVER (PARTITION BY y) - 1) / 2.0 AS ry
                FROM p
            )
            SELECT '{a}' AS field_a, '{b}' AS field_b, COUNT(*) AS n_loans,
                   COALESCE(CORR(x, y), 0) AS pearson_r, COALESCE(CORR(rx, ry), 0) AS spearman_r
            FROM r)"""
        for i, a in enumerate(num_cols)
        for b in num_cols[i + 1 :]
    )
    check_close_to_recompute(
        con,
        checks,
        "correlations_match_sql_recompute",
        "SELECT field_a, field_b, n_loans, pearson_r, spearman_r FROM field_correlations",
        pair_sql,
        keys=["field_a", "field_b", "n_loans"],
        values=["pearson_r", "spearman_r"],
    )

    # Cramer's V from a SQL contingency table: chi-square = N * (sum of n_ij^2 / (row_i * col_j) - 1)
    def blank_as_level(col: str) -> str:
        return f"COALESCE(NULLIF(TRIM(\"{col}\"), ''), '<BLANK>')"

    assoc_sql = " UNION ALL ".join(
        f"""SELECT * FROM (
            WITH cell AS (
                SELECT {blank_as_level(a)} AS va, {blank_as_level(b)} AS vb, COUNT(*) AS n
                FROM {base} GROUP BY ALL
            ), ra AS (SELECT va, SUM(n) AS na FROM cell GROUP BY va),
               cb AS (SELECT vb, SUM(n) AS nb FROM cell GROUP BY vb),
               s AS (
                SELECT SUM(cell.n) AS n_loans,
                       (SELECT COUNT(*) FROM ra) AS levels_a, (SELECT COUNT(*) FROM cb) AS levels_b,
                       SUM(cell.n) * (SUM(cell.n * cell.n / (na * nb)) - 1) AS chi_square
                FROM cell JOIN ra USING (va) JOIN cb USING (vb)
            )
            SELECT '{a}' AS field_a, '{b}' AS field_b, n_loans, levels_a, levels_b,
                   CASE WHEN levels_a <= 1 OR levels_b <= 1 THEN 0 ELSE chi_square / n_loans END AS chi_square_per_loan,
                   CASE WHEN levels_a <= 1 OR levels_b <= 1 THEN 0
                        ELSE LEAST(1, SQRT(GREATEST(0, chi_square / (n_loans * LEAST(levels_a - 1, levels_b - 1)))))
                   END AS cramers_v
            FROM s)"""
        for i, a in enumerate(cat_cols)
        for b in cat_cols[i + 1 :]
    )
    check_close_to_recompute(
        con,
        checks,
        "cramers_v_match_sql_recompute",
        "SELECT field_a, field_b, n_loans, levels_a, levels_b, "
        "chi_square / n_loans AS chi_square_per_loan, cramers_v FROM field_association",
        assoc_sql,
        keys=["field_a", "field_b", "n_loans", "levels_a", "levels_b"],
        values=["chi_square_per_loan", "cramers_v"],
    )

    # WoE band counts: decile cuts with QUANTILE_CONT on all loans, then band = 1 + cuts below the value
    mature = "loans l JOIN provisional_outcome p USING (loan_id) WHERE p.outcome IN ('bad', 'good')"
    probs = ", ".join(str(q) for q in DECILE_PROBS)
    ordered_parts = []
    for col in num_cols + date_cols:
        value = (
            f'DATEDIFF(\'day\', DATE \'1970-01-01\', l."{col}")::DOUBLE'
            if col in date_cols
            else f'CAST(l."{col}" AS DOUBLE)'
        )
        ordered_parts.append(
            f"""SELECT * FROM (
                WITH m AS (SELECT {value} AS v, p.outcome FROM {mature}),
                     c AS (SELECT LIST_DISTINCT(QUANTILE_CONT({value}, [{probs}])) AS cuts FROM loans l)
                SELECT '{col}' AS field,
                       CASE WHEN v IS NULL THEN '99'
                            ELSE CAST(1 + COALESCE(LEN(LIST_FILTER(cuts, lambda x: x < v)), 0) AS VARCHAR)
                       END AS band_key,
                       COUNT(*) AS loans, COUNT(*) FILTER (WHERE outcome = 'bad') AS bad,
                       COUNT(*) FILTER (WHERE outcome = 'good') AS good
                FROM m, c GROUP BY ALL)"""
        )
    # Categorical bands: values under 0.5% of mature loans pooled into other, blanks kept apart
    cat_parts = [
        f"""SELECT * FROM (
            WITH m AS (SELECT {blank_as_level(col).replace(chr(34) + col, 'l.' + chr(34) + col)} AS v, p.outcome FROM {mature}),
                 g AS (SELECT v, COUNT(*) AS n, COUNT(*) FILTER (WHERE outcome = 'bad') AS bad,
                              COUNT(*) FILTER (WHERE outcome = 'good') AS good FROM m GROUP BY v)
            SELECT '{col}' AS field,
                   CASE WHEN v = '<BLANK>' THEN '<BLANK>'
                        WHEN n < {RARE_CATEGORY_SHARE} * (SELECT COUNT(*) FROM m) THEN 'other'
                        ELSE v END AS band_key,
                   SUM(n) AS loans, SUM(bad) AS bad, SUM(good) AS good
            FROM g GROUP BY ALL)"""
        for col in cat_cols
    ]
    cat_list = ", ".join(f"'{c}'" for c in cat_cols) or "''"
    check_matches_recompute(
        con,
        checks,
        "woe_band_counts_match_sql_recompute",
        f"""SELECT field, CASE WHEN field IN ({cat_list}) THEN band ELSE CAST(band_order AS VARCHAR) END,
                   loans, bad, good FROM field_woe_bands""",
        " UNION ALL ".join(ordered_parts + cat_parts),
    )


def run_checks(
    con,
    pre_scan: dict,
    fields: dict[str, list[str]],
    sample: bool,
    checks: Checks,
) -> None:
    # Run independent recomputation and invariant checks across all five output tables
    # Emit PASS/FAIL checks plus WARN lines for flagged IV, correlation, and VIF thresholds
    grain_ok = (
        pre_scan["loans_null_id"] == 0
        and pre_scan["loans_blank_quarter"] == 0
        and pre_scan["loans_total"] == pre_scan["loans_distinct_id"]
        and pre_scan["po_null_id"] == 0
        and pre_scan["po_blank_quarter"] == 0
        and pre_scan["po_orphan_quarter"] == 0
        and pre_scan["po_total"] == pre_scan["po_distinct_id"]
        and pre_scan["loans_total"] == pre_scan["po_total"]
    )
    checks.add(
        "loans_and_outcome_grain",
        grain_ok,
        f"loans={pre_scan['loans_total']:,}, provisional_outcome={pre_scan['po_total']:,}, "
        f"mature={pre_scan['mature_total']:,}",
    )

    # Verify that every field used is a usable origination field in the leakage register (never quarantined)
    # Inspect all field columns across all five tables in the active transaction
    quarantined_hits = con.execute(
        """
        WITH used_fields AS (
            SELECT field AS f FROM field_information_value
            UNION ALL
            SELECT field FROM field_woe_bands
            UNION ALL
            SELECT field_a FROM field_correlations
            UNION ALL
            SELECT field_b FROM field_correlations
            UNION ALL
            SELECT field_a FROM field_association
            UNION ALL
            SELECT field_b FROM field_association
            UNION ALL
            SELECT field FROM field_vif
        )
        SELECT COUNT(*)
        FROM used_fields u
        WHERE u.f NOT IN (
            SELECT field FROM leakage_register
            WHERE "table" = 'loans' AND class = 'origination' AND usable_as_feature
        )
        """
    ).fetchone()[0]
    checks.add(
        "no_quarantined_fields",
        quarantined_hits == 0,
        f"fields_not_usable_origination_in_field_leakage={quarantined_hits}, "
        f"origination_fields={pre_scan['origination_field_count']}",
    )

    # Recompute mature loan, bad, and good totals directly from provisional_outcome
    # Confirm every field in field_woe_bands sums exactly to those independent totals
    ind_mature, ind_bad, ind_good = con.execute(
        """
        SELECT
            COUNT(*) FILTER (WHERE outcome IN ('bad', 'good')),
            COUNT(*) FILTER (WHERE outcome = 'bad'),
            COUNT(*) FILTER (WHERE outcome = 'good')
        FROM provisional_outcome
        """
    ).fetchone()
    band_sums = con.execute(
        """
        SELECT field, SUM(loans), SUM(bad), SUM(good)
        FROM field_woe_bands
        GROUP BY field
        """
    ).fetchall()
    bad_field_sums = [
        f
        for f, s_loans, s_bad, s_good in band_sums
        if int(s_loans) != int(ind_mature)
        or int(s_bad) != int(ind_bad)
        or int(s_good) != int(ind_good)
    ]
    checks.add(
        "band_loans_sum_to_mature_loans",
        len(band_sums) == len(fields["all"]) and len(bad_field_sums) == 0,
        f"fields={len(band_sums)}/{len(fields['all'])}, mature={int(ind_mature):,}, "
        f"mismatches={len(bad_field_sums)}",
    )

    # Recompute WoE and IV directly from stored bad and good band counts in field_woe_bands
    # Compare recomputed values against field_woe_bands.woe and field_information_value.iv
    woe_db_rows = con.execute(
        """
        SELECT field, band, loans, bad, good, bad_rate, woe, band_iv
        FROM field_woe_bands
        ORDER BY field, band_order
        """
    ).fetchall()
    iv_db_map = {
        row[0]: float(row[1])
        for row in con.execute("SELECT field, iv FROM field_information_value").fetchall()
    }
    by_field: dict[str, list[tuple]] = {}
    for row in woe_db_rows:
        by_field.setdefault(row[0], []).append(row)

    non_finite_woe = 0
    woe_recompute_max_diff = 0.0
    iv_recompute_max_diff = 0.0
    negative_iv_count = 0

    for f_name, f_rows in by_field.items():
        adj_b = [float(r[3]) + (ZERO_CELL_SMOOTHING if r[3] == 0 else 0.0) for r in f_rows]
        adj_g = [float(r[4]) + (ZERO_CELL_SMOOTHING if r[4] == 0 else 0.0) for r in f_rows]
        tot_b = sum(adj_b)
        tot_g = sum(adj_g)
        recomp_iv = 0.0
        for r, ab, ag in zip(f_rows, adj_b, adj_g):
            stored_woe = float(r[6])
            if not math.isfinite(stored_woe):
                non_finite_woe += 1
            pb = ab / tot_b
            pg = ag / tot_g
            recomp_woe = math.log(pg / pb)
            recomp_iv += (pg - pb) * recomp_woe
            woe_recompute_max_diff = max(woe_recompute_max_diff, abs(stored_woe - recomp_woe))

        stored_iv = iv_db_map[f_name]
        if not math.isfinite(stored_iv) or stored_iv < 0.0:
            negative_iv_count += 1
        iv_recompute_max_diff = max(iv_recompute_max_diff, abs(stored_iv - recomp_iv))

    checks.add(
        "iv_non_negative_and_reconciled",
        negative_iv_count == 0
        and len(iv_db_map) == len(fields["all"])
        and iv_recompute_max_diff < RECONCILIATION_TOL,
        f"fields={len(iv_db_map)}, negative_or_nan={negative_iv_count}, "
        f"max_recompute_diff={iv_recompute_max_diff:.2e}",
    )
    checks.add(
        "every_woe_finite",
        non_finite_woe == 0 and woe_recompute_max_diff < RECONCILIATION_TOL,
        f"bands={len(woe_db_rows)}, non_finite={non_finite_woe}, "
        f"max_recompute_diff={woe_recompute_max_diff:.2e}",
    )

    # Independently verify Pearson correlations for top correlated pairs via native DuckDB CORR
    # Also confirm every Pearson, Spearman, and Cramer's V sits within valid mathematical bounds
    num_cols = fields["numeric"]
    corr_db_rows = con.execute(
        "SELECT field_a, field_b, n_loans, pearson_r, spearman_r FROM field_correlations"
    ).fetchall()
    expected_corr_pairs = len(num_cols) * (len(num_cols) - 1) // 2
    bad_corr_bounds = sum(
        1
        for _, _, _, pr, sr in corr_db_rows
        if not (math.isfinite(pr) and -1.0 <= pr <= 1.0 and math.isfinite(sr) and -1.0 <= sr <= 1.0)
    )

    # Recompute native SQL CORR for the highest-magnitude pair directly from source tables
    # Compare SQL CORR against stored pearson_r without reusing grouped count arrays
    top_pair = max(corr_db_rows, key=lambda r: abs(r[3]))
    if sample:
        sql_corr = con.execute(
            f'SELECT CORR(CAST("{top_pair[0]}" AS DOUBLE), CAST("{top_pair[1]}" AS DOUBLE)) FROM loans'
        ).fetchone()[0]
    else:
        sql_corr = con.execute(
            f"""
            SELECT CORR(CAST(l."{top_pair[0]}" AS DOUBLE), CAST(l."{top_pair[1]}" AS DOUBLE))
            FROM loans l
            JOIN development_subset_loans d ON l.loan_id = d.loan_id
            """
        ).fetchone()[0]
    corr_recompute_diff = abs(float(top_pair[3]) - float(sql_corr))

    assoc_db_rows = con.execute(
        "SELECT field_a, field_b, cramers_v FROM field_association"
    ).fetchall()
    cat_cols = fields["categorical"]
    expected_assoc_pairs = len(cat_cols) * (len(cat_cols) - 1) // 2
    bad_assoc_bounds = sum(
        1
        for _, _, v in assoc_db_rows
        if not (math.isfinite(v) and 0.0 <= v <= 1.0 + 1e-12)
    )
    checks.add(
        "correlations_and_association_valid",
        len(corr_db_rows) == expected_corr_pairs
        and len(assoc_db_rows) == expected_assoc_pairs
        and bad_corr_bounds == 0
        and bad_assoc_bounds == 0
        and corr_recompute_diff < RECONCILIATION_TOL,
        f"numeric_pairs={len(corr_db_rows)}/{expected_corr_pairs}, "
        f"cat_pairs={len(assoc_db_rows)}/{expected_assoc_pairs}, "
        f"top_pair_sql_diff={corr_recompute_diff:.2e}",
    )

    # Reconstruct correlation matrix from field_correlations and check VIF >= 1 and inversion
    # Verify R * inv(R) = I when pairwise_pearson was used directly
    vif_db_rows = con.execute(
        "SELECT field, vif, matrix_source FROM field_vif"
    ).fetchall()
    bad_vif = sum(
        1 for _, v, _ in vif_db_rows if not (math.isfinite(v) and v >= 1.0 - 1e-12)
    )
    idx_map = {c: idx for idx, c in enumerate(num_cols)}
    rebuilt_r = np.eye(len(num_cols), dtype=float)
    for fa, fb, _, pr, _ in corr_db_rows:
        ia, ib = idx_map[fa], idx_map[fb]
        rebuilt_r[ia, ib] = float(pr)
        rebuilt_r[ib, ia] = float(pr)

    vif_reconcile_diff = 0.0
    if vif_db_rows and vif_db_rows[0][2] == "pairwise_pearson":
        rebuilt_inv = np.diag(np.linalg.inv(rebuilt_r))
        stored_map = {f: float(v) for f, v, _ in vif_db_rows}
        for col, rv in zip(num_cols, rebuilt_inv):
            vif_reconcile_diff = max(vif_reconcile_diff, abs(stored_map[col] - float(rv)))

    checks.add(
        "vif_ge_one_and_reconciled",
        len(vif_db_rows) == len(num_cols)
        and bad_vif == 0
        and vif_reconcile_diff < RECONCILIATION_TOL,
        f"fields={len(vif_db_rows)}/{len(num_cols)}, below_one={bad_vif}, "
        f"recompute_diff={vif_reconcile_diff:.2e}",
    )

    # Emit WARN lines for analyst flags requested in Step 1.09
    # Surface IV > 0.5 leakage candidates, IV < 0.02 weak fields, |r| > 0.7 pairs, and VIF > 10
    iv_full_rows = con.execute(
        "SELECT field, iv FROM field_information_value ORDER BY iv DESC, field"
    ).fetchall()
    leakage_iv = [(f, float(v)) for f, v in iv_full_rows if float(v) > IV_LEAKAGE_THRESHOLD]
    weak_iv = [(f, float(v)) for f, v in iv_full_rows if float(v) < IV_WEAK_THRESHOLD]

    if leakage_iv:
        summary = ", ".join(f"{f} ({v:.3f})" for f, v in leakage_iv)
        checks.warn("high_iv_leakage_look", f"{len(leakage_iv)} fields with IV > 0.5: {summary}")
    if weak_iv:
        summary = ", ".join(f"{f} ({v:.3f})" for f, v in weak_iv)
        checks.warn("weak_iv_fields", f"{len(weak_iv)} fields with IV < 0.02: {summary}")

    high_corr_rows = con.execute(
        """
        SELECT field_a, field_b, pearson_r, spearman_r
        FROM field_correlations
        WHERE high_correlation
        ORDER BY GREATEST(ABS(pearson_r), ABS(spearman_r)) DESC
        """
    ).fetchall()
    if high_corr_rows:
        summary = ", ".join(
            f"{a}-{b} (r={pr:+.3f}, rho={sr:+.3f})"
            for a, b, pr, sr in high_corr_rows
        )
        checks.warn(
            "high_correlation_pairs",
            f"{len(high_corr_rows)} pairs with |r| > 0.7: {summary}",
        )

    high_vif_rows = con.execute(
        "SELECT field, vif FROM field_vif WHERE high_vif ORDER BY vif DESC"
    ).fetchall()
    if high_vif_rows:
        summary = ", ".join(f"{f} ({float(v):.2f})" for f, v in high_vif_rows)
        checks.warn(
            "high_vif_fields",
            f"{len(high_vif_rows)} fields with VIF > 10: {summary}",
        )

    check_against_sql_recompute(con, fields, sample, checks)
    checks.finish()


def export_csv(con, query: str, output_path: Path) -> Path:
    # Execute a read query against committed tables and write all rows to CSV
    # Stream header column names followed by ordered rows with UTF-8 encoding
    cursor = con.execute(query)
    headers = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return output_path


def plot_iv_ranking(con, sample: bool, output_path: Path) -> Path:
    # Plot Information Value across all origination fields ranked from highest to lowest
    # Color-code bars by IV threshold bands and add direct labels with weak/leakage cutoffs
    rows = con.execute(
        """
        SELECT field, field_type, iv, bands, monotonic, iv_flag, mature_loans
        FROM field_information_value
        ORDER BY iv ASC, field DESC
        """
    ).fetchall()

    fields = [r[0] for r in rows]
    ivs = [float(r[2]) for r in rows]
    bands = [int(r[3]) for r in rows]
    monos = [r[4] for r in rows]
    flags = [r[5] for r in rows]
    mature_n = int(rows[0][6]) if rows else 0

    color_map = {
        "leakage_check": "#b2182b",
        "predictive": "#2166ac",
        "weak": "#9e9e9e",
    }
    colors = [color_map.get(flag, "#2166ac") for flag in flags]

    fig, ax = plt.subplots(figsize=(10.5, 10.0))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    y_pos = np.arange(len(fields))
    ax.barh(y_pos, ivs, color=colors, height=0.72, edgecolor="none")

    ax.axvline(IV_WEAK_THRESHOLD, color="#666666", linestyle="--", linewidth=1.0, zorder=2)
    ax.axvline(IV_LEAKAGE_THRESHOLD, color="#b2182b", linestyle="--", linewidth=1.1, zorder=2)

    max_iv = max(ivs) if ivs else 1.0
    x_pad = max_iv * 0.014
    for y, iv_val, n_bands, mono in zip(y_pos, ivs, bands, monos):
        mono_tag = " [M]" if mono == "yes" else ""
        ax.text(
            iv_val + x_pad,
            y,
            f"{iv_val:.3f} ({n_bands}b){mono_tag}",
            va="center",
            ha="left",
            fontsize=7.8,
            color="#222222",
        )

    ax.set_ylim(-0.7, len(fields) + 0.6)
    ax.annotate(
        "Weak cutoff (0.02)",
        xy=(IV_WEAK_THRESHOLD, len(fields) - 0.15),
        xytext=(IV_WEAK_THRESHOLD + 0.035, len(fields) + 0.05),
        color="#555555",
        fontsize=8.2,
        va="center",
        ha="left",
        arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.9},
    )
    ax.text(
        IV_LEAKAGE_THRESHOLD + 0.012,
        1.5,
        "Leakage look > 0.50",
        color="#b2182b",
        fontsize=8.3,
        va="bottom",
        ha="left",
        rotation=90,
    )

    legend_handles = [
        Patch(facecolor="#b2182b", label="IV > 0.50 (Leakage look)"),
        Patch(facecolor="#2166ac", label="0.02 <= IV <= 0.50 (Predictive)"),
        Patch(facecolor="#9e9e9e", label="IV < 0.02 (Weak)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=8.3,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(fields, fontsize=8.4, color="#1a1a1a")
    ax.set_xlim(0.0, max(max_iv * 1.18, 0.62))
    ax.set_xlabel("Information Value (IV)", fontsize=9.5, color="#1a1a1a")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.45, color="#cccccc")
    ax.set_axisbelow(True)

    n_leak = sum(1 for v in ivs if v > IV_LEAKAGE_THRESHOLD)
    n_weak = sum(1 for v in ivs if v < IV_WEAK_THRESHOLD)
    top_desc = sorted(zip(fields, ivs), key=lambda x: -x[1])
    top1_f, top1_v = top_desc[0]
    top2_f, top2_v = top_desc[1]
    mode_label = "sample" if sample else "full"

    fig.suptitle(
        f"{top1_f} (IV={top1_v:.2f}) and {top2_f} (IV={top2_v:.2f}) lead; "
        f"{n_leak} fields exceed 0.50 and {n_weak} fall below 0.02",
        fontsize=11.0,
        fontweight="bold",
        x=0.05,
        y=0.975,
        ha="left",
        color="#1a1a1a",
    )
    fig.text(
        0.05,
        0.952,
        f"Provisional 24-month mature loans (N={mature_n:,}, {mode_label}); "
        f"decile bands for numeric/date, 0.5% pooled categories, [M]=monotonic",
        fontsize=8.8,
        ha="left",
        color="#555555",
    )

    fig.subplots_adjust(left=0.26, right=0.96, top=0.92, bottom=0.06)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(
    con, sample: bool, num_cols: list[str], output_path: Path
) -> Path:
    # Plot side-by-side Pearson and Spearman correlation heatmaps with direct cell labels
    # Highlight collinear pairs exceeding |r| > 0.7 with bold cell borders
    rows = con.execute(
        """
        SELECT field_a, field_b, n_loans, pearson_r, spearman_r
        FROM field_correlations
        """
    ).fetchall()
    n = len(num_cols)
    idx_map = {col: idx for idx, col in enumerate(num_cols)}
    pearson_mat = np.eye(n, dtype=float)
    spearman_mat = np.eye(n, dtype=float)
    n_subset = 0
    for fa, fb, n_loans, pr, sr in rows:
        i, j = idx_map[fa], idx_map[fb]
        pearson_mat[i, j] = pearson_mat[j, i] = float(pr)
        spearman_mat[i, j] = spearman_mat[j, i] = float(sr)
        n_subset = max(n_subset, int(n_loans))

    high_pairs = [
        (fa, fb, float(pr), float(sr))
        for fa, fb, _, pr, sr in rows
        if abs(pr) > CORR_HIGH_THRESHOLD or abs(sr) > CORR_HIGH_THRESHOLD
    ]
    high_pairs.sort(key=lambda item: -max(abs(item[2]), abs(item[3])))

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.6), sharey=True)
    fig.patch.set_facecolor("white")
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "corr_div", ["#b2182b", "#f4a582", "#f7f7f7", "#92c5de", "#2166ac"]
    )

    titles = ["Pearson Correlation (Linear)", "Spearman Correlation (Rank)"]
    matrices = [pearson_mat, spearman_mat]

    for ax_idx, (ax, mat, panel_title) in enumerate(zip(axes, matrices, titles)):
        ax.set_facecolor("white")
        im = ax.imshow(mat, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="equal")
        ax.set_xticks(range(n))
        ax.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=8.0, color="#1a1a1a")
        ax.set_yticks(range(n))
        if ax_idx == 0:
            ax.set_yticklabels(num_cols, fontsize=8.2, color="#1a1a1a")
        ax.set_title(panel_title, fontsize=10.0, fontweight="bold", pad=10, color="#1a1a1a")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for i in range(n):
            for j in range(n):
                val = mat[i, j]
                text_color = "#ffffff" if abs(val) >= 0.55 else "#1a1a1a"
                weight = "bold" if (i != j and abs(val) > CORR_HIGH_THRESHOLD) else "normal"
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    fontweight=weight,
                    color=text_color,
                )
                if i != j and abs(val) > CORR_HIGH_THRESHOLD:
                    ax.add_patch(
                        Rectangle(
                            (j - 0.5, i - 0.5),
                            1.0,
                            1.0,
                            fill=False,
                            edgecolor="#111111",
                            linewidth=1.5,
                        )
                    )

    cbar_ax = fig.add_axes([0.92, 0.20, 0.015, 0.62])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Correlation Coefficient", fontsize=9.0, color="#1a1a1a")
    cbar.ax.tick_params(labelsize=8.0)

    if high_pairs:
        top_a, top_b, top_pr, _ = high_pairs[0]
        headline = (
            f"{top_a} vs {top_b} reaches r={top_pr:.2f}; "
            f"{len(high_pairs)} numeric pairs exceed |r| > 0.70 (outlined)"
        )
    else:
        headline = "No numeric origination field pairs exceed |r| > 0.70"

    mode_label = "sample (all loans)" if sample else "full (10% development subset)"
    fig.suptitle(
        headline,
        fontsize=11.5,
        fontweight="bold",
        x=0.04,
        y=0.975,
        ha="left",
        color="#1a1a1a",
    )
    fig.text(
        0.04,
        0.942,
        f"Pairwise correlations among {n} numeric origination fields on {mode_label} (max pair N={n_subset:,})",
        fontsize=9.0,
        ha="left",
        color="#555555",
    )

    fig.subplots_adjust(left=0.14, right=0.90, top=0.86, bottom=0.20, wspace=0.08)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    return output_path


def print_summary(
    sample: bool,
    pre_scan: dict,
    iv_rows: list[dict],
    corr_rows: list[dict],
    assoc_rows: list[dict],
    vif_rows: list[dict],
) -> None:
    # Print concise control totals and counts before check results without dumping tables
    # Surface mode, mature loan counts, pair counts, and flagged field counts
    mode = "sample" if sample else "full"
    n_high_iv = sum(1 for r in iv_rows if r["iv"] > IV_LEAKAGE_THRESHOLD)
    n_weak_iv = sum(1 for r in iv_rows if r["iv"] < IV_WEAK_THRESHOLD)
    n_high_corr = sum(1 for r in corr_rows if r["high_correlation"])
    n_high_vif = sum(1 for r in vif_rows if r["high_vif"])
    print(f"Database: {mode}")
    print(
        f"Control totals: loans={pre_scan['loans_total']:,}, "
        f"mature={pre_scan['mature_total']:,} (bad={pre_scan['mature_bad']:,}, good={pre_scan['mature_good']:,}), "
        f"fields={len(iv_rows)} (IV>0.5={n_high_iv}, IV<0.02={n_weak_iv}), "
        f"corr_pairs={len(corr_rows)} (|r|>0.7={n_high_corr}), "
        f"cat_pairs={len(assoc_rows)}, vif_fields={len(vif_rows)} (VIF>10={n_high_vif})"
    )


def main() -> None:
    # Run origination field screening, validate outputs in one transaction, and export artefacts
    # Roll back uncommitted writes if any check fails and write CSVs and charts after COMMIT
    args = parse_args()
    checks = Checks()
    stage_dir = Path(__file__).resolve().parents[1]
    mode_folder = "sample" if args.sample else "full"
    output_dir = stage_dir / "outputs" / mode_folder

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            fields = load_origination_fields(con)
            pre_scan = validate_base_tables(con, fields)
            quarters = pre_scan["quarters"]

            num_hist, num_blanks, date_hist, date_blanks, cat_hist = (
                collect_mature_histograms(con, quarters, fields)
            )
            iv_rows, woe_rows = build_iv_and_woe(
                fields,
                num_hist,
                num_blanks,
                date_hist,
                date_blanks,
                cat_hist,
                pre_scan["mature_total"],
            )
            corr_rows, vif_rows, _ = compute_numeric_correlations_and_vif(
                con, args.sample, quarters, fields["numeric"]
            )
            cc_vif, cc_loans = complete_case_vif(con, args.sample, fields["numeric"])
            for row in vif_rows:
                row["vif_complete_cases"] = cc_vif[row["field"]]
                row["complete_case_loans"] = cc_loans
            assoc_rows = compute_categorical_associations(
                con, args.sample, quarters, fields["categorical"]
            )

            write_database_tables(
                con, iv_rows, woe_rows, corr_rows, assoc_rows, vif_rows
            )
            print_summary(
                args.sample, pre_scan, iv_rows, corr_rows, assoc_rows, vif_rows
            )
            run_checks(con, pre_scan, fields, args.sample, checks)
            record_run(con, "1.09", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted table writes whenever a check fails or an exception occurs
            # Keep the database state clean so failed runs leave no partial screening tables
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)

        output_dir.mkdir(parents=True, exist_ok=True)
        exported = [
            export_csv(
                con,
                "SELECT * FROM field_information_value ORDER BY iv DESC, field",
                output_dir / "field_information_value.csv",
            ),
            export_csv(
                con,
                "SELECT * FROM field_woe_bands ORDER BY field, band_order, band",
                output_dir / "field_woe_bands.csv",
            ),
            export_csv(
                con,
                "SELECT * FROM field_correlations ORDER BY GREATEST(ABS(pearson_r), ABS(spearman_r)) DESC, field_a, field_b",
                output_dir / "field_correlations.csv",
            ),
            export_csv(
                con,
                "SELECT * FROM field_association ORDER BY cramers_v DESC, field_a, field_b",
                output_dir / "field_association.csv",
            ),
            export_csv(
                con,
                "SELECT * FROM field_vif ORDER BY vif DESC, field",
                output_dir / "field_vif.csv",
            ),
            plot_iv_ranking(
                con, args.sample, output_dir / "information_value_ranking.png"
            ),
            plot_correlation_heatmap(
                con,
                args.sample,
                fields["numeric"],
                output_dir / "correlation_heatmap.png",
            ),
        ]
        for path in exported:
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        # Close the DuckDB connection cleanly so file locks are always released
        # Run close inside finally regardless of success or error
        con.close()


if __name__ == "__main__":
    main()
