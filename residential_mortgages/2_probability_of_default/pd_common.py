from datetime import date
import math
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

from residential_mortgages.shared import settings

ZERO_CELL_SMOOTHING = 0.5
PSI_FLOOR = 0.0001
SCORE_TARGET_POINTS = 600.0
SCORE_TARGET_ODDS = 30.0
SCORE_PDO = 20.0
MAX_FIT_ROWS = 3_000_000
BOOT_DRAWS = 200
BOOT_SEED = 42


def add_months(d: date, months: int) -> date:
    # Shift a first-of-month date by a signed integer number of calendar months
    # Convert to total months since year zero, add offset, and map back to the first of the month
    total = d.year * 12 + (d.month - 1) + int(months)
    return date(total // 12, total % 12 + 1, 1)


def mature_cutoff_date(cut_month: str | None = None, outcome_months: int | None = None) -> date:
    # Return the latest snapshot_month whose full outcome window ends by data_cut_month
    # Read settings defaults when omitted and subtract outcome_months from data_cut_month
    cfg = settings()
    cut_str = cut_month or cfg["data"]["data_cut_month"]
    win_months = int(outcome_months if outcome_months is not None else cfg["windows"]["outcome_months"])
    cut_d = date.fromisoformat(cut_str + "-01")
    return add_months(cut_d, -win_months)


def mature_window_sql(
    col: str = "snapshot_month",
    cut_month: str | None = None,
    outcome_months: int | None = None,
) -> str:
    # Return the DuckDB SQL predicate restricting rows to complete 12-month outcome windows
    # Compare snapshot_month against mature_cutoff_date using a typed DATE literal
    return f"{col} <= DATE '{mature_cutoff_date(cut_month, outcome_months)}'"


def development_cut(con: duckdb.DuckDBPyConnection) -> date:
    # Return the latest snapshot_month in the development train split of model_sample_pd
    # Query MAX(snapshot_month) for split = 'train' and fail fast if missing
    row = con.execute("SELECT MAX(snapshot_month) FROM model_sample_pd WHERE split = 'train'").fetchone()
    if not row or row[0] is None:
        raise ValueError("model_sample_pd contains no train rows to define development_cut")
    val = row[0]
    return val if isinstance(val, date) else date.fromisoformat(str(val)[:10])


def fit_subset_loans_sql(
    con: duckdb.DuckDBPyConnection,
    source_table: str,
    base_where: str,
    sample: bool,
    max_fit_rows: int = MAX_FIT_ROWS,
    loan_col: str = "loan_id",
    stage_table: str = "fit_subset_loans",
) -> tuple[str, str]:
    # Build a deterministic fit-subset filter capped at max_fit_rows using whole loans
    # Apply development_subset_loans and even second-to-last digit on full, then HASH(loan_id) cap if needed
    if sample:
        where_sql = base_where
        n_rows = int(con.execute(f"SELECT COUNT(*) FROM {source_table} WHERE {where_sql}").fetchone()[0])
        if n_rows <= max_fit_rows:
            return where_sql, f"all train rows (sample database, {n_rows:,} rows)"
        note_prefix = f"sample database capped from {n_rows:,}"
    else:
        where_sql = f"({base_where}) AND {loan_col} IN (SELECT loan_id FROM development_subset_loans)"
        sub_cnt = int(con.execute(f"SELECT COUNT(*) FROM {source_table} WHERE {where_sql}").fetchone()[0])
        if sub_cnt <= max_fit_rows:
            return where_sql, f"development_subset_loans ({sub_cnt:,} rows)"
        where_sql = (
            f"({where_sql}) AND SUBSTR({loan_col}, LENGTH({loan_col}) - 1, 1) IN ('0', '2', '4', '6', '8')"
        )
        reduced_cnt = int(con.execute(f"SELECT COUNT(*) FROM {source_table} WHERE {where_sql}").fetchone()[0])
        if reduced_cnt <= max_fit_rows:
            return where_sql, (
                f"development_subset_loans + even second-to-last digit of loan_id "
                f"({reduced_cnt:,} rows; reduced from {sub_cnt:,} > {max_fit_rows:,})"
            )
        note_prefix = (
            f"development_subset_loans + even second-to-last digit ({reduced_cnt:,} rows from {sub_cnt:,}) "
            f"+ HASH({loan_col}) whole-loan cap"
        )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {stage_table} AS
        WITH loan_counts AS (
            SELECT {loan_col} AS loan_id, COUNT(*)::BIGINT AS n_rows
            FROM {source_table}
            WHERE {where_sql}
            GROUP BY 1
        ),
        ordered AS (
            SELECT loan_id,
                   SUM(n_rows) OVER (ORDER BY HASH(loan_id), loan_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_rows
            FROM loan_counts
        )
        SELECT loan_id FROM ordered WHERE cum_rows <= {int(max_fit_rows)}
        """
    )
    capped_cnt = int(
        con.execute(
            f"SELECT COUNT(*) FROM {source_table} WHERE ({where_sql}) AND {loan_col} IN (SELECT loan_id FROM {stage_table})"
        ).fetchone()[0]
    )
    return f"({where_sql}) AND {loan_col} IN (SELECT loan_id FROM {stage_table})", f"{note_prefix} -> {capped_cnt:,} rows (<= {max_fit_rows:,})"


def format_cut(value: float) -> str:
    # Format a numeric cutpoint cleanly without trailing decimal noise
    # Render exact integers without decimals and keep compact general precision otherwise
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6g}"


def sql_quote(value: str) -> str:
    # Escape single quotes for safe embedding of categorical literals in DuckDB SQL
    # Double internal single quotes and wrap the result in single quotes
    return "'" + str(value).replace("'", "''") + "'"


def compute_woe_iv(bands: list[dict], smoothing: float = ZERO_CELL_SMOOTHING) -> float:
    # Compute bad rate, smoothed WoE, and IV contribution across a field's bands
    # Add smoothing only to zero-count cells so higher WoE always indicates safer borrowers
    non_empty = [b for b in bands if b["rows"] > 0]
    if not non_empty:
        return 0.0
    adj_bad = []
    adj_good = []
    for b in non_empty:
        bad = int(b["defaults"])
        good = int(b["rows"]) - bad
        adj_bad.append(float(bad) + (smoothing if bad == 0 else 0.0))
        adj_good.append(float(good) + (smoothing if good == 0 else 0.0))
    sum_bad = sum(adj_bad)
    sum_good = sum(adj_good)
    total_iv = 0.0
    for b, a_b, a_g in zip(non_empty, adj_bad, adj_good):
        p_bad = a_b / sum_bad
        p_good = a_g / sum_good
        woe = math.log(p_good / p_bad)
        band_iv = (p_good - p_bad) * woe
        b["bad_rate"] = b["defaults"] / b["rows"]
        b["woe"] = woe
        b["iv_contribution"] = band_iv
        total_iv += band_iv
    return total_iv


def _merge_band_pair(left: dict, right: dict) -> dict:
    # Combine two adjacent numeric bands into one contiguous interval
    # Keep left lower bound, right upper bound, summed counts, and combined blank flag
    return {
        "lower_bound": left["lower_bound"],
        "upper_bound": right["upper_bound"],
        "rows": left["rows"] + right["rows"],
        "defaults": left["defaults"] + right["defaults"],
        "includes_blank": left["includes_blank"] or right["includes_blank"],
    }


def _apply_pava_merge(bands: list[dict], increasing: bool) -> list[dict]:
    # Merge adjacent numeric bands until bad rate is monotone in the chosen direction
    # Scan left to right using pool-adjacent-violators until no adjacent pair violates order
    result = [dict(b) for b in bands]
    changed = True
    while changed and len(result) > 1:
        changed = False
        for idx in range(len(result) - 1):
            r_left = result[idx]["defaults"] / result[idx]["rows"]
            r_right = result[idx + 1]["defaults"] / result[idx + 1]["rows"]
            violates = (r_left > r_right) if increasing else (r_left < r_right)
            if violates:
                merged = _merge_band_pair(result[idx], result[idx + 1])
                result = result[:idx] + [merged] + result[idx + 2 :]
                changed = True
                break
    return result


def coarse_class_numeric(
    cuts: list[float],
    interval_counts: list[tuple[float | None, float | None, int, int]],
    blank_rows: int,
    blank_defaults: int,
    spearman_r: float,
    total_train_rows: int,
    min_band_share: float = 0.05,
    min_band_defaults: int = 10,
    min_blank_share: float = 0.01,
    enforce_monotone: bool = True,
    always_keep_blank: bool = False,
) -> tuple[list[dict], float]:
    # Coarse-class a numeric field into size-compliant contiguous bands with WoE and IV
    # Retain open-ended outer intervals even when empty, merge undersized bins, then run PAVA and blank rules
    del cuts
    total_non_blank = sum(int(rows) for _, _, rows, _ in interval_counts)
    bands = (
        [
            {
                "lower_bound": lo,
                "upper_bound": hi,
                "rows": int(rows),
                "defaults": int(defs),
                "includes_blank": False,
            }
            for lo, hi, rows, defs in interval_counts
        ]
        if total_non_blank > 0
        else []
    )
    min_rows = min_band_share * total_train_rows
    while len(bands) > 1 and any(
        b["rows"] == 0 or b["rows"] < min_rows or b["defaults"] < min_band_defaults for b in bands
    ):
        idx = min(
            (
                i
                for i, b in enumerate(bands)
                if b["rows"] == 0 or b["rows"] < min_rows or b["defaults"] < min_band_defaults
            ),
            key=lambda i: (bands[i]["rows"], bands[i]["defaults"]),
        )
        if idx == 0:
            nbr = 1
        elif idx == len(bands) - 1:
            nbr = idx - 1
        elif bands[idx]["rows"] == 0:
            nbr = idx - 1 if bands[idx - 1]["rows"] <= bands[idx + 1]["rows"] else idx + 1
        else:
            rate_i = bands[idx]["defaults"] / bands[idx]["rows"]
            rate_l = bands[idx - 1]["defaults"] / bands[idx - 1]["rows"] if bands[idx - 1]["rows"] > 0 else rate_i
            rate_r = bands[idx + 1]["defaults"] / bands[idx + 1]["rows"] if bands[idx + 1]["rows"] > 0 else rate_i
            nbr = idx - 1 if abs(rate_l - rate_i) <= abs(rate_r - rate_i) else idx + 1
        a, b_idx = min(idx, nbr), max(idx, nbr)
        bands = bands[:a] + [_merge_band_pair(bands[a], bands[b_idx])] + bands[b_idx + 1 :]

    increasing = (spearman_r or 0.0) >= 0.0
    if enforce_monotone and len(bands) > 1:
        bands = _apply_pava_merge(bands, increasing)

    if blank_rows > 0:
        # Collapse a lone undersized non-blank band with blanks unless blanks must stay standalone
        # Otherwise keep blanks standalone when forced or at or above min_blank_share, else merge by rate
        single_non_blank_undersized = (
            not always_keep_blank
            and len(bands) == 1
            and (bands[0]["rows"] < min_rows or bands[0]["defaults"] < min_band_defaults)
        )
        if single_non_blank_undersized:
            bands[0]["rows"] += int(blank_rows)
            bands[0]["defaults"] += int(blank_defaults)
            bands[0]["includes_blank"] = True
        elif always_keep_blank or blank_rows >= min_blank_share * total_train_rows or not bands:
            bands.append(
                {
                    "lower_bound": None,
                    "upper_bound": None,
                    "rows": int(blank_rows),
                    "defaults": int(blank_defaults),
                    "includes_blank": True,
                }
            )
        else:
            blank_rate = blank_defaults / blank_rows
            nearest = min(
                range(len(bands)),
                key=lambda i: abs(bands[i]["defaults"] / bands[i]["rows"] - blank_rate),
            )
            bands[nearest]["rows"] += int(blank_rows)
            bands[nearest]["defaults"] += int(blank_defaults)
            bands[nearest]["includes_blank"] = True
            if enforce_monotone and len(bands) > 1:
                # Re-verify monotonicity across non-standalone numeric intervals after absorbing rare blanks
                # Merge adjacent violators only while keeping standalone blank unaffected
                bands = _apply_pava_merge(bands, increasing)

    formatted = []
    for order, b in enumerate(bands, start=1):
        lo, hi = b["lower_bound"], b["upper_bound"]
        standalone_blank = lo is None and hi is None and b["includes_blank"]
        if standalone_blank and len(bands) > 1:
            label = "<BLANK>"
        elif standalone_blank:
            label = f"{order:02d}: all values"
        elif lo is None and hi is None:
            label = f"{order:02d}: all non-blank"
        elif lo is None:
            label = f"{order:02d}: <= {format_cut(hi)}"
        elif hi is None:
            label = f"{order:02d}: > {format_cut(lo)}"
        else:
            label = f"{order:02d}: ({format_cut(lo)}, {format_cut(hi)}]"
        if b["includes_blank"] and not standalone_blank:
            label += " (incl. <BLANK>)"
        formatted.append(
            {
                "band_order": order,
                "band_label": label,
                "lower_bound": lo,
                "upper_bound": hi,
                "value_list": None,
                "includes_blank": b["includes_blank"],
                "rows": b["rows"],
                "defaults": b["defaults"],
            }
        )

    total_iv = compute_woe_iv(formatted)
    return formatted, total_iv


def coarse_class_categorical(
    value_counts: list[tuple[str, int, int]],
    blank_rows: int,
    blank_defaults: int,
    total_train_rows: int,
    min_band_share: float = 0.05,
    min_blank_share: float = 0.01,
) -> tuple[list[dict], float]:
    # Coarse-class a categorical field by keeping major values and pooling rare values into other
    # Keep values with at least min_band_share separately and handle blanks via min_blank_share
    min_rows = min_band_share * total_train_rows
    major = [(str(v), int(r), int(d)) for v, r, d in value_counts if r >= min_rows]
    minor = [(str(v), int(r), int(d)) for v, r, d in value_counts if 0 < r < min_rows]

    bands = [
        {
            "band_label": v,
            "values": [v],
            "is_other": False,
            "includes_blank": False,
            "rows": r,
            "defaults": d,
        }
        for v, r, d in sorted(major, key=lambda x: (-x[1], x[0]))
    ]
    if minor:
        bands.append(
            {
                "band_label": "other",
                "values": sorted(v for v, _, _ in minor),
                "is_other": True,
                "includes_blank": False,
                "rows": sum(r for _, r, _ in minor),
                "defaults": sum(d for _, _, d in minor),
            }
        )

    if blank_rows > 0:
        if blank_rows >= min_blank_share * total_train_rows or not bands:
            bands.append(
                {
                    "band_label": "<BLANK>",
                    "values": [],
                    "is_other": False,
                    "includes_blank": True,
                    "rows": int(blank_rows),
                    "defaults": int(blank_defaults),
                }
            )
        else:
            blank_rate = blank_defaults / blank_rows
            nearest = min(
                range(len(bands)),
                key=lambda i: abs(bands[i]["defaults"] / bands[i]["rows"] - blank_rate),
            )
            bands[nearest]["rows"] += int(blank_rows)
            bands[nearest]["defaults"] += int(blank_defaults)
            bands[nearest]["includes_blank"] = True
            bands[nearest]["band_label"] += " (incl. <BLANK>)"

    formatted = []
    for order, b in enumerate(bands, start=1):
        formatted.append(
            {
                "band_order": order,
                "band_label": b["band_label"],
                "lower_bound": None,
                "upper_bound": None,
                "value_list": ", ".join(b["values"]) if b["values"] else None,
                "values": b["values"],
                "is_other": b["is_other"],
                "includes_blank": b["includes_blank"],
                "rows": b["rows"],
                "defaults": b["defaults"],
            }
        )

    total_iv = compute_woe_iv(formatted)
    return formatted, total_iv


def scale_scorecard_points(
    intercept: float,
    coefs: dict[str, float],
    bands_by_field: dict[str, list[dict]],
    target_points: float = SCORE_TARGET_POINTS,
    target_odds: float = SCORE_TARGET_ODDS,
    pdo: float = SCORE_PDO,
) -> tuple[float, float]:
    # Scale logistic regression coefficients and band WoEs into whole scorecard points
    # Compute factor and offset from target odds and PDO, then populate coefficient and points per band
    factor = pdo / math.log(2.0)
    offset = target_points - factor * math.log(target_odds)
    n_fields = len(coefs)
    for field, coef in coefs.items():
        for band in bands_by_field[field]:
            raw_pts = -(coef * band["woe"] + intercept / n_fields) * factor + offset / n_fields
            band["coefficient"] = coef
            band["points"] = int(round(raw_pts))
    return factor, offset


def band_condition_sql(col_expr: str, field_type: str, band: dict, named_values: list[str] | None = None) -> str:
    # Build the DuckDB boolean SQL predicate matching one scorecard band
    # Combine numeric bounds or categorical membership with explicit blank matching when required
    blank_pred = f"({col_expr} IS NULL OR TRIM(CAST({col_expr} AS VARCHAR)) = '')"
    if field_type == "numeric":
        num_blank = f"({col_expr} IS NULL)"
        lo, hi = band["lower_bound"], band["upper_bound"]
        if lo is None and hi is None:
            if band["includes_blank"] and band.get("band_label") == "<BLANK>":
                return num_blank
            if band["includes_blank"]:
                return "TRUE"
            return f"({col_expr} IS NOT NULL)"
        if lo is None:
            cond = f"(CAST({col_expr} AS DOUBLE) <= {repr(float(hi))})"
        elif hi is None:
            cond = f"(CAST({col_expr} AS DOUBLE) > {repr(float(lo))})"
        else:
            cond = f"(CAST({col_expr} AS DOUBLE) > {repr(float(lo))} AND CAST({col_expr} AS DOUBLE) <= {repr(float(hi))})"
        return f"({cond} OR {num_blank})" if band["includes_blank"] else cond

    # Categorical predicate
    is_other = band.get("is_other") or str(band.get("band_label", "")).startswith("other")
    values = band.get("values")
    if values is None:
        raw = band.get("value_list")
        values = [v.strip() for v in raw.split(",")] if raw else []
    clean_val = f"NULLIF(TRIM(CAST({col_expr} AS VARCHAR)), '')"
    if not values and not is_other:
        return blank_pred
    if is_other and named_values:
        quoted = ", ".join(sql_quote(v) for v in named_values)
        cond = f"({clean_val} IS NOT NULL AND {clean_val} NOT IN ({quoted}))"
    elif values:
        quoted = ", ".join(sql_quote(v) for v in values)
        cond = f"({clean_val} IN ({quoted}))"
    else:
        cond = f"({clean_val} IS NOT NULL)"
    return f"({cond} OR {blank_pred})" if band["includes_blank"] else cond


def sql_case_for_field(
    col_expr: str,
    field_type: str,
    bands: list[dict],
    value_key: str = "points",
    include_fallback: bool = True,
) -> str:
    # Build a DuckDB SQL CASE expression mapping a feature column to its WoE, points, or band order
    # Evaluate standalone blank first, then ordered bands, with an optional neutral fallback ELSE
    named_values = []
    if field_type != "numeric":
        for b in bands:
            is_other = b.get("is_other") or str(b.get("band_label", "")).startswith("other")
            if not is_other:
                vals = b.get("values")
                if vals is None:
                    raw = b.get("value_list")
                    vals = [v.strip() for v in raw.split(",")] if raw else []
                named_values.extend(vals)

    ordered = sorted(
        bands,
        key=lambda b: (
            0 if (b["lower_bound"] is None and b["upper_bound"] is None and b["includes_blank"] and b.get("band_label") == "<BLANK>") else 1,
            b["band_order"],
        ),
    )
    clauses = []
    for b in ordered:
        pred = band_condition_sql(col_expr, field_type, b, named_values=named_values)
        val = b[value_key]
        val_sql = str(int(val)) if value_key in ("points", "band_order") else repr(float(val))
        clauses.append(f"WHEN {pred} THEN {val_sql}")

    if include_fallback:
        fallback_band = None
        if field_type != "numeric":
            for b in bands:
                if b.get("is_other") or str(b.get("band_label", "")).startswith("other"):
                    fallback_band = b
                    break
        if fallback_band is None:
            fallback_band = min(bands, key=lambda b: abs(b["woe"]))
        fb_val = fallback_band[value_key]
        fb_sql = str(int(fb_val)) if value_key in ("points", "band_order") else repr(float(fb_val))
        clauses.append(f"ELSE {fb_sql}")

    return "CASE " + " ".join(clauses) + " END"


def sql_match_count_for_field(col_expr: str, field_type: str, bands: list[dict]) -> str:
    # Build a DuckDB SQL expression counting how many explicit bands match each row
    # Sum 1/0 indicators across all bands to prove mutually exclusive and exhaustive coverage
    named_values = []
    if field_type != "numeric":
        for b in bands:
            is_other = b.get("is_other") or str(b.get("band_label", "")).startswith("other")
            if not is_other:
                vals = b.get("values")
                if vals is None:
                    raw = b.get("value_list")
                    vals = [v.strip() for v in raw.split(",")] if raw else []
                named_values.extend(vals)
    terms = [
        f"(CASE WHEN {band_condition_sql(col_expr, field_type, b, named_values=named_values)} THEN 1 ELSE 0 END)"
        for b in bands
    ]
    return "(" + " + ".join(terms) + ")"


def gini_ks_from_grouped_sql(
    con: duckdb.DuckDBPyConnection,
    grouped_sql: str,
    score_col: str = "score",
    bad_col: str = "defaults",
    good_col: str = "goods",
) -> tuple[float, float, float]:
    # Compute AUC, Gini, and KS purely in DuckDB SQL from counts grouped by score
    # Use cumulative window sums over distinct scores ordered ascending so higher scores are safer
    row = con.execute(
        f"""
        WITH g AS (
            SELECT {score_col} AS s,
                   SUM({bad_col})::DOUBLE AS bads,
                   SUM({good_col})::DOUBLE AS goods
            FROM ({grouped_sql})
            GROUP BY 1
        ),
        c AS (
            SELECT s, bads, goods,
                   SUM(bads) OVER () AS total_bads,
                   SUM(goods) OVER () AS total_goods,
                   COALESCE(SUM(goods) OVER (ORDER BY s ASC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0.0) AS goods_below,
                   SUM(bads) OVER (ORDER BY s ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_bads,
                   SUM(goods) OVER (ORDER BY s ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_goods
            FROM g
        )
        SELECT
            1.0 - SUM(bads * (goods_below + 0.5 * goods)) / NULLIF(MAX(total_bads) * MAX(total_goods), 0.0) AS auc,
            MAX(ABS(cum_bads / NULLIF(total_bads, 0.0) - cum_goods / NULLIF(total_goods, 0.0))) AS ks
        FROM c
        """
    ).fetchone()
    auc = float(row[0])
    ks = float(row[1])
    gini = 2.0 * auc - 1.0
    return auc, gini, ks


def compute_psi(
    expected_counts: Iterable[float],
    actual_counts: Iterable[float],
    floor: float = PSI_FLOOR,
) -> float:
    # Compute Population Stability Index between expected and actual band counts
    # Normalize counts to shares with a floor on zeros and sum (actual - expected) * ln(actual / expected)
    exp = [float(x) for x in expected_counts]
    act = [float(x) for x in actual_counts]
    tot_e = sum(exp)
    tot_a = sum(act)
    if tot_e <= 0 or tot_a <= 0:
        return 0.0
    psi = 0.0
    for e, a in zip(exp, act):
        pe = max(e / tot_e, floor)
        pa = max(a / tot_a, floor)
        psi += (pa - pe) * math.log(pa / pe)
    return psi


def test_woe_iv_known() -> tuple[bool, str]:
    # Verify WoE and IV on a hand-made 3-band table including one zero-default cell
    # Compare helper output against exact hand-calculated values within 1e-12
    bands = [
        {"rows": 100, "defaults": 10},
        {"rows": 100, "defaults": 5},
        {"rows": 50, "defaults": 0},
    ]
    iv = compute_woe_iv(bands, smoothing=0.5)
    # Adjusted bads: 10, 5, 0.5 (sum=15.5); goods: 90, 95, 50 (sum=235)
    sb, sg = 15.5, 235.0
    exp_woe = [math.log((90 / sg) / (10 / sb)), math.log((95 / sg) / (5 / sb)), math.log((50 / sg) / (0.5 / sb))]
    exp_iv = sum(((g / sg) - (b / sb)) * w for b, g, w in zip([10, 5, 0.5], [90, 95, 50], exp_woe))
    ok = abs(iv - exp_iv) < 1e-12 and all(abs(b["woe"] - w) < 1e-12 for b, w in zip(bands, exp_woe))
    return ok, f"got_iv={iv:.6f}, expected_iv={exp_iv:.6f}"


def test_monotone_merge_known() -> tuple[bool, str]:
    # Verify numeric coarse classing merges small/non-monotone bands and handles rare blanks
    # Test a decreasing risk profile where a middle spike and small blank must merge cleanly
    intervals = [
        (None, 600.0, 200, 30),
        (600.0, 650.0, 200, 10),
        (650.0, 700.0, 200, 20),
        (700.0, 750.0, 30, 1),
        (750.0, None, 370, 5),
    ]
    bands, iv = coarse_class_numeric(
        [600.0, 650.0, 700.0, 750.0],
        intervals,
        blank_rows=5,
        blank_defaults=0,
        spearman_r=-0.2,
        total_train_rows=1005,
        min_band_share=0.05,
        min_band_defaults=4,
        min_blank_share=0.01,
    )
    rates = [b["bad_rate"] for b in bands]
    monotone = all(rates[i] >= rates[i + 1] for i in range(len(rates) - 1))
    all_large = all(b["rows"] >= 50 and b["defaults"] >= 4 for b in bands)
    total_rows = sum(b["rows"] for b in bands)
    ok = monotone and all_large and total_rows == 1005 and iv > 0
    return ok, f"bands={len(bands)}, total_rows={total_rows}, monotone={monotone}, iv={iv:.4f}"


def test_categorical_binning_known() -> tuple[bool, str]:
    # Verify categorical coarse classing pools rare categories into other and keeps large blanks
    # Test 1,000 rows with two major categories, two rare ones, and a 2% blank group
    bands, iv = coarse_class_categorical(
        [("A", 500, 10), ("B", 450, 15), ("C", 20, 2), ("D", 10, 1)],
        blank_rows=20,
        blank_defaults=2,
        total_train_rows=1000,
        min_band_share=0.05,
        min_blank_share=0.01,
    )
    labels = {b["band_label"] for b in bands}
    ok = labels == {"A", "B", "other", "<BLANK>"} and sum(b["rows"] for b in bands) == 1000 and iv > 0
    return ok, f"labels={sorted(labels)}, iv={iv:.4f}"


def test_score_scaling_known() -> tuple[bool, str]:
    # Verify points scaling hits 600 at 30:1 good:bad odds and increases by 20 per odds doubling
    # Check two synthetic WoE scenarios with exact algebraic log-odds ratios
    # Choose coef=-1, intercept=-ln(30) so at WoE=0 good:bad odds = 30:1 -> 600 pts; at WoE=ln(2) odds = 60:1 -> 620 pts
    bands_by_field = {
        "f1": [{"woe": 0.0}, {"woe": math.log(2.0)}],
    }
    scale_scorecard_points(-math.log(30.0), {"f1": -1.0}, bands_by_field)
    p0 = bands_by_field["f1"][0]["points"]
    p1 = bands_by_field["f1"][1]["points"]
    ok = p0 == 600 and p1 == 620
    return ok, f"at_30_to_1={p0} (exp 600), at_60_to_1={p1} (exp 620)"


def test_sql_case_known() -> tuple[bool, str]:
    # Verify SQL CASE generation in an in-memory DuckDB for numeric and categorical bands
    # Check boundary values, blanks, and unseen categories map to exact expected points
    con = duckdb.connect()
    num_bands = [
        {"band_order": 1, "band_label": "01: <= 700", "lower_bound": None, "upper_bound": 700.0, "value_list": None, "includes_blank": False, "woe": -0.5, "points": 200},
        {"band_order": 2, "band_label": "02: > 700 (incl. <BLANK>)", "lower_bound": 700.0, "upper_bound": None, "value_list": None, "includes_blank": True, "woe": 0.5, "points": 300},
    ]
    cat_bands = [
        {"band_order": 1, "band_label": "P", "lower_bound": None, "upper_bound": None, "value_list": "P", "values": ["P"], "is_other": False, "includes_blank": False, "woe": 0.2, "points": 150},
        {"band_order": 2, "band_label": "other", "lower_bound": None, "upper_bound": None, "value_list": "U", "values": ["U"], "is_other": True, "includes_blank": False, "woe": -0.3, "points": 100},
    ]
    num_sql = sql_case_for_field("score_val", "numeric", num_bands, value_key="points", include_fallback=True)
    cat_sql = sql_case_for_field("purp_val", "categorical", cat_bands, value_key="points", include_fallback=True)
    rows = con.execute(
        f"""
        SELECT score_val, purp_val, ({num_sql}) + ({cat_sql}) AS pts
        FROM (VALUES (680, 'P'), (700, 'P'), (750, 'U'), (NULL, 'Z')) t(score_val, purp_val)
        """
    ).fetchall()
    con.close()
    got = [r[2] for r in rows]
    ok = got == [350, 350, 400, 400]
    return ok, f"got_points={got}, expected=[350, 350, 400, 400]"


def test_gini_ks_sql_known() -> tuple[bool, str]:
    # Verify SQL Gini, AUC, and KS on a tiny hand-made grouped score table
    # Compare against exact hand calculation: 20 bads and 20 goods across 3 scores
    con = duckdb.connect()
    # Score 100: 15 bad, 5 good; Score 200: 5 bad, 5 good; Score 300: 0 bad, 10 good
    # Concordant pairs: 15*(5+10) + 5*10 = 275; Tied pairs: 15*5 + 5*5 = 100
    # AUC = (275 + 0.5*100) / (20*20) = 325 / 400 = 0.8125; Gini = 0.625
    # CDF at 100: bad=15/20=0.75, good=5/20=0.25 -> |0.50|; at 200: bad=1.0, good=0.5 -> |0.50| -> KS = 0.50
    auc, gini, ks = gini_ks_from_grouped_sql(
        con,
        "SELECT * FROM (VALUES (100, 15, 5), (200, 5, 5), (300, 0, 10)) t(score, defaults, goods)",
    )
    con.close()
    ok = abs(auc - 0.8125) < 1e-12 and abs(gini - 0.625) < 1e-12 and abs(ks - 0.50) < 1e-12
    return ok, f"auc={auc:.4f} (exp 0.8125), gini={gini:.4f} (exp 0.6250), ks={ks:.4f} (exp 0.5000)"


def test_psi_known() -> tuple[bool, str]:
    # Verify PSI calculation on a hand-made two-band shift including a zero-count band
    # Compare helper output against exact floored log-ratio sum
    psi = compute_psi([50, 50], [80, 20], floor=0.0001)
    expected = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)
    ok = abs(psi - expected) < 1e-12
    return ok, f"got_psi={psi:.6f}, expected_psi={expected:.6f}"


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Execute all known-answer self-tests for pd_common helpers
    # Return a list of (name, passed, detail) tuples for script validation checks
    tests = [
        ("self_test_woe_iv", test_woe_iv_known),
        ("self_test_monotone_merge", test_monotone_merge_known),
        ("self_test_categorical_binning", test_categorical_binning_known),
        ("self_test_score_scaling", test_score_scaling_known),
        ("self_test_sql_case", test_sql_case_known),
        ("self_test_gini_ks_sql", test_gini_ks_sql_known),
        ("self_test_psi", test_psi_known),
    ]
    return [(name, *fn()) for name, fn in tests]


def grouped_spearman(sorted_vals: np.ndarray, counts: np.ndarray, defaults: np.ndarray) -> float:
    # Compute exact Spearman correlation from sorted distinct values and outcome counts
    # Assign mid-ranks to tied values and binary outcomes without materializing row-level vectors
    del sorted_vals
    total_n = int(counts.sum())
    total_b = int(defaults.sum())
    total_g = total_n - total_b
    if total_n <= 1 or total_b == 0 or total_g == 0:
        return 0.0
    cum = np.concatenate([[0], np.cumsum(counts[:-1])])
    rx = cum + (counts + 1.0) / 2.0
    ry0 = (total_g + 1.0) / 2.0
    ry1 = total_g + (total_b + 1.0) / 2.0
    mean_r = (total_n + 1.0) / 2.0
    cov = np.sum(
        defaults * (rx - mean_r) * (ry1 - mean_r)
        + (counts - defaults) * (rx - mean_r) * (ry0 - mean_r)
    )
    var_x = np.sum(counts * (rx - mean_r) ** 2)
    var_y = total_b * (ry1 - mean_r) ** 2 + total_g * (ry0 - mean_r) ** 2
    denom = math.sqrt(var_x * var_y)
    return float(cov / denom) if denom > 0 else 0.0


def sql_grouped_spearman(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    col_expr: str,
    target_expr: str = "is_default",
    where_sql: str = "TRUE",
) -> float:
    # Compute exact tie-adjusted Spearman correlation in DuckDB SQL without fetching distinct values
    # Group non-null values in SQL, assign cumulative mid-ranks, and return the scalar correlation
    row = con.execute(
        f"""
        WITH g AS (
            SELECT CAST({col_expr} AS DOUBLE) AS v,
                   COUNT(*)::DOUBLE AS n,
                   SUM({target_expr})::DOUBLE AS b
            FROM {table_name}
            WHERE ({where_sql}) AND {col_expr} IS NOT NULL
            GROUP BY 1
        ),
        r AS (
            SELECT n,
                   b,
                   COALESCE(
                       SUM(n) OVER (ORDER BY v ASC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                       0.0
                   ) + (n + 1.0) / 2.0 AS rx,
                   SUM(n) OVER () AS total_n,
                   SUM(b) OVER () AS total_b
            FROM g
        ),
        stats AS (
            SELECT MAX(total_n) AS total_n,
                   MAX(total_b) AS total_b,
                   MAX(total_n - total_b) AS total_g,
                   (MAX(total_n) + 1.0) / 2.0 AS mean_r,
                   (MAX(total_n - total_b) + 1.0) / 2.0 AS ry0,
                   (MAX(total_n - total_b)) + (MAX(total_b) + 1.0) / 2.0 AS ry1
            FROM r
        )
        SELECT CASE
                 WHEN MAX(s.total_n) <= 1.0 OR MAX(s.total_b) <= 0.0 OR MAX(s.total_g) <= 0.0 THEN 0.0
                 ELSE SUM(
                     r.b * (r.rx - s.mean_r) * (s.ry1 - s.mean_r)
                     + (r.n - r.b) * (r.rx - s.mean_r) * (s.ry0 - s.mean_r)
                 ) / NULLIF(
                     SQRT(
                         SUM(r.n * POWER(r.rx - s.mean_r, 2))
                         * (MAX(s.total_b) * POWER(MAX(s.ry1) - MAX(s.mean_r), 2)
                            + MAX(s.total_g) * POWER(MAX(s.ry0) - MAX(s.mean_r), 2))
                     ),
                     0.0
                 )
               END AS rho
        FROM r CROSS JOIN stats s
        """
    ).fetchone()
    return float(row[0]) if row and row[0] is not None else 0.0


def compute_vif(df_woe: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    # Compute Variance Inflation Factors using the exact matrix inverse of the correlation matrix
    # Reject zero-variance, non-finite, or singular correlation matrices by raising ValueError
    if len(cols) <= 1:
        return {c: 1.0 for c in cols}
    arr = df_woe[cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values in VIF feature matrix")
    stds = arr.std(axis=0, ddof=0)
    if np.any(stds <= 1e-12):
        bad = [c for c, s in zip(cols, stds) if s <= 1e-12]
        raise ValueError(f"Zero-variance column(s) in VIF calculation: {bad}")
    corr = np.corrcoef(arr, rowvar=False)
    if not np.all(np.isfinite(corr)) or np.linalg.cond(corr) > 1e12:
        raise ValueError("Singular or ill-conditioned correlation matrix in VIF calculation")
    try:
        inv_corr = np.linalg.inv(corr)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Singular correlation matrix in VIF calculation") from exc
    diag = np.diag(inv_corr)
    if not np.all(np.isfinite(diag)) or np.any(diag < 1.0 - 1e-9):
        raise ValueError("Invalid VIF diagonal entries from correlation inverse")
    return {c: float(diag[i]) for i, c in enumerate(cols)}


def check_logit_fit_valid(model, x_mat: np.ndarray | pd.DataFrame | None = None) -> None:
    # Verify that a fitted statsmodels Logit object converged cleanly with finite parameters and rank
    # Raise ValueError on failed convergence, non-finite estimates, or rank-deficient design matrices
    if x_mat is not None:
        arr = np.asarray(x_mat, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite entries in Logit design matrix")
        if np.linalg.matrix_rank(arr) < arr.shape[1]:
            raise ValueError("Singular (rank-deficient) Logit design matrix")
    retvals = getattr(model, "mle_retvals", None) or {}
    if not bool(retvals.get("converged", False)):
        raise ValueError(f"Logit fit did not converge: {retvals}")
    for attr in ("params", "bse", "pvalues"):
        vals = np.asarray(getattr(model, attr), dtype=float)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Logit fit produced non-finite {attr}")


def select_woe_logit(
    features: list[dict],
    ivs: dict[str, float],
    fit_df: pd.DataFrame,
    candidates: list[str],
    checks,
    max_corr: float = 0.70,
    max_vif: float = 5.0,
    max_pval: float = 0.05,
    min_kept_fields: int = 3,
    cluster_col: str | None = None,
) -> tuple[list[dict], float, dict[str, float]]:
    # Filter candidates by correlation, VIF, sign, and significance, then fit the final Logit model
    # Use loan-clustered standard errors when cluster_col is provided and reject singular or non-converged fits
    field_records = {}
    for m in features:
        f = m["field"]
        iv = ivs[f]
        if f not in candidates:
            field_records[f] = {
                "field": f,
                "iv": iv,
                "kept": False,
                "reason_dropped": "weak",
                "coefficient": None,
                "std_error": None,
                "p_value": None,
                "vif": None,
            }

    kept = list(candidates)
    # Drop correlated pairs (|Pearson r| > max_corr), removing the lower-IV field first
    # Recompute max off-diagonal correlation after each removal until all pairs are at or below threshold
    while len(kept) > 1:
        corr_mat = fit_df[kept].corr().abs().to_numpy(copy=True)
        np.fill_diagonal(corr_mat, 0.0)
        max_r = float(corr_mat.max())
        if max_r <= max_corr:
            break
        idx_i, idx_j = np.unravel_index(np.argmax(corr_mat), corr_mat.shape)
        f_a, f_b = kept[idx_i], kept[idx_j]
        drop_f, keep_f = (f_a, f_b) if ivs[f_a] < ivs[f_b] else (f_b, f_a)
        field_records[drop_f] = {
            "field": drop_f,
            "iv": ivs[drop_f],
            "kept": False,
            "reason_dropped": f"correlated with {keep_f}",
            "coefficient": None,
            "std_error": None,
            "p_value": None,
            "vif": None,
        }
        kept.remove(drop_f)

    # Drop multicollinear fields (VIF > max_vif), removing the lowest-IV offending field first
    # Compute VIF from exact correlation inverse and fail fast if the design is singular
    while len(kept) > 1:
        try:
            vifs = compute_vif(fit_df, kept)
        except ValueError as exc:
            if checks is not None:
                checks.add("fit_design_non_singular", False, str(exc))
                checks.finish()
            raise
        over = [f for f, v in vifs.items() if v > max_vif]
        if not over:
            break
        drop_f = min(over, key=lambda f: ivs[f])
        field_records[drop_f] = {
            "field": drop_f,
            "iv": ivs[drop_f],
            "kept": False,
            "reason_dropped": "VIF",
            "coefficient": None,
            "std_error": None,
            "p_value": None,
            "vif": vifs[drop_f],
        }
        kept.remove(drop_f)

    # Fit logistic regression on WoE features and prune wrong-sign or insignificant fields one at a time
    # Higher WoE means lower risk, so valid P(default) coefficients must be strictly negative with p <= max_pval
    y = fit_df["is_default"].to_numpy(dtype=float)
    groups = fit_df[cluster_col].to_numpy() if cluster_col and cluster_col in fit_df.columns else None
    model = None
    while len(kept) >= min_kept_fields:
        x_mat = sm.add_constant(fit_df[kept], has_constant="add")
        try:
            if np.linalg.matrix_rank(x_mat.to_numpy(dtype=float)) < x_mat.shape[1]:
                raise ValueError("Singular Logit design matrix")
            if groups is not None:
                model = sm.Logit(y, x_mat).fit(disp=False, cov_type="cluster", cov_kwds={"groups": groups})
            else:
                model = sm.Logit(y, x_mat).fit(disp=False)
            check_logit_fit_valid(model, x_mat)
            step_vifs = compute_vif(fit_df, kept)
        except ValueError as exc:
            if checks is not None:
                checks.add("logit_fit_converged_and_non_singular", False, str(exc))
                checks.finish()
            raise
        wrong_sign = [f for f in kept if float(model.params[f]) >= 0.0]
        if wrong_sign:
            drop_f = max(wrong_sign, key=lambda f: float(model.params[f]))
            field_records[drop_f] = {
                "field": drop_f,
                "iv": ivs[drop_f],
                "kept": False,
                "reason_dropped": "wrong sign",
                "coefficient": float(model.params[drop_f]),
                "std_error": float(model.bse[drop_f]),
                "p_value": float(model.pvalues[drop_f]),
                "vif": step_vifs[drop_f],
            }
            kept.remove(drop_f)
            continue
        insig = [f for f in kept if float(model.pvalues[f]) > max_pval]
        if insig:
            drop_f = max(insig, key=lambda f: float(model.pvalues[f]))
            field_records[drop_f] = {
                "field": drop_f,
                "iv": ivs[drop_f],
                "kept": False,
                "reason_dropped": "not significant",
                "coefficient": float(model.params[drop_f]),
                "std_error": float(model.bse[drop_f]),
                "p_value": float(model.pvalues[drop_f]),
                "vif": step_vifs[drop_f],
            }
            kept.remove(drop_f)
            continue
        break

    if len(kept) < min_kept_fields or model is None:
        if checks is not None:
            checks.add(
                "minimum_surviving_fields",
                False,
                f"only {len(kept)} fields survived selection (need at least {min_kept_fields})",
            )
            checks.finish()
        raise ValueError(f"only {len(kept)} fields survived selection (need at least {min_kept_fields})")

    final_vifs = compute_vif(fit_df, kept)
    coefs = {}
    for f in kept:
        coef = float(model.params[f])
        coefs[f] = coef
        field_records[f] = {
            "field": f,
            "iv": ivs[f],
            "kept": True,
            "reason_dropped": None,
            "coefficient": coef,
            "std_error": float(model.bse[f]),
            "p_value": float(model.pvalues[f]),
            "vif": final_vifs[f],
        }

    intercept = float(model.params["const"])
    ordered_records = sorted(
        field_records.values(),
        key=lambda r: (0 if r["kept"] else 1, -(r["iv"] or 0.0), r["field"]),
    )
    return ordered_records, intercept, coefs


def _gini_from_score_counts(bads: np.ndarray, goods: np.ndarray) -> float:
    # Compute Gini = 2*AUC - 1 from score-sorted bad and good arrays
    # Return NaN if either total bads or total goods is zero
    tot_b = float(np.sum(bads))
    tot_g = float(np.sum(goods))
    if tot_b <= 0.0 or tot_g <= 0.0:
        return float("nan")
    goods_below = np.concatenate([[0.0], np.cumsum(goods[:-1])])
    auc = 1.0 - float(np.sum(bads * (goods_below + 0.5 * goods))) / (tot_b * tot_g)
    return 2.0 * auc - 1.0


def loan_bootstrap_gini_ci(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    score_col: str,
    split: str | None = None,
    where_extra: str = "",
    n_boot: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
    constant_score_per_loan: bool = False,
) -> tuple[float, float]:
    # Compute a 95% confidence interval for Gini by resampling whole loans (or clustered DeLong on huge varying sets)
    # Use exact Multinomial equivalence-class bootstrap when each loan has one score, else loan-level resampling
    clauses = []
    if split is not None:
        clauses.append(f"split = '{split}'")
    if where_extra:
        clauses.append(f"({where_extra})")
    where_sql = " AND ".join(clauses) if clauses else "TRUE"

    if constant_score_per_loan:
        # Check whether every loan truly has a single score; if so, Multinomial over (score, bads, goods) is exact
        diff_cnt = int(
            con.execute(
                f"""
                SELECT COUNT(*) FROM (
                    SELECT loan_id FROM {table_name} WHERE {where_sql}
                    GROUP BY 1 HAVING MIN({score_col}) <> MAX({score_col})
                )
                """
            ).fetchone()[0]
        )
        if diff_cnt == 0:
            rows = con.execute(
                f"""
                WITH per_loan AS (
                    SELECT loan_id,
                           MIN({score_col})::DOUBLE AS score,
                           COUNT(*) FILTER (WHERE outcome = 'default')::BIGINT AS bads,
                           COUNT(*) FILTER (WHERE outcome <> 'default')::BIGINT AS goods
                    FROM {table_name}
                    WHERE {where_sql}
                    GROUP BY 1
                )
                SELECT score, bads, goods, COUNT(*)::BIGINT AS n_loans
                FROM per_loan
                GROUP BY 1, 2, 3
                ORDER BY 1, 2, 3
                """
            ).fetchall()
            if not rows:
                return float("nan"), float("nan")
            scores = np.array([r[0] for r in rows], dtype=float)
            bads_p = np.array([r[1] for r in rows], dtype=float)
            goods_p = np.array([r[2] for r in rows], dtype=float)
            cnts_p = np.array([r[3] for r in rows], dtype=np.int64)
            n_loans = int(cnts_p.sum())
            if n_loans == 0 or np.sum(bads_p * cnts_p) == 0 or np.sum(goods_p * cnts_p) == 0:
                return float("nan"), float("nan")
            uniq_scores, inv = np.unique(scores, return_inverse=True)
            n_scores = len(uniq_scores)
            probs = cnts_p.astype(float) / float(n_loans)
            rng = np.random.default_rng(seed)
            boot_ginis = []
            for _ in range(n_boot):
                w = rng.multinomial(n_loans, probs).astype(float)
                b_s = np.bincount(inv, weights=w * bads_p, minlength=n_scores)
                g_s = np.bincount(inv, weights=w * goods_p, minlength=n_scores)
                g_val = _gini_from_score_counts(b_s, g_s)
                if math.isfinite(g_val):
                    boot_ginis.append(g_val)
            if not boot_ginis:
                return float("nan"), float("nan")
            return float(np.percentile(boot_ginis, 2.5)), float(np.percentile(boot_ginis, 97.5))

    n_loans = int(
        con.execute(f"SELECT COUNT(DISTINCT loan_id) FROM {table_name} WHERE {where_sql}").fetchone()[0]
    )
    if n_loans == 0:
        return float("nan"), float("nan")
    if n_loans <= 500_000:
        rows = con.execute(
            f"""
            SELECT loan_id,
                   {score_col}::DOUBLE AS score,
                   COUNT(*) FILTER (WHERE outcome = 'default')::DOUBLE AS bads,
                   COUNT(*) FILTER (WHERE outcome <> 'default')::DOUBLE AS goods
            FROM {table_name}
            WHERE {where_sql}
            GROUP BY 1, 2
            """
        ).fetchall()
        loan_ids = [r[0] for r in rows]
        _, loan_idx = np.unique(loan_ids, return_inverse=True)
        scores = np.array([r[1] for r in rows], dtype=float)
        bads_r = np.array([r[2] for r in rows], dtype=float)
        goods_r = np.array([r[3] for r in rows], dtype=float)
        uniq_scores, score_idx = np.unique(scores, return_inverse=True)
        n_scores = len(uniq_scores)
        rng = np.random.default_rng(seed)
        boot_ginis = []
        for _ in range(n_boot):
            sampled = rng.integers(0, n_loans, size=n_loans)
            loan_w = np.bincount(sampled, minlength=n_loans).astype(float)
            row_w = loan_w[loan_idx]
            b_s = np.bincount(score_idx, weights=row_w * bads_r, minlength=n_scores)
            g_s = np.bincount(score_idx, weights=row_w * goods_r, minlength=n_scores)
            g_val = _gini_from_score_counts(b_s, g_s)
            if math.isfinite(g_val):
                boot_ginis.append(g_val)
        if not boot_ginis:
            return float("nan"), float("nan")
        return float(np.percentile(boot_ginis, 2.5)), float(np.percentile(boot_ginis, 97.5))

    # For very large multi-snapshot sets (>500k loans with varying scores), use SQL loan-clustered DeLong SE
    # Aggregate score-level structural components and cluster variance by loan_id
    res = con.execute(
        f"""
        WITH g AS (
            SELECT {score_col}::DOUBLE AS s,
                   COUNT(*) FILTER (WHERE outcome = 'default')::DOUBLE AS bads,
                   COUNT(*) FILTER (WHERE outcome <> 'default')::DOUBLE AS goods
            FROM {table_name}
            WHERE {where_sql}
            GROUP BY 1
        ),
        tot AS (
            SELECT SUM(bads) AS nb, SUM(goods) AS ng FROM g
        ),
        sc AS (
            SELECT s,
                   (COALESCE(SUM(goods) OVER (ORDER BY s ASC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0.0) + 0.5 * goods)
                     / NULLIF(MAX(t.ng), 0.0) AS g_le_s,
                   (COALESCE(SUM(bads) OVER (ORDER BY s DESC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0.0) + 0.5 * bads)
                     / NULLIF(MAX(t.nb), 0.0) AS b_ge_s
            FROM g CROSS JOIN tot t
        ),
        auc_row AS (
            SELECT 1.0 - SUM(g.bads * sc.g_le_s) / NULLIF(MAX(t.nb), 0.0) AS auc
            FROM g JOIN sc USING (s) CROSS JOIN tot t
        ),
        loan_comp AS (
            SELECT r.loan_id,
                   SUM(CASE WHEN r.outcome = 'default' THEN (1.0 - sc.g_le_s) - a.auc ELSE 0.0 END) AS u_b,
                   SUM(CASE WHEN r.outcome <> 'default' THEN (1.0 - sc.b_ge_s) - a.auc ELSE 0.0 END) AS u_g
            FROM {table_name} r
            JOIN sc ON sc.s = r.{score_col}::DOUBLE
            CROSS JOIN auc_row a
            WHERE {where_sql}
            GROUP BY 1
        )
        SELECT MAX(a.auc) AS auc,
               SQRT(
                   SUM(POWER(u_b / NULLIF(t.nb, 0.0) + u_g / NULLIF(t.ng, 0.0), 2))
               ) AS se_auc
        FROM loan_comp CROSS JOIN tot t CROSS JOIN auc_row a
        """
    ).fetchone()
    if not res or res[0] is None or res[1] is None:
        return float("nan"), float("nan")
    auc_v, se_auc = float(res[0]), float(res[1])
    gini_v = 2.0 * auc_v - 1.0
    half_w = 1.959963984540054 * 2.0 * se_auc
    return max(-1.0, gini_v - half_w), min(1.0, gini_v + half_w)


def load_scorecard_bands(con: duckdb.DuckDBPyConnection, table_name: str) -> dict[str, list[dict]]:
    # Load stored scorecard band definitions from DuckDB into a field-keyed dictionary
    # Parse categorical value_list strings and other/blank flags ready for SQL or Python scoring
    rows = con.execute(
        f"""
        SELECT field, band_order, band_label, lower_bound, upper_bound,
               value_list, includes_blank, woe, points
        FROM {table_name}
        ORDER BY field, band_order
        """
    ).fetchall()
    band_defs: dict[str, list[dict]] = {}
    for field, order, label, lo, hi, val_list, inc_blank, woe, pts in rows:
        band_defs.setdefault(field, []).append(
            {
                "band_order": int(order),
                "band_label": label,
                "lower_bound": lo,
                "upper_bound": hi,
                "value_list": val_list,
                "values": [v.strip() for v in val_list.split(",")] if val_list else [],
                "is_other": str(label).startswith("other"),
                "includes_blank": bool(inc_blank),
                "woe": float(woe),
                "points": int(pts),
            }
        )
    return band_defs


def application_score_sql(
    con: duckdb.DuckDBPyConnection,
    loan_alias: str = "l",
) -> tuple[str, dict[str, list[dict]], dict[str, str], dict[str, str]]:
    # Build the DuckDB SQL expression scoring Step 2.1 application points from loans
    # Apply the same impossible-value nulling and band CASE rules as Step 2.1
    band_defs = load_scorecard_bands(con, "application_scorecard_bands")
    meta_rows = con.execute(
        """
        SELECT c.column_name, c.data_type, f.treatment_note, f.status
        FROM information_schema.columns c
        LEFT JOIN feature_catalogue f
          ON f."table" = 'loans' AND f.field = c.column_name
        WHERE c.table_schema = 'main' AND c.table_name = 'loans'
          AND c.column_name IN (SELECT DISTINCT field FROM application_scorecard_bands)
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
    ftype_map = {}
    expr_map = {}
    for field, dtype, note, status in meta_rows:
        ftype_map[field] = "categorical" if "VARCHAR" in dtype.upper() else "numeric"
        col_ref = f'{loan_alias}."{field}"'
        apply_impossible = field in impossible_rules and (
            (note and "impossible values: treat as blank" in note)
            or status == "not usable"
            or note is None
        )
        if apply_impossible:
            expr_map[field] = f"(CASE WHEN {impossible_rules[field]} THEN NULL ELSE {col_ref} END)"
        else:
            expr_map[field] = col_ref

    terms = [
        sql_case_for_field(
            expr_map[f],
            ftype_map[f],
            band_defs[f],
            value_key="points",
            include_fallback=True,
        )
        for f in sorted(band_defs.keys())
    ]
    score_expr = "(" + " + ".join(f"({t})" for t in terms) + ")::INTEGER"
    return score_expr, band_defs, ftype_map, expr_map


def score_field_python(val, bands: list[dict], field_type: str) -> int:
    # Match one raw field value against stored band definitions in Python
    # Mirror the SQL CASE order including boolean normalization, blanks, and neutral fallback
    if field_type == "numeric":
        if val is None or (isinstance(val, float) and math.isnan(val)):
            for b in bands:
                if b["includes_blank"]:
                    return b["points"]
            return min(bands, key=lambda b: abs(b["woe"]))["points"]
        num = float(val)
        for b in bands:
            if b["lower_bound"] is None and b["upper_bound"] is None and b["band_label"] == "<BLANK>":
                continue
            lo, hi = b["lower_bound"], b["upper_bound"]
            if (lo is None or num > lo) and (hi is None or num <= hi):
                return b["points"]
        return min(bands, key=lambda b: abs(b["woe"]))["points"]

    if val is None:
        sval = None
    elif isinstance(val, bool):
        sval = "true" if val else "false"
    else:
        sval = str(val).strip()
    if not sval:
        for b in bands:
            if b["includes_blank"] and not b["values"] and not b["is_other"]:
                return b["points"]
        for b in bands:
            if b["includes_blank"]:
                return b["points"]
        for b in bands:
            if b["is_other"]:
                return b["points"]
        return min(bands, key=lambda b: abs(b["woe"]))["points"]
    for b in bands:
        if not b["is_other"] and sval in b["values"]:
            return b["points"]
    for b in bands:
        if b["is_other"]:
            return b["points"]
    return min(bands, key=lambda b: abs(b["woe"]))["points"]


def recompute_gini_ks_second_way(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    score_col: str,
    split: str,
    sample: bool,
    where_extra: str = "",
) -> tuple[float, float]:
    # Recompute Gini and KS using a second independent method for validation
    # Use Python Mann-Whitney and array CDFs on sample, and non-window self-join SQL on full
    from scipy.stats import mannwhitneyu

    extra = f" AND ({where_extra})" if where_extra else ""
    if sample:
        arr = con.execute(
            f"SELECT {score_col}, (outcome = 'default')::INT FROM {table_name} WHERE split = ?{extra}",
            [split],
        ).fetchall()
        scores = np.array([r[0] for r in arr], dtype=float)
        y = np.array([r[1] for r in arr], dtype=np.int64)
        goods = scores[y == 0]
        bads = scores[y == 1]
        u_stat, _ = mannwhitneyu(goods, bads, alternative="greater")
        auc2 = float(u_stat) / (len(goods) * len(bads))
        gini2 = 2.0 * auc2 - 1.0
        uniq, inv = np.unique(scores, return_inverse=True)
        bad_counts = np.bincount(inv, weights=y, minlength=len(uniq))
        good_counts = np.bincount(inv, weights=1 - y, minlength=len(uniq))
        ks2 = float(np.max(np.abs(np.cumsum(bad_counts) / len(bads) - np.cumsum(good_counts) / len(goods))))
        return gini2, ks2

    row = con.execute(
        f"""
        WITH g AS (
            SELECT {score_col} AS score,
                   COUNT(*) FILTER (WHERE outcome = 'default')::DOUBLE AS bads,
                   COUNT(*) FILTER (WHERE outcome <> 'default')::DOUBLE AS goods
            FROM {table_name}
            WHERE split = '{split}'{extra}
            GROUP BY 1
        ),
        tot AS (
            SELECT SUM(bads) AS total_bads, SUM(goods) AS total_goods FROM g
        ),
        auc_tbl AS (
            SELECT SUM(
                CASE WHEN gp.score > bp.score THEN 1.0
                     WHEN gp.score = bp.score THEN 0.5
                     ELSE 0.0 END * bp.bads * gp.goods
            ) / NULLIF(MAX(t.total_bads) * MAX(t.total_goods), 0.0) AS auc
            FROM g bp CROSS JOIN g gp CROSS JOIN tot t
        ),
        ks_tbl AS (
            SELECT MAX(ABS(cdf_b - cdf_g)) AS ks
            FROM (
                SELECT a.score,
                       SUM(b.bads) / NULLIF(MAX(t.total_bads), 0.0) AS cdf_b,
                       SUM(b.goods) / NULLIF(MAX(t.total_goods), 0.0) AS cdf_g
                FROM g a
                JOIN g b ON b.score <= a.score
                CROSS JOIN tot t
                GROUP BY a.score
            )
        )
        SELECT 2.0 * auc_tbl.auc - 1.0 AS gini, ks_tbl.ks
        FROM auc_tbl CROSS JOIN ks_tbl
        """
    ).fetchone()
    return float(row[0]), float(row[1])


def test_grouped_spearman_known() -> tuple[bool, str]:
    # Verify grouped_spearman matches scipy.stats.spearmanr on a tied-value binary vector
    # Expand small synthetic value counts and compare both correlation coefficients within 1e-12
    from scipy.stats import spearmanr

    vals = np.array([0.0, 1.0, 2.0])
    cnts = np.array([10, 4, 2])
    defs = np.array([1, 2, 2])
    got = grouped_spearman(vals, cnts, defs)
    x_exp = np.repeat(vals, cnts)
    y_exp = np.array([1] * 1 + [0] * 9 + [1] * 2 + [0] * 2 + [1] * 2 + [0] * 0)
    exp = float(spearmanr(x_exp, y_exp).statistic)
    ok = abs(got - exp) < 1e-12
    return ok, f"got={got:.6f}, exp={exp:.6f}"


def points_from_woe(
    intercept: float,
    coef: float,
    woe: float,
    n_fields: int,
    target_points: float = SCORE_TARGET_POINTS,
    target_odds: float = SCORE_TARGET_ODDS,
    pdo: float = SCORE_PDO,
) -> int:
    # Compute rounded scorecard points for one band from intercept, coefficient, and WoE
    # Use the standard PDO factor and offset split evenly across kept scorecard fields
    factor = pdo / math.log(2.0)
    offset = target_points - factor * math.log(target_odds)
    raw_pts = -(coef * woe + intercept / n_fields) * factor + offset / n_fields
    return int(round(raw_pts))


def coarse_class_numeric_from_sql(
    con: duckdb.DuckDBPyConnection,
    stage_table: str,
    col_expr: str,
    target_col: str,
    total_train_rows: int,
    quantile_probs: list[float] | None = None,
    min_band_share: float = 0.05,
    min_band_defaults: int = 10,
    min_blank_share: float = 0.01,
    enforce_monotone: bool = True,
    always_keep_blank: bool = False,
) -> tuple[list[dict], float, float]:
    # Coarse-class a continuous or recency numeric field purely from SQL quantiles and SQL bin counts
    # Never transfer distinct continuous values to Python; return (bands, iv, spearman_r)
    probs = quantile_probs or [i / 10.0 for i in range(1, 10)]
    cuts_raw = con.execute(
        f"""
        SELECT QUANTILE_CONT(CAST({col_expr} AS DOUBLE), {probs})
        FROM {stage_table}
        WHERE {col_expr} IS NOT NULL
        """
    ).fetchone()[0]
    cuts = sorted({float(c) for c in (cuts_raw or []) if c is not None})
    rho = sql_grouped_spearman(con, stage_table, col_expr, target_col)

    bounds = (
        [(None, cuts[0])]
        + [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
        + [(cuts[-1], None)]
        if cuts
        else [(None, None)]
    )
    if cuts:
        whens = [f"WHEN CAST({col_expr} AS DOUBLE) IS NULL THEN -1"]
        for idx_c, c_val in enumerate(cuts):
            whens.append(f"WHEN CAST({col_expr} AS DOUBLE) <= {repr(float(c_val))} THEN {idx_c}")
        whens.append(f"ELSE {len(cuts)}")
        bin_case = "CASE " + " ".join(whens) + " END"
    else:
        bin_case = f"CASE WHEN {col_expr} IS NULL THEN -1 ELSE 0 END"

    grouped = con.execute(
        f"""
        SELECT {bin_case} AS bin_id,
               COUNT(*)::BIGINT AS n,
               SUM({target_col})::BIGINT AS b
        FROM {stage_table}
        GROUP BY 1
        """
    ).fetchall()
    counts_map = {int(r[0]): (int(r[1]), int(r[2])) for r in grouped}
    blank_rows, blank_defs = counts_map.get(-1, (0, 0))
    intervals = [
        (lo, hi, *counts_map.get(idx_b, (0, 0)))
        for idx_b, (lo, hi) in enumerate(bounds)
    ]
    bands, iv = coarse_class_numeric(
        cuts,
        intervals,
        blank_rows,
        blank_defs,
        rho,
        total_train_rows,
        min_band_share=min_band_share,
        min_band_defaults=min_band_defaults,
        min_blank_share=min_blank_share,
        enforce_monotone=enforce_monotone,
        always_keep_blank=always_keep_blank,
    )
    return bands, iv, rho


def test_recency_blank_kept_known() -> tuple[bool, str]:
    # Verify always_keep_blank=True retains a standalone <BLANK> band even below 1% or when non-blank is tiny
    # Also check that the 5% band rule still measures against all rows
    intervals = [
        (None, 6.0, 200, 20),
        (6.0, None, 150, 10),
    ]
    bands_small, _ = coarse_class_numeric(
        [6.0],
        intervals,
        blank_rows=5,
        blank_defaults=0,
        spearman_r=-0.2,
        total_train_rows=10000,
        min_band_share=0.05,
        min_band_defaults=10,
        min_blank_share=0.01,
        always_keep_blank=True,
    )
    labels = [b["band_label"] for b in bands_small]
    ok = labels == ["01: all non-blank", "<BLANK>"] and sum(b["rows"] for b in bands_small) == 355
    return ok, f"labels={labels}, total={sum(b['rows'] for b in bands_small)}"


def test_points_from_woe_known() -> tuple[bool, str]:
    # Verify points_from_woe reproduces exact algebraic scaling at 600 / 30:1 odds / 20 PDO
    # Check two-field even intercept split at WoE=0 and WoE=ln(2)
    p0 = points_from_woe(-math.log(30.0), -1.0, 0.0, n_fields=2)
    p1 = points_from_woe(-math.log(30.0), -1.0, math.log(2.0), n_fields=2)
    ok = p0 == 300 and p1 == 320
    return ok, f"p0={p0} (exp 300), p1={p1} (exp 320)"


def run_behavioural_self_tests() -> list[tuple[str, bool, str]]:
    # Execute known-answer self-tests for Step 2.2 behavioural scorecard helpers
    # Return (name, passed, detail) tuples without altering Step 2.1's 15-test suite
    tests = [
        ("self_test_recency_blank_kept", test_recency_blank_kept_known),
        ("self_test_points_from_woe", test_points_from_woe_known),
    ]
    return [(name, *fn()) for name, fn in tests]


def test_recompute_gini_ks_known() -> tuple[bool, str]:
    # Verify full-path SQL Gini/KS second-way recompute matches grouped window SQL on a tiny table
    # Compare both methods against exact hand-calculated Gini 0.625 and KS 0.50
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE tmp_scores AS
        SELECT 100 AS s, 'default' AS outcome, 'train' AS split FROM range(15)
        UNION ALL SELECT 100, 'no_default', 'train' FROM range(5)
        UNION ALL SELECT 200, 'default', 'train' FROM range(5)
        UNION ALL SELECT 200, 'no_default', 'train' FROM range(5)
        UNION ALL SELECT 300, 'no_default', 'train' FROM range(10)
        """
    )
    gini_s, ks_s = recompute_gini_ks_second_way(con, "tmp_scores", "s", "train", sample=True)
    gini_f, ks_f = recompute_gini_ks_second_way(con, "tmp_scores", "s", "train", sample=False)
    con.close()
    ok = (
        abs(gini_s - 0.625) < 1e-12
        and abs(ks_s - 0.50) < 1e-12
        and abs(gini_f - 0.625) < 1e-12
        and abs(ks_f - 0.50) < 1e-12
    )
    return ok, f"sample=({gini_s:.4f},{ks_s:.4f}), full=({gini_f:.4f},{ks_f:.4f})"


def test_arrears_no_pava_known() -> tuple[bool, str]:
    # Verify enforce_monotone=False keeps non-monotone 0/1/2+ bands and merges only undersized bands
    # Test both a size-compliant non-monotone 0/1/2+ profile and an undersized 2+ band merging into 1
    non_mono_ok = [
        (None, 0.0, 1000, 20),
        (0.0, 1.0, 200, 60),
        (1.0, None, 100, 20),
    ]
    kept_bands, _ = coarse_class_numeric(
        [0.0, 1.0],
        non_mono_ok,
        blank_rows=0,
        blank_defaults=0,
        spearman_r=0.3,
        total_train_rows=1300,
        min_band_share=0.0,
        min_band_defaults=10,
        min_blank_share=0.01,
        enforce_monotone=False,
    )
    undersized_2plus = [
        (None, 0.0, 1000, 20),
        (0.0, 1.0, 200, 60),
        (1.0, None, 30, 5),
    ]
    merged_bands, _ = coarse_class_numeric(
        [0.0, 1.0],
        undersized_2plus,
        blank_rows=0,
        blank_defaults=0,
        spearman_r=0.3,
        total_train_rows=1230,
        min_band_share=0.0,
        min_band_defaults=10,
        min_blank_share=0.01,
        enforce_monotone=False,
    )
    kept_bounds = [(b["lower_bound"], b["upper_bound"]) for b in kept_bands]
    merged_bounds = [(b["lower_bound"], b["upper_bound"]) for b in merged_bands]
    ok = (
        kept_bounds == [(None, 0.0), (0.0, 1.0), (1.0, None)]
        and merged_bounds == [(None, 0.0), (0.0, None)]
    )
    return ok, f"kept={len(kept_bands)}, merged={len(merged_bands)}"


def test_coarse_class_open_top_known() -> tuple[bool, str]:
    # Verify open outer intervals are preserved so values beyond training extremes land in outermost bands
    # Test the 8,000@1 (1% bad) and 2,000@2 (4% bad) case plus unseen values 3.0 and -1.0 in SQL and Python
    intervals = [
        (None, 1.0, 8000, 80),
        (1.0, 2.0, 2000, 80),
        (2.0, None, 0, 0),
    ]
    bands, _ = coarse_class_numeric(
        [1.0, 2.0],
        intervals,
        blank_rows=0,
        blank_defaults=0,
        spearman_r=0.2,
        total_train_rows=10000,
        min_band_share=0.05,
        min_band_defaults=10,
        min_blank_share=0.01,
    )
    for b in bands:
        b["points"] = 100 if b["lower_bound"] is None else 50
    case_sql = sql_case_for_field("v", "numeric", bands, value_key="points", include_fallback=True)
    con = duckdb.connect()
    sql_pts = [
        r[0]
        for r in con.execute(
            f"SELECT ({case_sql}) FROM (VALUES (-1.0), (1.0), (2.0), (3.0), (100.0)) t(v)"
        ).fetchall()
    ]
    con.close()
    py_pts = [score_field_python(v, bands, "numeric") for v in (-1.0, 1.0, 2.0, 3.0, 100.0)]
    ok = (
        len(bands) == 2
        and bands[0]["lower_bound"] is None
        and bands[-1]["upper_bound"] is None
        and sql_pts == [100, 100, 50, 50, 50]
        and py_pts == [100, 100, 50, 50, 50]
    )
    return ok, f"bounds={[(b['lower_bound'], b['upper_bound']) for b in bands]}, sql={sql_pts}, py={py_pts}"


def test_vif_singular_rejected() -> tuple[bool, str]:
    # Verify compute_vif returns exact values on a non-singular pair and rejects exact collinearity
    # Build two correlated non-singular columns (r=0.5 -> VIF=4/3) and a singular linear combination
    x1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    x2 = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 6.0])
    df_ok = pd.DataFrame({"a": x1, "b": x2})
    r = float(np.corrcoef(x1, x2)[0, 1])
    exp_vif = 1.0 / (1.0 - r * r)
    got_vif = compute_vif(df_ok, ["a", "b"])
    ok_nonsing = abs(got_vif["a"] - exp_vif) < 1e-9 and abs(got_vif["b"] - exp_vif) < 1e-9
    df_sing = pd.DataFrame({"a": x1, "b": x2, "c": x1 + x2})
    rejected = False
    try:
        compute_vif(df_sing, ["a", "b", "c"])
    except ValueError:
        rejected = True
    return ok_nonsing and rejected, f"vif={got_vif['a']:.4f} (exp {exp_vif:.4f}), singular_rejected={rejected}"


def test_logit_fit_safety_known() -> tuple[bool, str]:
    # Verify check_logit_fit_valid rejects non-converged fits, non-finite estimates, and singular designs
    # Construct minimal mock fit objects and check ValueError is raised for every failure mode
    class _FakeModel:
        def __init__(self, converged, params, bse, pvalues):
            self.mle_retvals = {"converged": converged}
            self.params = params
            self.bse = bse
            self.pvalues = pvalues

    cases = [
        (_FakeModel(False, [0.1, -0.5], [0.1, 0.1], [0.5, 0.01]), None),
        (_FakeModel(True, [0.1, float("nan")], [0.1, 0.1], [0.5, 0.01]), None),
        (_FakeModel(True, [0.1, -0.5], [0.1, 0.1], [0.5, 0.01]), np.array([[1.0, 2.0], [2.0, 4.0]])),
    ]
    rejected = 0
    for mdl, xm in cases:
        try:
            check_logit_fit_valid(mdl, xm)
        except ValueError:
            rejected += 1
    valid_ok = True
    try:
        check_logit_fit_valid(
            _FakeModel(True, [0.1, -0.5], [0.1, 0.1], [0.5, 0.01]),
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        )
    except ValueError:
        valid_ok = False
    return rejected == 3 and valid_ok, f"rejected={rejected}/3, valid_ok={valid_ok}"


def test_sql_grouped_spearman_known() -> tuple[bool, str]:
    # Verify sql_grouped_spearman matches scipy.stats.spearmanr on a synthetic table with ties and nulls
    # Run DuckDB SQL grouped Spearman in memory and compare within 1e-12
    from scipy.stats import spearmanr

    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE tmp_sp AS
        SELECT * FROM (VALUES
            (1.0, 1), (1.0, 0), (1.0, 0), (2.0, 1), (2.0, 1),
            (3.0, 0), (3.0, 1), (4.0, 0), (NULL, 1)
        ) t(v, is_default)
        """
    )
    got = sql_grouped_spearman(con, "tmp_sp", "v", "is_default")
    con.close()
    exp = float(spearmanr([1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0], [1, 0, 0, 1, 1, 0, 1, 0]).statistic)
    ok = abs(got - exp) < 1e-12
    return ok, f"got={got:.6f}, exp={exp:.6f}"


def points_from_woe(
    intercept: float,
    coef: float,
    woe: float,
    n_fields: int,
    target_points: float = SCORE_TARGET_POINTS,
    target_odds: float = SCORE_TARGET_ODDS,
    pdo: float = SCORE_PDO,
) -> int:
    # Compute rounded scorecard points for one band from intercept, coefficient, and WoE
    # Use the standard PDO factor and offset split evenly across kept scorecard fields
    factor = pdo / math.log(2.0)
    offset = target_points - factor * math.log(target_odds)
    raw_pts = -(coef * woe + intercept / n_fields) * factor + offset / n_fields
    return int(round(raw_pts))


def coarse_class_numeric_from_sql(
    con: duckdb.DuckDBPyConnection,
    stage_table: str,
    col_expr: str,
    target_col: str,
    total_train_rows: int,
    quantile_probs: list[float] | None = None,
    min_band_share: float = 0.05,
    min_band_defaults: int = 10,
    min_blank_share: float = 0.01,
    enforce_monotone: bool = True,
    always_keep_blank: bool = False,
) -> tuple[list[dict], float, float]:
    # Coarse-class a continuous or recency numeric field purely from SQL quantiles and SQL bin counts
    # Never transfer distinct continuous values to Python; return (bands, iv, spearman_r)
    probs = quantile_probs or [i / 10.0 for i in range(1, 10)]
    cuts_raw = con.execute(
        f"""
        SELECT QUANTILE_CONT(CAST({col_expr} AS DOUBLE), {probs})
        FROM {stage_table}
        WHERE {col_expr} IS NOT NULL
        """
    ).fetchone()[0]
    cuts = sorted({float(c) for c in (cuts_raw or []) if c is not None})
    rho = sql_grouped_spearman(con, stage_table, col_expr, target_col)

    bounds = (
        [(None, cuts[0])]
        + [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
        + [(cuts[-1], None)]
        if cuts
        else [(None, None)]
    )
    if cuts:
        whens = [f"WHEN CAST({col_expr} AS DOUBLE) IS NULL THEN -1"]
        for idx_c, c_val in enumerate(cuts):
            whens.append(f"WHEN CAST({col_expr} AS DOUBLE) <= {repr(float(c_val))} THEN {idx_c}")
        whens.append(f"ELSE {len(cuts)}")
        bin_case = "CASE " + " ".join(whens) + " END"
    else:
        bin_case = f"CASE WHEN {col_expr} IS NULL THEN -1 ELSE 0 END"

    grouped = con.execute(
        f"""
        SELECT {bin_case} AS bin_id,
               COUNT(*)::BIGINT AS n,
               SUM({target_col})::BIGINT AS b
        FROM {stage_table}
        GROUP BY 1
        """
    ).fetchall()
    counts_map = {int(r[0]): (int(r[1]), int(r[2])) for r in grouped}
    blank_rows, blank_defs = counts_map.get(-1, (0, 0))
    intervals = [
        (lo, hi, *counts_map.get(idx_b, (0, 0)))
        for idx_b, (lo, hi) in enumerate(bounds)
    ]
    bands, iv = coarse_class_numeric(
        cuts,
        intervals,
        blank_rows,
        blank_defs,
        rho,
        total_train_rows,
        min_band_share=min_band_share,
        min_band_defaults=min_band_defaults,
        min_blank_share=min_blank_share,
        enforce_monotone=enforce_monotone,
        always_keep_blank=always_keep_blank,
    )
    return bands, iv, rho


def test_recency_blank_kept_known() -> tuple[bool, str]:
    # Verify always_keep_blank=True retains a standalone <BLANK> band even below 1% or when non-blank is tiny
    # Also check that the 5% band rule still measures against all rows
    intervals = [
        (None, 6.0, 200, 20),
        (6.0, None, 150, 10),
    ]
    bands_small, _ = coarse_class_numeric(
        [6.0],
        intervals,
        blank_rows=5,
        blank_defaults=0,
        spearman_r=-0.2,
        total_train_rows=10000,
        min_band_share=0.05,
        min_band_defaults=10,
        min_blank_share=0.01,
        always_keep_blank=True,
    )
    labels = [b["band_label"] for b in bands_small]
    ok = labels == ["01: all non-blank", "<BLANK>"] and sum(b["rows"] for b in bands_small) == 355
    return ok, f"labels={labels}, total={sum(b['rows'] for b in bands_small)}"


def test_points_from_woe_known() -> tuple[bool, str]:
    # Verify points_from_woe reproduces exact algebraic scaling at 600 / 30:1 odds / 20 PDO
    # Check two-field even intercept split at WoE=0 and WoE=ln(2)
    p0 = points_from_woe(-math.log(30.0), -1.0, 0.0, n_fields=2)
    p1 = points_from_woe(-math.log(30.0), -1.0, math.log(2.0), n_fields=2)
    ok = p0 == 300 and p1 == 320
    return ok, f"p0={p0} (exp 300), p1={p1} (exp 320)"


def run_behavioural_self_tests() -> list[tuple[str, bool, str]]:
    # Execute known-answer self-tests for Step 2.2 behavioural scorecard helpers
    # Return (name, passed, detail) tuples without altering Step 2.1's 15-test suite
    tests = [
        ("self_test_recency_blank_kept", test_recency_blank_kept_known),
        ("self_test_points_from_woe", test_points_from_woe_known),
    ]
    return [(name, *fn()) for name, fn in tests]


def test_loan_bootstrap_gini_ci_known() -> tuple[bool, str]:
    # Verify loan_bootstrap_gini_ci produces reproducible 95% intervals bracketing the point Gini
    # Test both constant_score_per_loan=True and multi-score loan histories in an in-memory DuckDB
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE tmp_boot AS
        SELECT 'L' || (i % 60)::VARCHAR AS loan_id,
               CASE WHEN (i % 60) < 20 THEN 500 ELSE 650 END AS score,
               CASE WHEN (i % 60) < 20 AND (i % 3 = 0) THEN 'default'
                    WHEN (i % 60) >= 20 AND (i % 15 = 0) THEN 'default'
                    ELSE 'no_default' END AS outcome,
               'test' AS split
        FROM range(180) t(i)
        """
    )
    _, gini_pt, _ = gini_ks_from_grouped_sql(
        con,
        "SELECT score, COUNT(*) FILTER (WHERE outcome='default') AS defaults, "
        "COUNT(*) FILTER (WHERE outcome<>'default') AS goods FROM tmp_boot GROUP BY 1",
    )
    lo1, hi1 = loan_bootstrap_gini_ci(con, "tmp_boot", "score", split="test", n_boot=200, seed=42, constant_score_per_loan=True)
    lo2, hi2 = loan_bootstrap_gini_ci(con, "tmp_boot", "score", split="test", n_boot=200, seed=42, constant_score_per_loan=False)
    con.close()
    ok = (
        math.isfinite(lo1)
        and math.isfinite(hi1)
        and lo1 <= gini_pt <= hi1
        and abs(lo1 - lo2) < 0.15
        and abs(hi1 - hi2) < 0.15
    )
    return ok, f"gini={gini_pt:.4f}, const_ci=[{lo1:.4f}, {hi1:.4f}], gen_ci=[{lo2:.4f}, {hi2:.4f}]"


def run_extended_self_tests() -> list[tuple[str, bool, str]]:
    # Execute known-answer self-tests for the extended pd_common helpers
    # Return (name, passed, detail) tuples alongside the base self-tests
    tests = [
        ("self_test_grouped_spearman", test_grouped_spearman_known),
        ("self_test_recompute_gini_ks", test_recompute_gini_ks_known),
        ("self_test_arrears_no_pava", test_arrears_no_pava_known),
        ("self_test_coarse_class_open_top", test_coarse_class_open_top_known),
        ("self_test_vif_singular_rejected", test_vif_singular_rejected),
        ("self_test_logit_fit_safety", test_logit_fit_safety_known),
        ("self_test_sql_grouped_spearman", test_sql_grouped_spearman_known),
        ("self_test_loan_bootstrap_gini_ci", test_loan_bootstrap_gini_ci_known),
    ]
    return [(name, *fn()) for name, fn in tests]


def score_logodds_py(scores: np.ndarray) -> np.ndarray:
    # Convert scorecard points to the scorecard log-odds scale in Python
    # Apply (score - 600) / 20 * ln(2) - ln(30) matching 600 at 30:1 odds and 20 PDO
    return (np.asarray(scores, dtype=float) - SCORE_TARGET_POINTS) / SCORE_PDO * math.log(2.0) - math.log(
        SCORE_TARGET_ODDS
    )


def score_logodds_sql(col: str = "behavioural_score") -> str:
    # Build the DuckDB SQL expression for the scorecard log-odds scale
    # Mirror score_logodds_py using double-precision arithmetic
    return f"(({col}::DOUBLE - {SCORE_TARGET_POINTS}) / {SCORE_PDO} * LN(2.0) - LN({SCORE_TARGET_ODDS}))"


def grouped_spearman_xy(x: np.ndarray, y: np.ndarray, counts: np.ndarray) -> float:
    # Compute exact tie-adjusted Spearman correlation from grouped (x, y, count) records
    # Compute mid-ranks along x and y separately from marginal counts and take weighted Pearson correlation
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(counts, dtype=float)
    mask = w_arr > 0
    x_arr, y_arr, w_arr = x_arr[mask], y_arr[mask], w_arr[mask]
    total_n = float(np.sum(w_arr))
    if total_n <= 1.0 or len(x_arr) <= 1:
        return 0.0

    def midranks(vals: np.ndarray, weights: np.ndarray) -> np.ndarray:
        # Assign exact average ranks for tied values weighted by observation counts
        # Sum weights per unique sorted value to locate cumulative lower-rank offsets
        uniq, inv = np.unique(vals, return_inverse=True)
        w_uniq = np.bincount(inv, weights=weights, minlength=len(uniq))
        cum_below = np.concatenate([[0.0], np.cumsum(w_uniq[:-1])])
        r_uniq = cum_below + (w_uniq + 1.0) / 2.0
        return r_uniq[inv]

    rx = midranks(x_arr, w_arr)
    ry = midranks(y_arr, w_arr)
    mean_r = (total_n + 1.0) / 2.0
    dx = rx - mean_r
    dy = ry - mean_r
    var_x = float(np.sum(w_arr * dx * dx))
    var_y = float(np.sum(w_arr * dy * dy))
    denom = math.sqrt(var_x * var_y)
    return float(np.sum(w_arr * dx * dy) / denom) if denom > 0.0 else 0.0


def test_grouped_spearman_xy_known() -> tuple[bool, str]:
    # Verify grouped_spearman_xy matches scipy.stats.spearmanr on a synthetic tied-value table
    # Expand weighted (x, y) pairs with ties in both axes and compare within 1e-12
    from scipy.stats import spearmanr

    x = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 4.0])
    y = np.array([10.0, 20.0, 20.0, 30.0, 30.0, 40.0])
    w = np.array([3, 2, 4, 5, 2, 1], dtype=np.int64)
    got = grouped_spearman_xy(x, y, w)
    exp = float(spearmanr(np.repeat(x, w), np.repeat(y, w)).statistic)
    ok = abs(got - exp) < 1e-12
    return ok, f"got={got:.6f}, exp={exp:.6f}"


def points_from_woe(
    intercept: float,
    coef: float,
    woe: float,
    n_fields: int,
    target_points: float = SCORE_TARGET_POINTS,
    target_odds: float = SCORE_TARGET_ODDS,
    pdo: float = SCORE_PDO,
) -> int:
    # Compute rounded scorecard points for one band from intercept, coefficient, and WoE
    # Use the standard PDO factor and offset split evenly across kept scorecard fields
    factor = pdo / math.log(2.0)
    offset = target_points - factor * math.log(target_odds)
    raw_pts = -(coef * woe + intercept / n_fields) * factor + offset / n_fields
    return int(round(raw_pts))


def coarse_class_numeric_from_sql(
    con: duckdb.DuckDBPyConnection,
    stage_table: str,
    col_expr: str,
    target_col: str,
    total_train_rows: int,
    quantile_probs: list[float] | None = None,
    min_band_share: float = 0.05,
    min_band_defaults: int = 10,
    min_blank_share: float = 0.01,
    enforce_monotone: bool = True,
    always_keep_blank: bool = False,
) -> tuple[list[dict], float, float]:
    # Coarse-class a continuous or recency numeric field purely from SQL quantiles and SQL bin counts
    # Never transfer distinct continuous values to Python; return (bands, iv, spearman_r)
    probs = quantile_probs or [i / 10.0 for i in range(1, 10)]
    cuts_raw = con.execute(
        f"""
        SELECT QUANTILE_CONT(CAST({col_expr} AS DOUBLE), {probs})
        FROM {stage_table}
        WHERE {col_expr} IS NOT NULL
        """
    ).fetchone()[0]
    cuts = sorted({float(c) for c in (cuts_raw or []) if c is not None})
    rho = sql_grouped_spearman(con, stage_table, col_expr, target_col)

    bounds = (
        [(None, cuts[0])]
        + [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
        + [(cuts[-1], None)]
        if cuts
        else [(None, None)]
    )
    if cuts:
        whens = [f"WHEN CAST({col_expr} AS DOUBLE) IS NULL THEN -1"]
        for idx_c, c_val in enumerate(cuts):
            whens.append(f"WHEN CAST({col_expr} AS DOUBLE) <= {repr(float(c_val))} THEN {idx_c}")
        whens.append(f"ELSE {len(cuts)}")
        bin_case = "CASE " + " ".join(whens) + " END"
    else:
        bin_case = f"CASE WHEN {col_expr} IS NULL THEN -1 ELSE 0 END"

    grouped = con.execute(
        f"""
        SELECT {bin_case} AS bin_id,
               COUNT(*)::BIGINT AS n,
               SUM({target_col})::BIGINT AS b
        FROM {stage_table}
        GROUP BY 1
        """
    ).fetchall()
    counts_map = {int(r[0]): (int(r[1]), int(r[2])) for r in grouped}
    blank_rows, blank_defs = counts_map.get(-1, (0, 0))
    intervals = [
        (lo, hi, *counts_map.get(idx_b, (0, 0)))
        for idx_b, (lo, hi) in enumerate(bounds)
    ]
    bands, iv = coarse_class_numeric(
        cuts,
        intervals,
        blank_rows,
        blank_defs,
        rho,
        total_train_rows,
        min_band_share=min_band_share,
        min_band_defaults=min_band_defaults,
        min_blank_share=min_blank_share,
        enforce_monotone=enforce_monotone,
        always_keep_blank=always_keep_blank,
    )
    return bands, iv, rho


def test_recency_blank_kept_known() -> tuple[bool, str]:
    # Verify always_keep_blank=True retains a standalone <BLANK> band even below 1% or when non-blank is tiny
    # Also check that the 5% band rule still measures against all rows
    intervals = [
        (None, 6.0, 200, 20),
        (6.0, None, 150, 10),
    ]
    bands_small, _ = coarse_class_numeric(
        [6.0],
        intervals,
        blank_rows=5,
        blank_defaults=0,
        spearman_r=-0.2,
        total_train_rows=10000,
        min_band_share=0.05,
        min_band_defaults=10,
        min_blank_share=0.01,
        always_keep_blank=True,
    )
    labels = [b["band_label"] for b in bands_small]
    ok = labels == ["01: all non-blank", "<BLANK>"] and sum(b["rows"] for b in bands_small) == 355
    return ok, f"labels={labels}, total={sum(b['rows'] for b in bands_small)}"


def test_points_from_woe_known() -> tuple[bool, str]:
    # Verify points_from_woe reproduces exact algebraic scaling at 600 / 30:1 odds / 20 PDO
    # Check two-field even intercept split at WoE=0 and WoE=ln(2)
    p0 = points_from_woe(-math.log(30.0), -1.0, 0.0, n_fields=2)
    p1 = points_from_woe(-math.log(30.0), -1.0, math.log(2.0), n_fields=2)
    ok = p0 == 300 and p1 == 320
    return ok, f"p0={p0} (exp 300), p1={p1} (exp 320)"


def run_behavioural_self_tests() -> list[tuple[str, bool, str]]:
    # Execute known-answer self-tests for Step 2.2 behavioural scorecard helpers
    # Return (name, passed, detail) tuples without altering Step 2.1's 15-test suite
    tests = [
        ("self_test_recency_blank_kept", test_recency_blank_kept_known),
        ("self_test_points_from_woe", test_points_from_woe_known),
    ]
    return [(name, *fn()) for name, fn in tests]


def scale_aware_close(
    a: float | None,
    b: float | None,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> bool:
    # Compare two scalars using combined relative and absolute tolerance while handling None and NaN
    # Return True only when both are missing or both are finite within max(abs_tol, rel_tol * max(|a|, |b|))
    a_na = a is None or (isinstance(a, float) and math.isnan(a))
    b_na = b is None or (isinstance(b, float) and math.isnan(b))
    if a_na or b_na:
        return a_na and b_na
    fa, fb = float(a), float(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return False
    return abs(fa - fb) <= max(abs_tol, rel_tol * max(abs(fa), abs(fb)))


def check_scale_aware_recompute(
    con: duckdb.DuckDBPyConnection,
    checks,
    name: str,
    stored_sql: str,
    recomputed_sql: str,
    keys: list[str],
    values: list[str],
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> None:
    # Verify two-way key parity and scale-aware value agreement between stored and recomputed SQL queries
    # Check both missing and extra keys via anti-joins and compare floats against GREATEST(abs_tol, rel_tol * scale)
    on = " AND ".join(f's."{k}" IS NOT DISTINCT FROM r."{k}"' for k in keys)
    key_cols = ", ".join(f'"{k}"' for k in keys)
    diff_terms = []
    rel_err_terms = []
    for v in values:
        sc = f's."{v}"::DOUBLE'
        rc = f'r."{v}"::DOUBLE'
        diff_terms.append(
            f'((s."{v}" IS NULL) <> (r."{v}" IS NULL) '
            f'OR (s."{v}" IS NOT NULL AND ('
            f'NOT ISFINITE({sc}) OR NOT ISFINITE({rc}) OR '
            f'ABS({sc} - {rc}) > GREATEST({abs_tol!r}, {rel_tol!r} * GREATEST(ABS({sc}), ABS({rc})))'
            f')))'
        )
        rel_err_terms.append(
            f'CASE WHEN s."{v}" IS NULL OR r."{v}" IS NULL THEN 0.0 '
            f'ELSE ABS({sc} - {rc}) / GREATEST(1.0, ABS({sc}), ABS({rc})) END'
        )
    differs = " OR ".join(diff_terms)
    stored_rows, recomputed_rows = con.execute(
        f"SELECT (SELECT COUNT(*) FROM ({stored_sql})), (SELECT COUNT(*) FROM ({recomputed_sql}))"
    ).fetchone()
    missing_keys = int(
        con.execute(
            f"SELECT COUNT(*) FROM (SELECT {key_cols} FROM ({recomputed_sql}) EXCEPT SELECT {key_cols} FROM ({stored_sql}))"
        ).fetchone()[0]
    )
    extra_keys = int(
        con.execute(
            f"SELECT COUNT(*) FROM (SELECT {key_cols} FROM ({stored_sql}) EXCEPT SELECT {key_cols} FROM ({recomputed_sql}))"
        ).fetchone()[0]
    )
    matched, different, max_rel = con.execute(
        f"""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE {differs}),
               MAX(GREATEST({', '.join(rel_err_terms)}))
        FROM ({stored_sql}) s
        JOIN ({recomputed_sql}) r ON {on}
        """
    ).fetchone()
    ok = (
        int(stored_rows) == int(recomputed_rows) == int(matched)
        and missing_keys == 0
        and extra_keys == 0
        and int(different) == 0
    )
    checks.add(
        name,
        ok,
        f"rows stored={int(stored_rows):,}, recomputed={int(recomputed_rows):,}, matched={int(matched):,}, "
        f"missing_keys={missing_keys}, extra_keys={extra_keys}, outside_tol={int(different)}, max_rel_diff={max_rel or 0.0:.2e}",
    )


def loan_bootstrap_calibration(
    con: duckdb.DuckDBPyConnection,
    from_sql: str,
    where_sql: str,
    pd_expr: str,
    outcome_expr: str = "(outcome = 'default')::DOUBLE",
    loan_col: str = "loan_id",
    month_col: str = "snapshot_month",
    year_equal_weight: bool = False,
    n_boot: int = 1000,
    seed: int = BOOT_SEED,
    hash_buckets: int = 2000,
) -> dict:
    # Compute loan-clustered bootstrap p-value and 95% CI for calibration-in-the-large ratio (mean PD / observed)
    # Resample whole loans when n_loans <= 200k or deterministic loan-hash clusters at full-database scale
    summary = con.execute(
        f"""
        SELECT COUNT(*)::BIGINT AS rows,
               COUNT(DISTINCT {loan_col})::BIGINT AS loans,
               SUM({outcome_expr})::DOUBLE AS defaults,
               SUM({pd_expr})::DOUBLE AS exp_defaults
        FROM {from_sql}
        WHERE {where_sql}
        """
    ).fetchone()
    n_rows = int(summary[0]) if summary and summary[0] is not None else 0
    n_loans = int(summary[1]) if summary and summary[1] is not None else 0
    tot_defs = float(summary[2]) if summary and summary[2] is not None else 0.0
    tot_exp = float(summary[3]) if summary and summary[3] is not None else 0.0

    if n_rows == 0 or n_loans == 0:
        return {
            "rows": 0,
            "loans": 0,
            "defaults": 0.0,
            "observed_rate": None,
            "expected_rate": None,
            "ratio": None,
            "rel_diff": None,
            "p_value": None,
            "ratio_ci_lo": None,
            "ratio_ci_hi": None,
            "method": "empty",
        }

    use_exact_loans = n_loans <= 200_000
    cluster_expr = loan_col if use_exact_loans else f"MOD(ABS(HASH({loan_col})), {int(hash_buckets)})"
    method_lbl = "exact_loan_bootstrap" if use_exact_loans else f"hash_cluster_{hash_buckets}_bootstrap"
    rng = np.random.default_rng(seed)

    if not year_equal_weight:
        arr = con.execute(
            f"""
            SELECT {cluster_expr} AS cid,
                   COUNT(*)::DOUBLE AS n,
                   SUM({outcome_expr})::DOUBLE AS d,
                   SUM({pd_expr})::DOUBLE AS p
            FROM {from_sql}
            WHERE {where_sql}
            GROUP BY 1
            ORDER BY 1
            """
        ).fetchnumpy()
        n_vec = np.asarray(arr["n"], dtype=float)
        d_vec = np.asarray(arr["d"], dtype=float)
        p_vec = np.asarray(arr["p"], dtype=float)
        m = len(n_vec)
        sum_n = float(n_vec.sum())
        obs_hat = float(d_vec.sum() / sum_n)
        exp_hat = float(p_vec.sum() / sum_n)
        diff_hat = exp_hat - obs_hat
        diffs = np.empty(n_boot, dtype=float)
        ratios = np.full(n_boot, np.nan, dtype=float)
        for b in range(n_boot):
            idx = rng.integers(0, m, size=m)
            w = np.bincount(idx, minlength=m).astype(float)
            wn = float(np.dot(w, n_vec))
            eb = float(np.dot(w, p_vec)) / wn
            ob = float(np.dot(w, d_vec)) / wn
            diffs[b] = eb - ob
            if ob > 0.0:
                ratios[b] = eb / ob
    else:
        arr = con.execute(
            f"""
            SELECT {cluster_expr} AS cid,
                   YEAR({month_col})::INTEGER AS yr,
                   COUNT(*)::DOUBLE AS n,
                   SUM({outcome_expr})::DOUBLE AS d,
                   SUM({pd_expr})::DOUBLE AS p
            FROM {from_sql}
            WHERE {where_sql}
            GROUP BY 1, 2
            ORDER BY 1, 2
            """
        ).fetchnumpy()
        _, c_idx = np.unique(arr["cid"], return_inverse=True)
        _, y_idx = np.unique(arr["yr"], return_inverse=True)
        m = int(c_idx.max()) + 1
        k_yr = int(y_idx.max()) + 1
        mat_n = np.zeros((m, k_yr), dtype=float)
        mat_d = np.zeros((m, k_yr), dtype=float)
        mat_p = np.zeros((m, k_yr), dtype=float)
        np.add.at(mat_n, (c_idx, y_idx), np.asarray(arr["n"], dtype=float))
        np.add.at(mat_d, (c_idx, y_idx), np.asarray(arr["d"], dtype=float))
        np.add.at(mat_p, (c_idx, y_idx), np.asarray(arr["p"], dtype=float))
        yr_n0 = mat_n.sum(axis=0)
        valid_yr = yr_n0 > 0.0
        obs_hat = float(np.mean(mat_d.sum(axis=0)[valid_yr] / yr_n0[valid_yr]))
        exp_hat = float(np.mean(mat_p.sum(axis=0)[valid_yr] / yr_n0[valid_yr]))
        diff_hat = exp_hat - obs_hat
        diffs = np.empty(n_boot, dtype=float)
        ratios = np.full(n_boot, np.nan, dtype=float)
        for b in range(n_boot):
            idx = rng.integers(0, m, size=m)
            w = np.bincount(idx, minlength=m).astype(float)
            yn = w @ mat_n
            pos = yn > 0.0
            if not np.any(pos):
                diffs[b] = np.nan
                continue
            eb = float(np.mean((w @ mat_p)[pos] / yn[pos]))
            ob = float(np.mean((w @ mat_d)[pos] / yn[pos]))
            diffs[b] = eb - ob
            if ob > 0.0:
                ratios[b] = eb / ob

    finite_diffs = diffs[np.isfinite(diffs)]
    if len(finite_diffs) == 0:
        p_boot = None
    else:
        p_boot = float((1 + np.sum(np.abs(finite_diffs - diff_hat) >= abs(diff_hat))) / (len(finite_diffs) + 1))

    finite_ratios = ratios[np.isfinite(ratios)]
    if len(finite_ratios) > 0:
        ci_lo = float(np.percentile(finite_ratios, 2.5))
        ci_hi = float(np.percentile(finite_ratios, 97.5))
    else:
        ci_lo, ci_hi = None, None

    ratio_hat = (exp_hat / obs_hat) if obs_hat > 0.0 else None
    rel_diff = ((exp_hat - obs_hat) / obs_hat) if obs_hat > 0.0 else None
    return {
        "rows": n_rows,
        "loans": n_loans,
        "defaults": tot_defs,
        "observed_rate": obs_hat,
        "expected_rate": exp_hat,
        "ratio": ratio_hat,
        "rel_diff": rel_diff,
        "p_value": p_boot,
        "ratio_ci_lo": ci_lo,
        "ratio_ci_hi": ci_hi,
        "method": method_lbl,
    }


def test_scale_aware_close_known() -> tuple[bool, str]:
    # Verify scale_aware_close handles large sums, tiny rates, None/NaN, and exact boundary rejections
    # Check a 1e-10 relative shift on 1e6 passes while a 1e-6 shift on 1e6 fails
    ok = (
        scale_aware_close(1_000_000.0, 1_000_000.0001, rel_tol=1e-9, abs_tol=1e-12)
        and not scale_aware_close(1_000_000.0, 1_000_001.0, rel_tol=1e-9, abs_tol=1e-12)
        and scale_aware_close(None, float("nan"))
        and not scale_aware_close(0.0, float("inf"))
    )
    return ok, "verified large-sum relative tolerance and null/inf handling"


def test_loan_bootstrap_calibration_known() -> tuple[bool, str]:
    # Verify loan_bootstrap_calibration distinguishes calibrated repeated-loan data from miscalibrated data
    # Build two synthetic loan-clustered tables in memory and test both row-weighted and year-equal-weight paths
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE tmp_cal_ok AS
        SELECT 'L' || (i // 2)::VARCHAR AS loan_id,
               DATE '2021-12-01' + INTERVAL ((i % 2) * 12) MONTH AS snapshot_month,
               CASE WHEN (i // 2) % 10 = 0 THEN 'default' ELSE 'no_default' END AS outcome,
               0.10::DOUBLE AS pd
        FROM range(200) t(i);

        CREATE TABLE tmp_cal_bad AS
        SELECT 'L' || (i // 2)::VARCHAR AS loan_id,
               DATE '2021-12-01' + INTERVAL ((i % 2) * 12) MONTH AS snapshot_month,
               CASE WHEN (i // 2) % 4 = 0 THEN 'default' ELSE 'no_default' END AS outcome,
               0.02::DOUBLE AS pd
        FROM range(200) t(i);
        """
    )
    res_ok = loan_bootstrap_calibration(con, "tmp_cal_ok", "TRUE", "pd", year_equal_weight=False, n_boot=400, seed=42)
    res_yr = loan_bootstrap_calibration(con, "tmp_cal_ok", "TRUE", "pd", year_equal_weight=True, n_boot=400, seed=42)
    res_bad = loan_bootstrap_calibration(con, "tmp_cal_bad", "TRUE", "pd", year_equal_weight=False, n_boot=400, seed=42)
    con.close()
    ok = (
        abs(res_ok["ratio"] - 1.0) < 1e-12
        and res_ok["p_value"] > 0.50
        and abs(res_yr["ratio"] - 1.0) < 1e-12
        and res_yr["p_value"] > 0.50
        and res_bad["p_value"] < 0.01
    )
    return (
        ok,
        f"ok_p={res_ok['p_value']:.3f}, yr_p={res_yr['p_value']:.3f}, bad_p={res_bad['p_value']:.4f}",
    )


def run_calibration_shared_self_tests() -> list[tuple[str, bool, str]]:
    # Execute known-answer self-tests for scale-aware comparison and loan-bootstrap calibration helpers
    # Return (name, passed, detail) tuples for Step 2.5 and downstream validation checks
    tests = [
        ("self_test_scale_aware_close", test_scale_aware_close_known),
        ("self_test_loan_bootstrap_calibration", test_loan_bootstrap_calibration_known),
    ]
    return [(name, *fn()) for name, fn in tests]


def rating_scale_cutoffs(
    pd_floor: float,
    upper_ladder_pd: float = 0.30,
    n_grades: int = 15,
) -> list[float]:
    # Compute the geometric upper PD boundaries for performing grades 1 through n_grades - 1
    # Step geometrically from pd_floor to upper_ladder_pd so grade n_grades remains open-ended above
    ratio = (float(upper_ladder_pd) / float(pd_floor)) ** (1.0 / float(n_grades))
    return [float(pd_floor) * (ratio ** g) for g in range(1, n_grades)]


def assign_grade_bisect(pd_value: float, cutoffs: list[float]) -> str:
    # Independently assign a performing grade '1'..'15' from a PD value via binary interval search
    # Use bisect_left so boundary equality (pd <= upper_pd) maps to the lower-risk grade
    from bisect import bisect_left

    if not math.isfinite(float(pd_value)):
        raise ValueError(f"Non-finite PD value cannot be graded: {pd_value}")
    return str(bisect_left(cutoffs, float(pd_value)) + 1)


def weighted_pava_nondecreasing(
    values: Iterable[float],
    weights: Iterable[float],
) -> list[float]:
    # Enforce non-decreasing order across ordered grades via weighted pool-adjacent-violators
    # Pool adjacent blocks whenever the preceding block mean exceeds the following block mean
    blocks: list[list] = []
    for raw_val, raw_w in zip(values, weights):
        val = float(raw_val)
        w = max(0.0, float(raw_w))
        blocks.append([val, w, 1])
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            b2 = blocks.pop()
            b1 = blocks.pop()
            w_new = b1[1] + b2[1]
            if w_new > 0.0:
                v_new = (b1[0] * b1[1] + b2[0] * b2[1]) / w_new
            else:
                v_new = (b1[0] + b2[0]) / 2.0
            blocks.append([v_new, w_new, b1[2] + b2[2]])
    out: list[float] = []
    for v_blk, _, count in blocks:
        out.extend([float(v_blk)] * count)
    return out

