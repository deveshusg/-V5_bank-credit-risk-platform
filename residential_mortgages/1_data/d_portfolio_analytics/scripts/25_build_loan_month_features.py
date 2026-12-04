import argparse
import math
import os
import shutil
from datetime import date
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from residential_mortgages.shared import (Checks, connect, new_parquet_folder, record_run,
                                         remove_other_parquet_folders, settings)

FEATURE_FOLDER = "data/clean/loan_month_features"
BEHAVIOUR = ["months_behind_last_month", "worst_arrears_6m", "worst_arrears_12m", "months_since_last_arrears",
             "ever_modified", "ever_forbearance_12m", "payment_deferral_12m", "current_ltv_known",
             "balance_paid_down_share", "months_on_book", "rate_incentive"]
ECONOMY = ["unemployment_known_pct", "unemployment_change_12m", "state_hpi_change_12m", "orig_unemployment_pct",
           "orig_fed_funds_pct", "orig_national_hpi_change_12m"]
RARE_SHARE = 0.005
HIGH_CORRELATION = 0.7
SMOOTHING = 0.5
SPOT_CHECK_ROWS = 1000


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.22 loan-month features and risk drivers")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def load_quarters(con, cut: date) -> list[str]:
    # Validate whole-table quarters, key integrity, and cut-date bounds before per-quarter work
    # Check non-blank valid quarters and null keys before any date filter across source tables
    quarters = [r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM loans ORDER BY 1").fetchall()]
    bad_loans_q = [q for q in quarters if q is None or not str(q).strip()]
    if bad_loans_q:
        raise RuntimeError(f"loans contains blank acquisition_quarter values: {bad_loans_q}")
    known = set(quarters)

    lc_stats = con.execute(
        "SELECT acquisition_quarter, COUNT(*) FILTER (WHERE loan_id IS NULL) FROM loans_clean GROUP BY 1"
    ).fetchall()
    bad_lc = [q for q, _ in lc_stats if q is None or not str(q).strip() or q not in known]
    if bad_lc:
        raise RuntimeError(f"loans_clean contains blank or unknown acquisition_quarter values: {bad_lc}")
    if sum(n for _, n in lc_stats):
        raise RuntimeError("loans_clean contains NULL loan_id values")
    dup_lc = con.execute("SELECT COUNT(*) - COUNT(DISTINCT loan_id) FROM loans_clean").fetchone()[0]
    if dup_lc:
        raise RuntimeError(f"loans_clean contains {dup_lc} duplicate loan_id values")

    lm_stats = con.execute(
        "SELECT acquisition_quarter, "
        "COUNT(*) FILTER (WHERE loan_id IS NULL OR reporting_period IS NULL) AS null_keys, "
        "MAX(reporting_period) AS max_rp "
        "FROM loan_months_clean GROUP BY 1"
    ).fetchall()
    bad_lm = [q for q, _, _ in lm_stats if q is None or not str(q).strip() or q not in known]
    if bad_lm:
        raise RuntimeError(f"loan_months_clean contains blank or unknown acquisition_quarter values: {bad_lm}")
    if sum(n for _, n, _ in lm_stats):
        raise RuntimeError("loan_months_clean contains NULL loan_id or reporting_period values")
    over_cut = [(q, mx) for q, _, mx in lm_stats if mx is not None and mx > cut]
    if over_cut:
        raise RuntimeError(f"loan_months_clean contains rows after data_cut_month {cut}: {over_cut}")

    dup_hpi = con.execute(
        "SELECT COUNT(*) - COUNT(DISTINCT (state, period)) FROM state_house_prices_monthly"
    ).fetchone()[0]
    if dup_hpi:
        raise RuntimeError(f"state_house_prices_monthly contains {dup_hpi} duplicate (state, period) rows")
    return quarters


def cleanup_staging(con, stage_dir: Path | None = None) -> None:
    # Remove per-quarter temporary tables, cross-quarter staging tables, and staging directories
    # Safe to call in autocommit mode before staging, after commit, or on failure
    for table in (
        "q_loans",
        "q_seen",
        "tmp_cut",
        "driver_cuts",
        "driver_cuts_next",
        "stage_cat_agg",
        "stage_num_agg",
        "stage_loan_month_features",
        "stage_driver_rows",
        "stage_risk_driver_bands",
        "stage_risk_driver_strength",
        "stage_risk_driver_pairs",
    ):
        con.execute(f"DROP TABLE IF EXISTS {table}")
    if stage_dir is not None:
        shutil.rmtree(stage_dir, ignore_errors=True)


def prepare_quarter_loans(con, quarter: str) -> int:
    # Stage loan-level attributes, origination HPI, and origination macro series for one acquisition quarter
    # Verify every loan in loan_months_clean belongs to this quarter's loans and count duplicate keys
    q = quarter.replace("'", "''")
    con.execute("DROP TABLE IF EXISTS q_loans")
    con.execute("DROP TABLE IF EXISTS q_seen")
    con.execute(
        f"""
        CREATE TEMP TABLE q_loans AS
        SELECT l.loan_id,
               l.orig_upb::DOUBLE AS orig_upb,
               l.note_rate,
               l.origination_month,
               l.orig_ltv,
               CASE WHEN l.orig_ltv > 0 THEN l.orig_upb::DOUBLE / (l.orig_ltv / 100.0) END AS origination_value,
               COALESCE(s.state, 'US') AS index_state,
               ho.house_price_index_known_sa AS ho_known_idx,
               eo.unemployment_known_pct::DOUBLE AS orig_unemployment_pct,
               eo.federal_funds_known_pct::DOUBLE AS orig_fed_funds_pct,
               (eo.national_hpi_known_sa / eo12.national_hpi_known_sa - 1)::DOUBLE AS orig_national_hpi_change_12m
        FROM loans_clean l
        LEFT JOIN (SELECT DISTINCT state FROM state_house_prices_monthly) s ON s.state = l.property_state
        LEFT JOIN state_house_prices_monthly ho
               ON ho.state = COALESCE(s.state, 'US') AND ho.period = l.origination_month
        LEFT JOIN economy_monthly eo ON eo.period = l.origination_month - INTERVAL 1 MONTH
        LEFT JOIN economy_monthly eo12 ON eo12.period = l.origination_month - INTERVAL 13 MONTH
        WHERE l.acquisition_quarter = '{q}'
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE q_seen AS
        SELECT loan_id,
               COUNT(*)::BIGINT AS total_rows,
               COUNT(DISTINCT reporting_period)::BIGINT AS distinct_months
        FROM loan_months_clean
        WHERE acquisition_quarter = '{q}'
        GROUP BY 1
        """
    )
    missing = con.execute(
        "SELECT COUNT(*) FROM q_seen s LEFT JOIN q_loans l USING (loan_id) WHERE l.loan_id IS NULL"
    ).fetchone()[0]
    if missing:
        raise RuntimeError(f"loan_months_clean quarter {quarter} has {missing} loans missing from loans_clean")
    duplicates = con.execute("SELECT COALESCE(SUM(total_rows - distinct_months), 0)::BIGINT FROM q_seen").fetchone()[0]
    con.execute("DROP TABLE IF EXISTS q_seen")
    return int(duplicates)


def features_sql(quarter: str, cut: date) -> str:
    # Build one row per loan-month for one quarter using only earlier months for every behaviour feature
    # Compute known-at LTV directly from q_loans and state_house_prices_monthly without scanning all 3.3B rows
    q = quarter.replace("'", "''")
    back = lambda n: f"RANGE BETWEEN INTERVAL {n} MONTH PRECEDING AND INTERVAL 1 MONTH PRECEDING"
    return f"""
        WITH m AS (
            SELECT m.loan_id, m.acquisition_quarter, m.reporting_period, m.current_upb, m.upb_estimated,
                   m.months_behind, m.modified, m.forbearance_plan, m.payment_deferral,
                   l.orig_upb, l.note_rate, l.origination_month, l.index_state,
                   l.orig_unemployment_pct, l.orig_fed_funds_pct, l.orig_national_hpi_change_12m,
                   CASE WHEN l.orig_ltv > 0
                        THEN (100 * m.current_upb::DOUBLE)
                             / ((l.origination_value * hm.house_price_index_known_sa) / l.ho_known_idx)
                   END AS current_ltv_known
            FROM loan_months_clean m
            JOIN q_loans l USING (loan_id)
            LEFT JOIN state_house_prices_monthly hm
                   ON hm.state = l.index_state AND hm.period = m.reporting_period
            WHERE m.acquisition_quarter = '{q}' AND m.reporting_period <= DATE '{cut}'
        ),
        w AS (
            SELECT loan_id, acquisition_quarter, reporting_period, index_state, origination_month, note_rate,
                   LAG(months_behind) OVER w AS months_behind_last_month,
                   MAX(months_behind) OVER (w {back(6)}) AS worst_arrears_6m,
                   MAX(months_behind) OVER (w {back(12)}) AS worst_arrears_12m,
                   DATEDIFF('month', MAX(CASE WHEN months_behind > 0 THEN reporting_period END)
                                     OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), reporting_period)
                       AS months_since_last_arrears,
                   COALESCE(BOOL_OR(modified) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), FALSE)
                       AS ever_modified,
                   COALESCE(BOOL_OR(forbearance_plan = 'forbearance') OVER (w {back(12)}), FALSE) AS ever_forbearance_12m,
                   COALESCE(BOOL_OR(payment_deferral <> 'none') OVER (w {back(12)}), FALSE) AS payment_deferral_12m,
                   LAST_VALUE(CASE WHEN NOT upb_estimated THEN current_ltv_known END IGNORE NULLS)
                       OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS current_ltv_known,
                   1 - LAST_VALUE(CASE WHEN NOT upb_estimated THEN current_upb::DOUBLE END IGNORE NULLS)
                       OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) / orig_upb AS balance_paid_down_share,
                   DATEDIFF('month', origination_month, reporting_period) AS months_on_book,
                   orig_unemployment_pct, orig_fed_funds_pct, orig_national_hpi_change_12m
            FROM m WINDOW w AS (PARTITION BY loan_id ORDER BY reporting_period)
        )
        SELECT w.loan_id, w.acquisition_quarter, w.reporting_period, w.index_state, w.origination_month, w.note_rate,
               w.months_behind_last_month, w.worst_arrears_6m, w.worst_arrears_12m, w.months_since_last_arrears,
               w.ever_modified, w.ever_forbearance_12m, w.payment_deferral_12m, w.current_ltv_known,
               w.balance_paid_down_share, w.months_on_book,
               w.note_rate - e.new_loan_rate_pct AS rate_incentive,
               e.unemployment_known_pct::DOUBLE AS unemployment_known_pct,
               (e.unemployment_known_pct - e12.unemployment_known_pct)::DOUBLE AS unemployment_change_12m,
               h.house_price_index_known_sa / h12.house_price_index_known_sa - 1 AS state_hpi_change_12m,
               w.orig_unemployment_pct, w.orig_fed_funds_pct, w.orig_national_hpi_change_12m
        FROM w
        LEFT JOIN economy_monthly e ON e.period = w.reporting_period - INTERVAL 1 MONTH
        LEFT JOIN economy_monthly e12 ON e12.period = w.reporting_period - INTERVAL 13 MONTH
        LEFT JOIN state_house_prices_monthly h ON h.state = w.index_state AND h.period = w.reporting_period - INTERVAL 1 MONTH
        LEFT JOIN state_house_prices_monthly h12
               ON h12.state = w.index_state AND h12.period = w.reporting_period - INTERVAL 13 MONTH
    """


def stage_features(con, quarters: list[str], sample: bool, cut: date, folder: str) -> int:
    # Stage features one acquisition quarter at a time in autocommit mode before the transaction
    # Sample builds an on-disk staging table; full writes one Parquet file per quarter in a versioned folder
    duplicates = 0
    if sample:
        prepare_quarter_loans(con, quarters[0])
        con.execute(f"CREATE OR REPLACE TABLE stage_loan_month_features AS {features_sql(quarters[0], cut)} LIMIT 0")
        for q in quarters:
            duplicates += prepare_quarter_loans(con, q)
            con.execute(f"INSERT INTO stage_loan_month_features {features_sql(q, cut)}")
        con.execute("DROP TABLE IF EXISTS q_loans")
        return duplicates

    out = REPO_ROOT / folder
    out.mkdir(parents=True)
    for q in quarters:
        duplicates += prepare_quarter_loans(con, q)
        path = out / f"{q}.parquet"
        con.execute(f"COPY ({features_sql(q, cut)}) TO '{path.as_posix()}' (FORMAT PARQUET)")
    con.execute("DROP TABLE IF EXISTS q_loans")
    return duplicates


def stage_population(
    con,
    quarters: list[str],
    sample: bool,
    config: dict,
    folder: str,
    stage_dir: Path,
) -> tuple[list[tuple[str, str, str]], list[str], str]:
    # Build December performing rows with known outcomes per quarter without a 3.3B-row global join
    # Returns (fields, list of per-part sources, combined source expression)
    eras = sorted(((n, b) for n, b in config["eras"].items() if n != "reference_era"), key=lambda e: e[1][0])
    era = "CASE " + " ".join(f"WHEN YEAR(b.snapshot_month) BETWEEN {s} AND {e} THEN '{n}'" for n, (s, e) in eras) + " END"
    orig = con.execute(
        """SELECT f.field, i.data_type FROM feature_catalogue f
           JOIN information_schema.columns i ON i.table_name = 'loans_clean' AND i.column_name = f.field
           WHERE f."table" = 'loans' AND f.status LIKE 'approved%' AND f.permitted_use LIKE '%PD%' ORDER BY 1"""
    ).fetchall()
    feat_cols = BEHAVIOUR + ECONOMY
    feat_select = ", ".join(f"f.{c}" for c in feat_cols)
    orig_select = ", ".join(f'l."{f}" AS "o_{f}"' for f, _ in orig)
    fields = [(c, "behaviour", "categorical" if c.startswith(("ever_", "payment_")) else "numeric") for c in BEHAVIOUR]
    fields += [(c, "economy", "numeric") for c in ECONOMY]
    fields += [(f"o_{f}", "origination", "categorical" if "VARCHAR" in t else "numeric") for f, t in orig]

    if sample:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE stage_driver_rows AS
            SELECT {era} AS snapshot_era, (b.outcome_12m = 'default')::INT AS bad,
                   {feat_select}, {orig_select}
            FROM book_snapshots b
            JOIN stage_loan_month_features f ON f.loan_id = b.loan_id AND f.reporting_period = b.snapshot_month
            JOIN loans_clean l ON l.loan_id = b.loan_id
            WHERE MONTH(b.snapshot_month) = 12 AND b.default_status_adjusted = 'performing'
              AND b.outcome_12m IN ('default', 'no_default')
            """
        )
        return fields, ["stage_driver_rows"], "stage_driver_rows"

    # Partition qualifying December book_snapshots once by acquisition_quarter using a narrow 2-column loan map
    # Allows each quarter's feature Parquet file to join only its own loans and December snapshots
    snap_dir = stage_dir / "snap_by_q"
    driver_dir = stage_dir / "driver_rows"
    shutil.rmtree(snap_dir, ignore_errors=True)
    shutil.rmtree(driver_dir, ignore_errors=True)
    driver_dir.mkdir(parents=True)
    dec_months = [
        r[0]
        for r in con.execute(
            "SELECT DISTINCT snapshot_month FROM book_snapshots WHERE MONTH(snapshot_month) = 12 ORDER BY 1"
        ).fetchall()
    ]
    if not dec_months:
        raise RuntimeError("book_snapshots contains no December snapshot rows")
    dec_list = ", ".join(f"DATE '{m:%Y-%m-%d}'" for m in dec_months)
    con.execute(
        f"""
        COPY (
            SELECT b.loan_id, b.snapshot_month, (b.outcome_12m = 'default')::INT AS bad, l.acquisition_quarter
            FROM book_snapshots b
            JOIN (SELECT loan_id, acquisition_quarter FROM loans_clean) l ON l.loan_id = b.loan_id
            WHERE b.snapshot_month IN ({dec_list})
              AND b.default_status_adjusted = 'performing'
              AND b.outcome_12m IN ('default', 'no_default')
        ) TO '{snap_dir.as_posix()}' (FORMAT PARQUET, PARTITION_BY (acquisition_quarter))
        """
    )

    feat_proj = ", ".join(["loan_id", "reporting_period"] + feat_cols)
    orig_proj = ", ".join(["loan_id"] + [f'"{f}"' for f, _ in orig])
    part_sources = []
    for q in quarters:
        snap_q_dir = snap_dir / f"acquisition_quarter={q}"
        if not snap_q_dir.exists():
            continue
        q_sql = q.replace("'", "''")
        snap_glob = (snap_q_dir / "*.parquet").as_posix()
        feat_file = (REPO_ROOT / folder / f"{q}.parquet").as_posix()
        out_file = driver_dir / f"{q}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT {era} AS snapshot_era, b.bad, {feat_select}, {orig_select}
                FROM read_parquet('{snap_glob}', hive_partitioning=false) b
                JOIN (
                    SELECT {feat_proj}
                    FROM read_parquet('{feat_file}')
                    WHERE MONTH(reporting_period) = 12
                ) f ON f.loan_id = b.loan_id AND f.reporting_period = b.snapshot_month
                JOIN (
                    SELECT {orig_proj}
                    FROM loans_clean
                    WHERE acquisition_quarter = '{q_sql}'
                ) l ON l.loan_id = b.loan_id
            ) TO '{out_file.as_posix()}' (FORMAT PARQUET)
            """
        )
        part_sources.append(f"read_parquet('{out_file.as_posix()}')")
    shutil.rmtree(snap_dir, ignore_errors=True)
    full_glob = (driver_dir / "*.parquet").as_posix()
    return fields, part_sources, f"read_parquet('{full_glob}')"


def information_value(bands: pd.DataFrame) -> float:
    # IV with 0.5 added to empty cells so every band has a finite weight of evidence
    bad = bands["defaults"].astype(float).where(bands["defaults"] > 0, SMOOTHING)
    good = (bands["rows"] - bands["defaults"]).astype(float)
    good = good.where(good > 0, SMOOTHING)
    pb, pg = bad / bad.sum(), good / good.sum()
    return float(((pg - pb) * (pg / pb).apply(math.log)).sum())


def collect_categorical_bands(con, cat_fields: list[tuple[str, str, str]], part_sources: list[str]) -> pd.DataFrame:
    # Aggregate all categorical fields per quarter in one GROUPING SETS scan, then pool rare values (< 0.5%)
    # Avoids scanning hundreds of millions of driver rows once per categorical field and joining back
    if not cat_fields:
        return pd.DataFrame(columns=["field", "snapshot_era", "band_order", "band", "rows", "defaults"])
    con.execute(
        "CREATE OR REPLACE TEMP TABLE stage_cat_agg "
        "(field VARCHAR, snapshot_era VARCHAR, val VARCHAR, rows BIGINT, defaults BIGINT)"
    )
    names = [f for f, _, _ in cat_fields]
    val_exprs = ", ".join(
        f"COALESCE(NULLIF(TRIM(CAST(\"{f}\" AS VARCHAR)), ''), 'blank') AS v{i}"
        for i, f in enumerate(names)
    )
    field_case = "CASE " + " ".join(f"WHEN GROUPING(v{i}) = 0 THEN '{f}'" for i, f in enumerate(names)) + " END"
    val_coalesce = "COALESCE(" + ", ".join(f"CASE WHEN GROUPING(v{i}) = 0 THEN v{i} END" for i in range(len(names))) + ")"
    gsets = ", ".join(f"(snapshot_era, v{i})" for i in range(len(names)))
    for src in part_sources:
        con.execute(
            f"""
            INSERT INTO stage_cat_agg
            WITH base AS (SELECT snapshot_era, bad, {val_exprs} FROM {src})
            SELECT {field_case} AS field, snapshot_era, {val_coalesce} AS val,
                   COUNT(*)::BIGINT AS rows, SUM(bad)::BIGINT AS defaults
            FROM base
            GROUP BY GROUPING SETS ({gsets})
            """
        )
    grouped = con.execute(
        "SELECT field, snapshot_era, val, SUM(rows)::BIGINT AS rows, SUM(defaults)::BIGINT AS defaults "
        "FROM stage_cat_agg GROUP BY 1, 2, 3"
    ).df()
    con.execute("DROP TABLE IF EXISTS stage_cat_agg")

    parts = []
    for f in names:
        sub = grouped[grouped["field"] == f].copy()
        total_n = sub["rows"].sum()
        k_by_val = sub.groupby("val")["rows"].transform("sum")
        sub["band"] = sub["val"].where((sub["val"] == "blank") | (k_by_val >= RARE_SHARE * total_n), "other")
        agg = sub.groupby(["snapshot_era", "band"], as_index=False)[["rows", "defaults"]].sum()
        agg["field"] = f
        agg["band_order"] = 0
        parts.append(agg[["field", "snapshot_era", "band_order", "band", "rows", "defaults"]])
    return pd.concat(parts, ignore_index=True)


def collect_numeric_bands(con, num_fields: list[tuple[str, str, str]], part_sources: list[str], full_source: str) -> dict[str, pd.DataFrame]:
    # Compute exact decile cuts one numeric column at a time, then aggregate all numeric bands per quarter
    # Pre-aggregating (snapshot_era, band_order) eliminates multi-hundred-million-row MIN/MAX window sorts
    if not num_fields:
        return {}
    names = [f for f, _, _ in num_fields]
    con.execute("DROP TABLE IF EXISTS driver_cuts")
    for idx, field in enumerate(names):
        con.execute("DROP TABLE IF EXISTS tmp_cut")
        con.execute(
            f'CREATE TEMP TABLE tmp_cut AS '
            f'SELECT LIST_DISTINCT(QUANTILE_CONT("{field}", [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9])) AS "cuts_{idx}" '
            f'FROM {full_source} WHERE "{field}" IS NOT NULL'
        )
        if idx == 0:
            con.execute("CREATE TEMP TABLE driver_cuts AS SELECT * FROM tmp_cut")
        else:
            con.execute("CREATE TEMP TABLE driver_cuts_next AS SELECT * FROM driver_cuts CROSS JOIN tmp_cut")
            con.execute("DROP TABLE driver_cuts")
            con.execute("ALTER TABLE driver_cuts_next RENAME TO driver_cuts")
        con.execute("DROP TABLE IF EXISTS tmp_cut")

    band_exprs = ", ".join(
        f'd."{f}", CASE WHEN d."{f}" IS NULL THEN 99 '
        f'ELSE 1 + LEN(LIST_FILTER(c."cuts_{i}", lambda x: x < d."{f}")) END AS b{i}'
        for i, f in enumerate(names)
    )
    idx_case = "CASE " + " ".join(f"WHEN GROUPING(b{i}) = 0 THEN {i}" for i in range(len(names))) + " END"
    order_coalesce = "COALESCE(" + ", ".join(f"b{i}" for i in range(len(names))) + ")"
    min_max_cols = ", ".join(f'MIN("{f}") AS "min_{i}", MAX("{f}") AS "max_{i}"' for i, f in enumerate(names))
    gsets = ", ".join(f"(snapshot_era, b{i})" for i in range(len(names)))

    def part_query(src: str) -> str:
        return (
            f"WITH banded AS (SELECT d.snapshot_era, d.bad, {band_exprs} FROM {src} d CROSS JOIN driver_cuts c) "
            f"SELECT {idx_case} AS field_idx, snapshot_era, {order_coalesce} AS band_order, "
            f"COUNT(*)::BIGINT AS rows, SUM(bad)::BIGINT AS defaults, {min_max_cols} "
            f"FROM banded GROUP BY GROUPING SETS ({gsets})"
        )

    con.execute(f"CREATE OR REPLACE TEMP TABLE stage_num_agg AS {part_query(part_sources[0])} LIMIT 0")
    for src in part_sources:
        con.execute(f"INSERT INTO stage_num_agg {part_query(src)}")
    con.execute("DROP TABLE IF EXISTS driver_cuts")

    result = {}
    for idx, f in enumerate(names):
        result[f] = con.execute(
            f"""
            WITH era_agg AS (
                SELECT snapshot_era, band_order,
                       MIN("min_{idx}") AS min_v, MAX("max_{idx}") AS max_v,
                       SUM(rows)::BIGINT AS rows, SUM(defaults)::BIGINT AS defaults
                FROM stage_num_agg
                WHERE field_idx = {idx}
                GROUP BY 1, 2
            )
            SELECT snapshot_era, band_order,
                   CASE WHEN band_order = 99 THEN 'blank'
                        ELSE MIN(min_v) OVER (PARTITION BY band_order) || ' to '
                             || MAX(max_v) OVER (PARTITION BY band_order) END AS band,
                   rows, defaults
            FROM era_agg
            """
        ).df()
    con.execute("DROP TABLE IF EXISTS stage_num_agg")
    return result


def stage_driver_tables(
    con,
    fields: list[tuple[str, str, str]],
    part_sources: list[str],
    full_source: str,
) -> None:
    # Build staged band counts, information value, rank-order checks, and correlated pairs tables
    # Uses batched grouping sets for counts and a single streaming pass for pairwise correlations
    cat_fields = [item for item in fields if item[2] == "categorical"]
    num_fields = [item for item in fields if item[2] == "numeric"]
    cat_df = collect_categorical_bands(con, cat_fields, part_sources)
    num_dfs = collect_numeric_bands(con, num_fields, part_sources, full_source)

    band_rows, strength = [], []
    for field, source, kind in fields:
        if kind == "categorical":
            df = cat_df[cat_df["field"] == field][["snapshot_era", "band_order", "band", "rows", "defaults"]]
        else:
            df = num_dfs[field]
        overall = df.groupby(["band_order", "band"], as_index=False)[["rows", "defaults"]].sum()
        overall["default_rate"] = overall["defaults"] / overall["rows"]
        name = field.removeprefix("o_")
        band_rows += [(name, source, int(r.band_order), r.band, int(r.rows), int(r.defaults), float(r.default_rate))
                      for r in overall.itertuples()]
        ordered = overall[(overall["band_order"] > 0) & (overall["band_order"] < 99)].sort_values("band_order")
        rates = ordered["default_rate"].tolist()
        rank_holds = None
        spearman = None
        if len(rates) >= 2:
            diffs = [b - a for a, b in zip(rates, rates[1:])]
            rank_holds = all(d >= 0 for d in diffs) or all(d <= 0 for d in diffs)
            spearman = float(pd.Series(range(len(rates))).corr(pd.Series(rates), method="spearman"))
        strength.append((name, source, "all", information_value(overall), rank_holds, spearman))
        for era, g in df.groupby("snapshot_era"):
            g = g.groupby(["band_order", "band"], as_index=False)[["rows", "defaults"]].sum()
            if g["defaults"].sum() > 0:
                strength.append((name, source, era, information_value(g), None, None))
    bands = pd.DataFrame(band_rows, columns=["field", "source", "band_order", "band", "rows", "defaults", "default_rate"])
    strength_df = pd.DataFrame(strength, columns=["field", "source", "scope", "information_value", "rank_order_holds",
                                                  "spearman_band_rank_vs_rate"])
    con.execute("CREATE OR REPLACE TABLE stage_risk_driver_bands AS SELECT * FROM bands ORDER BY field, band_order, band")
    con.execute("CREATE OR REPLACE TABLE stage_risk_driver_strength AS SELECT * FROM strength_df "
                "ORDER BY scope = 'all' DESC, information_value DESC")

    numeric = [f for f, _, k in fields if k == "numeric"]
    pairs = [(a, b) for i, a in enumerate(numeric) for b in numeric[i + 1:]]
    corr = con.execute(
        "SELECT " + ", ".join(f'CORR("{a}"::DOUBLE, "{b}"::DOUBLE)' for a, b in pairs) + f" FROM {full_source}"
    ).fetchone()
    high = [(a.removeprefix("o_"), b.removeprefix("o_"), float(r)) for (a, b), r in zip(pairs, corr)
            if r is not None and abs(r) > HIGH_CORRELATION]
    frame = pd.DataFrame(high, columns=["field_a", "field_b", "pearson_r"])
    con.execute("CREATE OR REPLACE TABLE stage_risk_driver_pairs AS SELECT * FROM frame ORDER BY ABS(pearson_r) DESC")


def spot_check_sql() -> str:
    # Recompute every lagged feature and economy join for random rows with correlated subqueries
    # Reads the small spot_loans and spot_hist tables rather than scanning full history per feature
    def prior(expr: str, months: int | None = None) -> str:
        since = f"AND m.reporting_period >= p.reporting_period - INTERVAL {months} MONTH" if months else ""
        return (f"(SELECT {expr} FROM spot_hist m WHERE m.loan_id = p.loan_id "
                f"AND m.reporting_period < p.reporting_period {since})")

    def last_row(expr: str, source: str = "spot_hist", where: str = "") -> str:
        # Take the value on the latest earlier row (optionally of a subset), keeping NULL if present
        return (f"(SELECT {expr} FROM {source} m WHERE m.loan_id = p.loan_id AND m.reporting_period < p.reporting_period "
                f"{where} ORDER BY m.reporting_period DESC LIMIT 1)")

    expected = {
        "months_behind_last_month": last_row("m.months_behind"),
        "worst_arrears_6m": prior("MAX(m.months_behind)", 6),
        "worst_arrears_12m": prior("MAX(m.months_behind)", 12),
        "months_since_last_arrears": "DATEDIFF('month', " + prior(
            "MAX(m.reporting_period) FILTER (WHERE m.months_behind > 0)") + ", p.reporting_period)",
        "ever_modified": "COALESCE(" + prior("BOOL_OR(m.modified)") + ", FALSE)",
        "ever_forbearance_12m": "COALESCE(" + prior("BOOL_OR(m.forbearance_plan = 'forbearance')", 12) + ", FALSE)",
        "payment_deferral_12m": "COALESCE(" + prior("BOOL_OR(m.payment_deferral <> 'none')", 12) + ", FALSE)",
        "balance_paid_down_share": "1 - " + last_row("m.current_upb::DOUBLE", where="AND NOT m.upb_estimated "
                                                                                 "AND m.current_upb IS NOT NULL")
                                   + " / (SELECT orig_upb::DOUBLE FROM spot_loans l WHERE l.loan_id = p.loan_id)",
        "current_ltv_known": last_row("m.current_ltv_known", "spot_ltv",
                                      "AND NOT m.upb_estimated AND m.current_ltv_known IS NOT NULL"),
        "unemployment_known_pct": "(SELECT e.unemployment_known_pct::DOUBLE FROM economy_monthly e "
                                  "WHERE e.period = p.reporting_period - INTERVAL 1 MONTH)",
        "rate_incentive": "(SELECT l.note_rate FROM spot_loans l WHERE l.loan_id = p.loan_id) - (SELECT "
                          "e.new_loan_rate_pct FROM economy_monthly e WHERE e.period = p.reporting_period - INTERVAL 1 MONTH)",
        "orig_unemployment_pct": "(SELECT e.unemployment_known_pct::DOUBLE FROM economy_monthly e, spot_loans l "
                                 "WHERE l.loan_id = p.loan_id AND e.period = l.origination_month - INTERVAL 1 MONTH)",
        "unemployment_change_12m": "(SELECT (e.unemployment_known_pct - e12.unemployment_known_pct)::DOUBLE "
                                   "FROM economy_monthly e, economy_monthly e12 WHERE e.period = p.reporting_period - INTERVAL 1 MONTH "
                                   "AND e12.period = p.reporting_period - INTERVAL 13 MONTH)",
        "state_hpi_change_12m": "(SELECT h.house_price_index_known_sa / h12.house_price_index_known_sa - 1 "
                                "FROM state_house_prices_monthly h, state_house_prices_monthly h12 "
                                "WHERE h.state = p.index_state AND h.period = p.reporting_period - INTERVAL 1 MONTH "
                                "AND h12.state = p.index_state AND h12.period = p.reporting_period - INTERVAL 13 MONTH)",
        "orig_fed_funds_pct": "(SELECT e.federal_funds_known_pct::DOUBLE FROM economy_monthly e, spot_loans l "
                              "WHERE l.loan_id = p.loan_id AND e.period = l.origination_month - INTERVAL 1 MONTH)",
        "orig_national_hpi_change_12m": "(SELECT (e.national_hpi_known_sa / e12.national_hpi_known_sa - 1)::DOUBLE "
                                        "FROM economy_monthly e, economy_monthly e12, spot_loans l WHERE l.loan_id = p.loan_id "
                                        "AND e.period = l.origination_month - INTERVAL 1 MONTH AND e12.period = l.origination_month - INTERVAL 13 MONTH)",
    }
    differs = ", ".join(
        # NULL-safe: a blank on one side only counts as a difference
        f"COUNT(*) FILTER (WHERE (p.{f} IS NULL) <> (({e}) IS NULL) OR ABS(p.{f}::DOUBLE - ({e})::DOUBLE) > 1e-9) "
        f"AS {f}" for f, e in expected.items())
    return (f"WITH p AS (SELECT * FROM spot_rows) "
            f"SELECT COUNT(*) AS rows_checked, {differs} FROM p")


def run_checks(con, checks: Checks, duplicates: int, cut: date, population: int) -> None:
    # Verify feature row count matches clean rows, recompute sampled rows, and check driver band totals and IV
    # Filter spot history and loan lookup by sampled quarters and project only required columns
    rows, clean = con.execute(
        f"SELECT (SELECT COUNT(*) FROM loan_month_features), "
        f"(SELECT COUNT(*) FROM loan_months_clean WHERE reporting_period <= DATE '{cut}')").fetchone()
    checks.add("feature_rows_equal_clean_rows", rows == clean and duplicates == 0,
               f"features={rows:,}, loan_months_clean up to the cut={clean:,}, duplicate keys={duplicates}")

    con.execute(f"CREATE OR REPLACE TEMP TABLE spot_rows AS SELECT * FROM loan_month_features "
                f"USING SAMPLE {SPOT_CHECK_ROWS} ROWS (reservoir, 42)")
    spot_quarters = [
        r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM spot_rows ORDER BY 1").fetchall()
    ]
    q_filter = (
        "acquisition_quarter IN (" + ", ".join(f"'{q.replace(chr(39), chr(39)*2)}'" for q in spot_quarters) + ") AND "
        if spot_quarters else ""
    )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE spot_loans AS "
        f"SELECT loan_id, orig_upb, orig_ltv, property_state, note_rate, origination_month "
        f"FROM loans_clean WHERE {q_filter} loan_id IN (SELECT loan_id FROM spot_rows)"
    )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE spot_hist AS "
        f"SELECT loan_id, reporting_period, months_behind, modified, forbearance_plan, "
        f"payment_deferral, upb_estimated, current_upb "
        f"FROM loan_months_clean WHERE {q_filter} loan_id IN (SELECT loan_id FROM spot_rows)"
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE spot_ltv AS
        WITH idx_states AS (SELECT DISTINCT state FROM state_house_prices_monthly),
        loans_v AS (
            SELECT l.loan_id, l.origination_month,
                   l.orig_upb::DOUBLE / (l.orig_ltv / 100.0) AS origination_value,
                   COALESCE(s.state, 'US') AS index_state
            FROM spot_loans l
            LEFT JOIN idx_states s ON s.state = l.property_state
            WHERE l.orig_ltv > 0
        )
        SELECT c.loan_id, c.reporting_period,
               (100 * c.current_upb::DOUBLE)
                   / ((v.origination_value * hm.house_price_index_known_sa) / ho.house_price_index_known_sa)
                   AS current_ltv_known,
               c.upb_estimated
        FROM spot_hist c
        JOIN loans_v v USING (loan_id)
        LEFT JOIN state_house_prices_monthly hm ON hm.state = v.index_state AND hm.period = c.reporting_period
        LEFT JOIN state_house_prices_monthly ho ON ho.state = v.index_state AND ho.period = v.origination_month
        """
    )
    spot = con.execute(spot_check_sql()).df().iloc[0]
    wrong = {k: int(v) for k, v in spot.items() if k != "rows_checked" and v}
    checks.add("features_use_earlier_months_only", spot["rows_checked"] > 0 and not wrong,
               f"random rows checked={int(spot['rows_checked']):,}, features recomputed={len(spot) - 1}, "
               f"differing={wrong or 0}")
    bad_sums = con.execute(f"SELECT COUNT(*) FROM (SELECT field FROM risk_driver_bands GROUP BY 1 "
                           f"HAVING SUM(rows) <> {population})").fetchone()[0]
    checks.add("bands_add_to_rows", bad_sums == 0, f"population_rows={population:,}, fields_not_adding_up={bad_sums}")
    negative = con.execute("SELECT COUNT(*) FROM risk_driver_strength WHERE information_value < 0").fetchone()[0]
    checks.add("information_value_not_negative", negative == 0, f"negative={negative}")


def write_outputs(con, output_dir: Path, sample: bool) -> list[Path]:
    # Three CSVs and a ranked IV chart coloured by source
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in ("risk_driver_bands", "risk_driver_strength", "risk_driver_pairs"):
        path = output_dir / f"{table}.csv"
        con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
        paths.append(path)
    rows = con.execute("SELECT field, source, information_value FROM risk_driver_strength WHERE scope = 'all' "
                       "ORDER BY information_value DESC LIMIT 25").fetchall()
    colours = {"behaviour": "#c53030", "origination": "#2b6cb0", "economy": "#68a063"}
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh([r[0] for r in rows], [r[2] for r in rows], color=[colours[r[1]] for r in rows])
    ax.invert_yaxis()
    for s, c in colours.items():
        ax.barh([], [], color=c, label=s)
    ax.axvline(0.5, color="#4a5568", ls=":", lw=1)
    ax.set_xlabel("Information value (12-month default, December books)")
    ax.legend(frameon=False, loc="lower right")
    lead = {}
    for f, src, iv in rows:
        lead.setdefault(src, (f, iv))
    ax.set_title("Strongest driver by source: " + "; ".join(f"{src} {f} (IV {iv:.2f})" for src, (f, iv) in lead.items())
                 + "\n"
                 f"Top 25 risk drivers ({'sample' if sample else 'full'} database)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart = output_dir / "risk_driver_strength.png"
    fig.savefig(chart, dpi=150)
    plt.close(fig)
    return paths + [chart]


def main() -> None:
    # Stage features, population, and driver tables in autocommit mode, then promote and check in one transaction
    # A failed staging step or check cleans up staging artifacts and rolls back so earlier tables stay intact
    args = parse_args()
    checks = Checks()
    config = settings()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    cut = date.fromisoformat(config["data"]["data_cut_month"] + "-01")
    folder = new_parquet_folder(FEATURE_FOLDER)
    stage_dir = REPO_ROOT / config["duckdb"]["temp_directory"] / f"loan_month_features_stage_{os.getpid()}"
    con = connect(sample=args.sample, read_only=False)
    committed = False
    try:
        cleanup_staging(con, stage_dir)
        quarters = load_quarters(con, cut)
        duplicates = stage_features(con, quarters, args.sample, cut, folder)
        fields, part_sources, full_source = stage_population(con, quarters, args.sample, config, folder, stage_dir)
        population = con.execute(f"SELECT COUNT(*) FROM {full_source}").fetchone()[0]
        stage_driver_tables(con, fields, part_sources, full_source)

        con.execute("BEGIN TRANSACTION")
        try:
            if args.sample:
                con.execute("CREATE OR REPLACE TABLE loan_month_features AS SELECT * FROM stage_loan_month_features")
            else:
                con.execute(f"CREATE OR REPLACE VIEW loan_month_features AS SELECT * FROM read_parquet('{folder}/*.parquet')")
            con.execute("CREATE OR REPLACE TABLE risk_driver_bands AS SELECT * FROM stage_risk_driver_bands")
            con.execute("CREATE OR REPLACE TABLE risk_driver_strength AS SELECT * FROM stage_risk_driver_strength")
            con.execute("CREATE OR REPLACE TABLE risk_driver_pairs AS SELECT * FROM stage_risk_driver_pairs")

            top = con.execute("SELECT field, information_value FROM risk_driver_strength WHERE scope = 'all' "
                              "ORDER BY information_value DESC LIMIT 5").fetchall()
            pairs = con.execute("SELECT COUNT(*) FROM risk_driver_pairs").fetchone()[0]
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Control totals: feature rows={con.execute('SELECT COUNT(*) FROM loan_month_features').fetchone()[0]:,}, "
                  f"fields screened={len(fields)}, population rows={population:,}, pairs |r|>0.7={pairs}; top IV: "
                  + ", ".join(f"{f}={v:.2f}" for f, v in top))
            run_checks(con, checks, duplicates, cut, population)
            checks.finish()
            record_run(con, "1.22", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
                shutil.rmtree(REPO_ROOT / folder, ignore_errors=True)
            elif not args.sample:
                remove_other_parquet_folders(FEATURE_FOLDER, folder)
        for path in write_outputs(con, output_dir, args.sample):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        try:
            if not committed and not args.sample:
                shutil.rmtree(REPO_ROOT / folder, ignore_errors=True)
            cleanup_staging(con, stage_dir)
        finally:
            con.close()


if __name__ == "__main__":
    main()
