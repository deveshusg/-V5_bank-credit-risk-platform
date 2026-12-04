import argparse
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
import duckdb
import numpy as np
import pandas as pd
from statistics import NormalDist

from residential_mortgages.shared import (Checks, connect, new_parquet_folder, record_run, regulatory_parameters,
                                         remove_other_parquet_folders, settings)

SNAPSHOT_FOLDER = "data/clean/book_snapshots"
CRISIS_YEARS = (2007, 2010)  # left out of the second long-run average
MIN_YEARS = 5  # Basel CRE36.82: at least five years of data for retail PD
DOWNTURN_TOP_RATES = 3
DOWNTURN_HPI_FALL = -5.0  # national house prices down more than 5% over the outcome year


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.20 book snapshots and outcome windows")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def add_months(d: date, n: int) -> date:
    # Advance a first-of-month calendar date by n months
    # Convert year and month to total months, add n, and map back to day 1
    return date(d.year + (d.month - 1 + n) // 12, (d.month - 1 + n) % 12 + 1, 1)


def snapshot_months(config: dict, first_month: date, cut: date) -> list[date]:
    # Every December from the first data year to the cut, plus each of the last 24 months up to and including the cut
    # Filter the union to [first_month, cut] and return in chronological order
    w = config["windows"]
    months = {date(y, int(w["snapshot_month_of_year"]), 1) for y in range(first_month.year, cut.year + 1)}
    months |= {add_months(cut, -i) for i in range(int(w["monthly_snapshots_last_months"]))}
    return sorted(m for m in months if first_month <= m <= cut)


def load_quarters(con, cut: date) -> tuple[list[str], date]:
    # Validate whole-table quarters, key integrity, and cut-date bounds before per-quarter work
    # Check non-blank valid quarters and null keys before any date filter, and return ordered quarters and min date
    quarters = [r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM loans ORDER BY 1").fetchall()]
    bad_loans_q = [q for q in quarters if q is None or not str(q).strip()]
    if bad_loans_q:
        raise RuntimeError(f"loans contains blank acquisition_quarter values: {bad_loans_q}")
    known = set(quarters)

    lc_stats = con.execute(
        "SELECT acquisition_quarter, COUNT(*) FILTER (WHERE loan_id IS NULL) "
        "FROM loans_clean GROUP BY 1"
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
        "MIN(reporting_period) AS min_rp, "
        "MAX(reporting_period) AS max_rp "
        "FROM loan_months_clean GROUP BY 1"
    ).fetchall()
    bad_lm = [q for q, _, _, _ in lm_stats if q is None or not str(q).strip() or q not in known]
    if bad_lm:
        raise RuntimeError(f"loan_months_clean contains blank or unknown acquisition_quarter values: {bad_lm}")
    null_rows = sum(n for _, n, _, _ in lm_stats)
    if null_rows:
        raise RuntimeError(f"loan_months_clean contains {null_rows} rows with NULL loan_id or reporting_period")
    over_cut = [(q, mx) for q, _, _, mx in lm_stats if mx is not None and mx > cut]
    if over_cut:
        raise RuntimeError(f"loan_months_clean contains rows after data_cut_month {cut}: {over_cut}")

    ep_stats = con.execute(
        "SELECT acquisition_quarter, COUNT(*) FILTER (WHERE loan_id IS NULL) "
        "FROM default_episodes GROUP BY 1"
    ).fetchall()
    bad_ep = [q for q, _ in ep_stats if q is None or not str(q).strip() or q not in known]
    if bad_ep:
        raise RuntimeError(f"default_episodes contains blank or unknown acquisition_quarter values: {bad_ep}")
    if sum(n for _, n in ep_stats):
        raise RuntimeError("default_episodes contains NULL loan_id values")

    first = min(mn for _, _, mn, _ in lm_stats if mn is not None)
    return quarters, first


def cleanup_staging(con) -> None:
    # Remove per-quarter temporary tables and cross-quarter staging tables
    # Safe to call in autocommit mode before staging, after commit, or on failure
    for table in (
        "q_loans",
        "q_seen",
        "q_ep",
        "q_rel",
        "q_exits",
        "q_end_months",
        "q_snap_ep",
        "q_snap_exits",
        "snap_map",
        "end_months_tbl",
        "needed_months_tbl",
        "stage_book_summary",
        "stage_book_snapshots",
    ):
        con.execute(f"DROP TABLE IF EXISTS {table}")


def drop_quarter_temps(con) -> None:
    # Drop per-quarter temporary tables between iterations
    # Keep cross-quarter lookup tables while releasing all prior-quarter memory immediately
    for table in ("q_loans", "q_seen", "q_ep", "q_rel", "q_exits", "q_end_months", "q_snap_ep", "q_snap_exits"):
        con.execute(f"DROP TABLE IF EXISTS {table}")


def setup_snapshot_maps(con, months: list[date], config: dict, cut: date) -> None:
    # Materialise tiny lookup tables for snapshot months, 12-month end dates, and required reporting dates
    # Keep these small temp tables for all quarters so monthly scans filter to needed dates only
    outcome_months = int(config["windows"]["outcome_months"])
    for tbl in ("snap_map", "end_months_tbl", "needed_months_tbl"):
        con.execute(f"DROP TABLE IF EXISTS {tbl}")
    con.execute("CREATE TEMP TABLE snap_map (snapshot_month DATE, end_month DATE)")
    con.executemany(
        "INSERT INTO snap_map VALUES (?, ?)",
        [(s, add_months(s, outcome_months)) for s in months],
    )
    con.execute(
        f"""
        CREATE TEMP TABLE end_months_tbl AS
        SELECT DISTINCT end_month
        FROM snap_map
        WHERE end_month <= DATE '{cut}'
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE needed_months_tbl AS
        SELECT snapshot_month AS month FROM snap_map
        UNION
        SELECT end_month AS month FROM end_months_tbl
        """
    )


def quarter_snapshot_select_sql(config: dict, cut: date) -> str:
    # Build the final per-quarter snapshot SELECT from staged quarter temp tables
    # Join loan attributes, state HPI ratios, default episodes, exit windows, and end-month presence
    oot = date.fromisoformat(config["windows"]["out_of_time_from"] + "-01")
    return f"""
        WITH base AS (
            SELECT m.reporting_period AS snapshot_month,
                   m.loan_id,
                   m.balance,
                   m.upb_estimated,
                   m.note_rate,
                   m.remaining_term,
                   DATEDIFF('month', l.origination_month, m.reporting_period) AS months_on_book,
                   l.occupancy,
                   l.num_units,
                   l.loan_purpose,
                   l.era,
                   l.property_state,
                   CASE WHEN l.orig_ltv > 0
                        THEN (l.origination_value * hm.house_price_index_sa) / l.ho_idx
                   END AS indexed_property_value,
                   CASE WHEN l.orig_ltv > 0
                        THEN (l.origination_value * hm.house_price_index_known_sa) / l.ho_known_idx
                   END AS indexed_property_value_known,
                   l.origination_value,
                   m.months_behind,
                   CASE WHEN COALESCE(ep.in_adj_ep, FALSE)
                        THEN CASE WHEN m.months_behind = 0 THEN 'in_probation' ELSE 'in_default' END
                        ELSE 'performing' END AS default_status_adjusted,
                   CASE WHEN COALESCE(ep.in_rep_ep, FALSE)
                        THEN CASE WHEN m.months_behind = 0 THEN 'in_probation' ELSE 'in_default' END
                        ELSE 'performing' END AS default_status_reported,
                   m.forbearance_plan,
                   CASE
                       WHEN COALESCE(ep.in_adj_ep, FALSE) THEN 'already_in_default'
                       WHEN ep.next_default_month IS NOT NULL THEN 'default'
                       WHEN ex.paid_off IS NOT NULL THEN 'no_default'
                       WHEN ex.other_exit IS NOT NULL THEN 'censored'
                       WHEN sm.end_month > DATE '{cut}' THEN 'censored'
                       WHEN em.loan_id IS NULL THEN 'censored'
                       ELSE 'no_default'
                   END AS outcome_12m,
                   CASE
                       WHEN COALESCE(ep.in_adj_ep, FALSE) THEN 'in default or probation at the snapshot'
                       WHEN ep.next_default_month IS NOT NULL THEN 'new default episode in the 12 months'
                       WHEN ex.paid_off IS NOT NULL THEN 'paid off without default'
                       WHEN ex.other_exit IS NOT NULL THEN 'other exit (06, 16, 96)'
                       WHEN sm.end_month > DATE '{cut}' THEN 'fewer than 12 months of data before the cut'
                       WHEN em.loan_id IS NULL THEN 'stopped reporting'
                       ELSE 'observed for 12 months'
                   END AS outcome_reason
            FROM q_rel m
            JOIN snap_map sm ON sm.snapshot_month = m.reporting_period
            JOIN q_loans l ON l.loan_id = m.loan_id
            LEFT JOIN state_house_prices_monthly hm
                   ON hm.state = l.index_state AND hm.period = m.reporting_period
            LEFT JOIN q_snap_ep ep ON ep.loan_id = m.loan_id AND ep.snapshot_month = m.reporting_period
            LEFT JOIN q_snap_exits ex ON ex.loan_id = m.loan_id AND ex.snapshot_month = m.reporting_period
            LEFT JOIN q_end_months em ON em.loan_id = m.loan_id AND em.reporting_period = sm.end_month
            WHERE NOT m.is_exit_month
        )
        SELECT snapshot_month,
               loan_id,
               balance,
               upb_estimated,
               note_rate,
               remaining_term,
               months_on_book,
               occupancy,
               num_units,
               loan_purpose,
               era,
               property_state,
               100 * balance / indexed_property_value AS current_ltv_indexed,
               100 * balance / LEAST(origination_value, indexed_property_value) AS current_ltv_downward,
               100 * balance / indexed_property_value_known AS current_ltv_known,
               months_behind,
               default_status_adjusted,
               default_status_reported,
               forbearance_plan,
               outcome_12m,
               outcome_reason,
               snapshot_month >= DATE '{oot}' AS out_of_time,
               CASE WHEN outcome_12m IN ('censored', 'already_in_default') THEN outcome_reason END AS excluded_reason
        FROM base
    """


def prepare_quarter_temps(con, quarter: str, validate: bool = True) -> None:
    # Extract one acquisition quarter's loans, episodes, snapshot rows, exits, and end-month flags
    # Validate quarter key integrity and uniqueness, then release intermediate tables as soon as consumed
    q = quarter.replace("'", "''")
    drop_quarter_temps(con)

    # Pre-join origination HPI and segment labels for this quarter's loans
    # Keeps loan attributes small in memory for the monthly and LTV joins
    con.execute(
        f"""
        CREATE TEMP TABLE q_loans AS
        SELECT l.loan_id,
               l.origination_month,
               COALESCE(l.occupancy_label, 'blank') AS occupancy,
               l.num_units,
               COALESCE(l.loan_purpose_label, 'blank') AS loan_purpose,
               l.era,
               COALESCE(NULLIF(TRIM(l.property_state), ''), 'blank') AS property_state,
               l.orig_ltv,
               CASE WHEN l.orig_ltv > 0 THEN l.orig_upb::DOUBLE / (l.orig_ltv / 100.0) END AS origination_value,
               COALESCE(s.state, 'US') AS index_state,
               ho.house_price_index_sa AS ho_idx,
               ho.house_price_index_known_sa AS ho_known_idx
        FROM loans_clean l
        LEFT JOIN (SELECT DISTINCT state FROM state_house_prices_monthly) s
               ON s.state = l.property_state
        LEFT JOIN state_house_prices_monthly ho
               ON ho.state = COALESCE(s.state, 'US') AND ho.period = l.origination_month
        WHERE l.acquisition_quarter = '{q}'
        """
    )

    if validate:
        # Verify no duplicate (loan_id, reporting_period) and no monthly loan missing from this quarter's loans
        # Proves uniqueness across all quarters because loans_clean loan_id is globally unique
        con.execute(
            f"""
            CREATE TEMP TABLE q_seen AS
            SELECT loan_id, COUNT(*) <> COUNT(DISTINCT reporting_period) AS has_dup
            FROM loan_months_clean
            WHERE acquisition_quarter = '{q}'
            GROUP BY 1
            """
        )
        dup_lm = con.execute("SELECT COUNT(*) FILTER (WHERE has_dup) FROM q_seen").fetchone()[0]
        if dup_lm:
            raise RuntimeError(f"loan_months_clean quarter {quarter} has {dup_lm} loans with duplicate reporting_period")
        missing_loan = con.execute(
            "SELECT COUNT(*) FROM q_seen s LEFT JOIN q_loans l USING (loan_id) WHERE l.loan_id IS NULL"
        ).fetchone()[0]
        if missing_loan:
            raise RuntimeError(f"loan_months_clean quarter {quarter} has {missing_loan} loans missing from loans_clean")
        con.execute("DROP TABLE IF EXISTS q_seen")

    con.execute(
        f"""
        CREATE TEMP TABLE q_ep AS
        SELECT loan_id, version, default_month, end_month, end_reason
        FROM default_episodes
        WHERE acquisition_quarter = '{q}'
        """
    )
    if validate:
        missing_ep = con.execute(
            "SELECT COUNT(*) FROM q_ep e LEFT JOIN q_loans l USING (loan_id) WHERE l.loan_id IS NULL"
        ).fetchone()[0]
        if missing_ep:
            raise RuntimeError(f"default_episodes quarter {quarter} has {missing_ep} rows missing from loans_clean")

    # Read only the columns and dates needed for snapshots, outcome end months, and exit checks
    # Scans this quarter's monthly data once instead of scanning all quarters once per snapshot month
    con.execute(
        f"""
        CREATE TEMP TABLE q_rel AS
        SELECT m.loan_id,
               m.reporting_period,
               m.current_upb::DOUBLE AS balance,
               m.upb_estimated,
               m.current_rate AS note_rate,
               m.months_to_maturity AS remaining_term,
               m.months_behind,
               m.forbearance_plan,
               m.is_exit_month,
               m.exit_code
        FROM loan_months_clean m
        WHERE m.acquisition_quarter = '{q}'
          AND (
              m.reporting_period IN (SELECT month FROM needed_months_tbl)
              OR (m.is_exit_month AND m.exit_code IN ('01', '06', '16', '96'))
          )
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE q_exits AS
        SELECT loan_id, reporting_period, exit_code
        FROM q_rel
        WHERE is_exit_month AND exit_code IN ('01', '06', '16', '96')
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE q_end_months AS
        SELECT r.loan_id, r.reporting_period
        FROM q_rel r
        JOIN end_months_tbl e ON e.end_month = r.reporting_period
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE q_snap_ep AS
        SELECT m.loan_id,
               m.reporting_period AS snapshot_month,
               COALESCE(BOOL_OR(e.version = 'adjusted'
                                AND e.default_month <= m.reporting_period
                                AND (m.reporting_period < e.end_month
                                     OR (e.end_reason <> 'cured' AND m.reporting_period <= e.end_month))),
                        FALSE) AS in_adj_ep,
               COALESCE(BOOL_OR(e.version = 'reported'
                                AND e.default_month <= m.reporting_period
                                AND (m.reporting_period < e.end_month
                                     OR (e.end_reason <> 'cured' AND m.reporting_period <= e.end_month))),
                        FALSE) AS in_rep_ep,
               MIN(e.default_month) FILTER (
                   WHERE e.version = 'adjusted'
                     AND e.default_month > m.reporting_period
                     AND e.default_month <= sm.end_month
               ) AS next_default_month
        FROM q_rel m
        JOIN snap_map sm ON sm.snapshot_month = m.reporting_period
        JOIN q_ep e ON e.loan_id = m.loan_id
        WHERE NOT m.is_exit_month
        GROUP BY 1, 2
        """
    )
    con.execute("DROP TABLE IF EXISTS q_ep")
    con.execute(
        """
        CREATE TEMP TABLE q_snap_exits AS
        SELECT m.loan_id,
               m.reporting_period AS snapshot_month,
               MIN(x.reporting_period) FILTER (WHERE x.exit_code = '01') AS paid_off,
               MIN(x.reporting_period) FILTER (WHERE x.exit_code IN ('06', '16', '96')) AS other_exit
        FROM q_rel m
        JOIN snap_map sm ON sm.snapshot_month = m.reporting_period
        JOIN q_exits x ON x.loan_id = m.loan_id
                       AND x.reporting_period > m.reporting_period
                       AND x.reporting_period <= sm.end_month
        WHERE NOT m.is_exit_month
        GROUP BY 1, 2
        """
    )
    con.execute("DROP TABLE IF EXISTS q_exits")


def stage_quarters(
    con,
    quarters: list[str],
    months: list[date],
    config: dict,
    cut: date,
    sample: bool,
    folder: str,
    stage_dir: Path,
) -> None:
    # Stage book snapshots one acquisition quarter at a time in autocommit mode before the transaction
    # Sample builds an on-disk staging table; full partitions to stage_dir then writes one Parquet per snapshot
    cleanup_staging(con)
    setup_snapshot_maps(con, months, config, cut)
    select_sql = quarter_snapshot_select_sql(config, cut)

    if sample:
        # Create an empty on-disk staging table with the exact target schema, then append each quarter
        # Running in autocommit mode prevents DuckDB from retaining old table versions in memory
        prepare_quarter_temps(con, quarters[0], validate=False)
        con.execute(f"CREATE OR REPLACE TABLE stage_book_snapshots AS {select_sql} LIMIT 0")
        for quarter in quarters:
            prepare_quarter_temps(con, quarter, validate=True)
            con.execute(f"INSERT INTO stage_book_snapshots {select_sql}")
        drop_quarter_temps(con)
        return

    # Write each quarter partitioned by snapshot month into stage_dir, then merge into one Parquet per month
    # Avoids scanning 3.3 billion monthly rows 48 times while keeping the exact per-snapshot Parquet layout
    shutil.rmtree(stage_dir, ignore_errors=True)
    for quarter in quarters:
        prepare_quarter_temps(con, quarter, validate=True)
        con.execute(
            f"COPY (SELECT *, STRFTIME(snapshot_month, '%Y-%m') AS snap_ym FROM ({select_sql})) "
            f"TO '{stage_dir.as_posix()}' (FORMAT PARQUET, PARTITION_BY (snap_ym), APPEND)"
        )
    drop_quarter_temps(con)

    out = REPO_ROOT / folder
    out.mkdir(parents=True)
    empty_sql = None
    for s in months:
        ym = s.isoformat()[:7]
        part_dir = stage_dir / f"snap_ym={ym}"
        out_file = out / f"{ym}.parquet"
        if part_dir.exists():
            con.execute(
                f"COPY (SELECT * FROM read_parquet('{(part_dir / '*.parquet').as_posix()}', hive_partitioning=false)) "
                f"TO '{out_file.as_posix()}' (FORMAT PARQUET)"
            )
        else:
            if empty_sql is None:
                prepare_quarter_temps(con, quarters[0], validate=False)
                empty_sql = f"{select_sql} LIMIT 0"
            con.execute(f"COPY ({empty_sql}) TO '{out_file.as_posix()}' (FORMAT PARQUET)")
            drop_quarter_temps(con)
    shutil.rmtree(stage_dir, ignore_errors=True)


def build_snapshots(con, sample: bool, folder: str) -> None:
    # Promote staged book_snapshots inside the active transaction so failed checks roll back cleanly
    # Sample copies from stage_book_snapshots; full repoints the book_snapshots view to the new folder
    if sample:
        con.execute("CREATE OR REPLACE TABLE book_snapshots AS SELECT * FROM stage_book_snapshots")
        return
    con.execute(f"CREATE OR REPLACE VIEW book_snapshots AS SELECT * FROM read_parquet('{folder}/*.parquet')")


def build_history(con, cut: date) -> None:
    # 12-month default rates per snapshot (performing loans with an observed outcome), by book and segment,
    # then long-run averages, downturn years with the reason, data sufficiency and the implied correlation
    con.execute(
        """
        CREATE OR REPLACE TABLE default_rate_history AS
        WITH p AS (SELECT * FROM book_snapshots WHERE outcome_12m IN ('default', 'no_default', 'censored'))
        SELECT snapshot_month,
               COALESCE(CASE WHEN GROUPING(era) = 0 THEN 'era' END, CASE WHEN GROUPING(occupancy) = 0 THEN 'occupancy' END,
                        CASE WHEN GROUPING(loan_purpose) = 0 THEN 'loan_purpose' END,
                        CASE WHEN GROUPING(property_state) = 0 THEN 'state' END, 'all') AS dimension,
               COALESCE(era, occupancy, loan_purpose, property_state, 'all') AS value,
               COUNT(*) AS performing_loans, COUNT(*) FILTER (WHERE outcome_12m = 'default') AS defaults,
               COUNT(*) FILTER (WHERE outcome_12m = 'no_default') AS no_default,
               COUNT(*) FILTER (WHERE outcome_12m = 'censored') AS censored,
               COUNT(*) FILTER (WHERE outcome_12m = 'default')
                 / NULLIF(COUNT(*) FILTER (WHERE outcome_12m <> 'censored'), 0) AS default_rate_count,
               SUM(balance) FILTER (WHERE outcome_12m = 'default')
                 / NULLIF(SUM(balance) FILTER (WHERE outcome_12m <> 'censored'), 0) AS default_rate_balance
        FROM p
        GROUP BY GROUPING SETS ((snapshot_month), (snapshot_month, era), (snapshot_month, occupancy),
                                (snapshot_month, loan_purpose), (snapshot_month, property_state))
        ORDER BY 1, 2, 3
        """
    )
    # Collapse book_snapshots once into a small status/reason summary table for censoring_heatmap and checks
    # Keeps only a few hundred grouped rows so downstream summaries and checks do not rescan all snapshot rows
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE stage_book_summary AS
        SELECT snapshot_month, default_status_adjusted, outcome_12m, outcome_reason, COUNT(*)::BIGINT AS n
        FROM book_snapshots
        GROUP BY 1, 2, 3, 4
        """
    )
    full = f"MONTH(snapshot_month) = 12 AND snapshot_month + INTERVAL 12 MONTH <= DATE '{cut}'"
    yearly = con.execute(
        f"""SELECT YEAR(r.snapshot_month) AS year, r.default_rate_count, r.performing_loans,
                   r.defaults + r.no_default AS observed,  -- the rate's own denominator (censored left out)
                   (SELECT e2.national_house_price_index_sa / e1.national_house_price_index_sa * 100 - 100
                    FROM economy_monthly e1, economy_monthly e2
                    WHERE e1.period = r.snapshot_month AND e2.period = r.snapshot_month + INTERVAL 12 MONTH) AS hpi_change
            FROM default_rate_history r WHERE dimension = 'all' AND {full} ORDER BY 1"""
    ).df()
    top = set(yearly.nlargest(DOWNTURN_TOP_RATES, "default_rate_count")["year"])
    rows = [
        ("long_run_average", float(yearly["default_rate_count"].mean()),
         f"simple average of {len(yearly)} December snapshots with a full 12-month outcome"),
        ("long_run_average_without_2007_2010",
         float(yearly[~yearly["year"].between(*CRISIS_YEARS)]["default_rate_count"].mean()),
         "same, leaving out snapshots from 2007 to 2010"),
    ]
    for _, r in yearly.iterrows():
        reasons = []
        if r["year"] in top:
            reasons.append(f"one of the {DOWNTURN_TOP_RATES} highest default rates ({r['default_rate_count']:.2%})")
        if r["hpi_change"] is not None and r["hpi_change"] < DOWNTURN_HPI_FALL:
            reasons.append(f"national house prices fell {r['hpi_change']:.1f}% over the outcome year")
        if reasons:
            rows.append((f"downturn_year_{int(r['year'])}", float(r["default_rate_count"]), "; ".join(reasons)))

    # One-factor model: probit(default rate) has variance rho / (1 - rho), so rho = v / (1 + v)
    # Years with no default have no probit value and are left out (said in the note)
    # Binomial noise in each yearly rate also adds probit variance, about p(1-p) / (n phi(z)^2); it is taken off
    # (floored at 0) for the second estimate. Changes in book mix are not removed, so both are descriptive only
    nd = NormalDist()
    used = yearly[(yearly["default_rate_count"] > 0) & (yearly["default_rate_count"] < 1)]
    rates, ns = list(used["default_rate_count"]), list(used["observed"])
    z = [nd.inv_cdf(x) for x in rates]
    v = float(np.var(z, ddof=1)) if len(rates) > 1 else float("nan")
    noise = float(np.mean([p * (1 - p) / (n * nd.pdf(q) ** 2) for p, n, q in zip(rates, ns, z)])) if rates else 0.0
    rho = v / (1 + v)
    rho_net = max(v - noise, 0.0) / (1 + max(v - noise, 0.0))
    reg_rho = float(regulatory_parameters()["mortgage_asset_correlation"]["value"])
    rows.append(("implied_asset_correlation", rho,
                 f"method of moments on probit yearly rates, {len(rates)} of {len(yearly)} years "
                 f"(years with no default left out); capital uses {reg_rho} (CRE31.14). Descriptive check only: "
                 "includes sampling noise and book-mix change"))
    rows.append(("implied_asset_correlation_net_of_sampling_noise", rho_net,
                 "same, after taking off the binomial sampling variance of each yearly rate; book-mix change "
                 "still included. Descriptive check only"))
    frame = pd.DataFrame(rows, columns=["measure", "value", "note"])
    con.execute("CREATE OR REPLACE TABLE default_rate_summary AS SELECT * FROM frame")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE implied_correlation AS
        SELECT {rho}::DOUBLE AS implied_asset_correlation,
               {rho_net}::DOUBLE AS implied_asset_correlation_net_of_sampling_noise,
               {reg_rho}::DOUBLE AS capital_asset_correlation,
               {len(rates)} AS years_used,
               {len(yearly)} AS years_available
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE data_sufficiency AS  -- a year counts only if it has loans with an observed outcome
        SELECT dimension, value, COUNT(*) FILTER (WHERE defaults + no_default > 0) AS years_of_history,
               SUM(defaults) AS defaults, COUNT(*) FILTER (WHERE defaults + no_default > 0) >= {MIN_YEARS} AS meets_5_years,
               'Basel CRE36.82: at least 5 years of data for retail PD' AS rule
        FROM default_rate_history WHERE {full} GROUP BY 1, 2 ORDER BY 1, 2
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE censoring_heatmap AS
        SELECT YEAR(snapshot_month) AS snapshot_year, outcome_reason AS reason, SUM(n)::BIGINT AS loans,
               CAST(NULL AS DOUBLE) AS share_of_performing
        FROM stage_book_summary
        WHERE default_status_adjusted = 'performing' AND MONTH(snapshot_month) = 12
          AND outcome_12m = 'censored'
        GROUP BY 1, 2
        UNION ALL
        SELECT YEAR(snapshot_month), 'not censored', SUM(n)::BIGINT, NULL
        FROM stage_book_summary
        WHERE default_status_adjusted = 'performing' AND MONTH(snapshot_month) = 12
          AND outcome_12m <> 'censored'
        GROUP BY 1
        """
    )
    con.execute(
        """
        UPDATE censoring_heatmap c SET share_of_performing = c.loans / t.n
        FROM (SELECT snapshot_year, SUM(loans) AS n FROM censoring_heatmap GROUP BY 1) t
        WHERE t.snapshot_year = c.snapshot_year
        """
    )


def known_answer_outcomes(config: dict) -> list[str]:
    # Hand-made loans in a throwaway in-memory database, run through the quarter builder; returns mismatches
    # Tests all 8 loans on a 2025 cut plus the 9th cut-boundary case on a 2021-11 cut
    s = date(2020, 12, 1)
    expected = {  # loan: (months seen after the snapshot, exit code at the last month, default month, outcome)
        "A_default": (12, None, date(2021, 5, 1), "default"),
        "B_payoff": (3, "01", None, "no_default"),
        "C_other_exit": (4, "06", None, "censored"),
        "D_stopped": (8, None, None, "censored"),
        "E_observed": (12, None, None, "no_default"),
        "F_default_at_month_12": (12, None, date(2021, 12, 1), "default"),
        "G_default_at_month_13": (13, None, date(2022, 1, 1), "no_default"),
        "H_in_default_at_snapshot": (12, None, date(2020, 10, 1), "already_in_default"),
    }
    m = duckdb.connect()
    m.execute(
        "CREATE TABLE loan_months_clean (loan_id VARCHAR, acquisition_quarter VARCHAR, reporting_period DATE, "
        "current_upb DOUBLE, upb_estimated BOOLEAN, current_rate DOUBLE, months_to_maturity INT, "
        "months_behind INT, forbearance_plan VARCHAR, is_exit_month BOOLEAN, exit_code VARCHAR)"
    )
    m.execute(
        "CREATE TABLE default_episodes (loan_id VARCHAR, acquisition_quarter VARCHAR, version VARCHAR, "
        "default_month DATE, end_month DATE, end_reason VARCHAR)"
    )
    m.execute(
        "CREATE TABLE loans_clean (loan_id VARCHAR, acquisition_quarter VARCHAR, origination_month DATE, "
        "occupancy_label VARCHAR, num_units INT, loan_purpose_label VARCHAR, era VARCHAR, "
        "property_state VARCHAR, orig_ltv INT, orig_upb DOUBLE)"
    )
    m.execute(
        "CREATE TABLE state_house_prices_monthly (state VARCHAR, period DATE, "
        "house_price_index_sa DOUBLE, house_price_index_known_sa DOUBLE)"
    )
    for loan, (seen, code, dflt, _) in expected.items():
        m.execute(
            "INSERT INTO loans_clean VALUES (?, '2019Q1', DATE '2019-01-01', 'owner', 1, 'purchase', 'x', 'CA', 80, 100)",
            [loan],
        )
        for i in range(seen + 1):
            last = i == seen and code is not None
            m.execute(
                "INSERT INTO loan_months_clean VALUES (?, '2019Q1', ?, 100, false, 4, 300, ?, 'none', ?, ?)",
                [loan, add_months(s, i), 3 if loan.startswith("H") else 0, last, code if last else None],
            )
        if dflt:
            m.execute(
                "INSERT INTO default_episodes VALUES (?, '2019Q1', 'adjusted', ?, ?, 'cured')",
                [loan, dflt, add_months(dflt, 6)],
            )
    cut_full = date(2025, 12, 1)
    setup_snapshot_maps(m, [s], config, cut_full)
    prepare_quarter_temps(m, "2019Q1", validate=True)
    got = dict(m.execute(f"SELECT loan_id, outcome_12m FROM ({quarter_snapshot_select_sql(config, cut_full)})").fetchall())
    # cut boundary: same loan E, but the cut falls before its 12 months end
    cut_early = date(2021, 11, 1)
    setup_snapshot_maps(m, [s], config, cut_early)
    prepare_quarter_temps(m, "2019Q1", validate=True)
    got["E_cut_before_month_12"] = m.execute(
        f"SELECT outcome_12m FROM ({quarter_snapshot_select_sql(config, cut_early)}) WHERE loan_id = 'E_observed'"
    ).fetchone()[0]
    want = {k: v[3] for k, v in expected.items()} | {"E_cut_before_month_12": "censored"}
    m.close()
    return [f"{k}: got {got.get(k)}, expected {v}" for k, v in want.items() if got.get(k) != v]


def run_checks(con, months: list[date], cut: date, checks: Checks, config: dict, sample: bool, folder: str) -> None:
    # Rows = open loans per snapshot; outcomes add up; no new default labelled no_default;
    # censored share printed; long-run average between the lowest and highest yearly rate
    bad = con.execute(
        """
        SELECT COUNT(*) FROM (SELECT snapshot_month, SUM(n)::BIGINT AS n FROM stage_book_summary GROUP BY 1) b
        FULL JOIN (SELECT reporting_period AS snapshot_month, COUNT(*) AS n FROM loan_months_clean
                   WHERE NOT is_exit_month AND reporting_period IN (SELECT DISTINCT snapshot_month FROM stage_book_summary)
                   GROUP BY 1) d USING (snapshot_month)
        WHERE b.n IS DISTINCT FROM d.n
        """
    ).fetchone()[0]
    n_snap = con.execute("SELECT COUNT(DISTINCT snapshot_month) FROM stage_book_summary").fetchone()[0]
    checks.add("rows_equal_open_loans", bad == 0 and n_snap == len(months),
               f"snapshots={n_snap} of {len(months)}, snapshots_differing={bad}")
    outside = con.execute(
        "SELECT COALESCE(SUM(n), 0)::BIGINT FROM stage_book_summary WHERE outcome_12m NOT IN "
        "('default', 'no_default', 'censored', 'already_in_default') OR outcome_12m IS NULL"
    ).fetchone()[0]
    checks.add("outcomes_add_to_rows", outside == 0, f"rows_without_a_valid_outcome={outside}")
    wrong = known_answer_outcomes(config)
    checks.add("known_answer_outcomes", not wrong, "9 hand-made cases; " + ("; ".join(wrong) or "all match"))

    # Check no_default rows against default_episodes one snapshot month at a time so joins stay small in memory
    # Reads each snapshot Parquet file directly on full runs or filters book_snapshots by month on sample
    outcome_months = int(config["windows"]["outcome_months"])
    hidden = 0
    for s in months:
        src = "book_snapshots" if sample else f"read_parquet('{(REPO_ROOT / folder / f'{s:%Y-%m}.parquet').as_posix()}')"
        hidden += con.execute(
            f"""
            SELECT COUNT(*) FROM {src} b
            WHERE b.snapshot_month = DATE '{s}'
              AND b.outcome_12m = 'no_default'
              AND EXISTS (
                  SELECT 1 FROM default_episodes e
                  WHERE e.loan_id = b.loan_id AND e.version = 'adjusted'
                    AND e.default_month > DATE '{s}'
                    AND e.default_month <= DATE '{s}' + INTERVAL {outcome_months} MONTH
              )
            """
        ).fetchone()[0]
    checks.add("no_default_never_hides_a_default", hidden == 0, f"no_default_rows_with_a_default_in_window={hidden}")
    cens, cens_full = con.execute(
        f"""SELECT COALESCE(SUM(n) FILTER (WHERE outcome_12m = 'censored'), 0)::DOUBLE / NULLIF(SUM(n), 0),
                   COALESCE(SUM(n) FILTER (WHERE outcome_12m = 'censored' AND snapshot_month + INTERVAL 12 MONTH <= DATE '{cut}'), 0)::DOUBLE
                     / NULLIF(SUM(n) FILTER (WHERE snapshot_month + INTERVAL 12 MONTH <= DATE '{cut}'), 0)
            FROM stage_book_summary WHERE default_status_adjusted = 'performing'"""
    ).fetchone()
    print(f"Censored share of performing snapshot rows: {cens:.2%} in all snapshots, {cens_full:.2%} in snapshots "
          "whose 12 months ended by the cut (the rest is the last year's windows not yet over)")
    lra, lo, hi = con.execute(
        f"""SELECT (SELECT value FROM default_rate_summary WHERE measure = 'long_run_average'),
                   MIN(default_rate_count), MAX(default_rate_count)
            FROM default_rate_history WHERE dimension = 'all' AND MONTH(snapshot_month) = 12
              AND snapshot_month + INTERVAL 12 MONTH <= DATE '{cut}'"""
    ).fetchone()
    checks.add("long_run_average_within_yearly_range", lo <= lra <= hi,
               f"long_run_average={lra:.3%}, lowest={lo:.3%}, highest={hi:.3%}")


def write_outputs(con, output_dir: Path, sample: bool, cut: date) -> list[Path]:
    # CSVs; default rate history chart; censoring heatmap
    output_dir.mkdir(parents=True, exist_ok=True)
    cut_label = f"{add_months(cut, -12):%Y-%m}"  # December books whose 12 months ended by the cut
    paths = []
    for table in ("default_rate_history", "default_rate_summary", "data_sufficiency", "implied_correlation",
                  "censoring_heatmap"):
        path = output_dir / f"{table}.csv"
        con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
        paths.append(path)

    rows = con.execute(
        "SELECT YEAR(snapshot_month), default_rate_count, default_rate_balance, censored FROM default_rate_history "
        "WHERE dimension = 'all' AND MONTH(snapshot_month) = 12 ORDER BY 1"
    ).fetchall()
    summary = dict(con.execute("SELECT measure, value FROM default_rate_summary").fetchall())
    fig, ax = plt.subplots(figsize=(12, 5))
    years = [r[0] for r in rows]
    ax.bar(years, [100 * (r[1] or 0) for r in rows], color=["#c53030" if f"downturn_year_{y}" in summary
                                                             else "#2b6cb0" for y in years], label="By count")
    ax.plot(years, [100 * (r[2] or 0) for r in rows], color="#1a202c", marker="o", lw=1.5, label="By balance")
    ax.axhline(100 * summary["long_run_average"], color="#4a5568", ls="--", lw=1,
               label=f"Long-run average {summary['long_run_average']:.2%}")
    ax.axhline(100 * summary["long_run_average_without_2007_2010"], color="#a0aec0", ls=":", lw=1,
               label=f"Without 2007-2010 {summary['long_run_average_without_2007_2010']:.2%}")
    ax.set_ylabel("12-month default rate (%)")
    ax.set_xlabel("December snapshot (outcome over the next 12 months)")
    done = [(y, r[1]) for y, r in zip(years, rows) if r[1] is not None and f"{y}-12" <= cut_label]
    hi = max(done, key=lambda x: x[1])
    lo = min(x[1] for x in done if x[1] > 0)
    ax.set_title(f"One-year default rate peaked at {100 * hi[1]:.2f}% for the December {hi[0]} book, "
                 f"{hi[1] / lo:.0f} times the lowest year\n"
                 f"Downturn years in red ({'sample' if sample else 'full'} database; last snapshots not yet complete)",
                 loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    chart1 = output_dir / "default_rate_history.png"
    fig.savefig(chart1, dpi=150)
    plt.close(fig)

    heat = con.execute("SELECT snapshot_year, reason, share_of_performing FROM censoring_heatmap").df()
    # Pivot over every year (the 'not censored' row gives each year a column), then drop that row
    grid = heat.pivot(index="reason", columns="snapshot_year", values="share_of_performing").fillna(0)
    grid = grid.drop(index="not censored", errors="ignore")
    fig, ax = plt.subplots(figsize=(13, 3.5))
    im = ax.imshow(100 * grid.values, aspect="auto", cmap="Oranges")
    ax.set_xticks(range(len(grid.columns)), grid.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(grid.index)), grid.index, fontsize=8)
    fig.colorbar(im, ax=ax, label="% of performing loans")
    total = grid.sum()
    ax.set_title(f"Censored share of performing loans: highest {100 * total.max():.1f}% (December {total.idxmax()}), "
                 f"median {100 * total.median():.1f}%\n"
                 "Share of performing loans censored, by December snapshot and reason", loc="left", fontsize=11)
    fig.tight_layout()
    chart2 = output_dir / "censoring_heatmap.png"
    fig.savefig(chart2, dpi=150)
    plt.close(fig)
    return paths + [chart1, chart2]


def main() -> None:
    # Stage snapshots one acquisition quarter at a time in autocommit mode, then promote and check in one transaction
    # A failed staging step or check cleans up staging tables/folders and rolls back so earlier tables stay intact
    args = parse_args()
    checks = Checks()
    config = settings()
    cut = date.fromisoformat(config["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    folder = new_parquet_folder(SNAPSHOT_FOLDER)
    stage_dir = REPO_ROOT / config["duckdb"]["temp_directory"] / f"book_snapshots_stage_{os.getpid()}"
    con = connect(sample=args.sample, read_only=False)
    try:
        quarters, first = load_quarters(con, cut)
        months = snapshot_months(config, first, cut)
        stage_quarters(con, quarters, months, config, cut, args.sample, folder, stage_dir)

        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_snapshots(con, args.sample, folder)
            build_history(con, cut)
            counts = dict(
                con.execute("SELECT outcome_12m, SUM(n)::BIGINT FROM stage_book_summary GROUP BY 1").fetchall()
            )
            summary = dict(con.execute("SELECT measure, value FROM default_rate_summary").fetchall())
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Control totals: snapshots={len(months)}, rows={sum(counts.values()):,} (" +
                  ", ".join(f"{k}={v:,}" for k, v in sorted(counts.items())) +
                  f"); long-run average={summary['long_run_average']:.3%}, without 2007-2010="
                  f"{summary['long_run_average_without_2007_2010']:.3%}, implied correlation="
                  f"{summary['implied_asset_correlation']:.3f}; downturn years: " +
                  ", ".join(k[-4:] for k in summary if k.startswith("downturn")))
            run_checks(con, months, cut, checks, config, args.sample, folder)
            checks.finish()
            record_run(con, "1.20", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
                if not args.sample:
                    shutil.rmtree(REPO_ROOT / folder, ignore_errors=True)  # the new folder; the old one is untouched
            elif not args.sample:
                remove_other_parquet_folders(SNAPSHOT_FOLDER, folder)
        for path in write_outputs(con, output_dir, args.sample, cut):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            cleanup_staging(con)
        finally:
            con.close()


if __name__ == "__main__":
    main()
