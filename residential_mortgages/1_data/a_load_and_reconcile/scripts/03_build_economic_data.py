import argparse
from datetime import date, datetime
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Add the repository root to the import path when running this script directly
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import Checks, connect, now_ist, record_run, settings

# Point matplotlib config to a writable workspace folder before importing pyplot
# Avoid read-only home directory cache warnings across sandboxed runs
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(REPO_ROOT / settings()["duckdb"]["temp_directory"] / "matplotlib"),
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

START_MONTH = date(1991, 1, 1)
MIN_LOANS_FOR_RATE = 30
KNOWN_UNRATE_GAPS = {date(2025, 10, 1)}

SOURCE_METADATA = {
    "fedfunds": (
        "federal funds rate",
        "fedfunds.csv",
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS",
        0,
        "monthly average, published at month end",
    ),
    "unrate": (
        "unemployment rate",
        "unrate.csv",
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE",
        1,
        "published about 1 month after the reference month",
    ),
    "hpi_national": (
        "national house price index monthly",
        "hpi_master.csv",
        "https://www.fhfa.gov/hpi/download/monthly/hpi_master.csv",
        2,
        "published about 2 months after the reference month",
    ),
    "hpi_state": (
        "state house price index quarterly",
        "hpi_master.csv",
        "https://www.fhfa.gov/hpi/download/monthly/hpi_master.csv",
        2,
        "published about 2 months after the quarter ends",
    ),
}


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database execution
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Build macroeconomic and state house price tables."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def add_months(month_date: date, delta: int) -> date:
    # Shift a first-of-month calendar date forward or backward by delta months
    # Convert year and month into a zero-based month index and convert back
    total_months = month_date.year * 12 + (month_date.month - 1) + delta
    return date(total_months // 12, total_months % 12 + 1, 1)


def month_range(start_date: date, end_date: date) -> list[date]:
    # Generate every continuous first-of-month date from start_date to end_date
    # Step month by month using add_months until reaching end_date inclusive
    months = []
    current = start_date
    while current <= end_date:
        months.append(current)
        current = add_months(current, 1)
    return months


def quarter_label(year: int, quarter: int) -> str:
    # Format a numeric year and quarter into a standard YYYYQn label
    # Combine the four-digit year with Q and the 1-based quarter number
    return f"{year:04d}Q{quarter}"


def quarter_middle_month(year: int, quarter: int) -> date:
    # Return the first day of the middle month for a calendar quarter
    # Map quarters 1 through 4 to February, May, August, and November
    return date(year, (quarter - 1) * 3 + 2, 1)


def quarter_published_month(year: int, quarter: int) -> date:
    # Return the first month in which a quarterly HPI release is published
    # Add two months to the final month of the quarter using add_months
    quarter_end_month = date(year, quarter * 3, 1)
    return add_months(quarter_end_month, 2)


def file_modified_date(path: Path) -> date:
    # Read the last modified calendar date of a source CSV file on disk
    # Resolve symlinks before calling stat so linked raw files report true dates
    mtime = path.resolve().stat().st_mtime
    return datetime.fromtimestamp(mtime).date()


def load_raw_macro(macro_dir: Path) -> dict:
    # Read and parse the three raw macroeconomic CSV files from data/raw/macro
    # Return cleaned DataFrames and file metadata for fedfunds, unrate, and FHFA HPI
    ff_path = macro_dir / "fedfunds.csv"
    ur_path = macro_dir / "unrate.csv"
    hpi_path = macro_dir / "hpi_master.csv"

    # Parse FRED federal funds monthly observations with explicit date conversion
    # Rename columns to plain numeric and date names for joining
    ff_df = pd.read_csv(ff_path)
    ff_df["period"] = pd.to_datetime(ff_df["observation_date"]).dt.date
    ff_df["federal_funds_rate_pct"] = pd.to_numeric(ff_df["FEDFUNDS"], errors="coerce")

    # Parse FRED unemployment rate monthly observations preserving true missing values
    # Mark unemployment_missing wherever UNRATE is absent in the raw CSV
    ur_df = pd.read_csv(ur_path)
    ur_df["period"] = pd.to_datetime(ur_df["observation_date"]).dt.date
    ur_df["unemployment_rate_pct"] = pd.to_numeric(ur_df["UNRATE"], errors="coerce")

    # Filter FHFA HPI master to traditional purchase-only monthly USA and quarterly State rows
    # Keep only the columns needed for national monthly and state quarterly indices
    hpi_cols = [
        "hpi_type",
        "hpi_flavor",
        "frequency",
        "level",
        "place_id",
        "yr",
        "period",
        "index_nsa",
        "index_sa",
    ]
    hpi_df = pd.read_csv(hpi_path, usecols=hpi_cols, low_memory=False)
    purchase_only = hpi_df[
        (hpi_df["hpi_type"] == "traditional") & (hpi_df["hpi_flavor"] == "purchase-only")
    ].copy()

    usa_monthly = purchase_only[
        (purchase_only["frequency"] == "monthly") & (purchase_only["place_id"] == "USA")
    ].copy()
    usa_monthly["month_date"] = [
        date(int(y), int(m), 1)
        for y, m in zip(usa_monthly["yr"], usa_monthly["period"])
    ]
    usa_monthly["index_sa"] = pd.to_numeric(usa_monthly["index_sa"], errors="coerce")
    usa_monthly["index_nsa"] = pd.to_numeric(usa_monthly["index_nsa"], errors="coerce")

    state_quarterly = purchase_only[
        (purchase_only["frequency"] == "quarterly") & (purchase_only["level"] == "State")
    ].copy()
    state_quarterly["year"] = state_quarterly["yr"].astype(int)
    state_quarterly["quarter"] = state_quarterly["period"].astype(int)
    state_quarterly["index_sa"] = pd.to_numeric(state_quarterly["index_sa"], errors="coerce")
    state_quarterly["index_nsa"] = pd.to_numeric(state_quarterly["index_nsa"], errors="coerce")

    return {
        "ff_df": ff_df,
        "ff_date": file_modified_date(ff_path),
        "ur_df": ur_df,
        "ur_date": file_modified_date(ur_path),
        "usa_monthly": usa_monthly,
        "state_quarterly": state_quarterly,
        "hpi_date": file_modified_date(hpi_path),
    }


def fetch_monthly_loan_rates(con, cut_month: str) -> dict[date, tuple[int, float | None]]:
    # Aggregate origination counts and mean note rates by origination month from loans
    # Respect data_cut_month and suppress the mean rate when fewer than 30 loans exist
    cut_year, cut_m = map(int, cut_month.split("-"))
    cut_end_excl = add_months(date(cut_year, cut_m, 1), 1)
    rows = con.execute(
        """
        SELECT
            date_trunc('month', orig_date)::DATE AS period,
            COUNT(*) AS new_loans_count,
            AVG(note_rate)::DOUBLE AS avg_note_rate
        FROM loans
        WHERE orig_date < ?
        GROUP BY 1
        ORDER BY 1
        """,
        [cut_end_excl],
    ).fetchall()
    result: dict[date, tuple[int, float | None]] = {}
    for period_val, loan_count, avg_rate in rows:
        count_int = int(loan_count)
        rate_val = (
            round(float(avg_rate), 4)
            if count_int >= MIN_LOANS_FOR_RATE and avg_rate is not None
            else None
        )
        result[period_val] = (count_int, rate_val)
    return result


def extract_macro_lookups(raw: dict) -> dict[str, dict[date, float | None]]:
    # Build date-keyed numeric lookup dictionaries for fed funds, unemployment, and national HPI
    # Convert missing values to None so builders and checks share identical source mappings
    return {
        "ff": {
            row.period: (
                None if pd.isna(row.federal_funds_rate_pct) else float(row.federal_funds_rate_pct)
            )
            for row in raw["ff_df"].itertuples(index=False)
        },
        "ur": {
            row.period: (
                None if pd.isna(row.unemployment_rate_pct) else float(row.unemployment_rate_pct)
            )
            for row in raw["ur_df"].itertuples(index=False)
        },
        "hpi_sa": {
            row.month_date: (None if pd.isna(row.index_sa) else float(row.index_sa))
            for row in raw["usa_monthly"].itertuples(index=False)
        },
        "hpi_nsa": {
            row.month_date: (None if pd.isna(row.index_nsa) else float(row.index_nsa))
            for row in raw["usa_monthly"].itertuples(index=False)
        },
    }


def values_match(actual: object, expected: object, tol: float = 1e-9) -> bool:
    # Compare two scalar values treating matching null/NaN states as equal within tol
    # Return False if exactly one side is missing or if the numeric difference exceeds tol
    actual_na = actual is None or pd.isna(actual)
    expected_na = expected is None or pd.isna(expected)
    if actual_na and expected_na:
        return True
    if actual_na or expected_na:
        return False
    return abs(float(actual) - float(expected)) <= tol


def build_economy_monthly_df(
    raw: dict, loan_rates: dict[date, tuple[int, float | None]]
) -> pd.DataFrame:
    # Assemble the monthly national macroeconomic table from 1991-01 to the last fed funds month
    # Compute date-based changes and known-at lagged values before slicing to START_MONTH
    lookups = extract_macro_lookups(raw)
    ff_map = lookups["ff"]
    ur_map = lookups["ur"]
    hpi_sa_map = lookups["hpi_sa"]
    hpi_nsa_map = lookups["hpi_nsa"]

    last_ff_month = max(ff_map)
    periods = month_range(START_MONTH, last_ff_month)

    records = []
    for p in periods:
        p_1m = add_months(p, -1)
        p_2m = add_months(p, -2)
        p_12m = add_months(p, -12)

        ff_val = ff_map.get(p)
        ur_val = ur_map.get(p)
        ur_1m = ur_map.get(p_1m)
        ur_12m = ur_map.get(p_12m)

        hpi_sa = hpi_sa_map.get(p)
        hpi_nsa = hpi_nsa_map.get(p)
        hpi_sa_1m = hpi_sa_map.get(p_1m)
        hpi_sa_2m = hpi_sa_map.get(p_2m)
        hpi_sa_12m = hpi_sa_map.get(p_12m)

        ur_chg_1m = (
            round(ur_val - ur_1m, 2)
            if ur_val is not None and ur_1m is not None
            else None
        )
        ur_chg_12m = (
            round(ur_val - ur_12m, 2)
            if ur_val is not None and ur_12m is not None
            else None
        )
        hpi_chg_1m = (
            round((hpi_sa / hpi_sa_1m - 1.0) * 100.0, 4)
            if hpi_sa is not None and hpi_sa_1m is not None
            else None
        )
        hpi_chg_12m = (
            round((hpi_sa / hpi_sa_12m - 1.0) * 100.0, 4)
            if hpi_sa is not None and hpi_sa_12m is not None
            else None
        )

        loan_count, new_rate = loan_rates.get(p, (0, None))
        q_num = (p.month - 1) // 3 + 1

        records.append(
            {
                "period": p,
                "reporting_period": f"{p.month:02d}{p.year:04d}",
                "year": p.year,
                "month": p.month,
                "quarter_label": quarter_label(p.year, q_num),
                "federal_funds_rate_pct": ff_val,
                "unemployment_rate_pct": ur_val,
                "unemployment_missing": ur_val is None,
                "national_house_price_index_sa": hpi_sa,
                "national_house_price_index_nsa": hpi_nsa,
                "unemployment_change_1m": ur_chg_1m,
                "unemployment_change_12m": ur_chg_12m,
                "house_price_change_1m_pct": hpi_chg_1m,
                "house_price_change_12m_pct": hpi_chg_12m,
                "new_loan_rate_pct": new_rate,
                "new_loans_count": loan_count,
                "federal_funds_known_pct": ff_val,
                "unemployment_known_pct": ur_1m,
                "national_hpi_known_sa": hpi_sa_2m,
            }
        )

    return pd.DataFrame(records)


def build_state_house_prices_df(raw: dict) -> pd.DataFrame:
    # Build quarterly house price indices from 1991Q1 for the 51 states plus US fallback
    # Average complete three-month national observations for US and compute 12-month changes
    st_df = raw["state_quarterly"][
        ["place_id", "year", "quarter", "index_sa", "index_nsa"]
    ].rename(
        columns={
            "place_id": "state",
            "index_sa": "house_price_index_sa",
            "index_nsa": "house_price_index_nsa",
        }
    )

    # Aggregate complete three-month quarters of the national monthly index for state US
    # Exclude partial quarters so US aligns with complete quarterly state releases
    usa = raw["usa_monthly"].copy()
    usa["year"] = usa["yr"].astype(int)
    usa["quarter"] = ((usa["period"].astype(int) - 1) // 3) + 1
    usa_q = (
        usa.groupby(["year", "quarter"], as_index=False)
        .agg(
            month_count=("index_sa", "count"),
            house_price_index_sa=("index_sa", "mean"),
            house_price_index_nsa=("index_nsa", "mean"),
        )
    )
    usa_q = usa_q[usa_q["month_count"] == 3].drop(columns=["month_count"]).copy()
    usa_q["state"] = "US"
    usa_q = usa_q[
        ["state", "year", "quarter", "house_price_index_sa", "house_price_index_nsa"]
    ]

    combined = pd.concat([st_df, usa_q], ignore_index=True)
    combined = combined[combined["year"] >= 1991].sort_values(
        ["state", "year", "quarter"]
    ).reset_index(drop=True)

    # Lookup 4-quarter lagged SA index by exact (year - 1, quarter) key to compute 12m change
    # Keyed lookup avoids drift if any state series ever had a missing historical quarter
    sa_lookup = {
        (row.state, row.year, row.quarter): float(row.house_price_index_sa)
        for row in combined.itertuples(index=False)
    }

    combined["quarter_label"] = [
        quarter_label(y, q) for y, q in zip(combined["year"], combined["quarter"])
    ]
    combined["quarter_date"] = [
        date(y, (q - 1) * 3 + 1, 1)
        for y, q in zip(combined["year"], combined["quarter"])
    ]
    combined["house_price_change_12m_pct"] = [
        round((sa / sa_lookup[(st, y - 1, q)] - 1.0) * 100.0, 4)
        if (st, y - 1, q) in sa_lookup
        else None
        for st, y, q, sa in zip(
            combined["state"],
            combined["year"],
            combined["quarter"],
            combined["house_price_index_sa"],
        )
    ]

    return combined[
        [
            "state",
            "year",
            "quarter",
            "quarter_label",
            "quarter_date",
            "house_price_index_sa",
            "house_price_index_nsa",
            "house_price_change_12m_pct",
        ]
    ]


def build_state_house_prices_monthly_df(
    state_q_df: pd.DataFrame, monthly_periods: list[date]
) -> pd.DataFrame:
    # Create monthly state HPI via log-linear interpolation and known-at publication lag
    # Anchor each quarter at its middle month, carry forward up to 2 months, then leave blank
    records = []
    for state, grp in state_q_df.groupby("state", sort=True):
        grp_sorted = grp.sort_values(["year", "quarter"])
        anchors: dict[date, float] = {}
        releases: list[tuple[date, str, float]] = []

        for row in grp_sorted.itertuples(index=False):
            mid_month = quarter_middle_month(row.year, row.quarter)
            pub_month = quarter_published_month(row.year, row.quarter)
            sa_val = float(row.house_price_index_sa)
            anchors[mid_month] = sa_val
            releases.append((pub_month, row.quarter_label, sa_val))

        anchor_months = sorted(anchors.keys())
        last_anchor = anchor_months[-1]
        last_anchor_val = anchors[last_anchor]
        carry_limit = add_months(last_anchor, 2)

        # Build exact log-linear interpolated values between consecutive quarter anchors
        # Store each non-anchor month with interpolated=True and each anchor with interpolated=False
        interp_values: dict[date, tuple[float, bool]] = {}
        for idx, m0 in enumerate(anchor_months):
            v0 = anchors[m0]
            interp_values[m0] = (v0, False)
            if idx + 1 < len(anchor_months):
                m1 = anchor_months[idx + 1]
                v1 = anchors[m1]
                span = (m1.year - m0.year) * 12 + (m1.month - m0.month)
                log_v0 = math.log(v0)
                log_v1 = math.log(v1)
                for step in range(1, span):
                    m_step = add_months(m0, step)
                    weight = step / span
                    val_step = math.exp((1.0 - weight) * log_v0 + weight * log_v1)
                    interp_values[m_step] = (val_step, True)

        # Carry the final quarter value forward up to 2 months past its middle month
        # Leave months beyond carry_limit blank so stale estimates are not extrapolated
        carry_m = add_months(last_anchor, 1)
        while carry_m <= carry_limit:
            interp_values[carry_m] = (last_anchor_val, True)
            carry_m = add_months(carry_m, 1)

        releases.sort(key=lambda item: item[0])
        rel_idx = 0
        latest_known_val: float | None = None
        latest_known_q: str | None = None

        for p in monthly_periods:
            while rel_idx < len(releases) and releases[rel_idx][0] <= p:
                latest_known_q = releases[rel_idx][1]
                latest_known_val = releases[rel_idx][2]
                rel_idx += 1

            hpi_val, is_interp = interp_values.get(p, (None, False))
            q_num = (p.month - 1) // 3 + 1
            records.append(
                {
                    "state": state,
                    "period": p,
                    "year": p.year,
                    "month": p.month,
                    "quarter_label": quarter_label(p.year, q_num),
                    "house_price_index_sa": hpi_val,
                    "interpolated": is_interp,
                    "house_price_index_known_sa": latest_known_val,
                    "known_quarter_label": latest_known_q,
                }
            )

    return pd.DataFrame(records)


def build_economy_sources_df(raw: dict) -> pd.DataFrame:
    # Build source provenance metadata with observation bounds, row counts, and lags
    # Extract first and last observation dates directly from each parsed raw DataFrame
    ff_df = raw["ff_df"]
    ur_df = raw["ur_df"]
    usa_m = raw["usa_monthly"]
    st_q = raw["state_quarterly"]

    st_dates = [date(int(y), (int(q) - 1) * 3 + 1, 1) for y, q in zip(st_q["year"], st_q["quarter"])]
    now_ts = now_ist().replace(tzinfo=None)

    rows = []
    specs = [
        ("fedfunds", raw["ff_date"], ff_df["period"].min(), ff_df["period"].max(), len(ff_df)),
        ("unrate", raw["ur_date"], ur_df["period"].min(), ur_df["period"].max(), len(ur_df)),
        ("hpi_national", raw["hpi_date"], usa_m["month_date"].min(), usa_m["month_date"].max(), len(usa_m)),
        ("hpi_state", raw["hpi_date"], min(st_dates), max(st_dates), len(st_q)),
    ]
    for key, f_date, first_obs, last_obs, count in specs:
        series_name, file_name, url, delay_months, delay_note = SOURCE_METADATA[key]
        rows.append(
            {
                "series_name": series_name,
                "file_name": file_name,
                "source_url": url,
                "file_date": f_date,
                "first_observation": first_obs,
                "last_observation": last_obs,
                "rows_read": int(count),
                "publication_delay_months": int(delay_months),
                "publication_delay_note": delay_note,
                "recorded_at_ist": now_ts,
            }
        )
    return pd.DataFrame(rows)


def snapshot_existing_tables(con) -> dict[str, pd.DataFrame]:
    # Capture existing economy_monthly and state_house_prices before overwriting them
    # Return DataFrames restricted to existing rows so check g stays valid on reruns
    existing = {}
    tables = {
        row[0]
        for row in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
    }
    if "economy_monthly" in tables:
        existing["economy_monthly"] = con.execute(
            """
            SELECT
                period,
                federal_funds_rate_pct::DOUBLE AS federal_funds_rate_pct,
                unemployment_rate_pct::DOUBLE AS unemployment_rate_pct,
                national_house_price_index_sa::DOUBLE AS national_house_price_index_sa,
                national_house_price_index_nsa::DOUBLE AS national_house_price_index_nsa
            FROM economy_monthly
            WHERE period >= DATE '2000-01-01'
            ORDER BY period
            """
        ).fetchdf()
    if "state_house_prices" in tables:
        existing["state_house_prices"] = con.execute(
            """
            SELECT
                state,
                quarter_date,
                house_price_index_sa::DOUBLE AS house_price_index_sa,
                house_price_index_nsa::DOUBLE AS house_price_index_nsa
            FROM state_house_prices
            WHERE state <> 'US' AND quarter_date >= DATE '2000-01-01'
            ORDER BY state, quarter_date
            """
        ).fetchdf()
    return existing


def write_tables(
    con,
    econ_df: pd.DataFrame,
    state_q_df: pd.DataFrame,
    state_m_df: pd.DataFrame,
    sources_df: pd.DataFrame,
) -> None:
    # Drop economy_features and recreate all four macroeconomic tables in DuckDB
    # Register DataFrames temporarily and materialize tables with explicit column types
    con.execute("DROP TABLE IF EXISTS economy_features")

    con.register("tmp_econ_df", econ_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE economy_monthly AS
        SELECT
            period::DATE AS period,
            reporting_period::VARCHAR AS reporting_period,
            year::INTEGER AS year,
            month::INTEGER AS month,
            quarter_label::VARCHAR AS quarter_label,
            federal_funds_rate_pct::DECIMAL(6,4) AS federal_funds_rate_pct,
            unemployment_rate_pct::DECIMAL(5,2) AS unemployment_rate_pct,
            unemployment_missing::BOOLEAN AS unemployment_missing,
            national_house_price_index_sa::DECIMAL(8,2) AS national_house_price_index_sa,
            national_house_price_index_nsa::DECIMAL(8,2) AS national_house_price_index_nsa,
            unemployment_change_1m::DECIMAL(6,2) AS unemployment_change_1m,
            unemployment_change_12m::DECIMAL(6,2) AS unemployment_change_12m,
            house_price_change_1m_pct::DOUBLE AS house_price_change_1m_pct,
            house_price_change_12m_pct::DOUBLE AS house_price_change_12m_pct,
            new_loan_rate_pct::DOUBLE AS new_loan_rate_pct,
            new_loans_count::BIGINT AS new_loans_count,
            federal_funds_known_pct::DECIMAL(6,4) AS federal_funds_known_pct,
            unemployment_known_pct::DECIMAL(5,2) AS unemployment_known_pct,
            national_hpi_known_sa::DECIMAL(8,2) AS national_hpi_known_sa
        FROM tmp_econ_df
        ORDER BY period
        """
    )
    con.unregister("tmp_econ_df")

    con.register("tmp_state_q_df", state_q_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE state_house_prices AS
        SELECT
            state::VARCHAR AS state,
            year::INTEGER AS year,
            quarter::INTEGER AS quarter,
            quarter_label::VARCHAR AS quarter_label,
            quarter_date::DATE AS quarter_date,
            house_price_index_sa::DOUBLE AS house_price_index_sa,
            house_price_index_nsa::DOUBLE AS house_price_index_nsa,
            house_price_change_12m_pct::DOUBLE AS house_price_change_12m_pct
        FROM tmp_state_q_df
        ORDER BY state, quarter_date
        """
    )
    con.unregister("tmp_state_q_df")

    con.register("tmp_state_m_df", state_m_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE state_house_prices_monthly AS
        SELECT
            state::VARCHAR AS state,
            period::DATE AS period,
            year::INTEGER AS year,
            month::INTEGER AS month,
            quarter_label::VARCHAR AS quarter_label,
            house_price_index_sa::DOUBLE AS house_price_index_sa,
            interpolated::BOOLEAN AS interpolated,
            house_price_index_known_sa::DOUBLE AS house_price_index_known_sa,
            known_quarter_label::VARCHAR AS known_quarter_label
        FROM tmp_state_m_df
        ORDER BY state, period
        """
    )
    con.unregister("tmp_state_m_df")

    con.register("tmp_sources_df", sources_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE economy_sources AS
        SELECT
            series_name::VARCHAR AS series_name,
            file_name::VARCHAR AS file_name,
            source_url::VARCHAR AS source_url,
            file_date::DATE AS file_date,
            first_observation::DATE AS first_observation,
            last_observation::DATE AS last_observation,
            rows_read::BIGINT AS rows_read,
            publication_delay_months::INTEGER AS publication_delay_months,
            publication_delay_note::VARCHAR AS publication_delay_note,
            recorded_at_ist::TIMESTAMP AS recorded_at_ist
        FROM tmp_sources_df
        """
    )
    con.unregister("tmp_sources_df")


def count_value_mismatches(
    new_df: pd.DataFrame,
    old_df: pd.DataFrame,
    key_cols: list[str],
    value_cols: list[str],
    tol: float = 1e-9,
) -> tuple[int, int]:
    # Count overlapping row-column discrepancies exceeding tol between rebuilt and old tables
    # Merge on key_cols and treat matching NULL pairs as equal while flagging NULL mismatches
    merged = old_df.merge(new_df, on=key_cols, how="left", suffixes=("_old", "_new"))
    mismatches = 0
    for col in value_cols:
        s_old = merged[f"{col}_old"]
        s_new = merged[f"{col}_new"]
        both_null = s_old.isna() & s_new.isna()
        one_null = s_old.isna() ^ s_new.isna()
        diff_exceeds = (~both_null) & (~one_null) & ((s_old - s_new).abs() > tol)
        mismatches += int((one_null | diff_exceeds).sum())
    return len(merged), mismatches


def run_checks(
    con,
    raw: dict,
    old_snapshots: dict[str, pd.DataFrame],
    cut_month: str,
    checks: Checks,
) -> Checks:
    # Execute all seven validation checks (a through g) against the uncommitted tables
    # Record each check result in Checks and stop with exit(1) if any check fails

    # Check a: verify economy_features is dropped and no lgd_discount columns exist anywhere
    # Query information_schema tables and columns in the main schema
    has_features = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables "
        "WHERE table_schema = 'main' AND table_name = 'economy_features'"
    ).fetchone()[0]
    discount_cols = con.execute(
        "SELECT COUNT(*) FROM information_schema.columns "
        "WHERE table_schema = 'main' AND lower(column_name) LIKE '%lgd_discount%'"
    ).fetchone()[0]
    checks.add(
        "no_economy_features_or_discount",
        has_features == 0 and discount_cols == 0,
        f"economy_features={has_features}, lgd_discount_columns={discount_cols}",
    )

    # Check b: validate economy_monthly continuity, unemployment_missing discipline, and bounds
    # Compare actual distinct months against expected 1991-01..last_ff_month calendar grid
    last_ff_month = raw["ff_df"]["period"].max()
    last_ur_month = raw["ur_df"]["period"].max()
    expected_months = month_range(START_MONTH, last_ff_month)
    em_df = con.execute("SELECT * FROM economy_monthly ORDER BY period").fetchdf()
    actual_periods = pd.to_datetime(em_df["period"]).dt.date.tolist()
    continuous_ok = (
        len(actual_periods) == len(expected_months)
        and len(set(actual_periods)) == len(actual_periods)
        and actual_periods == expected_months
    )
    null_mask = em_df["unemployment_rate_pct"].isna()
    flag_mask = em_df["unemployment_missing"].astype(bool)
    allowed_missing = pd.Series(
        [(p in KNOWN_UNRATE_GAPS) or (p > last_ur_month) for p in actual_periods]
    )
    unemp_missing_ok = bool((null_mask == flag_mask).all() and (flag_mask & (~allowed_missing)).sum() == 0)

    ff_vals = em_df["federal_funds_rate_pct"].astype(float)
    ur_vals = em_df["unemployment_rate_pct"].dropna().astype(float)
    hpi_sa_vals = em_df["national_house_price_index_sa"].dropna().astype(float)
    hpi_nsa_vals = em_df["national_house_price_index_nsa"].dropna().astype(float)
    bounds_ok = bool(
        (not ff_vals.isna().any())
        and (ff_vals >= 0).all()
        and (ff_vals <= 25).all()
        and (ur_vals >= 2).all()
        and (ur_vals <= 20).all()
        and (hpi_sa_vals > 50).all()
        and (hpi_nsa_vals > 50).all()
    )
    # Verify known-at columns match lagged raw values (or blank when unavailable) within 1e-9
    # Check unemployment at period - 1 month, national HPI at period - 2 months, and fed funds at period
    lookups = extract_macro_lookups(raw)
    ff_map = lookups["ff"]
    ur_map = lookups["ur"]
    hpi_sa_map = lookups["hpi_sa"]
    unemp_known_mismatches = 0
    hpi_known_mismatches = 0
    ff_known_mismatches = 0
    for row in em_df.itertuples(index=False):
        p = row.period.date() if hasattr(row.period, "date") else row.period
        if not values_match(row.unemployment_known_pct, ur_map.get(add_months(p, -1))):
            unemp_known_mismatches += 1
        if not values_match(row.national_hpi_known_sa, hpi_sa_map.get(add_months(p, -2))):
            hpi_known_mismatches += 1
        if not values_match(row.federal_funds_known_pct, ff_map.get(p)):
            ff_known_mismatches += 1
    known_em_mismatches = unemp_known_mismatches + hpi_known_mismatches + ff_known_mismatches

    checks.add(
        "economy_monthly_integrity",
        continuous_ok and unemp_missing_ok and bounds_ok and known_em_mismatches == 0,
        f"rows={len(em_df)}, start={actual_periods[0]}, end={actual_periods[-1]}, "
        f"missing_unemp={int(flag_mask.sum())}, bounds_ok={bounds_ok}, "
        f"known_mismatches={known_em_mismatches} "
        f"(unemp={unemp_known_mismatches}, hpi={hpi_known_mismatches}, ff={ff_known_mismatches})",
    )

    # Check c: verify state_house_prices has 52 places with gapless quarters from 1991Q1
    # Check distinct places, duplicate keys, starting quarter, and quarter counts per state
    shp_stats = con.execute(
        """
        SELECT
            state,
            COUNT(*) AS cnt,
            COUNT(DISTINCT quarter_label) AS distinct_q,
            MIN(quarter_date) AS min_q,
            MAX(quarter_date) AS max_q
        FROM state_house_prices
        GROUP BY state
        ORDER BY state
        """
    ).fetchall()
    places_ok = len(shp_stats) == 52 and any(r[0] == "US" for r in shp_stats)
    no_gaps_or_dups = True
    for st, cnt, distinct_q, min_q, max_q in shp_stats:
        exp_q_count = ((max_q.year - min_q.year) * 4) + ((max_q.month - min_q.month) // 3) + 1
        if min_q != date(1991, 1, 1) or cnt != distinct_q or cnt != exp_q_count:
            no_gaps_or_dups = False
            break
    total_shp_rows = sum(r[1] for r in shp_stats)
    checks.add(
        "state_house_prices_coverage",
        places_ok and no_gaps_or_dups,
        f"places={len(shp_stats)}, rows={total_shp_rows:,}, gapless_from_1991Q1={no_gaps_or_dups}",
    )

    # Check d: verify state_house_prices_monthly uniqueness, middle-month match, and no leakage
    # Join quarterly anchors to monthly middle months and verify known-at release dates
    total_shm, distinct_shm = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT (state, period)) FROM state_house_prices_monthly"
    ).fetchone()
    max_mid_diff, null_mid_cnt = con.execute(
        """
        SELECT
            MAX(ABS(m.house_price_index_sa - q.house_price_index_sa)),
            SUM(CASE WHEN m.house_price_index_sa IS NULL THEN 1 ELSE 0 END)
        FROM state_house_prices q
        LEFT JOIN state_house_prices_monthly m
            ON m.state = q.state
            AND m.period = make_date(q.year, (q.quarter - 1) * 3 + 2, 1)
        """
    ).fetchone()
    # Recompute each (state, period) latest eligible published quarter and compare values and labels
    # Require house_price_index_known_sa to equal that quarter's value within 1e-9 or NULL before release
    known_val_mismatches, known_label_mismatches = con.execute(
        """
        WITH expected_known AS (
            SELECT
                m.state,
                m.period,
                m.house_price_index_known_sa,
                m.known_quarter_label,
                ARG_MAX(q.house_price_index_sa, q.year * 4 + q.quarter) AS expected_sa,
                ARG_MAX(q.quarter_label, q.year * 4 + q.quarter) AS expected_quarter
            FROM state_house_prices_monthly m
            LEFT JOIN state_house_prices q
                ON q.state = m.state
                AND (make_date(q.year, q.quarter * 3, 1) + INTERVAL '2 months')::DATE <= m.period
            GROUP BY
                m.state,
                m.period,
                m.house_price_index_known_sa,
                m.known_quarter_label
        )
        SELECT
            SUM(
                CASE
                    WHEN expected_sa IS NULL AND house_price_index_known_sa IS NOT NULL THEN 1
                    WHEN expected_sa IS NOT NULL AND (
                        house_price_index_known_sa IS NULL
                        OR isnan(house_price_index_known_sa)
                        OR ABS(house_price_index_known_sa - expected_sa) > 1e-9
                    ) THEN 1
                    ELSE 0
                END
            ) AS known_val_mismatches,
            SUM(
                CASE
                    WHEN known_quarter_label IS DISTINCT FROM expected_quarter THEN 1
                    ELSE 0
                END
            ) AS known_label_mismatches
        FROM expected_known
        """
    ).fetchone()
    stale_carry_rows = con.execute(
        """
        WITH last_mid AS (
            SELECT
                state,
                MAX(make_date(year, (quarter - 1) * 3 + 2, 1)) AS last_mid_month
            FROM state_house_prices
            GROUP BY state
        )
        SELECT COUNT(*)
        FROM state_house_prices_monthly m
        JOIN last_mid lm ON m.state = lm.state
        WHERE m.period > lm.last_mid_month + INTERVAL '2 months'
          AND m.house_price_index_sa IS NOT NULL
        """
    ).fetchone()[0]
    # Recompute every month in SQL from the quarterly anchors: log-linear between anchors, 2-month carry after
    # the last one, blank elsewhere; interpolated must be true exactly for populated non-anchor months
    interp_val_mismatches, interp_flag_mismatches, interp_rows = con.execute(
        """
        WITH a AS (
            SELECT
                state,
                make_date(year, (quarter - 1) * 3 + 2, 1) AS mid0,
                house_price_index_sa AS v0,
                LEAD(make_date(year, (quarter - 1) * 3 + 2, 1)) OVER w AS mid1,
                LEAD(house_price_index_sa) OVER w AS v1
            FROM state_house_prices
            WINDOW w AS (PARTITION BY state ORDER BY year, quarter)
        ),
        e AS (
            SELECT
                m.house_price_index_sa AS actual,
                m.interpolated,
                CASE
                    WHEN m.period = a.mid0 THEN a.v0
                    WHEN a.mid1 IS NOT NULL THEN EXP(
                        LN(a.v0) + DATE_DIFF('month', a.mid0, m.period)
                        / DATE_DIFF('month', a.mid0, a.mid1) * (LN(a.v1) - LN(a.v0))
                    )
                    WHEN DATE_DIFF('month', a.mid0, m.period) <= 2 THEN a.v0
                END AS expected,
                a.mid0 IS NOT NULL AND m.period <> a.mid0 AS after_anchor
            FROM state_house_prices_monthly m
            LEFT JOIN a
                ON a.state = m.state
                AND m.period >= a.mid0
                AND (a.mid1 IS NULL OR m.period < a.mid1)
        )
        SELECT
            COUNT(*) FILTER (
                WHERE (actual IS NULL) <> (expected IS NULL)
                OR ABS(actual - expected) > 1e-6
            ),
            COUNT(*) FILTER (
                WHERE interpolated IS DISTINCT FROM (after_anchor AND expected IS NOT NULL)
            ),
            COUNT(*) FILTER (WHERE after_anchor AND expected IS NOT NULL)
        FROM e
        """
    ).fetchone()
    checks.add(
        "state_house_prices_monthly_rules",
        interp_val_mismatches == 0
        and interp_flag_mismatches == 0
        and total_shm == distinct_shm
        and null_mid_cnt == 0
        and max_mid_diff is not None
        and not math.isnan(max_mid_diff)
        and max_mid_diff <= 1e-9
        and known_val_mismatches == 0
        and known_label_mismatches == 0
        and stale_carry_rows == 0,
        f"rows={total_shm:,}, unique_keys={total_shm == distinct_shm}, "
        f"max_mid_diff={max_mid_diff:.2e}, known_val_mismatches={known_val_mismatches}, "
        f"known_label_mismatches={known_label_mismatches}, stale_carry_rows={stale_carry_rows}, "
        f"interpolated_rows_recomputed={interp_rows:,}, interp_value_mismatches={interp_val_mismatches}, "
        f"interp_flag_mismatches={interp_flag_mismatches}",
    )

    # Check e: verify every loan property_state maps to a state or US fallback and count territories
    # Compare loan property_state against state_house_prices distinct states using US as fallback
    cut_year, cut_m = map(int, cut_month.split("-"))
    cut_end_excl = add_months(date(cut_year, cut_m, 1), 1)
    unmatched_states, territory_loans = con.execute(
        """
        WITH valid_states AS (
            SELECT DISTINCT state FROM state_house_prices WHERE state <> 'US'
        )
        SELECT
            SUM(CASE WHEN shm.state IS NULL THEN 1 ELSE 0 END) AS unmatched,
            SUM(CASE WHEN vs.state IS NULL THEN 1 ELSE 0 END) AS territory_fallback
        FROM loans l
        LEFT JOIN valid_states vs ON l.property_state = vs.state
        LEFT JOIN state_house_prices_monthly shm
            ON shm.state = COALESCE(vs.state, 'US')
            AND shm.period = date_trunc('month', l.orig_date)::DATE
        WHERE l.orig_date < ?
        """,
        [cut_end_excl],
    ).fetchone()
    checks.add(
        "loan_state_fallback_coverage",
        unmatched_states == 0,
        f"unmatched_loans={unmatched_states}, territory_loans_using_US={territory_loans:,}",
    )

    # Check f: verify pre-2000 loans have non-null national and state HPI at origination month
    # Count pre-2000 loans and verify zero missing origination HPI values
    pre2000_loans, first_orig_date, pre2000_missing_nat, pre2000_missing_state = con.execute(
        """
        WITH valid_states AS (
            SELECT DISTINCT state FROM state_house_prices WHERE state <> 'US'
        )
        SELECT
            COUNT(*) AS total_pre2000,
            MIN(l.orig_date) AS first_orig,
            SUM(CASE WHEN em.national_house_price_index_sa IS NULL THEN 1 ELSE 0 END) AS miss_nat,
            SUM(CASE WHEN shm.house_price_index_sa IS NULL THEN 1 ELSE 0 END) AS miss_state
        FROM loans l
        LEFT JOIN valid_states vs ON l.property_state = vs.state
        LEFT JOIN economy_monthly em
            ON em.period = date_trunc('month', l.orig_date)::DATE
        LEFT JOIN state_house_prices_monthly shm
            ON shm.state = COALESCE(vs.state, 'US')
            AND shm.period = date_trunc('month', l.orig_date)::DATE
        WHERE l.orig_date < DATE '2000-01-01' AND l.orig_date < ?
        """,
        [cut_end_excl],
    ).fetchone()
    checks.add(
        "pre2000_loan_hpi_coverage",
        pre2000_loans > 0 and pre2000_missing_nat == 0 and pre2000_missing_state == 0,
        f"pre2000_loans={pre2000_loans:,}, first_orig={first_orig_date}, missing_nat={pre2000_missing_nat}, missing_state={pre2000_missing_state}",
    )

    # Check g: compare rebuilt series against pre-replace snapshots on overlapping periods
    # Report exact count of mismatches across fed funds, unemployment, national HPI, and state HPI
    new_em = con.execute(
        """
        SELECT
            period,
            federal_funds_rate_pct::DOUBLE AS federal_funds_rate_pct,
            unemployment_rate_pct::DOUBLE AS unemployment_rate_pct,
            national_house_price_index_sa::DOUBLE AS national_house_price_index_sa,
            national_house_price_index_nsa::DOUBLE AS national_house_price_index_nsa
        FROM economy_monthly
        WHERE period >= DATE '2000-01-01'
        ORDER BY period
        """
    ).fetchdf()
    new_shp = con.execute(
        """
        SELECT
            state,
            quarter_date,
            house_price_index_sa::DOUBLE AS house_price_index_sa,
            house_price_index_nsa::DOUBLE AS house_price_index_nsa
        FROM state_house_prices
        WHERE state <> 'US' AND quarter_date >= DATE '2000-01-01'
        ORDER BY state, quarter_date
        """
    ).fetchdf()

    em_overlap, em_mismatches = count_value_mismatches(
        new_em,
        old_snapshots["economy_monthly"],
        ["period"],
        [
            "federal_funds_rate_pct",
            "unemployment_rate_pct",
            "national_house_price_index_sa",
            "national_house_price_index_nsa",
        ],
    )
    shp_overlap, shp_mismatches = count_value_mismatches(
        new_shp,
        old_snapshots["state_house_prices"],
        ["state", "quarter_date"],
        ["house_price_index_sa", "house_price_index_nsa"],
    )
    total_mismatches = em_mismatches + shp_mismatches
    checks.add(
        "rebuilt_matches_old_tables",
        total_mismatches == 0,
        f"em_rows={em_overlap}, shp_rows={shp_overlap}, mismatches={total_mismatches}",
    )

    checks.finish()
    return checks


def export_outputs(con, output_dir: Path) -> tuple[Path, Path]:
    # Export economy_monthly.csv and plot house_prices_and_unemployment.png for 2000-2025
    # Save files into the sample or full stage output folder after checks succeed
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "economy_monthly.csv"
    png_path = output_dir / "house_prices_and_unemployment.png"

    econ_df = con.execute("SELECT * FROM economy_monthly ORDER BY period").fetchdf()
    econ_df.to_csv(csv_path, index=False)

    # Slice 2000-01 through 2025-12 for plotting national HPI and unemployment dynamics
    # Create two stacked axes on a white background with direct labels and clean spines
    plot_df = econ_df[
        (econ_df["period"] >= pd.Timestamp("2000-01-01"))
        & (econ_df["period"] <= pd.Timestamp("2025-12-01"))
    ].copy()
    plot_df["period"] = pd.to_datetime(plot_df["period"])

    hpi_start = float(plot_df["national_house_price_index_sa"].iloc[0])
    hpi_end = float(plot_df["national_house_price_index_sa"].iloc[-1])
    hpi_2007 = plot_df[
        (plot_df["period"] >= "2006-01-01") & (plot_df["period"] <= "2008-12-01")
    ].nlargest(1, "national_house_price_index_sa").iloc[0]
    hpi_2011 = plot_df[
        (plot_df["period"] >= "2009-01-01") & (plot_df["period"] <= "2013-12-01")
    ].nsmallest(1, "national_house_price_index_sa").iloc[0]

    ur_gfc = plot_df[
        (plot_df["period"] >= "2008-01-01") & (plot_df["period"] <= "2012-12-01")
    ].nlargest(1, "unemployment_rate_pct").iloc[0]
    ur_covid = plot_df.nlargest(1, "unemployment_rate_pct").iloc[0]
    ur_end = plot_df.iloc[-1]

    fig, (ax_hpi, ax_ur) = plt.subplots(
        2,
        1,
        figsize=(10.5, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.18},
    )
    fig.patch.set_facecolor("white")

    # Top panel: national purchase-only SA HPI with direct peak, trough, and end labels
    # Remove top and right spines and avoid legends by labelling series directly
    ax_hpi.set_facecolor("white")
    ax_hpi.plot(
        plot_df["period"],
        plot_df["national_house_price_index_sa"],
        color="#1b4f72",
        linewidth=2.0,
    )
    ax_hpi.set_ylabel("FHFA HPI (SA, 1991=100)", fontsize=10, color="#1b4f72")
    ax_hpi.grid(axis="y", linestyle=":", alpha=0.45, color="#b0b0b0")
    ax_hpi.spines["top"].set_visible(False)
    ax_hpi.spines["right"].set_visible(False)

    ax_hpi.scatter(
        [hpi_2007["period"], hpi_2011["period"], plot_df["period"].iloc[-1]],
        [
            hpi_2007["national_house_price_index_sa"],
            hpi_2011["national_house_price_index_sa"],
            hpi_end,
        ],
        color="#1b4f72",
        s=26,
        zorder=4,
    )
    ax_hpi.annotate(
        f"Pre-GFC peak {hpi_2007['national_house_price_index_sa']:.1f}\n({hpi_2007['period']:%b %Y})",
        xy=(hpi_2007["period"], hpi_2007["national_house_price_index_sa"]),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        color="#1b4f72",
    )
    ax_hpi.annotate(
        f"Trough {hpi_2011['national_house_price_index_sa']:.1f}\n({hpi_2011['period']:%b %Y})",
        xy=(hpi_2011["period"], hpi_2011["national_house_price_index_sa"]),
        xytext=(12, -26),
        textcoords="offset points",
        ha="left",
        fontsize=8.5,
        color="#1b4f72",
    )
    ax_hpi.annotate(
        f"National HPI: {hpi_end:.1f}\n(Dec 2025)",
        xy=(plot_df["period"].iloc[-1], hpi_end),
        xytext=(-4, 10),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#1b4f72",
    )
    ax_hpi.set_ylim(100, hpi_end * 1.18)

    # Bottom panel: national unemployment rate breaking at the missing Oct 2025 point
    # Highlight GFC and COVID spikes plus the Dec 2025 reading with direct labels
    ax_ur.set_facecolor("white")
    ax_ur.plot(
        plot_df["period"],
        plot_df["unemployment_rate_pct"],
        color="#b03a2e",
        linewidth=1.8,
    )
    ax_ur.set_ylabel("Unemployment Rate (%)", fontsize=10, color="#b03a2e")
    ax_ur.grid(axis="y", linestyle=":", alpha=0.45, color="#b0b0b0")
    ax_ur.spines["top"].set_visible(False)
    ax_ur.spines["right"].set_visible(False)

    ax_ur.scatter(
        [ur_gfc["period"], ur_covid["period"], ur_end["period"]],
        [
            ur_gfc["unemployment_rate_pct"],
            ur_covid["unemployment_rate_pct"],
            ur_end["unemployment_rate_pct"],
        ],
        color="#b03a2e",
        s=26,
        zorder=4,
    )
    ax_ur.annotate(
        f"GFC peak {ur_gfc['unemployment_rate_pct']:.1f}% ({ur_gfc['period']:%b %Y})",
        xy=(ur_gfc["period"], ur_gfc["unemployment_rate_pct"]),
        xytext=(8, 6),
        textcoords="offset points",
        ha="left",
        fontsize=8.5,
        color="#b03a2e",
    )
    ax_ur.annotate(
        f"COVID peak {ur_covid['unemployment_rate_pct']:.1f}% ({ur_covid['period']:%b %Y})",
        xy=(ur_covid["period"], ur_covid["unemployment_rate_pct"]),
        xytext=(-10, -4),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.5,
        color="#b03a2e",
    )
    ax_ur.annotate(
        f"Unemployment:\n{ur_end['unemployment_rate_pct']:.1f}% (Dec 2025)",
        xy=(ur_end["period"], ur_end["unemployment_rate_pct"]),
        xytext=(-4, 16),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#b03a2e",
    )
    ax_ur.set_ylim(2, 16.5)
    ax_ur.xaxis.set_major_locator(mdates.YearLocator(5))
    ax_ur.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_ur.set_xlim(pd.Timestamp("1999-10-01"), pd.Timestamp("2026-08-01"))

    fig.suptitle(
        f"US house prices tripled from 2000 to 2025 ({hpi_start:.0f} to {hpi_end:.0f}) despite two unemployment shocks",
        fontsize=11.8,
        fontweight="bold",
        x=0.08,
        y=0.97,
        ha="left",
        color="#1a1a1a",
    )
    fig.text(
        0.08,
        0.925,
        "FHFA purchase-only national HPI (seasonally adjusted, 1991=100) and FRED unemployment rate, Jan 2000 - Dec 2025 (Oct 2025 unrate unrecorded)",
        fontsize=9.2,
        ha="left",
        color="#555555",
    )

    fig.subplots_adjust(left=0.08, right=0.96, top=0.88, bottom=0.08)
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    return csv_path, png_path


def print_summary(con, sample: bool) -> None:
    # Print a concise control-total summary for all rebuilt macroeconomic tables
    # Query row counts and date spans directly from the uncommitted tables
    em_cnt, em_min, em_max = con.execute(
        "SELECT COUNT(*), MIN(period), MAX(period) FROM economy_monthly"
    ).fetchone()
    shp_cnt, shp_places, shp_min, shp_max = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT state), MIN(quarter_label), MAX(quarter_label) FROM state_house_prices"
    ).fetchone()
    shm_cnt, shm_min, shm_max = con.execute(
        "SELECT COUNT(*), MIN(period), MAX(period) FROM state_house_prices_monthly"
    ).fetchone()
    src_cnt = con.execute("SELECT COUNT(*) FROM economy_sources").fetchone()[0]

    mode = "sample" if sample else "full"
    print(f"Database: {mode}")
    print(
        f"Control totals: economy_monthly={em_cnt:,} ({em_min}..{em_max}), "
        f"state_house_prices={shp_cnt:,} ({shp_places} places, {shp_min}..{shp_max}), "
        f"state_house_prices_monthly={shm_cnt:,} ({shm_min}..{shm_max}), "
        f"economy_sources={src_cnt}"
    )


def main() -> None:
    # Rebuild all macroeconomic tables, validate checks, log the run, and export outputs
    # Execute all database writes and checks inside one transaction that commits only on pass
    args = parse_args()
    config = settings()
    checks = Checks()

    macro_dir = REPO_ROOT / config["paths"]["macro_folder"]
    cut_month = config["data"]["data_cut_month"]
    mode_folder = "sample" if args.sample else "full"
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / mode_folder

    raw = load_raw_macro(macro_dir)

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            old_snapshots = snapshot_existing_tables(con)
            loan_rates = fetch_monthly_loan_rates(con, cut_month)
            econ_df = build_economy_monthly_df(raw, loan_rates)
            state_q_df = build_state_house_prices_df(raw)
            state_m_df = build_state_house_prices_monthly_df(
                state_q_df, econ_df["period"].tolist()
            )
            sources_df = build_economy_sources_df(raw)

            write_tables(con, econ_df, state_q_df, state_m_df, sources_df)
            print_summary(con, args.sample)
            run_checks(con, raw, old_snapshots, cut_month, checks)
            record_run(con, "1.03", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
            export_outputs(con, output_dir)
        finally:
            # Roll back any uncommitted table changes if any check or step failed
            # Ensure the database never retains partial or unvalidated updates
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)
    finally:
        # Close the DuckDB connection cleanly so file locks are always released
        # Run close inside finally regardless of success or error
        con.close()


if __name__ == "__main__":
    main()
