import argparse
import csv
import duckdb
from datetime import date
import math
import os
from pathlib import Path
import sys

# Add the repository root to the import path when running this script directly
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Point matplotlib cache to a writable workspace temp directory before importing pyplot
# Avoid read-only home config warnings while preserving user-provided MPLCONFIGDIR
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from residential_mortgages.shared import Checks, connect, record_run, settings

GAP_WARN_THRESHOLD_PCT = 0.1
SUMMARY_TOLERANCE = 1e-9

FLAGS_TABLE_COMMENT = (
    "One row per loan summarising monthly reporting coverage, internal gaps, "
    "post-exit rows, silent stops before data_cut_month, entry seasoning, and servicer changes."
)
SUMMARY_TABLE_COMMENT = (
    "Annual summary by acquisition_year of monthly history coverage, gaps, "
    "stopped-without-exit share, seasoning, and servicer changes."
)


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database execution
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Check monthly loan history coverage, gaps, exits, seasoning, and servicer changes."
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


def create_flags_table(con) -> None:
    # Create or replace loan_history_flags with explicit column types and table comment
    # Define one row per loan for monthly history completeness and lifecycle status flags
    con.execute(
        """
        CREATE OR REPLACE TABLE loan_history_flags (
            loan_id VARCHAR,
            acquisition_quarter VARCHAR,
            acquisition_year INTEGER,
            orig_date DATE,
            months_reported INTEGER,
            first_month DATE,
            last_month DATE,
            internal_gap_months INTEGER,
            has_internal_gap BOOLEAN,
            rows_after_exit INTEGER,
            exit_code VARCHAR,
            exit_reason VARCHAR,
            exit_month DATE,
            active_at_cut BOOLEAN,
            stopped_without_exit BOOLEAN,
            history_status VARCHAR,
            seasoning_months INTEGER,
            servicer_changes INTEGER
        )
        """
    )
    con.execute(f"COMMENT ON TABLE loan_history_flags IS '{FLAGS_TABLE_COMMENT}'")


def insert_quarter_history(con, quarter: str, cutoff_date: date) -> None:
    # Compute and insert monthly history flags for all loans in one acquisition quarter
    # Aggregate needed loan_months columns first and only window subsets for servicer changes and post-exit rows
    con.execute(
        """
        INSERT INTO loan_history_flags
        WITH q_loans AS (
            SELECT
                loan_id,
                acquisition_quarter,
                CAST(SUBSTR(acquisition_quarter, 1, 4) AS INTEGER) AS acquisition_year,
                orig_date
            FROM loans
            WHERE acquisition_quarter = ?
        ),
        m_base AS (
            SELECT
                m.loan_id,
                CAST(COUNT(*) AS INTEGER) AS months_reported,
                CAST(COUNT(DISTINCT CAST(DATE_TRUNC('month', m.reporting_period) AS DATE)) AS INTEGER) AS distinct_months,
                CAST(MIN(DATE_TRUNC('month', m.reporting_period)) AS DATE) AS first_month,
                CAST(MAX(DATE_TRUNC('month', m.reporting_period)) AS DATE) AS last_month,
                MIN(m.reporting_period) FILTER (
                    WHERE NULLIF(TRIM(m.zero_balance_code), '') IS NOT NULL
                ) AS first_exit_rp,
                MAX(m.reporting_period) AS last_rp,
                ARG_MIN(NULLIF(TRIM(m.zero_balance_code), ''), m.reporting_period) FILTER (
                    WHERE NULLIF(TRIM(m.zero_balance_code), '') IS NOT NULL
                ) AS exit_code,
                ARG_MIN(NULLIF(TRIM(m.exit_reason), ''), m.reporting_period) FILTER (
                    WHERE NULLIF(TRIM(m.zero_balance_code), '') IS NOT NULL
                ) AS exit_reason,
                COUNT(DISTINCT NULLIF(TRIM(m.servicer_name), '')) AS distinct_servicers
            FROM loan_months m
            WHERE m.acquisition_quarter = ?
              AND DATE_TRUNC('month', m.reporting_period) <= ?
            GROUP BY m.loan_id
        ),
        post_exit_candidates AS (
            SELECT loan_id
            FROM m_base
            WHERE first_exit_rp IS NOT NULL
              AND (last_rp > first_exit_rp OR months_reported > distinct_months)
        ),
        post_exit_ordered AS (
            SELECT
                m.loan_id,
                NULLIF(TRIM(m.zero_balance_code), '') AS zb_code,
                ROW_NUMBER() OVER (
                    PARTITION BY m.loan_id
                    ORDER BY
                        m.reporting_period ASC,
                        CASE WHEN NULLIF(TRIM(m.zero_balance_code), '') IS NOT NULL THEN 0 ELSE 1 END ASC
                ) AS rn
            FROM loan_months m
            JOIN post_exit_candidates c ON m.loan_id = c.loan_id
            WHERE m.acquisition_quarter = ?
              AND DATE_TRUNC('month', m.reporting_period) <= ?
        ),
        post_exit_counts AS (
            SELECT
                o.loan_id,
                CAST(COUNT(*) FILTER (WHERE o.rn > fe.first_exit_rn) AS INTEGER) AS rows_after_exit
            FROM post_exit_ordered o
            JOIN (
                SELECT loan_id, MIN(rn) AS first_exit_rn
                FROM post_exit_ordered
                WHERE zb_code IS NOT NULL
                GROUP BY loan_id
            ) fe ON o.loan_id = fe.loan_id
            GROUP BY o.loan_id
        ),
        multi_svc_loans AS (
            SELECT loan_id
            FROM m_base
            WHERE distinct_servicers > 1
        ),
        svc_lag AS (
            SELECT
                m.loan_id,
                NULLIF(TRIM(m.servicer_name), '') AS svc,
                LAG(NULLIF(TRIM(m.servicer_name), '')) OVER (
                    PARTITION BY m.loan_id ORDER BY m.reporting_period ASC
                ) AS prev_svc
            FROM loan_months m
            JOIN multi_svc_loans s ON m.loan_id = s.loan_id
            WHERE m.acquisition_quarter = ?
              AND DATE_TRUNC('month', m.reporting_period) <= ?
              AND NULLIF(TRIM(m.servicer_name), '') IS NOT NULL
        ),
        svc_counts AS (
            SELECT
                loan_id,
                CAST(COUNT(*) FILTER (WHERE prev_svc IS NOT NULL AND svc <> prev_svc) AS INTEGER) AS servicer_changes
            FROM svc_lag
            GROUP BY loan_id
        ),
        assembled AS (
            SELECT
                l.loan_id,
                l.acquisition_quarter,
                l.acquisition_year,
                l.orig_date,
                COALESCE(b.months_reported, 0) AS months_reported,
                b.first_month,
                b.last_month,
                CASE
                    WHEN b.first_month IS NULL THEN 0
                    ELSE CAST(
                        GREATEST(0, DATE_DIFF('month', b.first_month, b.last_month) + 1 - b.distinct_months)
                        AS INTEGER
                    )
                END AS internal_gap_months,
                COALESCE(pe.rows_after_exit, 0) AS rows_after_exit,
                b.exit_code,
                b.exit_reason,
                CAST(DATE_TRUNC('month', b.first_exit_rp) AS DATE) AS exit_month,
                (b.exit_code IS NULL AND b.last_month = ?) AS active_at_cut,
                (b.exit_code IS NULL AND (b.last_month < ? OR b.last_month IS NULL)) AS stopped_without_exit,
                CASE
                    WHEN b.first_month IS NULL OR l.orig_date IS NULL THEN NULL
                    ELSE CAST(
                        DATE_DIFF('month', CAST(DATE_TRUNC('month', l.orig_date) AS DATE), b.first_month)
                        AS INTEGER
                    )
                END AS seasoning_months,
                COALESCE(sc.servicer_changes, 0) AS servicer_changes
            FROM q_loans l
            LEFT JOIN m_base b ON l.loan_id = b.loan_id
            LEFT JOIN post_exit_counts pe ON l.loan_id = pe.loan_id
            LEFT JOIN svc_counts sc ON l.loan_id = sc.loan_id
        )
        SELECT
            loan_id,
            acquisition_quarter,
            acquisition_year,
            orig_date,
            months_reported,
            first_month,
            last_month,
            internal_gap_months,
            (internal_gap_months > 0) AS has_internal_gap,
            rows_after_exit,
            exit_code,
            exit_reason,
            exit_month,
            active_at_cut,
            stopped_without_exit,
            CASE
                WHEN exit_code IS NOT NULL THEN 'exited'
                WHEN active_at_cut THEN 'active_at_cut'
                ELSE 'stopped_without_exit'
            END AS history_status,
            seasoning_months,
            servicer_changes
        FROM assembled
        """,
        [
            quarter,
            quarter,
            cutoff_date,
            quarter,
            cutoff_date,
            quarter,
            cutoff_date,
            cutoff_date,
            cutoff_date,
        ],
    )


def validate_whole_tables(con) -> dict:
    # Check whole loans and loan_months tables for partition coverage, null keys, and cross-quarter duplicates
    # Validate null loan_id, reporting_period, and acquisition_quarter before any date filter or quarter loop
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
    loans_total = int(loans_row[0])
    loans_null_id = int(loans_row[1])
    loans_distinct_id = int(loans_row[2])
    loans_blank_quarter = int(loans_row[3])
    loans_dups = (loans_total - loans_null_id) - loans_distinct_id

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

    return {
        "quarters": quarters,
        "loans_total": loans_total,
        "loans_null_id": loans_null_id,
        "loans_dups": loans_dups,
        "loans_blank_quarter": loans_blank_quarter,
        "lm_total_rows": int(lm_row[0]),
        "lm_blank_quarter": int(lm_row[1]),
        "lm_orphan_quarter": int(lm_row[2]),
        "lm_null_loan_id": int(lm_row[3]),
        "lm_null_rp": int(lm_row[4]),
    }


def build_loan_history_flags(con, quarters: list[str], cutoff_date: date) -> None:
    # Build loan_history_flags incrementally across all validated acquisition quarters in loans
    # Create the target table once and insert per-quarter history flags inside the active transaction
    create_flags_table(con)
    for quarter in quarters:
        insert_quarter_history(con, quarter, cutoff_date)


def build_monthly_history_summary(con) -> None:
    # Create or replace monthly_history_summary aggregated by acquisition year
    # Roll up counts, shares, and seasoning percentiles directly from loan_history_flags
    con.execute(
        """
        CREATE OR REPLACE TABLE monthly_history_summary AS
        SELECT
            acquisition_year,
            COUNT(*) AS loans,
            COUNT(*) FILTER (WHERE history_status = 'active_at_cut') AS active_at_cut,
            COUNT(*) FILTER (WHERE history_status = 'exited') AS exited,
            COUNT(*) FILTER (WHERE history_status = 'stopped_without_exit') AS stopped_without_exit,
            COUNT(*) FILTER (WHERE has_internal_gap) AS loans_with_gaps,
            COALESCE(SUM(internal_gap_months), 0) AS total_gap_months,
            COUNT(*) FILTER (WHERE rows_after_exit > 0) AS loans_with_rows_after_exit,
            COALESCE(SUM(rows_after_exit), 0) AS total_rows_after_exit,
            COUNT(*) FILTER (WHERE servicer_changes > 0) AS loans_with_servicer_change,
            CAST(COUNT(*) FILTER (WHERE has_internal_gap) AS DOUBLE) / COUNT(*) AS share_with_gaps,
            CAST(COUNT(*) FILTER (WHERE stopped_without_exit) AS DOUBLE) / COUNT(*) AS share_stopped_without_exit,
            CAST(MEDIAN(seasoning_months) AS DOUBLE) AS median_seasoning_months,
            CAST(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY seasoning_months) AS DOUBLE) AS p95_seasoning_months,
            CAST(COUNT(*) FILTER (WHERE servicer_changes > 0) AS DOUBLE) / COUNT(*) AS share_with_servicer_change
        FROM loan_history_flags
        GROUP BY acquisition_year
        ORDER BY acquisition_year
        """
    )
    con.execute(
        f"COMMENT ON TABLE monthly_history_summary IS '{SUMMARY_TABLE_COMMENT}'"
    )


def fetch_summary_metrics(con) -> dict:
    # Query aggregate control totals and validation counts from loan_history_flags
    # Return counts for loans, status partitions, gaps, post-exit rows, seasoning, and servicer changes
    row = con.execute(
        """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT loan_id) AS distinct_loans,
            COALESCE(SUM(months_reported), 0) AS total_months_reported,
            COUNT(*) FILTER (WHERE history_status = 'active_at_cut') AS active_at_cut,
            COUNT(*) FILTER (WHERE history_status = 'exited') AS exited,
            COUNT(*) FILTER (WHERE history_status = 'stopped_without_exit') AS stopped_without_exit,
            COUNT(*) FILTER (
                WHERE (CASE WHEN exit_code IS NOT NULL THEN 1 ELSE 0 END)
                    + (CASE WHEN active_at_cut THEN 1 ELSE 0 END)
                    + (CASE WHEN stopped_without_exit THEN 1 ELSE 0 END) <> 1
                   OR history_status NOT IN ('active_at_cut', 'exited', 'stopped_without_exit')
                   OR history_status IS NULL
            ) AS status_invalid_count,
            COUNT(*) FILTER (WHERE has_internal_gap) AS loans_with_gaps,
            COALESCE(SUM(internal_gap_months), 0) AS total_gap_months,
            COUNT(*) FILTER (WHERE rows_after_exit > 0) AS loans_with_rows_after_exit,
            COALESCE(SUM(rows_after_exit), 0) AS total_rows_after_exit,
            CAST(MEDIAN(seasoning_months) AS DOUBLE) AS median_seasoning_months,
            COUNT(*) FILTER (WHERE servicer_changes > 0) AS loans_with_servicer_change
        FROM loan_history_flags
        """
    ).fetchone()
    return {
        "total_rows": int(row[0]),
        "distinct_loans": int(row[1]),
        "total_months_reported": int(row[2]),
        "active_at_cut": int(row[3]),
        "exited": int(row[4]),
        "stopped_without_exit": int(row[5]),
        "status_invalid_count": int(row[6]),
        "loans_with_gaps": int(row[7]),
        "total_gap_months": int(row[8]),
        "loans_with_rows_after_exit": int(row[9]),
        "total_rows_after_exit": int(row[10]),
        "median_seasoning_months": float(row[11]) if row[11] is not None else 0.0,
        "loans_with_servicer_change": int(row[12]),
    }


def print_summary(sample: bool, quarter_count: int, metrics: dict) -> None:
    # Print concise database mode, row counts, and monthly history control totals
    # Report portfolio-level counts without dumping table rows
    mode = "sample" if sample else "full"
    print(f"Database: {mode}")
    print(
        f"Control totals: quarters={quarter_count}, loans={metrics['total_rows']:,}, "
        f"loan_months_reported={metrics['total_months_reported']:,}, "
        f"active_at_cut={metrics['active_at_cut']:,}, exited={metrics['exited']:,}, "
        f"stopped_without_exit={metrics['stopped_without_exit']:,}, "
        f"loans_with_gaps={metrics['loans_with_gaps']:,} ({metrics['total_gap_months']:,} months), "
        f"rows_after_exit={metrics['total_rows_after_exit']:,} ({metrics['loans_with_rows_after_exit']:,} loans), "
        f"median_seasoning={metrics['median_seasoning_months']:.1f} mo, "
        f"servicer_change_loans={metrics['loans_with_servicer_change']:,}"
    )


def weighted_quantile(freq_pairs: list[tuple[int, int]], q: float) -> float | None:
    # Compute an exact linear-interpolated quantile from sorted (value, count) pairs
    # Walk cumulative counts at floor and ceil positions matching DuckDB PERCENTILE_CONT
    total = sum(cnt for _, cnt in freq_pairs)
    if total == 0:
        return None
    if total == 1:
        return float(freq_pairs[0][0])

    pos = q * (total - 1)
    lo_idx = int(math.floor(pos))
    hi_idx = int(math.ceil(pos))
    frac = pos - lo_idx

    lo_val = None
    hi_val = None
    cum = 0
    for val, cnt in freq_pairs:
        cum += cnt
        if lo_val is None and cum > lo_idx:
            lo_val = float(val)
        if hi_val is None and cum > hi_idx:
            hi_val = float(val)
            break

    return lo_val * (1.0 - frac) + hi_val * frac


def audit_flags_against_source(con, quarters: list[str], cutoff_date: date) -> dict:
    # Independently recompute every per-loan history field from loans and loan_months one quarter at a time
    # Compare every column in loan_history_flags per loan and accumulate independent portfolio and annual counts
    totals = {
        "expected_loans": 0,
        "flag_loans": 0,
        "within_q_dup_rp": 0,
        "wrong_quarter_loans": 0,
        "key_mismatches": 0,
        "indep_active": 0,
        "indep_exited": 0,
        "indep_stopped": 0,
        "indep_gap_loans": 0,
        "indep_gap_months": 0,
        "indep_post_exit_loans": 0,
        "indep_post_exit_rows": 0,
        "indep_svc_change_loans": 0,
        "status_mismatches": 0,
        "gap_mismatches": 0,
        "post_exit_mismatches": 0,
        "timeline_mismatches": 0,
        "servicer_mismatches": 0,
    }
    yearly_source: dict[int, dict[str, int]] = {}

    for quarter in quarters:
        yr = int(quarter[:4])
        if yr not in yearly_source:
            yearly_source[yr] = {
                "loans": 0,
                "active_at_cut": 0,
                "exited": 0,
                "stopped_without_exit": 0,
                "loans_with_gaps": 0,
                "total_gap_months": 0,
                "loans_with_rows_after_exit": 0,
                "total_rows_after_exit": 0,
                "loans_with_servicer_change": 0,
            }

        row = con.execute(
            """
            WITH q_loans AS (
                SELECT
                    loan_id,
                    acquisition_quarter,
                    CAST(SUBSTR(acquisition_quarter, 1, 4) AS INTEGER) AS acquisition_year,
                    orig_date
                FROM loans
                WHERE acquisition_quarter = ?
            ),
            q_flags AS (
                SELECT
                    loan_id,
                    acquisition_quarter,
                    acquisition_year,
                    orig_date,
                    months_reported,
                    first_month,
                    last_month,
                    internal_gap_months,
                    has_internal_gap,
                    rows_after_exit,
                    exit_code,
                    exit_reason,
                    exit_month,
                    active_at_cut,
                    stopped_without_exit,
                    history_status,
                    seasoning_months,
                    servicer_changes
                FROM loan_history_flags
                WHERE acquisition_quarter = ?
            ),
            m_agg AS (
                SELECT
                    loan_id,
                    CAST(COUNT(*) AS INTEGER) AS months_reported,
                    CAST(COUNT(DISTINCT reporting_period) AS INTEGER) AS distinct_rp,
                    CAST(COUNT(DISTINCT (YEAR(reporting_period) * 12 + MONTH(reporting_period))) AS INTEGER) AS distinct_months,
                    CAST(MAKE_DATE(YEAR(MIN(reporting_period)), MONTH(MIN(reporting_period)), 1) AS DATE) AS first_month,
                    CAST(MAKE_DATE(YEAR(MAX(reporting_period)), MONTH(MAX(reporting_period)), 1) AS DATE) AS last_month,
                    MIN(reporting_period) FILTER (
                        WHERE NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
                    ) AS first_exit_rp,
                    MAX(reporting_period) AS last_rp,
                    COUNT(DISTINCT NULLIF(TRIM(servicer_name), '')) AS distinct_servicers
                FROM loan_months
                WHERE acquisition_quarter = ?
                  AND reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', reporting_period) <= ?
                GROUP BY loan_id
            ),
            first_exit AS (
                SELECT
                    loan_id,
                    NULLIF(TRIM(zero_balance_code), '') AS exit_code,
                    NULLIF(TRIM(exit_reason), '') AS exit_reason,
                    CAST(MAKE_DATE(YEAR(reporting_period), MONTH(reporting_period), 1) AS DATE) AS exit_month
                FROM loan_months
                WHERE acquisition_quarter = ?
                  AND reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', reporting_period) <= ?
                  AND NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
                QUALIFY ROW_NUMBER() OVER (PARTITION BY loan_id ORDER BY reporting_period ASC) = 1
            ),
            post_exit_candidates AS (
                SELECT loan_id, first_exit_rp
                FROM m_agg
                WHERE first_exit_rp IS NOT NULL
                  AND (last_rp > first_exit_rp OR months_reported > distinct_rp)
            ),
            post_exit_counts AS (
                SELECT
                    m.loan_id,
                    CAST(
                        COUNT(*) FILTER (WHERE m.reporting_period > c.first_exit_rp)
                        + GREATEST(0, COUNT(*) FILTER (WHERE m.reporting_period = c.first_exit_rp) - 1)
                        AS INTEGER
                    ) AS rows_after_exit
                FROM loan_months m
                JOIN post_exit_candidates c ON m.loan_id = c.loan_id
                WHERE m.acquisition_quarter = ?
                  AND m.reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', m.reporting_period) <= ?
                GROUP BY m.loan_id
            ),
            multi_svc_loans AS (
                SELECT loan_id
                FROM m_agg
                WHERE distinct_servicers > 1
            ),
            svc_lists AS (
                SELECT
                    m.loan_id,
                    LIST(NULLIF(TRIM(m.servicer_name), '') ORDER BY m.reporting_period ASC) AS svc_seq
                FROM loan_months m
                JOIN multi_svc_loans s ON m.loan_id = s.loan_id
                WHERE m.acquisition_quarter = ?
                  AND m.reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', m.reporting_period) <= ?
                  AND NULLIF(TRIM(m.servicer_name), '') IS NOT NULL
                GROUP BY m.loan_id
            ),
            svc_counts AS (
                SELECT
                    loan_id,
                    CAST(
                        len(
                            list_filter(
                                range(2, len(svc_seq) + 1),
                                lambda i: svc_seq[i] <> svc_seq[i - 1]
                            )
                        ) AS INTEGER
                    ) AS servicer_changes
                FROM svc_lists
            ),
            expected AS (
                SELECT
                    l.loan_id,
                    l.acquisition_quarter,
                    l.acquisition_year,
                    l.orig_date,
                    COALESCE(m.months_reported, 0) AS months_reported,
                    COALESCE(m.months_reported - m.distinct_rp, 0) AS within_q_dup_rp,
                    m.first_month,
                    m.last_month,
                    CASE
                        WHEN m.first_month IS NULL THEN 0
                        ELSE CAST(
                            GREATEST(
                                0,
                                (YEAR(m.last_month) - YEAR(m.first_month)) * 12
                                + (MONTH(m.last_month) - MONTH(m.first_month))
                                + 1
                                - m.distinct_months
                            ) AS INTEGER
                        )
                    END AS internal_gap_months,
                    COALESCE(pe.rows_after_exit, 0) AS rows_after_exit,
                    fe.exit_code,
                    fe.exit_reason,
                    fe.exit_month,
                    (fe.exit_code IS NULL AND m.last_month = ?) AS active_at_cut,
                    (fe.exit_code IS NULL AND (m.last_month < ? OR m.last_month IS NULL)) AS stopped_without_exit,
                    CASE
                        WHEN fe.exit_code IS NOT NULL THEN 'exited'
                        WHEN m.last_month = ? THEN 'active_at_cut'
                        ELSE 'stopped_without_exit'
                    END AS history_status,
                    CASE
                        WHEN m.first_month IS NULL OR l.orig_date IS NULL THEN NULL
                        ELSE CAST(
                            (YEAR(m.first_month) - YEAR(l.orig_date)) * 12
                            + (MONTH(m.first_month) - MONTH(l.orig_date))
                            AS INTEGER
                        )
                    END AS seasoning_months,
                    COALESCE(sc.servicer_changes, 0) AS servicer_changes
                FROM q_loans l
                LEFT JOIN m_agg m ON l.loan_id = m.loan_id
                LEFT JOIN first_exit fe ON l.loan_id = fe.loan_id
                LEFT JOIN post_exit_counts pe ON l.loan_id = pe.loan_id
                LEFT JOIN svc_counts sc ON l.loan_id = sc.loan_id
            )
            SELECT
                -- Monthly loans of this quarter that are not loans of this quarter; with unique
                -- loans.loan_id this catches a loan split across quarters without a whole-table scan
                (SELECT COUNT(*) FROM m_agg WHERE loan_id NOT IN (SELECT loan_id FROM q_loans)) AS wrong_quarter_loans,
                COUNT(e.loan_id) AS expected_loans,
                COUNT(f.loan_id) AS flag_loans,
                COALESCE(SUM(e.within_q_dup_rp), 0) AS within_q_dup_rp,
                COUNT(*) FILTER (
                    WHERE e.loan_id IS NULL
                       OR f.loan_id IS NULL
                       OR e.acquisition_quarter IS DISTINCT FROM f.acquisition_quarter
                       OR e.acquisition_year IS DISTINCT FROM f.acquisition_year
                       OR e.orig_date IS DISTINCT FROM f.orig_date
                ) AS key_mismatches,
                COUNT(*) FILTER (WHERE e.active_at_cut) AS indep_active,
                COUNT(*) FILTER (WHERE e.exit_code IS NOT NULL) AS indep_exited,
                COUNT(*) FILTER (WHERE e.stopped_without_exit) AS indep_stopped,
                COUNT(*) FILTER (WHERE e.internal_gap_months > 0) AS indep_gap_loans,
                COALESCE(SUM(e.internal_gap_months), 0) AS indep_gap_months,
                COUNT(*) FILTER (WHERE e.rows_after_exit > 0) AS indep_post_exit_loans,
                COALESCE(SUM(e.rows_after_exit), 0) AS indep_post_exit_rows,
                COUNT(*) FILTER (WHERE e.servicer_changes > 0) AS indep_svc_change_loans,
                COUNT(*) FILTER (
                    WHERE e.loan_id IS NOT NULL AND f.loan_id IS NOT NULL AND (
                        f.exit_code IS DISTINCT FROM e.exit_code
                        OR f.exit_reason IS DISTINCT FROM e.exit_reason
                        OR f.exit_month IS DISTINCT FROM e.exit_month
                        OR f.active_at_cut IS DISTINCT FROM e.active_at_cut
                        OR f.stopped_without_exit IS DISTINCT FROM e.stopped_without_exit
                        OR f.history_status IS DISTINCT FROM e.history_status
                    )
                ) AS status_mismatches,
                COUNT(*) FILTER (
                    WHERE e.loan_id IS NOT NULL AND f.loan_id IS NOT NULL AND (
                        f.internal_gap_months IS DISTINCT FROM e.internal_gap_months
                        OR f.has_internal_gap IS DISTINCT FROM (e.internal_gap_months > 0)
                    )
                ) AS gap_mismatches,
                COUNT(*) FILTER (
                    WHERE e.loan_id IS NOT NULL AND f.loan_id IS NOT NULL
                      AND f.rows_after_exit IS DISTINCT FROM e.rows_after_exit
                ) AS post_exit_mismatches,
                COUNT(*) FILTER (
                    WHERE e.loan_id IS NOT NULL AND f.loan_id IS NOT NULL AND (
                        f.months_reported IS DISTINCT FROM e.months_reported
                        OR f.first_month IS DISTINCT FROM e.first_month
                        OR f.last_month IS DISTINCT FROM e.last_month
                        OR f.seasoning_months IS DISTINCT FROM e.seasoning_months
                    )
                ) AS timeline_mismatches,
                COUNT(*) FILTER (
                    WHERE e.loan_id IS NOT NULL AND f.loan_id IS NOT NULL
                      AND f.servicer_changes IS DISTINCT FROM e.servicer_changes
                ) AS servicer_mismatches
            FROM expected e
            FULL OUTER JOIN q_flags f ON e.loan_id = f.loan_id
            """,
            [
                quarter,
                quarter,
                quarter,
                cutoff_date,
                quarter,
                cutoff_date,
                quarter,
                cutoff_date,
                quarter,
                cutoff_date,
                cutoff_date,
                cutoff_date,
                cutoff_date,
            ],
        ).fetchone()

        totals["wrong_quarter_loans"] += int(row[0])
        q_vals = [int(v) for v in row[1:]]
        totals["expected_loans"] += q_vals[0]
        totals["flag_loans"] += q_vals[1]
        totals["within_q_dup_rp"] += q_vals[2]
        totals["key_mismatches"] += q_vals[3]
        totals["indep_active"] += q_vals[4]
        totals["indep_exited"] += q_vals[5]
        totals["indep_stopped"] += q_vals[6]
        totals["indep_gap_loans"] += q_vals[7]
        totals["indep_gap_months"] += q_vals[8]
        totals["indep_post_exit_loans"] += q_vals[9]
        totals["indep_post_exit_rows"] += q_vals[10]
        totals["indep_svc_change_loans"] += q_vals[11]
        totals["status_mismatches"] += q_vals[12]
        totals["gap_mismatches"] += q_vals[13]
        totals["post_exit_mismatches"] += q_vals[14]
        totals["timeline_mismatches"] += q_vals[15]
        totals["servicer_mismatches"] += q_vals[16]

        ys = yearly_source[yr]
        ys["loans"] += q_vals[0]
        ys["active_at_cut"] += q_vals[4]
        ys["exited"] += q_vals[5]
        ys["stopped_without_exit"] += q_vals[6]
        ys["loans_with_gaps"] += q_vals[7]
        ys["total_gap_months"] += q_vals[8]
        ys["loans_with_rows_after_exit"] += q_vals[9]
        ys["total_rows_after_exit"] += q_vals[10]
        ys["loans_with_servicer_change"] += q_vals[11]

    totals["yearly_source"] = yearly_source
    return totals


def recompute_yearly_summary(con) -> dict[int, dict]:
    # Independently recompute all annual summary counts, shares, and seasoning quantiles from loan_history_flags
    # Aggregate counts with CASE expressions and compute shares and percentiles in Python from frequency histograms
    count_rows = con.execute(
        """
        SELECT
            acquisition_year,
            COUNT(*) AS loans,
            COALESCE(SUM(CASE WHEN history_status = 'active_at_cut' THEN 1 ELSE 0 END), 0) AS active_at_cut,
            COALESCE(SUM(CASE WHEN history_status = 'exited' THEN 1 ELSE 0 END), 0) AS exited,
            COALESCE(SUM(CASE WHEN history_status = 'stopped_without_exit' THEN 1 ELSE 0 END), 0) AS stopped_without_exit,
            COALESCE(SUM(CASE WHEN has_internal_gap THEN 1 ELSE 0 END), 0) AS loans_with_gaps,
            COALESCE(SUM(internal_gap_months), 0) AS total_gap_months,
            COALESCE(SUM(CASE WHEN rows_after_exit > 0 THEN 1 ELSE 0 END), 0) AS loans_with_rows_after_exit,
            COALESCE(SUM(rows_after_exit), 0) AS total_rows_after_exit,
            COALESCE(SUM(CASE WHEN servicer_changes > 0 THEN 1 ELSE 0 END), 0) AS loans_with_servicer_change
        FROM loan_history_flags
        GROUP BY acquisition_year
        ORDER BY acquisition_year
        """
    ).fetchall()

    hist_rows = con.execute(
        """
        SELECT acquisition_year, seasoning_months, COUNT(*)
        FROM loan_history_flags
        WHERE seasoning_months IS NOT NULL
        GROUP BY acquisition_year, seasoning_months
        ORDER BY acquisition_year, seasoning_months
        """
    ).fetchall()
    hist_by_year: dict[int, list[tuple[int, int]]] = {}
    for yr, seas_val, cnt in hist_rows:
        hist_by_year.setdefault(int(yr), []).append((int(seas_val), int(cnt)))

    yearly: dict[int, dict] = {}
    for row in count_rows:
        yr = int(row[0])
        loans_n = int(row[1])
        gaps_n = int(row[5])
        stopped_n = int(row[4])
        svc_n = int(row[9])
        freq_pairs = hist_by_year.get(yr, [])
        yearly[yr] = {
            "loans": loans_n,
            "active_at_cut": int(row[2]),
            "exited": int(row[3]),
            "stopped_without_exit": stopped_n,
            "loans_with_gaps": gaps_n,
            "total_gap_months": int(row[6]),
            "loans_with_rows_after_exit": int(row[7]),
            "total_rows_after_exit": int(row[8]),
            "loans_with_servicer_change": svc_n,
            "share_with_gaps": (gaps_n / loans_n) if loans_n else 0.0,
            "share_stopped_without_exit": (stopped_n / loans_n) if loans_n else 0.0,
            "median_seasoning_months": weighted_quantile(freq_pairs, 0.5),
            "p95_seasoning_months": weighted_quantile(freq_pairs, 0.95),
            "share_with_servicer_change": (svc_n / loans_n) if loans_n else 0.0,
        }
    return yearly


def floats_match(actual, expected, tol: float = SUMMARY_TOLERANCE) -> bool:
    # Compare two nullable floating-point summary values within the allowed numeric tolerance
    # Treat two NULL values as matching and fail if only one is NULL or absolute difference exceeds tol
    if actual is None and expected is None:
        return True
    if actual is None or expected is None:
        return False
    return abs(float(actual) - float(expected)) <= tol


def known_answer_flags() -> tuple[bool, str]:
    # Hand-made loans with a known gap, exit, post-exit row, silent stop, seasoning and servicer change,
    # run through the builder and the source audit in an in-memory database, so both can actually fail
    kc = duckdb.connect()
    kc.execute("CREATE TABLE loans (loan_id VARCHAR, acquisition_quarter VARCHAR, orig_date DATE)")
    kc.execute(
        "CREATE TABLE loan_months (loan_id VARCHAR, acquisition_quarter VARCHAR, reporting_period DATE, "
        "zero_balance_code VARCHAR, exit_reason VARCHAR, servicer_name VARCHAR)"
    )
    kc.execute(
        "INSERT INTO loans VALUES ('A', '2020Q1', '2020-01-15'), ('B', '2020Q1', '2020-01-01'), "
        "('C', '2020Q1', '2020-01-01'), ('D', '2020Q1', '2020-01-01')"
    )
    kc.execute(
        """
        INSERT INTO loan_months VALUES
            ('A', '2020Q1', '2020-02-01', NULL, NULL, 'X'), ('A', '2020Q1', '2020-03-01', NULL, NULL, 'X'),
            ('A', '2020Q1', '2020-05-01', NULL, NULL, 'Y'), ('A', '2020Q1', '2020-06-01', NULL, NULL, 'Y'),
            ('B', '2020Q1', '2020-01-01', NULL, NULL, 'X'), ('B', '2020Q1', '2020-02-01', NULL, NULL, ''),
            ('B', '2020Q1', '2020-03-01', '01', 'prepaid', 'X'), ('B', '2020Q1', '2020-04-01', NULL, NULL, 'X'),
            ('C', '2020Q1', '2020-01-01', NULL, NULL, 'X'), ('C', '2020Q1', '2020-02-01', NULL, NULL, 'X'),
            ('A', '2020Q1', '2020-07-01', NULL, NULL, 'Z')
        """
    )
    cut = date(2020, 6, 1)
    build_loan_history_flags(kc, ["2020Q1"], cut)
    got = kc.execute(
        """
        SELECT loan_id, months_reported, internal_gap_months, rows_after_exit, exit_code,
               exit_month, history_status, seasoning_months, servicer_changes
        FROM loan_history_flags ORDER BY loan_id
        """
    ).fetchall()
    want = [
        ("A", 4, 1, 0, None, None, "active_at_cut", 1, 1),
        ("B", 4, 0, 1, "01", date(2020, 3, 1), "exited", 0, 0),
        ("C", 2, 0, 0, None, None, "stopped_without_exit", 0, 0),
        ("D", 0, 0, 0, None, None, "stopped_without_exit", None, 0),
    ]
    audit = audit_flags_against_source(kc, ["2020Q1"], cut)
    kc.close()
    audit_bad = sum(
        audit[k]
        for k in ("status_mismatches", "gap_mismatches", "post_exit_mismatches",
                  "timeline_mismatches", "servicer_mismatches", "key_mismatches", "wrong_quarter_loans")
    )
    ok = got == want and audit_bad == 0 and audit["indep_gap_months"] == 1
    return ok, f"cases=4, builder_matches={got == want}, audit_mismatches={audit_bad}"


def run_checks(
    con,
    sample: bool,
    pre_scan: dict,
    cutoff_date: date,
    metrics: dict,
    checks: Checks,
) -> None:
    # Validate partition keys, grain, status partition, per-loan fields, and yearly summary independently
    # Emit PASS/WARN/FAIL lines in Checks and fail on any discrepancy while never failing on true gaps
    quarters = pre_scan["quarters"]
    loans_count = pre_scan["loans_total"]
    loans_distinct = loans_count - pre_scan["loans_null_id"] - pre_scan["loans_dups"]
    total = metrics["total_rows"]

    source_audit = audit_flags_against_source(con, quarters, cutoff_date)
    ka_ok, ka_detail = known_answer_flags()
    checks.add("flags_known_answer", ka_ok, ka_detail)

    # Check whole-table partition coverage, non-null keys before date filter, and duplicate reporting keys
    # Fail immediately if any loan_months row has a blank or orphan quarter, null key, or duplicate key
    keys_ok = (
        pre_scan["loans_null_id"] == 0
        and pre_scan["loans_dups"] == 0
        and pre_scan["loans_blank_quarter"] == 0
        and pre_scan["lm_blank_quarter"] == 0
        and pre_scan["lm_orphan_quarter"] == 0
        and pre_scan["lm_null_loan_id"] == 0
        and pre_scan["lm_null_rp"] == 0
        and source_audit["wrong_quarter_loans"] == 0
        and source_audit["within_q_dup_rp"] == 0
    )
    checks.add(
        "source_partition_and_keys",
        keys_ok,
        f"loans_dups={pre_scan['loans_dups']}, lm_blank_q={pre_scan['lm_blank_quarter']}, "
        f"lm_orphan_q={pre_scan['lm_orphan_quarter']}, lm_null_id={pre_scan['lm_null_loan_id']}, "
        f"lm_null_rp={pre_scan['lm_null_rp']}, wrong_quarter_loans={source_audit['wrong_quarter_loans']}, "
        f"within_q_dups={source_audit['within_q_dup_rp']}",
    )

    # Check a: one row per loan matching loans table, expected total, and 1-to-1 loan_id parity
    # Compare loan_history_flags grain against loans and the per-quarter source audit
    row_ok = (
        total > 0
        and metrics["distinct_loans"] == total
        and total == loans_count
        and loans_distinct == loans_count
        and source_audit["expected_loans"] == total
        and source_audit["flag_loans"] == total
        and source_audit["key_mismatches"] == 0
    )
    checks.add(
        "row_count_per_loan",
        row_ok,
        f"rows={total:,}, distinct_loan_id={metrics['distinct_loans']:,}, "
        f"loans={loans_count:,}, key_mismatches={source_audit['key_mismatches']}",
    )

    # Check b: every loan belongs to exactly one of active_at_cut, exited, stopped_without_exit
    # Reconcile partition totals and every loan's lifecycle flags independently against loan_months
    active = metrics["active_at_cut"]
    exited = metrics["exited"]
    stopped = metrics["stopped_without_exit"]
    active_pct = (active * 100.0 / total) if total else 0.0
    exited_pct = (exited * 100.0 / total) if total else 0.0
    stopped_pct = (stopped * 100.0 / total) if total else 0.0
    status_ok = (
        (active + exited + stopped == total)
        and metrics["status_invalid_count"] == 0
        and active == source_audit["indep_active"]
        and exited == source_audit["indep_exited"]
        and stopped == source_audit["indep_stopped"]
        and source_audit["status_mismatches"] == 0
    )
    checks.add(
        "loan_status_partition",
        status_ok,
        f"active_at_cut={active:,} ({active_pct:.2f}%), "
        f"exited={exited:,} ({exited_pct:.2f}%), "
        f"stopped_without_exit={stopped:,} ({stopped_pct:.2f}%), "
        f"invalid={metrics['status_invalid_count']}, "
        f"source_mismatches={source_audit['status_mismatches']}",
    )

    # Check c: count and verify internal gaps and post-exit rows independently against loan_months
    # Fail if loan_history_flags disagrees with loan_months; warn if >0.1% have gaps, never fail for gaps
    gap_loans = metrics["loans_with_gaps"]
    gap_pct = (gap_loans * 100.0 / total) if total else 0.0
    gap_reconciled = (
        gap_loans == source_audit["indep_gap_loans"]
        and metrics["total_gap_months"] == source_audit["indep_gap_months"]
        and source_audit["gap_mismatches"] == 0
    )
    gap_detail = (
        f"loans_with_gaps={gap_loans:,} ({gap_pct:.4f}%), "
        f"total_gap_months={metrics['total_gap_months']:,}, "
        f"source_mismatches={source_audit['gap_mismatches']}"
    )
    if not gap_reconciled:
        checks.add("internal_gaps", False, f"{gap_detail}; mismatch against loan_months")
    elif gap_pct > GAP_WARN_THRESHOLD_PCT:
        checks.warn("internal_gaps", f"{gap_detail}; exceeds {GAP_WARN_THRESHOLD_PCT:.1f}% threshold")
    else:
        checks.add("internal_gaps", True, f"{gap_detail}; within {GAP_WARN_THRESHOLD_PCT:.1f}% threshold")

    after_exit_loans = metrics["loans_with_rows_after_exit"]
    after_exit_pct = (after_exit_loans * 100.0 / total) if total else 0.0
    post_exit_reconciled = (
        after_exit_loans == source_audit["indep_post_exit_loans"]
        and metrics["total_rows_after_exit"] == source_audit["indep_post_exit_rows"]
        and source_audit["post_exit_mismatches"] == 0
    )
    checks.add(
        "rows_after_exit",
        post_exit_reconciled,
        f"loans_with_rows_after_exit={after_exit_loans:,} ({after_exit_pct:.4f}%), "
        f"total_rows_after_exit={metrics['total_rows_after_exit']:,}, "
        f"source_mismatches={source_audit['post_exit_mismatches']}",
    )

    # Check d: independently recompute every yearly statistic and compare row-by-row with monthly_history_summary
    # Verify exact equality for all integer counts and 1e-9 tolerance for shares and seasoning quantiles
    yearly_flags = recompute_yearly_summary(con)
    yearly_source = source_audit["yearly_source"]
    summary_rows = con.execute(
        """
        SELECT
            acquisition_year,
            loans,
            active_at_cut,
            exited,
            stopped_without_exit,
            loans_with_gaps,
            total_gap_months,
            loans_with_rows_after_exit,
            total_rows_after_exit,
            loans_with_servicer_change,
            share_with_gaps,
            share_stopped_without_exit,
            median_seasoning_months,
            p95_seasoning_months,
            share_with_servicer_change
        FROM monthly_history_summary
        ORDER BY acquisition_year
        """
    ).fetchall()

    summary_by_year: dict[int, tuple] = {}
    dup_or_null_years = 0
    for row in summary_rows:
        if row[0] is None:
            dup_or_null_years += 1
            continue
        yr = int(row[0])
        if yr in summary_by_year:
            dup_or_null_years += 1
        summary_by_year[yr] = row

    expected_years = sorted(yearly_source.keys())
    flags_years = sorted(yearly_flags.keys())
    summary_years = sorted(summary_by_year.keys())
    year_set_ok = (
        dup_or_null_years == 0
        and summary_years == expected_years
        and flags_years == expected_years
    )

    count_cols = [
        ("loans", 1),
        ("active_at_cut", 2),
        ("exited", 3),
        ("stopped_without_exit", 4),
        ("loans_with_gaps", 5),
        ("total_gap_months", 6),
        ("loans_with_rows_after_exit", 7),
        ("total_rows_after_exit", 8),
        ("loans_with_servicer_change", 9),
    ]
    float_cols = [
        ("share_with_gaps", 10),
        ("share_stopped_without_exit", 11),
        ("median_seasoning_months", 12),
        ("p95_seasoning_months", 13),
        ("share_with_servicer_change", 14),
    ]

    yearly_mismatches: list[str] = []
    for yr in expected_years:
        s_row = summary_by_year.get(yr)
        f_row = yearly_flags.get(yr)
        src_row = yearly_source.get(yr)
        if s_row is None or f_row is None or src_row is None:
            yearly_mismatches.append(f"{yr}:missing")
            continue
        for col_name, idx in count_cols:
            s_val = int(s_row[idx]) if s_row[idx] is not None else None
            if s_val != f_row[col_name] or s_val != src_row[col_name]:
                yearly_mismatches.append(
                    f"{yr}.{col_name}({s_val}!={f_row[col_name]}/{src_row[col_name]})"
                )
        for col_name, idx in float_cols:
            if not floats_match(s_row[idx], f_row[col_name]):
                yearly_mismatches.append(
                    f"{yr}.{col_name}({s_row[idx]}!={f_row[col_name]})"
                )

    total_summary_loans = sum(int(r[1]) for r in summary_rows if r[1] is not None)
    med_vals = [
        f["median_seasoning_months"]
        for f in yearly_flags.values()
        if f["median_seasoning_months"] is not None
    ]
    med_min = min(med_vals) if med_vals else 0.0
    med_max = max(med_vals) if med_vals else 0.0
    svc_pct = (metrics["loans_with_servicer_change"] * 100.0 / total) if total else 0.0
    summary_ok = (
        year_set_ok
        and len(yearly_mismatches) == 0
        and source_audit["timeline_mismatches"] == 0
        and source_audit["servicer_mismatches"] == 0
        and metrics["loans_with_servicer_change"] == source_audit["indep_svc_change_loans"]
    )
    mismatch_note = (
        f"mismatches={len(yearly_mismatches)}"
        if not yearly_mismatches
        else f"mismatches={len(yearly_mismatches)} [{', '.join(yearly_mismatches[:5])}]"
    )
    checks.add(
        "annual_summary_reconciliation",
        summary_ok,
        f"years={len(summary_rows)}, loans={total_summary_loans:,}, "
        f"median_seasoning_range=[{med_min:.1f}, {med_max:.1f}] mo, "
        f"servicer_change={metrics['loans_with_servicer_change']:,} ({svc_pct:.2f}%), "
        f"{mismatch_note}, "
        f"timeline_mismatches={source_audit['timeline_mismatches']}, "
        f"servicer_mismatches={source_audit['servicer_mismatches']}",
    )

    checks.finish()


def export_csv(con, output_dir: Path) -> Path:
    # Export monthly_history_summary to monthly_history_summary.csv ordered by acquisition_year
    # Format shares cleanly while preserving exact annual counts from the committed table
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "monthly_history_summary.csv"
    cursor = con.execute(
        """
        SELECT
            acquisition_year,
            loans,
            active_at_cut,
            exited,
            stopped_without_exit,
            loans_with_gaps,
            total_gap_months,
            loans_with_rows_after_exit,
            total_rows_after_exit,
            loans_with_servicer_change,
            ROUND(share_with_gaps, 6) AS share_with_gaps,
            ROUND(share_stopped_without_exit, 6) AS share_stopped_without_exit,
            ROUND(median_seasoning_months, 2) AS median_seasoning_months,
            ROUND(p95_seasoning_months, 2) AS p95_seasoning_months,
            ROUND(share_with_servicer_change, 6) AS share_with_servicer_change
        FROM monthly_history_summary
        ORDER BY acquisition_year
        """
    )
    headers = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return csv_path


def export_chart(
    con, sample: bool, cut_month: str, metrics: dict, output_dir: Path
) -> Path:
    # Plot annual entry seasoning and monthly history anomaly shares to seasoning_and_gaps_by_year.png
    # Use a two-panel layout with white background, direct labels, and a finding-driven title
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "seasoning_and_gaps_by_year.png"

    rows = con.execute(
        """
        SELECT
            acquisition_year,
            loans,
            share_with_gaps * 100.0 AS gap_pct,
            share_stopped_without_exit * 100.0 AS stopped_pct,
            median_seasoning_months,
            p95_seasoning_months,
            loans_with_gaps,
            stopped_without_exit
        FROM monthly_history_summary
        ORDER BY acquisition_year
        """
    ).fetchall()

    years = np.array([int(r[0]) for r in rows])
    gap_pcts = np.array([float(r[2]) for r in rows])
    stopped_pcts = np.array([float(r[3]) for r in rows])
    med_seas = np.array([float(r[4]) if r[4] is not None else np.nan for r in rows])
    p95_seas = np.array([float(r[5]) if r[5] is not None else np.nan for r in rows])
    gap_counts = [int(r[6]) for r in rows]

    fig, (ax_seas, ax_anom) = plt.subplots(
        2,
        1,
        figsize=(11.0, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.05], "hspace": 0.22},
    )
    fig.patch.set_facecolor("white")

    # Top panel: median and 95th-percentile entry seasoning in months by acquisition year
    # Shade between median and 95th percentile and annotate peak tail seasoning directly
    ax_seas.set_facecolor("white")
    ax_seas.fill_between(years, med_seas, p95_seas, color="#d6e4f0", alpha=0.65)
    ax_seas.plot(
        years,
        p95_seas,
        color="#5b7d9a",
        linestyle="--",
        linewidth=1.6,
        marker="o",
        markersize=3.5,
    )
    ax_seas.plot(
        years,
        med_seas,
        color="#1b4f72",
        linewidth=2.2,
        marker="o",
        markersize=4.0,
    )
    ax_seas.set_ylabel("Seasoning at entry (months)", fontsize=10, color="#1b4f72")
    ax_seas.grid(axis="y", linestyle=":", alpha=0.45, color="#b0b0b0")
    ax_seas.spines["top"].set_visible(False)
    ax_seas.spines["right"].set_visible(False)

    peak_p95_idx = int(np.nanargmax(p95_seas))
    peak_p95_yr = int(years[peak_p95_idx])
    peak_p95_val = float(p95_seas[peak_p95_idx])
    max_seas_y = max(5.5, peak_p95_val * 1.32)
    ax_seas.set_ylim(0, max_seas_y)

    ax_seas.annotate(
        f"Peak 95th pct: {peak_p95_val:.1f} mo ({peak_p95_yr})",
        xy=(peak_p95_yr, peak_p95_val),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#3b5b76",
    )
    ax_seas.annotate(
        f"95th pct ({years[-1]}: {p95_seas[-1]:.1f} mo)",
        xy=(years[-1], p95_seas[-1]),
        xytext=(6, 2),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.5,
        color="#3b5b76",
    )
    ax_seas.annotate(
        f"Median ({med_seas[-1]:.0f} mo)",
        xy=(years[-1], med_seas[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#1b4f72",
    )

    # Bottom panel: share with internal gaps and share stopped without exit (%) by year
    # Draw bars for gaps, line for silent stops, and dashed 0.1% gap warning threshold
    ax_anom.set_facecolor("white")
    ax_anom.bar(
        years,
        gap_pcts,
        width=0.58,
        color="#c0392b",
        alpha=0.82,
        zorder=3,
    )
    ax_anom.plot(
        years,
        stopped_pcts,
        color="#7d3c98",
        linewidth=1.9,
        marker="s",
        markersize=3.8,
        zorder=4,
    )
    ax_anom.axhline(
        GAP_WARN_THRESHOLD_PCT,
        color="#7f8c8d",
        linestyle="--",
        linewidth=1.1,
        zorder=2,
    )
    ax_anom.set_ylabel("Share of loans (%)", fontsize=10, color="#1a1a1a")
    ax_anom.set_xlabel("Acquisition year", fontsize=10, color="#1a1a1a")
    ax_anom.grid(axis="y", linestyle=":", alpha=0.45, color="#b0b0b0")
    ax_anom.spines["top"].set_visible(False)
    ax_anom.spines["right"].set_visible(False)

    peak_anom = max(float(np.max(gap_pcts)), float(np.max(stopped_pcts)))
    anom_ylim = max(0.22, peak_anom * 1.32)
    ax_anom.set_ylim(0, anom_ylim)
    ax_anom.set_xlim(int(years[0]) - 0.8, int(years[-1]) + 3.8)
    ax_anom.set_xticks(years[::2])

    ax_anom.text(
        years[-1] + 0.5,
        GAP_WARN_THRESHOLD_PCT + anom_ylim * 0.02,
        f"Gap WARN ({GAP_WARN_THRESHOLD_PCT:.1f}%)",
        fontsize=8.2,
        color="#555555",
        ha="left",
        va="bottom",
    )

    # Label every non-zero gap year directly when sparse, or only the peak when many years have gaps
    # Stagger adjacent labels horizontally and vertically so bars and text never collide
    nonzero_gap_idx = [idx for idx, val in enumerate(gap_pcts) if val > 0]
    if 0 < len(nonzero_gap_idx) <= 6:
        for pos, idx in enumerate(nonzero_gap_idx):
            prev_adjacent = pos > 0 and nonzero_gap_idx[pos - 1] == idx - 1
            next_adjacent = pos + 1 < len(nonzero_gap_idx) and nonzero_gap_idx[pos + 1] == idx + 1
            if prev_adjacent:
                x_off, ha_align = 4, "left"
            elif next_adjacent:
                x_off, ha_align = -4, "right"
            else:
                x_off, ha_align = 0, "center"
            ax_anom.annotate(
                f"{gap_pcts[idx]:.2f}%\n(n={gap_counts[idx]})",
                xy=(years[idx], gap_pcts[idx]),
                xytext=(x_off, 5),
                textcoords="offset points",
                ha=ha_align,
                va="bottom",
                fontsize=7.6,
                color="#922b21",
                fontweight="bold",
            )
    elif nonzero_gap_idx:
        peak_gap_idx = int(np.argmax(gap_pcts))
        ax_anom.annotate(
            f"Peak gaps: {gap_pcts[peak_gap_idx]:.2f}% ({years[peak_gap_idx]})",
            xy=(years[peak_gap_idx], gap_pcts[peak_gap_idx]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#922b21",
            fontweight="bold",
        )

    if float(np.max(stopped_pcts)) > 0:
        peak_stop_idx = int(np.argmax(stopped_pcts))
        ax_anom.annotate(
            f"Peak stopped: {stopped_pcts[peak_stop_idx]:.2f}% ({years[peak_stop_idx]})",
            xy=(years[peak_stop_idx], stopped_pcts[peak_stop_idx]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#6c3483",
            fontweight="bold",
        )
    else:
        ax_anom.text(
            years[-1],
            anom_ylim * 0.04,
            "Stopped without exit: 0.00% across all years",
            fontsize=8.4,
            color="#6c3483",
            fontweight="bold",
            ha="right",
            va="bottom",
        )

    ax_anom.text(
        years[-1] + 0.5,
        anom_ylim * 0.88,
        "Bars: internal gaps (%)",
        fontsize=8.5,
        color="#c0392b",
        fontweight="bold",
        ha="left",
    )
    ax_anom.text(
        years[-1] + 0.5,
        anom_ylim * 0.76,
        "Line: stopped w/o exit (%)",
        fontsize=8.5,
        color="#7d3c98",
        fontweight="bold",
        ha="left",
    )

    total = metrics["total_rows"]
    overall_gap_pct = (metrics["loans_with_gaps"] * 100.0 / total) if total else 0.0
    overall_stop_pct = (metrics["stopped_without_exit"] * 100.0 / total) if total else 0.0
    overall_med_seas = metrics["median_seasoning_months"]
    mode_label = "sample" if sample else "full"

    fig.suptitle(
        f"Entry seasoning has median {overall_med_seas:.0f} mo (95th pct peaks at {peak_p95_val:.0f} mo in {peak_p95_yr}); "
        f"{overall_gap_pct:.3f}% have gaps and {overall_stop_pct:.2f}% stop silently",
        fontsize=10.6,
        fontweight="bold",
        x=0.07,
        y=0.965,
        ha="left",
        color="#1a1a1a",
    )
    fig.text(
        0.07,
        0.928,
        f"Months from orig_date to first reporting month and lifecycle flags by acquisition year through {cut_month} ({mode_label} database)",
        fontsize=9.0,
        ha="left",
        color="#555555",
    )

    fig.subplots_adjust(left=0.07, right=0.87, top=0.88, bottom=0.09)
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    return png_path


def main() -> None:
    # Build loan_history_flags and monthly_history_summary, validate checks, and export outputs
    # Execute database writes and checks inside one transaction before generating CSV and PNG files
    args = parse_args()
    config = settings()
    cutoff_date = data_cut_date(config)
    cut_month = config["data"]["data_cut_month"]
    checks = Checks()

    stage_dir = Path(__file__).resolve().parents[1]
    mode_folder = "sample" if args.sample else "full"
    output_dir = stage_dir / "outputs" / mode_folder

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            pre_scan = validate_whole_tables(con)
            quarters = pre_scan["quarters"]
            build_loan_history_flags(con, quarters, cutoff_date)
            build_monthly_history_summary(con)
            metrics = fetch_summary_metrics(con)
            print_summary(args.sample, len(quarters), metrics)
            run_checks(con, args.sample, pre_scan, cutoff_date, metrics, checks)
            record_run(con, "1.07", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted tables whenever a check fails or an error occurs
            # Keep the database clean so partial results never persist
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)

        csv_path = export_csv(con, output_dir)
        png_path = export_chart(con, args.sample, cut_month, metrics, output_dir)
        print(f"Wrote {csv_path.relative_to(REPO_ROOT)}")
        print(f"Wrote {png_path.relative_to(REPO_ROOT)}")
    finally:
        # Close the DuckDB connection cleanly so file locks are always released
        # Run close inside finally regardless of success or failure
        con.close()


if __name__ == "__main__":
    main()
