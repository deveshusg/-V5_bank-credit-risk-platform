import argparse
import csv
from datetime import date
from pathlib import Path
import shutil
import sys

# Add the repository root to the import path when running this script directly
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import (Checks, connect, new_parquet_folder, record_run,
                                         remove_other_parquet_folders, settings)

EXPECTED_FULL_CUT_2025_12_ROWS = 3_314_483_004
EXPECTED_SAMPLE_CUT_2025_12_ROWS = 994_063
EXPECTED_FULL_LOANS = 57_597_528
EXPECTED_SAMPLE_LOANS = 17_275
DEFAULT_CLEAN_PARQUET_FOLDER = "data/clean/loan_months_clean"

WORKOUT_DATE_COLUMNS = (
    "last_paid_date",
    "foreclosure_date",
    "disposition_date",
)
WORKOUT_AMOUNT_COLUMNS = (
    "upb_at_removal",
    "foreclosure_costs",
    "preservation_repair_costs",
    "asset_recovery_costs",
    "misc_holding_expenses",
    "holding_taxes",
    "net_sales_proceeds",
    "credit_enhancement_proceeds",
    "repurchase_make_whole_proceeds",
    "other_foreclosure_proceeds",
    "mod_non_interest_upb",
    "principal_forgiveness",
    "foreclosure_writeoff",
)
WORKOUT_VALUE_COLUMNS = WORKOUT_DATE_COLUMNS + WORKOUT_AMOUNT_COLUMNS


def parse_args() -> argparse.Namespace:
    # Parse command line flags to choose sample or full database execution
    # Configure an ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Build narrow clean loan, monthly, and workout cash-flow tables."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def data_cut_date(config: dict) -> date:
    # Convert settings data_cut_month YYYY-MM into the first-of-month calendar date
    # Split year and month components and construct a date on day 1
    year_str, month_str = config["data"]["data_cut_month"].split("-")
    return date(int(year_str), int(month_str), 1)


def parse_eras(config: dict) -> list[tuple[str, int, int]]:
    # Extract ordered (era_name, start_year, end_year) bounds from settings [eras]
    # Filter list entries with two integers and sort chronologically by start year
    eras = [
        (name, int(bounds[0]), int(bounds[1]))
        for name, bounds in config["eras"].items()
        if isinstance(bounds, list) and len(bounds) == 2
    ]
    eras.sort(key=lambda item: item[1])
    return eras


def drop_object_if_exists(con, object_name: str) -> None:
    # Drop an existing table or view safely regardless of its current catalog type
    # Inspect information_schema.tables first because DuckDB DROP VIEW fails on tables
    row = con.execute(
        "SELECT table_type FROM information_schema.tables "
        "WHERE table_catalog = current_database() "
        "AND table_schema = 'main' AND table_name = ?",
        [object_name],
    ).fetchone()
    if row is None:
        return
    if row[0] == "VIEW":
        con.execute(f'DROP VIEW "{object_name}"')
    else:
        con.execute(f'DROP TABLE "{object_name}"')


def build_loans_clean(con, eras: list[tuple[str, int, int]]) -> None:
    # Build loans_clean with plain-word labels beside codes, calendar columns, and era
    # Map coded origination attributes via SQL CASE and assign pre-2000 starts to the earliest era
    # Build the SQL CASE expression mapping origination year into settings eras
    # Group pre-2000 seasoned starts into the earliest configured era
    era_clauses = []
    for idx, (era_name, start_year, end_year) in enumerate(eras):
        if idx == 0:
            era_clauses.append(
                f"WHEN EXTRACT(YEAR FROM orig_date) <= {end_year} THEN '{era_name}'"
            )
        else:
            era_clauses.append(
                f"WHEN EXTRACT(YEAR FROM orig_date) BETWEEN {start_year} AND {end_year} THEN '{era_name}'"
            )
    era_sql = "CASE " + " ".join(era_clauses) + " ELSE NULL END"

    # Replace any prior loans_clean object and populate typed columns with labels
    # Place each plain-word label beside its source code and compute calendar attributes
    drop_object_if_exists(con, "loans_clean")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE loans_clean AS
        SELECT
            loan_id,
            acquisition_quarter,
            channel,
            CASE NULLIF(TRIM(channel), '')
                WHEN 'R' THEN 'retail'
                WHEN 'C' THEN 'correspondent'
                WHEN 'B' THEN 'broker'
                ELSE 'unknown'
            END AS channel_label,
            seller_name,
            note_rate,
            orig_upb,
            loan_term,
            orig_date,
            CAST(DATE_TRUNC('month', orig_date) AS DATE) AS origination_month,
            CAST(EXTRACT(YEAR FROM orig_date) AS INTEGER) AS origination_year,
            {era_sql} AS era,
            first_payment_date,
            CAST(DATE_TRUNC('month', first_payment_date) AS DATE) AS first_payment_month,
            orig_ltv,
            orig_cltv,
            num_borrowers,
            dti,
            credit_score,
            co_borrower_credit_score,
            first_time_buyer,
            loan_purpose,
            CASE NULLIF(TRIM(loan_purpose), '')
                WHEN 'P' THEN 'purchase'
                WHEN 'R' THEN 'rate-term refinance'
                WHEN 'C' THEN 'cash-out refinance'
                WHEN 'U' THEN 'refinance (unspecified)'
                ELSE 'unknown'
            END AS loan_purpose_label,
            property_type,
            CASE NULLIF(TRIM(property_type), '')
                WHEN 'SF' THEN 'single-family'
                WHEN 'PU' THEN 'planned unit development'
                WHEN 'CO' THEN 'condominium'
                WHEN 'MH' THEN 'manufactured home'
                WHEN 'CP' THEN 'co-operative'
                ELSE 'unknown'
            END AS property_type_label,
            num_units,
            occupancy,
            CASE NULLIF(TRIM(occupancy), '')
                WHEN 'P' THEN 'principal residence'
                WHEN 'S' THEN 'second home'
                WHEN 'I' THEN 'investor'
                ELSE 'unknown'
            END AS occupancy_label,
            property_state,
            msa,
            zip3,
            mi_pct,
            amortization_type,
            prepay_penalty,
            interest_only,
            io_first_pi_date,
            mi_type,
            special_eligibility_program,
            relocation_mortgage,
            property_valuation_method,
            high_balance_loan,
            hltv_refi_option,
            orig_classic_fico
        FROM loans
        """
    )


def create_loan_months_clean_table(con) -> None:
    # Create the narrow typed loan_months_clean table in the sample database
    # Drop any conflicting view or table first and define explicit column types
    drop_object_if_exists(con, "loan_months_clean")
    con.execute(
        """
        CREATE OR REPLACE TABLE loan_months_clean (
            loan_id VARCHAR,
            acquisition_quarter VARCHAR,
            reporting_period DATE,
            loan_age INTEGER,
            current_upb DECIMAL(12, 2),
            upb_estimated BOOLEAN,
            current_rate DECIMAL(6, 3),
            months_to_maturity INTEGER,
            months_behind INTEGER,
            months_behind_unknown BOOLEAN,
            modified BOOLEAN,
            forbearance_plan VARCHAR,
            payment_deferral VARCHAR,
            total_deferral_amount DECIMAL(12, 2),
            exit_code VARCHAR,
            exit_reason VARCHAR,
            is_exit_month BOOLEAN
        )
        """
    )


def create_workout_cash_flows_table(con) -> None:
    # Create the empty workout_cash_flows table holding one row per exited loan
    # Define explicit column types before inserting aggregated rows one quarter at a time
    drop_object_if_exists(con, "workout_cash_flows")
    con.execute(
        """
        CREATE OR REPLACE TABLE workout_cash_flows (
            loan_id VARCHAR,
            acquisition_quarter VARCHAR,
            exit_code VARCHAR,
            exit_reason VARCHAR,
            exit_month DATE,
            last_paid_date DATE,
            foreclosure_date DATE,
            disposition_date DATE,
            upb_at_removal DECIMAL(12, 2),
            foreclosure_costs DECIMAL(12, 2),
            preservation_repair_costs DECIMAL(12, 2),
            asset_recovery_costs DECIMAL(12, 2),
            misc_holding_expenses DECIMAL(12, 2),
            holding_taxes DECIMAL(12, 2),
            net_sales_proceeds DECIMAL(12, 2),
            credit_enhancement_proceeds DECIMAL(12, 2),
            repurchase_make_whole_proceeds DECIMAL(12, 2),
            other_foreclosure_proceeds DECIMAL(12, 2),
            mod_non_interest_upb DECIMAL(12, 2),
            principal_forgiveness DECIMAL(12, 2),
            foreclosure_writeoff DECIMAL(12, 2)
        )
        """
    )


def quarter_clean_months_select_sql() -> str:
    # Build the SQL query transforming one acquisition quarter of loan_months up to the cutoff
    # Estimate masked early balances, carry modification flags forward, and label assistance plans
    return """
        WITH q_loans AS (
            SELECT
                loan_id,
                orig_upb,
                note_rate,
                loan_term
            FROM loans
            WHERE acquisition_quarter = ?
        ),
        windowed AS (
            SELECT
                m.loan_id,
                m.acquisition_quarter,
                m.reporting_period,
                m.loan_age,
                m.current_upb AS raw_current_upb,
                m.current_rate,
                m.months_to_maturity,
                m.delinquency_months,
                m.is_dpd_unknown,
                m.borrower_assistance_plan,
                m.alt_delinquency_resolution,
                m.total_deferral_amount,
                NULLIF(TRIM(m.zero_balance_code), '') AS exit_code,
                NULLIF(TRIM(m.exit_reason), '') AS exit_reason,
                l.orig_upb,
                -- A few loans have a blank note rate; their monthly current rate is used for the balance estimate
                COALESCE(l.note_rate, m.current_rate) AS note_rate,
                l.loan_term,
                MAX(CASE WHEN m.current_upb > 0 THEN m.reporting_period END) OVER (
                    PARTITION BY m.loan_id
                ) AS max_pos_rp,
                MIN(
                    CASE
                        WHEN NULLIF(TRIM(m.zero_balance_code), '') IS NOT NULL
                        THEN m.reporting_period
                    END
                ) OVER (PARTITION BY m.loan_id) AS first_exit_rp,
                LAST_VALUE(NULLIF(TRIM(m.modification_flag), '') IGNORE NULLS) OVER (
                    PARTITION BY m.loan_id
                    ORDER BY m.reporting_period
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS carried_mod_flag
            FROM loan_months m
            LEFT JOIN q_loans l ON m.loan_id = l.loan_id
            WHERE m.acquisition_quarter = ?
              AND DATE_TRUNC('month', m.reporting_period) <= ?
        )
        SELECT
            loan_id,
            acquisition_quarter,
            reporting_period,
            loan_age,
            CASE
                WHEN COALESCE(raw_current_upb, 0) = 0
                 AND exit_code IS NULL
                 AND max_pos_rp IS NOT NULL
                 AND reporting_period < max_pos_rp
                THEN CASE
                    WHEN loan_age <= 0 THEN orig_upb
                    WHEN loan_age >= loan_term THEN CAST(0.00 AS DECIMAL(12, 2))
                    WHEN note_rate = 0 THEN CAST(
                        ROUND(
                            CAST(orig_upb AS DOUBLE)
                            * (1.0 - CAST(loan_age AS DOUBLE) / CAST(loan_term AS DOUBLE)),
                            2
                        ) AS DECIMAL(12, 2)
                    )
                    ELSE CAST(
                        ROUND(
                            CAST(orig_upb AS DOUBLE)
                            * (
                                POW(1.0 + CAST(note_rate AS DOUBLE) / 1200.0, loan_term)
                                - POW(1.0 + CAST(note_rate AS DOUBLE) / 1200.0, loan_age)
                            )
                            / (
                                POW(1.0 + CAST(note_rate AS DOUBLE) / 1200.0, loan_term)
                                - 1.0
                            ),
                            2
                        ) AS DECIMAL(12, 2)
                    )
                END
                ELSE raw_current_upb
            END AS current_upb,
            CASE
                WHEN COALESCE(raw_current_upb, 0) = 0
                 AND exit_code IS NULL
                 AND max_pos_rp IS NOT NULL
                 AND reporting_period < max_pos_rp
                THEN TRUE
                ELSE FALSE
            END AS upb_estimated,
            current_rate,
            months_to_maturity,
            CASE
                WHEN COALESCE(is_dpd_unknown, delinquency_months IS NULL) THEN NULL
                ELSE delinquency_months
            END AS months_behind,
            COALESCE(is_dpd_unknown, delinquency_months IS NULL) AS months_behind_unknown,
            COALESCE(carried_mod_flag, 'N') = 'Y' AS modified,
            CASE NULLIF(TRIM(borrower_assistance_plan), '')
                WHEN 'F' THEN 'forbearance'
                WHEN 'T' THEN 'trial'
                WHEN 'R' THEN 'repayment plan'
                ELSE 'none'
            END AS forbearance_plan,
            CASE NULLIF(TRIM(alt_delinquency_resolution), '')
                WHEN 'C' THEN 'COVID payment deferral'
                WHEN 'P' THEN 'payment deferral'
                WHEN 'D' THEN 'disaster deferral'
                ELSE 'none'
            END AS payment_deferral,
            total_deferral_amount,
            exit_code,
            exit_reason,
            (exit_code IS NOT NULL AND reporting_period = first_exit_rp) AS is_exit_month
        FROM windowed
        ORDER BY loan_id, reporting_period
    """


def insert_quarter_workout_cash_flows(con, quarter: str, cutoff_date: date) -> None:
    # Aggregate last non-blank workout and loss fields per exited loan for one quarter
    # Filter loan_months up to the cutoff date and require at least one non-blank exit code
    value_exprs = ",\n            ".join(
        f"ARG_MAX({col}, reporting_period) FILTER (WHERE {col} IS NOT NULL) AS {col}"
        for col in WORKOUT_VALUE_COLUMNS
    )
    con.execute(
        f"""
        INSERT INTO workout_cash_flows
        SELECT
            loan_id,
            acquisition_quarter,
            ARG_MAX(NULLIF(TRIM(zero_balance_code), ''), reporting_period) FILTER (
                WHERE NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
            ) AS exit_code,
            ARG_MAX(NULLIF(TRIM(exit_reason), ''), reporting_period) FILTER (
                WHERE NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
            ) AS exit_reason,
            MIN(reporting_period) FILTER (
                WHERE NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
            ) AS exit_month,
            {value_exprs}
        FROM loan_months
        WHERE acquisition_quarter = ?
          AND DATE_TRUNC('month', reporting_period) <= ?
        GROUP BY loan_id, acquisition_quarter
        HAVING COUNT(*) FILTER (
            WHERE NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
        ) > 0
        """,
        [quarter, cutoff_date],
    )


def validate_source_tables(con) -> dict:
    # Verify key integrity and quarter coverage across whole loans and loan_months before filtering
    # Check non-null identifiers, unique loan IDs in loans, and matching quarters in loan_months
    loans_row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (WHERE loan_id IS NULL),
            COUNT(*) FILTER (WHERE NULLIF(TRIM(acquisition_quarter), '') IS NULL)
        FROM loans
        """
    ).fetchone()
    lm_row = con.execute(
        """
        WITH loan_quarters AS (
            SELECT DISTINCT acquisition_quarter
            FROM loans
            WHERE NULLIF(TRIM(acquisition_quarter), '') IS NOT NULL
        )
        SELECT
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
        "loans_rows": int(loans_row[0]),
        "loans_distinct_ids": int(loans_row[1]),
        "loans_null_id": int(loans_row[2]),
        "loans_blank_quarter": int(loans_row[3]),
        "lm_blank_quarter": int(lm_row[0]),
        "lm_orphan_quarter": int(lm_row[1]),
        "lm_null_loan_id": int(lm_row[2]),
        "lm_null_rp": int(lm_row[3]),
    }


def validate_quarter_workout_cash_flows(con, quarter: str, cutoff_date: date) -> tuple[int, int]:
    # Independently recompute every workout cash-flow field for one quarter and compare row by row
    # Use struct MAX and MIN instead of ARG_MAX, then compare all fields with IS DISTINCT FROM
    recomputed_cols = ",\n                ".join(
        f"MAX(CASE WHEN {col} IS NOT NULL THEN {{'rp': reporting_period, 'val': {col}}} END).val AS {col}"
        for col in WORKOUT_VALUE_COLUMNS
    )
    all_checked_cols = ("acquisition_quarter", "exit_code", "exit_reason", "exit_month") + WORKOUT_VALUE_COLUMNS
    field_diff_expr = " OR ".join(f"w.{col} IS DISTINCT FROM e.{col}" for col in all_checked_cols)
    row_mismatches, field_mismatches = con.execute(
        f"""
        WITH expected AS (
            SELECT
                loan_id,
                acquisition_quarter,
                MAX(
                    CASE
                        WHEN NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
                        THEN {{'rp': reporting_period, 'val': NULLIF(TRIM(zero_balance_code), '')}}
                    END
                ).val AS exit_code,
                MAX(
                    CASE
                        WHEN NULLIF(TRIM(exit_reason), '') IS NOT NULL
                        THEN {{'rp': reporting_period, 'val': NULLIF(TRIM(exit_reason), '')}}
                    END
                ).val AS exit_reason,
                MIN(
                    CASE
                        WHEN NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
                        THEN reporting_period
                    END
                ) AS exit_month,
                {recomputed_cols}
            FROM loan_months
            WHERE acquisition_quarter = ?
              AND DATE_TRUNC('month', reporting_period) <= ?
            GROUP BY loan_id, acquisition_quarter
            HAVING MAX(
                CASE
                    WHEN NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
                    THEN 1
                    ELSE 0
                END
            ) = 1
        ),
        wcf_q AS (
            SELECT *
            FROM workout_cash_flows
            WHERE acquisition_quarter = ?
        )
        SELECT
            COUNT(*) FILTER (WHERE w.loan_id IS NULL OR e.loan_id IS NULL),
            COUNT(*) FILTER (
                WHERE w.loan_id IS NOT NULL
                  AND e.loan_id IS NOT NULL
                  AND ({field_diff_expr})
            )
        FROM wcf_q w
        FULL OUTER JOIN expected e
          ON w.loan_id = e.loan_id
        """,
        [quarter, cutoff_date, quarter],
    ).fetchone()
    return int(row_mismatches), int(field_mismatches)


def validate_quarter_clean_output(
    con,
    quarter: str,
    cutoff_date: date,
    sample: bool,
    parquet_path: Path | None,
) -> dict:
    # Verify row counts, independent UPB estimates, exit flags, coding rules, and workout cash flows
    # Query either the sample tables or the quarter Parquet file against source loan_months and loans
    dup_keys, orphan_loans = con.execute(
        """
        WITH q_dup AS (
            SELECT COUNT(*) AS cnt
            FROM (
                SELECT 1
                FROM loan_months
                WHERE acquisition_quarter = ?
                GROUP BY loan_id, reporting_period
                HAVING COUNT(*) > 1
            )
        ),
        q_orphan AS (
            SELECT COUNT(*) AS cnt
            FROM loan_months m
            LEFT JOIN loans l
              ON m.loan_id = l.loan_id
             AND l.acquisition_quarter = ?
            WHERE m.acquisition_quarter = ?
              AND l.loan_id IS NULL
        )
        SELECT q_dup.cnt, q_orphan.cnt
        FROM q_dup, q_orphan
        """,
        [quarter, quarter, quarter],
    ).fetchone()

    src_rows, src_exited_loans = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT loan_id) FILTER (
                WHERE NULLIF(TRIM(zero_balance_code), '') IS NOT NULL
            )
        FROM loan_months
        WHERE acquisition_quarter = ?
          AND DATE_TRUNC('month', reporting_period) <= ?
        """,
        [quarter, cutoff_date],
    ).fetchone()

    if sample:
        clean_source = "loan_months_clean"
        clean_filter = "acquisition_quarter = ?"
        clean_params = [quarter]
    else:
        clean_source = f"read_parquet('{parquet_path.as_posix()}')"
        clean_filter = "TRUE"
        clean_params = []

    (
        clean_rows,
        est_rows,
        exit_month_rows,
        exit_month_loans,
        exit_code_loans,
        bad_months_behind,
        missing_exit_reason,
        unexpected_exit_reason,
    ) = con.execute(
        f"""
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE upb_estimated),
            COUNT(*) FILTER (WHERE is_exit_month),
            COUNT(DISTINCT loan_id) FILTER (WHERE is_exit_month),
            COUNT(DISTINCT loan_id) FILTER (WHERE exit_code IS NOT NULL),
            COUNT(*) FILTER (
                WHERE months_behind_unknown IS NULL
                   OR (months_behind_unknown AND months_behind IS NOT NULL)
                   OR (
                       NOT months_behind_unknown
                       AND (months_behind IS NULL OR months_behind < 0 OR months_behind > 99)
                   )
            ),
            COUNT(*) FILTER (
                WHERE exit_code IS NOT NULL
                  AND (exit_reason IS NULL OR TRIM(exit_reason) = '')
            ),
            COUNT(*) FILTER (
                WHERE exit_code IS NULL AND exit_reason IS NOT NULL
            )
        FROM {clean_source}
        WHERE {clean_filter}
        """,
        clean_params,
    ).fetchone()

    # Recompute estimation eligibility and amortised UPB independently for every row in the quarter
    # Use forward window sums and an annuity-ratio formula, comparing both flags and amounts within $0.01
    # Large quarters are checked in groups of loans (by a hash of loan_id) so the window and join fit in memory
    # Every loan sits in exactly one group, so the summed counts equal a single whole-quarter check
    buckets = 1 if sample else max(1, -(-int(src_rows) // 15_000_000))
    totals = [0, 0, 0, 0, 0]
    for bucket in range(buckets):
        part = con.execute(
            f"""
            WITH src_window AS (
                SELECT
                    m.loan_id,
                    m.reporting_period,
                    m.loan_age,
                    m.current_upb AS raw_upb,
                    NULLIF(TRIM(m.zero_balance_code), '') AS exit_code,
                    l.orig_upb,
                    COALESCE(l.note_rate, m.current_rate) AS note_rate,
                    l.loan_term,
                    COALESCE(
                        SUM(CASE WHEN m.current_upb > 0 THEN 1 ELSE 0 END) OVER (
                            PARTITION BY m.loan_id
                            ORDER BY m.reporting_period
                            ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING
                        ),
                        0
                    ) > 0 AS has_later_positive
                FROM loan_months m
                LEFT JOIN loans l
                  ON m.loan_id = l.loan_id
                 AND l.acquisition_quarter = ?
                WHERE m.acquisition_quarter = ?
                  AND DATE_TRUNC('month', m.reporting_period) <= ?
                  AND HASH(m.loan_id) % {buckets} = {bucket}
            ),
            expected AS (
                SELECT
                    loan_id,
                    reporting_period,
                    raw_upb,
                    orig_upb,
                    (
                        COALESCE(raw_upb, 0) = 0
                        AND exit_code IS NULL
                        AND has_later_positive
                    ) AS expected_est,
                    CASE
                        WHEN loan_age <= 0 THEN CAST(orig_upb AS DOUBLE)
                        WHEN loan_age >= loan_term THEN 0.0
                        WHEN note_rate = 0 THEN
                            CAST(orig_upb AS DOUBLE)
                            * CAST(loan_term - loan_age AS DOUBLE)
                            / CAST(loan_term AS DOUBLE)
                        ELSE
                            CAST(orig_upb AS DOUBLE)
                            * (
                                1.0
                                - EXP(
                                    -CAST(loan_term - loan_age AS DOUBLE)
                                    * LN(1.0 + CAST(note_rate AS DOUBLE) / 1200.0)
                                )
                            )
                            / (
                                1.0
                                - EXP(
                                    -CAST(loan_term AS DOUBLE)
                                    * LN(1.0 + CAST(note_rate AS DOUBLE) / 1200.0)
                                )
                            )
                    END AS expected_upb
                FROM src_window
            ),
            clean_q AS (
                SELECT
                    loan_id,
                    reporting_period,
                    current_upb,
                    upb_estimated
                FROM {clean_source}
                WHERE {clean_filter} AND HASH(loan_id) % {buckets} = {bucket}
            )
            SELECT
                COUNT(*) FILTER (WHERE c.loan_id IS NULL OR e.loan_id IS NULL),
                COUNT(*) FILTER (
                    WHERE c.loan_id IS NOT NULL
                      AND e.loan_id IS NOT NULL
                      AND c.upb_estimated IS DISTINCT FROM e.expected_est
                ),
                COUNT(*) FILTER (
                    WHERE c.loan_id IS NOT NULL
                      AND e.loan_id IS NOT NULL
                      AND e.expected_est
                      AND (
                          c.current_upb IS NULL
                          OR e.expected_upb IS NULL
                          OR ABS(CAST(c.current_upb AS DOUBLE) - e.expected_upb) > 0.01
                      )
                ),
                COUNT(*) FILTER (
                    WHERE c.loan_id IS NOT NULL
                      AND e.loan_id IS NOT NULL
                      AND NOT e.expected_est
                      AND c.current_upb IS DISTINCT FROM e.raw_upb
                ),
                COUNT(*) FILTER (
                    WHERE c.loan_id IS NOT NULL
                      AND e.loan_id IS NOT NULL
                      AND (e.expected_est OR c.upb_estimated)
                      AND (
                          c.current_upb IS NULL
                          OR e.orig_upb IS NULL
                          OR c.current_upb < 0
                          OR c.current_upb > e.orig_upb
                      )
                )
            FROM clean_q c
            FULL OUTER JOIN expected e
              ON c.loan_id = e.loan_id
             AND c.reporting_period = e.reporting_period
            """,
            [quarter, quarter, cutoff_date] + clean_params,
        ).fetchone()
        totals = [t + int(v or 0) for t, v in zip(totals, part)]
    (
        est_row_mismatches,
        est_flag_mismatches,
        est_amount_mismatches,
        non_est_amount_mismatches,
        est_out_of_bounds,
    ) = totals

    wcf_row_mismatches, wcf_field_mismatches = validate_quarter_workout_cash_flows(
        con, quarter, cutoff_date
    )
    # Each flagged exit row must sit on the loan's first source exit month (wcf exit_month, checked above)
    exit_month_mismatches = con.execute(
        f"""
        WITH flagged AS (
            SELECT loan_id, reporting_period FROM {clean_source} WHERE {clean_filter} AND is_exit_month
        ),
        first_exit AS (
            SELECT loan_id, exit_month FROM workout_cash_flows WHERE acquisition_quarter = ?
        )
        SELECT COUNT(*)
        FROM flagged f
        FULL OUTER JOIN first_exit x
          ON f.loan_id = x.loan_id AND f.reporting_period = x.exit_month
        WHERE f.loan_id IS NULL OR x.loan_id IS NULL
        """,
        clean_params + [quarter],
    ).fetchone()[0]

    return {
        "quarter": quarter,
        "year": int(quarter[:4]),
        "dup_keys": int(dup_keys),
        "orphan_loans": int(orphan_loans),
        "src_rows": int(src_rows),
        "src_exited_loans": int(src_exited_loans),
        "clean_rows": int(clean_rows),
        "est_rows": int(est_rows),
        "exit_month_rows": int(exit_month_rows),
        "exit_month_loans": int(exit_month_loans),
        "exit_code_loans": int(exit_code_loans),
        "bad_months_behind": int(bad_months_behind),
        "missing_exit_reason": int(missing_exit_reason),
        "unexpected_exit_reason": int(unexpected_exit_reason),
        "est_row_mismatches": int(est_row_mismatches),
        "est_flag_mismatches": int(est_flag_mismatches),
        "est_amount_mismatches": int(est_amount_mismatches),
        "non_est_amount_mismatches": int(non_est_amount_mismatches),
        "est_out_of_bounds": int(est_out_of_bounds),
        "wcf_row_mismatches": int(wcf_row_mismatches),
        "wcf_field_mismatches": int(wcf_field_mismatches),
        "exit_month_mismatches": int(exit_month_mismatches),
    }


def process_quarters(
    con,
    quarters: list[str],
    cutoff_date: date,
    sample: bool,
    tmp_dir: Path | None,
) -> dict:
    # Build loan_months_clean and workout_cash_flows one acquisition quarter at a time
    # Validate each quarter immediately and accumulate per-quarter and per-year statistics
    if sample:
        create_loan_months_clean_table(con)
    create_workout_cash_flows_table(con)

    select_sql = quarter_clean_months_select_sql()
    quarter_stats: list[dict] = []
    by_year: dict[int, dict[str, int]] = {}
    totals = {
        "dup_keys": 0,
        "orphan_loans": 0,
        "src_rows": 0,
        "clean_rows": 0,
        "mismatched_quarters": 0,
        "est_rows": 0,
        "est_row_mismatches": 0,
        "est_flag_mismatches": 0,
        "est_amount_mismatches": 0,
        "non_est_amount_mismatches": 0,
        "est_out_of_bounds": 0,
        "src_exited_loans": 0,
        "exit_month_rows": 0,
        "exit_month_loans": 0,
        "exit_code_loans": 0,
        "wcf_row_mismatches": 0,
        "wcf_field_mismatches": 0,
        "exit_month_mismatches": 0,
        "bad_months_behind": 0,
        "missing_exit_reason": 0,
        "unexpected_exit_reason": 0,
    }

    for quarter in quarters:
        parquet_path = None
        if sample:
            con.execute(
                f"INSERT INTO loan_months_clean {select_sql}",
                [quarter, quarter, cutoff_date],
            )
        else:
            parquet_path = tmp_dir / f"{quarter}.parquet"
            con.execute(
                f"COPY ({select_sql}) TO '{parquet_path.as_posix()}' (FORMAT PARQUET)",
                [quarter, quarter, cutoff_date],
            )

        insert_quarter_workout_cash_flows(con, quarter, cutoff_date)
        q_stat = validate_quarter_clean_output(
            con,
            quarter=quarter,
            cutoff_date=cutoff_date,
            sample=sample,
            parquet_path=parquet_path,
        )
        quarter_stats.append(q_stat)

        if q_stat["clean_rows"] != q_stat["src_rows"]:
            totals["mismatched_quarters"] += 1
        for key in (
            "dup_keys",
            "orphan_loans",
            "src_rows",
            "clean_rows",
            "est_rows",
            "est_row_mismatches",
            "est_flag_mismatches",
            "est_amount_mismatches",
            "non_est_amount_mismatches",
            "est_out_of_bounds",
            "src_exited_loans",
            "exit_month_rows",
            "exit_month_loans",
            "exit_code_loans",
            "wcf_row_mismatches",
            "wcf_field_mismatches",
            "exit_month_mismatches",
            "bad_months_behind",
            "missing_exit_reason",
            "unexpected_exit_reason",
        ):
            totals[key] += q_stat[key]

        yr_bucket = by_year.setdefault(q_stat["year"], {"rows": 0, "est_rows": 0})
        yr_bucket["rows"] += q_stat["clean_rows"]
        yr_bucket["est_rows"] += q_stat["est_rows"]

    return {
        "quarter_stats": quarter_stats,
        "by_year": by_year,
        "totals": totals,
    }


def run_checks(
    con,
    sample: bool,
    config: dict,
    eras: list[tuple[str, int, int]],
    source_stats: dict,
    stats: dict,
    checks: Checks,
) -> dict:
    # Verify source integrity and all five step 1.13 checks across clean tables
    # Record one PASS or FAIL line per check and exit non-zero via Checks.finish on failure
    totals = stats["totals"]
    source_ok = (
        source_stats["loans_rows"] == source_stats["loans_distinct_ids"]
        and source_stats["loans_null_id"] == 0
        and source_stats["loans_blank_quarter"] == 0
        and source_stats["lm_blank_quarter"] == 0
        and source_stats["lm_orphan_quarter"] == 0
        and source_stats["lm_null_loan_id"] == 0
        and source_stats["lm_null_rp"] == 0
        and totals["dup_keys"] == 0
        and totals["orphan_loans"] == 0
    )
    checks.add(
        "source_table_integrity",
        source_ok,
        f"blank_q={source_stats['lm_blank_quarter']}, "
        f"orphan_q={source_stats['lm_orphan_quarter']}, "
        f"null_keys={source_stats['lm_null_loan_id'] + source_stats['lm_null_rp']}, "
        f"dup_keys={totals['dup_keys']}, orphan_loans={totals['orphan_loans']}",
    )

    cut_month = config["data"]["data_cut_month"]
    expected_cut_rows = None
    if cut_month == "2025-12":
        expected_cut_rows = (
            EXPECTED_SAMPLE_CUT_2025_12_ROWS
            if sample
            else EXPECTED_FULL_CUT_2025_12_ROWS
        )

    # Verify row counts per quarter match source loan_months up to data_cut_month
    # Enforce the 2025-12 expected total when running against that cutoff month
    rows_ok = totals["mismatched_quarters"] == 0 and totals["clean_rows"] == totals["src_rows"]
    if expected_cut_rows is not None:
        rows_ok = rows_ok and totals["clean_rows"] == expected_cut_rows
    checks.add(
        "loan_months_clean_rows",
        rows_ok,
        f"quarters={len(stats['quarter_stats'])}, clean_rows={totals['clean_rows']:,}, "
        f"source_rows={totals['src_rows']:,}, mismatched_quarters={totals['mismatched_quarters']}",
    )

    # Verify independent masked UPB eligibility, $0.01 amortisation accuracy, and UPB bounds
    # Fail if any eligible/non-eligible flag, estimated balance, or non-estimated balance differs
    est_share = (
        totals["est_rows"] * 100.0 / totals["clean_rows"]
        if totals["clean_rows"]
        else 0.0
    )
    est_ok = (
        totals["est_row_mismatches"] == 0
        and totals["est_flag_mismatches"] == 0
        and totals["est_amount_mismatches"] == 0
        and totals["non_est_amount_mismatches"] == 0
        and totals["est_out_of_bounds"] == 0
    )
    checks.add(
        "masked_upb_estimates",
        est_ok,
        f"estimated={totals['est_rows']:,} ({est_share:.2f}%), "
        f"row_mismatches={totals['est_row_mismatches']}, "
        f"flag_mismatches={totals['est_flag_mismatches']}, "
        f"amount_mismatches={totals['est_amount_mismatches']}, "
        f"non_est_mismatches={totals['non_est_amount_mismatches']}, "
        f"out_of_bounds={totals['est_out_of_bounds']}",
    )

    # Verify one exit month per exited loan and field-by-field workout_cash_flows accuracy
    # Compare source-derived exit months and last non-blank workout fields against stored rows
    wcf_rows, wcf_distinct_loans, wcf_null_exit = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (WHERE exit_code IS NULL OR exit_month IS NULL)
        FROM workout_cash_flows
        """
    ).fetchone()
    checks.add(
        "exits_and_workout_cash_flows",
        totals["exit_month_rows"]
        == totals["exit_month_loans"]
        == totals["exit_code_loans"]
        == totals["src_exited_loans"]
        == int(wcf_rows)
        == int(wcf_distinct_loans)
        and int(wcf_null_exit) == 0
        and totals["wcf_row_mismatches"] == 0
        and totals["wcf_field_mismatches"] == 0
        and totals["exit_month_mismatches"] == 0,
        f"exit_months={totals['exit_month_rows']:,}, "
        f"exit_month_not_first={totals['exit_month_mismatches']}, "
        f"exited_loans={totals['src_exited_loans']:,}, "
        f"workout_cash_flows={int(wcf_rows):,}, "
        f"wcf_row_mismatches={totals['wcf_row_mismatches']}, "
        f"wcf_field_mismatches={totals['wcf_field_mismatches']}",
    )

    # Verify months_behind bounds and exit_reason completeness across all clean rows
    # Ensure unknown arrears match NULL months_behind and every exit_code has an exit_reason
    checks.add(
        "months_behind_and_exit_reason",
        totals["bad_months_behind"] == 0
        and totals["missing_exit_reason"] == 0
        and totals["unexpected_exit_reason"] == 0,
        f"bad_months_behind={totals['bad_months_behind']}, "
        f"missing_exit_reason={totals['missing_exit_reason']}, "
        f"unexpected_exit_reason={totals['unexpected_exit_reason']}",
    )

    # Verify loans_clean matches loans row count, uniqueness, era assignment, and code labels
    # Require every loan to map to a configured era and a known plain-word category label
    expected_loans = EXPECTED_SAMPLE_LOANS if sample else EXPECTED_FULL_LOANS
    era_names = ", ".join(f"'{name}'" for name, _, _ in eras)
    loans_count = con.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
    (
        loans_clean_count,
        loans_clean_distinct,
        unassigned_era,
        unmapped_labels,
    ) = con.execute(
        f"""
        SELECT
            COUNT(*),
            COUNT(DISTINCT loan_id),
            COUNT(*) FILTER (WHERE era IS NULL OR era NOT IN ({era_names})),
            COUNT(*) FILTER (
                WHERE channel_label IS NULL OR channel_label = 'unknown'
                   OR loan_purpose_label IS NULL OR loan_purpose_label = 'unknown'
                   OR property_type_label IS NULL OR property_type_label = 'unknown'
                   OR occupancy_label IS NULL OR occupancy_label = 'unknown'
            )
        FROM loans_clean
        """
    ).fetchone()
    checks.add(
        "loans_clean_integrity",
        int(loans_clean_count) == int(loans_count) == expected_loans
        and int(loans_clean_distinct) == int(loans_clean_count)
        and int(unassigned_era) == 0
        and int(unmapped_labels) == 0,
        f"loans_clean={int(loans_clean_count):,}, loans={int(loans_count):,}, "
        f"unassigned_era={int(unassigned_era)}, unmapped_labels={int(unmapped_labels)}",
    )

    checks.finish()
    return {
        "loans_clean_rows": int(loans_clean_count),
        "loan_months_clean_rows": totals["clean_rows"],
        "estimated_upb_rows": totals["est_rows"],
        "workout_cash_flows_rows": int(wcf_rows),
    }


def print_summary(sample: bool, control_totals: dict, by_year: dict[int, dict[str, int]]) -> None:
    # Print a concise control-total summary and estimated balance counts by acquisition year
    # Format year shares compactly across short wrapped lines without dumping tables
    mode = "sample" if sample else "full"
    print(
        f"Clean base tables ({mode}): "
        f"loans_clean={control_totals['loans_clean_rows']:,}, "
        f"loan_months_clean={control_totals['loan_months_clean_rows']:,}, "
        f"estimated_upb={control_totals['estimated_upb_rows']:,}, "
        f"workout_cash_flows={control_totals['workout_cash_flows_rows']:,}"
    )
    year_items = []
    for year in sorted(by_year):
        rows = by_year[year]["rows"]
        est = by_year[year]["est_rows"]
        share = (est * 100.0 / rows) if rows else 0.0
        year_items.append(f"{year}: {est:,} ({share:.2f}%)")
    print("Estimated UPB by acquisition year:")
    for start in range(0, len(year_items), 6):
        print("  " + ", ".join(year_items[start : start + 6]))


def write_summary_csv(quarter_stats: list[dict], sample: bool) -> Path:
    # Export quarterly row counts, estimated balance counts, and exits to CSV
    # Write clean_tables_summary.csv under the mode-specific outputs folder
    mode = "sample" if sample else "full"
    output_dir = (
        REPO_ROOT
        / "residential_mortgages"
        / "1_data"
        / "c_clean_data_and_defaults"
        / "outputs"
        / mode
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "clean_tables_summary.csv"

    headers = [
        "acquisition_quarter",
        "acquisition_year",
        "rows",
        "estimated_balances",
        "estimated_share_pct",
        "exits",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for item in quarter_stats:
            share_pct = (
                round(item["est_rows"] * 100.0 / item["clean_rows"], 4)
                if item["clean_rows"]
                else 0.0
            )
            writer.writerow(
                [
                    item["quarter"],
                    item["year"],
                    item["clean_rows"],
                    item["est_rows"],
                    share_pct,
                    item["exit_month_rows"],
                ]
            )
    return output_path


def main() -> None:
    # Build clean base tables, validate all checks inside one transaction, and log the run
    # Stage full Parquet files in a temporary folder and swap only after every check passes
    args = parse_args()
    config = settings()
    cutoff_date = data_cut_date(config)
    eras = parse_eras(config)
    checks = Checks()

    clean_rel = config["paths"].get("clean_parquet_folder", DEFAULT_CLEAN_PARQUET_FOLDER)
    # Full run: files go to a new versioned folder and the view is repointed to it inside the transaction, so a
    # failure or a crash before COMMIT leaves the old view and its folder untouched
    new_rel = new_parquet_folder(clean_rel)
    tmp_dir = REPO_ROOT / new_rel
    if not args.sample:
        tmp_dir.mkdir(parents=True)

    con = connect(sample=args.sample, read_only=False)
    committed = False
    try:
        source_stats = validate_source_tables(con)
        quarters = [
            row[0]
            for row in con.execute(
                "SELECT quarter FROM load_log ORDER BY quarter"
            ).fetchall()
        ]
        con.execute("BEGIN TRANSACTION")
        try:
            build_loans_clean(con, eras)
            stats = process_quarters(
                con,
                quarters=quarters,
                cutoff_date=cutoff_date,
                sample=args.sample,
                tmp_dir=None if args.sample else tmp_dir,
            )
            wcf_count = con.execute("SELECT COUNT(*) FROM workout_cash_flows").fetchone()[0]
            loans_clean_count = con.execute("SELECT COUNT(*) FROM loans_clean").fetchone()[0]
            print_summary(
                sample=args.sample,
                control_totals={
                    "loans_clean_rows": int(loans_clean_count),
                    "loan_months_clean_rows": stats["totals"]["clean_rows"],
                    "estimated_upb_rows": stats["totals"]["est_rows"],
                    "workout_cash_flows_rows": int(wcf_count),
                },
                by_year=stats["by_year"],
            )
            run_checks(
                con,
                sample=args.sample,
                config=config,
                eras=eras,
                source_stats=source_stats,
                stats=stats,
                checks=checks,
            )

            if not args.sample:
                # Checks passed: point the relative view at the new folder (committed together with the tables)
                drop_object_if_exists(con, "loan_months_clean")
                parquet_glob = f"{new_rel}/*.parquet"
                con.execute(
                    f"CREATE OR REPLACE VIEW loan_months_clean AS "
                    f"SELECT * FROM read_parquet('{parquet_glob}')"
                )

            record_run(con, "1.13", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Failure: roll back and delete only the new folder. Success: delete the older folders
            if not committed:
                con.execute("ROLLBACK")
                if not args.sample:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            elif not args.sample:
                remove_other_parquet_folders(clean_rel, new_rel)

        output_path = write_summary_csv(stats["quarter_stats"], sample=args.sample)
        print(f"Wrote {output_path.relative_to(REPO_ROOT)}")
    finally:
        # Always close the DuckDB connection so database locks are released cleanly
        # Execute close inside finally regardless of check pass or failure
        con.close()


if __name__ == "__main__":
    main()
