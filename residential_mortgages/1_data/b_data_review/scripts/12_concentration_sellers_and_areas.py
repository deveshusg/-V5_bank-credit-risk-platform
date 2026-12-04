import argparse
from collections import defaultdict
import csv
from datetime import date
from decimal import Decimal
import os
from pathlib import Path
import sys

# Add the repository root to the import path and set a writable matplotlib cache folder
# Walk up four parent folders from the script path to reach the root folder
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data/tmp/matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from residential_mortgages.shared import Checks, connect, record_run, settings

MIN_AREA_LOANS = 1_000
NATIONAL_REST_LABEL = "national rest"
OTHER_BUCKET_LABEL = "Other"
BLANK_LABEL = "(blank)"
NON_METRO_MSA_CODE = "00000"
SHARE_TOLERANCE = 1e-9


def parse_args() -> argparse.Namespace:
    # Parse command-line flags to select the sample or full database
    # Configure ArgumentParser with a boolean --sample option
    parser = argparse.ArgumentParser(
        description="Analyse seller/servicer concentration by year and pool small MSA and ZIP3 areas."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against the sample database instead of the full database.",
    )
    return parser.parse_args()


def data_cut_date(config: dict) -> date:
    # Convert settings data_cut_month YYYY-MM into the first-of-month calendar date
    # Split the year and month components and return a date on day 1
    year_str, month_str = config["data"]["data_cut_month"].split("-")
    return date(int(year_str), int(month_str), 1)


def validate_whole_tables(con, cutoff_date: date) -> dict:
    # Verify partition coverage and key integrity across loans and loan_months before scanning
    # Count blank quarters, orphan quarters, null keys, and cross-quarter loan_ids without date filters
    loans_row = con.execute(
        """
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE loan_id IS NULL),
            COUNT(*) FILTER (WHERE NULLIF(TRIM(acquisition_quarter), '') IS NULL),
            COALESCE(SUM(orig_upb), 0)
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
            COUNT(*) FILTER (WHERE m.reporting_period IS NULL),
            COUNT(*) FILTER (
                WHERE m.reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', m.reporting_period) > ?
            )
        FROM loan_months m
        LEFT JOIN loan_quarters lq
          ON m.acquisition_quarter = lq.acquisition_quarter
        """,
        [cutoff_date],
    ).fetchone()

    # Detect any loan_id spanning multiple acquisition quarters across the whole loan_months table
    # Group by loan_id first so cross-quarter key duplicates are caught without a global composite group
    cross_quarter_loans = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT loan_id
                FROM loan_months
                WHERE loan_id IS NOT NULL
                GROUP BY loan_id
                HAVING MIN(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
                    <> MAX(COALESCE(NULLIF(TRIM(acquisition_quarter), ''), '<BLANK>'))
            )
            """
        ).fetchone()[0]
    )

    return {
        "quarters": quarters,
        "loans_total": int(loans_row[0]),
        "loans_null_id": int(loans_row[1]),
        "loans_blank_quarter": int(loans_row[2]),
        "loans_total_upb": Decimal(loans_row[3]),
        "lm_total_rows": int(lm_row[0]),
        "lm_blank_quarter": int(lm_row[1]),
        "lm_orphan_quarter": int(lm_row[2]),
        "lm_null_id": int(lm_row[3]),
        "lm_null_rp": int(lm_row[4]),
        "lm_after_cut": int(lm_row[5]),
        "lm_cross_quarter_loans": cross_quarter_loans,
    }


def collect_quarter_aggregates(
    con, quarters: list[str], cutoff_date: date
) -> dict:
    # Collect seller, latest-servicer, and geographic area totals one acquisition quarter at a time
    # Accumulate exact loan counts and Decimal UPB sums per year and per (state, msa, zip3)
    seller_by_year: dict[tuple[int, str], list] = defaultdict(lambda: [0, Decimal("0.00")])
    servicer_by_year: dict[tuple[int, str], list] = defaultdict(lambda: [0, Decimal("0.00")])
    msa_counts: dict[tuple[str, str], list] = defaultdict(lambda: [0, Decimal("0.00")])
    zip3_counts: dict[tuple[str, str], list] = defaultdict(lambda: [0, Decimal("0.00")])

    loans_dups = 0
    lm_within_quarter_dups = 0

    for quarter in quarters:
        year = int(quarter[:4])

        # Verify within-quarter key uniqueness in loans and loan_months before aggregating
        # Compare raw row counts against distinct key counts inside this single partition
        q_loan_dup = int(
            con.execute(
                """
                SELECT COUNT(*) - COUNT(DISTINCT loan_id)
                FROM loans
                WHERE acquisition_quarter = ?
                """,
                [quarter],
            ).fetchone()[0]
        )
        loans_dups += q_loan_dup

        q_lm_dup = int(
            con.execute(
                """
                -- grouped (spills to disk); COUNT(DISTINCT) over a large quarter ran out of memory on full data
                SELECT COALESCE(SUM(c - 1), 0) FROM (
                    SELECT COUNT(*) AS c FROM loan_months WHERE acquisition_quarter = ?
                    GROUP BY loan_id, reporting_period HAVING COUNT(*) > 1)
                """,
                [quarter],
            ).fetchone()[0]
        )
        lm_within_quarter_dups += q_lm_dup

        # Aggregate loans.seller_name counts and original UPB for the current quarter
        # Normalise blank strings to (blank) while preserving Fannie Mae's Other bucket name
        for seller_name, cnt, upb in con.execute(
            """
            SELECT
                COALESCE(NULLIF(TRIM(seller_name), ''), ?) AS entity_name,
                COUNT(*) AS loan_count,
                COALESCE(SUM(orig_upb), 0) AS total_upb
            FROM loans
            WHERE acquisition_quarter = ?
            GROUP BY 1
            """,
            [BLANK_LABEL, quarter],
        ).fetchall():
            bucket = seller_by_year[(year, seller_name)]
            bucket[0] += int(cnt)
            bucket[1] += Decimal(upb)

        # Find each loan's latest non-blank servicer_name up to data_cut_month and join to loans
        # Use ARG_MAX over reporting_period inside the quarter partition then aggregate by servicer
        for servicer_name, cnt, upb in con.execute(
            """
            WITH latest_serv AS (
                SELECT
                    loan_id,
                    ARG_MAX(NULLIF(TRIM(servicer_name), ''), reporting_period)
                        FILTER (WHERE NULLIF(TRIM(servicer_name), '') IS NOT NULL) AS svc
                FROM loan_months
                WHERE acquisition_quarter = ?
                  AND reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', reporting_period) <= ?
                GROUP BY loan_id
            )
            SELECT
                COALESCE(ls.svc, ?) AS entity_name,
                COUNT(*) AS loan_count,
                COALESCE(SUM(l.orig_upb), 0) AS total_upb
            FROM loans l
            LEFT JOIN latest_serv ls
              ON l.loan_id = ls.loan_id
            WHERE l.acquisition_quarter = ?
            GROUP BY 1
            """,
            [quarter, cutoff_date, BLANK_LABEL, quarter],
        ).fetchall():
            bucket = servicer_by_year[(year, servicer_name)]
            bucket[0] += int(cnt)
            bucket[1] += Decimal(upb)

        # Aggregate geographic counts and original UPB by property_state, msa, and zip3
        # Keep missing values explicit as (blank) so every loan maps cleanly in area_pooling
        for state_val, msa_val, zip3_val, cnt, upb in con.execute(
            """
            SELECT
                COALESCE(NULLIF(TRIM(property_state), ''), ?) AS state_val,
                COALESCE(NULLIF(TRIM(msa), ''), ?) AS msa_val,
                COALESCE(NULLIF(TRIM(zip3), ''), ?) AS zip3_val,
                COUNT(*) AS loan_count,
                COALESCE(SUM(orig_upb), 0) AS total_upb
            FROM loans
            WHERE acquisition_quarter = ?
            GROUP BY 1, 2, 3
            """,
            [BLANK_LABEL, BLANK_LABEL, BLANK_LABEL, quarter],
        ).fetchall():
            n_cnt = int(cnt)
            d_upb = Decimal(upb)
            m_bucket = msa_counts[(state_val, msa_val)]
            m_bucket[0] += n_cnt
            m_bucket[1] += d_upb
            z_bucket = zip3_counts[(state_val, zip3_val)]
            z_bucket[0] += n_cnt
            z_bucket[1] += d_upb

    return {
        "seller_by_year": seller_by_year,
        "servicer_by_year": servicer_by_year,
        "msa_counts": msa_counts,
        "zip3_counts": zip3_counts,
        "loans_dups": loans_dups,
        "lm_within_quarter_dups": lm_within_quarter_dups,
    }


def build_concentration_rows(
    seller_by_year: dict[tuple[int, str], list],
    servicer_by_year: dict[tuple[int, str], list],
) -> list[tuple]:
    # Compute annual top-5/10/20 loan and balance shares plus balance HHI for sellers and servicers
    # Exclude Other and blank buckets from entity rankings while keeping all loans in the denominator
    rows: list[tuple] = []
    for role, source in (("seller", seller_by_year), ("servicer", servicer_by_year)):
        years = sorted({yr for yr, _ in source})
        for year in years:
            entries = [
                (entity, vals[0], vals[1])
                for (yr, entity), vals in source.items()
                if yr == year
            ]
            total_loans = sum(cnt for _, cnt, _ in entries)
            total_upb = sum((upb for _, _, upb in entries), Decimal("0.00"))
            total_upb_f = float(total_upb)

            other_loans = sum(cnt for ent, cnt, _ in entries if ent == OTHER_BUCKET_LABEL)
            other_upb = sum(
                (upb for ent, _, upb in entries if ent == OTHER_BUCKET_LABEL),
                Decimal("0.00"),
            )
            blank_loans = sum(cnt for ent, cnt, _ in entries if ent == BLANK_LABEL)
            blank_upb = sum(
                (upb for ent, _, upb in entries if ent == BLANK_LABEL),
                Decimal("0.00"),
            )

            # Rank named entities by original UPB descending with loan count and name tie-breakers
            # Exclude Fannie Mae's masked Other residual and blank entries from top-N and HHI
            named = sorted(
                [
                    (ent, cnt, upb)
                    for ent, cnt, upb in entries
                    if ent not in (OTHER_BUCKET_LABEL, BLANK_LABEL)
                ],
                key=lambda item: (-item[2], -item[1], item[0]),
            )

            top5_loans = sum(cnt for _, cnt, _ in named[:5])
            top10_loans = sum(cnt for _, cnt, _ in named[:10])
            top20_loans = sum(cnt for _, cnt, _ in named[:20])

            top5_upb = sum((upb for _, _, upb in named[:5]), Decimal("0.00"))
            top10_upb = sum((upb for _, _, upb in named[:10]), Decimal("0.00"))
            top20_upb = sum((upb for _, _, upb in named[:20]), Decimal("0.00"))

            # hhi_balance is the named entities' contribution over the whole book (a lower bound, since
            # the masked Other bucket cannot be split); hhi_balance_named_only renormalises over named balance
            hhi_balance = sum(
                (float(upb) / total_upb_f) ** 2 for _, _, upb in named
            ) if total_upb_f > 0 else 0.0
            named_upb_f = float(sum((upb for _, _, upb in named), Decimal("0.00")))
            hhi_named_only = sum(
                (float(upb) / named_upb_f) ** 2 for _, _, upb in named
            ) if named_upb_f > 0 else 0.0

            top1_entity = named[0][0] if named else None
            top1_balance_share = (
                float(named[0][2]) / total_upb_f if named and total_upb_f > 0 else 0.0
            )

            rows.append(
                (
                    role,
                    year,
                    total_loans,
                    total_upb,
                    len(named),
                    top5_loans / total_loans if total_loans else 0.0,
                    top10_loans / total_loans if total_loans else 0.0,
                    top20_loans / total_loans if total_loans else 0.0,
                    float(top5_upb) / total_upb_f if total_upb_f else 0.0,
                    float(top10_upb) / total_upb_f if total_upb_f else 0.0,
                    float(top20_upb) / total_upb_f if total_upb_f else 0.0,
                    hhi_balance,
                    other_loans / total_loans if total_loans else 0.0,
                    float(other_upb) / total_upb_f if total_upb_f else 0.0,
                    blank_loans / total_loans if total_loans else 0.0,
                    float(blank_upb) / total_upb_f if total_upb_f else 0.0,
                    top1_entity,
                    top1_balance_share,
                    hhi_named_only,
                )
            )
    return rows


def pool_single_area_field(
    field: str,
    pair_counts: dict[tuple[str, str], list],
    total_loans: int,
    total_upb: Decimal,
) -> tuple[list[tuple], dict]:
    # Apply two-stage geographic pooling for msa or zip3 using the 1,000-loan threshold
    # Pool small codes and blank/00000 MSAs to state residual groups, then small state groups to national rest
    raw_totals: dict[str, int] = defaultdict(int)
    for (_, orig_val), (cnt, _) in pair_counts.items():
        raw_totals[orig_val] += cnt

    # Stage 1 maps large non-sentinel codes to themselves and small or non-metro codes to state pools
    # Track candidate pool sizes across states so stage 2 can fold tiny state pools into national rest
    stage1_group: dict[tuple[str, str], tuple[str, bool]] = {}
    stage1_totals: dict[str, int] = defaultdict(int)
    for (state_val, orig_val), (cnt, _) in pair_counts.items():
        raw_n = raw_totals[orig_val]
        is_special = orig_val == BLANK_LABEL or (
            field == "msa" and orig_val == NON_METRO_MSA_CODE
        )
        is_small = is_special or (raw_n < MIN_AREA_LOANS)
        if not is_small:
            cand = orig_val
        elif state_val == BLANK_LABEL:
            cand = NATIONAL_REST_LABEL
        elif field == "zip3":
            cand = f"rest of state, {state_val}"
        else:
            cand = f"non-metro or small metro, {state_val}"
        stage1_group[(state_val, orig_val)] = (cand, is_small)
        stage1_totals[cand] += cnt

    # Stage 2 collapses any pooled group still below 1,000 loans into national rest
    # Compute final pooled group loan totals after reassigning under-sized state pools
    final_group: dict[tuple[str, str], str] = {}
    final_totals: dict[str, int] = defaultdict(int)
    for key, (cand, _) in stage1_group.items():
        final_name = cand if stage1_totals[cand] >= MIN_AREA_LOANS else NATIONAL_REST_LABEL
        final_group[key] = final_name
        final_totals[final_name] += pair_counts[key][0]

    total_upb_f = float(total_upb)
    rows: list[tuple] = []
    for (state_val, orig_val), (cnt, upb) in sorted(pair_counts.items()):
        raw_n = raw_totals[orig_val]
        _, is_small = stage1_group[(state_val, orig_val)]
        fpg = final_group[(state_val, orig_val)]
        fpg_loans = final_totals[fpg]
        rows.append(
            (
                field,
                state_val,
                orig_val,
                cnt,
                cnt / total_loans if total_loans else 0.0,
                upb,
                float(upb) / total_upb_f if total_upb_f else 0.0,
                raw_n,
                raw_n / total_loans if total_loans else 0.0,
                is_small,
                fpg,
                fpg_loans,
                fpg_loans / total_loans if total_loans else 0.0,
            )
        )

    small_raw_values = sum(1 for _, n in raw_totals.items() if n < MIN_AREA_LOANS)
    loans_in_small_raw = sum(n for _, n in raw_totals.items() if n < MIN_AREA_LOANS)
    loans_in_special = sum(
        n
        for val, n in raw_totals.items()
        if val == BLANK_LABEL or (field == "msa" and val == NON_METRO_MSA_CODE)
    )
    loans_stage1 = sum(
        pair_counts[k][0] for k, (_, is_sm) in stage1_group.items() if is_sm
    )
    small_final_excl_nat = sum(
        1
        for grp, n in final_totals.items()
        if grp != NATIONAL_REST_LABEL and n < MIN_AREA_LOANS
    )
    nat_loans = final_totals.get(NATIONAL_REST_LABEL, 0)

    summary = {
        "field": field,
        "total_loans": total_loans,
        "distinct_raw_values": len(raw_totals),
        "small_raw_values_under_1000": small_raw_values,
        "small_raw_values_share_of_groups": (
            small_raw_values / len(raw_totals) if raw_totals else 0.0
        ),
        "loans_in_small_raw_values": loans_in_small_raw,
        "loans_in_small_raw_values_share": (
            loans_in_small_raw / total_loans if total_loans else 0.0
        ),
        "loans_in_blank_or_00000": loans_in_special,
        "loans_in_blank_or_00000_share": (
            loans_in_special / total_loans if total_loans else 0.0
        ),
        "loans_pooled_stage1": loans_stage1,
        "loans_pooled_stage1_share": (
            loans_stage1 / total_loans if total_loans else 0.0
        ),
        "final_pooled_groups": len(final_totals),
        "final_groups_under_1000_excl_national": small_final_excl_nat,
        "national_rest_loans": nat_loans,
        "national_rest_share": nat_loans / total_loans if total_loans else 0.0,
    }
    return rows, summary


def write_tables(
    con, concentration_rows: list[tuple], pooling_rows: list[tuple]
) -> None:
    # Replace and populate seller_servicer_concentration and area_pooling in DuckDB
    # Execute DDL and bulk inserts inside the caller's active transaction
    con.execute(
        """
        CREATE OR REPLACE TABLE seller_servicer_concentration (
            role VARCHAR,
            acquisition_year INTEGER,
            loans BIGINT,
            orig_upb DECIMAL(18, 2),
            distinct_named_entities INTEGER,
            top5_loan_share DOUBLE,
            top10_loan_share DOUBLE,
            top20_loan_share DOUBLE,
            top5_balance_share DOUBLE,
            top10_balance_share DOUBLE,
            top20_balance_share DOUBLE,
            hhi_balance DOUBLE,
            other_loan_share DOUBLE,
            other_balance_share DOUBLE,
            blank_loan_share DOUBLE,
            blank_balance_share DOUBLE,
            top1_entity VARCHAR,
            top1_balance_share DOUBLE,
            hhi_balance_named_only DOUBLE
        )
        """
    )
    con.executemany(
        """
        INSERT INTO seller_servicer_concentration VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        concentration_rows,
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE area_pooling (
            field VARCHAR,
            property_state VARCHAR,
            original_value VARCHAR,
            loans BIGINT,
            loan_share DOUBLE,
            orig_upb DECIMAL(18, 2),
            balance_share DOUBLE,
            raw_value_loans BIGINT,
            raw_value_loan_share DOUBLE,
            is_small_raw_value BOOLEAN,
            pooled_group VARCHAR,
            pooled_group_loans BIGINT,
            pooled_group_loan_share DOUBLE
        )
        """
    )
    con.executemany(
        """
        INSERT INTO area_pooling VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        pooling_rows,
    )


def compare_concentration_role(
    con, role: str, cte_sql: str, cte_params: list
) -> tuple[int, int, int, float]:
    # Compare stored concentration rows for one role against an independent SQL recomputation
    # Rank named entities per acquisition year in SQL and diff all shares, counts, UPB, and HHI
    query = f"""
        WITH year_entity AS (
            {cte_sql}
        ),
        totals AS (
            SELECT
                acquisition_year,
                SUM(cnt) AS tot_loans,
                SUM(upb) AS tot_upb
            FROM year_entity
            GROUP BY acquisition_year
        ),
        specials AS (
            SELECT
                acquisition_year,
                SUM(CASE WHEN entity_name = ? THEN cnt ELSE 0 END) AS other_loans,
                SUM(CASE WHEN entity_name = ? THEN upb ELSE 0 END) AS other_upb,
                SUM(CASE WHEN entity_name = ? THEN cnt ELSE 0 END) AS blank_loans,
                SUM(CASE WHEN entity_name = ? THEN upb ELSE 0 END) AS blank_upb
            FROM year_entity
            GROUP BY acquisition_year
        ),
        named AS (
            SELECT
                acquisition_year,
                entity_name,
                cnt,
                upb,
                ROW_NUMBER() OVER (
                    PARTITION BY acquisition_year
                    ORDER BY upb DESC, cnt DESC, entity_name ASC
                ) AS rn
            FROM year_entity
            WHERE entity_name NOT IN (?, ?)
        ),
        named_agg AS (
            SELECT
                t.acquisition_year,
                t.tot_loans,
                t.tot_upb,
                COUNT(n.entity_name) AS distinct_named_entities,
                COALESCE(SUM(CASE WHEN n.rn <= 5 THEN n.cnt ELSE 0 END), 0) * 1.0 / t.tot_loans AS top5_loan_share,
                COALESCE(SUM(CASE WHEN n.rn <= 10 THEN n.cnt ELSE 0 END), 0) * 1.0 / t.tot_loans AS top10_loan_share,
                COALESCE(SUM(CASE WHEN n.rn <= 20 THEN n.cnt ELSE 0 END), 0) * 1.0 / t.tot_loans AS top20_loan_share,
                COALESCE(SUM(CASE WHEN n.rn <= 5 THEN CAST(n.upb AS DOUBLE) ELSE 0.0 END), 0.0) / CAST(t.tot_upb AS DOUBLE) AS top5_balance_share,
                COALESCE(SUM(CASE WHEN n.rn <= 10 THEN CAST(n.upb AS DOUBLE) ELSE 0.0 END), 0.0) / CAST(t.tot_upb AS DOUBLE) AS top10_balance_share,
                COALESCE(SUM(CASE WHEN n.rn <= 20 THEN CAST(n.upb AS DOUBLE) ELSE 0.0 END), 0.0) / CAST(t.tot_upb AS DOUBLE) AS top20_balance_share,
                COALESCE(SUM(POWER(CAST(n.upb AS DOUBLE) / CAST(t.tot_upb AS DOUBLE), 2)), 0.0) AS hhi_balance,
                s.other_loans * 1.0 / t.tot_loans AS other_loan_share,
                CAST(s.other_upb AS DOUBLE) / CAST(t.tot_upb AS DOUBLE) AS other_balance_share,
                s.blank_loans * 1.0 / t.tot_loans AS blank_loan_share,
                CAST(s.blank_upb AS DOUBLE) / CAST(t.tot_upb AS DOUBLE) AS blank_balance_share,
                MAX(CASE WHEN n.rn = 1 THEN n.entity_name END) AS top1_entity,
                COALESCE(MAX(CASE WHEN n.rn = 1 THEN CAST(n.upb AS DOUBLE) END), 0.0) / CAST(t.tot_upb AS DOUBLE) AS top1_balance_share,
                COALESCE(SUM(POWER(CAST(n.upb AS DOUBLE), 2)) / NULLIF(POWER(SUM(CAST(n.upb AS DOUBLE)), 2), 0), 0.0) AS hhi_balance_named_only
            FROM totals t
            JOIN specials s
              ON t.acquisition_year = s.acquisition_year
            LEFT JOIN named n
              ON t.acquisition_year = n.acquisition_year
            GROUP BY
                t.acquisition_year, t.tot_loans, t.tot_upb,
                s.other_loans, s.other_upb, s.blank_loans, s.blank_upb
        ),
        stored AS (
            SELECT *
            FROM seller_servicer_concentration
            WHERE role = ?
        )
        SELECT
            (SELECT COUNT(*) FROM named_agg) AS expected_years,
            (SELECT COUNT(*) FROM stored) AS stored_years,
            COUNT(*) FILTER (
                WHERE e.acquisition_year IS NULL
                   OR c.acquisition_year IS NULL
                   OR c.loans IS DISTINCT FROM e.tot_loans
                   OR c.orig_upb IS DISTINCT FROM e.tot_upb
                   OR c.distinct_named_entities IS DISTINCT FROM e.distinct_named_entities
                   OR c.top1_entity IS DISTINCT FROM e.top1_entity
                   OR ABS(c.top5_loan_share - e.top5_loan_share) > ?
                   OR ABS(c.top10_loan_share - e.top10_loan_share) > ?
                   OR ABS(c.top20_loan_share - e.top20_loan_share) > ?
                   OR ABS(c.top5_balance_share - e.top5_balance_share) > ?
                   OR ABS(c.top10_balance_share - e.top10_balance_share) > ?
                   OR ABS(c.top20_balance_share - e.top20_balance_share) > ?
                   OR ABS(c.hhi_balance - e.hhi_balance) > ?
                   OR ABS(c.other_loan_share - e.other_loan_share) > ?
                   OR ABS(c.other_balance_share - e.other_balance_share) > ?
                   OR ABS(c.blank_loan_share - e.blank_loan_share) > ?
                   OR ABS(c.blank_balance_share - e.blank_balance_share) > ?
                   OR ABS(c.top1_balance_share - e.top1_balance_share) > ?
                   OR ABS(c.hhi_balance_named_only - e.hhi_balance_named_only) > ?
            ) AS mismatches,
            COALESCE(
                MAX(
                    GREATEST(
                        ABS(c.top5_loan_share - e.top5_loan_share),
                        ABS(c.top10_loan_share - e.top10_loan_share),
                        ABS(c.top20_loan_share - e.top20_loan_share),
                        ABS(c.top5_balance_share - e.top5_balance_share),
                        ABS(c.top10_balance_share - e.top10_balance_share),
                        ABS(c.top20_balance_share - e.top20_balance_share),
                        ABS(c.hhi_balance - e.hhi_balance),
                        ABS(c.other_loan_share - e.other_loan_share),
                        ABS(c.other_balance_share - e.other_balance_share),
                        ABS(c.blank_loan_share - e.blank_loan_share),
                        ABS(c.blank_balance_share - e.blank_balance_share),
                        ABS(c.top1_balance_share - e.top1_balance_share),
                        ABS(c.hhi_balance_named_only - e.hhi_balance_named_only)
                    )
                ),
                0.0
            ) AS max_diff
        FROM named_agg e
        FULL OUTER JOIN stored c
          ON e.acquisition_year = c.acquisition_year
    """
    params = (
        list(cte_params)
        + [
            OTHER_BUCKET_LABEL,
            OTHER_BUCKET_LABEL,
            BLANK_LABEL,
            BLANK_LABEL,
            OTHER_BUCKET_LABEL,
            BLANK_LABEL,
            role,
        ]
        + [SHARE_TOLERANCE] * 13
    )
    row = con.execute(query, params).fetchone()
    return int(row[0]), int(row[1]), int(row[2]), float(row[3])


def independent_recheck_concentration(
    con, quarters: list[str], cutoff_date: date
) -> tuple[int, int, float]:
    # Independently recompute all annual seller and servicer concentration rows from raw tables
    # Aggregate sellers directly over loans and latest servicers quarter-by-quarter via ROW_NUMBER
    seller_exp_yrs, seller_str_yrs, seller_mismatches, seller_max_diff = (
        compare_concentration_role(
            con,
            "seller",
            """
            SELECT
                CAST(LEFT(acquisition_quarter, 4) AS INTEGER) AS acquisition_year,
                COALESCE(NULLIF(TRIM(seller_name), ''), ?) AS entity_name,
                COUNT(*) AS cnt,
                COALESCE(SUM(orig_upb), 0) AS upb
            FROM loans
            GROUP BY 1, 2
            """,
            [BLANK_LABEL],
        )
    )

    con.execute("DROP TABLE IF EXISTS temp.tmp_recheck_servicer_q")
    con.execute(
        """
        CREATE TEMP TABLE tmp_recheck_servicer_q (
            acquisition_year INTEGER,
            entity_name VARCHAR,
            cnt BIGINT,
            upb DECIMAL(18, 2)
        )
        """
    )
    for quarter in quarters:
        year = int(quarter[:4])
        con.execute(
            """
            INSERT INTO tmp_recheck_servicer_q
            WITH quarter_lm AS (
                SELECT
                    loan_id,
                    NULLIF(TRIM(servicer_name), '') AS svc,
                    ROW_NUMBER() OVER (
                        PARTITION BY loan_id
                        ORDER BY reporting_period DESC
                    ) AS rn
                FROM loan_months
                WHERE acquisition_quarter = ?
                  AND reporting_period IS NOT NULL
                  AND DATE_TRUNC('month', reporting_period) <= ?
                  AND NULLIF(TRIM(servicer_name), '') IS NOT NULL
            )
            SELECT
                ? AS acquisition_year,
                COALESCE(m.svc, ?) AS entity_name,
                COUNT(*) AS cnt,
                COALESCE(SUM(l.orig_upb), 0) AS upb
            FROM loans l
            LEFT JOIN quarter_lm m
              ON l.loan_id = m.loan_id AND m.rn = 1
            WHERE l.acquisition_quarter = ?
            GROUP BY 1, 2
            """,
            [quarter, cutoff_date, year, BLANK_LABEL, quarter],
        )

    servicer_exp_yrs, servicer_str_yrs, servicer_mismatches, servicer_max_diff = (
        compare_concentration_role(
            con,
            "servicer",
            """
            SELECT
                acquisition_year,
                entity_name,
                SUM(cnt) AS cnt,
                SUM(upb) AS upb
            FROM tmp_recheck_servicer_q
            GROUP BY 1, 2
            """,
            [],
        )
    )
    con.execute("DROP TABLE IF EXISTS temp.tmp_recheck_servicer_q")

    total_mismatches = (
        seller_mismatches
        + servicer_mismatches
        + (0 if seller_exp_yrs == seller_str_yrs else 1)
        + (0 if servicer_exp_yrs == servicer_str_yrs else 1)
    )
    rows_checked = seller_exp_yrs + servicer_exp_yrs
    max_diff = max(seller_max_diff, servicer_max_diff)
    return rows_checked, total_mismatches, max_diff


def independent_recheck_area_pooling(con) -> tuple[int, int, int, int, float]:
    # Independently recompute two-stage MSA and ZIP3 pooling directly from loans
    # Verify every (field, property_state, original_value) mapping, count, UPB, share, and stage-2 pool
    row = con.execute(
        """
        WITH base_msa AS (
            SELECT
                'msa' AS field,
                COALESCE(NULLIF(TRIM(property_state), ''), ?) AS property_state,
                COALESCE(NULLIF(TRIM(msa), ''), ?) AS original_value,
                COUNT(*) AS loans,
                COALESCE(SUM(orig_upb), 0) AS orig_upb
            FROM loans
            GROUP BY 1, 2, 3
        ),
        base_zip3 AS (
            SELECT
                'zip3' AS field,
                COALESCE(NULLIF(TRIM(property_state), ''), ?) AS property_state,
                COALESCE(NULLIF(TRIM(zip3), ''), ?) AS original_value,
                COUNT(*) AS loans,
                COALESCE(SUM(orig_upb), 0) AS orig_upb
            FROM loans
            GROUP BY 1, 2, 3
        ),
        base AS (
            SELECT * FROM base_msa
            UNION ALL
            SELECT * FROM base_zip3
        ),
        field_totals AS (
            SELECT
                field,
                SUM(loans) AS total_loans,
                SUM(orig_upb) AS total_upb
            FROM base
            GROUP BY field
        ),
        raw_sizes AS (
            SELECT
                field,
                original_value,
                SUM(loans) AS raw_value_loans
            FROM base
            GROUP BY field, original_value
        ),
        stage1 AS (
            SELECT
                b.field,
                b.property_state,
                b.original_value,
                b.loans,
                b.orig_upb,
                ft.total_loans,
                ft.total_upb,
                r.raw_value_loans,
                (
                    b.original_value = ?
                    OR (b.field = 'msa' AND b.original_value = ?)
                    OR r.raw_value_loans < ?
                ) AS is_small_raw_value,
                CASE
                    WHEN NOT (
                        b.original_value = ?
                        OR (b.field = 'msa' AND b.original_value = ?)
                        OR r.raw_value_loans < ?
                    ) THEN b.original_value
                    WHEN b.property_state = ? THEN ?
                    WHEN b.field = 'zip3' THEN 'rest of state, ' || b.property_state
                    ELSE 'non-metro or small metro, ' || b.property_state
                END AS stage1_group
            FROM base b
            JOIN field_totals ft
              ON b.field = ft.field
            JOIN raw_sizes r
              ON b.field = r.field AND b.original_value = r.original_value
        ),
        stage1_sizes AS (
            SELECT
                field,
                stage1_group,
                SUM(loans) AS stage1_loans
            FROM stage1
            GROUP BY field, stage1_group
        ),
        stage2 AS (
            SELECT
                s.field,
                s.property_state,
                s.original_value,
                s.loans,
                s.orig_upb,
                s.total_loans,
                s.total_upb,
                s.raw_value_loans,
                s.is_small_raw_value,
                CASE
                    WHEN g.stage1_loans >= ? THEN s.stage1_group
                    ELSE ?
                END AS expected_pooled_group
            FROM stage1 s
            JOIN stage1_sizes g
              ON s.field = g.field AND s.stage1_group = g.stage1_group
        ),
        expected AS (
            SELECT
                field,
                property_state,
                original_value,
                loans,
                loans * 1.0 / total_loans AS loan_share,
                orig_upb,
                CAST(orig_upb AS DOUBLE) / CAST(total_upb AS DOUBLE) AS balance_share,
                raw_value_loans,
                raw_value_loans * 1.0 / total_loans AS raw_value_loan_share,
                is_small_raw_value,
                expected_pooled_group,
                SUM(loans) OVER (PARTITION BY field, expected_pooled_group) AS expected_pooled_group_loans,
                SUM(loans) OVER (PARTITION BY field, expected_pooled_group) * 1.0 / total_loans AS expected_pooled_group_loan_share
            FROM stage2
        )
        SELECT
            (SELECT COUNT(*) FROM expected) AS expected_rows,
            (SELECT COUNT(*) FROM area_pooling) AS stored_rows,
            COUNT(*) FILTER (
                WHERE e.field IS NULL
                   OR a.field IS NULL
                   OR a.loans IS DISTINCT FROM e.loans
                   OR a.orig_upb IS DISTINCT FROM e.orig_upb
                   OR a.raw_value_loans IS DISTINCT FROM e.raw_value_loans
                   OR a.is_small_raw_value IS DISTINCT FROM e.is_small_raw_value
                   OR a.pooled_group IS DISTINCT FROM e.expected_pooled_group
                   OR a.pooled_group_loans IS DISTINCT FROM e.expected_pooled_group_loans
                   OR ABS(a.loan_share - e.loan_share) > ?
                   OR ABS(a.balance_share - e.balance_share) > ?
                   OR ABS(a.raw_value_loan_share - e.raw_value_loan_share) > ?
                   OR ABS(a.pooled_group_loan_share - e.expected_pooled_group_loan_share) > ?
            ) AS mismatches,
            (
                SELECT COUNT(*)
                FROM (
                    SELECT DISTINCT field, expected_pooled_group, expected_pooled_group_loans
                    FROM expected
                )
                WHERE expected_pooled_group <> ? AND expected_pooled_group_loans < ?
            ) AS under_min_excl_nat,
            COALESCE(
                MAX(
                    GREATEST(
                        ABS(a.loan_share - e.loan_share),
                        ABS(a.balance_share - e.balance_share),
                        ABS(a.raw_value_loan_share - e.raw_value_loan_share),
                        ABS(a.pooled_group_loan_share - e.expected_pooled_group_loan_share)
                    )
                ),
                0.0
            ) AS max_share_diff
        FROM expected e
        FULL OUTER JOIN area_pooling a
          ON e.field = a.field
         AND e.property_state = a.property_state
         AND e.original_value = a.original_value
        """,
        [
            BLANK_LABEL,
            BLANK_LABEL,
            BLANK_LABEL,
            BLANK_LABEL,
            BLANK_LABEL,
            NON_METRO_MSA_CODE,
            MIN_AREA_LOANS,
            BLANK_LABEL,
            NON_METRO_MSA_CODE,
            MIN_AREA_LOANS,
            BLANK_LABEL,
            NATIONAL_REST_LABEL,
            MIN_AREA_LOANS,
            NATIONAL_REST_LABEL,
            SHARE_TOLERANCE,
            SHARE_TOLERANCE,
            SHARE_TOLERANCE,
            SHARE_TOLERANCE,
            NATIONAL_REST_LABEL,
            MIN_AREA_LOANS,
        ],
    ).fetchone()
    return int(row[0]), int(row[1]), int(row[2]), int(row[3]), float(row[4])


def run_checks(
    con,
    sample: bool,
    cutoff_date: date,
    pre_scan: dict,
    aggs: dict,
    area_summaries: dict[str, dict],
    checks: Checks,
) -> None:
    # Run whole-table, independent-recomputation, mapping, and pooling-threshold checks
    # Register every PASS/FAIL via checks.add and sample-only size warning via checks.warn
    checks.add(
        "loans_keys_non_null_unique",
        (
            pre_scan["loans_null_id"] == 0
            and pre_scan["loans_blank_quarter"] == 0
            and aggs["loans_dups"] == 0
        ),
        (
            f"loans={pre_scan['loans_total']:,}, null_id={pre_scan['loans_null_id']}, "
            f"blank_quarter={pre_scan['loans_blank_quarter']}, duplicate_ids={aggs['loans_dups']}"
        ),
    )

    checks.add(
        "loan_months_partitions_and_keys",
        (
            pre_scan["lm_blank_quarter"] == 0
            and pre_scan["lm_orphan_quarter"] == 0
            and pre_scan["lm_null_id"] == 0
            and pre_scan["lm_null_rp"] == 0
            and pre_scan["lm_cross_quarter_loans"] == 0
            and aggs["lm_within_quarter_dups"] == 0
        ),
        (
            f"rows={pre_scan['lm_total_rows']:,}, blank_q={pre_scan['lm_blank_quarter']}, "
            f"orphan_q={pre_scan['lm_orphan_quarter']}, null_id={pre_scan['lm_null_id']}, "
            f"null_rp={pre_scan['lm_null_rp']}, cross_q_loans={pre_scan['lm_cross_quarter_loans']}, "
            f"within_q_dups={aggs['lm_within_quarter_dups']}, post_cut_rows={pre_scan['lm_after_cut']}"
        ),
    )

    # Reconcile annual loan counts and UPB totals in seller_servicer_concentration directly against loans
    # Query loans independently by acquisition year for both seller and servicer rows
    conc_reconcile = con.execute(
        """
        WITH loans_by_yr AS (
            SELECT
                CAST(LEFT(acquisition_quarter, 4) AS INTEGER) AS yr,
                COUNT(*) AS n_loans,
                COALESCE(SUM(orig_upb), 0) AS sum_upb
            FROM loans
            GROUP BY 1
        )
        SELECT
            (SELECT COUNT(*) FROM seller_servicer_concentration) AS table_rows,
            (SELECT COUNT(*) FROM loans_by_yr) AS expected_years,
            COUNT(*) FILTER (
                WHERE c.loans <> l.n_loans OR c.orig_upb <> l.sum_upb
            ) AS mismatches
        FROM seller_servicer_concentration c
        FULL OUTER JOIN loans_by_yr l
          ON c.acquisition_year = l.yr
        """
    ).fetchone()
    checks.add(
        "concentration_reconciles_to_loans",
        (
            int(conc_reconcile[0]) == 2 * int(conc_reconcile[1])
            and int(conc_reconcile[2]) == 0
        ),
        (
            f"rows={int(conc_reconcile[0])} across {int(conc_reconcile[1])} years (x2 roles), "
            f"year_mismatches={int(conc_reconcile[2])}"
        ),
    )

    # Verify top-N share bounds (0-100%), monotonicity in N, share decomposition, and HHI bounds
    # Check every row in seller_servicer_concentration including the Cauchy-Schwarz HHI lower bound
    conc_rows = con.execute(
        """
        SELECT
            role, acquisition_year,
            top5_loan_share, top10_loan_share, top20_loan_share,
            top5_balance_share, top10_balance_share, top20_balance_share,
            hhi_balance, other_loan_share, blank_loan_share,
            other_balance_share, blank_balance_share, hhi_balance_named_only
        FROM seller_servicer_concentration
        ORDER BY role, acquisition_year
        """
    ).fetchall()
    bad_bounds = 0
    bad_monotonic = 0
    bad_hhi = 0
    for r in conc_rows:
        t5l, t10l, t20l, t5b, t10b, t20b, hhi, ol, bl, ob, bb, hhi_named = r[2:]
        shares = (t5l, t10l, t20l, t5b, t10b, t20b)
        if any(s < 0.0 or s > 1.0 + SHARE_TOLERANCE for s in shares):
            bad_bounds += 1
        if not (0.0 <= t5l <= t10l <= t20l <= 1.0 + SHARE_TOLERANCE):
            bad_monotonic += 1
        if not (0.0 <= t5b <= t10b <= t20b <= 1.0 + SHARE_TOLERANCE):
            bad_monotonic += 1
        if t20l + ol + bl > 1.0 + SHARE_TOLERANCE or t20b + ob + bb > 1.0 + SHARE_TOLERANCE:
            bad_bounds += 1
        if hhi < 0.0 or hhi > 1.0 + SHARE_TOLERANCE or hhi < (t5b ** 2) / 5.0 - 1e-12:
            bad_hhi += 1
        # Renormalising over named balance can only raise the index, and it stays within 0-1
        if hhi_named < hhi - 1e-12 or hhi_named > 1.0 + SHARE_TOLERANCE:
            bad_hhi += 1

    checks.add(
        "concentration_bounds_and_monotonic_top_n",
        bad_bounds == 0 and bad_monotonic == 0 and bad_hhi == 0,
        (
            f"rows_checked={len(conc_rows)}, bad_bounds={bad_bounds}, "
            f"non_monotonic={bad_monotonic}, bad_hhi={bad_hhi}"
        ),
    )

    conc_checked, conc_mismatches, conc_max_diff = independent_recheck_concentration(
        con, pre_scan["quarters"], cutoff_date
    )
    checks.add(
        "concentration_independent_recheck_all_years",
        conc_mismatches == 0,
        f"role_years_checked={conc_checked}, mismatches={conc_mismatches}, max_share_diff={conc_max_diff:.2e}",
    )

    # Independently join every loan in loans to area_pooling on (field, property_state, original_value)
    # Confirm 100% 1-to-1 mapping for both zip3 and msa across the entire loans table
    map_check = con.execute(
        """
        WITH msa_map AS (
            SELECT property_state, original_value, pooled_group
            FROM area_pooling
            WHERE field = 'msa'
        ),
        zip_map AS (
            SELECT property_state, original_value, pooled_group
            FROM area_pooling
            WHERE field = 'zip3'
        ),
        loan_links AS (
            SELECT
                l.loan_id,
                COUNT(m.pooled_group) AS msa_matches,
                COUNT(z.pooled_group) AS zip_matches
            FROM loans l
            LEFT JOIN msa_map m
              ON COALESCE(NULLIF(TRIM(l.property_state), ''), ?) = m.property_state
             AND COALESCE(NULLIF(TRIM(l.msa), ''), ?) = m.original_value
            LEFT JOIN zip_map z
              ON COALESCE(NULLIF(TRIM(l.property_state), ''), ?) = z.property_state
             AND COALESCE(NULLIF(TRIM(l.zip3), ''), ?) = z.original_value
            GROUP BY l.loan_id
        )
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE msa_matches <> 1),
            COUNT(*) FILTER (WHERE zip_matches <> 1)
        FROM loan_links
        """,
        [BLANK_LABEL, BLANK_LABEL, BLANK_LABEL, BLANK_LABEL],
    ).fetchone()
    checks.add(
        "area_pooling_every_loan_maps_uniquely",
        (
            int(map_check[0]) == pre_scan["loans_total"]
            and int(map_check[1]) == 0
            and int(map_check[2]) == 0
        ),
        (
            f"loans={int(map_check[0]):,}, bad_msa_maps={int(map_check[1])}, "
            f"bad_zip3_maps={int(map_check[2])}"
        ),
    )

    # Independently recompute both pooling stages from loans and compare every area_pooling row
    # Verify exact stage-1 state pooling, stage-2 national rest fallback, counts, UPB, and shares
    exp_rows, str_rows, pool_mismatches, under_min_excl_nat, pool_max_diff = (
        independent_recheck_area_pooling(con)
    )
    checks.add(
        "area_pooling_independent_rule_and_counts",
        exp_rows == str_rows and pool_mismatches == 0,
        (
            f"mappings_checked={exp_rows:,}, stored_rows={str_rows:,}, "
            f"mismatches={pool_mismatches}, max_share_diff={pool_max_diff:.2e}"
        ),
    )

    msa_sum = area_summaries["msa"]
    zip_sum = area_summaries["zip3"]
    pool_detail = (
        f"under_1000_excl_nat={under_min_excl_nat}; "
        f"msa_small_raw={msa_sum['small_raw_values_under_1000']}/{msa_sum['distinct_raw_values']} "
        f"({msa_sum['loans_in_small_raw_values_share']:.1%} loans), "
        f"zip3_small_raw={zip_sum['small_raw_values_under_1000']}/{zip_sum['distinct_raw_values']} "
        f"({zip_sum['loans_in_small_raw_values_share']:.1%} loans)"
    )
    if sample:
        checks.warn(
            "area_pooling_min_group_size_sample",
            f"sample mode report only: {pool_detail}",
        )
    else:
        checks.add(
            "area_pooling_min_group_size",
            under_min_excl_nat == 0,
            pool_detail,
        )

    checks.finish()


def export_csvs(
    con, area_summaries: dict[str, dict], output_dir: Path
) -> tuple[Path, Path, Path]:
    # Export seller_servicer_concentration.csv, area_pooling.csv, and area_pooling_summary.csv
    # Read validated DuckDB tables directly so CSVs match committed database state
    output_dir.mkdir(parents=True, exist_ok=True)

    conc_path = output_dir / "seller_servicer_concentration.csv"
    cur = con.execute(
        """
        SELECT *
        FROM seller_servicer_concentration
        ORDER BY role, acquisition_year
        """
    )
    with open(conc_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([d[0] for d in cur.description])
        writer.writerows(cur.fetchall())

    area_path = output_dir / "area_pooling.csv"
    cur = con.execute(
        """
        SELECT *
        FROM area_pooling
        ORDER BY field, pooled_group, property_state, original_value
        """
    )
    with open(area_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([d[0] for d in cur.description])
        writer.writerows(cur.fetchall())

    summary_path = output_dir / "area_pooling_summary.csv"
    headers = list(area_summaries["msa"].keys())
    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for field in ("msa", "zip3"):
            writer.writerow([area_summaries[field][h] for h in headers])

    return conc_path, area_path, summary_path


def place_direct_labels(
    ax,
    x_pos: float,
    items: list[tuple[float, str, str]],
    min_gap: float,
    y_min: float,
    y_max: float,
) -> None:
    # Place non-overlapping right-edge direct labels along a line chart
    # Sort labels vertically and nudge adjacent items apart to guarantee min_gap spacing
    ordered = sorted(items, key=lambda item: item[0])
    ys = [item[0] for item in ordered]
    for idx in range(1, len(ys)):
        if ys[idx] - ys[idx - 1] < min_gap:
            ys[idx] = ys[idx - 1] + min_gap
    if ys and ys[-1] > y_max:
        shift = ys[-1] - y_max
        ys = [y - shift for y in ys]
        for idx in range(len(ys) - 2, -1, -1):
            if ys[idx + 1] - ys[idx] < min_gap:
                ys[idx] = ys[idx + 1] - min_gap
    for (_, label, color), y_val in zip(ordered, ys):
        ax.text(
            x_pos,
            max(y_min, y_val),
            label,
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=color,
        )


def plot_seller_concentration(
    con, sample: bool, cut_month: str, output_dir: Path
) -> Path:
    # Render seller_concentration_by_year.png showing top-N balance shares and HHI across vintages
    # Plot named top-5/10/20 seller shares plus Other bucket on left and seller/servicer HHI on right
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "seller_concentration_by_year.png"

    seller_rows = con.execute(
        """
        SELECT
            acquisition_year,
            top5_balance_share * 100.0,
            top10_balance_share * 100.0,
            top20_balance_share * 100.0,
            other_balance_share * 100.0,
            hhi_balance
        FROM seller_servicer_concentration
        WHERE role = 'seller'
        ORDER BY acquisition_year
        """
    ).fetchall()

    servicer_rows = con.execute(
        """
        SELECT
            acquisition_year,
            hhi_balance,
            blank_balance_share * 100.0
        FROM seller_servicer_concentration
        WHERE role = 'servicer'
        ORDER BY acquisition_year
        """
    ).fetchall()

    years = [int(r[0]) for r in seller_rows]
    top5 = [float(r[1]) for r in seller_rows]
    top10 = [float(r[2]) for r in seller_rows]
    top20 = [float(r[3]) for r in seller_rows]
    other_pct = [float(r[4]) for r in seller_rows]
    seller_hhi = [float(r[5]) for r in seller_rows]
    servicer_hhi = [float(r[1]) for r in servicer_rows]

    peak_idx = max(range(len(years)), key=lambda i: top5[i])
    trough_idx = min(range(len(years)), key=lambda i: top5[i])
    peak_other_idx = max(range(len(years)), key=lambda i: other_pct[i])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0))
    fig.patch.set_facecolor("white")

    # Left panel: top 5, 10, 20 named seller shares and Fannie Mae Other residual share
    # Remove top and right spines and label each series directly on the right margin
    ax1.set_facecolor("white")
    c_top20 = "#1f4e78"
    c_top10 = "#2e75b6"
    c_top5 = "#c55a11"
    c_other = "#6b7280"

    ax1.plot(years, top20, color=c_top20, linewidth=2.1)
    ax1.plot(years, top10, color=c_top10, linewidth=2.1)
    ax1.plot(years, top5, color=c_top5, linewidth=2.4)
    ax1.plot(years, other_pct, color=c_other, linewidth=1.8, linestyle="--")

    ax1.scatter([years[peak_idx]], [top5[peak_idx]], color=c_top5, s=36, zorder=4)
    ax1.annotate(
        f"Peak top 5:\n{top5[peak_idx]:.1f}% ({years[peak_idx]})",
        xy=(years[peak_idx], top5[peak_idx]),
        xytext=(years[peak_idx] - 1.5, max(26.0, top5[peak_idx] - 18.0)),
        fontsize=8.2,
        fontweight="bold",
        color=c_top5,
        ha="center",
        arrowprops=dict(arrowstyle="-", color=c_top5, lw=0.8),
    )

    ax1.scatter([years[peak_other_idx]], [other_pct[peak_other_idx]], color=c_other, s=30, zorder=4)
    ax1.annotate(
        f"Other peak:\n{other_pct[peak_other_idx]:.1f}% ({years[peak_other_idx]})",
        xy=(years[peak_other_idx], other_pct[peak_other_idx]),
        xytext=(years[peak_other_idx] + 1.2, other_pct[peak_other_idx] + 11.0),
        fontsize=8.0,
        color="#374151",
        ha="center",
        arrowprops=dict(arrowstyle="-", color=c_other, lw=0.8),
    )

    last_x = years[-1] + 0.35
    place_direct_labels(
        ax1,
        last_x,
        [
            (top20[-1], f"Top 20 ({top20[-1]:.1f}%)", c_top20),
            (top10[-1], f"Top 10 ({top10[-1]:.1f}%)", c_top10),
            (other_pct[-1], f"Other <1% ({other_pct[-1]:.1f}%)", c_other),
            (top5[-1], f"Top 5 ({top5[-1]:.1f}%)", c_top5),
        ],
        min_gap=5.2,
        y_min=4.0,
        y_max=96.0,
    )

    ax1.set_title(
        "Share of Original UPB by Named Seller Tier (%)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        color="#1a1a1a",
        pad=8,
    )
    ax1.set_xlim(years[0] - 0.5, years[-1] + 5.8)
    ax1.set_ylim(0.0, 100.0)
    ax1.set_xticks(list(range(2000, 2026, 5)))
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="#eeeeee", linewidth=0.7)
    ax1.tick_params(labelsize=8.8, colors="#333333")

    # Right panel: named-entity balance HHI (0-1 scale) for sellers and latest servicers
    # Add a light unconcentrated threshold line at 0.15 and direct series labels
    ax2.set_facecolor("white")
    c_seller_hhi = "#c55a11"
    c_serv_hhi = "#1f77b4"

    ax2.plot(years, seller_hhi, color=c_seller_hhi, linewidth=2.3)
    ax2.plot(years, servicer_hhi, color=c_serv_hhi, linewidth=2.1, linestyle="-.")

    max_hhi = max(max(seller_hhi), max(servicer_hhi), 0.16)
    y_top = min(1.0, max(max_hhi * 1.28, 0.20))
    if y_top >= 0.15:
        ax2.axhline(0.15, color="#999999", linestyle=":", linewidth=1.0)
        ax2.text(
            years[-1],
            0.153,
            "Unconcentrated threshold (0.15)",
            fontsize=8.0,
            color="#666666",
            va="bottom",
            ha="right",
        )

    s_peak_i = max(range(len(years)), key=lambda i: seller_hhi[i])
    ax2.scatter([years[s_peak_i]], [seller_hhi[s_peak_i]], color=c_seller_hhi, s=34, zorder=4)
    ax2.annotate(
        f"Seller peak:\n{seller_hhi[s_peak_i]:.3f} ({years[s_peak_i]})",
        xy=(years[s_peak_i], seller_hhi[s_peak_i]),
        xytext=(years[s_peak_i], min(y_top * 0.90, seller_hhi[s_peak_i] + y_top * 0.18)),
        fontsize=8.2,
        fontweight="bold",
        color=c_seller_hhi,
        ha="center",
        arrowprops=dict(arrowstyle="-", color=c_seller_hhi, lw=0.8),
    )

    place_direct_labels(
        ax2,
        last_x,
        [
            (seller_hhi[-1], f"Sellers ({seller_hhi[-1]:.3f})", c_seller_hhi),
            (servicer_hhi[-1], f"Servicers ({servicer_hhi[-1]:.3f})", c_serv_hhi),
        ],
        min_gap=y_top * 0.08,
        y_min=0.005,
        y_max=y_top * 0.94,
    )

    ax2.set_title(
        "Named-Entity Balance HHI (0–1 Scale)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        color="#1a1a1a",
        pad=8,
    )
    ax2.set_xlim(years[0] - 0.5, years[-1] + 5.8)
    ax2.set_ylim(0.0, y_top)
    ax2.set_xticks(list(range(2000, 2026, 5)))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color="#eeeeee", linewidth=0.7)
    ax2.tick_params(labelsize=8.8, colors="#333333")

    mode_label = "sample" if sample else "full"
    fig.suptitle(
        f"Named top-5 seller balance share peaked at {top5[peak_idx]:.1f}% ({years[peak_idx]}) "
        f"before dropping to {top5[trough_idx]:.1f}% ({years[trough_idx]}) as smaller 'Other' lenders grew",
        fontsize=11.5,
        fontweight="bold",
        x=0.04,
        y=0.96,
        ha="left",
        color="#1a1a1a",
    )
    fig.text(
        0.04,
        0.915,
        f"Acquisition-year concentration of original UPB for named sellers and latest non-blank servicers up to {cut_month} ({mode_label} database)",
        fontsize=9.2,
        ha="left",
        color="#555555",
    )
    fig.subplots_adjust(left=0.06, right=0.96, top=0.82, bottom=0.10, wspace=0.20)
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    return png_path


def print_summary(
    sample: bool,
    pre_scan: dict,
    conc_rows: list[tuple],
    area_rows: list[tuple],
    area_summaries: dict[str, dict],
) -> None:
    # Print concise database mode, row counts, and concentration/pooling control totals
    # Surface key summary figures without dumping raw table rows
    mode = "sample" if sample else "full"
    msa_s = area_summaries["msa"]
    zip_s = area_summaries["zip3"]
    print(f"Database: {mode}")
    print(
        f"Control totals: quarters={len(pre_scan['quarters'])}, loans={pre_scan['loans_total']:,}, "
        f"orig_upb=${pre_scan['loans_total_upb']:,.2f}, loan_months={pre_scan['lm_total_rows']:,}, "
        f"concentration_rows={len(conc_rows)}, area_pooling_rows={len(area_rows):,}"
    )
    print(
        f"Area pooling summary: "
        f"msa_small={msa_s['small_raw_values_under_1000']}/{msa_s['distinct_raw_values']} "
        f"({msa_s['loans_in_small_raw_values']:,} loans, {msa_s['loans_in_small_raw_values_share']:.1%}; "
        f"pooled_groups={msa_s['final_pooled_groups']}), "
        f"zip3_small={zip_s['small_raw_values_under_1000']}/{zip_s['distinct_raw_values']} "
        f"({zip_s['loans_in_small_raw_values']:,} loans, {zip_s['loans_in_small_raw_values_share']:.1%}; "
        f"pooled_groups={zip_s['final_pooled_groups']})"
    )


def main() -> None:
    # Build seller_servicer_concentration and area_pooling, validate checks, and export outputs
    # Execute all database reads, table writes, checks, and run_log insert inside one transaction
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
            pre_scan = validate_whole_tables(con, cutoff_date)
            aggs = collect_quarter_aggregates(con, pre_scan["quarters"], cutoff_date)
            conc_rows = build_concentration_rows(
                aggs["seller_by_year"], aggs["servicer_by_year"]
            )
            msa_rows, msa_summary = pool_single_area_field(
                "msa",
                aggs["msa_counts"],
                pre_scan["loans_total"],
                pre_scan["loans_total_upb"],
            )
            zip3_rows, zip3_summary = pool_single_area_field(
                "zip3",
                aggs["zip3_counts"],
                pre_scan["loans_total"],
                pre_scan["loans_total_upb"],
            )
            area_rows = msa_rows + zip3_rows
            area_summaries = {"msa": msa_summary, "zip3": zip3_summary}

            write_tables(con, conc_rows, area_rows)
            print_summary(args.sample, pre_scan, conc_rows, area_rows, area_summaries)
            run_checks(
                con,
                args.sample,
                cutoff_date,
                pre_scan,
                aggs,
                area_summaries,
                checks,
            )
            record_run(con, "1.11a", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            # Roll back uncommitted table writes whenever a check fails or an error occurs
            # Keep the database clean so partial tables never persist on failure
            if not committed:
                con.execute("ROLLBACK")
        if not committed:
            sys.exit(1)

        conc_path, area_path, summary_path = export_csvs(con, area_summaries, output_dir)
        png_path = plot_seller_concentration(con, args.sample, cut_month, output_dir)
        print(f"Wrote {conc_path.relative_to(REPO_ROOT)}")
        print(f"Wrote {area_path.relative_to(REPO_ROOT)}")
        print(f"Wrote {summary_path.relative_to(REPO_ROOT)}")
        print(f"Wrote {png_path.relative_to(REPO_ROOT)}")
    finally:
        # Close the DuckDB connection cleanly so file locks are always released
        # Run close inside finally regardless of success or error
        con.close()


if __name__ == "__main__":
    main()
