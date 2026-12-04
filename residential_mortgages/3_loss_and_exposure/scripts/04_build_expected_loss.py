import argparse
from datetime import date
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
PD_DIR = REPO_ROOT / "residential_mortgages" / "2_probability_of_default"
for p in (str(REPO_ROOT), str(MODULE_DIR), str(PD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

import pd_common
from residential_mortgages.shared import (
    Checks,
    connect,
    record_run,
    regulatory_parameters,
    settings,
)

PYTHON_SPOT_CAP_PERF = 10_000
PYTHON_SPOT_CAP_DEF = 2_000


def parse_args() -> argparse.Namespace:
    # Choose whether to run expected loss and the ECL bridge on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 3.4 expected loss and IFRS 9 ECL bridge")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def compute_expected_loss_scalar(
    capital_pd: float,
    pit_pd: float,
    capital_lgd: float,
    pit_lgd: float,
    capital_ead: float,
    ifrs9_ead: float,
    note_rate_pct: float,
) -> dict[str, float]:
    # Compute regulatory EL, IFRS 9 12-month ECL proxy, and the four exact bridge steps for one loan
    # Apply 6-month discounting at contractual note_rate / 1200 and ordered parameter substitutions
    r_m = max(float(note_rate_pct), 0.0) / 1200.0
    df = (1.0 + r_m) ** (-6)
    reg_el = capital_pd * capital_lgd * capital_ead
    step_pd = (pit_pd - capital_pd) * capital_lgd * capital_ead
    step_lgd = pit_pd * (pit_lgd - capital_lgd) * capital_ead
    step_ead = pit_pd * pit_lgd * (ifrs9_ead - capital_ead)
    step_disc = pit_pd * pit_lgd * ifrs9_ead * (df - 1.0)
    ecl_proxy = pit_pd * pit_lgd * ifrs9_ead * df
    return {
        "discount_factor": df,
        "regulatory_el": reg_el,
        "step_pd": step_pd,
        "step_lgd": step_lgd,
        "step_ead": step_ead,
        "step_disc": step_disc,
        "ifrs9_ecl_proxy": ecl_proxy,
        "ecl_minus_el": ecl_proxy - reg_el,
    }


def test_el_and_bridge_known() -> tuple[bool, str]:
    # Verify regulatory EL, defaulted-loan treatment, ECL proxy, and bridge additivity on three loans
    # Check performing loan, defaulted D-grade loan (PD=1, capital_lgd=pit_lgd), and zero-EAD loan
    perf = compute_expected_loss_scalar(
        capital_pd=0.02,
        pit_pd=0.01,
        capital_lgd=0.25,
        pit_lgd=0.10,
        capital_ead=105_000.0,
        ifrs9_ead=100_000.0,
        note_rate_pct=6.0,
    )
    d_loan = compute_expected_loss_scalar(
        capital_pd=1.0,
        pit_pd=1.0,
        capital_lgd=0.30,
        pit_lgd=0.30,
        capital_ead=200_000.0,
        ifrs9_ead=200_000.0,
        note_rate_pct=6.0,
    )
    zero_loan = compute_expected_loss_scalar(
        capital_pd=0.05,
        pit_pd=0.03,
        capital_lgd=0.05,
        pit_lgd=0.0,
        capital_ead=0.0,
        ifrs9_ead=0.0,
        note_rate_pct=5.0,
    )

    exp_df = 1.005 ** (-6)
    exp_perf_el = 0.02 * 0.25 * 105_000.0
    exp_perf_ecl = 0.01 * 0.10 * 100_000.0 * exp_df
    exp_d_el = 1.0 * 0.30 * 200_000.0
    exp_d_ecl = 1.0 * 0.30 * 200_000.0 * exp_df

    perf_sum = perf["regulatory_el"] + perf["step_pd"] + perf["step_lgd"] + perf["step_ead"] + perf["step_disc"]
    d_sum = d_loan["regulatory_el"] + d_loan["step_pd"] + d_loan["step_lgd"] + d_loan["step_ead"] + d_loan["step_disc"]
    tot_el = perf["regulatory_el"] + d_loan["regulatory_el"] + zero_loan["regulatory_el"]
    tot_ecl = perf["ifrs9_ecl_proxy"] + d_loan["ifrs9_ecl_proxy"] + zero_loan["ifrs9_ecl_proxy"]

    ok = (
        abs(perf["regulatory_el"] - exp_perf_el) < 1e-10
        and abs(perf["ifrs9_ecl_proxy"] - exp_perf_ecl) < 1e-10
        and abs(perf_sum - perf["ifrs9_ecl_proxy"]) < 1e-10
        and abs(d_loan["regulatory_el"] - exp_d_el) < 1e-10
        and abs(d_loan["ifrs9_ecl_proxy"] - exp_d_ecl) < 1e-10
        and abs(d_loan["step_pd"]) < 1e-12
        and abs(d_loan["step_lgd"]) < 1e-12
        and abs(d_loan["step_ead"]) < 1e-12
        and abs(d_sum - d_loan["ifrs9_ecl_proxy"]) < 1e-10
        and abs(zero_loan["regulatory_el"]) < 1e-12
        and abs(zero_loan["ifrs9_ecl_proxy"]) < 1e-12
        and tot_ecl - tot_el < 0.0
    )
    return ok, f"perf_el={perf['regulatory_el']:.2f}, perf_ecl={perf['ifrs9_ecl_proxy']:.2f}, d_el={d_loan['regulatory_el']:.2f}, diff={tot_ecl - tot_el:+.2f}"


def build_cure_linear_pit_sql(terms: dict[str, float]) -> str:
    # Compile the Stage 1 PIT cure linear predictor SQL for defaulted snapshot rows
    # Match Step 3.3 unstressed specification using current LTV, snapshot era, and state HPI change
    if "intercept" not in terms:
        raise ValueError("lgd_model_terms missing kept intercept for stage1_cure")
    parts = [repr(float(terms["intercept"]))]
    term_sql = {
        "ltv_ratio": "(COALESCE(b.current_ltv_known, 0.0)::DOUBLE / 100.0)",
        "months_behind_at_default": "COALESCE(b.months_behind, 0)::DOUBLE",
        "is_restructuring": "0.0",
        "hpi_chg_12m": "COALESCE(hchg.hpi_chg_12m, 0.0)",
        "era_crisis": "(YEAR(b.snapshot_month) BETWEEN 2007 AND 2009)::DOUBLE",
        "era_pandemic": "(YEAR(b.snapshot_month) IN (2020, 2021))::DOUBLE",
        "era_boom": "(YEAR(b.snapshot_month) BETWEEN 2004 AND 2006)::DOUBLE",
        "era_early2000s": "(YEAR(b.snapshot_month) BETWEEN 2000 AND 2003)::DOUBLE",
        "occ_I": "(b.occupancy = 'investor')::DOUBLE",
        "occ_S": "(b.occupancy = 'second home')::DOUBLE",
        "purp_C": "(b.loan_purpose = 'cash-out refinance')::DOUBLE",
        "purp_R": "(b.loan_purpose = 'rate-term refinance')::DOUBLE",
    }
    for term_name, coef in terms.items():
        if term_name == "intercept":
            continue
        if term_name not in term_sql:
            raise ValueError(f"Unsupported stage1_cure term in lgd_model_terms: {term_name}")
        parts.append(f"({repr(float(coef))} * ({term_sql[term_name]}))")
    return " + ".join(parts)


def component_segmentation_flags(con) -> tuple[bool, bool]:
    # Determine whether lgd_components uses occupancy-specific medians or pooled medians for scoring
    # Inspect used_for_scoring segments for forced_sale_discount and costs_over_ead
    fsd_segs = {
        r[0]
        for r in con.execute(
            "SELECT segment FROM lgd_components WHERE parameter = 'forced_sale_discount' AND used_for_scoring"
        ).fetchall()
    }
    cost_segs = {
        r[0]
        for r in con.execute(
            "SELECT segment FROM lgd_components WHERE parameter = 'costs_over_ead' AND used_for_scoring"
        ).fetchall()
    }
    return ("pooled" not in fsd_segs), ("pooled" not in cost_segs)


def expected_loss_source_sql(
    cut_date: date,
    terms: dict[str, float],
    fsd_by_occ: bool,
    cost_by_occ: bool,
) -> str:
    # Build the source SQL query producing loan-level EL and IFRS 9 ECL proxy across all Decembers
    # Combine performing loans from pd_final/loan_lgd/loan_ead with defaulted D-grade loans from rating_grades
    eta_pit_sql = build_cure_linear_pit_sql(terms)
    fsd_seg_expr = "b.occupancy" if fsd_by_occ else "'pooled'"
    cost_seg_expr = "b.occupancy" if cost_by_occ else "'pooled'"

    return f"""
        WITH dec_dates AS (
            SELECT DISTINCT snapshot_month
            FROM book_snapshots
            WHERE MONTH(snapshot_month) = 12
              AND snapshot_month <= DATE '{cut_date}'
        ),
        idx_states AS (
            SELECT DISTINCT state
            FROM state_house_prices_monthly
        ),
        state_hpi_chg AS (
            SELECT h1.state,
                   dd.snapshot_month,
                   (h1.house_price_index_known_sa / NULLIF(h13.house_price_index_known_sa, 0.0) - 1.0)::DOUBLE AS hpi_chg_12m
            FROM dec_dates dd
            JOIN state_house_prices_monthly h1
              ON h1.period = dd.snapshot_month - INTERVAL 1 MONTH
            LEFT JOIN state_house_prices_monthly h13
              ON h13.state = h1.state
             AND h13.period = dd.snapshot_month - INTERVAL 13 MONTH
        ),
        fsd_pool AS (
            SELECT value AS val
            FROM lgd_components
            WHERE parameter = 'forced_sale_discount' AND segment = 'pooled'
        ),
        cost_pool AS (
            SELECT value AS val
            FROM lgd_components
            WHERE parameter = 'costs_over_ead' AND segment = 'pooled'
        ),
        performing_loans AS (
            SELECT p.snapshot_month,
                   p.loan_id,
                   p.grade,
                   FALSE AS is_defaulted,
                   b.balance::DOUBLE AS balance,
                   COALESCE(GREATEST(b.note_rate::DOUBLE, 0.0), 0.0) AS note_rate,
                   POWER(1.0 + COALESCE(GREATEST(b.note_rate::DOUBLE, 0.0), 0.0) / 1200.0, -6) AS discount_factor,
                   p.capital_pd::DOUBLE AS capital_pd,
                   p.pit_pd::DOUBLE AS pit_pd,
                   l.capital_lgd::DOUBLE AS capital_lgd,
                   l.pit_lgd::DOUBLE AS pit_lgd,
                   e.capital_ead::DOUBLE AS capital_ead,
                   e.ifrs9_ead::DOUBLE AS ifrs9_ead
            FROM pd_final p
            JOIN loan_lgd l
              ON l.snapshot_month = p.snapshot_month
             AND l.loan_id = p.loan_id
            JOIN loan_ead e
              ON e.snapshot_month = p.snapshot_month
             AND e.loan_id = p.loan_id
            JOIN book_snapshots b
              ON b.snapshot_month = p.snapshot_month
             AND b.loan_id = p.loan_id
            WHERE MONTH(p.snapshot_month) = 12
              AND p.snapshot_month <= DATE '{cut_date}'
        ),
        defaulted_base AS (
            SELECT r.snapshot_month,
                   r.loan_id,
                   'D' AS grade,
                   TRUE AS is_defaulted,
                   GREATEST(b.balance::DOUBLE, 0.0) AS balance,
                   COALESCE(GREATEST(b.note_rate::DOUBLE, 0.0), 0.0) AS note_rate,
                   POWER(1.0 + COALESCE(GREATEST(b.note_rate::DOUBLE, 0.0), 0.0) / 1200.0, -6) AS discount_factor,
                   1.0::DOUBLE AS capital_pd,
                   1.0::DOUBLE AS pit_pd,
                   GREATEST(b.balance::DOUBLE, 0.0) AS ead,
                   CASE
                       WHEN b.balance > 0.0 AND b.current_ltv_known > 0.0
                           THEN 100.0 * b.balance::DOUBLE / b.current_ltv_known::DOUBLE
                       ELSE 0.0
                   END AS known_property_value,
                   COALESCE(fsd_seg.value, fp.val) AS forced_sale_discount,
                   COALESCE(cost_seg.value, cp.val) AS costs_over_ead,
                   1.0 - 1.0 / (1.0 + EXP(-GREATEST(LEAST({eta_pit_sql}, 500.0), -500.0))) AS p_no_cure_pit
            FROM rating_grades r
            JOIN book_snapshots b
              ON b.snapshot_month = r.snapshot_month
             AND b.loan_id = r.loan_id
            CROSS JOIN fsd_pool fp
            CROSS JOIN cost_pool cp
            LEFT JOIN idx_states ist
              ON ist.state = b.property_state
            LEFT JOIN state_hpi_chg hchg
              ON hchg.state = COALESCE(ist.state, 'US')
             AND hchg.snapshot_month = b.snapshot_month
            LEFT JOIN lgd_components fsd_seg
              ON fsd_seg.parameter = 'forced_sale_discount'
             AND fsd_seg.segment = {fsd_seg_expr}
             AND fsd_seg.used_for_scoring
            LEFT JOIN lgd_components cost_seg
              ON cost_seg.parameter = 'costs_over_ead'
             AND cost_seg.segment = {cost_seg_expr}
             AND cost_seg.used_for_scoring
            WHERE r.grade = 'D'
              AND MONTH(r.snapshot_month) = 12
              AND r.snapshot_month <= DATE '{cut_date}'
        ),
        defaulted_loans AS (
            SELECT snapshot_month,
                   loan_id,
                   grade,
                   is_defaulted,
                   balance,
                   note_rate,
                   discount_factor,
                   capital_pd,
                   pit_pd,
                   CASE
                       WHEN ead <= 0.0 THEN 0.0
                       ELSE LEAST(
                           1.0,
                           GREATEST(
                               0.0,
                               p_no_cure_pit * GREATEST(
                                   0.0,
                                   1.0 - known_property_value * (1.0 - forced_sale_discount) / ead + costs_over_ead
                               )
                           )
                       )
                   END AS capital_lgd,
                   CASE
                       WHEN ead <= 0.0 THEN 0.0
                       ELSE LEAST(
                           1.0,
                           GREATEST(
                               0.0,
                               p_no_cure_pit * GREATEST(
                                   0.0,
                                   1.0 - known_property_value * (1.0 - forced_sale_discount) / ead + costs_over_ead
                               )
                           )
                       )
                   END AS pit_lgd,
                   ead AS capital_ead,
                   ead AS ifrs9_ead
            FROM defaulted_base
        ),
        combined AS (
            SELECT * FROM performing_loans
            UNION ALL
            SELECT * FROM defaulted_loans
        )
        SELECT snapshot_month,
               loan_id,
               grade,
               is_defaulted,
               balance,
               note_rate,
               discount_factor,
               capital_pd,
               pit_pd,
               capital_lgd,
               pit_lgd,
               capital_ead,
               ifrs9_ead,
               capital_pd * capital_lgd * capital_ead AS regulatory_el,
               pit_pd * pit_lgd * ifrs9_ead * discount_factor AS ifrs9_ecl_proxy
        FROM combined
    """


def build_tables(
    con,
    cut_date: date,
    latest_dec: date,
    terms: dict[str, float],
    fsd_by_occ: bool,
    cost_by_occ: bool,
) -> None:
    # Materialise expected_loss, el_ecl_bridge, and el_summary inside DuckDB SQL
    # Aggregate bridge steps and grade/portfolio summaries directly from expected_loss
    src_sql = expected_loss_source_sql(cut_date, terms, fsd_by_occ, cost_by_occ)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE expected_loss AS
        {src_sql}
        ORDER BY snapshot_month, loan_id
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE el_ecl_bridge AS
        WITH per_dec AS (
            SELECT snapshot_month,
                   SUM(regulatory_el) AS regulatory_el,
                   SUM((pit_pd - capital_pd) * capital_lgd * capital_ead) AS step_pd,
                   SUM(pit_pd * (pit_lgd - capital_lgd) * capital_ead) AS step_lgd,
                   SUM(pit_pd * pit_lgd * (ifrs9_ead - capital_ead)) AS step_ead,
                   SUM(pit_pd * pit_lgd * ifrs9_ead * (discount_factor - 1.0)) AS step_disc,
                   SUM(ifrs9_ecl_proxy) AS ifrs9_ecl_proxy
            FROM expected_loss
            GROUP BY snapshot_month
        ),
        steps AS (
            SELECT snapshot_month, 1 AS step_order, 'regulatory_el' AS step, 'Regulatory EL' AS step_label, 'start' AS step_type,
                   regulatory_el AS amount, regulatory_el AS running_total, regulatory_el AS base_el
            FROM per_dec
            UNION ALL
            SELECT snapshot_month, 2, 'pd_capital_to_pit', 'PD: capital to PIT', 'delta',
                   step_pd, regulatory_el + step_pd, regulatory_el
            FROM per_dec
            UNION ALL
            SELECT snapshot_month, 3, 'lgd_capital_to_pit', 'LGD: capital to PIT', 'delta',
                   step_lgd, regulatory_el + step_pd + step_lgd, regulatory_el
            FROM per_dec
            UNION ALL
            SELECT snapshot_month, 4, 'ead_capital_to_ifrs9', 'EAD: capital to IFRS 9', 'delta',
                   step_ead, regulatory_el + step_pd + step_lgd + step_ead, regulatory_el
            FROM per_dec
            UNION ALL
            SELECT snapshot_month, 5, 'discounting_half_year', 'Half-year discounting', 'delta',
                   step_disc, regulatory_el + step_pd + step_lgd + step_ead + step_disc, regulatory_el
            FROM per_dec
            UNION ALL
            SELECT snapshot_month, 6, 'ifrs9_ecl_proxy', 'IFRS 9 12m ECL proxy', 'end',
                   ifrs9_ecl_proxy, ifrs9_ecl_proxy, regulatory_el
            FROM per_dec
        )
        SELECT snapshot_month,
               step_order::INTEGER AS step_order,
               step,
               step_label,
               step_type,
               amount::DOUBLE AS amount,
               running_total::DOUBLE AS running_total,
               (amount / NULLIF(base_el, 0.0))::DOUBLE AS pct_of_regulatory_el,
               (snapshot_month = DATE '{latest_dec}') AS is_latest_december
        FROM steps
        ORDER BY snapshot_month, step_order
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE el_summary AS
        WITH port AS (
            SELECT 'portfolio' AS summary_level,
                   snapshot_month,
                   'ALL' AS grade,
                   0::INTEGER AS grade_order,
                   COUNT(*)::BIGINT AS loans,
                   COUNT(*) FILTER (WHERE NOT is_defaulted)::BIGINT AS performing_loans,
                   COUNT(*) FILTER (WHERE is_defaulted)::BIGINT AS defaulted_loans,
                   SUM(balance) AS balance,
                   SUM(capital_ead) AS capital_ead,
                   SUM(ifrs9_ead) AS ifrs9_ead,
                   SUM(regulatory_el) AS regulatory_el,
                   SUM(ifrs9_ecl_proxy) AS ifrs9_ecl_proxy
            FROM expected_loss
            GROUP BY snapshot_month
        ),
        by_grade AS (
            SELECT 'grade' AS summary_level,
                   e.snapshot_month,
                   e.grade,
                   COALESCE(m.grade_order, CASE WHEN e.grade = 'D' THEN 16 ELSE 99 END)::INTEGER AS grade_order,
                   COUNT(*)::BIGINT AS loans,
                   COUNT(*) FILTER (WHERE NOT e.is_defaulted)::BIGINT AS performing_loans,
                   COUNT(*) FILTER (WHERE e.is_defaulted)::BIGINT AS defaulted_loans,
                   SUM(e.balance) AS balance,
                   SUM(e.capital_ead) AS capital_ead,
                   SUM(e.ifrs9_ead) AS ifrs9_ead,
                   SUM(e.regulatory_el) AS regulatory_el,
                   SUM(e.ifrs9_ecl_proxy) AS ifrs9_ecl_proxy
            FROM expected_loss e
            LEFT JOIN master_rating_scale m
              ON m.grade = e.grade
            GROUP BY e.snapshot_month, e.grade, m.grade_order
        ),
        unioned AS (
            SELECT * FROM port
            UNION ALL
            SELECT * FROM by_grade
        )
        SELECT summary_level,
               snapshot_month,
               grade,
               grade_order,
               loans,
               performing_loans,
               defaulted_loans,
               balance,
               capital_ead,
               ifrs9_ead,
               regulatory_el,
               regulatory_el / NULLIF(capital_ead, 0.0) AS el_rate,
               ifrs9_ecl_proxy,
               ifrs9_ecl_proxy / NULLIF(ifrs9_ead, 0.0) AS ecl_rate,
               (ifrs9_ecl_proxy - regulatory_el) AS ecl_minus_el,
               CASE
                   WHEN (ifrs9_ecl_proxy - regulatory_el) < -1e-9 THEN 'shortfall'
                   WHEN (ifrs9_ecl_proxy - regulatory_el) > 1e-9 THEN 'excess'
                   ELSE 'matched'
               END AS provisions_position,
               (snapshot_month = DATE '{latest_dec}') AS is_latest_december
        FROM unioned
        ORDER BY snapshot_month, summary_level DESC, grade_order
        """
    )


def run_checks(
    con,
    checks: Checks,
    sample: bool,
    cut_date: date,
    latest_dec: date,
    pd_floor: float,
    lgd_floor: float,
    terms: dict[str, float],
    fsd_by_occ: bool,
    cost_by_occ: bool,
) -> None:
    # Run independent key-parity, invariant, SQL, Python, bridge, and grade-sum checks inside one transaction
    # Validate every rule from CRE35, CRE36, and Step 3.4 before COMMIT
    ok_self, detail_self = test_el_and_bridge_known()
    checks.add("self_test_el_and_bridge_formula", ok_self, detail_self)

    # Check 2: Performing keys match pd_final, loan_lgd, and loan_ead both ways for every December
    perf_parity = con.execute(
        f"""
        WITH el_perf AS (
            SELECT snapshot_month, loan_id FROM expected_loss WHERE NOT is_defaulted
        ),
        pf AS (
            SELECT snapshot_month, loan_id FROM pd_final
            WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut_date}'
        ),
        lg AS (
            SELECT snapshot_month, loan_id FROM loan_lgd
            WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut_date}'
        ),
        ea AS (
            SELECT snapshot_month, loan_id FROM loan_ead
            WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut_date}'
        )
        SELECT (SELECT COUNT(*) FROM (SELECT snapshot_month, loan_id FROM expected_loss GROUP BY 1, 2 HAVING COUNT(*) > 1)),
               (SELECT COUNT(*) FROM el_perf),
               (SELECT COUNT(*) FROM pf),
               (SELECT COUNT(*) FROM lg),
               (SELECT COUNT(*) FROM ea),
               (SELECT COUNT(*) FROM pf ANTI JOIN el_perf USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM el_perf ANTI JOIN pf USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM lg ANTI JOIN el_perf USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM el_perf ANTI JOIN lg USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM ea ANTI JOIN el_perf USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM el_perf ANTI JOIN ea USING (snapshot_month, loan_id))
        """
    ).fetchone()
    perf_ok = int(perf_parity[0]) == 0 and int(perf_parity[1]) == int(perf_parity[2]) == int(perf_parity[3]) == int(perf_parity[4]) and all(
        int(v) == 0 for v in perf_parity[5:]
    )
    checks.add(
        "performing_keys_match_pd_lgd_ead_decembers",
        perf_ok,
        f"el_perf={int(perf_parity[1]):,}, pd_final={int(perf_parity[2]):,}, loan_lgd={int(perf_parity[3]):,}, "
        f"loan_ead={int(perf_parity[4]):,}, dup_keys={perf_parity[0]}, max_anti={max(int(v) for v in perf_parity[5:])}",
    )

    # Check 3: All keys (performing + grade D) match rating_grades and book_snapshots default status for every December
    grade_parity = con.execute(
        f"""
        WITH rg AS (
            SELECT snapshot_month, loan_id, grade
            FROM rating_grades
            WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut_date}'
        )
        SELECT (SELECT COUNT(*) FROM expected_loss),
               (SELECT COUNT(*) FROM rg),
               (SELECT COUNT(*) FROM rg ANTI JOIN expected_loss USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM expected_loss ANTI JOIN rg USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM expected_loss e JOIN rg USING (snapshot_month, loan_id) WHERE e.grade IS DISTINCT FROM rg.grade),
               (
                   SELECT COUNT(*)
                   FROM expected_loss e
                   JOIN book_snapshots b USING (snapshot_month, loan_id)
                   WHERE e.is_defaulted <> (b.default_status_adjusted IN ('in_default', 'in_probation'))
               )
        """
    ).fetchone()
    checks.add(
        "all_keys_match_rating_grades_decembers",
        int(grade_parity[0]) == int(grade_parity[1]) and all(int(v) == 0 for v in grade_parity[2:]),
        f"expected_loss={int(grade_parity[0]):,}, rating_grades={int(grade_parity[1]):,}, "
        f"missing={grade_parity[2]}, extra={grade_parity[3]}, grade_mismatch={grade_parity[4]}, status_mismatch={grade_parity[5]}",
    )

    # Check 4: Bounds and invariants (EL >= 0, EL <= capital_ead, ECL >= 0, ECL <= ifrs9_ead, finite rates)
    bad = con.execute(
        f"""
        SELECT COUNT(*) FILTER (
                   WHERE capital_pd IS NULL OR NOT ISFINITE(capital_pd) OR capital_pd < 0.0 OR capital_pd > 1.0
                      OR pit_pd IS NULL OR NOT ISFINITE(pit_pd) OR pit_pd < 0.0 OR pit_pd > 1.0
                      OR (NOT is_defaulted AND capital_pd < {repr(float(pd_floor))} - 1e-12)
                      OR (is_defaulted AND (ABS(capital_pd - 1.0) > 1e-12 OR ABS(pit_pd - 1.0) > 1e-12))
               ),
               COUNT(*) FILTER (
                   WHERE capital_lgd IS NULL OR NOT ISFINITE(capital_lgd) OR capital_lgd < 0.0 OR capital_lgd > 1.0
                      OR pit_lgd IS NULL OR NOT ISFINITE(pit_lgd) OR pit_lgd < 0.0 OR pit_lgd > 1.0
                      OR (NOT is_defaulted AND capital_lgd < {repr(float(lgd_floor))} - 1e-12)
                      OR (is_defaulted AND ABS(capital_lgd - pit_lgd) > 1e-12)
               ),
               COUNT(*) FILTER (
                   WHERE capital_ead IS NULL OR NOT ISFINITE(capital_ead) OR capital_ead < 0.0
                      OR ifrs9_ead IS NULL OR NOT ISFINITE(ifrs9_ead) OR ifrs9_ead < 0.0
                      OR discount_factor IS NULL OR NOT ISFINITE(discount_factor) OR discount_factor <= 0.0 OR discount_factor > 1.0
               ),
               COUNT(*) FILTER (
                   WHERE regulatory_el IS NULL OR NOT ISFINITE(regulatory_el)
                      OR regulatory_el < 0.0 OR regulatory_el > capital_ead + 1e-9
               ),
               COUNT(*) FILTER (
                   WHERE ifrs9_ecl_proxy IS NULL OR NOT ISFINITE(ifrs9_ecl_proxy)
                      OR ifrs9_ecl_proxy < 0.0 OR ifrs9_ecl_proxy > ifrs9_ead + 1e-9
               ),
               COUNT(*)
        FROM expected_loss
        """
    ).fetchone()
    checks.add(
        "expected_loss_bounds_and_invariants",
        all(int(v) == 0 for v in bad[:5]),
        f"checked={int(bad[5]):,}, bad_pd={bad[0]}, bad_lgd={bad[1]}, bad_ead_df={bad[2]}, "
        f"bad_el={bad[3]}, bad_ecl={bad[4]}",
    )

    # Check 5: Recompute EL and ECL proxy in SQL a second way directly from source tables
    eta_pit_sql = build_cure_linear_pit_sql(terms)
    fsd_seg_expr = "b.occupancy" if fsd_by_occ else "'pooled'"
    cost_seg_expr = "b.occupancy" if cost_by_occ else "'pooled'"
    second_sql = f"""
        WITH dec_dates AS (
            SELECT DISTINCT snapshot_month FROM book_snapshots
            WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut_date}'
        ),
        idx_states AS (
            SELECT DISTINCT state FROM state_house_prices_monthly
        ),
        state_hpi_chg AS (
            SELECT h1.state, dd.snapshot_month,
                   (h1.house_price_index_known_sa / NULLIF(h13.house_price_index_known_sa, 0.0) - 1.0)::DOUBLE AS hpi_chg_12m
            FROM dec_dates dd
            JOIN state_house_prices_monthly h1 ON h1.period = dd.snapshot_month - INTERVAL 1 MONTH
            LEFT JOIN state_house_prices_monthly h13 ON h13.state = h1.state AND h13.period = dd.snapshot_month - INTERVAL 13 MONTH
        ),
        fsd_pool AS (SELECT value AS val FROM lgd_components WHERE parameter = 'forced_sale_discount' AND segment = 'pooled'),
        cost_pool AS (SELECT value AS val FROM lgd_components WHERE parameter = 'costs_over_ead' AND segment = 'pooled'),
        rows_raw AS (
            SELECT p.snapshot_month,
                   p.grade,
                   e.capital_ead::DOUBLE AS capital_ead,
                   e.ifrs9_ead::DOUBLE AS ifrs9_ead,
                   (p.capital_pd::DOUBLE * l.capital_lgd::DOUBLE * e.capital_ead::DOUBLE) AS reg_el,
                   (p.pit_pd::DOUBLE * l.pit_lgd::DOUBLE * e.ifrs9_ead::DOUBLE * POWER(1.0 + COALESCE(GREATEST(b.note_rate::DOUBLE, 0.0), 0.0) / 1200.0, -6)) AS ecl_proxy
            FROM pd_final p
            JOIN loan_lgd l USING (snapshot_month, loan_id)
            JOIN loan_ead e USING (snapshot_month, loan_id)
            JOIN book_snapshots b USING (snapshot_month, loan_id)
            WHERE MONTH(p.snapshot_month) = 12 AND p.snapshot_month <= DATE '{cut_date}'
            UNION ALL
            SELECT r.snapshot_month,
                   'D' AS grade,
                   GREATEST(b.balance::DOUBLE, 0.0) AS capital_ead,
                   GREATEST(b.balance::DOUBLE, 0.0) AS ifrs9_ead,
                   CASE WHEN b.balance <= 0.0 THEN 0.0
                        ELSE GREATEST(b.balance::DOUBLE, 0.0) * LEAST(1.0, GREATEST(0.0,
                            (1.0 - 1.0 / (1.0 + EXP(-GREATEST(LEAST({eta_pit_sql}, 500.0), -500.0))))
                            * GREATEST(0.0, 1.0 - (CASE WHEN b.current_ltv_known > 0.0 THEN 100.0 * b.balance::DOUBLE / b.current_ltv_known::DOUBLE ELSE 0.0 END) * (1.0 - COALESCE(fsd_seg.value, fp.val)) / GREATEST(b.balance::DOUBLE, 1e-12) + COALESCE(cost_seg.value, cp.val))
                        ))
                   END AS reg_el,
                   CASE WHEN b.balance <= 0.0 THEN 0.0
                        ELSE GREATEST(b.balance::DOUBLE, 0.0) * LEAST(1.0, GREATEST(0.0,
                            (1.0 - 1.0 / (1.0 + EXP(-GREATEST(LEAST({eta_pit_sql}, 500.0), -500.0))))
                            * GREATEST(0.0, 1.0 - (CASE WHEN b.current_ltv_known > 0.0 THEN 100.0 * b.balance::DOUBLE / b.current_ltv_known::DOUBLE ELSE 0.0 END) * (1.0 - COALESCE(fsd_seg.value, fp.val)) / GREATEST(b.balance::DOUBLE, 1e-12) + COALESCE(cost_seg.value, cp.val))
                        )) * POWER(1.0 + COALESCE(GREATEST(b.note_rate::DOUBLE, 0.0), 0.0) / 1200.0, -6)
                   END AS ecl_proxy
            FROM rating_grades r
            JOIN book_snapshots b USING (snapshot_month, loan_id)
            CROSS JOIN fsd_pool fp
            CROSS JOIN cost_pool cp
            LEFT JOIN idx_states ist ON ist.state = b.property_state
            LEFT JOIN state_hpi_chg hchg ON hchg.state = COALESCE(ist.state, 'US') AND hchg.snapshot_month = b.snapshot_month
            LEFT JOIN lgd_components fsd_seg ON fsd_seg.parameter = 'forced_sale_discount' AND fsd_seg.segment = {fsd_seg_expr} AND fsd_seg.used_for_scoring
            LEFT JOIN lgd_components cost_seg ON cost_seg.parameter = 'costs_over_ead' AND cost_seg.segment = {cost_seg_expr} AND cost_seg.used_for_scoring
            WHERE r.grade = 'D' AND MONTH(r.snapshot_month) = 12 AND r.snapshot_month <= DATE '{cut_date}'
        )
        SELECT snapshot_month,
               grade,
               COUNT(*)::DOUBLE AS rows,
               SUM(capital_ead) AS sum_capital_ead,
               SUM(ifrs9_ead) AS sum_ifrs9_ead,
               SUM(reg_el) AS sum_regulatory_el,
               SUM(ecl_proxy) AS sum_ifrs9_ecl_proxy
        FROM rows_raw
        GROUP BY snapshot_month, grade
    """
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "expected_loss_sql_recompute",
        """
        SELECT snapshot_month,
               grade,
               COUNT(*)::DOUBLE AS rows,
               SUM(capital_ead) AS sum_capital_ead,
               SUM(ifrs9_ead) AS sum_ifrs9_ead,
               SUM(regulatory_el) AS sum_regulatory_el,
               SUM(ifrs9_ecl_proxy) AS sum_ifrs9_ecl_proxy
        FROM expected_loss
        GROUP BY snapshot_month, grade
        """,
        second_sql,
        keys=["snapshot_month", "grade"],
        values=["rows", "sum_capital_ead", "sum_ifrs9_ead", "sum_regulatory_el", "sum_ifrs9_ecl_proxy"],
        rel_tol=1e-9,
        abs_tol=1e-6,
    )

    # Check 6: Recompute EL, ECL proxy, and D-grade PIT LGD in Python for all sample rows or a hash-random full sample
    if sample:
        spot_where_perf = "WHERE NOT el.is_defaulted"
        spot_where_def = "WHERE el.is_defaulted"
        perf_lim = ""
        def_lim = ""
    else:
        spot_where_perf = "WHERE NOT el.is_defaulted"
        spot_where_def = "WHERE el.is_defaulted"
        perf_lim = f"ORDER BY HASH(el.loan_id), el.snapshot_month, el.loan_id LIMIT {PYTHON_SPOT_CAP_PERF}"
        def_lim = f"ORDER BY HASH(el.loan_id), el.snapshot_month, el.loan_id LIMIT {PYTHON_SPOT_CAP_DEF}"

    spot_df = con.execute(
        f"""
        WITH idx_states AS (
            SELECT DISTINCT state FROM state_house_prices_monthly
        ),
        perf_pick AS (
            SELECT el.snapshot_month, el.loan_id, el.grade, el.is_defaulted,
                   el.discount_factor, el.capital_pd, el.pit_pd, el.capital_lgd, el.pit_lgd,
                   el.capital_ead, el.ifrs9_ead, el.regulatory_el, el.ifrs9_ecl_proxy,
                   p.capital_pd::DOUBLE AS src_cap_pd, p.pit_pd::DOUBLE AS src_pit_pd,
                   l.capital_lgd::DOUBLE AS src_cap_lgd, l.pit_lgd::DOUBLE AS src_pit_lgd,
                   e.capital_ead::DOUBLE AS src_cap_ead, e.ifrs9_ead::DOUBLE AS src_ifrs9_ead,
                   b.balance::DOUBLE AS balance, b.note_rate::DOUBLE AS note_rate,
                   b.current_ltv_known::DOUBLE AS current_ltv_known, b.months_behind::DOUBLE AS months_behind,
                   b.occupancy, b.loan_purpose, 0.0::DOUBLE AS hpi_chg_12m
            FROM expected_loss el
            JOIN pd_final p USING (snapshot_month, loan_id)
            JOIN loan_lgd l USING (snapshot_month, loan_id)
            JOIN loan_ead e USING (snapshot_month, loan_id)
            JOIN book_snapshots b USING (snapshot_month, loan_id)
            {spot_where_perf}
            {perf_lim}
        ),
        def_pick AS (
            SELECT el.snapshot_month, el.loan_id, el.grade, el.is_defaulted,
                   el.discount_factor, el.capital_pd, el.pit_pd, el.capital_lgd, el.pit_lgd,
                   el.capital_ead, el.ifrs9_ead, el.regulatory_el, el.ifrs9_ecl_proxy,
                   1.0::DOUBLE AS src_cap_pd, 1.0::DOUBLE AS src_pit_pd,
                   NULL::DOUBLE AS src_cap_lgd, NULL::DOUBLE AS src_pit_lgd,
                   GREATEST(b.balance::DOUBLE, 0.0) AS src_cap_ead, GREATEST(b.balance::DOUBLE, 0.0) AS src_ifrs9_ead,
                   b.balance::DOUBLE AS balance, b.note_rate::DOUBLE AS note_rate,
                   b.current_ltv_known::DOUBLE AS current_ltv_known, b.months_behind::DOUBLE AS months_behind,
                   b.occupancy, b.loan_purpose,
                   COALESCE(h1.house_price_index_known_sa / NULLIF(h13.house_price_index_known_sa, 0.0) - 1.0, 0.0) AS hpi_chg_12m
            FROM expected_loss el
            JOIN book_snapshots b USING (snapshot_month, loan_id)
            LEFT JOIN idx_states ist ON ist.state = b.property_state
            LEFT JOIN state_house_prices_monthly h1
              ON h1.state = COALESCE(ist.state, 'US') AND h1.period = el.snapshot_month - INTERVAL 1 MONTH
            LEFT JOIN state_house_prices_monthly h13
              ON h13.state = COALESCE(ist.state, 'US') AND h13.period = el.snapshot_month - INTERVAL 13 MONTH
            {spot_where_def}
            {def_lim}
        )
        SELECT *, YEAR(snapshot_month)::INTEGER AS snap_yr FROM perf_pick
        UNION ALL
        SELECT *, YEAR(snapshot_month)::INTEGER AS snap_yr FROM def_pick
        """
    ).df()

    fsd_map = dict(
        con.execute(
            "SELECT segment, value FROM lgd_components WHERE parameter = 'forced_sale_discount' AND used_for_scoring"
        ).fetchall()
    )
    cost_map = dict(
        con.execute(
            "SELECT segment, value FROM lgd_components WHERE parameter = 'costs_over_ead' AND used_for_scoring"
        ).fetchall()
    )
    fsd_default = float(
        con.execute("SELECT value FROM lgd_components WHERE parameter = 'forced_sale_discount' AND segment = 'pooled'").fetchone()[0]
    )
    cost_default = float(
        con.execute("SELECT value FROM lgd_components WHERE parameter = 'costs_over_ead' AND segment = 'pooled'").fetchone()[0]
    )

    is_def = spot_df["is_defaulted"].to_numpy(dtype=bool)
    nr = np.maximum(np.nan_to_num(spot_df["note_rate"].to_numpy(dtype=float), nan=0.0), 0.0)
    py_df = (1.0 + nr / 1200.0) ** (-6)

    bal = spot_df["balance"].to_numpy(dtype=float)
    ltv = np.nan_to_num(spot_df["current_ltv_known"].to_numpy(dtype=float), nan=0.0)
    mb = np.nan_to_num(spot_df["months_behind"].to_numpy(dtype=float), nan=0.0)
    yr = spot_df["snap_yr"].to_numpy(dtype=int)
    occ = spot_df["occupancy"].to_numpy()
    purp = spot_df["loan_purpose"].to_numpy()
    hchg = np.nan_to_num(spot_df["hpi_chg_12m"].to_numpy(dtype=float), nan=0.0)
    fsd_arr = np.array([fsd_map.get(o, fsd_default) if fsd_by_occ else fsd_default for o in occ], dtype=float)
    cost_arr = np.array([cost_map.get(o, cost_default) if cost_by_occ else cost_default for o in occ], dtype=float)

    driver_vecs = {
        "ltv_ratio": ltv / 100.0,
        "months_behind_at_default": mb,
        "is_restructuring": np.zeros(len(spot_df), dtype=float),
        "hpi_chg_12m": hchg,
        "era_crisis": ((yr >= 2007) & (yr <= 2009)).astype(float),
        "era_pandemic": np.isin(yr, [2020, 2021]).astype(float),
        "era_boom": ((yr >= 2004) & (yr <= 2006)).astype(float),
        "era_early2000s": ((yr >= 2000) & (yr <= 2003)).astype(float),
        "occ_I": (occ == "investor").astype(float),
        "occ_S": (occ == "second home").astype(float),
        "purp_C": (purp == "cash-out refinance").astype(float),
        "purp_R": (purp == "rate-term refinance").astype(float),
    }
    eta_pit = np.full(len(spot_df), float(terms["intercept"]), dtype=float)
    for k, c in terms.items():
        if k != "intercept":
            eta_pit += float(c) * driver_vecs[k]
    pnc_pit = 1.0 - 1.0 / (1.0 + np.exp(-np.clip(eta_pit, -500.0, 500.0)))
    prop_val = np.where((bal > 0.0) & (ltv > 0.0), 100.0 * bal / np.where(ltv > 0.0, ltv, 1.0), 0.0)
    d_ead = np.maximum(bal, 0.0)
    d_sev = np.where(d_ead > 0.0, np.maximum(0.0, 1.0 - prop_val * (1.0 - fsd_arr) / np.where(d_ead > 0.0, d_ead, 1.0) + cost_arr), 0.0)
    d_pit_lgd = np.where(d_ead > 0.0, np.clip(pnc_pit * d_sev, 0.0, 1.0), 0.0)

    py_cap_pd = spot_df["src_cap_pd"].to_numpy(dtype=float)
    py_pit_pd = spot_df["src_pit_pd"].to_numpy(dtype=float)
    py_cap_lgd = np.where(is_def, d_pit_lgd, spot_df["src_cap_lgd"].to_numpy(dtype=float))
    py_pit_lgd = np.where(is_def, d_pit_lgd, spot_df["src_pit_lgd"].to_numpy(dtype=float))
    py_cap_ead = spot_df["src_cap_ead"].to_numpy(dtype=float)
    py_ifrs_ead = spot_df["src_ifrs9_ead"].to_numpy(dtype=float)

    py_el = py_cap_pd * py_cap_lgd * py_cap_ead
    py_ecl = py_pit_pd * py_pit_lgd * py_ifrs_ead * py_df

    max_el_abs = float(np.max(np.abs(py_el - spot_df["regulatory_el"].to_numpy(dtype=float))))
    max_ecl_abs = float(np.max(np.abs(py_ecl - spot_df["ifrs9_ecl_proxy"].to_numpy(dtype=float))))
    max_rate_abs = float(
        max(
            np.max(np.abs(py_df - spot_df["discount_factor"].to_numpy(dtype=float))),
            np.max(np.abs(py_cap_lgd - spot_df["capital_lgd"].to_numpy(dtype=float))),
            np.max(np.abs(py_pit_lgd - spot_df["pit_lgd"].to_numpy(dtype=float))),
        )
    )
    checks.add(
        "expected_loss_python_recompute",
        max_el_abs < 1e-7 and max_ecl_abs < 1e-7 and max_rate_abs < 1e-12,
        f"checked {len(spot_df):,} rows ({int(np.sum(is_def)):,} grade D), "
        f"max_el_abs={max_el_abs:.2e}, max_ecl_abs={max_ecl_abs:.2e}, max_factor_abs={max_rate_abs:.2e}",
    )

    # Check 7: Bridge sums exactly per December and matches portfolio EL/ECL totals
    bridge_chk = con.execute(
        """
        WITH agg AS (
            SELECT snapshot_month,
                   COUNT(*) AS n_steps,
                   MAX(amount) FILTER (WHERE step = 'regulatory_el') AS reg_el,
                   SUM(amount) FILTER (WHERE step_type = 'delta') AS sum_deltas,
                   MAX(amount) FILTER (WHERE step = 'ifrs9_ecl_proxy') AS ecl_proxy
            FROM el_ecl_bridge
            GROUP BY snapshot_month
        ),
        dec_cnt AS (
            SELECT COUNT(DISTINCT snapshot_month) AS n_dec FROM expected_loss
        )
        SELECT (SELECT n_dec FROM dec_cnt),
               COUNT(*),
               COUNT(*) FILTER (WHERE n_steps <> 6),
               COUNT(*) FILTER (
                   WHERE ABS((reg_el + sum_deltas) - ecl_proxy) > GREATEST(1e-6, 1e-9 * GREATEST(ABS(reg_el), ABS(ecl_proxy), 1.0))
               ),
               MAX(ABS((reg_el + sum_deltas) - ecl_proxy))
        FROM agg
        """
    ).fetchone()
    checks.add(
        "el_ecl_bridge_sums_exactly",
        int(bridge_chk[0]) == int(bridge_chk[1]) and int(bridge_chk[2]) == 0 and int(bridge_chk[3]) == 0,
        f"decembers={int(bridge_chk[1])}/{int(bridge_chk[0])}, bad_step_cnt={bridge_chk[2]}, "
        f"outside_tol={bridge_chk[3]}, max_abs_residual={bridge_chk[4] or 0.0:.2e}",
    )

    # Check 8: Totals by grade in el_summary add exactly to the portfolio row for every December
    pd_common.check_scale_aware_recompute(
        con,
        checks,
        "el_summary_grade_totals_match_portfolio",
        """
        SELECT snapshot_month,
               loans::DOUBLE AS loans,
               performing_loans::DOUBLE AS performing_loans,
               defaulted_loans::DOUBLE AS defaulted_loans,
               balance,
               capital_ead,
               ifrs9_ead,
               regulatory_el,
               ifrs9_ecl_proxy,
               ecl_minus_el
        FROM el_summary
        WHERE summary_level = 'portfolio'
        """,
        """
        SELECT snapshot_month,
               SUM(loans)::DOUBLE AS loans,
               SUM(performing_loans)::DOUBLE AS performing_loans,
               SUM(defaulted_loans)::DOUBLE AS defaulted_loans,
               SUM(balance) AS balance,
               SUM(capital_ead) AS capital_ead,
               SUM(ifrs9_ead) AS ifrs9_ead,
               SUM(regulatory_el) AS regulatory_el,
               SUM(ifrs9_ecl_proxy) AS ifrs9_ecl_proxy,
               SUM(ecl_minus_el) AS ecl_minus_el
        FROM el_summary
        WHERE summary_level = 'grade'
        GROUP BY snapshot_month
        """,
        keys=["snapshot_month"],
        values=[
            "loans",
            "performing_loans",
            "defaulted_loans",
            "balance",
            "capital_ead",
            "ifrs9_ead",
            "regulatory_el",
            "ifrs9_ecl_proxy",
            "ecl_minus_el",
        ],
        rel_tol=1e-9,
        abs_tol=1e-6,
    )

    # Check 9: Bridge endpoints match el_summary portfolio totals and shortfall/excess sign matches ecl - el
    sign_chk = con.execute(
        f"""
        WITH b_end AS (
            SELECT snapshot_month,
                   MAX(amount) FILTER (WHERE step = 'regulatory_el') AS b_el,
                   MAX(amount) FILTER (WHERE step = 'ifrs9_ecl_proxy') AS b_ecl
            FROM el_ecl_bridge
            GROUP BY snapshot_month
        )
        SELECT COUNT(*) FILTER (
                   WHERE (s.ecl_minus_el < -1e-9 AND s.provisions_position <> 'shortfall')
                      OR (s.ecl_minus_el > 1e-9 AND s.provisions_position <> 'excess')
                      OR (ABS(s.ecl_minus_el) <= 1e-9 AND s.provisions_position <> 'matched')
               ),
               COUNT(*) FILTER (
                   WHERE ABS(s.ecl_minus_el - (s.ifrs9_ecl_proxy - s.regulatory_el)) > 1e-6
               ),
               COUNT(*) FILTER (
                   WHERE ABS(s.regulatory_el - b.b_el) > GREATEST(1e-6, 1e-9 * GREATEST(ABS(s.regulatory_el), 1.0))
                      OR ABS(s.ifrs9_ecl_proxy - b.b_ecl) > GREATEST(1e-6, 1e-9 * GREATEST(ABS(s.ifrs9_ecl_proxy), 1.0))
               ),
               COUNT(*) FILTER (WHERE s.is_latest_december),
               MAX(s.snapshot_month)
        FROM el_summary s
        JOIN b_end b USING (snapshot_month)
        WHERE s.summary_level = 'portfolio'
        """
    ).fetchone()
    checks.add(
        "el_vs_provisions_and_bridge_parity",
        int(sign_chk[0]) == 0 and int(sign_chk[1]) == 0 and int(sign_chk[2]) == 0 and int(sign_chk[3]) == 1 and sign_chk[4] == latest_dec,
        f"label_mismatch={sign_chk[0]}, diff_mismatch={sign_chk[1]}, bridge_mismatch={sign_chk[2]}, "
        f"latest_rows={sign_chk[3]}, latest_dec={sign_chk[4]}",
    )


def write_outputs(con, output_dir: Path, sample: bool, latest_dec: date) -> list[Path]:
    # Export expected_loss_by_december.csv, el_ecl_bridge.csv, and el_ecl_bridge.png after COMMIT
    # Render a clean waterfall chart for the latest December with direct labels and no top/right spines
    output_dir.mkdir(parents=True, exist_ok=True)

    by_dec_df = con.execute(
        """
        WITH split_totals AS (
            SELECT snapshot_month,
                   SUM(regulatory_el) FILTER (WHERE NOT is_defaulted) AS performing_el,
                   SUM(regulatory_el) FILTER (WHERE is_defaulted) AS defaulted_el,
                   SUM(ifrs9_ecl_proxy) FILTER (WHERE NOT is_defaulted) AS performing_ecl_proxy,
                   SUM(ifrs9_ecl_proxy) FILTER (WHERE is_defaulted) AS defaulted_ecl_proxy
            FROM expected_loss
            GROUP BY snapshot_month
        )
        SELECT s.snapshot_month,
               YEAR(s.snapshot_month)::INTEGER AS year,
               s.loans,
               s.performing_loans,
               s.defaulted_loans,
               s.balance,
               s.capital_ead,
               s.ifrs9_ead,
               s.regulatory_el,
               s.el_rate,
               s.ifrs9_ecl_proxy,
               s.ecl_rate,
               s.ecl_minus_el,
               s.provisions_position,
               COALESCE(t.performing_el, 0.0) AS performing_el,
               COALESCE(t.defaulted_el, 0.0) AS defaulted_el,
               COALESCE(t.performing_ecl_proxy, 0.0) AS performing_ecl_proxy,
               COALESCE(t.defaulted_ecl_proxy, 0.0) AS defaulted_ecl_proxy,
               s.is_latest_december
        FROM el_summary s
        JOIN split_totals t USING (snapshot_month)
        WHERE s.summary_level = 'portfolio'
        ORDER BY s.snapshot_month
        """
    ).df()
    p_dec = output_dir / "expected_loss_by_december.csv"
    by_dec_df.to_csv(p_dec, index=False)

    bridge_df = con.execute(
        """
        SELECT snapshot_month,
               YEAR(snapshot_month)::INTEGER AS year,
               step_order,
               step,
               step_label,
               step_type,
               amount,
               running_total,
               pct_of_regulatory_el,
               is_latest_december
        FROM el_ecl_bridge
        ORDER BY snapshot_month, step_order
        """
    ).df()
    p_bridge = output_dir / "el_ecl_bridge.csv"
    bridge_df.to_csv(p_bridge, index=False)

    # Plot the latest-December waterfall chart in millions (or billions if total exceeds $1B)
    # Show Regulatory EL, ordered PD/LGD/EAD/discounting steps, and IFRS 9 12-month ECL proxy
    latest_b = bridge_df[bridge_df["is_latest_december"]].sort_values("step_order").copy()
    max_val = float(np.max(np.abs(latest_b["running_total"].to_numpy(dtype=float))))
    scale_div, unit_lbl = (1e9, "$B") if max_val >= 1e9 else (1e6, "$M")

    amounts = latest_b["amount"].to_numpy(dtype=float) / scale_div
    running = latest_b["running_total"].to_numpy(dtype=float) / scale_div
    types = latest_b["step_type"].tolist()
    labels = [
        "Regulatory EL\n(Basel)",
        "PD\n(capital to PIT)",
        "LGD\n(capital to PIT)",
        "EAD\n(capital to IFRS 9)",
        "Discounting\n(6m note rate)",
        "IFRS 9\n12m ECL proxy",
    ]

    bottoms = []
    heights = []
    colors = []
    prev_run = 0.0
    for amt, run, stype in zip(amounts, running, types):
        if stype == "start":
            bottoms.append(0.0)
            heights.append(amt)
            colors.append("#1f4e78")
        elif stype == "end":
            bottoms.append(0.0)
            heights.append(amt)
            colors.append("#2b6cb0")
        else:
            if amt >= 0.0:
                bottoms.append(prev_run)
                heights.append(amt)
                colors.append("#c53030")
            else:
                bottoms.append(run)
                heights.append(-amt)
                colors.append("#2f855a")
        prev_run = run

    fig, ax = plt.subplots(figsize=(10.8, 5.8), facecolor="white")
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    x = np.arange(len(labels))
    bar_w = 0.56
    for i in range(len(labels)):
        h_draw = heights[i] if heights[i] > 0.0 else 0.0
        ax.bar(x[i], h_draw, bottom=bottoms[i], width=bar_w, color=colors[i], edgecolor="none", zorder=3)
        if types[i] == "delta" and abs(amounts[i]) == 0.0:
            ax.plot([x[i] - bar_w / 2.0, x[i] + bar_w / 2.0], [running[i], running[i]], color="#718096", lw=2.0, zorder=4)

    for i in range(len(labels) - 1):
        conn_y = running[i]
        ax.plot([x[i] + bar_w / 2.0, x[i + 1] - bar_w / 2.0], [conn_y, conn_y], color="#a0aec0", ls="--", lw=0.9, zorder=2)

    ymax = max(float(np.max(running)), float(np.max(np.array(bottoms) + np.array(heights)))) * 1.22
    ax.set_ylim(0.0, ymax)

    reg_el_scaled = float(amounts[0])
    ecl_scaled = float(amounts[-1])
    diff_scaled = ecl_scaled - reg_el_scaled
    y_pad = ymax * 0.02

    for i, (amt, run, stype, bot, ht) in enumerate(zip(amounts, running, types, bottoms, heights)):
        if stype in ("start", "end"):
            txt = f"${amt:,.2f}{unit_lbl[1:]}"
            ax.text(x[i], ht + y_pad, txt, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1a202c")
        else:
            sign = "+" if amt > 0 else ("-" if amt < 0 else "")
            txt = f"{sign}${abs(amt):,.2f}{unit_lbl[1:]}"
            top_bar = bot + ht
            if amt >= 0:
                ax.text(x[i], top_bar + y_pad, txt, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#2d3748")
            else:
                ax.text(x[i], top_bar + y_pad, txt, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#276749")

    pos_lbl = "EL shortfall" if diff_scaled < 0 else "EL excess"
    ax.annotate(
        f"{pos_lbl} (ECL - EL): {'-' if diff_scaled < 0 else '+'}${abs(diff_scaled):,.2f}{unit_lbl[1:]} "
        f"({(diff_scaled / reg_el_scaled * 100.0) if reg_el_scaled > 0 else 0.0:+.1f}%)",
        xy=(x[-1], ecl_scaled),
        xytext=(x[-1] - 1.35, ymax * 0.86),
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#9b2c2c" if diff_scaled < 0 else "#276749",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff5f5" if diff_scaled < 0 else "#f0fff4", "edgecolor": "#feb2b2" if diff_scaled < 0 else "#9ae6b4"},
        arrowprops={"arrowstyle": "->", "color": "#718096", "lw": 1.0},
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel(f"Expected loss ({unit_lbl})")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.1f}{unit_lbl[1:]}"))

    db_lbl = "sample" if sample else "full"
    fig.suptitle(
        f"Latest December ({latest_dec}) regulatory EL ${reg_el_scaled:,.2f}{unit_lbl[1:]} bridges to "
        f"IFRS 9 12m ECL proxy ${ecl_scaled:,.2f}{unit_lbl[1:]} ({pos_lbl})",
        x=0.05,
        y=0.97,
        ha="left",
        fontsize=11.6,
        fontweight="bold",
        color="#1a202c",
        parse_math=False,
    )
    ax.set_title(
        f"Ordered EL-to-ECL bridge across performing + D-grade loans (CRE35 shortfall vs 12m PIT proxy, {db_lbl} database)",
        loc="left",
        fontsize=9.0,
        color="#4a5568",
        pad=10,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p_chart = output_dir / "el_ecl_bridge.png"
    fig.savefig(p_chart, dpi=300, facecolor="white")
    plt.close(fig)

    return [p_dec, p_bridge, p_chart]


def main() -> None:
    # Build expected_loss, el_ecl_bridge, and el_summary in one transaction and export CSV/PNG after COMMIT
    # Roll back automatically if any key-parity, recompute, or bridge check fails
    args = parse_args()
    checks = Checks()
    cfg = settings()
    reg = regulatory_parameters()
    pd_floor = float(reg["pd_floor"]["value"])
    lgd_floor = float(reg["mortgage_lgd_floor"]["value"])
    cut_date = date.fromisoformat(cfg["data"]["data_cut_month"] + "-01")
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")

    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            latest_dec_val = con.execute(
                f"""
                SELECT MAX(snapshot_month)
                FROM book_snapshots
                WHERE MONTH(snapshot_month) = 12
                  AND snapshot_month <= DATE '{cut_date}'
                """
            ).fetchone()[0]
            latest_dec = (
                latest_dec_val
                if isinstance(latest_dec_val, date)
                else date.fromisoformat(str(latest_dec_val)[:10])
            )
            terms = dict(
                con.execute(
                    "SELECT term, coefficient FROM lgd_model_terms WHERE stage = 'stage1_cure' AND kept"
                ).fetchall()
            )
            fsd_by_occ, cost_by_occ = component_segmentation_flags(con)

            build_tables(con, cut_date, latest_dec, terms, fsd_by_occ, cost_by_occ)

            ctrl = con.execute(
                """
                SELECT COUNT(*),
                       COUNT(DISTINCT snapshot_month),
                       COUNT(*) FILTER (WHERE is_defaulted),
                       SUM(capital_ead),
                       SUM(ifrs9_ead),
                       SUM(regulatory_el),
                       SUM(ifrs9_ecl_proxy),
                       SUM(ifrs9_ecl_proxy - regulatory_el)
                FROM expected_loss
                """
            ).fetchone()
            latest_ctrl = con.execute(
                """
                SELECT loans, performing_loans, defaulted_loans, capital_ead, regulatory_el, el_rate,
                       ifrs9_ecl_proxy, ecl_rate, ecl_minus_el, provisions_position
                FROM el_summary
                WHERE summary_level = 'portfolio' AND is_latest_december
                """
            ).fetchone()
            latest_steps = con.execute(
                """
                SELECT step, amount
                FROM el_ecl_bridge
                WHERE is_latest_december
                ORDER BY step_order
                """
            ).fetchall()

            print(
                f"Database: {'sample' if args.sample else 'full'} (Decembers: {int(ctrl[1])} up to {latest_dec}, "
                f"rows={int(ctrl[0]):,}, defaulted_D={int(ctrl[2]):,})"
            )
            print(
                f"Control totals (all Decembers): capital_ead=${ctrl[3]:,.0f}, ifrs9_ead=${ctrl[4]:,.0f}, "
                f"regulatory_el=${ctrl[5]:,.0f}, ecl_proxy=${ctrl[6]:,.0f}, ecl_minus_el=${ctrl[7]:+,.0f}"
            )
            print(
                f"Latest December ({latest_dec}): loans={int(latest_ctrl[0]):,} (perf={int(latest_ctrl[1]):,}, D={int(latest_ctrl[2]):,}), "
                f"EL=${latest_ctrl[4]:,.0f} ({latest_ctrl[5]:.4%}), ECL=${latest_ctrl[6]:,.0f} ({latest_ctrl[7]:.4%}), "
                f"ECL-EL=${latest_ctrl[8]:+,.0f} ({latest_ctrl[9]})"
            )
            print(
                "Latest bridge: " + ", ".join(f"{s}=${a:,.0f}" for s, a in latest_steps)
            )

            run_checks(
                con,
                checks,
                args.sample,
                cut_date,
                latest_dec,
                pd_floor,
                lgd_floor,
                terms,
                fsd_by_occ,
                cost_by_occ,
            )
            checks.finish()
            record_run(con, "3.4", Path(__file__).name, args.sample, checks)
            print(
                f"record_run: step=3.4 script={Path(__file__).name} db={'sample' if args.sample else 'full'} "
                f"checks={checks.passed}/{checks.total} warnings={checks.warnings}"
            )
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        for path in write_outputs(con, output_dir, args.sample, latest_dec):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
