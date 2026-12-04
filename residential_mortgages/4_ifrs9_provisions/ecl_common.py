from datetime import date
import math
from pathlib import Path
import sys
from typing import Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PD_DIR = REPO_ROOT / "residential_mortgages" / "2_probability_of_default"
for p in (str(REPO_ROOT), str(PD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pd_common

# IFRS 9 Stage 2 quantitative, qualitative, backstop, and probation thresholds
# Keep all staging policy thresholds in one central constant block
SICR_PD_RATIO_THRESHOLD = 2.0
SICR_PD_ABS_INCREASE_THRESHOLD = 0.005
BACKSTOP_MONTHS_BEHIND = 1
STAGE3_CURE_PROBATION_MONTHS = 3
STAGE2_CLEAN_PROBATION_MONTHS = 3
SENSITIVITY_RATIO_THRESHOLDS = (1.5, 2.0, 3.0)
# Age (months on book) after which PIT PD stops rising from seasoning; the origination reference is aged to here at most
SICR_SEASONING_MAX_AGE = 12
SICR_SEASONING_MIN_ROWS = 100
STAGE_REASON_ORDER = ("quantitative", "qualitative", "backstop", "probation")


def add_months(d: date, months: int) -> date:
    # Shift a first-of-month date by a signed integer number of calendar months
    # Delegate to pd_common.add_months to keep calendar arithmetic uniform across modules
    return pd_common.add_months(d, months)


def months_between(start: date, end: date) -> int:
    # Return signed whole calendar months from start to end
    # Compute year difference times twelve plus month difference
    return (end.year - start.year) * 12 + (end.month - start.month)


def parse_month(value: str | date) -> date:
    # Parse a YYYY-MM string, YYYY-MM-DD string, or date into a first-of-month date
    # Normalise string inputs and pin the day to 1
    if isinstance(value, date):
        return date(value.year, value.month, 1)
    text = str(value).strip()
    if len(text) == 7:
        return date.fromisoformat(f"{text}-01")
    parsed = date.fromisoformat(text[:10])
    return date(parsed.year, parsed.month, 1)


def monthly_eir(note_rate_pct: float) -> float:
    # Convert an annual percentage note rate into a monthly effective interest rate proxy
    # Floor negative or missing rates at zero and divide annual percentage by 1200
    rate = float(note_rate_pct) if note_rate_pct is not None and math.isfinite(float(note_rate_pct)) else 0.0
    return max(rate, 0.0) / 1200.0


def discount_factor(note_rate_pct: float, months: int | float) -> float:
    # Compute the IFRS 9 present-value discount factor using contractual note rate as EIR proxy
    # Raise (1 + monthly_eir) to the negative non-negative month offset
    m = max(float(months), 0.0)
    r_m = monthly_eir(note_rate_pct)
    return (1.0 + r_m) ** (-m)


def discount_factors_schedule(
    note_rate_pct: float,
    horizon_months: int,
    mid_month: bool = False,
) -> np.ndarray:
    # Build a vector of monthly discount factors from month 1 through horizon_months
    # Apply half-month timing (t - 0.5) when mid_month is enabled, else end-of-month (t)
    h = int(horizon_months)
    if h <= 0:
        return np.empty(0, dtype=float)
    r_m = monthly_eir(note_rate_pct)
    t = np.arange(1, h + 1, dtype=float)
    if mid_month:
        t = t - 0.5
    return (1.0 + r_m) ** (-t)


def survival_to_marginal(survival_probs: Iterable[float]) -> np.ndarray:
    # Convert cumulative survival probabilities S(1..T) with S(0) = 1 into marginal probabilities
    # Validate [0, 1] bounds and non-increasing order, then take S(t - 1) - S(t)
    surv = np.asarray(list(survival_probs), dtype=float)
    if surv.size == 0:
        return np.empty(0, dtype=float)
    if not np.all(np.isfinite(surv)):
        raise ValueError("Survival curve contains non-finite values")
    if np.any(surv < -1e-12) or np.any(surv > 1.0 + 1e-12):
        raise ValueError("Survival probabilities must lie in [0, 1]")
    surv = np.clip(surv, 0.0, 1.0)
    prev = np.concatenate([[1.0], surv[:-1]])
    if np.any(surv - prev > 1e-12):
        raise ValueError("Survival probabilities must be non-increasing over horizon")
    return np.maximum(prev - surv, 0.0)


def cumulative_pd_to_marginal(cum_pds: Iterable[float]) -> np.ndarray:
    # Convert cumulative default probabilities F(1..T) into marginal monthly default probabilities
    # Map F(t) to survival 1 - F(t) and delegate to survival_to_marginal
    cpd = np.asarray(list(cum_pds), dtype=float)
    if cpd.size == 0:
        return np.empty(0, dtype=float)
    return survival_to_marginal(1.0 - cpd)


def is_stage3_status(default_status_adjusted: str | None) -> bool:
    # Identify Stage 3 credit-impaired status under the adjusted default definition
    # Treat both active default and cure-waiting probation inside an episode as Stage 3
    return str(default_status_adjusted or "").strip() in ("in_default", "in_probation")


def is_sicr_quantitative(
    pd_now: float | None,
    pd_orig: float | None,
    ratio_threshold: float = SICR_PD_RATIO_THRESHOLD,
    abs_threshold: float = SICR_PD_ABS_INCREASE_THRESHOLD,
) -> bool:
    # Evaluate the quantitative SICR criterion comparing current 12m PIT PD against origination
    # Require BOTH pd_now / pd_orig >= ratio_threshold AND pd_now - pd_orig >= abs_threshold
    if pd_now is None or pd_orig is None:
        return False
    now_v = float(pd_now)
    orig_v = float(pd_orig)
    if not (math.isfinite(now_v) and math.isfinite(orig_v)) or orig_v <= 0.0:
        return False
    return (now_v / orig_v) >= float(ratio_threshold) and (now_v - orig_v) >= float(abs_threshold)


def seasoning_reference_pd(pd_orig: float, logit_shift: float) -> float:
    # Origination PD aged to today's months on book: shift its log-odds by the book's seasoning profile (IFRS 9 B5.5.11)
    return 1.0 / (1.0 + math.exp(-(math.log(pd_orig / (1.0 - pd_orig)) + logit_shift)))


def seasoning_reference_sql(pd_orig: str, logit_shift: str) -> str:
    # SQL twin of seasoning_reference_pd
    return f"(1.0 / (1.0 + EXP(-(LN(({pd_orig}) / (1.0 - ({pd_orig}))) + ({logit_shift})))))"


def seasoning_profile(mean_logit_by_age: dict[int, float], rows_by_age: dict[int, int]) -> dict[int, float]:
    # Log-odds seasoning shift by age 0..SICR_SEASONING_MAX_AGE relative to age 0, never falling with age
    # Ages with too few rows carry the previous value; the running max keeps noise from lowering the reference
    out: dict[int, float] = {}
    base = None
    level = 0.0
    for age in range(SICR_SEASONING_MAX_AGE + 1):
        v = mean_logit_by_age.get(age)
        if v is not None and rows_by_age.get(age, 0) >= SICR_SEASONING_MIN_ROWS:
            if base is None:
                base = v
            level = max(level, v - base)
        out[age] = level
    return out


def test_seasoning_known() -> tuple[bool, str]:
    # 1% aged by ln(2) log-odds -> odds 0.0101*2 -> 1.9802%; profile ignores thin ages and never falls
    p = seasoning_reference_pd(0.01, math.log(2.0))
    want = 0.02 / 0.99 / (1.0 + 0.02 / 0.99)
    prof = seasoning_profile({0: -6.0, 1: -5.0, 2: -5.5, 3: 0.0}, {0: 500, 1: 500, 2: 500, 3: 5})
    ok = abs(p - want) < 1e-15 and prof[0] == 0.0 and prof[1] == 1.0 and prof[2] == 1.0 and prof[3] == 1.0 and prof[12] == 1.0
    return ok, f"aged_pd={p:.6%} (want {want:.6%}), profile_0..3={[prof[a] for a in range(4)]}"


def is_sicr_backstop(months_behind: int | None) -> bool:
    # Evaluate the IFRS 9 5.5.11 30+ days past due backstop on whole months behind
    # Flag any loan at or above BACKSTOP_MONTHS_BEHIND (1 month behind = 30 days)
    if months_behind is None:
        return False
    return int(months_behind) >= BACKSTOP_MONTHS_BEHIND


def is_sicr_qualitative(
    forbearance_plan: str | None,
    ever_forbearance_12m: bool,
    payment_deferral_12m: bool,
    ever_modified: bool,
    months_behind: int | None,
) -> bool:
    # Evaluate the qualitative SICR triggers from snapshot and lagged behavioural flags
    # Flag forbearance plan, 12m forbearance/deferral, modification, or 1+ month arrears watch list
    plan = str(forbearance_plan or "none").strip()
    return (
        (plan != "" and plan != "none")
        or bool(ever_forbearance_12m)
        or bool(payment_deferral_12m)
        or bool(ever_modified)
        or is_sicr_backstop(months_behind)
    )


def format_stage_reason(
    reason_quantitative: bool,
    reason_qualitative: bool,
    reason_backstop: bool,
    reason_default: bool,
    reason_probation: bool,
) -> str:
    # Format the canonical stage_reason string from individual boolean reason flags
    # Emit 'default' for Stage 3, comma-joined active reasons for Stage 2, or 'none' for Stage 1
    if reason_default:
        return "default"
    flags = {
        "quantitative": bool(reason_quantitative),
        "qualitative": bool(reason_qualitative),
        "backstop": bool(reason_backstop),
        "probation": bool(reason_probation),
    }
    active = [name for name in STAGE_REASON_ORDER if flags[name]]
    return ",".join(active) if active else "none"


def classify_ifrs9_stage(
    default_status_adjusted: str | None,
    pd_now: float | None,
    pd_orig: float | None,
    forbearance_plan: str | None,
    ever_forbearance_12m: bool,
    payment_deferral_12m: bool,
    ever_modified: bool,
    months_behind: int | None,
    in_cure_probation: bool = False,
    in_clean_probation: bool = False,
    ratio_threshold: float = SICR_PD_RATIO_THRESHOLD,
    abs_threshold: float = SICR_PD_ABS_INCREASE_THRESHOLD,
) -> tuple[int, str, dict[str, bool]]:
    # Classify one loan snapshot into IFRS 9 Stage 1, 2, or 3 with canonical reason flags
    # Apply Stage 3 default precedence, then Stage 2 SICR/backstop/probation, else Stage 1
    if is_stage3_status(default_status_adjusted):
        flags = {
            "quantitative": False,
            "qualitative": False,
            "backstop": False,
            "default": True,
            "probation": False,
        }
        return 3, "default", flags

    r_quant = is_sicr_quantitative(pd_now, pd_orig, ratio_threshold, abs_threshold)
    r_qual = is_sicr_qualitative(
        forbearance_plan, ever_forbearance_12m, payment_deferral_12m, ever_modified, months_behind
    )
    r_back = is_sicr_backstop(months_behind)
    r_prob = bool(in_cure_probation) or (bool(in_clean_probation) and not r_qual and not r_back)

    if r_quant or r_qual or r_back or r_prob:
        flags = {
            "quantitative": r_quant,
            "qualitative": r_qual,
            "backstop": r_back,
            "default": False,
            "probation": r_prob,
        }
        return 2, format_stage_reason(r_quant, r_qual, r_back, False, r_prob), flags

    flags = {
        "quantitative": False,
        "qualitative": False,
        "backstop": False,
        "default": False,
        "probation": False,
    }
    return 1, "none", flags


def test_month_arithmetic_known() -> tuple[bool, str]:
    # Verify calendar month addition, subtraction, parsing, and signed month differences
    # Check year-boundary wraparound and string parsing against exact calendar dates
    d1 = add_months(date(2020, 1, 1), 13)
    d2 = add_months(date(2024, 2, 1), -2)
    diff = months_between(date(2020, 11, 1), date(2021, 2, 1))
    p1 = parse_month("2025-12")
    p2 = parse_month("2025-12-15")
    ok = (
        d1 == date(2021, 2, 1)
        and d2 == date(2023, 12, 1)
        and diff == 3
        and p1 == date(2025, 12, 1)
        and p2 == date(2025, 12, 1)
    )
    return ok, f"add+13={d1}, add-2={d2}, diff={diff} (exp 3)"


def test_discount_factor_known() -> tuple[bool, str]:
    # Verify monthly note-rate discounting and schedule vectors against closed-form powers
    # Test 6.0% note rate at 0, 12, and mid-month 0.5/1.5/2.5 periods within 1e-12
    df0 = discount_factor(6.0, 0)
    df12 = discount_factor(6.0, 12)
    exp12 = 1.005 ** (-12)
    sched_end = discount_factors_schedule(6.0, 3, mid_month=False)
    sched_mid = discount_factors_schedule(6.0, 3, mid_month=True)
    exp_end = np.array([1.005 ** (-1), 1.005 ** (-2), 1.005 ** (-3)])
    exp_mid = np.array([1.005 ** (-0.5), 1.005 ** (-1.5), 1.005 ** (-2.5)])
    df_neg = discount_factor(-2.0, 6)
    ok = (
        abs(df0 - 1.0) < 1e-12
        and abs(df12 - exp12) < 1e-12
        and abs(df_neg - 1.0) < 1e-12
        and np.max(np.abs(sched_end - exp_end)) < 1e-12
        and np.max(np.abs(sched_mid - exp_mid)) < 1e-12
    )
    return ok, f"df12={df12:.9f} (exp {exp12:.9f}), mid0={sched_mid[0]:.9f}"


def test_survival_to_marginal_known() -> tuple[bool, str]:
    # Verify survival-to-marginal and cumulative-PD-to-marginal conversions on a 3-period curve
    # Check exact marginal differences and that non-monotone survival raises ValueError
    marg = survival_to_marginal([0.98, 0.95, 0.90])
    marg_cpd = cumulative_pd_to_marginal([0.02, 0.05, 0.10])
    exp = np.array([0.02, 0.03, 0.05])
    raised = False
    try:
        survival_to_marginal([0.95, 0.98])
    except ValueError:
        raised = True
    ok = (
        np.max(np.abs(marg - exp)) < 1e-12
        and np.max(np.abs(marg_cpd - exp)) < 1e-12
        and abs(float(marg.sum()) - 0.10) < 1e-12
        and raised
    )
    return ok, f"marg={marg.tolist()}, sum={marg.sum():.4f}, non_monotone_rejected={raised}"


def test_staging_rules_known() -> tuple[bool, str]:
    # Verify all IFRS 9 Stage 1/2/3 classification and probation rules on 8 hand-made loans
    # Cover default, in_probation, quant dual gate, quant ratio-only miss, backstop, qual, and probations
    s_def, r_def, _ = classify_ifrs9_stage("in_default", None, 0.01, "none", False, False, False, 3)
    s_prb3, r_prb3, _ = classify_ifrs9_stage("in_probation", None, 0.01, "none", False, False, False, 0)
    s_q_hit, r_q_hit, _ = classify_ifrs9_stage("performing", 0.010, 0.004, "none", False, False, False, 0)
    s_q_miss, r_q_miss, _ = classify_ifrs9_stage("performing", 0.006, 0.002, "none", False, False, False, 0)
    s_back, r_back, _ = classify_ifrs9_stage("performing", 0.005, 0.005, "none", False, False, False, 1)
    s_qual, r_qual, _ = classify_ifrs9_stage("performing", 0.005, 0.005, "none", True, False, False, 0)
    s_cure, r_cure, _ = classify_ifrs9_stage(
        "performing", 0.005, 0.005, "none", False, False, False, 0, in_cure_probation=True
    )
    s_cln_prb, r_cln_prb, _ = classify_ifrs9_stage(
        "performing", 0.005, 0.005, "none", False, False, False, 0, in_clean_probation=True
    )
    s_clean, r_clean, _ = classify_ifrs9_stage("performing", 0.005, 0.005, "none", False, False, False, 0)
    ok = (
        (s_def, r_def) == (3, "default")
        and (s_prb3, r_prb3) == (3, "default")
        and (s_q_hit, r_q_hit) == (2, "quantitative")
        and (s_q_miss, r_q_miss) == (1, "none")
        and (s_back, r_back) == (2, "qualitative,backstop")
        and (s_qual, r_qual) == (2, "qualitative")
        and (s_cure, r_cure) == (2, "probation")
        and (s_cln_prb, r_cln_prb) == (2, "probation")
        and (s_clean, r_clean) == (1, "none")
    )
    return ok, (
        f"def=({s_def},{r_def}), q_hit=({s_q_hit},{r_q_hit}), q_miss=({s_q_miss},{r_q_miss}), "
        f"back=({s_back},{r_back}), cure=({s_cure},{r_cure})"
    )


def competing_risk_path(default_hazards: Iterable[float], prepay_hazards: Iterable[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Turn monthly default and full-prepayment hazards into marginal default, marginal prepayment and survival
    # S(t) = prod(1 - h_d - h_p); marginal default in month t = S(t - 1) x h_d(t), the same for prepayment
    h_d = np.asarray(list(default_hazards), dtype=float)
    h_p = np.asarray(list(prepay_hazards), dtype=float)
    if h_d.shape != h_p.shape or np.any(h_d < 0) or np.any(h_p < 0) or np.any(h_d + h_p > 1.0 + 1e-12):
        raise ValueError("Hazards must be non-negative, the same length, and sum to at most 1 each month")
    surv = np.cumprod(1.0 - h_d - h_p)
    prev = np.concatenate([[1.0], surv[:-1]])
    return prev * h_d, prev * h_p, surv


def test_competing_risk_known() -> tuple[bool, str]:
    # Verify the competing-risk survival on a hand-made 3-month case
    # h_d = (0.1, 0.2, 0.3), h_p = (0.2, 0.1, 0): S = 0.7, 0.49, 0.343; defaults 0.1, 0.14, 0.147
    m_d, m_p, surv = competing_risk_path([0.1, 0.2, 0.3], [0.2, 0.1, 0.0])
    ok = (
        np.max(np.abs(m_d - [0.1, 0.14, 0.147])) < 1e-12
        and np.max(np.abs(m_p - [0.2, 0.07, 0.0])) < 1e-12
        and np.max(np.abs(surv - [0.7, 0.49, 0.343])) < 1e-12
        and abs(m_d.sum() + m_p.sum() + surv[-1] - 1.0) < 1e-12
    )
    return ok, f"defaults={np.round(m_d, 6).tolist()}, prepayments={np.round(m_p, 6).tolist()}, survival_3={surv[-1]:.3f}"


def scheduled_balance(balance: float, note_rate_pct: float, remaining_term: int, months_ahead: int) -> float:
    # Scheduled annuity balance after months_ahead payments, with no prepayment
    # B_t = B_0 x ((1 + r)^n - (1 + r)^t) / ((1 + r)^n - 1), r = note rate / 1200; straight line when r = 0; 0 at maturity
    if months_ahead >= remaining_term:
        return 0.0
    r = max(float(note_rate_pct), 0.0) / 1200.0
    if r == 0.0:
        return balance * (1.0 - months_ahead / remaining_term)
    g = 1.0 + r
    return balance * (g**remaining_term - g**months_ahead) / (g**remaining_term - 1.0)


def scheduled_balance_sql(balance: str, note_rate_pct: str, remaining_term: str, months_ahead: str) -> str:
    # The same annuity balance as a SQL expression over column names, so 4.3 checks and 4.4 projections agree
    # Zero from the maturity month onward; straight-line amortisation when the note rate is zero
    g = f"(1.0 + GREATEST({note_rate_pct}, 0.0) / 1200.0)"
    return (
        f"(CASE WHEN {months_ahead} >= {remaining_term} THEN 0.0 "
        f"WHEN GREATEST({note_rate_pct}, 0.0) = 0.0 THEN {balance} * (1.0 - {months_ahead}::DOUBLE / {remaining_term}) "
        f"ELSE {balance} * (POWER({g}, {remaining_term}) - POWER({g}, {months_ahead})) / (POWER({g}, {remaining_term}) - 1.0) END)"
    )


def forward_lgd_sql(p_no_cure: str, value_now: str, hpi_factor: str, forced_sale_discount: str,
                    costs_over_ead: str, ead: str) -> str:
    # Point-in-time LGD in a future month: Module 3 PIT component LGD with the property value moved by the scenario
    # LGD_t = P(no cure) x max(0, 1 - value_now x factor_t x (1 - discount) / EAD_t + costs/EAD), clipped to [0, 1], no floor
    return (
        f"(CASE WHEN ({ead}) <= 0.0 THEN 0.0 ELSE LEAST(1.0, GREATEST(0.0, ({p_no_cure}) * GREATEST(0.0, "
        f"1.0 - ({value_now}) * ({hpi_factor}) * (1.0 - ({forced_sale_discount})) / ({ead}) + ({costs_over_ead})))) END)"
    )


def test_annuity_known() -> tuple[bool, str]:
    # Verify the annuity balance on a 30-year $100,000 loan at 6%: $98,771.99 after 12 payments, 0 at maturity
    # Compare the closed form with a month-by-month amortisation loop
    bal, r = 100_000.0, 0.005
    pay = bal * r / (1 - (1 + r) ** -360)
    loop = bal
    for _ in range(12):
        loop = loop * (1 + r) - pay
    b12 = scheduled_balance(bal, 6.0, 360, 12)
    ok = (
        abs(b12 - loop) < 1e-6
        and abs(b12 - 98_771.99) < 0.01
        and scheduled_balance(bal, 6.0, 360, 360) == 0.0
        and abs(scheduled_balance(1200.0, 0.0, 12, 3) - 900.0) < 1e-9
    )
    return ok, f"balance_after_12={b12:,.2f} (loop {loop:,.2f}), at_maturity={scheduled_balance(bal, 6.0, 360, 360):.1f}"


# Loan PD multiplier solver shared by 4.2 (PIT PD) and 4.4 (scenario PDs)
# Cap keeps each month's scaled default hazard below 99.9% of what prepayment leaves; Newton stops at 1e-13
HAZARD_CAP_SHARE = 0.999
NEWTON_TOLERANCE = 1e-13
NEWTON_MAX_STEPS = 60


def pd_coefficients_frame(curve, max_age: int):
    # Per segment and age, the next 12 months' default and prepayment hazards for the 12-month PD scaling
    # Also the multiplier cap keeping every one of those months' hazards below 1, and the baseline 12-month PD (m = 1)
    import pandas as pd

    rows = []
    for seg, g in curve.groupby("segment"):
        h_d = g.sort_values("months_on_book")["default_hazard"].to_numpy()
        h_p = g.sort_values("months_on_book")["prepayment_hazard"].to_numpy()
        for age in range(max_age - 12 + 1):
            hd12, hp12 = h_d[age + 1 : age + 13], h_p[age + 1 : age + 13]
            m_d, _, _ = competing_risk_path(hd12, hp12)
            cap = float(np.min(HAZARD_CAP_SHARE * (1.0 - hp12) / hd12))
            rows.append((seg, age, *hd12, *hp12, cap, float(m_d.sum())))
    cols = ["segment", "age"] + [f"h{k}" for k in range(1, 13)] + [f"p{k}" for k in range(1, 13)] + ["m_cap", "base_12m_pd"]
    return pd.DataFrame(rows, columns=cols)


def newton_step_sql(coef_table: str) -> str:
    # One Newton step of the loan multiplier m solving 12-month PD(m) = target, for every row of stage_newton
    # PD(m) = m * sum_k h_k * prod_{j<k} q_j with q_j = 1 - p_j - m h_j; its derivative uses d ln q_j / dm = -h_j / q_j
    q = [f"(1.0 - c.p{j} - n.m * c.h{j})" for j in range(1, 13)]
    f_terms, df_terms = [], []
    for k in range(1, 13):
        surv = " * ".join(q[: k - 1]) or "1.0"
        f_terms.append(f"c.h{k} * {surv}")
        inner = " + ".join(f"c.h{j} / {q[j - 1]}" for j in range(1, k)) or "0.0"
        df_terms.append(f"c.h{k} * {surv} * (1.0 - n.m * ({inner}))")
    pd_m = f"n.m * ({' + '.join(f_terms)})"
    d_pd = " + ".join(df_terms)
    return f"""
        SELECT loan_id, segment, age, target, m_cap, base_12m_pd, steps + 1 AS steps, resid,
               CASE WHEN m_new <= 0.0 THEN m / 2.0 ELSE LEAST(m_new, m_cap) END AS m
        FROM (
            SELECT n.loan_id, n.segment, n.age, n.target, n.m_cap, n.base_12m_pd, n.steps, n.m,
                   {pd_m} - n.target AS resid,
                   n.m - ({pd_m} - n.target) / ({d_pd}) AS m_new
            FROM stage_newton n
            JOIN {coef_table} c ON c.segment = n.segment AND c.age = n.age
        )
    """


def solve_pd_multipliers(con, start_sql: str, coef_table: str) -> None:
    # Solve every loan's multiplier for one batch, leaving the result in table stage_newton
    # start_sql gives loan_id, segment, age, target; start at target / baseline, re-create the table each step (autocommit)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE stage_newton AS
        SELECT x.loan_id, x.segment, x.age, x.target, c.m_cap, c.base_12m_pd, 0 AS steps,
               NULL::DOUBLE AS resid, LEAST(x.target / c.base_12m_pd, c.m_cap) AS m
        FROM ({start_sql}) x
        JOIN {coef_table} c ON c.segment = x.segment AND c.age = x.age
        """
    )
    step_sql = newton_step_sql(coef_table)
    for _ in range(NEWTON_MAX_STEPS):
        con.execute(f"CREATE OR REPLACE TABLE stage_newton AS {step_sql}")
        worst = con.execute("SELECT MAX(ABS(resid)) FROM stage_newton").fetchone()[0]
        if worst is None or worst < NEWTON_TOLERANCE:
            break


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Run all known-answer self-tests for Module 4 shared helpers
    # Return (name, passed, detail) tuples ready for Checks.add
    tests = [
        ("self_test_month_arithmetic", test_month_arithmetic_known),
        ("self_test_discount_factor", test_discount_factor_known),
        ("self_test_survival_to_marginal", test_survival_to_marginal_known),
        ("self_test_staging_rules", test_staging_rules_known),
        ("self_test_competing_risk", test_competing_risk_known),
        ("self_test_annuity_balance", test_annuity_known),
        ("self_test_seasoning_reference", test_seasoning_known),
    ]
    return [(name, *fn()) for name, fn in tests]
