import math
from pathlib import Path
import sys

import duckdb
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import regulatory_parameters

# Capital constant block: every risk weight, correlation, floor and factor with its Basel paragraph
# Values already in regulatory_parameters.toml are read from it, never retyped
_REG = regulatory_parameters()
PD_FLOOR = float(_REG["pd_floor"]["value"])  # CRE32.58
MORTGAGE_LGD_FLOOR = float(_REG["mortgage_lgd_floor"]["value"])  # CRE32.59
MORTGAGE_CORRELATION = float(_REG["mortgage_asset_correlation"]["value"])  # CRE31.14
CONFIDENCE_LEVEL = 0.999  # CRE31.14 retail risk-weight function, G(0.999)
RWA_SCALING = 12.5  # RWA = K x 12.5 x EAD (CRE31.14)

# Standardised approach, general residential real estate, whole-loan approach (verify CRE20.71-20.87)
# Bands on LTV in percent, upper bound inclusive; the last band is open-ended
SA_LTV_BANDS = (
    ("1: <=50", 50.0),
    ("2: 50-60", 60.0),
    ("3: 60-80", 80.0),
    ("4: 80-90", 90.0),
    ("5: 90-100", 100.0),
    ("6: >100", None),
)
SA_RW_OWNER_OCCUPIED = (0.20, 0.25, 0.30, 0.40, 0.50, 0.70)  # CRE20.82 (verify), not dependent on property cash flows
SA_RW_INCOME_PRODUCING = (0.30, 0.35, 0.45, 0.60, 0.75, 1.05)  # CRE20.85 (verify), repayment from property cash flows
SA_RW_DEFAULTED_OWNER_OCCUPIED = 1.00  # CRE20.90 (verify): non-income-producing residential, net of specific provisions
SA_RW_DEFAULTED_LOW_PROVISION = 1.50  # CRE20.89 (verify): other defaulted, specific provisions < 20% of outstanding
SA_RW_DEFAULTED_HIGH_PROVISION = 1.00  # CRE20.89 (verify): other defaulted, specific provisions >= 20% of outstanding
SA_DEFAULTED_PROVISION_THRESHOLD = 0.20  # CRE20.89 (verify)

# Foundation IRB supervisory LGD for exposures secured by residential real estate (verify CRE32.6, CRE32.9-32.12)
# LGD* = LGD_U x E_U / E + LGD_S x E_S / E with E_S = min(C x (1 - H_C), E), exposure haircut H_E = 0 for a loan
FIRB_LGD_UNSECURED = 0.40  # CRE32.6 (verify), senior unsecured, non-financial counterparty
FIRB_LGD_SECURED_RRE = 0.20  # CRE32.11 (verify), residential real estate
FIRB_HAIRCUT_RRE = 0.40  # CRE32.11 (verify), collateral haircut for residential real estate
# Corporate formula used only as a sensitivity: correlation 0.12-0.24 by PD, maturity adjustment with M = 2.5 (verify CRE31.5-31.7, CRE32.47)
CORPORATE_R_LOW, CORPORATE_R_HIGH, CORPORATE_R_DECAY = 0.12, 0.24, 50.0
FIRB_MATURITY_YEARS = 2.5

# Minimum capital ratios and buffer, as shares of RWA (verify RBC20.1-20.2 and RBC30)
CET1_MINIMUM = 0.045
TIER1_MINIMUM = 0.06
TOTAL_CAPITAL_MINIMUM = 0.08
CONSERVATION_BUFFER = 0.025

# Output floor: floored RWA = max(IRB RWA, 72.5% x standardised RWA) (RBC20.11); transitional phase-in (verify RBC90)
OUTPUT_FLOOR = 0.725
OUTPUT_FLOOR_PHASE_IN = {2023: 0.50, 2024: 0.55, 2025: 0.60, 2026: 0.65, 2027: 0.70, 2028: 0.725}

# Wichura AS241 (PPND16) coefficients for the inverse standard normal, about 1e-16 relative accuracy
_AS241_A = (3.387132872796366608, 133.14166789178437745, 1971.5909503065514427, 13731.693765509461125,
            45921.953931549871457, 67265.770927008700853, 33430.575583588128105, 2509.0809287301226727)
_AS241_B = (1.0, 42.313330701600911252, 687.1870074920579083, 5394.1960214247511077,
            21213.794301586595867, 39307.89580009271061, 28729.085735721942674, 5226.495278852545925)
_AS241_C = (1.42343711074968357734, 4.6303378461565452959, 5.7694972214606914055, 3.64784832476320460504,
            1.27045825245236838258, 0.24178072517745061177, 0.0227238449892691845833, 7.7454501427834140764e-4)
_AS241_D = (1.0, 2.05319162663775882187, 1.6763848301838038494, 0.68976733498510000455,
            0.14810397642748007459, 0.0151986665636164571966, 5.475938084995344946e-4, 1.05075007164441684324e-9)
_AS241_E = (6.6579046435011037772, 5.4637849111641143699, 1.7848265399172913358, 0.29656057182850489123,
            0.026532189526576123093, 0.0012426609473880784386, 2.71155556874348757815e-5, 2.01033439929228813265e-7)
_AS241_F = (1.0, 0.59983220655588793769, 0.13692988092273580531, 0.0148753612908506148525,
            7.868691311456132591e-4, 1.8463183175100546818e-5, 1.4215117583164458887e-7, 2.04426310338993978564e-15)

# Hart (1968) double-precision cumulative normal as given by West (2005), tail N(-|x|)
_HART_NUM = (0.0352624965998911, 0.700383064443688, 6.37396220353165, 33.912866078383,
             112.079291497871, 221.213596169931, 220.206867912376)
_HART_DEN = (0.0883883476483184, 1.75566716318264, 16.064177579207, 86.7807322029461,
             296.564248779674, 637.333633378831, 793.826512519948, 440.413735824752)


def _horner_sql(coefs: tuple, x: str) -> str:
    # Polynomial with coefficients from the highest power down, written in nested form for SQL
    # Each step multiplies by x and adds the next coefficient
    expr = repr(coefs[0])
    for c in coefs[1:]:
        expr = f"({expr} * {x} + {c!r})"
    return expr


def normal_ppf_sql(p: str) -> str:
    # Inverse standard normal G(p) as a DuckDB expression, Wichura AS241 (PPND16)
    # Central region |p - 0.5| <= 0.425 and two tail regions split at r = 5, as in the published algorithm
    p = f"CAST({p} AS DOUBLE)"
    q = f"({p} - 0.5)"
    rc = f"(0.180625 - {q} * {q})"
    central = f"({q} * {_horner_sql(_AS241_A[::-1], rc)} / {_horner_sql(_AS241_B[::-1], rc)})"
    r = f"SQRT(-LN(LEAST({p}, 1.0 - ({p}))))"
    near = f"({r} - 1.6)"
    far = f"({r} - 5.0)"
    tail = (f"(CASE WHEN {r} <= 5.0 THEN {_horner_sql(_AS241_C[::-1], near)} / {_horner_sql(_AS241_D[::-1], near)} "
            f"ELSE {_horner_sql(_AS241_E[::-1], far)} / {_horner_sql(_AS241_F[::-1], far)} END)")
    return f"(CASE WHEN ABS({q}) <= 0.425 THEN {central} WHEN {q} < 0 THEN -{tail} ELSE {tail} END)"


def normal_ppf(p: float) -> float:
    # Python twin of normal_ppf_sql, used only to test the SQL against scipy
    # Same three regions and coefficients
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * _poly(_AS241_A, r) / _poly(_AS241_B, r)
    r = math.sqrt(-math.log(min(p, 1.0 - p)))
    v = _poly(_AS241_C, r - 1.6) / _poly(_AS241_D, r - 1.6) if r <= 5.0 else _poly(_AS241_E, r - 5.0) / _poly(_AS241_F, r - 5.0)
    return -v if q < 0 else v


def _poly(coefs_low_first: tuple, x: float) -> float:
    # Evaluate a polynomial given lowest-power-first coefficients
    # Horner's rule from the top coefficient down
    out = 0.0
    for c in reversed(coefs_low_first):
        out = out * x + c
    return out


def normal_cdf_sql(x: str) -> str:
    # Standard normal N(x) as a DuckDB expression (Hart 1968 via West 2005, double precision)
    # Rational function for |x| < 7.07, continued fraction beyond, 0 past 37; reflected for x > 0
    x = f"CAST({x} AS DOUBLE)"
    ax = f"ABS({x})"
    e = f"EXP(-{ax} * {ax} / 2.0)"
    rational = f"({e} * {_horner_sql(_HART_NUM, ax)} / {_horner_sql(_HART_DEN, ax)})"
    cf = f"({ax} + 0.65)"
    for k in (4.0, 3.0, 2.0, 1.0):
        cf = f"({ax} + {k} / {cf})"
    contfrac = f"({e} / {cf} / 2.506628274631)"
    tail = f"(CASE WHEN {ax} > 37.0 THEN 0.0 WHEN {ax} < 7.07106781186547 THEN {rational} ELSE {contfrac} END)"
    return f"(CASE WHEN ({x}) > 0 THEN 1.0 - {tail} ELSE {tail} END)"


def irb_k(pd_: float, lgd: float, r: float = MORTGAGE_CORRELATION) -> float:
    # Retail residential mortgage capital requirement K per unit EAD (CRE31.14), scipy reference
    # K = LGD x N[(1-R)^-0.5 G(PD) + (R/(1-R))^0.5 G(0.999)] - PD x LGD, no maturity adjustment, no 1.06
    z = (1.0 - r) ** -0.5 * norm.ppf(pd_) + (r / (1.0 - r)) ** 0.5 * norm.ppf(CONFIDENCE_LEVEL)
    return lgd * norm.cdf(z) - pd_ * lgd


def irb_k_sql(pd_: str, lgd: str, r: str = repr(MORTGAGE_CORRELATION)) -> str:
    # SQL twin of irb_k on column expressions; PD must already be floored and below 1
    # G(0.999) is a constant computed once with the same AS241 algorithm
    g999 = repr(normal_ppf(CONFIDENCE_LEVEL))
    pd_, lgd, r = (f"CAST({v} AS DOUBLE)" for v in (pd_, lgd, r))
    z = f"(POWER(1.0 - ({r}), -0.5) * {normal_ppf_sql(pd_)} + SQRT(({r}) / (1.0 - ({r}))) * {g999})"
    return f"(({lgd}) * {normal_cdf_sql(z)} - ({pd_}) * ({lgd}))"


def sa_ltv_band_sql(ltv_pct: str) -> str:
    # Standardised LTV band label from an LTV in percent (same labels as Module 1 capital_ltv_bands)
    # Upper bounds inclusive; anything above 100% falls in the open band
    whens = " ".join(f"WHEN {ltv_pct} <= {ub!r} THEN '{lab}'" for lab, ub in SA_LTV_BANDS if ub is not None)
    return f"(CASE {whens} ELSE '{SA_LTV_BANDS[-1][0]}' END)"


def sa_risk_weight_sql(income_producing: str, ltv_pct: str, defaulted: str, provision_share: str) -> str:
    # Standardised risk weight for a residential mortgage (verify CRE20.82, CRE20.85, CRE20.89-20.90)
    # Defaulted first (owner-occupied 100%; income-producing 150% or 100% by specific provision share), then LTV tables
    def table(rws: tuple) -> str:
        whens = " ".join(f"WHEN {ltv_pct} <= {ub!r} THEN {rw!r}" for (_, ub), rw in zip(SA_LTV_BANDS, rws) if ub is not None)
        return f"(CASE {whens} ELSE {rws[-1]!r} END)"

    ltv_pct = f"CAST({ltv_pct} AS DOUBLE)"
    return (
        f"(CASE WHEN {defaulted} AND NOT {income_producing} THEN {SA_RW_DEFAULTED_OWNER_OCCUPIED!r} "
        f"WHEN {defaulted} AND {provision_share} < {SA_DEFAULTED_PROVISION_THRESHOLD!r} THEN {SA_RW_DEFAULTED_LOW_PROVISION!r} "
        f"WHEN {defaulted} THEN {SA_RW_DEFAULTED_HIGH_PROVISION!r} "
        f"WHEN {income_producing} THEN {table(SA_RW_INCOME_PRODUCING)} ELSE {table(SA_RW_OWNER_OCCUPIED)} END)::DOUBLE"
    )


def sa_risk_weight(income_producing: bool, ltv_pct: float, defaulted: bool, provision_share: float) -> float:
    # Python twin of sa_risk_weight_sql for the second-way check
    # Same order: defaulted rules, then the band table for the occupancy group
    if defaulted:
        if not income_producing:
            return SA_RW_DEFAULTED_OWNER_OCCUPIED
        return SA_RW_DEFAULTED_LOW_PROVISION if provision_share < SA_DEFAULTED_PROVISION_THRESHOLD else SA_RW_DEFAULTED_HIGH_PROVISION
    rws = SA_RW_INCOME_PRODUCING if income_producing else SA_RW_OWNER_OCCUPIED
    for (_, ub), rw in zip(SA_LTV_BANDS, rws):
        if ub is None or ltv_pct <= ub:
            return rw
    return rws[-1]


def test_normal_sql_vs_scipy() -> tuple[bool, str]:
    # G(p) and N(x) in SQL against scipy on a grid covering the tails used by capital (p 1e-12 to 1 - 1e-12)
    # G within 1e-9 absolute; N within 1e-14 absolute everywhere and 1e-9 relative for x >= -6 (capital z >= -2.3 at the PD floor)
    ps = [1e-12, 1e-9, 1e-6, 1e-4, 5e-4, 1e-3, 0.01, 0.05, 0.075, 0.2, 0.5, 0.7, 0.925, 0.95, 0.99, 0.999, 1 - 1e-6, 1 - 1e-9]
    xs = [-38.0, -20.0, -8.0, -7.0, -5.0, -3.0, -1.5, -0.3, 0.0, 0.4, 1.0, 2.5, 6.0, 7.5, 9.0]
    con = duckdb.connect()
    g_err = max(abs(con.execute(f"SELECT {normal_ppf_sql(repr(p))}").fetchone()[0] - norm.ppf(p)) for p in ps)
    n_abs = n_rel = 0.0
    for x in xs:
        got = con.execute(f"SELECT {normal_cdf_sql(repr(x))}").fetchone()[0]
        want = norm.cdf(x)
        n_abs = max(n_abs, abs(got - want))
        if -6.0 <= x < 0:
            n_rel = max(n_rel, abs(got - want) / want)
    con.close()
    ok = g_err < 1e-9 and n_abs < 1e-14 and n_rel < 1e-9
    return ok, f"max |G_sql - scipy|={g_err:.1e} over {len(ps)} p; max |N_sql - scipy|={n_abs:.1e}, relative for -6 <= x < 0={n_rel:.1e} over {len(xs)} x"


def test_irb_k_known() -> tuple[bool, str]:
    # Hand-worked K for PD 1%, LGD 20%, R 0.15: G(0.01) = -2.326348, G(0.999) = 3.090232
    # z = -2.326348 / sqrt(0.85) + sqrt(0.15/0.85) x 3.090232 = -2.523284 + 1.298162 = -1.225122; N(z) = 0.110264
    # K = 0.20 x (0.110264 - 0.01) = 0.020053, risk weight = 12.5 x K = 25.07%
    hand = 0.20 * (0.110264 - 0.01)
    py = irb_k(0.01, 0.20)
    con = duckdb.connect()
    sql = con.execute(f"SELECT {irb_k_sql('0.01', '0.20')}").fetchone()[0]
    con.close()
    ok = abs(py - hand) < 5e-6 and abs(sql - py) <= 1e-12 * max(1.0, abs(py))
    return ok, f"hand K={hand:.6f}, scipy K={py:.9f}, SQL K={sql:.9f}, RW={12.5 * py:.4%}"


def test_sa_risk_weight_known() -> tuple[bool, str]:
    # One case per rule: owner-occupied LTV 50 -> 20% (inclusive bound), 75 -> 30%, 101 -> 70%; investor 85 -> 60%
    # Defaulted owner-occupied -> 100%; defaulted investor with 10% provisions -> 150%, with 25% -> 100%
    cases = [(False, 50.0, False, 0.0, 0.20), (False, 75.0, False, 0.0, 0.30), (False, 101.0, False, 0.0, 0.70),
             (True, 85.0, False, 0.0, 0.60), (False, 60.0, True, 0.0, 1.00), (True, 60.0, True, 0.10, 1.50),
             (True, 60.0, True, 0.25, 1.00)]
    con = duckdb.connect()
    bad = 0
    for ip, ltv, dflt, prov, want in cases:
        sql = con.execute(f"SELECT {sa_risk_weight_sql(str(ip).upper(), repr(ltv), str(dflt).upper(), repr(prov))}").fetchone()[0]
        bad += int(abs(sql - want) > 1e-15 or abs(sa_risk_weight(ip, ltv, dflt, prov) - want) > 1e-15)
    band = con.execute(f"SELECT {sa_ltv_band_sql('60.0')}, {sa_ltv_band_sql('60.01')}").fetchone()
    con.close()
    ok = bad == 0 and band == ("2: 50-60", "3: 60-80")
    return ok, f"{len(cases)} hand cases, mismatches={bad}; LTV 60 -> {band[0]}, 60.01 -> {band[1]}"


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Run every Module 5 known-answer self-test
    # Return (name, passed, detail) tuples ready for Checks.add
    tests = [
        ("self_test_normal_functions_vs_scipy", test_normal_sql_vs_scipy),
        ("self_test_irb_k_hand_worked", test_irb_k_known),
        ("self_test_standardised_risk_weights", test_sa_risk_weight_known),
    ]
    return [(name, *fn()) for name, fn in tests]
