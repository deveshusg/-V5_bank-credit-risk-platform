import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import binom, norm
from statsmodels.tsa.stattools import adfuller

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import regulatory_parameters

sys.path.insert(0, str(REPO_ROOT / "residential_mortgages" / "5_capital"))
from capital_common import PD_FLOOR as PD_FLOOR_CAPITAL, irb_k  # Module 5 retail mortgage K, imported, not changed

# Stress testing constant block: the balance sheet, income and costs are illustrative, not taken from any bank
ASSET_CORRELATION = float(regulatory_parameters()["mortgage_asset_correlation"]["value"])  # CRE31.14, used for the Vasicek link
CET1_MINIMUM = 0.045  # RBC20 (verify)
CONSERVATION_BUFFER = 0.025  # RBC30 (verify)
OPENING_CET1_RATIO = 0.12  # illustrative: opening CET1 = 12% of A-IRB RWA at the start of the stress
TAX_RATE = 0.21  # US federal corporate rate; losses give no tax credit in the stress (no deferred tax asset recognised)
PPNR_RATE = 0.0075  # illustrative annual pre-provision net revenue: net interest margin 1.25% less operating cost 0.50% of the performing book
HORIZON_QUARTERS = 20
MIN_QUARTER_LOANS = 1_000  # quarters with fewer performing loans are too thin to judge a quarterly default rate
ADF_SIGNIFICANCE = 0.05
MAX_LAG = 4


def conditional_pd(pd_: float | np.ndarray, r: float, z: float | np.ndarray) -> float | np.ndarray:
    # Vasicek default rate given the systematic factor Z (Z below 0 = worse than average)
    # p(Z) = N[(G(PD) - sqrt(R) Z) / sqrt(1 - R)]
    return norm.cdf((norm.ppf(pd_) - math.sqrt(r) * np.asarray(z)) / math.sqrt(1.0 - r))


def invert_z(default_rate: float, pd_: float, r: float) -> float:
    # State inversion: the factor Z at which the conditional PD equals the observed default rate
    # Z = (G(PD) - sqrt(1 - R) G(DR)) / sqrt(R); the observed rate must lie strictly inside (0, 1)
    return (norm.ppf(pd_) - math.sqrt(1.0 - r) * norm.ppf(default_rate)) / math.sqrt(r)


def invert_z_multi(rows: np.ndarray, defaults: np.ndarray, pds: np.ndarray, r: float) -> float:
    # Maximum-likelihood Z across grades: binomial defaults per grade at the conditional PD of each grade
    # Bounded scalar search on [-6, 6]; grades with zero defaults still inform the likelihood
    def nll(z: float) -> float:
        p = np.clip(conditional_pd(pds, r, z), 1e-15, 1 - 1e-15)
        return -float(binom.logpmf(defaults, rows, p).sum())

    res = minimize_scalar(nll, bounds=(-6.0, 6.0), method="bounded", options={"xatol": 1e-10})
    if not res.success:
        raise RuntimeError("Z search did not converge")
    return float(res.x)


def adf(series: np.ndarray) -> tuple[float, float, bool]:
    # Augmented Dickey-Fuller test with a constant, lag length by AIC (statsmodels)
    # Returns the statistic, the p-value and whether the unit root is rejected at 5%
    stat, p, *_ = adfuller(np.asarray(series, dtype=float), regression="c", autolag="AIC", result_object=False)
    return float(stat), float(p), bool(p < ADF_SIGNIFICANCE)


def empirical_logit(defaults: np.ndarray, loans: np.ndarray) -> np.ndarray:
    # Log-odds of a default rate that stays finite when a quarter has no defaults
    # log((d + 0.5) / (n - d + 0.5))
    d, n = np.asarray(defaults, float), np.asarray(loans, float)
    return np.log((d + 0.5) / (n - d + 0.5))


def test_vasicek_known() -> tuple[bool, str]:
    # With R near 0 the conditional PD at Z = 0 is the PD; with R = 0.15 at Z = 0 it is below the PD (median below mean)
    # Inversion round trip: Z -> conditional PD -> Z within 1e-10; hand case PD 1%, R 0.15, Z = -2: (-2.326348 + 0.387298 x 2) / 0.921954 = -1.683109 -> 4.6177%
    at0 = float(conditional_pd(0.02, 1e-12, 0.0))
    below = float(conditional_pd(0.02, 0.15, 0.0))
    trip = max(abs(invert_z(float(conditional_pd(p, 0.15, z)), p, 0.15) - z) for p in (0.001, 0.02, 0.2) for z in (-3.0, -0.5, 0.0, 1.7))
    hand = float(conditional_pd(0.01, 0.15, -2.0))
    want = norm.cdf((norm.ppf(0.01) + math.sqrt(0.15) * 2.0) / math.sqrt(0.85))
    ok = abs(at0 - 0.02) < 1e-9 and below < 0.02 and trip < 1e-10 and abs(hand - want) < 1e-15 and abs(hand - 0.046177) < 5e-6
    return ok, f"R~0, Z=0 -> {at0:.6f} (PD 0.02); R=0.15, Z=0 -> {below:.6f}; round-trip max error={trip:.1e}; PD 1%, Z=-2 -> {hand:.4%}"


def test_multi_z_known() -> tuple[bool, str]:
    # Three grades with defaults set to the expected number at Z = -1 recover Z close to -1 by maximum likelihood
    # Large counts so the rounding of expected defaults moves Z by less than 0.01
    pds = np.array([0.005, 0.02, 0.08])
    rows = np.array([2_000_000, 1_000_000, 500_000])
    defaults = np.round(rows * conditional_pd(pds, 0.15, -1.0)).astype(int)
    z = invert_z_multi(rows, defaults, pds, 0.15)
    return abs(z + 1.0) < 0.01, f"recovered Z={z:.5f} (true -1)"


def test_adf_known() -> tuple[bool, str]:
    # Seeded white noise must test stationary and a seeded random walk must not
    # 200 points each
    rng = np.random.default_rng(7)
    e = rng.standard_normal(200)
    s1, p1, ok1 = adf(e)
    s2, p2, ok2 = adf(np.cumsum(e))
    return ok1 and not ok2, f"white noise p={p1:.4f} (stationary={ok1}); random walk p={p2:.4f} (stationary={ok2})"


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Run every Module 6 known-answer self-test
    # Return (name, passed, detail) tuples ready for Checks.add
    tests = [("self_test_vasicek_and_inversion", test_vasicek_known), ("self_test_multi_grade_z", test_multi_z_known),
             ("self_test_adf", test_adf_known)]
    return [(name, *fn()) for name, fn in tests]


# Five-year projection engine shared by the severe projection (6.2) and the reverse stress test (6.3)
SCENARIO_EXTRA_QUARTERS = 4  # paths run 4 quarters past the horizon so the next-12-month changes of the challenger exist
SEVERE_START_SEARCH = ("2005-01-01", "2008-12-01")  # the severe path starts at the national house price peak in this window


def scenario_paths(hist: pd.DataFrame, kind: str, k_unemployment: float = 1.0, k_house_prices: float = 1.0,
                   long_run_growth_q: float = 0.0) -> pd.DataFrame:
    # Quarterly paths of unemployment, house price index and fed funds for the 24 quarters after the cut
    # Severe: the 2007-2011 changes from the house price peak, applied to today's levels (unemployment rise x k_u, house price
    # log-change x k_h); baseline: unemployment and fed funds flat, house prices growing at the development long-run rate
    now = hist.iloc[-1]
    n = HORIZON_QUARTERS + SCENARIO_EXTRA_QUARTERS
    h = np.arange(1, n + 1)
    if kind == "baseline":
        u = np.full(n, now.unemployment)
        hpi = now.hpi * (1.0 + long_run_growth_q) ** h
    else:
        win = hist[(hist.q_start >= pd.Timestamp(SEVERE_START_SEARCH[0])) & (hist.q_start <= pd.Timestamp(SEVERE_START_SEARCH[1]))]
        s = int(hist.index.get_loc(win.hpi.idxmax()))
        u = now.unemployment + k_unemployment * (hist.unemployment.iloc[s + h].to_numpy() - hist.unemployment.iloc[s])
        hpi = now.hpi * np.exp(k_house_prices * np.log(hist.hpi.iloc[s + h].to_numpy() / hist.hpi.iloc[s]))
    q0 = pd.Period(now.q_start, freq="Q")
    return pd.DataFrame({"quarter_ahead": h, "quarter": [str(q0 + int(i)) for i in h], "unemployment": u, "hpi": hpi,
                         "fed_funds": np.full(n, now.fed_funds)})


def driver_frame(hist: pd.DataFrame, path: pd.DataFrame) -> pd.DataFrame:
    # History followed by the scenario path, with the 4-quarter changes the satellite models use
    # Row index 0 is the first history quarter; the cut quarter is the last history row
    f = pd.concat([hist[["unemployment", "hpi", "fed_funds"]].reset_index(drop=True),
                   path[["unemployment", "hpi", "fed_funds"]]], ignore_index=True)
    f["unemployment_change_4q"] = f.unemployment - f.unemployment.shift(4)
    f["hpi_growth_4q"] = f.hpi / f.hpi.shift(4) - 1.0
    f["fed_funds_change_4q"] = f.fed_funds - f.fed_funds.shift(4)
    return f


def project(base: dict, hist: pd.DataFrame, path: pd.DataFrame) -> pd.DataFrame:
    # Quarter-by-quarter book projection under one scenario: default rate (ARDL), loss LGD (LGD link), losses, IFRS 9 allowance,
    # A-IRB RWA with stressed PDs, and the CET1 path; static balance sheet, EAD per grade held at its starting value
    g = base["grades"]
    f = driver_frame(hist, path)
    cut = len(hist) - 1
    y_prev, a_prev, cet1 = base["y_start"], base["allowance_0"], base["cet1_0"]
    ead_perf = float(g.ead.sum())
    rows = []
    for h in range(1, HORIZON_QUARTERS + 1):
        i = cut + h
        y = base["ardl"]["intercept"] + base["ardl"]["logit_default_rate_lag1"] * y_prev
        for name, b in base["ardl"].items():
            if name not in ("intercept", "logit_default_rate_lag1"):
                var, lag = name.rsplit("_lag", 1)
                y += b * f[var].iloc[i - int(lag)]
        y_prev = y
        dr_q = 1.0 / (1.0 + math.exp(-y))
        mult = dr_q / base["dr_ref"]
        d_g = 1.0 - (1.0 - np.minimum(0.999, g.pit_pd * mult)) ** 0.25
        d_lgd = base["lgd_slope"] * (f.hpi_growth_4q.iloc[i] - base["hpi_growth_0"])
        lgd_g = np.clip(g.pit_lgd + d_lgd, base["min_pit_lgd"], 1.0)
        losses = float((g.ead * d_g * lgd_g).sum())
        dr_ann = 1.0 - (1.0 - dr_q) ** 4
        s2 = float(np.clip(base["s2_0"] + base["s2_slope"] * (dr_ann - base["dr_ann_ref"]), 0.0, 1.0))
        # Coverage by stage moves with the annual default rate along the Module 4 history slopes, anchored at today's coverage
        cov = {st: float(np.clip(base[f"cov{st}_0"] + base["cov_slopes"][st] * (dr_ann - base["dr_ann_ref"]), 0.0, 1.0)) for st in (1, 2, 3)}
        allowance_perf = base["perf_balance"] * ((1.0 - s2) * cov[1] + s2 * cov[2])
        allowance_s3 = base["s3_balance"] * mult * cov[3]
        allowance = allowance_perf + allowance_s3
        charge = losses + allowance - a_prev
        pd_cap = np.clip(g.cap_pd * mult ** base["cap_elasticity"], PD_FLOOR_CAPITAL, 0.999)
        k_new = np.array([irb_k(p, l) for p, l in zip(pd_cap, g.cap_lgd)])
        rwa = float((g.rwa0 * k_new / g.k0).sum()) + base["rwa_defaulted"]
        ppnr = PPNR_RATE / 4.0 * ead_perf
        pre_tax = ppnr - charge
        tax = TAX_RATE * max(pre_tax, 0.0)
        opening = cet1
        cet1 = opening + pre_tax - tax
        u_next = f.unemployment.iloc[i + 4] - f.unemployment.iloc[i]
        h_next = f.hpi.iloc[i + 4] / f.hpi.iloc[i] - 1.0
        z = base["z"]["intercept"] + base["z"].get("unemployment_change_next_12m", 0.0) * u_next + base["z"].get("hpi_growth_next_12m", 0.0) * h_next
        rows.append(dict(quarter_ahead=h, quarter=path.quarter.iloc[h - 1], unemployment=f.unemployment.iloc[i], hpi_growth_4q=f.hpi_growth_4q.iloc[i],
                         default_rate_quarterly=dr_q, default_rate_annual=dr_ann, default_multiplier=mult,
                         challenger_default_rate_annual=float(conditional_pd(base["ttc_pd"], ASSET_CORRELATION, z)),
                         loss_lgd=float((g.ead * d_g * lgd_g).sum() / max((g.ead * d_g).sum(), 1e-12)), ead=ead_perf, losses=losses,
                         stage2_share=s2, allowance=allowance, impairment_charge=charge, ppnr=ppnr, pre_tax_profit=pre_tax, tax=tax,
                         rwa=rwa, opening_cet1=opening, cet1=cet1, cet1_ratio=cet1 / rwa))
        a_prev = allowance
    return pd.DataFrame(rows)


def load_base(con, cut: str) -> tuple[dict, pd.DataFrame]:
    # Starting point at the cut: grade inputs from A-IRB (Module 5) and point-in-time PD / LGD, Module 4 allowance by stage,
    # the 6.1 satellite coefficients, and the quarterly history the scenario paths start from
    hist = con.execute("SELECT q_start, quarter, unemployment, hpi, fed_funds, logit_default_rate, split FROM stress_quarterly_data ORDER BY q_start").df()
    hist["q_start"] = pd.to_datetime(hist.q_start)
    sat = con.execute("SELECT model, term, lag, coefficient FROM satellite_models").df()
    ardl = {("intercept" if r.term == "intercept" else f"{r.term}_lag{r.lag}"): r.coefficient
            for r in sat[sat.model == "ardl_logit_default_rate"].itertuples()}
    z = {r.term: r.coefficient for r in sat[sat.model == "vasicek_z_single"].itertuples()}
    lgd = {r.term: r.coefficient for r in sat[sat.model == "lgd_link"].itertuples()}
    g = con.execute(
        f"""SELECT a.grade, SUM(a.ead) AS ead, SUM(a.ead * a.pd) / SUM(a.ead) AS cap_pd, SUM(a.ead * a.lgd) / SUM(a.ead) AS cap_lgd,
                   SUM(a.rwa) AS rwa0, SUM(a.ead * p.pit_pd) / SUM(a.ead) AS pit_pd, SUM(a.ead * l.pit_lgd) / SUM(a.ead) AS pit_lgd
            FROM airb_rwa a JOIN pd_final p USING (snapshot_month, loan_id) JOIN loan_lgd l USING (snapshot_month, loan_id)
            WHERE a.snapshot_month = DATE '{cut}' AND NOT a.defaulted GROUP BY 1 ORDER BY 1"""
    ).df()
    g["k0"] = [irb_k(p, l) for p, l in zip(g.cap_pd, g.cap_lgd)]
    rwa_def = float(con.execute(f"SELECT COALESCE(SUM(rwa), 0) FROM airb_rwa WHERE snapshot_month = DATE '{cut}' AND defaulted").fetchone()[0])
    min_pit_lgd = float(con.execute(f"SELECT MIN(pit_lgd) FROM loan_lgd WHERE snapshot_month = DATE '{cut}'").fetchone()[0])
    st = con.execute(f"SELECT stage, gross_carrying_amount AS bal, ecl FROM ecl_summary WHERE snapshot_month = DATE '{cut}'").df().set_index("stage")
    bal = {s: float(st.bal.get(s, 0.0)) for s in (1, 2, 3)}
    ecl = {s: float(st.ecl.get(s, 0.0)) for s in (1, 2, 3)}

    # Stage 2 share of the performing book against the next 12 months' book default rate, December history up to development end
    dev_year = int(str(con.execute("SELECT MAX(snapshot_month) FROM model_sample_pd WHERE split = 'train'").fetchone()[0])[:4])
    s2h = con.execute(
        f"""SELECT v.year, v.default_rate, s.balance / SUM(s.balance) FILTER (WHERE s.stage < 3) OVER (PARTITION BY s.snapshot_month) AS share
            FROM stage_summary s JOIN vasicek_factors v ON v.year = YEAR(s.snapshot_month)
            WHERE MONTH(s.snapshot_month) = 12 AND v.year <= {dev_year} AND s.stage IN (1, 2)"""
    ).df()
    s2h = s2h.dropna()
    s2h = s2h.groupby("year").agg(default_rate=("default_rate", "first"), share=("share", "last")).reset_index()
    slope = float(np.polyfit(s2h.default_rate, s2h.share, 1)[0])
    # Coverage (allowance / gross carrying amount) by stage against the same default rate, December history to development end
    covh = con.execute(
        f"""SELECT e.stage, v.default_rate, e.coverage_ratio FROM ecl_summary e JOIN vasicek_factors v ON v.year = YEAR(e.snapshot_month)
            WHERE MONTH(e.snapshot_month) = 12 AND v.year <= {dev_year} AND e.coverage_ratio IS NOT NULL"""
    ).df()
    cov_slopes = {st: max(float(np.polyfit(c.default_rate, c.coverage_ratio, 1)[0]), 0.0) for st, c in covh.groupby("stage")}

    # ARDL value at the cut quarter from actual inputs: the reference level the stress multiplier is measured against
    f = driver_frame(hist, hist.iloc[:0])
    i = len(hist) - 1
    y_ref = ardl["intercept"] + ardl["logit_default_rate_lag1"] * hist.logit_default_rate.iloc[i - 1]
    for name, b in ardl.items():
        if name not in ("intercept", "logit_default_rate_lag1"):
            var, lag = name.rsplit("_lag", 1)
            y_ref += b * f[var].iloc[i - int(lag)]
    dr_ref = 1.0 / (1.0 + math.exp(-y_ref))
    # Elasticity of the capital PD to the point-in-time PD across development Decembers (log-log, EAD-weighted book averages):
    # the capital PD is a hybrid, so under stress it moves by multiplier ** elasticity rather than one-for-one
    cyc = con.execute(
        f"""SELECT YEAR(a.snapshot_month) AS year, SUM(a.ead * a.pd) / SUM(a.ead) AS cap, SUM(a.ead * p.pit_pd) / SUM(a.ead) AS pit
            FROM airb_rwa a JOIN pd_final p USING (snapshot_month, loan_id)
            WHERE NOT a.defaulted AND MONTH(a.snapshot_month) = 12 AND YEAR(a.snapshot_month) <= {dev_year} GROUP BY 1"""
    ).df()
    cap_elasticity = float(np.clip(np.polyfit(np.log(cyc.pit), np.log(cyc.cap), 1)[0], 0.0, 1.0))
    dev = hist[hist.split == "development"]
    lr_q = (dev.hpi.iloc[-1] / dev.hpi.iloc[0]) ** (1.0 / (len(dev) - 1)) - 1.0
    rwa0 = float(g.rwa0.sum()) + rwa_def
    base = dict(grades=g, ardl=ardl, z=z, ttc_pd=float(con.execute("SELECT MAX(ttc_pd) FROM vasicek_factors").fetchone()[0]),
                y_start=float(hist.logit_default_rate.iloc[-1]), dr_ref=dr_ref, dr_ann_ref=1.0 - (1.0 - dr_ref) ** 4,
                lgd_slope=float(lgd.get("hpi_growth_year", 0.0)), hpi_growth_0=float(f.hpi_growth_4q.iloc[i]), min_pit_lgd=min_pit_lgd,
                s2_0=bal[2] / (bal[1] + bal[2]), s2_slope=max(slope, 0.0),
                perf_balance=bal[1] + bal[2], s3_balance=bal[3], cov1_0=ecl[1] / bal[1], cov2_0=ecl[2] / bal[2],
                cov3_0=ecl[3] / bal[3] if bal[3] > 0 else 0.0, allowance_0=sum(ecl.values()), rwa_defaulted=rwa_def,
                rwa_0=rwa0, cap_elasticity=cap_elasticity, cov_slopes=cov_slopes, cet1_0=OPENING_CET1_RATIO * rwa0, long_run_growth_q=lr_q, s2_points=len(s2h))
    return base, hist
