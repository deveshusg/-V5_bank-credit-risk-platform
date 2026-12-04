import argparse
import itertools
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(MODULE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import statsmodels.api as sm

import stress_common as sc
from residential_mortgages.shared import Checks, connect, record_run, settings

# Candidate economic drivers of the quarterly default rate and the sign each must carry (+1 raises defaults)
DRIVERS = {"unemployment_change_4q": 1, "hpi_growth_4q": -1, "fed_funds_change_4q": 1}
DRIVER_LABELS = {"unemployment_change_4q": "the 4-quarter change in unemployment", "hpi_growth_4q": "4-quarter house price growth",
                 "fed_funds_change_4q": "the 4-quarter change in the fed funds rate"}
OOT_RMSE_WARN_SHARE = 0.50


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 6.1 satellite models")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def quarterly_data(con, cut: str, dev_end: str) -> pd.DataFrame:
    # Book-level quarterly default, cure, loss and prepayment rates with the economy (known-at monthly values averaged to quarters)
    # 4-quarter changes of unemployment and fed funds, 4-quarter growth of the national house price index; split by period
    df = con.execute(
        f"""
        WITH eco AS (
            SELECT MAKE_DATE(year, ((month - 1) // 3) * 3 + 1, 1) AS q_start,
                   AVG(unemployment_known_pct::DOUBLE) AS unemployment, AVG(national_hpi_known_sa::DOUBLE) AS hpi,
                   AVG(federal_funds_known_pct::DOUBLE) AS fed_funds, AVG(new_loan_rate_pct::DOUBLE) AS mortgage_rate
            FROM economy_monthly GROUP BY 1
        )
        SELECT p.quarter, p.q_start, p.performing_loans, p.defaults, p.default_rate, p.cure_rate, p.loss_rate, p.smm_full AS prepayment_rate,
               e.unemployment, e.hpi, e.fed_funds, e.mortgage_rate
        FROM portfolio_rates_quarterly p LEFT JOIN eco e USING (q_start)
        WHERE p.dimension = 'all' AND p.q_start <= DATE '{cut}'
        ORDER BY p.q_start
        """
    ).df()
    df["logit_default_rate"] = sc.empirical_logit(df.defaults, df.performing_loans)
    df["unemployment_change_4q"] = df.unemployment - df.unemployment.shift(4)
    df["hpi_growth_4q"] = df.hpi / df.hpi.shift(4) - 1.0
    df["fed_funds_change_4q"] = df.fed_funds - df.fed_funds.shift(4)
    dev = pd.Timestamp(dev_end)
    df["split"] = np.where(df.performing_loans < sc.MIN_QUARTER_LOANS, "thin",
                           np.where(pd.to_datetime(df.q_start) <= dev, "development", "test"))
    return df


def stationarity(df: pd.DataFrame) -> pd.DataFrame:
    # ADF in levels and first differences on the development quarters for the default rate and each economy series
    # A series enters the ARDL only in a stationary form
    dev = df[df.split == "development"]
    rows = []
    for col in ("logit_default_rate", "unemployment", "unemployment_change_4q", "hpi_growth_4q", "fed_funds", "fed_funds_change_4q"):
        s = dev[col].dropna().to_numpy()
        for form, x in (("level", s), ("first difference", np.diff(s))):
            stat, p, ok = sc.adf(x)
            rows.append(dict(series=col, form=form, observations=len(x), adf_statistic=stat, p_value=p, stationary=ok))
    return pd.DataFrame(rows)


def design(df: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, list[str]]:
    # Regressors for one ARDL specification: intercept, the default rate's own lag, each chosen driver at its chosen lag
    # Column names carry the lag, e.g. hpi_growth_4q_lag2
    x = pd.DataFrame({"intercept": 1.0, "logit_default_rate_lag1": df.logit_default_rate.shift(1)}, index=df.index)
    for var, lag in spec.items():
        x[f"{var}_lag{lag}"] = df[var].shift(lag)
    return x, list(x.columns)


def select_ardl(df: pd.DataFrame):
    # Every combination of drivers (each absent or at lag 0-4) fitted by OLS on the same development rows; lowest BIC among
    # models whose driver coefficients all carry the required sign; HAC standard errors (4 lags) for the chosen model
    dev_idx = df.index[df.split == "development"]
    full_x, _ = design(df, {v: lag for v in DRIVERS for lag in [sc.MAX_LAG]})
    lagged = pd.concat([df[v].shift(sc.MAX_LAG) for v in DRIVERS] + [df.logit_default_rate.shift(1)], axis=1)
    rows = [i for i in dev_idx if lagged.loc[i].notna().all() and df.loc[i, list(DRIVERS)].notna().all()]
    best = None
    tried = 0
    for choice in itertools.product([None] + list(range(sc.MAX_LAG + 1)), repeat=len(DRIVERS)):
        spec = {v: lag for v, lag in zip(DRIVERS, choice) if lag is not None}
        x, cols = design(df, spec)
        X, y = x.loc[rows].to_numpy(), df.loc[rows, "logit_default_rate"].to_numpy()
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        fit = sm.OLS(y, X).fit()
        tried += 1
        signs_ok = all(np.sign(fit.params[cols.index(f"{v}_lag{lag}")]) == DRIVERS[v] for v, lag in spec.items())
        if signs_ok and (best is None or fit.bic < best[0]):
            best = (fit.bic, spec, cols)
    _, spec, cols = best
    x, cols = design(df, spec)
    X, y = x.loc[rows].to_numpy(), df.loc[rows, "logit_default_rate"].to_numpy()
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": sc.MAX_LAG})
    return fit, spec, cols, rows, tried


def project_dynamic(df: pd.DataFrame, coefs: dict, start_y: float, idx: list) -> np.ndarray:
    # Dynamic projection: each quarter uses the model's own previous prediction for the lagged default rate
    # Drivers come from the data; used for the out-of-time test and in 6.2
    y_prev, out = start_y, []
    for i in idx:
        y = coefs["intercept"] + coefs["logit_default_rate_lag1"] * y_prev
        for name, b in coefs.items():
            if name not in ("intercept", "logit_default_rate_lag1"):
                var, lag = name.rsplit("_lag", 1)
                y += b * df[var].shift(int(lag)).loc[i]
        out.append(y)
        y_prev = y
    return np.array(out)


def vasicek_factors(con, dev_year: int, eco_dec: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    # Systematic factor Z per December from the following 12 months' defaults: book level against the development TTC rate,
    # and by maximum likelihood across grades against each grade PD (R = 0.15); with the economy over the same 12 months
    gb = con.execute("SELECT year, grade, rows, defaults, grade_pd FROM grade_backtest ORDER BY year, grade").df()
    book = gb.groupby("year")[["rows", "defaults"]].sum()
    ttc = float(book.loc[book.index <= dev_year, "defaults"].sum() / book.loc[book.index <= dev_year, "rows"].sum())
    rows = []
    for year, g in gb.groupby("year"):
        n, d = int(g.rows.sum()), int(g.defaults.sum())
        dr = d / n if 0 < d < n else (d + 0.5) / (n + 1.0)
        rows.append(dict(year=int(year), loans=n, defaults=d, default_rate=d / n, ttc_pd=ttc,
                         z_single=sc.invert_z(dr, ttc, sc.ASSET_CORRELATION),
                         z_multi=sc.invert_z_multi(g.rows.to_numpy(), g.defaults.to_numpy(), g.grade_pd.to_numpy(), sc.ASSET_CORRELATION)))
    z = pd.DataFrame(rows).merge(eco_dec, on="year", how="left")
    z["split"] = np.where(z.year <= dev_year, "development", "test")
    return z, ttc


def fit_signed(y: np.ndarray, X: pd.DataFrame, signs: dict, weights: np.ndarray | None = None):
    # OLS (or WLS) with HAC errors; drop any driver whose coefficient has the wrong sign and refit until all signs hold
    # Returns the fit and the kept column names (intercept always kept)
    cols = list(X.columns)
    while True:
        m = sm.WLS(y, X[cols].to_numpy(), weights=weights) if weights is not None else sm.OLS(y, X[cols].to_numpy())
        fit = m.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
        bad = [c for c in cols if c in signs and np.sign(fit.params[cols.index(c)]) != signs[c]]
        if not bad:
            return fit, cols
        cols.remove(bad[0])


def lgd_link(con, dev_year: int, eco_year: pd.DataFrame) -> tuple[pd.DataFrame, object, list]:
    # Realised workout LGD (EAD-weighted, resolved episodes) by default year against national house price growth that year
    # Weighted least squares by episodes on development years; house prices up -> LGD down
    lg = con.execute(
        """SELECT YEAR(default_month) AS year, COUNT(*) AS episodes, SUM(ead) AS ead,
                  SUM(realised_lgd_clipped * ead) / NULLIF(SUM(ead), 0) AS realised_lgd
           FROM workout_lgd WHERE NOT open_flag AND ead > 0 GROUP BY 1 ORDER BY 1"""
    ).df().merge(eco_year, on="year", how="left")
    lg["split"] = np.where(lg.year <= dev_year, "development", "test")
    dev = lg[(lg.split == "development") & lg.hpi_growth_year.notna()]
    X = pd.DataFrame({"intercept": 1.0, "hpi_growth_year": dev.hpi_growth_year})
    fit, cols = fit_signed(dev.realised_lgd.to_numpy(), X, {"hpi_growth_year": -1}, weights=dev.episodes.to_numpy())
    b = dict(zip(cols, fit.params))
    lg["fitted_lgd"] = (b["intercept"] + b.get("hpi_growth_year", 0.0) * lg.hpi_growth_year).clip(0, 1)
    return lg, fit, cols


def model_rows(name: str, fit, cols: list, kept: bool = True) -> list[dict]:
    # One satellite_models row per term with its lag parsed from the name, HAC standard error and p-value
    # Lag 0 for terms without a lag suffix
    out = []
    for i, c in enumerate(cols):
        term, lag = (c.rsplit("_lag", 1) + ["0"])[:2] if "_lag" in c else (c, "0")
        out.append(dict(model=name, term=term, lag=int(lag), coefficient=float(fit.params[i]), standard_error_hac=float(fit.bse[i]),
                        p_value=float(fit.pvalues[i]), kept=kept))
    return out


def main() -> None:
    # Build the quarterly data, stationarity tests, ARDL, Vasicek factors and LGD link, run every check, commit, write outputs
    # Fits run in Python on aggregated rows; all tables are written and checked in one transaction
    args = parse_args()
    checks = Checks()
    cut = settings()["data"]["data_cut_month"] + "-01"
    out = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        dev_end = str(con.execute("SELECT MAX(snapshot_month) FROM model_sample_pd WHERE split = 'train'").fetchone()[0])
        dev_year = int(dev_end[:4])
        df = quarterly_data(con, cut, dev_end)
        st = stationarity(df)
        fit, spec, cols, rows, tried = select_ardl(df)
        coefs = dict(zip(cols, fit.params))
        df["fitted_logit"] = np.nan
        x, _ = design(df, spec)
        df.loc[rows, "fitted_logit"] = x.loc[rows].to_numpy() @ fit.params
        test_idx = list(df.index[df.split == "test"])
        df.loc[test_idx, "fitted_logit"] = project_dynamic(df, coefs, float(df.loc[rows[-1], "logit_default_rate"]), test_idx)
        df["fitted_default_rate"] = 1.0 / (1.0 + np.exp(-df.fitted_logit))

        eco_m = con.execute("""SELECT year, month, unemployment_known_pct::DOUBLE AS u, national_hpi_known_sa::DOUBLE AS h
                               FROM economy_monthly WHERE month = 12 ORDER BY year""").df()
        eco_m["u_next"], eco_m["h_next"] = eco_m.u.shift(-1), eco_m.h.shift(-1)
        eco_dec = pd.DataFrame({"year": eco_m.year, "unemployment_change_next_12m": eco_m.u_next - eco_m.u,
                                "hpi_growth_next_12m": eco_m.h_next / eco_m.h - 1.0})
        eco_year = pd.DataFrame({"year": eco_m.year, "hpi_growth_year": eco_m.h / eco_m.h.shift(1) - 1.0})
        vz, ttc = vasicek_factors(con, dev_year, eco_dec)
        vdev = vz[(vz.split == "development") & vz.unemployment_change_next_12m.notna()]
        zX = pd.DataFrame({"intercept": 1.0, "unemployment_change_next_12m": vdev.unemployment_change_next_12m,
                           "hpi_growth_next_12m": vdev.hpi_growth_next_12m})
        zfit, zcols = fit_signed(vdev.z_single.to_numpy(), zX, {"unemployment_change_next_12m": -1, "hpi_growth_next_12m": 1})
        zb = dict(zip(zcols, zfit.params))
        vz["z_fitted"] = zb["intercept"] + sum(zb.get(c, 0.0) * vz[c] for c in ("unemployment_change_next_12m", "hpi_growth_next_12m"))
        lg, lfit, lcols = lgd_link(con, dev_year, eco_year)

        sat = pd.DataFrame(model_rows("ardl_logit_default_rate", fit, cols) + model_rows("vasicek_z_single", zfit, zcols)
                           + model_rows("lgd_link", lfit, lcols))
        fitdf = df.loc[df.fitted_logit.notna(), ["quarter", "q_start", "default_rate", "fitted_default_rate", "split"]].rename(
            columns={"default_rate": "actual_default_rate"})
        qdata = df.drop(columns=["fitted_logit", "fitted_default_rate"])

        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            for name, frame in (("stress_quarterly_data", qdata), ("stationarity_tests", st), ("satellite_models", sat),
                                ("satellite_fit", fitdf), ("vasicek_factors", vz), ("lgd_satellite", lg)):
                con.register("frame_view", frame)
                con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame_view")
                con.unregister("frame_view")
            print(f"Database: {'sample' if args.sample else 'full'}; quarters={len(df)} ({(df.split == 'development').sum()} development, "
                  f"{(df.split == 'test').sum()} test, {(df.split == 'thin').sum()} thin); ARDL rows={len(rows)}, models tried={tried}")
            print("ARDL chosen: own lag + " + (", ".join(f"{v} lag {l}" for v, l in spec.items()) or "no economy term")
                  + f"; Vasicek development TTC PD={ttc:.3%}; LGD link terms={lcols}")
            run_checks(checks, df, fit, spec, cols, rows, sat, vz, ttc)
            checks.finish()
            record_run(con, "6.1", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, frame in (("satellite_models", sat), ("satellite_fit", fitdf), ("vasicek_factors", vz)):
            paths.append(out / f"{name}.csv")
            frame.to_csv(paths[-1], index=False)
        paths.append(plot(df, spec, out, args.sample))
        for p in paths:
            print(f"Wrote {p.relative_to(REPO_ROOT)}")
    finally:
        con.close()


def run_checks(checks: Checks, df, fit, spec, cols, rows, sat, vz, ttc) -> None:
    # Self-tests, ARDL coefficients by numpy least squares, signs of kept terms, out-of-time RMSE, quarter gaps, Vasicek round trip
    # Each compares a stored result with an independent calculation
    for name, ok, detail in sc.run_self_tests():
        checks.add(name, ok, detail)

    x, _ = design(df, spec)
    beta, *_ = np.linalg.lstsq(x.loc[rows].to_numpy(), df.loc[rows, "logit_default_rate"].to_numpy(), rcond=None)
    diff = float(np.max(np.abs(beta - fit.params)))
    checks.add("ardl_coefficients_recomputed_with_numpy", diff < 1e-8, f"{len(cols)} coefficients, largest difference={diff:.1e}")

    need = {**DRIVERS, "unemployment_change_next_12m": -1, "hpi_growth_next_12m": 1, "hpi_growth_year": -1}
    wrong = [f"{r.model}:{r.term}" for r in sat.itertuples() if r.term in need and np.sign(r.coefficient) != need[r.term]]
    econ_terms = [f"{r.model}:{r.term} lag {r.lag}" for r in sat.itertuples() if r.term in need]
    checks.add("kept_terms_carry_required_signs", not wrong,
               f"economy terms kept: {', '.join(econ_terms) or 'none'}; wrong sign={wrong or 'none'}")

    dev = df.loc[rows]
    test = df[df.split == "test"]
    rmse = float(np.sqrt(np.mean((test.fitted_default_rate - test.default_rate) ** 2)))
    mean_dev = float(dev.default_rate.mean())
    detail = (f"{len(test)} test quarters, dynamic projection RMSE={rmse:.4%} against a development mean quarterly rate of {mean_dev:.4%} "
              f"({rmse / mean_dev:.0%}); in-sample R2={fit.rsquared:.3f}")
    if rmse > OOT_RMSE_WARN_SHARE * mean_dev:
        checks.warn("out_of_time_rmse", detail)
    else:
        checks.add("out_of_time_rmse", True, detail)

    # Levels of the default rate and house price growth may carry unit roots on short samples; the ARDL in levels is accepted
    # only if its residuals are stationary (no spurious regression, Engle-Granger logic)
    stat, p, ok = sc.adf(fit.resid)
    checks.add("ardl_residuals_stationary", ok, f"ADF on {len(fit.resid)} development residuals: statistic={stat:.2f}, p={p:.2e}")

    q = pd.PeriodIndex(df.quarter, freq="Q")
    gaps = sorted(set(pd.period_range(q.min(), q.max(), freq="Q")) - set(q))
    if gaps:
        checks.warn("no_quarter_gaps", f"missing quarters: {', '.join(map(str, gaps))}")
    else:
        checks.add("no_quarter_gaps", True, f"{len(q)} consecutive quarters {q.min()} to {q.max()}")

    rt = [abs(float(sc.conditional_pd(ttc, sc.ASSET_CORRELATION, r.z_single)) - (r.default_rate if 0 < r.defaults < r.loans
          else (r.defaults + 0.5) / (r.loans + 1.0))) for r in vz.itertuples()]
    checks.add("vasicek_factors_reproduce_default_rates", max(rt) < 1e-10,
               f"{len(vz)} years, largest |p(Z) - observed rate|={max(rt):.1e}; Z single from {vz.z_single.min():.2f} to {vz.z_single.max():.2f}")


def plot(df: pd.DataFrame, spec: dict, out: Path, sample: bool) -> Path:
    # Actual against fitted quarterly default rate, the out-of-time period shaded
    # Fitted is one quarter ahead in development and a dynamic projection in the test period
    d = df[df.fitted_default_rate.notna()]
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    t = pd.to_datetime(d.q_start)
    ax.plot(t, d.default_rate, color="#4C78A8", lw=1.5, label="Actual")
    ax.plot(t, d.fitted_default_rate, color="#E45756", lw=1.5, label="Fitted (ARDL)")
    test = d[d.split == "test"]
    if len(test):
        ax.axvspan(pd.to_datetime(test.q_start.min()), pd.to_datetime(test.q_start.max()), color="grey", alpha=0.15, lw=0)
        ax.text(pd.to_datetime(test.q_start.min()), ax.get_ylim()[1] * 0.95, " out of time (dynamic)", fontsize=8, va="top")
    ax.text(t.iloc[-1], d.default_rate.iloc[-1], " actual", color="#4C78A8", fontsize=8)
    ax.text(t.iloc[-1], d.fitted_default_rate.iloc[-1], " fitted", color="#E45756", fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=2))
    ax.set_ylabel("Quarterly default rate")
    ax.spines[["top", "right"]].set_visible(False)
    terms = " and ".join(f"{DRIVER_LABELS[v]} {l} quarters earlier" for v, l in spec.items()) or "no economy term"
    fig.suptitle(f"The quarterly default rate follows the economy through {terms}", x=0.06, ha="left", fontsize=12, fontweight="bold")
    ax.set_title(f"ARDL on the logit default rate with its own lag, development quarters only; {'sample' if sample else 'full'} database",
                 loc="left", fontsize=9)
    fig.tight_layout()
    p = out / "satellite_fit.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


if __name__ == "__main__":
    main()
