import argparse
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
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.stats import norm

import capital_common as cc
from residential_mortgages.shared import Checks, connect, record_run, settings

# Economic capital and RAROC constant block (illustrative values, not Basel parameters)
SIMULATION_DRAWS = 200_000
SIMULATION_SEED = 20251201
EC_CONFIDENCE = 0.999
FUNDING_SPREAD = 0.010  # over the latest known fed funds rate
OPERATING_COST = 0.0025  # share of balance per year
HURDLE_RATE = 0.10
QUANTILES = (0.5, 0.9, 0.95, 0.99, 0.995, 0.999, 0.9995)
GRADE_GROUPS = (("grades 1-5", 1, 5), ("grades 6-10", 6, 10), ("grades 11-15", 11, 15))
EL_TOLERANCE = 0.005


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 5.5 economic capital and RAROC")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def grade_inputs(con) -> pd.DataFrame:
    # Per December and performing grade: loans, sum of LGD x EAD, and the loss-weighted PD (so grade EL = PD x sum LGD x EAD exactly)
    # Same capital PD, downturn LGD and EAD as A-IRB, so economic and regulatory capital differ only in correlation and granularity
    return con.execute(
        """SELECT snapshot_month, grade, COUNT(*) AS loans, SUM(lgd * ead) AS lgd_ead,
                  SUM(pd * lgd * ead) / NULLIF(SUM(lgd * ead), 0) AS pd, SUM(expected_loss) AS expected_loss, SUM(k * ead) AS airb_capital
           FROM airb_rwa WHERE NOT defaulted GROUP BY 1, 2 HAVING SUM(lgd * ead) > 0 ORDER BY 1, 2"""
    ).df()


def conditional_pd(pd_: np.ndarray, rho: float, z: np.ndarray) -> np.ndarray:
    # Vasicek conditional PD given the systematic factor Z (Z low = bad economy)
    # p(Z) = N[(G(PD) - sqrt(rho) Z) / sqrt(1 - rho)], one row per draw, one column per grade
    return norm.cdf((norm.ppf(pd_)[None, :] - np.sqrt(rho) * z[:, None]) / np.sqrt(1.0 - rho))


def simulate(g: pd.DataFrame, rho: float, z: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
    # Portfolio loss per draw: binomial defaults per grade at the conditional PD x average LGD x EAD per loan
    # With rng None the idiosyncratic term is off (infinite granularity): loss = sum of LGD x EAD x p(Z)
    p = conditional_pd(g["pd"].to_numpy(), rho, z)
    if rng is None:
        return p @ g.lgd_ead.to_numpy()
    defaults = rng.binomial(g.loans.to_numpy()[None, :].astype(np.int64), p)
    return defaults @ (g.lgd_ead / g.loans).to_numpy()


def vasicek_quantile(g: pd.DataFrame, rho: float, q: float) -> float:
    # Closed-form q-quantile of the infinitely granular one-factor loss: every grade at its conditional PD for Z = G(1 - q)
    # Loss falls as Z rises, so the loss quantile q sits at the factor quantile 1 - q
    return float(conditional_pd(g["pd"].to_numpy(), rho, np.array([norm.ppf(1.0 - q)]))[0] @ g.lgd_ead.to_numpy())


def build_distributions(con, rho_base: float):
    # Simulated loss distributions for every December under the base (implied) and the 0.15 sensitivity correlation
    # The same systematic draws are used for every December and correlation so the trend is not simulation noise
    gi = grade_inputs(con)
    rng_z = np.random.default_rng(SIMULATION_SEED)
    z = rng_z.standard_normal(SIMULATION_DRAWS)
    ec_rows, dist_rows, latest_losses = [], [], {}
    months = sorted(gi.snapshot_month.unique())
    for case, rho in (("base (implied, net of noise)", rho_base), ("sensitivity (Basel 0.15)", cc.MORTGAGE_CORRELATION)):
        for m in months:
            g = gi[gi.snapshot_month == m].reset_index(drop=True)
            loss = simulate(g, rho, z, np.random.default_rng(SIMULATION_SEED + 1))
            var = float(np.quantile(loss, EC_CONFIDENCE))
            el = float(g.expected_loss.sum())
            ec_rows.append(dict(snapshot_month=m, correlation_case=case, rho=rho, expected_loss=el, simulated_mean_loss=float(loss.mean()),
                                var_999=var, economic_capital=var - el, vasicek_var_999=vasicek_quantile(g, rho, EC_CONFIDENCE),
                                airb_capital=float(g.airb_capital.sum()), ead_lgd=float(g.lgd_ead.sum())))
            if m == months[-1]:
                latest_losses[case] = loss
                for q in QUANTILES:
                    dist_rows.append(dict(snapshot_month=m, correlation_case=case, rho=rho, quantile=q, loss=float(np.quantile(loss, q))))
                dist_rows.append(dict(snapshot_month=m, correlation_case=case, rho=rho, quantile=None, loss=float(loss.mean())))
    ec = pd.DataFrame(ec_rows)
    ec["ec_to_airb_capital"] = ec.economic_capital / ec.airb_capital
    return gi, z, ec, pd.DataFrame(dist_rows), latest_losses


def raroc_sql(cut: str, rho: float, ec_total: float, funding_rate: float) -> str:
    # RAROC by grade group and occupancy at the latest December; EC allocated by Euler contributions in the one-factor limit
    # Loan contribution = LGD x EAD x (p(Z at 99.9%) - PD) = the IRB K at the EC correlation; scaled so allocations add to the simulated EC
    groups = " ".join(f"WHEN CAST(a.grade AS INTEGER) BETWEEN {lo} AND {hi} THEN '{name}'" for name, lo, hi in GRADE_GROUPS)
    return f"""
        WITH loans AS (
            SELECT CASE {groups} END AS grade_group, s.occupancy_group, b.balance, b.note_rate / 100.0 AS note_rate,
                   a.expected_loss, {cc.irb_k_sql('a.pd', 'a.lgd', repr(rho))} * a.ead AS euler_contribution
            FROM airb_rwa a JOIN book_snapshots b USING (snapshot_month, loan_id) JOIN standardised_rwa s USING (snapshot_month, loan_id)
            WHERE a.snapshot_month = DATE '{cut}' AND NOT a.defaulted
        ),
        seg AS (
            SELECT grade_group, occupancy_group, COUNT(*) AS loans, SUM(balance) AS balance, SUM(note_rate * balance) AS interest_income,
                   SUM(balance) * {funding_rate!r} AS funding_cost, SUM(balance) * {OPERATING_COST!r} AS operating_cost,
                   SUM(expected_loss) AS expected_loss, SUM(euler_contribution) AS euler_contribution
            FROM loans GROUP BY 1, 2
        )
        SELECT *, interest_income - funding_cost - operating_cost - expected_loss AS risk_adjusted_return,
               {ec_total!r} * euler_contribution / SUM(euler_contribution) OVER () AS economic_capital,
               (interest_income - funding_cost - operating_cost - expected_loss)
                   / ({ec_total!r} * euler_contribution / SUM(euler_contribution) OVER ()) AS raroc,
               (interest_income - funding_cost - operating_cost - expected_loss)
                   / ({ec_total!r} * euler_contribution / SUM(euler_contribution) OVER ()) >= {HURDLE_RATE!r} AS above_hurdle
        FROM seg ORDER BY 1, 2
    """


def run_checks(con, checks: Checks, gi, z, ec, cut: str) -> None:
    # Analytic check against the Vasicek closed form, EL against sum PD x LGD x EAD, inputs against A-IRB, allocations adding up,
    # and one segment's RAROC worked by hand
    for name, ok, detail in cc.run_self_tests():
        checks.add(name, ok, detail)

    base = ec[ec.correlation_case.str.startswith("base")]
    g = gi[gi.snapshot_month == gi.snapshot_month.max()].reset_index(drop=True)
    rho = float(base.rho.iloc[0])
    sim = float(np.quantile(simulate(g, rho, z, None), EC_CONFIDENCE))
    closed = vasicek_quantile(g, rho, EC_CONFIDENCE)
    # Standard error of the simulated factor quantile, sqrt(q (1 - q) / n) / phi(z_q), turned into a loss band at +-3 standard errors
    se_z = np.sqrt(EC_CONFIDENCE * (1 - EC_CONFIDENCE) / len(z)) / norm.pdf(norm.ppf(1 - EC_CONFIDENCE))
    lo, hi = (float(conditional_pd(g["pd"].to_numpy(), rho, np.array([norm.ppf(1 - EC_CONFIDENCE) + s * 3 * se_z]))[0] @ g.lgd_ead.to_numpy())
              for s in (1, -1))
    checks.add("simulation_matches_vasicek_closed_form", lo <= sim <= hi,
               f"December {cut[:4]}, rho={rho:.4f}, idiosyncratic off: simulated 99.9% loss=${sim:,.0f} vs closed form ${closed:,.0f} "
               f"(+-3 standard errors of the factor quantile: ${lo:,.0f} to ${hi:,.0f})")

    worst = float((ec.simulated_mean_loss / ec.expected_loss - 1).abs().max())
    checks.add("simulated_el_matches_pd_lgd_ead", worst <= EL_TOLERANCE,
               f"{len(ec)} December x correlation runs, largest |simulated mean / sum PD x LGD x EAD - 1|={worst:.3%} (limit {EL_TOLERANCE:.1%})")

    off = con.execute(
        """SELECT COUNT(*) FROM (SELECT snapshot_month, SUM(expected_loss) AS el, SUM(k * ead) AS cap FROM airb_rwa WHERE NOT defaulted GROUP BY 1) a
           JOIN economic_capital e USING (snapshot_month)
           WHERE ABS(a.el - e.expected_loss) > 1e-6 * GREATEST(a.el, 1) OR ABS(a.cap - e.airb_capital) > 1e-6 * GREATEST(a.cap, 1)"""
    ).fetchone()[0]
    checks.add("el_and_airb_capital_tie_to_step_5_3", off == 0, f"December x correlation rows differing from airb_rwa={off}")

    tot, alloc, n = con.execute(
        f"""SELECT (SELECT economic_capital FROM economic_capital WHERE snapshot_month = DATE '{cut}' AND correlation_case LIKE 'base%'),
                   SUM(economic_capital), COUNT(*) FROM raroc_by_segment"""
    ).fetchone()
    checks.add("allocations_add_to_total_ec", n > 0 and abs(alloc - tot) <= 1e-6 * tot,
               f"{n} segments, allocated ${alloc:,.2f} vs total EC ${tot:,.2f}")

    # Hand-worked RAROC for the largest segment from its own column values: (interest - funding - operating - EL) / allocated EC
    r = con.execute("SELECT * FROM raroc_by_segment ORDER BY balance DESC LIMIT 1").df().iloc[0]
    ret = r.interest_income - r.funding_cost - r.operating_cost - r.expected_loss
    by_hand = ret / r.economic_capital
    checks.add("hand_worked_raroc", abs(by_hand - r.raroc) < 1e-12 and r.economic_capital > 0,
               f"{r.grade_group} / {r.occupancy_group}: (${r.interest_income:,.0f} - ${r.funding_cost:,.0f} - ${r.operating_cost:,.0f} "
               f"- ${r.expected_loss:,.0f}) / ${r.economic_capital:,.0f} = {by_hand:.2%} (stored {r.raroc:.2%})")


def plot(latest_losses: dict, ec: pd.DataFrame, out: Path, cut: str, sample: bool) -> Path:
    # Histogram of the latest-December simulated loss with EL, the 99.9% loss and EL + A-IRB capital marked
    # Base correlation only; the x axis is cut at the 99.95% loss so the body is visible
    case = next(k for k in latest_losses if k.startswith("base"))
    loss = latest_losses[case] / 1e6
    r = ec[(ec.correlation_case == case) & (ec.snapshot_month == ec.snapshot_month.max())].iloc[0]
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    ax.hist(loss[loss <= np.quantile(loss, 0.9995)], bins=120, color="#4C78A8", alpha=0.8)
    for x, colour, label in ((r.expected_loss, "black", "EL"), (r.var_999, "#E45756", "99.9% loss"),
                             (r.expected_loss + r.airb_capital, "#9D755D", "EL + A-IRB capital")):
        ax.axvline(x / 1e6, color=colour, ls="--", lw=1.2)
        ax.text(x / 1e6, ax.get_ylim()[1] * 0.92, f" {label}\n ${x / 1e6:,.2f}m", color=colour, fontsize=8, va="top")
    ax.set_xlabel("Portfolio credit loss ($ millions)")
    ax.set_ylabel("Simulated draws")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.1f}"))
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Economic capital ${r.economic_capital / 1e6:,.2f}m is {r.ec_to_airb_capital:.0%} of A-IRB capital at the implied "
                 f"correlation {r.rho:.3f}", x=0.06, ha="left", fontsize=12, fontweight="bold")
    ax.set_title(f"One-factor Gaussian copula, {SIMULATION_DRAWS:,} draws, binomial defaults by grade; performing book, December {cut[:4]}, "
                 f"{'sample' if sample else 'full'} database", loc="left", fontsize=9)
    fig.tight_layout()
    p = out / "loss_distribution.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def main() -> None:
    # Simulate loss distributions, compute economic capital and RAROC, run every check, commit, then write outputs
    # All writes and checks run in one transaction, committed only if every check passes
    args = parse_args()
    checks = Checks()
    cut = settings()["data"]["data_cut_month"] + "-01"
    out = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        rho_base = float(con.execute("SELECT implied_asset_correlation_net_of_sampling_noise FROM implied_correlation").fetchone()[0])
        fed = float(con.execute(
            f"SELECT federal_funds_known_pct FROM economy_monthly WHERE year = {int(cut[:4])} AND month = {int(cut[5:7])}").fetchone()[0])
        funding = fed / 100.0 + FUNDING_SPREAD
        gi, z, ec, dist, latest_losses = build_distributions(con, rho_base)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            for name, df in (("economic_capital", ec), ("loss_distribution", dist)):
                con.register("df_view", df)
                con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM df_view")
                con.unregister("df_view")
            ec_latest = float(ec[(ec.snapshot_month == ec.snapshot_month.max()) & ec.correlation_case.str.startswith("base")].economic_capital.iloc[0])
            con.execute(f"CREATE OR REPLACE TABLE raroc_by_segment AS {raroc_sql(cut, rho_base, ec_latest, funding)}")
            last = ec[ec.snapshot_month == ec.snapshot_month.max()]
            print(f"Database: {'sample' if args.sample else 'full'}; {ec.snapshot_month.nunique()} Decembers x 2 correlations, "
                  f"{SIMULATION_DRAWS:,} draws each; implied correlation {rho_base:.4f}; funding {funding:.2%} (fed funds {fed:.2f}% + 1.00%)")
            for r in last.itertuples(index=False):
                print(f"December {cut[:4]} {r.correlation_case}: EL=${r.expected_loss:,.0f}, 99.9% loss=${r.var_999:,.0f}, "
                      f"EC=${r.economic_capital:,.0f}, A-IRB capital=${r.airb_capital:,.0f} (EC / A-IRB {r.ec_to_airb_capital:.2f})")
            run_checks(con, checks, gi, z, ec, cut)
            checks.finish()
            record_run(con, "5.5", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        out.mkdir(parents=True, exist_ok=True)
        p1, p2 = out / "economic_capital.csv", out / "raroc_by_segment.csv"
        ec.to_csv(p1, index=False)
        con.execute("SELECT * FROM raroc_by_segment").df().to_csv(p2, index=False)
        for p in (p1, p2, plot(latest_losses, ec, out, cut, args.sample)):
            print(f"Wrote {p.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
