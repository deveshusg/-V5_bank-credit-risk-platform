import argparse
import math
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
from scipy.stats import norm

import stress_common as sc
from residential_mortgages.shared import Checks, connect, record_run, settings


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 6.2 five-year severe projection")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def run_checks(con, checks: Checks, base: dict, proj: pd.DataFrame, cut: str) -> None:
    # Self-tests, year-by-year CET1 reconciliation, baseline below severe, RWA recomputed in Python for one quarter,
    # quarter 0 against Modules 4 and 5, no negative RWA, rates and LGDs in range
    for name, ok, detail in sc.run_self_tests():
        checks.add(name, ok, detail)

    rec = proj.assign(year=(proj.quarter_ahead - 1) // 4 + 1).groupby(["scenario", "year"]).agg(
        opening=("opening_cet1", "first"), ppnr=("ppnr", "sum"), charge=("impairment_charge", "sum"), tax=("tax", "sum"), closing=("cet1", "last"))
    worst = float((rec.opening + rec.ppnr - rec.charge - rec.tax - rec.closing).abs().max())
    chain = float(max(abs(a - b) for s, p in proj.groupby("scenario") for a, b in zip(p.opening_cet1.iloc[1:], p.cet1.iloc[:-1])))
    checks.add("cet1_reconciles_year_by_year", worst < 1e-6 and chain == 0.0,
               f"{len(rec)} scenario-years: largest |opening + PPNR - charge - tax - closing|=${worst:.1e}; quarter-to-quarter carry exact={chain == 0.0}")

    yl = proj.assign(year=(proj.quarter_ahead - 1) // 4 + 1).pivot_table(index="year", columns="scenario", values="losses", aggfunc="sum")
    below = bool((yl.baseline < yl.severe).all())
    checks.add("baseline_losses_below_severe_every_year", below,
               "losses by year (baseline / severe, $k): " + "; ".join(f"Y{y} {r.baseline / 1e3:,.0f} / {r.severe / 1e3:,.0f}" for y, r in yl.iterrows()))

    # RWA of the severe quarter with the highest multiplier recomputed directly with scipy's normal functions
    sev = proj[proj.scenario == "severe"]
    r = sev.loc[sev.default_multiplier.idxmax()]
    g = base["grades"]
    total = base["rwa_defaulted"]
    for row in g.itertuples():
        p = min(max(row.cap_pd * r.default_multiplier ** base["cap_elasticity"], sc.PD_FLOOR_CAPITAL), 0.999)
        zz = norm.ppf(p) / math.sqrt(0.85) + math.sqrt(0.15 / 0.85) * norm.ppf(0.999)
        k = row.cap_lgd * (norm.cdf(zz) - p)
        total += row.rwa0 * k / row.k0
    checks.add("rwa_recomputed_for_one_quarter", abs(total - r.rwa) <= 1e-9 * r.rwa,
               f"severe quarter {int(r.quarter_ahead)} (multiplier {r.default_multiplier:.2f}): ${total:,.0f} vs projection ${r.rwa:,.0f}")

    rwa_m5, a_m4 = con.execute(
        f"""SELECT (SELECT SUM(rwa) FROM airb_rwa WHERE snapshot_month = DATE '{cut}'),
                   (SELECT SUM(ecl_weighted) FROM ecl_by_loan WHERE snapshot_month = DATE '{cut}')"""
    ).fetchone()
    d_rwa, d_a = abs(base["rwa_0"] / rwa_m5 - 1), abs(base["allowance_0"] / a_m4 - 1)
    checks.add("quarter_0_matches_modules_4_and_5", d_rwa < 0.01 and d_a < 0.01,
               f"RWA ${base['rwa_0']:,.0f} vs Module 5 ${rwa_m5:,.0f} ({d_rwa:.1e}); allowance ${base['allowance_0']:,.0f} vs Module 4 ${a_m4:,.0f} ({d_a:.1e})")

    bad = int(((proj.rwa <= 0) | (proj.default_rate_quarterly < 0) | (proj.default_rate_quarterly > 1) | (proj.loss_lgd < 0) | (proj.loss_lgd > 1)
               | (proj.allowance < 0) | (proj.losses < 0)).sum())
    checks.add("rwa_positive_and_rates_in_range", bad == 0, f"{len(proj)} scenario-quarters, rows with RWA <= 0 or a rate, LGD, loss or allowance out of range={bad}")


def plot(proj: pd.DataFrame, out: Path, sample: bool) -> Path:
    # CET1 ratio by quarter for baseline and severe with the 4.5% minimum and 7% (minimum plus buffer) lines
    # Starting point shown at quarter 0
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    for sname, colour in (("baseline", "#4C78A8"), ("severe", "#E45756")):
        p = proj[proj.scenario == sname]
        x = [0] + list(p.quarter_ahead)
        y = [sc.OPENING_CET1_RATIO] + list(p.cet1_ratio)
        ax.plot(x, y, color=colour, lw=2)
        ax.text(x[-1] + 0.3, y[-1], sname, color=colour, fontsize=9, va="center")
    for lvl, lab in ((sc.CET1_MINIMUM, "4.5% minimum"), (sc.CET1_MINIMUM + sc.CONSERVATION_BUFFER, "7% with buffer")):
        ax.axhline(lvl, color="black", ls="--", lw=0.9)
        ax.text(0.2, lvl, lab, fontsize=8, va="bottom")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Quarters after the data cut")
    ax.set_ylabel("CET1 ratio (CET1 / A-IRB RWA)")
    ax.set_xlim(0, sc.HORIZON_QUARTERS + 2.5)
    ax.set_xticks(range(0, sc.HORIZON_QUARTERS + 1, 4))
    ax.set_ylim(0, max(proj.cet1_ratio.max(), sc.OPENING_CET1_RATIO) * 1.1)
    ax.spines[["top", "right"]].set_visible(False)
    sev = proj[proj.scenario == "severe"]
    low = sev.loc[sev.cet1_ratio.idxmin()]
    fig.suptitle(f"Under the severe scenario CET1 falls to {low.cet1_ratio:.1%} in quarter {int(low.quarter_ahead)}, "
                 f"{'above' if low.cet1_ratio >= sc.CET1_MINIMUM else 'below'} the 4.5% minimum", x=0.06, ha="left", fontsize=12, fontweight="bold")
    ax.set_title(f"2007-2011 US house price and unemployment path applied from the cut; static balance sheet, opening CET1 12% "
                 f"(illustrative); {'sample' if sample else 'full'} database", loc="left", fontsize=9)
    fig.tight_layout()
    p = out / "cet1_path.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def main() -> None:
    # Build the baseline and severe paths, project 20 quarters, run every check, commit, then write outputs
    # Projection runs in Python on grade-level aggregates; all tables are written and checked in one transaction
    args = parse_args()
    checks = Checks()
    cut = settings()["data"]["data_cut_month"] + "-01"
    out = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        base, hist = sc.load_base(con, cut)
        paths = {"baseline": sc.scenario_paths(hist, "baseline", long_run_growth_q=base["long_run_growth_q"]),
                 "severe": sc.scenario_paths(hist, "severe")}
        proj = pd.concat([sc.project(base, hist, p).assign(scenario=s) for s, p in paths.items()], ignore_index=True)
        scen = pd.concat([sc.driver_frame(hist, p).iloc[len(hist):].assign(scenario=s, quarter_ahead=p.quarter_ahead.to_numpy(),
                                                                           quarter=p.quarter.to_numpy())
                          for s, p in paths.items()], ignore_index=True)
        scen = scen[scen.quarter_ahead <= sc.HORIZON_QUARTERS][["scenario", "quarter_ahead", "quarter", "unemployment", "hpi", "hpi_growth_4q",
                                                                "unemployment_change_4q", "fed_funds"]]
        cols = ["scenario", "quarter_ahead", "quarter"] + [c for c in proj.columns if c not in ("scenario", "quarter_ahead", "quarter")]
        proj = proj[cols]
        recon = proj[["scenario", "quarter_ahead", "quarter", "opening_cet1", "ppnr", "impairment_charge", "tax", "cet1"]].rename(
            columns={"cet1": "closing_cet1"})
        recon["difference"] = recon.opening_cet1 + recon.ppnr - recon.impairment_charge - recon.tax - recon.closing_cet1
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            for name, frame in (("stress_scenarios", scen), ("stress_projection", proj), ("stress_reconciliation", recon)):
                con.register("frame_view", frame)
                con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame_view")
                con.unregister("frame_view")
            print(f"Database: {'sample' if args.sample else 'full'}; start {cut[:7]}: A-IRB RWA ${base['rwa_0']:,.0f}, allowance ${base['allowance_0']:,.0f}, "
                  f"opening CET1 ${base['cet1_0']:,.0f}; ARDL reference quarterly default rate {base['dr_ref']:.3%}; "
                  f"Stage 2 link slope {base['s2_slope']:.2f} ({base['s2_points']} Decembers); capital PD elasticity {base['cap_elasticity']:.2f}; "
                  f"coverage slopes by stage {', '.join(f'{k}: {v:.3f}' for k, v in base['cov_slopes'].items())}")
            for s, p in proj.groupby("scenario"):
                low = p.loc[p.cet1_ratio.idxmin()]
                print(f"{s}: 5-year losses ${p.losses.sum():,.0f}, peak annual default rate {p.default_rate_annual.max():.2%}, "
                      f"minimum CET1 ratio {low.cet1_ratio:.2%} in quarter {int(low.quarter_ahead)}, final {p.cet1_ratio.iloc[-1]:.2%}")
            run_checks(con, checks, base, proj, cut)
            checks.finish()
            record_run(con, "6.2", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        out.mkdir(parents=True, exist_ok=True)
        p1 = out / "stress_projection.csv"
        proj.to_csv(p1, index=False)
        for p in (p1, plot(proj, out, args.sample)):
            print(f"Wrote {p.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
