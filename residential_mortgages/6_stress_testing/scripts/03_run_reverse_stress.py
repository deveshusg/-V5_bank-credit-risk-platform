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
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

import stress_common as sc
from residential_mortgages.shared import Checks, connect, record_run, settings

K_GRID = np.round(np.arange(0.0, 3.0001, 0.1), 10)
K_TOLERANCE = 0.001
CET1_TOLERANCE = 0.0001  # 0.01 percentage points
MAX_BISECTIONS = 60
FAMILIES = {"joint unemployment and house prices": (True, True), "house prices only": (False, True)}


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 6.3 reverse stress test")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def run_k(base: dict, hist: pd.DataFrame, family: str, k: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Severe scenario with the shock scaled by k: both drivers in the joint family; house prices only in the second
    # family, with unemployment on the 6.2 severe path
    scale_u, scale_h = FAMILIES[family]
    path = sc.scenario_paths(hist, "severe", k_unemployment=k if scale_u else 1.0, k_house_prices=k if scale_h else 1.0)
    return sc.project(base, hist, path), path


def mahalanobis(hist: pd.DataFrame, proj: pd.DataFrame) -> tuple[float, float, float]:
    # Distance of the scenario's worst 4-quarter shock (largest unemployment rise, deepest house price growth) from the
    # joint distribution of 4-quarter changes in the development quarters
    f = sc.driver_frame(hist, hist.iloc[:0])
    dev = f[(hist.split == "development").to_numpy()][["unemployment_change_4q", "hpi_growth_4q"]].dropna()
    mu, cov = dev.mean().to_numpy(), np.cov(dev.to_numpy().T)
    x = np.array([proj.unemployment_change_4q.max(), proj.hpi_growth_4q.min()])
    return float(np.sqrt((x - mu) @ np.linalg.solve(cov, x - mu))), float(x[0]), float(x[1])


def summarise(base, hist, family: str, k: float) -> dict:
    # Minimum CET1 ratio over the 20 quarters, its quarter, and the plausibility distance of the scaled scenario
    # One projection per call through the shared 6.2 engine
    proj, path = run_k(base, hist, family, k)
    f = sc.driver_frame(hist, path).iloc[len(hist):len(hist) + sc.HORIZON_QUARTERS]
    d, du, dh = mahalanobis(hist, f)
    low = proj.loc[proj.cet1_ratio.idxmin()]
    return dict(family=family, k=k, min_cet1_ratio=float(low.cet1_ratio), quarter_of_minimum=int(low.quarter_ahead), distance=d,
                peak_unemployment_change_4q=du, trough_hpi_growth_4q=dh, peak_unemployment=float(proj.unemployment.max()),
                trough_house_price_index_vs_cut=float(path.hpi.iloc[:sc.HORIZON_QUARTERS].min() / hist.hpi.iloc[-1]))


def solve(base, hist, family: str, grid: pd.DataFrame) -> dict:
    # Smallest k where the minimum CET1 ratio reaches 4.5%: first grid point at or below, then bisection inside that step
    # Stops when the bracket is narrower than 0.001 and the minimum CET1 is within 0.01 points of 4.5%
    g = grid[grid.family == family].sort_values("k")
    hit = g[g.min_cet1_ratio <= sc.CET1_MINIMUM]
    if hit.empty:
        return dict(family=family, breaks=False, note=f"no break within the tested range (k up to {K_GRID[-1]:.1f})", **{
            k: v for k, v in g.iloc[-1].items() if k not in ("family",)})
    hi = float(hit.k.iloc[0])
    lo = float(g[g.k < hi].k.max()) if (g.k < hi).any() else 0.0
    best = summarise(base, hist, family, hi)
    for _ in range(MAX_BISECTIONS):
        mid = 0.5 * (lo + hi)
        r = summarise(base, hist, family, mid)
        if r["min_cet1_ratio"] <= sc.CET1_MINIMUM:
            hi, best = mid, r
        else:
            lo = mid
        if hi - lo < K_TOLERANCE and abs(best["min_cet1_ratio"] - sc.CET1_MINIMUM) < CET1_TOLERANCE:
            break
    return dict(breaks=True, note="breaks", **best)


def plot(grid: pd.DataFrame, res: pd.DataFrame, out: Path, sample: bool) -> Path:
    # Minimum CET1 ratio against k per family with the 4.5% line and each solution marked
    # k = 1 is the 6.2 severe scenario
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    bottom = max(float(grid.min_cet1_ratio.min()), -0.10)
    for n, ((fam, g), colour, ls) in enumerate(zip(grid.groupby("family"), ("#E45756", "#4C78A8"), ("-", "--"))):
        ax.plot(g.k, g.min_cet1_ratio, color=colour, lw=2, ls=ls, label=fam)
        r = res[res.family == fam].iloc[0]
        if r.breaks:
            ax.plot(r.k, r.min_cet1_ratio, "o", color=colour, markeredgecolor="black")
            ax.annotate(f"{fam}: k = {r.k:.3f}, distance {r.distance:.2f}", (r.k, r.min_cet1_ratio), xytext=(12, 14 + 14 * n),
                        textcoords="offset points", fontsize=8, color=colour)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.axhline(sc.CET1_MINIMUM, color="black", ls="--", lw=0.9)
    ax.text(0.02, sc.CET1_MINIMUM, "4.5% CET1 minimum", fontsize=8, va="bottom")
    ax.axvline(1.0, color="grey", lw=0.8, ls=":")
    ax.text(1.02, ax.get_ylim()[1] * 0.97, "6.2 severe (k = 1)", fontsize=8, va="top", color="grey")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Shock multiplier k (unemployment rise and house price log-change scaled from the 2007-2011 path)")
    ax.set_ylabel("Minimum CET1 ratio over 20 quarters")
    ax.set_xlim(0, K_GRID[-1])
    ax.set_ylim(bottom, None)
    ax.spines[["top", "right"]].set_visible(False)
    br = res[res.breaks]
    j = br.loc[br.distance.idxmin()] if len(br) else res.iloc[0]
    title = (f"CET1 breaks 4.5% at {j.k:.2f}x the 2007-2011 shock; most plausible: {j.family} (distance {j.distance:.1f})" if j.breaks
             else "CET1 stays above 4.5% up to 3x the 2007-2011 shock")
    fig.suptitle(title, x=0.06, ha="left", fontsize=12, fontweight="bold")
    ax.set_title(f"Reverse stress test, smallest k by bisection; plausibility = Mahalanobis distance of the worst 4-quarter shock; "
                 f"{'sample' if sample else 'full'} database", loc="left", fontsize=9)
    fig.tight_layout()
    p = out / "reverse_stress.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def main() -> None:
    # Search both scenario families over k, solve for the breaking k, run every check, commit, then write outputs
    # Every projection reuses the 6.2 engine and starting point
    args = parse_args()
    checks = Checks()
    cut = settings()["data"]["data_cut_month"] + "-01"
    out = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        base, hist = sc.load_base(con, cut)
        grid = pd.DataFrame([summarise(base, hist, fam, float(k)) for fam in FAMILIES for k in K_GRID])
        res = pd.DataFrame([solve(base, hist, fam, grid) for fam in FAMILIES])
        res = res[["family", "breaks", "k", "min_cet1_ratio", "quarter_of_minimum", "distance", "peak_unemployment", "peak_unemployment_change_4q",
                   "trough_hpi_growth_4q", "trough_house_price_index_vs_cut", "note"]]
        sev = con.execute("SELECT cet1_ratio FROM stress_projection WHERE scenario = 'severe' ORDER BY quarter_ahead").df().cet1_ratio.to_numpy()
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            for name, frame in (("reverse_stress_search", grid), ("reverse_stress_result", res)):
                con.register("frame_view", frame)
                con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame_view")
                con.unregister("frame_view")
            print(f"Database: {'sample' if args.sample else 'full'}; {len(grid)} grid projections over k 0-{K_GRID[-1]:.1f} in {len(FAMILIES)} families")
            for r in res.itertuples():
                print(f"{r.family}: " + (f"breaks at k={r.k:.3f}, min CET1 {r.min_cet1_ratio:.3%} in quarter {r.quarter_of_minimum}, "
                                         f"distance {r.distance:.2f}, peak unemployment {r.peak_unemployment:.1f}%, "
                                         f"house prices at trough {r.trough_house_price_index_vs_cut - 1:.0%} vs cut" if r.breaks else r.note))
            run_checks(checks, base, hist, grid, res, sev)
            checks.finish()
            record_run(con, "6.3", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        out.mkdir(parents=True, exist_ok=True)
        p1 = out / "reverse_stress_search.csv"
        grid.to_csv(p1, index=False)
        for p in (p1, plot(grid, res, out, args.sample)):
            print(f"Wrote {p.relative_to(REPO_ROOT)}")
    finally:
        con.close()


def run_checks(checks: Checks, base, hist, grid: pd.DataFrame, res: pd.DataFrame, sev: np.ndarray) -> None:
    # Monotone search grid, solution within tolerance when a break exists (WARN when none), k = 1 equals the 6.2 severe run
    # The k = 1 projection is recomputed and compared quarter by quarter with the stored 6.2 table
    for name, ok, detail in sc.run_self_tests():
        checks.add(name, ok, detail)
    rises = {f: int((np.diff(g.sort_values("k").min_cet1_ratio) > 1e-12).sum()) for f, g in grid.groupby("family")}
    checks.add("min_cet1_non_increasing_in_k", all(v == 0 for v in rises.values()),
               "grid steps where min CET1 rises with k: " + ", ".join(f"{f}={v}" for f, v in rises.items()))
    for r in res.itertuples():
        if r.breaks:
            checks.add(f"solution_within_tolerance_{'joint' if r.family.startswith('joint') else 'house_prices'}",
                       abs(r.min_cet1_ratio - sc.CET1_MINIMUM) < CET1_TOLERANCE,
                       f"{r.family}: k={r.k:.4f}, min CET1 {r.min_cet1_ratio:.4%} (|gap| {abs(r.min_cet1_ratio - sc.CET1_MINIMUM) * 100:.4f} points)")
        else:
            checks.warn(f"no_break_{'joint' if r.family.startswith('joint') else 'house_prices'}", r.note)
    one, _ = run_k(base, hist, "joint unemployment and house prices", 1.0)
    diff = float(np.max(np.abs(one.cet1_ratio.to_numpy() - sev))) if len(sev) == len(one) else float("inf")
    checks.add("k_1_equals_6_2_severe", diff == 0.0, f"{len(one)} quarters, largest CET1 ratio difference to stress_projection={diff:.1e}")


if __name__ == "__main__":
    main()
