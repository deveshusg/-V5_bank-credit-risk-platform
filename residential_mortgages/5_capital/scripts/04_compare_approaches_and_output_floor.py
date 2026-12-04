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

import capital_common as cc
from residential_mortgages.shared import Checks, connect, record_run, settings

APPROACHES = (("standardised", "standardised_rwa"), ("foundation_irb_benchmark", "firb_rwa"), ("advanced_irb", "airb_rwa"))


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 5.4 comparison of approaches and output floor")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def phase_in_case_sql(col: str) -> str:
    # Transitional output floor factor by calendar year of the snapshot (verify RBC90); NULL before the floor applied
    # 2028 and later take the fully phased 72.5%
    whens = " ".join(f"WHEN YEAR({col}) = {y} THEN {f!r}" for y, f in sorted(cc.OUTPUT_FLOOR_PHASE_IN.items()))
    return f"(CASE {whens} WHEN YEAR({col}) > {max(cc.OUTPUT_FLOOR_PHASE_IN)} THEN {cc.OUTPUT_FLOOR!r} END)"


def build_tables(con) -> None:
    # Loan-level join of the three approaches, the output floor per December, the comparison and densities by segment
    # Density everywhere is RWA over the drawn balance, one common denominator for all approaches
    con.execute(
        """
        CREATE TEMP TABLE loan_rwa AS
        SELECT s.snapshot_month, s.loan_id, s.occupancy_group, s.ltv_band, a.grade, s.balance,
               s.rwa AS rwa_standardised, f.rwa AS rwa_foundation_irb, a.rwa AS rwa_advanced_irb
        FROM standardised_rwa s
        JOIN firb_rwa f USING (snapshot_month, loan_id)
        JOIN airb_rwa a USING (snapshot_month, loan_id)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE output_floor AS
        SELECT snapshot_month, SUM(rwa_standardised) AS standardised_rwa, SUM(rwa_advanced_irb) AS advanced_irb_rwa,
               {cc.OUTPUT_FLOOR!r} * SUM(rwa_standardised) AS floor_amount,
               GREATEST(SUM(rwa_advanced_irb), {cc.OUTPUT_FLOOR!r} * SUM(rwa_standardised)) AS floored_rwa,
               SUM(rwa_advanced_irb) < {cc.OUTPUT_FLOOR!r} * SUM(rwa_standardised) AS binding,
               GREATEST(0.0, {cc.OUTPUT_FLOOR!r} * SUM(rwa_standardised) - SUM(rwa_advanced_irb)) AS floor_add_on,
               SUM(rwa_advanced_irb) / SUM(rwa_standardised) AS irb_to_standardised,
               {phase_in_case_sql('snapshot_month')} AS transitional_factor,
               GREATEST(SUM(rwa_advanced_irb), {phase_in_case_sql('snapshot_month')} * SUM(rwa_standardised)) AS transitional_floored_rwa
        FROM loan_rwa GROUP BY 1 ORDER BY 1
        """
    )
    rows = " UNION ALL ".join(
        f"SELECT snapshot_month, '{name}' AS approach, SUM(rwa_{col}) AS rwa FROM loan_rwa GROUP BY 1"
        for name, col in (("standardised", "standardised"), ("foundation_irb_benchmark", "foundation_irb"), ("advanced_irb", "advanced_irb"))
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE rwa_comparison AS
        WITH r AS ({rows} UNION ALL SELECT snapshot_month, 'advanced_irb_with_output_floor', floored_rwa FROM output_floor),
             b AS (SELECT snapshot_month, SUM(balance) AS balance FROM loan_rwa GROUP BY 1)
        SELECT snapshot_month, approach, rwa, balance, rwa / balance AS rwa_density,
               rwa * {cc.TOTAL_CAPITAL_MINIMUM!r} AS total_capital_minimum,
               rwa * ({cc.CET1_MINIMUM!r} + {cc.CONSERVATION_BUFFER!r}) AS cet1_with_buffer
        FROM r JOIN b USING (snapshot_month) ORDER BY 1, 2
        """
    )
    segs = " UNION ALL ".join(
        f"""SELECT snapshot_month, '{dim}' AS dimension, {col} AS segment, COUNT(*) AS loans, SUM(balance) AS balance,
                   SUM(rwa_standardised) AS rwa_standardised, SUM(rwa_foundation_irb) AS rwa_foundation_irb,
                   SUM(rwa_advanced_irb) AS rwa_advanced_irb
            FROM loan_rwa GROUP BY 1, 3"""
        for dim, col in (("occupancy group", "occupancy_group"), ("LTV band", "ltv_band"), ("grade", "grade"))
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE rwa_density_by_segment AS
        SELECT *, rwa_standardised / NULLIF(balance, 0) AS density_standardised,
               rwa_foundation_irb / NULLIF(balance, 0) AS density_foundation_irb,
               rwa_advanced_irb / NULLIF(balance, 0) AS density_advanced_irb,
               rwa_advanced_irb / NULLIF(rwa_standardised, 0) AS advanced_irb_to_standardised
        FROM ({segs}) ORDER BY 1, 2, 3
        """
    )


def run_checks(con, checks: Checks, cut: str) -> None:
    # Ties to the 5.1-5.3 summaries, keys of the three loan tables, floor properties, hand-worked floor arithmetic,
    # segment totals adding to the portfolio
    n_s, n_f, n_a, n_join = con.execute(
        "SELECT (SELECT COUNT(*) FROM standardised_rwa), (SELECT COUNT(*) FROM firb_rwa), (SELECT COUNT(*) FROM airb_rwa), (SELECT COUNT(*) FROM loan_rwa)"
    ).fetchone()
    checks.add("three_approaches_cover_the_same_loans", n_s == n_f == n_a == n_join,
               f"standardised={n_s:,}, F-IRB={n_f:,}, A-IRB={n_a:,}, joined one-to-one={n_join:,}")

    off = 0
    for name, summary in (("standardised", "standardised_rwa_summary"), ("foundation_irb_benchmark", "firb_rwa_summary"),
                          ("advanced_irb", "airb_rwa_summary")):
        off += con.execute(
            f"""SELECT COUNT(*) FROM rwa_comparison c FULL OUTER JOIN (SELECT snapshot_month, SUM(rwa) AS rwa FROM {summary} GROUP BY 1) s
                USING (snapshot_month) WHERE c.approach = '{name}' AND (s.rwa IS NULL OR ABS(c.rwa - s.rwa) > 1e-6 * GREATEST(s.rwa, 1))
                   OR (c.approach IS NULL)"""
        ).fetchone()[0]
        off += con.execute(
            f"""SELECT COUNT(*) FROM capital_requirement q JOIN rwa_comparison c USING (snapshot_month, approach)
                WHERE q.approach = '{name}' AND ABS(q.rwa - c.rwa) > 1e-6 * GREATEST(c.rwa, 1)"""
        ).fetchone()[0]
    n_dec = con.execute("SELECT COUNT(DISTINCT snapshot_month) FROM rwa_comparison").fetchone()[0]
    checks.add("totals_tie_to_steps_5_1_to_5_3", off == 0 and n_dec > 0,
               f"Decembers={n_dec}, December-approach totals differing from the step summaries or capital_requirement={off}")

    bad = con.execute(
        f"""SELECT COUNT(*) FROM output_floor WHERE floored_rwa < advanced_irb_rwa - 1e-9
                   OR floored_rwa < {cc.OUTPUT_FLOOR!r} * standardised_rwa - 1e-9
                   OR binding <> (floored_rwa > advanced_irb_rwa)
                   OR ABS(floored_rwa - advanced_irb_rwa - floor_add_on) > 1e-6"""
    ).fetchone()[0]
    checks.add("floored_rwa_at_least_irb_and_floor", bad == 0, f"Decembers breaking max(A-IRB, 72.5% x standardised) or the add-on={bad}")

    # Hand-worked floor: standardised 1,000 and A-IRB 600 -> floor 725 binds, add-on 125; A-IRB 800 -> floor does not bind
    hand = [(1000.0, 600.0, 725.0, True), (1000.0, 800.0, 800.0, False)]
    hand_ok = all(abs(max(a, cc.OUTPUT_FLOOR * s) - f) < 1e-9 and (a < cc.OUTPUT_FLOOR * s) == b for s, a, f, b in hand)
    sa, airb, floored, binding = con.execute(
        f"SELECT standardised_rwa, advanced_irb_rwa, floored_rwa, binding FROM output_floor WHERE snapshot_month = DATE '{cut}'").fetchone()
    floor = 0.725 * sa
    latest_ok = abs(floored - max(airb, floor)) < 1e-6 and binding == (airb < floor)
    checks.add("hand_worked_floor_arithmetic", hand_ok and latest_ok,
               f"typed cases (1,000 / 600 -> 725 binding; 1,000 / 800 -> 800 not binding) ok={hand_ok}; December {cut[:4]}: "
               f"0.725 x ${sa:,.0f} = ${floor:,.0f} vs A-IRB ${airb:,.0f} -> floored ${floored:,.0f}, binding={binding}")

    off, n = con.execute(
        """SELECT COUNT(*) FILTER (WHERE ABS(d.b - c.balance) > 1e-4 OR ABS(d.s - cs.rwa) > 1e-4 OR ABS(d.a - ca.rwa) > 1e-4 OR ABS(d.f - cf.rwa) > 1e-4), COUNT(*)
           FROM (SELECT snapshot_month, dimension, SUM(balance) AS b, SUM(rwa_standardised) AS s, SUM(rwa_advanced_irb) AS a,
                        SUM(rwa_foundation_irb) AS f FROM rwa_density_by_segment GROUP BY 1, 2) d
           JOIN rwa_comparison c ON c.snapshot_month = d.snapshot_month AND c.approach = 'advanced_irb'
           JOIN rwa_comparison cs ON cs.snapshot_month = d.snapshot_month AND cs.approach = 'standardised'
           JOIN rwa_comparison ca ON ca.snapshot_month = d.snapshot_month AND ca.approach = 'advanced_irb'
           JOIN rwa_comparison cf ON cf.snapshot_month = d.snapshot_month AND cf.approach = 'foundation_irb_benchmark'"""
    ).fetchone()
    checks.add("segment_totals_add_to_portfolio", off == 0 and n > 0, f"December x dimension totals={n}, differing from the portfolio={off}")


def write_outputs(con, out: Path, cut: str, sample: bool) -> list[Path]:
    # CSVs of the comparison and the floor, and the chart of RWA by approach per December with the 72.5% floor line
    # Shaded where the floor binds
    out.mkdir(parents=True, exist_ok=True)
    p1, p2 = out / "rwa_comparison.csv", out / "output_floor.csv"
    con.execute("SELECT * FROM rwa_comparison ORDER BY 1, 2").df().to_csv(p1, index=False)
    of = con.execute("SELECT * FROM output_floor ORDER BY 1").df()
    of.to_csv(p2, index=False)
    out.joinpath("rwa_density_by_segment.csv").write_text(con.execute("SELECT * FROM rwa_density_by_segment ORDER BY 1, 2, 3").df().to_csv(index=False))
    cmp_ = con.execute("SELECT * FROM rwa_comparison").df().pivot(index="snapshot_month", columns="approach", values="rwa")
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    years = [d.year for d in cmp_.index]
    series = (("standardised", "#E45756", "Standardised"), ("foundation_irb_benchmark", "#9D755D", "F-IRB benchmark"),
              ("advanced_irb", "#4C78A8", "A-IRB"))
    gap = cmp_.max().max() / 1e6 * 0.05
    placed = []
    for col, colour, label in sorted(series, key=lambda t: cmp_[t[0]].iloc[-1]):
        ax.plot(years, cmp_[col] / 1e6, color=colour, lw=2)
        y = cmp_[col].iloc[-1] / 1e6
        y = max([y] + [q + gap for q in placed])  # keep end labels apart
        placed.append(y)
        ax.text(years[-1] + 0.3, y, label, color=colour, fontsize=8, va="center")
    ax.plot(years, of.floor_amount / 1e6, color="black", ls="--", lw=1)
    ax.text(years[-1] + 0.3, of.floor_amount.iloc[-1] / 1e6, "Output floor\n72.5% x standardised", fontsize=8, va="center")
    for y, b in zip(years, of.binding):
        if b:
            ax.axvspan(y - 0.5, y + 0.5, color="grey", alpha=0.15, lw=0)
    ax.set_ylabel("RWA ($ millions)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(years[0] - 0.5, years[-1] + 3)
    ax.spines[["top", "right"]].set_visible(False)
    nb = int(of.binding.sum())
    last = of.iloc[-1]
    fig.suptitle(f"The output floor binds in {nb} of {len(of)} Decembers; at December {cut[:4]} A-IRB is {last.irb_to_standardised:.0%} of standardised",
                 x=0.06, ha="left", fontsize=12, fontweight="bold")
    ax.set_title(f"RWA by approach per December, {'sample' if sample else 'full'} database; grey = floor binding (RBC20.11, fully phased 72.5%)",
                 loc="left", fontsize=9)
    fig.tight_layout()
    p3 = out / "rwa_by_approach.png"
    fig.savefig(p3, facecolor="white")
    plt.close(fig)
    return [p1, p2, out / "rwa_density_by_segment.csv", p3]


def main() -> None:
    # Compare the three approaches and apply the output floor for every December, run every check, commit, write outputs
    # All writes and checks run in one transaction, committed only if every check passes
    args = parse_args()
    checks = Checks()
    cut = settings()["data"]["data_cut_month"] + "-01"
    out = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_tables(con)
            r = con.execute(f"SELECT * FROM output_floor WHERE snapshot_month = DATE '{cut}'").df().iloc[0]
            nb, nd = con.execute("SELECT COUNT(*) FILTER (WHERE binding), COUNT(*) FROM output_floor").fetchone()
            print(f"Database: {'sample' if args.sample else 'full'}; {nd} Decembers, output floor binding in {nb}")
            print(f"December {cut[:4]}: standardised RWA ${r.standardised_rwa:,.0f}, A-IRB ${r.advanced_irb_rwa:,.0f} "
                  f"({r.irb_to_standardised:.1%} of standardised), floor ${r.floor_amount:,.0f}, floored ${r.floored_rwa:,.0f}, binding={r.binding}")
            run_checks(con, checks, cut)
            checks.finish()
            record_run(con, "5.4", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        for p in write_outputs(con, out, cut, args.sample):
            print(f"Wrote {p.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
