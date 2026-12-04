import argparse
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
ECL_DIR = REPO_ROOT / "residential_mortgages" / "4_ifrs9_provisions"
for p in (str(REPO_ROOT), str(MODULE_DIR), str(ECL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

import capital_common as cc
import ecl_common
from residential_mortgages.shared import Checks, check_close_to_recompute, connect, record_run, settings

PYTHON_RECOMPUTE_CAP = 100_000
TIER2_EXCESS_CAP_SHARE = 0.006  # excess provisions count in Tier 2 up to 0.6% of credit RWA (verify CRE35)
MONOTONE_PD_MAX = 0.25  # retail K rises with PD up to about 29%; the highest capital PD is about 23%


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 5.3 advanced IRB RWA")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def in_default_lgd_sql() -> str:
    # LGD in-default for defaulted loans: the Module 3 best-estimate component LGD with the property value cut by the
    # state downturn house price fall (the possible adverse change during the recovery period), floored at 5%
    raw = ecl_common.forward_lgd_sql("f.p_no_cure", "f.property_value_now", "(1.0 - dt.fall)", "f.forced_sale_discount",
                                     "f.costs_over_ead", "f.ead_now")
    return f"GREATEST({cc.MORTGAGE_LGD_FLOOR!r}, {raw})"


def book_source_sql(cut: str) -> str:
    # Every December book row with A-IRB inputs: performing from pd_final, loan_lgd, loan_ead; defaulted from Module 3 EL
    # and Module 4's point-in-time LGD components; the downturn fall is the state value Module 3 used, national if absent
    return f"""
        WITH falls AS (SELECT state, used AS fall FROM downturn_house_price_fall),
             national AS (SELECT MAX(used) AS fall FROM downturn_house_price_fall WHERE national_fallback_applied)
        SELECT b.snapshot_month,
               b.loan_id,
               (b.default_status_adjusted <> 'performing') AS defaulted,
               CASE WHEN b.default_status_adjusted = 'performing' THEN p.grade ELSE 'D' END AS grade,
               CASE WHEN b.default_status_adjusted = 'performing' THEN GREATEST(p.capital_pd, {cc.PD_FLOOR!r}) ELSE 1.0 END::DOUBLE AS pd,
               CASE WHEN b.default_status_adjusted = 'performing' THEN GREATEST(l.capital_lgd, {cc.MORTGAGE_LGD_FLOOR!r})
                    ELSE {in_default_lgd_sql()} END::DOUBLE AS lgd,
               CASE WHEN b.default_status_adjusted = 'performing' THEN NULL ELSE e.pit_lgd END::DOUBLE AS lgd_best_estimate,
               CASE WHEN b.default_status_adjusted = 'performing' THEN d.capital_ead ELSE e.capital_ead END::DOUBLE AS ead
        FROM book_snapshots b
        LEFT JOIN pd_final p ON p.snapshot_month = b.snapshot_month AND p.loan_id = b.loan_id
        LEFT JOIN loan_lgd l ON l.snapshot_month = b.snapshot_month AND l.loan_id = b.loan_id
        LEFT JOIN loan_ead d ON d.snapshot_month = b.snapshot_month AND d.loan_id = b.loan_id
        LEFT JOIN expected_loss e ON e.snapshot_month = b.snapshot_month AND e.loan_id = b.loan_id
        LEFT JOIN forward_lgd_inputs f ON f.snapshot_month = b.snapshot_month AND f.loan_id = b.loan_id
        LEFT JOIN falls fs ON fs.state = b.property_state
        CROSS JOIN national n
        CROSS JOIN LATERAL (SELECT COALESCE(fs.fall, n.fall) AS fall) dt
        WHERE MONTH(b.snapshot_month) = 12 AND b.snapshot_month <= DATE '{cut}'
    """


def airb_select_sql(source: str) -> str:
    # K, RWA and EL per loan from a source with defaulted, pd, lgd, lgd_best_estimate and ead
    # Performing: retail mortgage K (R = 0.15); defaulted: K = max(0, LGD in-default - best-estimate EL), EL = ELBE x EAD
    k = cc.irb_k_sql("pd", "lgd")
    return f"""
        SELECT *, k * {cc.RWA_SCALING!r} * ead AS rwa,
               CASE WHEN defaulted THEN lgd_best_estimate ELSE pd * lgd END * ead AS expected_loss
        FROM (
            SELECT *, {cc.MORTGAGE_CORRELATION!r} AS r,
                   CASE WHEN defaulted THEN GREATEST(0.0, lgd - lgd_best_estimate) ELSE {k} END AS k
            FROM ({source})
        )
    """


def build_tables(con, cut: str) -> None:
    # Loan-level A-IRB table, the summary by December and grade, capital requirement rows and the EL-provision comparison
    # Eligible provisions are the Module 4 allowance; excess on defaulted loans may not cover a shortfall on performing ones
    con.execute(f"CREATE OR REPLACE TABLE airb_rwa AS {airb_select_sql(book_source_sql(cut))} ORDER BY 1, 2")
    con.execute(
        """
        CREATE OR REPLACE TABLE airb_rwa_summary AS
        SELECT a.snapshot_month, a.grade, MIN(m.grade_order) AS grade_order, MIN(m.grade_pd) AS grade_pd,
               COUNT(*) AS loans, SUM(a.ead) AS ead,
               SUM(a.ead * a.pd) / NULLIF(SUM(a.ead), 0) AS ead_weighted_pd, SUM(a.ead * a.lgd) / NULLIF(SUM(a.ead), 0) AS ead_weighted_lgd,
               SUM(a.rwa) AS rwa, SUM(a.rwa) / NULLIF(SUM(a.ead), 0) AS average_risk_weight, SUM(a.expected_loss) AS expected_loss
        FROM airb_rwa a LEFT JOIN master_rating_scale m USING (grade)
        GROUP BY 1, 2 ORDER BY 1, 3
        """
    )
    con.execute("DELETE FROM capital_requirement WHERE approach = 'advanced_irb'")
    con.execute(
        f"""
        INSERT INTO capital_requirement
        SELECT snapshot_month, 'advanced_irb', SUM(rwa),
               SUM(rwa) * {cc.CET1_MINIMUM!r}, SUM(rwa) * {cc.TIER1_MINIMUM!r}, SUM(rwa) * {cc.TOTAL_CAPITAL_MINIMUM!r},
               SUM(rwa) * {cc.CONSERVATION_BUFFER!r}, SUM(rwa) * ({cc.CET1_MINIMUM!r} + {cc.CONSERVATION_BUFFER!r})
        FROM airb_rwa GROUP BY 1
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE el_provision_comparison AS
        WITH el AS (
            SELECT snapshot_month, SUM(expected_loss) FILTER (WHERE NOT defaulted) AS el_performing,
                   COALESCE(SUM(expected_loss) FILTER (WHERE defaulted), 0) AS el_defaulted, SUM(rwa) AS credit_rwa
            FROM airb_rwa GROUP BY 1
        ),
        prov AS (
            SELECT e.snapshot_month, SUM(e.ecl_weighted) FILTER (WHERE e.stage < 3) AS provisions_performing,
                   COALESCE(SUM(e.ecl_weighted) FILTER (WHERE e.stage = 3), 0) AS provisions_defaulted
            FROM ecl_by_loan e JOIN (SELECT DISTINCT snapshot_month FROM airb_rwa) d USING (snapshot_month) GROUP BY 1
        ),
        gap AS (
            SELECT *, provisions_performing - el_performing AS gap_performing, provisions_defaulted - el_defaulted AS gap_defaulted
            FROM el JOIN prov USING (snapshot_month)
        ),
        net AS (
            SELECT *, CASE WHEN gap_performing >= 0 THEN gap_performing + gap_defaulted
                           ELSE gap_performing + LEAST(gap_defaulted, 0) END AS net_gap
            FROM gap
        )
        SELECT snapshot_month, el_performing, el_defaulted, el_performing + el_defaulted AS expected_loss,
               provisions_performing, provisions_defaulted, provisions_performing + provisions_defaulted AS eligible_provisions,
               GREATEST(-net_gap, 0) AS shortfall, GREATEST(net_gap, 0) AS excess, credit_rwa,
               {TIER2_EXCESS_CAP_SHARE!r} * credit_rwa AS tier2_cap, LEAST(GREATEST(net_gap, 0), {TIER2_EXCESS_CAP_SHARE!r} * credit_rwa) AS tier2_addition,
               GREATEST(-net_gap, 0) AS cet1_deduction
        FROM net ORDER BY 1
        """
    )


def hand_worked_check(con, checks: Checks) -> None:
    # Performing loan typed in: PD 1%, LGD 20%, EAD 200,000; G(0.01) = -2.326348, / sqrt(0.85) = -2.523277,
    # + sqrt(0.15 / 0.85) x G(0.999) = 1.298157 -> z = -1.225120, N(z) = 0.110265; K = 0.20 x (0.110265 - 0.01) = 0.020053;
    # RWA = 0.020053 x 12.5 x 200,000 = 50,132; EL = 0.01 x 0.20 x 200,000 = 400
    # Defaulted loan typed in: LGD in-default 30%, best-estimate 12%, EAD 100,000: K = 0.30 - 0.12 = 0.18,
    # RWA = 0.18 x 12.5 x 100,000 = 225,000; EL = 0.12 x 100,000 = 12,000
    src = ("SELECT * FROM (VALUES (FALSE, 0.01, 0.20, NULL, 200000.0), (TRUE, 1.0, 0.30, 0.12, 100000.0)) "
           "t(defaulted, pd, lgd, lgd_best_estimate, ead)")
    perf, dflt = ([float(v) for v in r] for r in con.execute(f"SELECT k, rwa, expected_loss FROM ({airb_select_sql(src)})").fetchall())
    ok = (abs(perf[0] - 0.020053) < 5e-7 and abs(perf[1] - 50_132) < 1.0 and abs(perf[2] - 400) < 1e-9
          and abs(dflt[0] - 0.18) < 1e-12 and abs(dflt[1] - 225_000) < 1e-6 and abs(dflt[2] - 12_000) < 1e-6)
    checks.add("hand_worked_loans", ok, f"performing: K={perf[0]:.6f} (hand 0.020053), RWA=${perf[1]:,.2f} (hand $50,132), EL=${perf[2]:,.0f}; "
               f"defaulted: K={dflt[0]:.2f}, RWA=${dflt[1]:,.0f} (hand $225,000), EL=${dflt[2]:,.0f} (hand $12,000)")


def run_checks(con, checks: Checks, cut: str, sample: bool) -> None:
    # Self-tests, hand-worked loans, keys against the book and Module 2-3 tables, floors, scipy recompute, EL against Module 3,
    # monotonicity grid, summary, comparison and capital recomputed
    for name, ok, detail in cc.run_self_tests():
        checks.add(name, ok, detail)
    hand_worked_check(con, checks)

    parts = []
    for tbl in ("pd_final", "loan_lgd", "loan_ead"):
        parts.append(f"""(SELECT COUNT(*) FROM (SELECT snapshot_month, loan_id FROM {tbl} WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut}')
                          ANTI JOIN (SELECT * FROM airb_rwa WHERE NOT defaulted) USING (snapshot_month, loan_id))
                       + (SELECT COUNT(*) FROM (SELECT * FROM airb_rwa WHERE NOT defaulted) a WHERE NOT EXISTS
                          (SELECT 1 FROM {tbl} t WHERE t.snapshot_month = a.snapshot_month AND t.loan_id = a.loan_id))""")
    res = con.execute(
        f"""SELECT (SELECT COUNT(*) FROM airb_rwa), (SELECT COUNT(*) FROM book_snapshots WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut}'),
                   (SELECT COUNT(*) FROM (SELECT 1 FROM airb_rwa GROUP BY snapshot_month, loan_id HAVING COUNT(*) > 1)),
                   {', '.join(parts)},
                   (SELECT COUNT(*) FROM airb_rwa WHERE pd IS NULL OR lgd IS NULL OR ead IS NULL OR (defaulted AND lgd_best_estimate IS NULL))"""
    ).fetchone()
    checks.add("keys_match_book_pd_final_loan_lgd_loan_ead", res[0] == res[1] and res[2] == 0 and res[3] == res[4] == res[5] == 0 and res[6] == 0,
               f"airb_rwa={res[0]:,}, December book={res[1]:,}, duplicates={res[2]}; performing rows unmatched both ways: "
               f"pd_final={res[3]}, loan_lgd={res[4]}, loan_ead={res[5]}; rows with a missing input={res[6]}")

    below_pd, below_lgd, neg, lgd_out, id_below_be = con.execute(
        f"""SELECT COUNT(*) FILTER (WHERE pd < {cc.PD_FLOOR!r}), COUNT(*) FILTER (WHERE lgd < {cc.MORTGAGE_LGD_FLOOR!r}),
                   COUNT(*) FILTER (WHERE k < 0 OR rwa < 0 OR expected_loss < 0 OR ead < 0),
                   COUNT(*) FILTER (WHERE pd > 1 OR lgd > 1 OR lgd_best_estimate < 0 OR lgd_best_estimate > 1),
                   COUNT(*) FILTER (WHERE defaulted AND lgd < lgd_best_estimate - 1e-12)
            FROM airb_rwa"""
    ).fetchone()
    checks.add("floors_and_bounds", below_pd == below_lgd == neg == lgd_out == 0,
               f"PD < 0.05%={below_pd}, LGD < 5%={below_lgd}, negative K/RWA/EL/EAD={neg}, PD or LGD outside [0, 1]={lgd_out}; "
               f"defaulted with LGD in-default below best estimate={id_below_be} (K = 0 there)")

    # K, RWA and in-default LGD recomputed in Python with scipy from the source tables
    limit = "" if sample else f"ORDER BY HASH(a.loan_id, a.snapshot_month) LIMIT {PYTHON_RECOMPUTE_CAP}"
    df = con.execute(
        f"""SELECT a.*, f.p_no_cure, f.property_value_now, f.forced_sale_discount, f.costs_over_ead, f.ead_now,
                   COALESCE(dt.used, (SELECT MAX(used) FROM downturn_house_price_fall WHERE national_fallback_applied)) AS fall
            FROM airb_rwa a JOIN book_snapshots b USING (snapshot_month, loan_id)
            LEFT JOIN forward_lgd_inputs f USING (snapshot_month, loan_id)
            LEFT JOIN downturn_house_price_fall dt ON dt.state = b.property_state {limit}"""
    ).df()
    k_bad = lgd_bad = rwa_bad = 0
    for r in df.itertuples(index=False):
        if r.defaulted:
            raw = 0.0 if r.ead_now <= 0 else min(1.0, max(0.0, r.p_no_cure * max(0.0, 1.0 - r.property_value_now * (1.0 - r.fall)
                                                                                 * (1.0 - r.forced_sale_discount) / r.ead_now + r.costs_over_ead)))
            lgd_bad += int(abs(max(cc.MORTGAGE_LGD_FLOOR, raw) - r.lgd) > 1e-12)
            k = max(0.0, r.lgd - r.lgd_best_estimate)
        else:
            k = cc.irb_k(r.pd, r.lgd)
        k_bad += int(abs(k - r.k) > 1e-9 * max(abs(k), 1e-12))
        rwa_bad += int(abs(k * 12.5 * r.ead - r.rwa) > 1e-9 * max(k * 12.5 * r.ead, 1.0))
    checks.add("k_recomputed_with_scipy", len(df) > 0 and k_bad == lgd_bad == rwa_bad == 0,
               f"rows={len(df):,}, K differences (> 1e-9 relative)={k_bad}, in-default LGD differences={lgd_bad}, RWA differences={rwa_bad}")

    n, n_all, worst = con.execute(
        """SELECT COUNT(e.loan_id), COUNT(*), MAX(ABS(a.expected_loss - e.regulatory_el))
           FROM airb_rwa a LEFT JOIN expected_loss e USING (snapshot_month, loan_id)"""
    ).fetchone()
    checks.add("expected_loss_matches_module_3", n == n_all and worst < 1e-6,
               f"rows joined={n:,}, largest difference to expected_loss.regulatory_el=${worst:.1e}")

    # RWA rises with PD (up to 25%) and with LGD on a grid, through the same SQL expression
    grid_pd = np.geomspace(cc.PD_FLOOR, MONOTONE_PD_MAX, 40)
    grid_lgd = np.linspace(cc.MORTGAGE_LGD_FLOOR, 0.9, 18)
    vals = ", ".join(f"(FALSE, {float(p)!r}, {float(g)!r}, NULL, 1.0)" for p in grid_pd for g in grid_lgd)
    g = con.execute(f"SELECT pd, lgd, rwa FROM ({airb_select_sql(f'SELECT * FROM (VALUES {vals}) t(defaulted, pd, lgd, lgd_best_estimate, ead)')})").df()
    piv = g.pivot(index="pd", columns="lgd", values="rwa").sort_index().sort_index(axis=1)
    mono = bool((piv.diff(axis=0).iloc[1:] > 0).all().all() and (piv.diff(axis=1).iloc[:, 1:] > 0).all().all())
    checks.add("rwa_rises_with_pd_and_lgd", mono, f"grid of {len(grid_pd)} PDs (0.05% to 25%) x {len(grid_lgd)} LGDs (5% to 90%): strictly increasing={mono}")

    check_close_to_recompute(
        con, checks, "summary_recomputed_from_loans",
        "SELECT snapshot_month, grade, loans::DOUBLE AS loans, ead, rwa, expected_loss FROM airb_rwa_summary",
        f"""SELECT snapshot_month, grade, COUNT(*)::DOUBLE AS loans, SUM(ead) AS ead, SUM(k * 12.5 * ead) AS rwa,
                   SUM(CASE WHEN grade = 'D' THEN lgd_best_estimate ELSE pd * lgd END * ead) AS expected_loss
            FROM ({book_source_sql(cut)}) s JOIN (SELECT snapshot_month, loan_id, k FROM airb_rwa) USING (snapshot_month, loan_id)
            GROUP BY 1, 2""",
        ["snapshot_month", "grade"], ["loans", "ead", "rwa", "expected_loss"], tolerance=1e-4,
    )

    # EL-provision comparison recomputed in pandas from ecl_by_loan and ifrs9_stages, with the offset rule applied by hand
    comp = con.execute("SELECT * FROM el_provision_comparison ORDER BY 1").df()
    el = con.execute("SELECT snapshot_month, defaulted, SUM(expected_loss) AS el, SUM(rwa) AS rwa FROM airb_rwa GROUP BY 1, 2").df()
    pv = con.execute("""SELECT e.snapshot_month, s.stage = 3 AS defaulted, SUM(e.ecl_weighted) AS prov
                        FROM ecl_by_loan e JOIN ifrs9_stages s USING (snapshot_month, loan_id)
                        WHERE MONTH(e.snapshot_month) = 12 GROUP BY 1, 2""").df()
    bad = 0
    for r in comp.itertuples(index=False):
        e = el[el.snapshot_month == r.snapshot_month].set_index("defaulted")
        p = pv[pv.snapshot_month == r.snapshot_month].set_index("defaulted")
        gp = p.prov.get(False, 0.0) - e.el.get(False, 0.0)
        gd = p.prov.get(True, 0.0) - e.el.get(True, 0.0)
        net = gp + gd if gp >= 0 else gp + min(gd, 0.0)
        want = (max(-net, 0.0), max(net, 0.0), min(max(net, 0.0), 0.006 * e.rwa.sum()))
        bad += int(any(abs(a - b) > 1e-4 for a, b in zip((r.shortfall, r.excess, r.tier2_addition), want)))
    checks.add("el_provision_comparison_recomputed", len(comp) > 0 and bad == 0, f"Decembers={len(comp)}, differing={bad}")

    bad = con.execute(
        """SELECT COUNT(*) FROM capital_requirement c JOIN (SELECT snapshot_month, SUM(rwa) AS rwa FROM airb_rwa GROUP BY 1) s USING (snapshot_month)
           WHERE c.approach = 'advanced_irb' AND (ABS(c.rwa - s.rwa) > 1e-6 OR ABS(c.total_capital_minimum - 0.08 * s.rwa) > 1e-6)"""
    ).fetchone()[0]
    n_dec = con.execute("SELECT COUNT(*) FROM capital_requirement WHERE approach = 'advanced_irb'").fetchone()[0]
    checks.add("capital_requirement_recomputed", bad == 0 and n_dec > 0, f"Decembers={n_dec}, rows differing from 8% of the book RWA={bad}")


def write_outputs(con, out: Path, cut: str, sample: bool) -> list[Path]:
    # Summary and comparison CSVs, and the chart of average risk weight by grade against the grade PD with the standardised line
    # Performing grades only on the chart; the defaulted grade is reported in the CSV
    out.mkdir(parents=True, exist_ok=True)
    p1, p2 = out / "airb_rwa_summary.csv", out / "el_provision_comparison.csv"
    con.execute("SELECT * FROM airb_rwa_summary ORDER BY snapshot_month, grade_order").df().to_csv(p1, index=False)
    con.execute("SELECT * FROM el_provision_comparison ORDER BY 1").df().to_csv(p2, index=False)
    df = con.execute(f"SELECT * FROM airb_rwa_summary WHERE snapshot_month = DATE '{cut}' AND grade <> 'D' ORDER BY grade_order").df()
    sa = con.execute(f"SELECT SUM(rwa) / SUM(exposure) FROM standardised_rwa WHERE snapshot_month = DATE '{cut}'").fetchone()[0]
    tot = con.execute(f"SELECT SUM(rwa) / SUM(ead) FROM airb_rwa WHERE snapshot_month = DATE '{cut}'").fetchone()[0]
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    ax.plot(df.ead_weighted_pd, df.average_risk_weight, "o-", color="#4C78A8", label="A-IRB average risk weight by grade")
    for r in df.itertuples(index=False):
        ax.annotate(r.grade, (r.ead_weighted_pd, r.average_risk_weight), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.axhline(sa, color="#E45756", ls="--", lw=1.2)
    ax.text(df.ead_weighted_pd.min(), sa * 1.06, f"Standardised book average {sa:.1%}", color="#E45756", fontsize=8)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("EAD-weighted capital PD of the grade (log scale)")
    ax.set_ylabel("Average risk weight")
    ax.spines[["top", "right"]].set_visible(False)
    below = df[df.average_risk_weight < sa]
    fig.suptitle(f"A-IRB averages {tot:.1%} against {sa:.1%} standardised; {len(below)} of {len(df)} grades, "
                 f"{below.ead.sum() / df.ead.sum():.0%} of performing EAD, sit below the standardised line",
                 x=0.06, ha="left", fontsize=12, fontweight="bold")
    ax.set_title(f"Retail mortgage IRB (R = 0.15, PD floor 0.05%, downturn LGD floor 5%), December {cut[:4]}, "
                 f"{'sample' if sample else 'full'} database; defaulted grade not shown", loc="left", fontsize=9)
    fig.tight_layout()
    p3 = out / "airb_rw_by_grade.png"
    fig.savefig(p3, facecolor="white")
    plt.close(fig)
    return [p1, p2, p3]


def main() -> None:
    # Build A-IRB RWA and the EL-provision comparison for every December book, run every check, commit, then write outputs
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
            build_tables(con, cut)
            n, decs, ead, rwa = con.execute("SELECT COUNT(*), COUNT(DISTINCT snapshot_month), SUM(ead), SUM(rwa) FROM airb_rwa").fetchone()
            lt = con.execute(f"""SELECT COUNT(*), SUM(ead), SUM(rwa), SUM(rwa) FILTER (WHERE defaulted), SUM(expected_loss)
                                 FROM airb_rwa WHERE snapshot_month = DATE '{cut}'""").fetchone()
            cmp_ = con.execute(f"SELECT eligible_provisions, shortfall, excess, tier2_addition FROM el_provision_comparison WHERE snapshot_month = DATE '{cut}'").fetchone()
            print(f"Database: {'sample' if args.sample else 'full'}; airb_rwa rows={n:,} over {decs} Decembers (EAD ${ead:,.0f}, RWA ${rwa:,.0f})")
            print(f"December {cut[:4]}: loans={lt[0]:,}, EAD=${lt[1]:,.0f}, RWA=${lt[2]:,.0f} (average risk weight {lt[2] / lt[1]:.2%}), "
                  f"defaulted RWA=${lt[3] or 0:,.0f}; EL=${lt[4]:,.0f}, provisions=${cmp_[0]:,.0f}, shortfall=${cmp_[1]:,.0f}, "
                  f"excess=${cmp_[2]:,.0f} (Tier 2 ${cmp_[3]:,.0f})")
            run_checks(con, checks, cut, args.sample)
            checks.finish()
            record_run(con, "5.3", Path(__file__).name, args.sample, checks)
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
