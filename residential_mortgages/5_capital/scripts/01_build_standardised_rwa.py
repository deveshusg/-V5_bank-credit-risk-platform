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
from matplotlib.ticker import FuncFormatter, PercentFormatter
import pandas as pd

import capital_common as cc
from residential_mortgages.shared import Checks, check_close_to_recompute, connect, record_run, settings

PYTHON_RECOMPUTE_CAP = 100_000
OWNER = "owner-occupied (incl. second home)"
INCOME = "income-producing proxy (investor occupancy)"


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 5.1 standardised approach RWA")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def rwa_select_sql(source: str) -> str:
    # Risk weight and RWA per loan from a source with income_producing, ltv, defaulted, balance and specific_provision
    # Defaulted exposure is net of the specific provision (never below 0); performing exposure is the drawn balance
    exposure = "CASE WHEN defaulted THEN GREATEST(balance - specific_provision, 0.0) ELSE balance END"
    prov_share = "CASE WHEN balance > 0 THEN specific_provision / balance ELSE 0.0 END"
    rw = cc.sa_risk_weight_sql("income_producing", "ltv", "defaulted", prov_share)
    return f"""
        SELECT *, exposure * risk_weight AS rwa
        FROM (
            SELECT *, {cc.sa_ltv_band_sql('ltv')} AS ltv_band, {exposure} AS exposure, {rw} AS risk_weight
            FROM ({source})
        )
    """


def book_source_sql(cut: str) -> str:
    # Every December book row up to the data cut with the inputs of the standardised risk weight
    # LTV is Module 1's downward-only current LTV; specific provision is the Module 4 allowance of Stage 3 loans
    return f"""
        SELECT b.snapshot_month,
               b.loan_id,
               CASE WHEN b.occupancy = 'investor' THEN '{INCOME}' ELSE '{OWNER}' END AS occupancy_group,
               (b.occupancy = 'investor') AS income_producing,
               b.current_ltv_downward::DOUBLE AS ltv,
               (b.default_status_adjusted IN ('in_default', 'in_probation')) AS defaulted,
               b.balance::DOUBLE AS balance,
               CASE WHEN b.default_status_adjusted IN ('in_default', 'in_probation')
                    THEN COALESCE(e.ecl_weighted, 0.0) ELSE 0.0 END::DOUBLE AS specific_provision
        FROM book_snapshots b
        LEFT JOIN ecl_by_loan e ON e.snapshot_month = b.snapshot_month AND e.loan_id = b.loan_id
        WHERE MONTH(b.snapshot_month) = 12 AND b.snapshot_month <= DATE '{cut}'
    """


def build_tables(con, cut: str) -> None:
    # Loan-level standardised RWA, the summary by December, occupancy and LTV band, and the capital requirement rows
    # capital_requirement is shared by Module 5 steps: this step replaces only its own approach rows
    con.execute(f"CREATE OR REPLACE TABLE standardised_rwa AS {rwa_select_sql(book_source_sql(cut))} ORDER BY 1, 2")
    con.execute(
        """
        CREATE OR REPLACE TABLE standardised_rwa_summary AS
        SELECT snapshot_month, occupancy_group, ltv_band,
               COUNT(*) AS loans, COUNT(*) FILTER (WHERE defaulted) AS defaulted_loans,
               SUM(exposure) AS exposure, SUM(rwa) AS rwa, SUM(rwa) / NULLIF(SUM(exposure), 0) AS average_risk_weight
        FROM standardised_rwa
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS capital_requirement (
            snapshot_month DATE, approach VARCHAR, rwa DOUBLE, cet1_minimum DOUBLE, tier1_minimum DOUBLE,
            total_capital_minimum DOUBLE, conservation_buffer DOUBLE, cet1_with_buffer DOUBLE
        )
        """
    )
    con.execute("DELETE FROM capital_requirement WHERE approach = 'standardised'")
    con.execute(
        f"""
        INSERT INTO capital_requirement
        SELECT snapshot_month, 'standardised', SUM(rwa),
               SUM(rwa) * {cc.CET1_MINIMUM!r}, SUM(rwa) * {cc.TIER1_MINIMUM!r}, SUM(rwa) * {cc.TOTAL_CAPITAL_MINIMUM!r},
               SUM(rwa) * {cc.CONSERVATION_BUFFER!r}, SUM(rwa) * ({cc.CET1_MINIMUM!r} + {cc.CONSERVATION_BUFFER!r})
        FROM standardised_rwa GROUP BY 1
        """
    )


def hand_worked_check(con, checks: Checks) -> None:
    # Fifteen loans typed in, one per LTV band and occupancy group plus three defaulted, through the same SQL as the book
    # Expected values worked by hand: RWA = exposure x risk weight from the CRE20.82 / CRE20.85 / CRE20.89-20.90 tables
    # Owner-occupied 200,000 at LTV 45 -> 20% -> 40,000; 55 -> 25% -> 50,000; 70 -> 30% -> 60,000; 85 -> 40% -> 80,000;
    # 95 -> 50% -> 100,000; 110 -> 70% -> 140,000. Investor 200,000 at the same LTVs -> 30, 35, 45, 60, 75, 105%:
    # 60,000; 70,000; 90,000; 120,000; 150,000; 210,000. Defaulted owner-occupied 200,000 with 30,000 provision:
    # exposure 170,000 x 100% = 170,000. Defaulted investor 200,000 with 30,000 provision (15% < 20%): 170,000 x 150%
    # = 255,000; with 50,000 provision (25%): 150,000 x 100% = 150,000.
    cases = [(False, 45, False, 0, 40_000), (False, 55, False, 0, 50_000), (False, 70, False, 0, 60_000),
             (False, 85, False, 0, 80_000), (False, 95, False, 0, 100_000), (False, 110, False, 0, 140_000),
             (True, 45, False, 0, 60_000), (True, 55, False, 0, 70_000), (True, 70, False, 0, 90_000),
             (True, 85, False, 0, 120_000), (True, 95, False, 0, 150_000), (True, 110, False, 0, 210_000),
             (False, 70, True, 30_000, 170_000), (True, 70, True, 30_000, 255_000), (True, 70, True, 50_000, 150_000)]
    values = ", ".join(f"({str(ip).upper()}, {ltv}.0, {str(d).upper()}, 200000.0, {prov}.0, {want}.0)"
                       for ip, ltv, d, prov, want in cases)
    src = f"SELECT * FROM (VALUES {values}) t(income_producing, ltv, defaulted, balance, specific_provision, expected_rwa)"
    worst = con.execute(f"SELECT MAX(ABS(rwa - expected_rwa)) FROM ({rwa_select_sql(src)})").fetchone()[0]
    checks.add("hand_worked_loans", worst < 1e-6, f"{len(cases)} typed-in loans, largest RWA difference=${worst:.2e}")


def run_checks(con, checks: Checks, cut: str, sample: bool) -> None:
    # Self-tests, hand-worked loans, keys, second-way risk weight and RWA, summary recompute, LTV mix against Module 1
    # Each check recomputes from source rows or an independent calculation
    for name, ok, detail in cc.run_self_tests():
        checks.add(name, ok, detail)
    hand_worked_check(con, checks)

    dup, n_rwa, n_book, missing, extra = con.execute(
        f"""
        WITH bk AS (SELECT snapshot_month, loan_id FROM book_snapshots
                    WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut}')
        SELECT (SELECT COUNT(*) FROM (SELECT 1 FROM standardised_rwa GROUP BY snapshot_month, loan_id HAVING COUNT(*) > 1)),
               (SELECT COUNT(*) FROM standardised_rwa), (SELECT COUNT(*) FROM bk),
               (SELECT COUNT(*) FROM bk ANTI JOIN standardised_rwa USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM standardised_rwa ANTI JOIN bk USING (snapshot_month, loan_id))
        """
    ).fetchone()
    checks.add("one_rwa_row_per_december_book_row", dup == 0 and missing == 0 and extra == 0 and n_rwa == n_book,
               f"standardised_rwa={n_rwa:,}, December book rows={n_book:,}, duplicates={dup}, missing={missing}, extra={extra}")

    # Risk weight recomputed in Python from the source rows (every row on the sample, hash-random rows on the full data)
    limit = "" if sample else f"ORDER BY HASH(loan_id, snapshot_month) LIMIT {PYTHON_RECOMPUTE_CAP}"
    src = con.execute(f"SELECT * FROM ({book_source_sql(cut)}) {limit}").df()
    stored = con.execute("SELECT snapshot_month, loan_id, risk_weight, rwa FROM standardised_rwa").df()
    df = src.merge(stored, on=["snapshot_month", "loan_id"], how="left")
    exp_exposure = [max(b - p, 0.0) if d else b for b, p, d in zip(df.balance, df.specific_provision, df.defaulted)]
    exp_rw = [cc.sa_risk_weight(bool(ip), float(l), bool(d), (p / b) if b > 0 else 0.0)
              for ip, l, d, p, b in zip(df.income_producing, df.ltv, df.defaulted, df.specific_provision, df.balance)]
    rw_bad = sum(abs(a - b) > 1e-15 or pd.isna(a) for a, b in zip(df.risk_weight, exp_rw))
    rwa_bad = sum(abs(r - e * w) > 1e-9 * max(1.0, e * w) or pd.isna(r) for r, e, w in zip(df.rwa, exp_exposure, exp_rw))
    checks.add("risk_weight_and_rwa_recomputed_in_python", len(df) > 0 and rw_bad == 0 and rwa_bad == 0,
               f"rows recomputed={len(df):,}, risk weight differences={rw_bad}, RWA differences (> 1e-9 relative)={rwa_bad}")

    check_close_to_recompute(
        con, checks, "summary_recomputed_from_book",
        "SELECT snapshot_month, occupancy_group, ltv_band, loans::DOUBLE AS loans, exposure, rwa FROM standardised_rwa_summary",
        f"""SELECT snapshot_month, occupancy_group, {cc.sa_ltv_band_sql('ltv')} AS ltv_band, COUNT(*)::DOUBLE AS loans,
                   SUM(CASE WHEN defaulted THEN GREATEST(balance - specific_provision, 0) ELSE balance END) AS exposure,
                   SUM(rw * CASE WHEN defaulted THEN GREATEST(balance - specific_provision, 0) ELSE balance END) AS rwa
            FROM (SELECT s.*, w.risk_weight AS rw FROM ({book_source_sql(cut)}) s
                  JOIN standardised_rwa w USING (snapshot_month, loan_id))
            GROUP BY 1, 2, 3""",
        ["snapshot_month", "occupancy_group", "ltv_band"], ["loans", "exposure", "rwa"], tolerance=1e-4,
    )

    # Balance shares by occupancy group and LTV band at the cut month against Module 1's capital_ltv_bands
    off, n, largest = con.execute(
        f"""
        WITH m1 AS (SELECT exposure_type AS occupancy_group, basel_ltv_band AS ltv_band, SUM(share) AS share
                    FROM capital_ltv_bands WHERE snapshot_month = DATE '{cut}' GROUP BY 1, 2),
             m5 AS (SELECT occupancy_group, ltv_band, SUM(balance) / SUM(SUM(balance)) OVER () AS share
                    FROM standardised_rwa WHERE snapshot_month = DATE '{cut}' GROUP BY 1, 2)
        SELECT COUNT(*) FILTER (WHERE ABS(COALESCE(m1.share, 0) - COALESCE(m5.share, 0)) > 1e-9), COUNT(*),
               MAX(ABS(COALESCE(m1.share, 0) - COALESCE(m5.share, 0)))
        FROM m1 FULL OUTER JOIN m5 USING (occupancy_group, ltv_band)
        """
    ).fetchone()
    checks.add("ltv_band_shares_match_module_1", off == 0 and n > 0,
               f"{cut}: {n} occupancy x band cells, differing={off}, largest share difference={largest:.1e}")

    bad = con.execute(
        f"""SELECT COUNT(*) FROM capital_requirement c
            JOIN (SELECT snapshot_month, SUM(rwa) AS rwa FROM standardised_rwa GROUP BY 1) s USING (snapshot_month)
            WHERE c.approach = 'standardised'
              AND (ABS(c.rwa - s.rwa) > 1e-6 OR ABS(c.total_capital_minimum - 0.08 * s.rwa) > 1e-6
                   OR ABS(c.cet1_with_buffer - 0.07 * s.rwa) > 1e-6)"""
    ).fetchone()[0]
    n_dec = con.execute("SELECT COUNT(*) FROM capital_requirement WHERE approach = 'standardised'").fetchone()[0]
    checks.add("capital_requirement_recomputed", bad == 0 and n_dec > 0,
               f"Decembers={n_dec}, rows differing from 8% / 7% of the book RWA={bad}")


def write_outputs(con, out: Path, cut: str, sample: bool) -> list[Path]:
    # Summary CSV and the latest-December chart of exposure and average risk weight by LTV band and occupancy
    # Bars show exposure, markers show the average risk weight on a second axis
    out.mkdir(parents=True, exist_ok=True)
    p_csv = out / "standardised_rwa_summary.csv"
    con.execute("SELECT * FROM standardised_rwa_summary ORDER BY 1, 2, 3").df().to_csv(p_csv, index=False)
    df = con.execute(f"SELECT * FROM standardised_rwa_summary WHERE snapshot_month = DATE '{cut}'").df()
    tot = con.execute(f"SELECT SUM(rwa) / SUM(exposure) FROM standardised_rwa WHERE snapshot_month = DATE '{cut}'").fetchone()[0]
    bands = [b for b, _ in cc.SA_LTV_BANDS]
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    ax2 = ax.twinx()
    width = 0.38
    for i, (grp, colour, short) in enumerate([(OWNER, "#4C78A8", "Owner-occupied"), (INCOME, "#E45756", "Investor")]):
        g = df[df.occupancy_group == grp].set_index("ltv_band").reindex(bands)
        x = [j + (i - 0.5) * width for j in range(len(bands))]
        ax.bar(x, g.exposure.fillna(0) / 1e6, width, color=colour, alpha=0.75, label=f"{short} exposure")
        ax2.plot(x, g.average_risk_weight, "o", color=colour, markeredgecolor="black", label=f"{short} average risk weight")
    ax.set_xticks(range(len(bands)), [b.split(": ")[1] for b in bands])
    ax.set_xlabel("Loan-to-value band (%, downward-only current LTV)")
    ax.set_ylabel("Exposure ($ millions)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.set_ylabel("Average risk weight")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.set_ylim(0, 1.15)
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
    by_band = df.groupby("ltv_band")[["exposure", "rwa"]].sum()
    top = by_band.exposure.idxmax()
    fig.suptitle(f"The largest LTV band, {top.split(': ')[1]}%, holds {by_band.exposure[top] / by_band.exposure.sum():.0%} of exposure "
                 f"at a {by_band.rwa[top] / by_band.exposure[top]:.0%} risk weight; book average {tot:.1%}",
                 x=0.06, ha="left", fontsize=12, fontweight="bold")
    ax.set_title(f"Standardised approach (whole-loan, CRE20.82 / CRE20.85, verify), December {cut[:4]}, "
                 f"{'sample' if sample else 'full'} database", loc="left", fontsize=9)
    fig.tight_layout()
    p_png = out / "standardised_rw_by_ltv.png"
    fig.savefig(p_png, facecolor="white")
    plt.close(fig)
    return [p_csv, p_png]


def main() -> None:
    # Build standardised RWA for every December book, run every check, commit, then write outputs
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
            n, decs, expo, rwa = con.execute(
                "SELECT COUNT(*), COUNT(DISTINCT snapshot_month), SUM(exposure), SUM(rwa) FROM standardised_rwa").fetchone()
            latest = con.execute(
                f"""SELECT COUNT(*), SUM(exposure), SUM(rwa), COUNT(*) FILTER (WHERE defaulted), SUM(rwa) FILTER (WHERE defaulted)
                    FROM standardised_rwa WHERE snapshot_month = DATE '{cut}'""").fetchone()
            print(f"Database: {'sample' if args.sample else 'full'}; standardised_rwa rows={n:,} over {decs} Decembers "
                  f"(exposure ${expo:,.0f}, RWA ${rwa:,.0f})")
            print(f"December {cut[:4]}: loans={latest[0]:,}, exposure=${latest[1]:,.0f}, RWA=${latest[2]:,.0f} "
                  f"(average risk weight {latest[2] / latest[1]:.2%}); defaulted loans={latest[3]}, RWA=${latest[4] or 0:,.0f}")
            run_checks(con, checks, cut, args.sample)
            checks.finish()
            record_run(con, "5.1", Path(__file__).name, args.sample, checks)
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
