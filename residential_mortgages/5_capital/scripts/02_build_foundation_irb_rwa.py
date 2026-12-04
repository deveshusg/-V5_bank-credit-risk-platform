import argparse
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(MODULE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
from scipy.stats import norm

import capital_common as cc
from residential_mortgages.shared import Checks, check_close_to_recompute, connect, record_run, settings

PYTHON_RECOMPUTE_CAP = 100_000


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 5.2 foundation IRB benchmark RWA")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def supervisory_lgd_sql(ead: str, collateral: str) -> str:
    # Foundation IRB LGD* for a loan secured by residential real estate (verify CRE32.9-32.12)
    # Secured part E_S = min(C x (1 - haircut), E) at 20%, the rest at the 40% unsecured LGD; zero exposure counts as fully secured
    e_s = f"LEAST({collateral} * (1.0 - {cc.FIRB_HAIRCUT_RRE!r}), {ead})"
    return (f"(CASE WHEN {ead} <= 0 OR {collateral} IS NULL THEN {cc.FIRB_LGD_SECURED_RRE!r} "
            f"ELSE ({cc.FIRB_LGD_UNSECURED!r} * ({ead} - {e_s}) + {cc.FIRB_LGD_SECURED_RRE!r} * {e_s}) / {ead} END)")


def supervisory_lgd(ead: float, collateral: float | None) -> float:
    # Python twin of supervisory_lgd_sql for the second-way check
    # Same split of the exposure into secured and unsecured parts
    if ead <= 0 or collateral is None or math.isnan(collateral):
        return cc.FIRB_LGD_SECURED_RRE
    e_s = min(collateral * (1.0 - cc.FIRB_HAIRCUT_RRE), ead)
    return (cc.FIRB_LGD_UNSECURED * (ead - e_s) + cc.FIRB_LGD_SECURED_RRE * e_s) / ead


def firb_select_sql(source: str) -> str:
    # K, RWA and EL per loan from a source with defaulted, pd, ead and collateral_value
    # Performing: retail mortgage K with the floored PD; defaulted: PD 1 and K = max(0, LGD - EL best estimate) = 0
    lgd = supervisory_lgd_sql("ead", "collateral_value")
    k = cc.irb_k_sql("pd", "supervisory_lgd")
    return f"""
        SELECT *, k * {cc.RWA_SCALING!r} * ead AS rwa, pd * supervisory_lgd * ead AS expected_loss
        FROM (
            SELECT *, CASE WHEN defaulted THEN 0.0 ELSE {k} END AS k
            FROM (SELECT *, {lgd} AS supervisory_lgd FROM ({source}))
        )
    """


def book_source_sql(cut: str) -> str:
    # Every December book row with the bank's capital PD (floored at 0.05%), drawn balance as EAD and the collateral value
    # Collateral value = balance / downward-only current LTV, the same prudent value as the standardised LTV
    return f"""
        SELECT b.snapshot_month,
               b.loan_id,
               CASE WHEN b.default_status_adjusted = 'performing' THEN p.grade ELSE 'D' END AS grade,
               (b.default_status_adjusted <> 'performing') AS defaulted,
               CASE WHEN b.default_status_adjusted = 'performing' THEN GREATEST(p.capital_pd, {cc.PD_FLOOR!r}) ELSE 1.0 END::DOUBLE AS pd,
               b.balance::DOUBLE AS ead,
               CASE WHEN b.current_ltv_downward > 0 THEN b.balance / (b.current_ltv_downward / 100.0) END::DOUBLE AS collateral_value
        FROM book_snapshots b
        LEFT JOIN pd_final p ON p.snapshot_month = b.snapshot_month AND p.loan_id = b.loan_id
        WHERE MONTH(b.snapshot_month) = 12 AND b.snapshot_month <= DATE '{cut}'
    """


def corporate_k_sql(pd_: str, lgd: str) -> str:
    # Corporate formula with maturity adjustment (M = 2.5), used only as a sensitivity (verify CRE31.5-31.7)
    # R falls from 0.24 to 0.12 as PD rises; b = (0.11852 - 0.05478 ln PD)^2; K x (1 + (M - 2.5) b) / (1 - 1.5 b)
    w = f"((1.0 - EXP(-{cc.CORPORATE_R_DECAY!r} * {pd_})) / (1.0 - EXP(-{cc.CORPORATE_R_DECAY!r})))"
    r = f"({cc.CORPORATE_R_LOW!r} * {w} + {cc.CORPORATE_R_HIGH!r} * (1.0 - {w}))"
    b = f"POWER(0.11852 - 0.05478 * LN({pd_}), 2)"
    return f"({cc.irb_k_sql(pd_, lgd, r)} * (1.0 + ({cc.FIRB_MATURITY_YEARS!r} - 2.5) * {b}) / (1.0 - 1.5 * {b}))"


def build_tables(con, cut: str) -> None:
    # Loan-level F-IRB table, the summary by December and grade, and the F-IRB capital requirement rows
    # The approach label in capital_requirement is foundation_irb_benchmark
    con.execute(f"CREATE OR REPLACE TABLE firb_rwa AS {firb_select_sql(book_source_sql(cut))} ORDER BY 1, 2")
    con.execute(
        """
        CREATE OR REPLACE TABLE firb_rwa_summary AS
        SELECT f.snapshot_month, f.grade, MIN(m.grade_order) AS grade_order, COUNT(*) AS loans, SUM(f.ead) AS ead,
               SUM(f.ead * f.pd) / NULLIF(SUM(f.ead), 0) AS ead_weighted_pd,
               SUM(f.ead * f.supervisory_lgd) / NULLIF(SUM(f.ead), 0) AS ead_weighted_lgd,
               SUM(f.rwa) AS rwa, SUM(f.rwa) / NULLIF(SUM(f.ead), 0) AS average_risk_weight, SUM(f.expected_loss) AS expected_loss
        FROM firb_rwa f LEFT JOIN master_rating_scale m USING (grade)
        GROUP BY 1, 2 ORDER BY 1, 3
        """
    )
    con.execute("DELETE FROM capital_requirement WHERE approach = 'foundation_irb_benchmark'")
    con.execute(
        f"""
        INSERT INTO capital_requirement
        SELECT snapshot_month, 'foundation_irb_benchmark', SUM(rwa),
               SUM(rwa) * {cc.CET1_MINIMUM!r}, SUM(rwa) * {cc.TIER1_MINIMUM!r}, SUM(rwa) * {cc.TOTAL_CAPITAL_MINIMUM!r},
               SUM(rwa) * {cc.CONSERVATION_BUFFER!r}, SUM(rwa) * ({cc.CET1_MINIMUM!r} + {cc.CONSERVATION_BUFFER!r})
        FROM firb_rwa GROUP BY 1
        """
    )


def hand_worked_check(con, checks: Checks) -> None:
    # One performing loan typed in: PD 2%, EAD 200,000, LTV 80% so collateral 250,000
    # E_S = min(250,000 x 0.6, 200,000) = 150,000; LGD* = (0.40 x 50,000 + 0.20 x 150,000) / 200,000 = 25%
    # G(0.02) = -2.053749; / sqrt(0.85) = -2.227603; + sqrt(0.15 / 0.85) x G(0.999) = 1.298157 -> z = -0.929446
    # N(z) = 0.176329; K = 0.25 x (0.176329 - 0.02) = 0.039082; RWA = 0.039082 x 12.5 x 200,000 = 97,706 (to the dollar)
    # A defaulted loan typed in (EAD 100,000, LTV 120% so collateral 83,333): E_S = 50,000, LGD* = (0.4 x 50,000 + 0.2 x 50,000) / 100,000
    # = 30%; K = 0 and EL = 1 x 0.30 x 100,000 = 30,000
    src = ("SELECT * FROM (VALUES (FALSE, 0.02, 200000.0, 250000.0, 97706.0, 0.0), "
           "(TRUE, 1.0, 100000.0, 100000.0 / 1.2, 0.0, 30000.0)) t(defaulted, pd, ead, collateral_value, want_rwa, want_el)")
    rows = con.execute(f"SELECT supervisory_lgd, k, rwa, want_rwa, expected_loss, want_el FROM ({firb_select_sql(src)})").fetchall()
    perf, dflt = ([float(v) for v in r] for r in rows)
    ok = (abs(perf[0] - 0.25) < 1e-15 and abs(perf[1] - 0.039082) < 5e-7 and abs(perf[2] - perf[3]) < 1.0
          and abs(perf[1] - cc.irb_k(0.02, 0.25)) < 1e-12 and dflt[1] == 0.0 and abs(dflt[4] - dflt[5]) < 1e-6)
    checks.add("hand_worked_loans", ok, f"performing: LGD*={perf[0]:.4f}, K={perf[1]:.6f} (hand 0.039082), RWA=${perf[2]:,.2f} "
               f"(hand $97,706); defaulted: K={dflt[1]}, EL=${dflt[4]:,.0f} (hand $30,000)")


def run_checks(con, checks: Checks, cut: str, sample: bool) -> None:
    # Self-tests, hand-worked loans, keys against the book and pd_final, PD floor, Python recompute, summary and capital
    # Each check recomputes from source rows or an independent calculation
    for name, ok, detail in cc.run_self_tests():
        checks.add(name, ok, detail)
    hand_worked_check(con, checks)

    dup, n, n_book, miss, extra, perf_no_pd, pd_extra = con.execute(
        f"""
        WITH bk AS (SELECT snapshot_month, loan_id FROM book_snapshots WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut}'),
             pf AS (SELECT snapshot_month, loan_id FROM pd_final WHERE MONTH(snapshot_month) = 12 AND snapshot_month <= DATE '{cut}')
        SELECT (SELECT COUNT(*) FROM (SELECT 1 FROM firb_rwa GROUP BY snapshot_month, loan_id HAVING COUNT(*) > 1)),
               (SELECT COUNT(*) FROM firb_rwa), (SELECT COUNT(*) FROM bk),
               (SELECT COUNT(*) FROM bk ANTI JOIN firb_rwa USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM firb_rwa ANTI JOIN bk USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM firb_rwa f WHERE NOT f.defaulted AND NOT EXISTS
                    (SELECT 1 FROM pf WHERE pf.snapshot_month = f.snapshot_month AND pf.loan_id = f.loan_id)),
               (SELECT COUNT(*) FROM pf ANTI JOIN (SELECT * FROM firb_rwa WHERE NOT defaulted) USING (snapshot_month, loan_id))
        """
    ).fetchone()
    checks.add("keys_match_book_and_pd_final", dup == 0 and miss == 0 and extra == 0 and n == n_book and perf_no_pd == 0 and pd_extra == 0,
               f"firb_rwa={n:,}, December book={n_book:,}, duplicates={dup}, missing={miss}, extra={extra}; "
               f"performing rows without pd_final={perf_no_pd}, pd_final December rows not performing here={pd_extra}")

    below, at_floor, bad_lgd, neg = con.execute(
        f"""SELECT COUNT(*) FILTER (WHERE pd < {cc.PD_FLOOR!r}), COUNT(*) FILTER (WHERE pd = {cc.PD_FLOOR!r}),
                   COUNT(*) FILTER (WHERE supervisory_lgd < {cc.FIRB_LGD_SECURED_RRE!r} - 1e-12 OR supervisory_lgd > {cc.FIRB_LGD_UNSECURED!r} + 1e-12),
                   COUNT(*) FILTER (WHERE k < 0 OR rwa < 0 OR expected_loss < 0)
            FROM firb_rwa"""
    ).fetchone()
    checks.add("pd_floor_and_bounds", below == 0 and bad_lgd == 0 and neg == 0,
               f"PD below 0.05%={below}, PD at the floor={at_floor}, LGD* outside 20-40%={bad_lgd}, negative K/RWA/EL={neg}")

    # K, LGD* and RWA recomputed with scipy from source rows (every row on the sample, hash-random rows on full)
    limit = "" if sample else f"ORDER BY HASH(loan_id, snapshot_month) LIMIT {PYTHON_RECOMPUTE_CAP}"
    src = con.execute(f"SELECT * FROM ({book_source_sql(cut)}) {limit}").df()
    df = src.merge(con.execute("SELECT snapshot_month, loan_id, supervisory_lgd AS s_lgd, k AS s_k, rwa AS s_rwa FROM firb_rwa").df(),
                   on=["snapshot_month", "loan_id"], how="left")
    lgd = [supervisory_lgd(e, None if pd.isna(c) else c) for e, c in zip(df.ead, df.collateral_value)]
    k = [0.0 if d else cc.irb_k(p, g) for d, p, g in zip(df.defaulted, df["pd"], lgd)]
    lgd_bad = sum(abs(a - b) > 1e-12 for a, b in zip(df.s_lgd, lgd))
    k_bad = sum(abs(a - b) > 1e-9 * max(abs(b), 1e-12) for a, b in zip(df.s_k, k))
    rwa_bad = sum(abs(a - b * 12.5 * e) > 1e-9 * max(b * 12.5 * e, 1.0) for a, b, e in zip(df.s_rwa, k, df.ead))
    checks.add("k_recomputed_with_scipy", len(df) > 0 and lgd_bad == 0 and k_bad == 0 and rwa_bad == 0,
               f"rows={len(df):,}, LGD* differences={lgd_bad}, K differences (> 1e-9 relative)={k_bad}, RWA differences={rwa_bad}")

    check_close_to_recompute(
        con, checks, "summary_recomputed_from_book",
        "SELECT snapshot_month, grade, loans::DOUBLE AS loans, ead, rwa, expected_loss FROM firb_rwa_summary",
        f"""SELECT snapshot_month, grade, COUNT(*)::DOUBLE AS loans, SUM(ead) AS ead,
                   SUM(CASE WHEN defaulted THEN 0 ELSE k END * 12.5 * ead) AS rwa, SUM(pd * lgd * ead) AS expected_loss
            FROM (SELECT s.*, f.k, f.supervisory_lgd AS lgd FROM ({book_source_sql(cut)}) s JOIN firb_rwa f USING (snapshot_month, loan_id))
            GROUP BY 1, 2""",
        ["snapshot_month", "grade"], ["loans", "ead", "rwa", "expected_loss"], tolerance=1e-4,
    )

    bad = con.execute(
        """SELECT COUNT(*) FROM capital_requirement c
           JOIN (SELECT snapshot_month, SUM(rwa) AS rwa FROM firb_rwa GROUP BY 1) s USING (snapshot_month)
           WHERE c.approach = 'foundation_irb_benchmark' AND (ABS(c.rwa - s.rwa) > 1e-6 OR ABS(c.total_capital_minimum - 0.08 * s.rwa) > 1e-6)"""
    ).fetchone()[0]
    n_dec = con.execute("SELECT COUNT(*) FROM capital_requirement WHERE approach = 'foundation_irb_benchmark'").fetchone()[0]
    checks.add("capital_requirement_recomputed", bad == 0 and n_dec > 0, f"Decembers={n_dec}, rows differing from 8% of the book RWA={bad}")


def sensitivity_df(con) -> pd.DataFrame:
    # Total F-IRB RWA per December under the retail mortgage function and under the corporate formula with M = 2.5
    # Same PD, LGD* and EAD; defaulted loans have K = 0 in both
    return con.execute(
        f"""SELECT snapshot_month, SUM(rwa) AS rwa_retail_mortgage_formula,
                   SUM(CASE WHEN defaulted THEN 0 ELSE {corporate_k_sql('pd', 'supervisory_lgd')} END * 12.5 * ead) AS rwa_corporate_formula_m_2_5,
                   SUM(ead) AS ead
            FROM firb_rwa GROUP BY 1 ORDER BY 1"""
    ).df().assign(corporate_over_retail=lambda d: d.rwa_corporate_formula_m_2_5 / d.rwa_retail_mortgage_formula)


def main() -> None:
    # Build F-IRB benchmark RWA for every December book, run every check, commit, then write outputs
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
            n, decs, ead, rwa = con.execute("SELECT COUNT(*), COUNT(DISTINCT snapshot_month), SUM(ead), SUM(rwa) FROM firb_rwa").fetchone()
            lt = con.execute(
                f"""SELECT COUNT(*), SUM(ead), SUM(rwa), SUM(ead * supervisory_lgd) / SUM(ead), SUM(expected_loss)
                    FROM firb_rwa WHERE snapshot_month = DATE '{cut}'""").fetchone()
            print(f"Database: {'sample' if args.sample else 'full'}; firb_rwa rows={n:,} over {decs} Decembers (EAD ${ead:,.0f}, RWA ${rwa:,.0f})")
            print(f"December {cut[:4]}: loans={lt[0]:,}, EAD=${lt[1]:,.0f}, RWA=${lt[2]:,.0f} (average risk weight {lt[2] / lt[1]:.2%}), "
                  f"EAD-weighted LGD*={lt[3]:.2%}, EL=${lt[4]:,.0f}")
            run_checks(con, checks, cut, args.sample)
            checks.finish()
            record_run(con, "5.2", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        out.mkdir(parents=True, exist_ok=True)
        p1 = out / "firb_rwa_summary.csv"
        con.execute("SELECT * FROM firb_rwa_summary ORDER BY snapshot_month, grade_order").df().to_csv(p1, index=False)
        p2 = out / "firb_corporate_formula_sensitivity.csv"
        sens = sensitivity_df(con)
        sens.to_csv(p2, index=False)
        last = sens.iloc[-1]
        print(f"Sensitivity December {cut[:4]}: corporate formula (M = 2.5) RWA ${last.rwa_corporate_formula_m_2_5:,.0f} "
              f"= {last.corporate_over_retail:.2f}x the retail mortgage formula")
        for p in (p1, p2):
            print(f"Wrote {p.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
