import argparse
import os
from datetime import date
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import duckdb
import matplotlib.pyplot as plt
import numpy as np

from residential_mortgages.shared import Checks, connect, record_run, settings

DEC = "MONTH(b.snapshot_month) = 12"
SCORE = ("CASE WHEN l.credit_score IS NULL THEN '6: blank' WHEN l.credit_score < 620 THEN '1: <620' WHEN l.credit_score < 680 "
         "THEN '2: 620-679' WHEN l.credit_score < 720 THEN '3: 680-719' WHEN l.credit_score < 760 THEN '4: 720-759' "
         "ELSE '5: 760+' END")
LTV = ("CASE WHEN l.orig_ltv <= 60 THEN '1: <=60' WHEN l.orig_ltv <= 80 THEN '2: 60-80' WHEN l.orig_ltv <= 90 "
       "THEN '3: 80-90' WHEN l.orig_ltv <= 95 THEN '4: 90-95' ELSE '5: >95' END")
DTI = ("CASE WHEN l.dti IS NULL THEN '5: blank' WHEN l.dti <= 30 THEN '1: <=30' WHEN l.dti <= 38 THEN '2: 30-38' "
       "WHEN l.dti <= 45 THEN '3: 38-45' ELSE '4: >45' END")
# Basel residential real estate LTV bands (CRE20.82-20.85), on the downward-only current LTV
BASEL_LTV = ("CASE WHEN v IS NULL THEN '7: unknown' WHEN v <= 50 THEN '1: <=50' WHEN v <= 60 THEN '2: 50-60' "
             "WHEN v <= 80 THEN '3: 60-80' WHEN v <= 90 THEN '4: 80-90' WHEN v <= 100 THEN '5: 90-100' ELSE '6: >100' END")
TOP_N = 10
Z95 = 1.959963984540054


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.28 portfolio mix")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def wilson(rate: str, n: str, sign: str) -> str:
    return (f"GREATEST(0, LEAST(1, ({rate} + {Z95 ** 2} / (2 * {n}) {sign} {Z95} * SQRT({rate} * (1 - {rate}) / {n} "
            f"+ {Z95 ** 2} / (4 * {n} * {n}))) / (1 + {Z95 ** 2} / {n})))")


def bounce_sql(source: str) -> str:
    # Bounce = current, then 1 month behind, then current again in three calendar months in a row; counted from
    # the rare 1-behind months with exact-month joins (no window over every loan-month). A loan counts in a year
    # when it bounces twice or more within 12 months
    return f"""
        WITH one AS (SELECT loan_id, reporting_period AS p FROM {source} WHERE months_behind = 1),
        b AS (SELECT o.loan_id, CAST(o.p + INTERVAL 1 MONTH AS DATE) AS reporting_period
              FROM one o
              JOIN {source} a ON a.loan_id = o.loan_id AND a.reporting_period = o.p - INTERVAL 1 MONTH AND a.months_behind = 0
              JOIN {source} z ON z.loan_id = o.loan_id AND z.reporting_period = o.p + INTERVAL 1 MONTH AND z.months_behind = 0),
        c AS (SELECT loan_id, reporting_period,
                     COUNT(*) OVER (PARTITION BY loan_id ORDER BY reporting_period
                                    RANGE BETWEEN INTERVAL 11 MONTH PRECEDING AND CURRENT ROW) AS bounces_12m
              FROM b)
        SELECT YEAR(reporting_period) AS year, COUNT(DISTINCT loan_id) AS loans_bouncing_twice_in_12m
        FROM c WHERE bounces_12m >= 2 GROUP BY 1 ORDER BY 1"""


def known_answer_bounce() -> list[str]:
    # A: 0,1,0,0,1,0 -> two bounces 3 months apart, counted in 2020; B: one bounce only; C: second bounce 13 months
    # after the first, not counted; D: 0,1,0 with a missing month before the 1, not a bounce
    paths = {"A": [0, 1, 0, 0, 1, 0], "B": [0, 1, 0, 0, 0, 0], "C": [0, 1, 0] + [0] * 10 + [0, 1, 0],
             "D": [0, None, 1, 0, 0, 1, 0]}
    m = duckdb.connect()
    m.execute("CREATE TABLE t (loan_id VARCHAR, reporting_period DATE, months_behind INT)")
    for loan, path in paths.items():
        for i, v in enumerate(path):
            if v is not None:
                m.execute("INSERT INTO t VALUES (?, DATE '2020-01-01' + TO_MONTHS(?), ?)", [loan, i, v])
    got = m.execute(f"SELECT year, loans_bouncing_twice_in_12m FROM ({bounce_sql('t')})").fetchall()
    m.close()
    return [] if got == [(2020, 1)] else [f"got {got}, expected [(2020, 1)] (loan A only)"]


def build_tables(con, cut: date) -> None:
    # Book over time and its mix, risk grids, Basel LTV bands, concentration, early payment default, arrears bounce,
    # and the book today against December 2006 and 2007
    con.execute("ALTER TABLE loans_clean ADD COLUMN IF NOT EXISTS income_producing BOOLEAN")
    # Proxy: investor occupancy stands in for "repayment materially depends on the property's cash flows"
    # (Basel CRE20.79-20.80); the data has no rental-income field, so this is a stated proxy, not a classification
    con.execute("UPDATE loans_clean SET income_producing = (occupancy = 'I')")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE dec_book AS
        SELECT b.*, l.credit_score, l.orig_ltv, l.dti, l.seller_name, l.msa, l.income_producing,
               {SCORE} AS score_band, {LTV} AS ltv_band, {DTI} AS dti_band, YEAR(l.origination_month) AS vintage
        FROM book_snapshots b JOIN loans_clean l USING (loan_id) WHERE {DEC} OR b.snapshot_month = DATE '{cut}'
        """
    )
    w = lambda c: f"SUM({c} * balance) / NULLIF(SUM(balance) FILTER (WHERE {c} IS NOT NULL), 0)"
    con.execute(
        f"""CREATE OR REPLACE TABLE book_over_time AS
            SELECT snapshot_month, COUNT(*) AS loans, SUM(balance) AS balance, {w('credit_score')} AS avg_credit_score,
                   {w('orig_ltv')} AS avg_orig_ltv, {w('current_ltv_indexed')} AS avg_current_ltv_indexed,
                   {w('dti')} AS avg_dti, {w('note_rate')} AS avg_note_rate
            FROM dec_book GROUP BY 1 ORDER BY 1"""
    )
    sellers = f"(SELECT seller_name FROM dec_book GROUP BY 1 ORDER BY SUM(balance) DESC LIMIT {TOP_N})"
    mix = {"occupancy": "occupancy", "loan_purpose": "loan_purpose", "ltv_band": "ltv_band", "state": "property_state",
           "seller": f"CASE WHEN seller_name IN {sellers} THEN seller_name ELSE 'other sellers' END"}
    con.execute(
        "CREATE OR REPLACE TABLE book_mix AS " + " UNION ALL ".join(
            f"SELECT snapshot_month, '{k}' AS dimension, CAST({v} AS VARCHAR) AS value, COUNT(*) AS loans, "
            f"SUM(balance) AS balance, SUM(balance) / SUM(SUM(balance)) OVER (PARTITION BY snapshot_month) AS share "
            f"FROM dec_book GROUP BY 1, 3" for k, v in mix.items())
    )
    states = f"(SELECT property_state FROM dec_book GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT {TOP_N})"
    grids = {"credit score x orig LTV": ("score_band", "ltv_band"), "DTI x occupancy": ("dti_band", "occupancy"),
             "vintage x state group": ("CAST(vintage AS VARCHAR)",
                                       f"CASE WHEN property_state IN {states} THEN property_state ELSE 'other states' END")}
    con.execute(
        "CREATE OR REPLACE TABLE risk_grids AS SELECT *, " + wilson("default_rate", "rows", "-") + " AS ci_low_95, "
        + wilson("default_rate", "rows", "+") + " AS ci_high_95 FROM (" + " UNION ALL ".join(
            f"SELECT '{g}' AS grid, CAST({a} AS VARCHAR) AS row_value, CAST({b} AS VARCHAR) AS column_value, "
            f"COUNT(*) AS rows, COUNT(*) FILTER (WHERE outcome_12m = 'default') AS defaults, "
            f"COUNT(*) FILTER (WHERE outcome_12m = 'default') / COUNT(*) AS default_rate FROM dec_book "
            f"WHERE MONTH(snapshot_month) = 12 AND default_status_adjusted = 'performing' "
            f"AND outcome_12m IN ('default', 'no_default') GROUP BY 1, 2, 3" for g, (a, b) in grids.items()) + ")"
    )
    con.execute(
        f"""CREATE OR REPLACE TABLE capital_ltv_bands AS
            SELECT snapshot_month, CASE WHEN income_producing THEN 'income-producing proxy (investor occupancy)'
                                        ELSE 'owner-occupied (incl. second home)' END AS exposure_type,
                   CASE WHEN num_units = 1 THEN '1 unit' ELSE '2-4 units' END AS units,
                   {BASEL_LTV.replace('v', 'current_ltv_downward')} AS basel_ltv_band,
                   COUNT(*) AS loans, SUM(balance) AS balance,
                   SUM(balance) / SUM(SUM(balance)) OVER (PARTITION BY snapshot_month) AS share
            FROM dec_book GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4"""
    )
    hhi = lambda col: (f"(SELECT SUM(s * s) FROM (SELECT SUM(balance) / SUM(SUM(balance)) OVER () AS s FROM dec_book x "
                       f"WHERE x.snapshot_month = d.snapshot_month GROUP BY {col}))")
    con.execute(
        f"""CREATE OR REPLACE TABLE concentration_index AS
            SELECT snapshot_month, {hhi('property_state')} AS hhi_state, {hhi('msa')} AS hhi_msa,
                   {hhi('seller_name')} AS hhi_seller
            FROM (SELECT DISTINCT snapshot_month FROM dec_book) d ORDER BY 1"""
    )
    con.execute(
        f"""CREATE OR REPLACE TABLE early_payment_default AS
            -- Only months 0-3 on book are read; a loan with no month in 0-3 is first seen too late and drops out
            WITH f AS (
                SELECT m.loan_id, l.seller_name, YEAR(l.origination_month) AS vintage,
                       MIN(DATEDIFF('month', l.origination_month, m.reporting_period)) AS first_mob,
                       BOOL_OR(m.months_behind >= 1 AND DATEDIFF('month', l.origination_month, m.reporting_period)
                               BETWEEN 1 AND 3) AS early_arrears
                FROM loan_months_clean m JOIN loans_clean l USING (loan_id)
                WHERE m.reporting_period <= l.origination_month + INTERVAL 3 MONTH GROUP BY 1, 2, 3
            )
            SELECT 'vintage' AS dimension, CAST(vintage AS VARCHAR) AS value, COUNT(*) AS loans,
                   AVG(early_arrears::INT) AS epd_rate, MAX(first_mob) AS latest_first_month_on_book
            FROM f WHERE first_mob <= 3 GROUP BY 1, 2
            UNION ALL
            SELECT 'seller', CASE WHEN seller_name IN {sellers} THEN seller_name
                                  ELSE 'other sellers' END, COUNT(*), AVG(early_arrears::INT), MAX(first_mob)
            FROM f WHERE first_mob <= 3 GROUP BY 1, 2"""
    )
    con.execute(f"CREATE OR REPLACE TABLE arrears_bounce AS {bounce_sql('loan_months_clean')}")
    con.execute(
        f"""CREATE OR REPLACE TABLE book_today_vs_precrisis AS
            SELECT snapshot_month, COUNT(*) AS loans, SUM(balance) AS balance, {w('credit_score')} AS avg_credit_score,
                   {w('orig_ltv')} AS avg_orig_ltv, {w('current_ltv_indexed')} AS avg_current_ltv_indexed,
                   {w('dti')} AS avg_dti, SUM(balance) FILTER (WHERE occupancy = 'investor') / SUM(balance) AS investor_share,
                   SUM(balance) FILTER (WHERE loan_purpose = 'cash-out refinance') / SUM(balance) AS cash_out_share,
                   SUM(balance) FILTER (WHERE orig_ltv > 90) / SUM(balance) AS ltv_over_90_share,
                   SUM(balance) FILTER (WHERE credit_score < 680) / SUM(balance) AS score_below_680_share
            FROM dec_book WHERE snapshot_month IN (DATE '2006-12-01', DATE '2007-12-01', DATE '{cut}')
            GROUP BY 1 ORDER BY 1"""
    )


def run_checks(con, checks: Checks) -> None:
    # Grid population and defaults recomputed from step 1.20's December history, not from dec_book
    hist = con.execute("SELECT SUM(defaults + no_default), SUM(defaults) FROM default_rate_history "
                       "WHERE dimension = 'all' AND MONTH(snapshot_month) = 12").fetchone()
    grid = con.execute("SELECT SUM(rows), SUM(defaults) FROM risk_grids WHERE grid = 'credit score x orig LTV'").fetchone()
    checks.add("grid_matches_step_1_20", tuple(hist) == tuple(grid),
               f"grid rows={grid[0]:,} defaults={grid[1]:,}; step 1.20 December history rows={hist[0]:,} defaults={hist[1]:,}")
    wrong = known_answer_bounce()
    checks.add("known_answer_arrears_bounce", not wrong, "4 hand-made loans; " + ("; ".join(wrong) or "all match"))
    # EPD for the book recounted with a window over each loan's first 4 months on book
    epd_off = con.execute(
        """WITH x AS (SELECT YEAR(l.origination_month) AS v, m.loan_id,
                             MIN(DATEDIFF('month', l.origination_month, m.reporting_period)) AS first_mob,
                             MAX(CASE WHEN m.reporting_period BETWEEN l.origination_month + INTERVAL 1 MONTH
                                      AND l.origination_month + INTERVAL 3 MONTH THEN m.months_behind END) AS worst
                      FROM loan_months_clean m JOIN loans_clean l USING (loan_id)
                      WHERE m.reporting_period <= l.origination_month + INTERVAL 3 MONTH GROUP BY 1, 2)
           SELECT COUNT(*) FROM (SELECT * FROM early_payment_default WHERE dimension = 'vintage') e
           FULL JOIN (SELECT CAST(v AS VARCHAR) AS value, COUNT(*) AS n, AVG((COALESCE(worst, 0) >= 1)::INT) AS r
                      FROM x WHERE first_mob <= 3 GROUP BY 1) x USING (value)
           WHERE e.loans IS DISTINCT FROM x.n OR e.epd_rate IS NULL OR x.r IS NULL OR ABS(e.epd_rate - x.r) > 1e-12""").fetchone()[0]
    checks.add("epd_matches_recount", epd_off == 0, f"vintages_differing={epd_off}")
    # Mix shares add to 100%; grid rows add to the population; HHI in (0, 1]; EPD leaves out late-seen loans
    worst = con.execute("SELECT MAX(ABS(s - 1)) FROM (SELECT SUM(share) AS s FROM book_mix GROUP BY snapshot_month, "
                        "dimension UNION ALL SELECT SUM(share) FROM capital_ltv_bands GROUP BY snapshot_month)").fetchone()[0]
    checks.add("mix_shares_add_to_100", worst <= 1e-9, f"largest_difference={worst:.1e}")
    population = con.execute("SELECT COUNT(*) FROM dec_book WHERE MONTH(snapshot_month) = 12 AND "
                             "default_status_adjusted = 'performing' AND outcome_12m IN ('default', 'no_default')"
                             ).fetchone()[0]
    off = con.execute(f"SELECT COUNT(*) FROM (SELECT grid FROM risk_grids GROUP BY 1 HAVING SUM(rows) <> {population})"
                      ).fetchone()[0]
    checks.add("grid_rows_add_to_population", off == 0, f"population={population:,}, grids_not_adding_up={off}")
    bad = con.execute("SELECT COUNT(*) FROM concentration_index WHERE NOT (hhi_state > 0 AND hhi_state <= 1 "
                      "AND hhi_msa > 0 AND hhi_msa <= 1 AND hhi_seller > 0 AND hhi_seller <= 1)").fetchone()[0]
    checks.add("hhi_between_0_and_1", bad == 0, f"years_outside={bad}")
    late = con.execute("SELECT MAX(latest_first_month_on_book) FROM early_payment_default").fetchone()[0]
    checks.add("epd_leaves_out_late_seen_loans", late <= 3, f"latest first month on book in the EPD population={late}")


def write_charts(con, output_dir: Path, sample: bool) -> list[Path]:
    # Book mix over time (occupancy and purpose shares) and the credit score x LTV default-rate grid
    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, dim in zip(axes, ("occupancy", "loan_purpose")):
        df = con.execute(f"SELECT snapshot_month, value, share FROM book_mix WHERE dimension = '{dim}' "
                         "AND MONTH(snapshot_month) = 12").df()
        piv = df.pivot(index="snapshot_month", columns="value", values="share").fillna(0) * 100
        ax.stackplot(piv.index, piv.T.values, labels=piv.columns, alpha=0.85)
        ax.set_title(f"Share of balance by {dim.replace('_', ' ')}", loc="left", fontsize=10)
        ax.set_ylabel("%")
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        ax.spines[["top", "right"]].set_visible(False)
    co = dict(con.execute("SELECT snapshot_month, share FROM book_mix WHERE dimension = 'loan_purpose' "
                          "AND value = 'cash-out refinance' AND MONTH(snapshot_month) = 12").fetchall())
    inv = dict(con.execute("SELECT snapshot_month, share FROM book_mix WHERE dimension = 'occupancy' "
                           "AND value = 'investor' AND MONTH(snapshot_month) = 12").fetchall())
    hi = max(co, key=co.get) if co else None
    last = max(co) if co else None
    head = (f"Cash-out refinancing peaked at {co[hi]:.0%} of balance (December {hi.year}) and is {co[last]:.0%} "
            f"in December {last.year}; investor loans at most {max(inv.values(), default=0):.0%}\n" if co else "")
    fig.suptitle(head + f"December books ({'sample' if sample else 'full'} database)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    paths.append(output_dir / "book_mix_over_time.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    df = con.execute("SELECT row_value, column_value, default_rate, rows FROM risk_grids "
                     "WHERE grid = 'credit score x orig LTV'").df()
    piv = df.pivot(index="row_value", columns="column_value", values="default_rate") * 100
    n = df.pivot(index="row_value", columns="column_value", values="rows")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(piv.values, cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(piv.columns)), [c[3:] for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [r[3:] for r in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            if not np.isnan(piv.values[i, j]):
                ax.text(j, i, f"{piv.values[i, j]:.1f}%\nn={int(n.values[i, j]):,}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("Original LTV (%)")
    ax.set_ylabel("Credit score")
    fig.colorbar(im, ax=ax, label="12-month default rate (%)")
    rng = lambda axis: float(np.nanmax(np.nanmax(piv.values, axis=axis) / np.nanmin(np.where(piv.values > 0, piv.values,
                                                                                          np.nan), axis=axis)))
    ax.set_title(f"Default rate varies up to {rng(0):.0f}x across score bands and {rng(1):.0f}x across LTV bands\n"
                 f"12-month default rate, December books ({'sample' if sample else 'full'} database)", loc="left",
                 fontsize=11)
    fig.tight_layout()
    paths.append(output_dir / "credit_score_ltv_grid.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def main() -> None:
    # Build the tables and check them inside one transaction; CSVs and charts after commit
    # A failed check rolls back so the earlier tables stay in place
    args = parse_args()
    checks = Checks()
    cut = date.fromisoformat(settings()["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    tables = ("book_over_time", "book_mix", "risk_grids", "capital_ltv_bands", "concentration_index",
              "early_payment_default", "arrears_bounce", "book_today_vs_precrisis")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_tables(con, cut)
            print(f"Database: {'sample' if args.sample else 'full'}")
            for r in con.execute("SELECT * FROM book_today_vs_precrisis").fetchall():
                print(f"  {r[0]}: loans={r[1]:,}, avg score={r[3]:.0f}, avg orig LTV={r[4]:.1f}, avg current LTV="
                      f"{r[5]:.1f}, investor={r[7]:.1%}, cash-out={r[8]:.1%}, LTV>90={r[9]:.1%}, score<680={r[10]:.1%}")
            run_checks(con, checks)
            checks.finish()
            record_run(con, "1.28", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for table in tables:
            path = output_dir / f"{table}.csv"
            con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
            paths.append(path)
        paths += write_charts(con, output_dir, args.sample)
        for path in paths:
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
