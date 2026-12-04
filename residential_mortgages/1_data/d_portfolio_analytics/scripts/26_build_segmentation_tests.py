import argparse
import math
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "tmp" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from residential_mortgages.shared import Checks, connect, record_run

SPLITS = {
    "occupancy": "occupancy_label",
    "loan_purpose": "loan_purpose_label",
    "first_time_buyer": "COALESCE(NULLIF(TRIM(first_time_buyer), ''), 'blank')",
    "high_ltv_over_90": "CASE WHEN orig_ltv > 90 THEN 'yes' ELSE 'no' END",
}
SCORE_BAND = ("CASE WHEN credit_score IS NULL THEN 'blank' WHEN credit_score < 620 THEN '<620' WHEN credit_score < 680 "
              "THEN '620-679' WHEN credit_score < 720 THEN '680-719' WHEN credit_score < 760 THEN '720-759' ELSE '760+' END")
LTV_BAND = ("CASE WHEN orig_ltv <= 60 THEN '<=60' WHEN orig_ltv <= 80 THEN '60-80' WHEN orig_ltv <= 90 THEN '80-90' "
            "WHEN orig_ltv <= 95 THEN '90-95' ELSE '>95' END")
TOP_DRIVERS = 8
MIN_POCKET_ROWS = 1000
POCKET_MULTIPLE = 3
MIN_SEGMENT_ROWS, MIN_SEGMENT_DEFAULTS = 1000, 20
MIN_YEARS, MIN_YEAR_DEFAULTS = 5, 20
STAT_SAMPLE_ROWS = 2_000_000  # cap on rows pulled into pandas for IV ranks, KS and divergence
Z95 = 1.959963984540054


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.23 segmentation tests")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def build_population(con) -> list[str]:
    # December performing rows with a known outcome, with origination fields and the step 1.22 features
    # Returns the top drivers (by IV in step 1.22) that are numeric columns of the population
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE seg_rows AS
        SELECT YEAR(b.snapshot_month) AS year, (b.outcome_12m = 'default')::INT AS bad, l.*,  -- l.* has loan_id
               f.months_behind_last_month, f.worst_arrears_6m, f.worst_arrears_12m, f.months_since_last_arrears,
               f.current_ltv_known, f.balance_paid_down_share, f.months_on_book, f.rate_incentive
        FROM book_snapshots b JOIN loans_clean l USING (loan_id)
        JOIN loan_month_features f ON f.loan_id = b.loan_id AND f.reporting_period = b.snapshot_month
        WHERE MONTH(b.snapshot_month) = 12 AND b.default_status_adjusted = 'performing'
          AND b.outcome_12m IN ('default', 'no_default')
        """
    )
    cols = {r[0]: r[1] for r in con.execute("DESCRIBE seg_rows").fetchall()}
    top = con.execute(
        "SELECT field FROM risk_driver_strength WHERE scope = 'all' ORDER BY information_value DESC").fetchall()
    numeric = [f for (f,) in top if f in cols and "VARCHAR" not in cols[f] and "BOOL" not in cols[f]]
    # A driver with fewer than two distinct values has no IV rank to compare, so it is left out
    varied = [f for f in numeric if con.execute(f'SELECT COUNT(DISTINCT "{f}") FROM seg_rows').fetchone()[0] > 1]
    return varied[:TOP_DRIVERS]


def iv_of(df: pd.DataFrame, field: str, cuts: list[float]) -> float:
    # IV of one numeric field on book-wide decile cuts (blank its own band), 0.5 added to empty cells
    band = np.where(df[field].isna(), -1, np.searchsorted(cuts, df[field].fillna(0), side="left"))
    g = df.assign(band=band).groupby("band")["bad"].agg(["sum", "count"])
    bad = g["sum"].where(g["sum"] > 0, 0.5)
    good = (g["count"] - g["sum"]).where(g["count"] - g["sum"] > 0, 0.5)
    pb, pg = bad / bad.sum(), good / good.sum()
    return float(((pg - pb) * np.log(pg / pb)).sum())


def ks(a: pd.Series, b: pd.Series) -> float | None:
    a, b = a.dropna(), b.dropna()
    return float(stats.ks_2samp(a, b).statistic) if len(a) and len(b) else None


def divergence(a: pd.Series, b: pd.Series, cuts: list[float]) -> float | None:
    # Symmetric information divergence (same form as PSI) of credit score bands, segment against the rest
    a, b = a.dropna(), b.dropna()
    if not len(a) or not len(b):
        return None
    pa = np.bincount(np.searchsorted(cuts, a), minlength=len(cuts) + 1) / len(a)
    pb = np.bincount(np.searchsorted(cuts, b), minlength=len(cuts) + 1) / len(b)
    pa, pb = np.maximum(pa, 1e-4), np.maximum(pb, 1e-4)
    pa, pb = pa / pa.sum(), pb / pb.sum()  # renormalise after flooring empty bands
    return float(((pa - pb) * np.log(pa / pb)).sum())


def build_segmentation(con, drivers: list[str]) -> None:
    # Per split and segment, one estimand for rate, interval and test: one row per loan (its first December in the
    # population), since the same loan recurs across Decembers. default_rate, its 95% Wilson interval and the
    # chi-square p-value use those loan rows; the loan-year rate over every December is kept as a plain column.
    # KS, divergence and Spearman of driver IV ranks use a fixed-seed sample of at most STAT_SAMPLE_ROWS rows
    split_cols = ", ".join(f"{expr} AS {name}" for name, expr in SPLITS.items())
    counts = con.execute(" UNION ALL ".join(
        f"SELECT '{name}' AS split, CAST({name} AS VARCHAR) AS segment, COUNT(*) AS n, SUM(bad) AS d, "
        f"COUNT(DISTINCT loan_id) AS loans FROM (SELECT loan_id, bad, {split_cols} FROM seg_rows) GROUP BY 1, 2"
        for name in SPLITS)).df()
    con.execute(f"CREATE OR REPLACE TEMP TABLE seg_first AS SELECT bad, {split_cols} FROM seg_rows "
                f"QUALIFY ROW_NUMBER() OVER (PARTITION BY loan_id ORDER BY year) = 1")  # built once
    first = con.execute(" UNION ALL ".join(
        f"SELECT '{name}' AS split, CAST({name} AS VARCHAR) AS segment, COUNT(*) AS n, SUM(bad) AS d "
        f"FROM seg_first GROUP BY 1, 2" for name in SPLITS)).df()
    loan_level = {(x.split, x.segment): (int(x.n), int(x.d)) for x in first.itertuples()}
    p_values = {}
    for split, g in first.groupby("split"):
        table = np.column_stack([g["n"] - g["d"], g["d"]])
        p_values[split] = (float(stats.chi2_contingency(table)[1])
                           if len(g) > 1 and (table.sum(axis=0) > 0).all() else 1.0)
    df = con.execute(f"SELECT bad, credit_score, orig_ltv, {', '.join(drivers)}, {split_cols} FROM seg_rows "
                     f"USING SAMPLE {STAT_SAMPLE_ROWS} ROWS (reservoir, 42)").df()
    cuts = {f: sorted(set(np.nanquantile(df[f].astype(float), np.linspace(0.1, 0.9, 9)))) for f in drivers}
    score_cuts = cuts.get("credit_score") or sorted(set(np.nanquantile(df["credit_score"], np.linspace(0.1, 0.9, 9))))
    book_iv = [iv_of(df, f, cuts[f]) for f in drivers]
    rows = []
    for c in counts.itertuples():
        seg = df[df[c.split].astype(str) == c.segment]
        rest = df[df[c.split].astype(str) != c.segment]
        n, d = int(c.n), int(c.d)
        k, kd = loan_level.get((c.split, c.segment), (0, 0))
        rate = kd / k if k else 0.0
        centre = (rate + Z95 ** 2 / (2 * k)) / (1 + Z95 ** 2 / k)
        half = Z95 * math.sqrt(rate * (1 - rate) / k + Z95 ** 2 / (4 * k * k)) / (1 + Z95 ** 2 / k)
        rank = None
        if d >= MIN_SEGMENT_DEFAULTS and len(seg):  # rank stability uses the loan-year sample
            rho = stats.spearmanr(book_iv, [iv_of(seg, f, cuts[f]) for f in drivers]).statistic
            rank = None if np.isnan(rho) else float(rho)
        # the exact bound at 0 or 100% (floating-point noise would otherwise put the rate outside its interval)
        low, high = (0.0 if kd == 0 else max(0.0, centre - half)), (1.0 if kd == k else min(1.0, centre + half))
        rows.append((c.split, c.segment, n, d, k, kd, rate, low, high, d / n,
                     p_values[c.split], ks(seg["credit_score"], rest["credit_score"]),
                     ks(seg["orig_ltv"], rest["orig_ltv"]),
                     divergence(seg["credit_score"], rest["credit_score"], score_cuts), rank))
    out = pd.DataFrame(rows, columns=["split", "segment", "rows", "defaults", "loans", "loan_defaults", "default_rate",
                                      "ci_low_95", "ci_high_95", "default_rate_loan_years",
                                      "chi_square_p_value", "ks_credit_score", "ks_orig_ltv",
                                      "divergence_credit_score", "driver_rank_correlation_with_book"])
    verdicts = {}
    for split, g in out.groupby("split"):
        big = g[(g["rows"] >= MIN_SEGMENT_ROWS) & (g["defaults"] >= MIN_SEGMENT_DEFAULTS)]
        differs = g["chi_square_p_value"].iloc[0] < 0.05
        reranks = bool(big["driver_rank_correlation_with_book"].min() < 0.5) if len(big) > 1 else False
        verdicts[split] = ("separate model worth testing" if differs and reranks
                           else "same model with a segment flag" if differs else "no split")
    out["verdict"] = out["split"].map(verdicts)
    con.execute("CREATE OR REPLACE TABLE segmentation_tests AS SELECT * FROM out ORDER BY split, segment")


def build_other_tables(con) -> float:
    # Risk pockets, informative missingness and segment sufficiency; returns the book default rate
    book = con.execute("SELECT AVG(bad) FROM seg_rows").fetchone()[0]
    con.execute(
        f"""
        CREATE OR REPLACE TABLE risk_pockets AS
        WITH states AS (SELECT property_state FROM seg_rows GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 10),
        r AS (SELECT {SCORE_BAND} AS score_band, {LTV_BAND} AS ltv_band, occupancy_label,
                     CASE WHEN property_state IN (SELECT * FROM states) THEN property_state ELSE 'other states' END
                         AS state_group, bad FROM seg_rows),
        g AS (SELECT 'occupancy' AS third_split, score_band, ltv_band, occupancy_label AS third_value,
                     COUNT(*) AS rows, SUM(bad) AS defaults FROM r GROUP BY ALL
              UNION ALL
              SELECT 'state group', score_band, ltv_band, state_group, COUNT(*), SUM(bad) FROM r GROUP BY ALL)
        SELECT *, defaults / rows AS default_rate, defaults / rows / {book} AS times_book_rate
        FROM g WHERE rows >= {MIN_POCKET_ROWS} AND defaults / rows >= {POCKET_MULTIPLE} * {book}
        ORDER BY times_book_rate DESC
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE informative_missingness AS
        SELECT 'dti' AS field, dti IS NULL AS blank, COUNT(*) AS rows, SUM(bad) AS defaults, AVG(bad) AS default_rate
        FROM seg_rows GROUP BY 1, 2
        UNION ALL
        SELECT 'credit_score', credit_score IS NULL, COUNT(*), SUM(bad), AVG(bad) FROM seg_rows GROUP BY 1, 2
        ORDER BY 1, 2
        """
    )
    parts = " UNION ALL ".join(
        f"SELECT '{name}' AS split, CAST({expr} AS VARCHAR) AS segment, year, COUNT(*) AS rows, SUM(bad) AS defaults "
        f"FROM seg_rows GROUP BY ALL" for name, expr in SPLITS.items())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE segment_sufficiency AS
        WITH y AS ({parts})
        -- CRE36.82 asks for at least 5 years of observation data; years with 20+ defaults is a separate,
        -- internal stability indicator, not part of the Basel rule
        SELECT y.*, COUNT(*) OVER (PARTITION BY split, segment) AS years_observed,
               COUNT(*) OVER (PARTITION BY split, segment) >= {MIN_YEARS} AS meets_5_years_observation,
               COUNT(*) FILTER (WHERE defaults >= {MIN_YEAR_DEFAULTS}) OVER (PARTITION BY split, segment)
                   AS years_with_20_defaults
        FROM y ORDER BY split, segment, year
        """
    )
    return book


def run_checks(con, book: float, checks: Checks) -> None:
    # Segments add to the population in every split; p-values in [0, 1]; pockets meet the size and rate rule
    population = con.execute("SELECT COUNT(*) FROM seg_rows").fetchone()[0]
    bad_splits = con.execute(
        f"SELECT COUNT(*) FROM (SELECT split FROM segmentation_tests GROUP BY 1 HAVING SUM(rows) <> {population})"
    ).fetchone()[0]
    checks.add("segments_add_to_population", bad_splits == 0, f"population={population:,}, splits_not_adding_up={bad_splits}")
    bad_p = con.execute(
        "SELECT COUNT(*) FROM segmentation_tests WHERE chi_square_p_value < 0 OR chi_square_p_value > 1 "
        "OR chi_square_p_value IS NULL").fetchone()[0]
    checks.add("p_values_between_0_and_1", bad_p == 0, f"outside={bad_p}")
    outside = con.execute("SELECT COUNT(*) FROM segmentation_tests WHERE NOT default_rate BETWEEN ci_low_95 AND ci_high_95"
                          ).fetchone()[0]
    checks.add("rate_inside_its_interval", outside == 0, f"segments_outside={outside}")
    # Book rate recomputed from step 1.20's history (December books, observed outcomes) instead of seg_rows
    hist = con.execute(
        "SELECT SUM(defaults) / SUM(defaults + no_default) FROM default_rate_history "
        "WHERE dimension = 'all' AND MONTH(snapshot_month) = 12").fetchone()[0]
    checks.add("book_rate_matches_step_1_20", abs(hist - book) <= 1e-12, f"here={book:.4%}, step 1.20={hist:.4%}")
    # Pockets recomputed from the raw cells with plain integer arithmetic (defaults x all >= 3 x rows x all defaults)
    want = con.execute(
        f"""WITH t AS (SELECT COUNT(*) AS n, SUM(bad) AS d FROM seg_rows),
                 s AS (SELECT property_state FROM seg_rows GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 10),
                 c AS (SELECT {SCORE_BAND} AS a, {LTV_BAND} AS b, occupancy_label AS o,
                              CASE WHEN property_state IN (SELECT * FROM s) THEN property_state ELSE 'other states' END AS g,
                              bad FROM seg_rows),
                 cells AS (SELECT COUNT(*) AS n, SUM(bad) AS d FROM c GROUP BY a, b, o
                           UNION ALL SELECT COUNT(*), SUM(bad) FROM c GROUP BY a, b, g)
            SELECT COUNT(*), COALESCE(SUM(cells.n), 0) FROM cells, t
            WHERE cells.n >= {MIN_POCKET_ROWS} AND cells.d * t.n >= {POCKET_MULTIPLE} * cells.n * t.d""").fetchone()
    got = con.execute("SELECT COUNT(*), COALESCE(SUM(rows), 0) FROM risk_pockets").fetchone()
    checks.add("pockets_match_recompute", tuple(want) == tuple(got),
               f"pockets={got[0]} with {got[1]:,} rows, recompute={want[0]} with {want[1]:,} rows "
               f"(at least {MIN_POCKET_ROWS:,} rows and {POCKET_MULTIPLE}x the book rate {book:.2%})")
    # One row per loan for the chi-square: the loans counted in each split equal the distinct loans
    loans = con.execute("SELECT COUNT(DISTINCT loan_id) FROM seg_rows").fetchone()[0]
    off = con.execute(f"SELECT COUNT(*) FROM (SELECT split FROM segmentation_tests GROUP BY 1 HAVING SUM(loans) <> {loans})"
                      ).fetchone()[0]
    checks.add("loans_add_to_distinct_loans", off == 0, f"distinct loans={loans:,}, splits_not_adding_up={off}")


def write_outputs(con, output_dir: Path, sample: bool) -> list[Path]:
    # Four CSVs and default rate by segment with 95% intervals, one panel per split
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in ("segmentation_tests", "risk_pockets", "informative_missingness", "segment_sufficiency"):
        path = output_dir / f"{table}.csv"
        con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
        paths.append(path)
    df = con.execute("SELECT * FROM segmentation_tests").df()
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(16, 4.5))
    for ax, (split, g) in zip(axes, df.groupby("split", sort=False)):
        y = 100 * g["default_rate"]
        ax.bar(g["segment"], y, color="#2b6cb0")
        ax.errorbar(g["segment"], y, yerr=[y - 100 * g["ci_low_95"], 100 * g["ci_high_95"] - y], fmt="none",
                    ecolor="#1a202c", capsize=3)
        ax.set_title(f"{split}\n{g['verdict'].iloc[0]} (p = {g['chi_square_p_value'].iloc[0]:.3f})", fontsize=9)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        ax.set_ylabel("12-month default rate (%)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Default rate by candidate segment, one row per loan (its first December), with 95% intervals; "
                 "the verdict is on each panel\n"
                 f"December books, performing loans ({'sample' if sample else 'full'} database)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    chart = output_dir / "default_rate_by_segment.png"
    fig.savefig(chart, dpi=150)
    plt.close(fig)
    return paths + [chart]


def main() -> None:
    # Build the four tables and check them inside one transaction; CSVs and chart after commit
    # A failed check rolls back so the earlier tables stay in place
    args = parse_args()
    checks = Checks()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            drivers = build_population(con)
            build_segmentation(con, drivers)
            book = build_other_tables(con)
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Control totals: book default rate={book:.3%}, drivers compared={', '.join(drivers)}")
            for split, verdict, p in con.execute(
                    "SELECT split, ANY_VALUE(verdict), ANY_VALUE(chi_square_p_value) FROM segmentation_tests "
                    "GROUP BY 1 ORDER BY 1").fetchall():
                print(f"  {split}: {verdict} (chi-square p = {p:.4f})")
            run_checks(con, book, checks)
            checks.finish()
            record_run(con, "1.23", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        for path in write_outputs(con, output_dir, args.sample):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
