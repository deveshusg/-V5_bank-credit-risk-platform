import argparse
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

from residential_mortgages.shared import Checks, check_matches_recompute, connect, record_run

DECEMBER = "MONTH(snapshot_month) = 12"
Z95 = 1.959963984540054


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.21 population waterfall")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def build_loan_stages(con) -> None:
    # The last waterfall step each loan reaches, so every loan has exactly one place in the waterfall
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE loan_stage AS
        WITH d AS (
            SELECT loan_id,
                   BOOL_OR(default_status_adjusted = 'performing') AS ever_performing,
                   BOOL_OR(default_status_adjusted = 'performing' AND outcome_12m IN ('default', 'no_default'))
                       AS ever_known,
                   BOOL_OR(default_status_adjusted = 'performing' AND outcome_12m IN ('default', 'no_default')
                           AND excluded_reason IS NULL) AS ever_in_population,
                   COUNT(*) FILTER (WHERE default_status_adjusted = 'performing'
                                    AND outcome_12m IN ('default', 'no_default')) AS known_rows,
                   COUNT(*) FILTER (WHERE default_status_adjusted = 'performing' AND outcome_12m = 'default')
                       AS default_rows
            FROM book_snapshots WHERE {DECEMBER} GROUP BY 1
        ),
        e AS (SELECT DISTINCT loan_id FROM default_episodes WHERE version = 'adjusted')
        SELECT l.loan_id, l.orig_upb::DOUBLE AS orig_upb, l.credit_score, l.orig_ltv, l.dti, l.note_rate,
               CASE WHEN l.first_payment_month IS NULL THEN 1
                    WHEN NOT COALESCE(d.ever_performing, FALSE) THEN 2
                    WHEN NOT d.ever_known THEN 3
                    WHEN NOT d.ever_in_population THEN 4
                    ELSE 5 END AS last_step,
               e.loan_id IS NOT NULL AS ever_defaulted,
               COALESCE(d.known_rows, 0) AS known_rows, COALESCE(d.default_rows, 0) AS default_rows
        FROM loans_clean l LEFT JOIN d USING (loan_id) LEFT JOIN e USING (loan_id)
        """
    )


def build_waterfall(con) -> None:
    # Loans, December snapshot rows and balance kept at each step, with the reason for each drop
    con.execute(
        f"""
        CREATE OR REPLACE TABLE population_waterfall AS
        -- every later step starts from the step-2 rows, so a row dropped at step 2 never comes back
        WITH s2 AS (SELECT b.* FROM book_snapshots b JOIN loans_clean l USING (loan_id)
                    WHERE {DECEMBER} AND l.first_payment_month IS NOT NULL),
        rows_kept AS (
            SELECT 1 AS step, COUNT(*) AS n, SUM(balance) AS bal FROM book_snapshots WHERE {DECEMBER}
            UNION ALL
            SELECT 2, COUNT(*), SUM(balance) FROM s2
            UNION ALL
            SELECT 3, COUNT(*), SUM(balance) FROM s2 WHERE default_status_adjusted = 'performing'
            UNION ALL
            SELECT 4, COUNT(*), SUM(balance) FROM s2 WHERE default_status_adjusted = 'performing'
              AND outcome_12m IN ('default', 'no_default')
            UNION ALL
            SELECT 5, COUNT(*), SUM(balance) FROM s2 WHERE default_status_adjusted = 'performing'
              AND outcome_12m IN ('default', 'no_default') AND excluded_reason IS NULL
        ),
        loans_kept AS (
            SELECT s.step, COUNT(l.loan_id) AS loans, COALESCE(SUM(l.orig_upb), 0) AS orig_balance
            FROM range(1, 6) s(step) LEFT JOIN loan_stage l ON l.last_step >= s.step GROUP BY 1
        )
        SELECT k.step,
               CASE k.step WHEN 1 THEN 'All loans' WHEN 2 THEN 'With a first payment date'
                   WHEN 3 THEN 'Performing in at least one December snapshot'
                   WHEN 4 THEN 'With a known 12-month outcome' ELSE 'PD development population' END AS stage,
               k.loans, k.loans - LAG(k.loans) OVER (ORDER BY k.step) AS loans_dropped,
               k.orig_balance, r.n AS snapshot_rows, r.n - LAG(r.n) OVER (ORDER BY k.step) AS rows_dropped,
               r.bal AS snapshot_balance,
               CASE k.step WHEN 2 THEN 'no first payment date'
                   WHEN 3 THEN 'never performing at a December: written after the last December, or in default '
                               || 'or probation at every December (rows: in default or probation at the snapshot)'
                   WHEN 4 THEN 'outcome censored: other exit, stopped reporting, or 12 months not over by the cut'
                   WHEN 5 THEN 'other exclusion reason' END AS reason_for_drop
        FROM loans_kept k JOIN rows_kept r USING (step) ORDER BY k.step
        """
    )


def build_profile(con) -> None:
    # Kept loans against each left-out group: medians of key fields, the share that ever defaulted, and the
    # 12-month default rate where known (performing December rows with a known outcome; NULL when none)
    con.execute(
        """
        CREATE OR REPLACE TABLE excluded_population_profile AS
        SELECT CASE last_step WHEN 5 THEN 'kept: PD development population'
                   WHEN 1 THEN 'left out: no first payment date'
                   WHEN 2 THEN 'left out: never performing at a December'
                   WHEN 3 THEN 'left out: outcome always censored'
                   ELSE 'left out: other exclusion' END AS loan_group,
               COUNT(*) AS loans, MEDIAN(credit_score) AS median_credit_score, MEDIAN(orig_ltv) AS median_orig_ltv,
               MEDIAN(dti) AS median_dti, MEDIAN(note_rate)::DOUBLE AS median_note_rate,
               AVG(ever_defaulted::INT) AS share_ever_defaulted,
               SUM(known_rows) AS known_outcome_rows, SUM(default_rows) AS known_outcome_defaults,
               SUM(default_rows) / NULLIF(SUM(known_rows), 0) AS default_rate_12m_where_known
        FROM loan_stage GROUP BY 1 ORDER BY 1 DESC
        """
    )


def build_sample_checks(con, sample: bool) -> None:
    # 12-month default rate over December snapshots with full outcomes, with a 95% interval
    # The interval is clustered by loan, since one loan gives up to one row per December
    # Full run: the full book against the sample database and the 10% development subset;
    # a gap is judged by whether the other rate falls inside the first row's interval
    rate_sql = f"""
        SELECT SUM(d), SUM(n), COUNT(*), SUM(d * d), SUM(d * n), SUM(n * n) FROM (
            SELECT loan_id, COUNT(*) FILTER (WHERE outcome_12m = 'default')::DOUBLE AS d,
                   COUNT(*) FILTER (WHERE outcome_12m IN ('default', 'no_default'))::DOUBLE AS n
            FROM book_snapshots b WHERE {DECEMBER} AND default_status_adjusted = 'performing' {{extra}}
            GROUP BY 1 HAVING n > 0)"""
    results = [("sample database" if sample else "full database", *con.execute(rate_sql.format(extra="")).fetchone())]
    if not sample:
        results.append(("10% development subset", *con.execute(rate_sql.format(
            extra="AND loan_id IN (SELECT loan_id FROM development_subset_loans)")).fetchone()))
        sample_con = connect(sample=True, read_only=True)
        try:
            results.append(("sample database", *sample_con.execute(rate_sql.format(extra="")).fetchone()))
        finally:
            sample_con.close()
    rows = []
    for name, d, n, g, sdd, sdn, snn in results:
        p = d / n
        # Cluster-robust variance of a ratio: sum over loans of (d_i - p n_i)^2, scaled by G / (G - 1)
        se = (g / (g - 1) * (sdd - 2 * p * sdn + p * p * snn)) ** 0.5 / n if g > 1 else 0.0
        rows.append((name, int(d), int(n), int(g), p, p - Z95 * se, p + Z95 * se))
    low, high = rows[0][5], rows[0][6]
    values = ", ".join(
        f"('{name}', {d}, {n}, {g}, {p}, {lo}, {hi}, {p - rows[0][4]}, {str(low <= p <= high).upper()})"
        for name, d, n, g, p, lo, hi in rows
    )
    con.execute(
        f"""CREATE OR REPLACE TABLE population_sample_checks AS
            SELECT * FROM (VALUES {values}) t(population, defaults, rows_known, loans, default_rate_12m,
                                              ci_low_95_loan_clustered, ci_high_95_loan_clustered,
                                              gap_to_first_row, inside_first_row_interval)"""
    )


def run_checks(con, checks: Checks) -> None:
    # Loans per step recomputed as distinct loans in the snapshots (not from loan_stage), and rows dropped
    # counted directly from the dropped rows (not by differencing), so a wrong stage or a non-nested filter fails
    fpm = "loan_id IN (SELECT loan_id FROM loans_clean WHERE first_payment_month IS NOT NULL)"
    perf = f"{DECEMBER} AND default_status_adjusted = 'performing' AND {fpm}"
    known = "outcome_12m IN ('default', 'no_default')"
    check_matches_recompute(
        con, checks, "waterfall_loans_match_recompute",
        "SELECT step, loans FROM population_waterfall",
        f"""SELECT 1, COUNT(*) FROM loans_clean UNION ALL
            SELECT 2, COUNT(*) FROM loans_clean WHERE first_payment_month IS NOT NULL UNION ALL
            SELECT 3, COUNT(DISTINCT loan_id) FROM book_snapshots WHERE {perf} UNION ALL
            SELECT 4, COUNT(DISTINCT loan_id) FROM book_snapshots WHERE {perf} AND {known} UNION ALL
            SELECT 5, COUNT(DISTINCT loan_id) FROM book_snapshots WHERE {perf} AND {known} AND excluded_reason IS NULL""",
    )
    check_matches_recompute(
        con, checks, "waterfall_rows_dropped_match_recompute",
        "SELECT step, rows_dropped FROM population_waterfall WHERE step > 1",
        f"""SELECT 2, -COUNT(*) FROM book_snapshots WHERE {DECEMBER} AND NOT {fpm} UNION ALL
            SELECT 3, -COUNT(*) FROM book_snapshots WHERE {DECEMBER} AND {fpm}
                AND default_status_adjusted IS DISTINCT FROM 'performing' UNION ALL
            SELECT 4, -COUNT(*) FROM book_snapshots WHERE {DECEMBER} AND default_status_adjusted = 'performing'
                AND outcome_12m IS DISTINCT FROM 'default' AND outcome_12m IS DISTINCT FROM 'no_default' UNION ALL
            SELECT 5, -COUNT(*) FROM book_snapshots WHERE {DECEMBER} AND default_status_adjusted = 'performing'
                AND {known} AND excluded_reason IS NOT NULL""",
    )
    rows = con.execute("SELECT reason_for_drop FROM population_waterfall WHERE step > 1").fetchall()
    checks.add("every_drop_has_a_reason", all(r[0] for r in rows), f"steps={len(rows) + 1}")
    profile, total = con.execute(
        "SELECT (SELECT SUM(loans) FROM excluded_population_profile), (SELECT COUNT(*) FROM loans_clean)"
    ).fetchone()
    checks.add("profile_groups_add_to_all_loans", profile == total, f"groups={profile:,}, loans={total:,}")
    # Per-loan known outcomes in the profile must add up to the row-level rate inputs of this database
    p_def, p_known, s_def, s_known = con.execute(
        "SELECT (SELECT SUM(known_outcome_defaults) FROM excluded_population_profile), "
        "(SELECT SUM(known_outcome_rows) FROM excluded_population_profile), defaults, rows_known "
        "FROM population_sample_checks LIMIT 1"
    ).fetchone()
    checks.add("profile_known_outcomes_match_rate", (p_def, p_known) == (s_def, s_known),
               f"profile defaults/known={p_def:,}/{p_known:,}, rate inputs={s_def:,}/{s_known:,}")


def write_outputs(con, output_dir: Path, sample: bool) -> list[Path]:
    # Three CSVs and a horizontal waterfall of loans and December rows kept at each step
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in ("population_waterfall", "excluded_population_profile", "population_sample_checks"):
        path = output_dir / f"{table}.csv"
        con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
        paths.append(path)
    rows = con.execute("SELECT stage, loans, snapshot_rows, rows_dropped FROM population_waterfall ORDER BY step").fetchall()
    biggest = min(rows[1:], key=lambda r: r[3])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, i, label in ((axes[0], 1, "Loans"), (axes[1], 2, "December snapshot rows")):
        vals = [r[i] for r in rows]
        ax.barh([r[0] for r in rows], vals, color=["#a0aec0"] * (len(rows) - 1) + ["#2b6cb0"])
        for y, v in enumerate(vals):
            ax.text(v, y, f" {v:,} ({v / vals[0]:.0%})", va="center", fontsize=8)
        ax.set_title(label, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, vals[0] * 1.3)
    axes[0].invert_yaxis()
    fig.suptitle(f"{1 - rows[-1][2] / rows[0][2]:.0%} of December rows are left out; the largest drop is "
                 f"{-biggest[3]:,} rows at the step '{biggest[0]}'\n"
                 f"Who is in the PD development population ({'sample' if sample else 'full'} database)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    chart = output_dir / "population_waterfall.png"
    fig.savefig(chart, dpi=150)
    plt.close(fig)
    return paths + [chart]


def main() -> None:
    # Build the three tables and check them inside one transaction; CSVs and chart after commit
    # A failed check rolls back so the earlier tables stay in place
    args = parse_args()
    checks = Checks()
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_loan_stages(con)
            build_waterfall(con)
            build_profile(con)
            build_sample_checks(con, args.sample)
            print(f"Database: {'sample' if args.sample else 'full'}")
            for step, stage, loans, rows in con.execute(
                    "SELECT step, stage, loans, snapshot_rows FROM population_waterfall ORDER BY step").fetchall():
                print(f"  {step}. {stage}: loans={loans:,}, December rows={rows:,}")
            for r in con.execute("SELECT * FROM population_sample_checks").fetchall():
                print(f"  12-month default rate, {r[0]}: {r[4]:.3%} (95% loan-clustered interval {r[5]:.3%} to {r[6]:.3%})")
            run_checks(con, checks)
            checks.finish()
            record_run(con, "1.21", Path(__file__).name, args.sample, checks)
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
