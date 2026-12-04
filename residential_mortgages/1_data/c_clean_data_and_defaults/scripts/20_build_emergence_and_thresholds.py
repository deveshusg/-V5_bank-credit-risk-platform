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
import matplotlib.pyplot as plt
import duckdb

from residential_mortgages.shared import Checks, connect, record_run, settings

THRESHOLDS = (2, 3, 4)  # months behind: 60, 90 and 120 days
CURE_MONTHS = 3


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.17 emergence and thresholds")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def era_case(config: dict, column: str) -> str:
    # Build the SQL CASE expression mapping a date column's calendar year to its settings era
    # Sort non-reference eras chronologically and emit BETWEEN year bounds
    eras = sorted(((n, b) for n, b in config["eras"].items() if n != "reference_era"), key=lambda e: e[1][0])
    return "CASE " + " ".join(f"WHEN YEAR({column}) BETWEEN {s} AND {e} THEN '{n}'" for n, (s, e) in eras) + " END"


def load_quarters(con) -> list[str]:
    # Load ordered acquisition quarters from loans and validate monthly and episode tables once
    # Check non-blank valid quarters and non-null keys before any per-quarter work starts
    quarters = [r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM loans ORDER BY 1").fetchall()]
    known = set(quarters)
    lm_stats = con.execute(
        "SELECT acquisition_quarter, "
        "COUNT(*) FILTER (WHERE loan_id IS NULL OR reporting_period IS NULL) AS null_keys "
        "FROM loan_months_clean GROUP BY 1"
    ).fetchall()
    bad_lm = [q for q, _ in lm_stats if q is None or not str(q).strip() or q not in known]
    if bad_lm:
        raise RuntimeError(f"loan_months_clean contains blank or unknown acquisition_quarter values: {bad_lm}")
    null_rows = sum(n for _, n in lm_stats)
    if null_rows:
        raise RuntimeError(f"loan_months_clean contains {null_rows} rows with NULL loan_id or reporting_period")
    ep_quarters = [r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM default_episodes").fetchall()]
    bad_ep = [q for q in ep_quarters if q is None or not str(q).strip() or q not in known]
    if bad_ep:
        raise RuntimeError(f"default_episodes contains blank or unknown acquisition_quarter values: {bad_ep}")
    return quarters


def cleanup_staging(con) -> None:
    # Drop per-quarter temporary tables and cross-quarter staging tables
    # Safe to call in autocommit mode before staging, after commit, or on failure
    for table in (
        "q_eps",
        "q_hits",
        "q_th_loans",
        "q_december",
        "stage_threshold_counts",
        "stage_emergence_months",
    ):
        con.execute(f"DROP TABLE IF EXISTS {table}")


def stage_quarters(con, config: dict, quarters: list[str], cut: date) -> None:
    # Stage emergence episodes and threshold numerator/denominator counts one quarter at a time
    # Run in autocommit mode and drop per-quarter temp tables each iteration so memory stays flat
    cleanup_staging(con)
    con.execute(
        """
        CREATE OR REPLACE TABLE stage_emergence_months (
            loan_id VARCHAR,
            episode_number INTEGER,
            default_month DATE,
            first_missed DATE,
            emergence_months BIGINT,
            left_censored BOOLEAN,
            era VARCHAR
        )
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE stage_threshold_counts (
            months_behind_trigger INTEGER,
            year BIGINT,
            loans_first_reaching BIGINT,
            december_book BIGINT,
            december_defaulted BIGINT,
            cnt_defaulted_12m BIGINT,
            sum_defaulted_12m BIGINT,
            sum_later_cured BIGINT,
            sum_later_lost BIGINT
        )
        """
    )
    hit_cols = ", ".join(f"MIN(reporting_period) FILTER (WHERE months_behind >= {t}) AS h{t}" for t in THRESHOLDS)
    book_cols = ", ".join(
        f"COUNT(*) FILTER (WHERE h.h{t} IS NULL OR h.h{t} > m.reporting_period) AS book_{t}, "
        f"COUNT(*) FILTER (WHERE (h.h{t} IS NULL OR h.h{t} > m.reporting_period) AND d12) AS defaulted_{t}"
        for t in THRESHOLDS
    )
    trigger_values = ", ".join(f"({t})" for t in THRESHOLDS)
    book_case = "CASE t " + " ".join(f"WHEN {t} THEN d.book_{t}" for t in THRESHOLDS) + " END"
    defaulted_case = "CASE t " + " ".join(f"WHEN {t} THEN d.defaulted_{t}" for t in THRESHOLDS) + " END"

    for quarter in quarters:
        q = quarter.replace("'", "''")
        # Cache this quarter's adjusted default episodes so all downstream joins probe a small temp table
        # Partition pruning on acquisition_quarter reads only the matching row groups from default_episodes
        con.execute("DROP TABLE IF EXISTS q_eps")
        con.execute(
            f"""
            CREATE TEMP TABLE q_eps AS
            SELECT loan_id, episode_number, trigger, default_month, end_month
            FROM default_episodes
            WHERE acquisition_quarter = '{q}' AND version = 'adjusted'
            """
        )

        # Compute emergence months for arrears defaults in this quarter in a single monthly scan
        # Find the last 0-behind month before default via a window and take the first 1+-behind month after it
        con.execute(
            f"""
            INSERT INTO stage_emergence_months
            WITH eps AS (
                SELECT loan_id, episode_number, default_month
                FROM q_eps
                WHERE trigger = 'arrears'
            ),
            joined AS (
                SELECT e.loan_id, e.episode_number, e.default_month,
                       m.reporting_period, m.months_behind
                FROM eps e
                JOIN loan_months_clean m
                  ON m.loan_id = e.loan_id
                 AND m.acquisition_quarter = '{q}'
                 AND m.reporting_period <= e.default_month
                 AND (m.months_behind = 0 OR m.months_behind >= 1)
            ),
            with_last_zero AS (
                SELECT loan_id, episode_number, default_month, reporting_period, months_behind,
                       MAX(CASE WHEN reporting_period < default_month AND months_behind = 0
                                THEN reporting_period END) OVER (PARTITION BY loan_id, episode_number) AS last_current
                FROM joined
            ),
            run_start AS (
                SELECT loan_id, episode_number, default_month, last_current,
                       MIN(reporting_period) AS first_missed
                FROM with_last_zero
                WHERE reporting_period > COALESCE(last_current, DATE '1900-01-01')
                  AND months_behind >= 1
                GROUP BY 1, 2, 3, 4
            )
            SELECT loan_id, episode_number, default_month, first_missed,
                   DATEDIFF('month', first_missed, default_month) AS emergence_months,
                   last_current IS NULL AS left_censored,
                   {era_case(config, 'default_month')} AS era
            FROM run_start
            """
        )

        # Find first trigger months and cure/credit-exit history only for loans reaching the lowest threshold
        # Partitioning the window by loan within one quarter keeps sort buffers small and frees them per quarter
        con.execute("DROP TABLE IF EXISTS q_hits")
        con.execute(
            f"""
            CREATE TEMP TABLE q_hits AS
            SELECT loan_id, {hit_cols}
            FROM loan_months_clean
            WHERE acquisition_quarter = '{q}'
              AND NOT months_behind_unknown
              AND months_behind >= {min(THRESHOLDS)}
            GROUP BY 1
            """
        )
        con.execute("DROP TABLE IF EXISTS q_th_loans")
        con.execute(
            f"""
            CREATE TEMP TABLE q_th_loans AS
            WITH hist AS (
                SELECT loan_id,
                       MAX(reporting_period) FILTER (WHERE months_behind = 0 AND b1 = 0 AND b2 = 0
                                                     AND p2 = reporting_period - INTERVAL 2 MONTH) AS last_cure,
                       BOOL_OR(is_exit_month AND exit_code IN ('02', '03', '09', '15')) AS lost
                FROM (SELECT loan_id, reporting_period, months_behind, is_exit_month, exit_code,
                             LAG(months_behind, 1) OVER w AS b1, LAG(months_behind, 2) OVER w AS b2,
                             LAG(reporting_period, 2) OVER w AS p2
                      FROM loan_months_clean
                      WHERE acquisition_quarter = '{q}'
                        AND loan_id IN (SELECT loan_id FROM q_hits)
                      WINDOW w AS (PARTITION BY loan_id ORDER BY reporting_period))
                GROUP BY 1
            )
            SELECT * FROM q_hits LEFT JOIN hist USING (loan_id)
            """
        )

        # Count performing December loans below each trigger and 12-month defaults for this quarter
        # Probe q_eps and q_th_loans per quarter instead of scanning all 275M December rows together
        con.execute("DROP TABLE IF EXISTS q_december")
        con.execute(
            f"""
            CREATE TEMP TABLE q_december AS
            SELECT YEAR(m.reporting_period) AS year, {book_cols}
            FROM (SELECT loan_id, reporting_period,
                         EXISTS (SELECT 1 FROM q_eps e
                                 WHERE e.loan_id = x.loan_id
                                   AND e.default_month > x.reporting_period
                                   AND e.default_month <= x.reporting_period + INTERVAL 12 MONTH) AS d12
                  FROM loan_months_clean x
                  WHERE x.acquisition_quarter = '{q}'
                    AND MONTH(reporting_period) = 12
                    AND NOT is_exit_month
                    AND NOT EXISTS (SELECT 1 FROM q_eps e
                                    WHERE e.loan_id = x.loan_id
                                      AND x.reporting_period BETWEEN e.default_month AND e.end_month)) m
            LEFT JOIN q_th_loans h USING (loan_id)
            GROUP BY 1
            """
        )

        # Aggregate per-quarter trigger outcomes and December book totals for every threshold into staging
        # Store numerator sums and observation counts so final ratios across quarters match global averages
        parts = []
        for t in THRESHOLDS:
            parts.append(
                f"""
                SELECT {t}::INTEGER AS months_behind_trigger,
                       YEAR(f.h{t}) AS year,
                       COUNT(*)::BIGINT AS loans_first_reaching,
                       NULL::BIGINT AS december_book,
                       NULL::BIGINT AS december_defaulted,
                       COUNT(defaulted_12m)::BIGINT AS cnt_defaulted_12m,
                       COALESCE(SUM(defaulted_12m::INT), 0)::BIGINT AS sum_defaulted_12m,
                       COALESCE(SUM(later_cured::INT), 0)::BIGINT AS sum_later_cured,
                       COALESCE(SUM(later_lost::INT), 0)::BIGINT AS sum_later_lost
                FROM (
                    SELECT f.loan_id, f.h{t},
                           COALESCE(f.last_cure > f.h{t}, FALSE) AS later_cured,
                           COALESCE(f.lost, FALSE) AS later_lost,
                           CASE WHEN f.h{t} + INTERVAL 12 MONTH <= DATE '{cut}' THEN EXISTS (
                               SELECT 1 FROM q_eps e
                               WHERE e.loan_id = f.loan_id
                                 AND e.default_month <= f.h{t} + INTERVAL 12 MONTH
                                 AND e.end_month >= f.h{t})
                           END AS defaulted_12m
                    FROM q_th_loans f
                    WHERE f.h{t} IS NOT NULL
                ) f
                GROUP BY 1, 2
                """
            )
        parts.append(
            f"""
            SELECT v.t::INTEGER AS months_behind_trigger,
                   d.year,
                   0::BIGINT AS loans_first_reaching,
                   {book_case}::BIGINT AS december_book,
                   {defaulted_case}::BIGINT AS december_defaulted,
                   0::BIGINT AS cnt_defaulted_12m,
                   0::BIGINT AS sum_defaulted_12m,
                   0::BIGINT AS sum_later_cured,
                   0::BIGINT AS sum_later_lost
            FROM q_december d
            CROSS JOIN (VALUES {trigger_values}) v(t)
            """
        )
        con.execute("INSERT INTO stage_threshold_counts " + " UNION ALL ".join(parts))

    con.execute("DROP TABLE IF EXISTS q_eps")
    con.execute("DROP TABLE IF EXISTS q_hits")
    con.execute("DROP TABLE IF EXISTS q_th_loans")
    con.execute("DROP TABLE IF EXISTS q_december")


def build_final_tables(con, cut: date) -> None:
    # Promote staged emergence rows and combine per-quarter threshold counts into the final tables
    # Run inside the transaction so both tables replace prior results only when all checks pass
    con.execute("CREATE OR REPLACE TABLE emergence_months AS SELECT * FROM stage_emergence_months")
    trigger_values = ", ".join(f"({t})" for t in THRESHOLDS)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE threshold_sensitivity AS
        WITH years AS (
            SELECT v.t::INTEGER AS months_behind_trigger, r.range::BIGINT AS year
            FROM (VALUES {trigger_values}) v(t)
            CROSS JOIN range(2000, {cut.year + 1}) r
        ),
        agg AS (
            SELECT months_behind_trigger,
                   year,
                   SUM(loans_first_reaching)::BIGINT AS loans_first_reaching,
                   SUM(december_book)::BIGINT AS december_book,
                   SUM(december_defaulted)::BIGINT AS december_defaulted,
                   SUM(cnt_defaulted_12m)::BIGINT AS cnt_defaulted_12m,
                   SUM(sum_defaulted_12m)::BIGINT AS sum_defaulted_12m,
                   SUM(sum_later_cured)::BIGINT AS sum_later_cured,
                   SUM(sum_later_lost)::BIGINT AS sum_later_lost
            FROM stage_threshold_counts
            GROUP BY 1, 2
        )
        SELECT y.months_behind_trigger,
               y.year,
               COALESCE(a.loans_first_reaching, 0)::BIGINT AS loans_first_reaching,
               a.december_book,
               CASE WHEN MAKE_DATE(y.year + 1, 12, 1) <= DATE '{cut}'
                    THEN a.december_defaulted::DOUBLE / a.december_book::DOUBLE
               END AS rate_12m_december_book,
               a.sum_defaulted_12m::DOUBLE / NULLIF(a.cnt_defaulted_12m, 0)::DOUBLE AS share_defaulted_within_12m,
               a.sum_later_cured::DOUBLE / NULLIF(a.loans_first_reaching, 0)::DOUBLE AS share_later_cured,
               a.sum_later_lost::DOUBLE / NULLIF(a.loans_first_reaching, 0)::DOUBLE AS share_later_credit_exit
        FROM years y
        LEFT JOIN agg a USING (months_behind_trigger, year)
        ORDER BY y.months_behind_trigger, y.year
        """
    )


def known_answer_tests(config: dict, checks: Checks) -> None:
    # Three hand-made loans across two quarters in an in-memory database run through the same pipeline
    # A: 1,2,3,4 behind Jul-Oct 2000, cures Jan 2001. B: 1,1,2,3,4,5 behind in 2001, credit exit 09 in Jun 2001
    # C: always current 2000-2003. Cut 2003-12
    mem = duckdb.connect()
    quarters_map = {"A": "2000Q1", "B": "2001Q1", "C": "2000Q1"}
    behind = {
        "A": [0] * 6 + [1, 2, 3, 4, 0, 0] + [0] * 12,
        "B": [0] * 12 + [1, 1, 2, 3, 4, 5],
        "C": [0] * 48,
    }
    rows = []
    for loan, seq in behind.items():
        for i, b in enumerate(seq):
            exit_ = loan == "B" and i == len(seq) - 1
            rows.append((loan, quarters_map[loan], date(2000 + i // 12, i % 12 + 1, 1), b, False, exit_, "09" if exit_ else None))
    mem.execute("CREATE TABLE loans AS SELECT * FROM (VALUES ('A', '2000Q1'), ('B', '2001Q1'), ('C', '2000Q1')) t(loan_id, acquisition_quarter)")
    mem.execute("CREATE TABLE loan_months_clean (loan_id VARCHAR, acquisition_quarter VARCHAR, reporting_period DATE, "
                "months_behind INTEGER, months_behind_unknown BOOLEAN, is_exit_month BOOLEAN, exit_code VARCHAR)")
    mem.executemany("INSERT INTO loan_months_clean VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    mem.execute("CREATE TABLE default_episodes AS SELECT * FROM (VALUES "
                "('A', '2000Q1', 'adjusted', 1, 'arrears', DATE '2000-09-01', DATE '2001-01-01'), "
                "('B', '2001Q1', 'adjusted', 1, 'arrears', DATE '2001-04-01', DATE '2001-06-01')) "
                "t(loan_id, acquisition_quarter, version, episode_number, trigger, default_month, end_month)")
    quarters = load_quarters(mem)
    stage_quarters(mem, config, quarters, date(2003, 12, 1))
    build_final_tables(mem, date(2003, 12, 1))
    cleanup_staging(mem)
    got_em = mem.execute("SELECT loan_id, emergence_months, left_censored FROM emergence_months ORDER BY 1").fetchall()
    exp_em = [("A", 2, False), ("B", 3, False)]
    checks.add("known_answer_emergence", got_em == exp_em, f"got {got_em}, expected {exp_em}")
    got = mem.execute(
        "SELECT months_behind_trigger, year, loans_first_reaching, december_book, rate_12m_december_book, "
        "share_defaulted_within_12m, share_later_cured, share_later_credit_exit "
        "FROM threshold_sensitivity ORDER BY 1, 2").fetchall()
    expected = [r for t in THRESHOLDS for r in [
        (t, 2000, 1, 2, 0.5, 1.0, 1.0, 0.0), (t, 2001, 1, 1, 0.0, 1.0, 0.0, 1.0),
        (t, 2002, 0, 1, 0.0, None, None, None), (t, 2003, 0, 1, None, None, None, None)]]
    checks.add("known_answer_thresholds", got == expected,
               "3 hand-made loans x 3 triggers x 4 years" + ("" if got == expected else f": got {got}"))
    mem.close()


def run_checks(con, cut: date, checks: Checks, quarters: list[str]) -> None:
    # Verify emergence non-negativity, threshold monotonicity, valid shares, and December rate recompute
    # Recompute December 12-month default rates directly from source tables one quarter at a time
    negative, episodes, arrears_eps = con.execute(
        "SELECT COUNT(*) FILTER (WHERE emergence_months < 0), COUNT(*), "
        "(SELECT COUNT(*) FROM default_episodes WHERE version = 'adjusted' AND trigger = 'arrears') "
        "FROM emergence_months"
    ).fetchone()
    checks.add("emergence_not_negative_and_complete", negative == 0 and episodes == arrears_eps,
               f"episodes={episodes:,} of {arrears_eps:,} arrears defaults, negative={negative}")
    totals = dict(con.execute(
        "SELECT months_behind_trigger, SUM(loans_first_reaching) FROM threshold_sensitivity GROUP BY 1").fetchall())
    checks.add("fewer_triggered_as_threshold_rises", totals[2] >= totals[3] >= totals[4],
               f"2 months={totals[2]:,}, 3 months={totals[3]:,}, 4 months={totals[4]:,}")
    # NULL-safe: a share may be NULL only where it has no population (no triggered loans / window not ended)
    outside = con.execute(
        f"""
        SELECT COUNT(*) FROM threshold_sensitivity
        WHERE share_defaulted_within_12m NOT BETWEEN 0 AND 1 OR rate_12m_december_book NOT BETWEEN 0 AND 1
           OR share_later_cured NOT BETWEEN 0 AND 1 OR share_later_credit_exit NOT BETWEEN 0 AND 1
           OR (loans_first_reaching > 0 AND (share_later_cured IS NULL OR share_later_credit_exit IS NULL))
           OR (loans_first_reaching > 0 AND share_defaulted_within_12m IS NULL
               AND MAKE_DATE(year + 1, 12, 1) <= DATE '{cut}')
           OR (rate_12m_december_book IS NULL AND december_book > 0 AND MAKE_DATE(year + 1, 12, 1) <= DATE '{cut}')
        """
    ).fetchone()[0]
    checks.add("shares_between_0_and_1", outside == 0, f"rows_outside_or_unexpected_null={outside}")

    # Independent recompute of rate_12m_december_book for every threshold in up to two years (2008 and the
    # last year whose 12 months have ended) directly from loan_months_clean and default_episodes per quarter
    years = sorted(set(y for y in (2008, cut.year - 1) if 2000 <= y and date(y + 1, 12, 1) <= cut))
    counts = {(t, y): [0, 0] for t in THRESHOLDS for y in years}
    if years:
        max_dec_date = date(max(years), 12, 1)
        open_exprs = ", ".join(
            f"COALESCE(BOOL_OR(reporting_period = DATE '{y}-12-01' AND NOT is_exit_month), FALSE) AS open_{y}"
            for y in years
        )
        below_exprs = ", ".join(
            f"COUNT(*) FILTER (WHERE reporting_period <= DATE '{y}-12-01' "
            f"AND NOT months_behind_unknown AND months_behind >= {t}) = 0 AS below_{t}_{y}"
            for t in THRESHOLDS
            for y in years
        )
        ep_exprs = ", ".join(
            f"COALESCE(BOOL_OR(DATE '{y}-12-01' BETWEEN default_month AND end_month), FALSE) AS in_ep_{y}, "
            f"COALESCE(BOOL_OR(default_month BETWEEN DATE '{y + 1}-01-01' AND DATE '{y + 1}-12-01'), FALSE) AS def_{y}"
            for y in years
        )
        agg_exprs = ", ".join(
            f"COALESCE(COUNT(*) FILTER (WHERE d.open_{y} AND d.below_{t}_{y} AND NOT COALESCE(e.in_ep_{y}, FALSE)), 0), "
            f"COALESCE(COUNT(*) FILTER (WHERE d.open_{y} AND d.below_{t}_{y} AND NOT COALESCE(e.in_ep_{y}, FALSE) "
            f"AND COALESCE(e.def_{y}, FALSE)), 0)"
            for t in THRESHOLDS
            for y in years
        )
        having_expr = " OR ".join(f"open_{y}" for y in years)
        for quarter in quarters:
            q = quarter.replace("'", "''")
            row = con.execute(
                f"""
                WITH dec_loans AS (
                    SELECT loan_id, {open_exprs}, {below_exprs}
                    FROM loan_months_clean
                    WHERE acquisition_quarter = '{q}'
                      AND reporting_period <= DATE '{max_dec_date}'
                    GROUP BY loan_id
                    HAVING {having_expr}
                ),
                eps_flags AS (
                    SELECT loan_id, {ep_exprs}
                    FROM default_episodes
                    WHERE acquisition_quarter = '{q}' AND version = 'adjusted'
                    GROUP BY loan_id
                )
                SELECT {agg_exprs}
                FROM dec_loans d
                LEFT JOIN eps_flags e USING (loan_id)
                """
            ).fetchone()
            idx = 0
            for t in THRESHOLDS:
                for y in years:
                    counts[(t, y)][0] += row[idx]
                    counts[(t, y)][1] += row[idx + 1]
                    idx += 2

    diffs = []
    for t in THRESHOLDS:
        for y in years:
            book, defaulted = counts[(t, y)]
            stored = con.execute(
                "SELECT december_book, rate_12m_december_book FROM threshold_sensitivity "
                "WHERE months_behind_trigger = ? AND year = ?", [t, y]).fetchone()
            ok = stored[0] == book and abs((stored[1] or 0) - (defaulted / book if book else 0)) < 1e-12
            diffs.append(f"{t}m {y}: book={book:,}, rate={defaulted / book if book else 0:.2%}"
                         + ("" if ok else f" (stored book={stored[0]}, rate={stored[1]})"))
            if not ok:
                diffs[-1] = "MISMATCH " + diffs[-1]
    checks.add("december_rate_matches_recompute", bool(diffs) and not any(d.startswith("MISMATCH") for d in diffs),
               "; ".join(diffs))
    rows, pairs = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT (months_behind_trigger, year)) FROM threshold_sensitivity").fetchone()
    expected = len(THRESHOLDS) * (cut.year - 2000 + 1)
    checks.add("row_for_every_year_and_threshold", rows == pairs == expected,
               f"rows={rows}, expected={expected}")


def write_outputs(con, output_dir: Path, config: dict, sample: bool) -> list[Path]:
    # Episode-level emergence CSV, summary by era, threshold CSV and a two-panel chart
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, sql in [
        ("emergence_months", "SELECT * FROM emergence_months ORDER BY default_month, loan_id"),
        ("emergence_months_by_era",
         "SELECT era, COUNT(*) AS defaults, QUANTILE_CONT(emergence_months, 0.25) AS p25, "
         "MEDIAN(emergence_months) AS median, QUANTILE_CONT(emergence_months, 0.75) AS p75 "
         "FROM emergence_months WHERE NOT left_censored GROUP BY 1 ORDER BY MIN(default_month)"),
        ("threshold_sensitivity", "SELECT * FROM threshold_sensitivity"),
    ]:
        path = output_dir / f"{name}.csv"
        con.execute(f"COPY ({sql}) TO '{path}' (HEADER)")
        paths.append(path)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True)
    colours = {2: "#90cdf4", 3: "#2b6cb0", 4: "#1a365d"}
    for t in THRESHOLDS:
        rows = con.execute(
            "SELECT year, share_defaulted_within_12m, share_later_cured, share_later_credit_exit "
            "FROM threshold_sensitivity WHERE months_behind_trigger = ? AND loans_first_reaching >= 10 ORDER BY 1",
            [t],
        ).fetchall()
        label = f"{t} months behind ({t * 30} days)"
        for i, ax in enumerate(axes):
            pts = [(r[0], 100 * r[i + 1]) for r in rows if r[i + 1] is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=colours[t], label=label)
    axes[0].set_title("Really defaulted within 12 months", loc="left", fontsize=10)
    axes[1].set_title("Later cured (3 months in a row current)", loc="left", fontsize=10)
    axes[2].set_title("Later lost (credit exit)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_ylabel("% of loans first reaching the trigger")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    w = dict((t, (d, c)) for t, d, c in con.execute(
        "SELECT months_behind_trigger, SUM(share_defaulted_within_12m * loans_first_reaching) "
        "/ SUM(loans_first_reaching) FILTER (WHERE share_defaulted_within_12m IS NOT NULL), "
        "SUM(share_later_cured * loans_first_reaching) / SUM(loans_first_reaching) "
        "FROM threshold_sensitivity GROUP BY 1").fetchall())
    fig.suptitle(f"Of loans first 60 days behind, {w[2][0]:.0%} really default within a year and {w[2][1]:.0%} "
                 f"later cure; at 90 days, {w[3][0]:.0%} default and {w[3][1]:.0%} cure\n"
                 f"By year the trigger was first reached; years with at least 10 loans "
                 f"({'sample' if sample else 'full'} database)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    chart = output_dir / "cure_and_default_by_threshold.png"
    fig.savefig(chart, dpi=150)
    plt.close(fig)
    return paths + [chart]


def main() -> None:
    # Stage per-quarter emergence and threshold counts in autocommit mode, then build and check in one transaction
    # Roll back on check failure and drop temporary and staging tables on exit either way
    args = parse_args()
    checks = Checks()
    config = settings()
    cut = date.fromisoformat(config["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        known_answer_tests(config, checks)
        quarters = load_quarters(con)
        stage_quarters(con, config, quarters, cut)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_final_tables(con, cut)
            med = con.execute("SELECT MEDIAN(emergence_months), COUNT(*) FROM emergence_months").fetchone()
            overall = con.execute(
                "SELECT months_behind_trigger, SUM(loans_first_reaching), "
                "SUM(share_defaulted_within_12m * loans_first_reaching) / SUM(loans_first_reaching) "
                "FILTER (WHERE share_defaulted_within_12m IS NOT NULL), "
                "SUM(share_later_cured * loans_first_reaching) / SUM(loans_first_reaching), "
                "SUM(share_later_credit_exit * loans_first_reaching) / SUM(loans_first_reaching) "
                "FROM threshold_sensitivity GROUP BY 1 ORDER BY 1"
            ).fetchall()
            print(f"Database: {'sample' if args.sample else 'full'}")
            print(f"Control totals: arrears defaults={med[1]:,}, median emergence={med[0]} months; " + "; ".join(
                f"{t} behind: loans={n:,}, defaulted within 12m={d:.1%}, later cured={c:.1%}, later lost={l:.1%}"
                for t, n, d, c, l in overall))
            run_checks(con, cut, checks, quarters)
            checks.finish()
            record_run(con, "1.17", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        cleanup_staging(con)
        for path in write_outputs(con, output_dir, config, args.sample):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        try:
            cleanup_staging(con)
        finally:
            con.close()


if __name__ == "__main__":
    main()
