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
import numpy as np
import pandas as pd

from residential_mortgages.shared import Checks, connect, record_run, settings

# Transient states first, then absorbing exits; "3+ behind under relief" exists only in the adjusted version
TRANSIENT = ["current", "1 behind", "2 behind", "3+ behind under relief", "in default"]
ABSORBING = ["paid off", "credit exit", "other exit"]
STATES = TRANSIENT + ABSORBING
PERFORMING = TRANSIENT[:4]  # states before default, used for months-to-default
HORIZONS = (6, 12, 24, 36)


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.16 roll rates")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def era_case(config: dict, column: str) -> str:
    # Build the SQL CASE expression mapping a date column's year into settings eras
    # Sort non-reference eras chronologically and emit BETWEEN year bounds
    eras = sorted(((n, b) for n, b in config["eras"].items() if n != "reference_era"), key=lambda e: e[1][0])
    return "CASE " + " ".join(f"WHEN YEAR({column}) BETWEEN {s} AND {e} THEN '{n}'" for n, (s, e) in eras) + " END"


def load_quarters(con) -> list[str]:
    # Load ordered acquisition quarters from loans and confirm loan_months_clean uses no unknown or blank quarters
    # Compare distinct quarters across both tables before per-quarter processing begins
    quarters = [r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM loans ORDER BY 1").fetchall()]
    known = set(quarters)
    lm_quarters = [r[0] for r in con.execute("SELECT DISTINCT acquisition_quarter FROM loan_months_clean").fetchall()]
    bad = [q for q in lm_quarters if q is None or not str(q).strip() or q not in known]
    if bad:
        raise RuntimeError(f"loan_months_clean contains blank or unknown acquisition_quarter values: {bad}")
    return quarters


def cleanup_staging(con) -> None:
    # Drop the temporary staging tables used to accumulate per-quarter counts
    # Safe to call in autocommit mode before staging, after commit, or on failure
    con.execute("DROP TABLE IF EXISTS stage_pair_counts")
    con.execute("DROP TABLE IF EXISTS stage_open_counts")
    con.execute("DROP TABLE IF EXISTS stage_thirty_day_counts")


def quarter_pairs_and_open_sql(config: dict, credit_codes: list[str], quarter: str, cut: date) -> str:
    # Compute monthly transition counts and open-book state counts for one quarter in one pass
    # Join adjusted default episodes for the quarter, take LEAD per loan, and aggregate via GROUPING SETS
    codes = ", ".join(f"'{c}'" for c in credit_codes)
    q = quarter.replace("'", "''")
    return f"""
        WITH states AS (
            SELECT m.loan_id, m.reporting_period AS month,
                   {era_case(config, 'm.reporting_period')} AS era,
                   COALESCE(m.current_upb, 0)::DOUBLE AS balance,
                   CASE
                       WHEN m.is_exit_month AND m.exit_code = '01' THEN 'paid off'
                       WHEN m.is_exit_month AND m.exit_code IN ({codes}) THEN 'credit exit'
                       WHEN m.is_exit_month THEN 'other exit'
                       WHEN e.loan_id IS NOT NULL THEN 'in default'
                       WHEN m.months_behind_unknown OR m.months_behind IS NULL THEN 'unknown'
                       WHEN m.months_behind = 0 THEN 'current'
                       WHEN m.months_behind = 1 THEN '1 behind'
                       WHEN m.months_behind = 2 THEN '2 behind'
                       ELSE '3+ behind under relief'
                   END AS state
            FROM loan_months_clean m
            LEFT JOIN default_episodes e
              ON e.loan_id = m.loan_id AND e.version = 'adjusted'
             AND e.acquisition_quarter = '{q}'
             AND m.reporting_period >= e.default_month
             AND (m.reporting_period < e.end_month OR (e.end_reason <> 'cured' AND m.reporting_period <= e.end_month))
            WHERE m.acquisition_quarter = '{q}'
        ),
        windowed AS (
            SELECT month, era, balance, state,
                   LEAD(state) OVER w AS next_state,
                   LEAD(month) OVER w AS next_month
            FROM states
            WINDOW w AS (PARTITION BY loan_id ORDER BY month)
        ),
        tagged AS (
            SELECT month, era, balance, state, next_state,
                   COALESCE(next_month = month + INTERVAL 1 MONTH
                            AND state <> 'unknown' AND next_state <> 'unknown', FALSE) AS is_pair,
                   COALESCE(month <= DATE '{cut}'
                            AND state NOT IN ('unknown', 'paid off', 'credit exit', 'other exit'), FALSE) AS is_open
            FROM windowed
        )
        SELECT GROUPING(is_open) AS is_pair_row, era, state AS from_state, next_state AS to_state, month,
               COUNT(*)::BIGINT AS loans, SUM(balance) AS balance
        FROM tagged
        WHERE is_pair OR is_open
        GROUP BY GROUPING SETS ((is_pair, era, state, next_state), (is_open, month, state))
        HAVING (GROUPING(is_open) = 1 AND is_pair) OR (GROUPING(is_pair) = 1 AND is_open)
    """


def quarter_thirty_day_sql(quarter: str, cut: date) -> str:
    # Compute IFRS 9 30-day backstop group counts and 12-month / lifetime default counts for one quarter
    # Group each loan's first 1-behind, 2-behind, or never-behind start date against adjusted default episodes
    q = quarter.replace("'", "''")
    return f"""
        WITH firsts AS (
            SELECT loan_id, MIN(reporting_period) AS first_month,
                   MIN(reporting_period) FILTER (WHERE months_behind >= 1 AND NOT months_behind_unknown) AS first_1,
                   MIN(reporting_period) FILTER (WHERE months_behind >= 2 AND NOT months_behind_unknown) AS first_2
            FROM loan_months_clean
            WHERE acquisition_quarter = '{q}'
            GROUP BY 1
        ),
        groups AS (
            SELECT loan_id, 'first 1 month behind' AS grp, first_1 AS start FROM firsts WHERE first_1 IS NOT NULL
            UNION ALL SELECT loan_id, 'first 2 months behind', first_2 FROM firsts WHERE first_2 IS NOT NULL
            UNION ALL SELECT loan_id, 'never behind', first_month FROM firsts WHERE first_1 IS NULL
        ),
        outcome AS (
            SELECT g.grp, g.loan_id, g.start,
                   MIN(e.default_month) FILTER (WHERE e.default_month >= g.start) AS next_default
            FROM groups g
            LEFT JOIN default_episodes e
              ON e.loan_id = g.loan_id AND e.version = 'adjusted' AND e.acquisition_quarter = '{q}'
            GROUP BY ALL
        )
        SELECT grp AS loan_group,
               COUNT(*)::BIGINT AS loans,
               COUNT(*) FILTER (WHERE start <= DATE '{cut}' - INTERVAL 12 MONTH)::BIGINT AS loans_with_12_months,
               COUNT(*) FILTER (WHERE start <= DATE '{cut}' - INTERVAL 12 MONTH
                                AND next_default <= start + INTERVAL 12 MONTH)::BIGINT AS defaults_12m,
               COUNT(next_default)::BIGINT AS defaults_life
        FROM outcome
        GROUP BY 1
    """


def stage_quarters(con, config: dict, credit_codes: list[str], quarters: list[str], cut: date) -> None:
    # Stage aggregated transition counts, open-book counts, and 30-day counts one quarter at a time
    # Run in autocommit mode so DuckDB frees each quarter's window buffers immediately without growing memory
    cleanup_staging(con)
    con.execute(
        "CREATE TEMP TABLE stage_pair_counts "
        "(era VARCHAR, from_state VARCHAR, to_state VARCHAR, loans BIGINT, balance DOUBLE)"
    )
    con.execute(
        "CREATE TEMP TABLE stage_open_counts (month DATE, state VARCHAR, loans BIGINT)"
    )
    con.execute(
        "CREATE TEMP TABLE stage_thirty_day_counts "
        "(loan_group VARCHAR, loans BIGINT, loans_with_12_months BIGINT, defaults_12m BIGINT, defaults_life BIGINT)"
    )
    for quarter in quarters:
        rows = con.execute(quarter_pairs_and_open_sql(config, credit_codes, quarter, cut)).fetchall()
        pair_rows = [(r[1], r[2], r[3], r[5], r[6]) for r in rows if r[0] == 1]
        open_rows = [(r[4], r[2], r[5]) for r in rows if r[0] == 0]
        if pair_rows:
            pair_df = pd.DataFrame.from_records(
                pair_rows, columns=["era", "from_state", "to_state", "loans", "balance"]
            )
            con.execute("INSERT INTO stage_pair_counts SELECT * FROM pair_df")
        if open_rows:
            open_df = pd.DataFrame.from_records(open_rows, columns=["month", "state", "loans"])
            con.execute("INSERT INTO stage_open_counts SELECT * FROM open_df")
        con.execute(f"INSERT INTO stage_thirty_day_counts {quarter_thirty_day_sql(quarter, cut)}")


def build_roll_rates(con) -> None:
    # Build roll_rates by era and overall from the staged per-quarter pair counts
    # Aggregate counts and balances via GROUPING SETS and divide by from-state totals
    con.execute(
        """
        CREATE OR REPLACE TABLE roll_rates AS
        -- Pairs with an unknown-arrears month on either side are left out (exit months always get an exit state)
        WITH counts AS (
            SELECT COALESCE(era, 'all') AS era, from_state, to_state,
                   SUM(loans)::BIGINT AS loans, SUM(balance) AS balance
            FROM stage_pair_counts
            GROUP BY GROUPING SETS ((era, from_state, to_state), (from_state, to_state))
        )
        SELECT era, from_state, to_state, loans, balance,
               loans / SUM(loans) OVER (PARTITION BY era, from_state) AS rate_count,
               balance / NULLIF(SUM(balance) OVER (PARTITION BY era, from_state), 0) AS rate_balance
        FROM counts
        ORDER BY era, from_state, to_state
        """
    )


def transition_matrix(con) -> np.ndarray:
    # Build the overall count-based monthly transition matrix in numpy
    # Fill observed transient transitions, make absorbing exits self-loop, and keep unseen transient states
    p = np.zeros((len(STATES), len(STATES)))
    for f, t, r in con.execute("SELECT from_state, to_state, rate_count FROM roll_rates WHERE era = 'all'").fetchall():
        p[STATES.index(f), STATES.index(t)] = r
    for s in ABSORBING:
        p[STATES.index(s)] = 0
        p[STATES.index(s), STATES.index(s)] = 1
    for i in range(len(TRANSIENT)):
        if p[i].sum() == 0:  # a state never seen keeps its loans, so rows still sum to 1
            p[i, i] = 1
    return p


def build_projection_and_absorption(con, p: np.ndarray, cut: date) -> None:
    # Project the cut-month open book forward via P^k and compute fundamental-matrix absorption metrics
    # Read open-book state counts from stage_open_counts and invert (I - Q) over performing states
    start_month = con.execute("SELECT MAX(month) FROM stage_open_counts WHERE month <= ?", [cut]).fetchone()[0]
    if start_month is None:
        raise RuntimeError(f"No open loans with known state at or before {cut}: cannot build roll_projection")
    start = dict(con.execute(
        "SELECT state, SUM(loans)::BIGINT FROM stage_open_counts WHERE month = ? GROUP BY 1", [start_month]
    ).fetchall())
    mix = np.array([start.get(s, 0) for s in STATES], dtype=float)
    mix = mix / mix.sum()
    rows = [("start", 0, s, float(mix[i])) for i, s in enumerate(STATES)]
    for k in HORIZONS:
        projected = mix @ np.linalg.matrix_power(p, k)
        rows += [(f"after {k} months", k, s, float(projected[i])) for i, s in enumerate(STATES)]
    frame = pd.DataFrame(rows, columns=["horizon", "months", "state", "share"])
    con.execute("CREATE OR REPLACE TABLE roll_projection AS SELECT *, ? AS start_month, "
                "'if monthly rates stay the same' AS note FROM frame", [start_month])

    idx = [STATES.index(s) for s in PERFORMING]
    ends = [STATES.index(s) for s in ["in default"] + ABSORBING]
    q = p[np.ix_(idx, idx)]
    n = np.linalg.inv(np.eye(len(idx)) - q)
    absorbed = n @ p[np.ix_(idx, ends)]
    out = []
    for i, s in enumerate(PERFORMING):
        row = {"from_state": s, "expected_months_until_default_or_exit": float(n[i].sum())}
        row.update({f"probability_{STATES[e].replace(' ', '_')}": float(absorbed[i, j]) for j, e in enumerate(ends)})
        out.append(row)
    frame = pd.DataFrame(out)
    con.execute("CREATE OR REPLACE TABLE roll_absorption AS SELECT * FROM frame")


def build_thirty_day_evidence(con) -> None:
    # Build thirty_day_evidence by summing the staged per-quarter numerator and denominator counts
    # Divide total defaults by total loans or total 12-month-eligible loans once across all quarters
    con.execute(
        """
        CREATE OR REPLACE TABLE thirty_day_evidence AS
        SELECT loan_group,
               SUM(loans)::BIGINT AS loans,
               SUM(loans_with_12_months)::BIGINT AS loans_with_12_months,
               SUM(defaults_12m) / NULLIF(SUM(loans_with_12_months), 0) AS default_within_12_months,
               SUM(defaults_life) / SUM(loans) AS default_over_life_so_far
        FROM stage_thirty_day_counts
        GROUP BY 1
        ORDER BY 1
        """
    )


def run_checks(con, p: np.ndarray, checks: Checks, quarters: list[str]) -> None:
    # Validate roll rates sum to 1, transitions match consecutive known pairs, exits absorb, and projections sum to 1
    # Recompute consecutive pairs directly from loan_months_clean and default_episodes one quarter at a time
    worst = con.execute(
        "SELECT MAX(ABS(s - 1)) FROM (SELECT SUM(rate_count) AS s FROM roll_rates GROUP BY era, from_state "
        "UNION ALL SELECT SUM(rate_balance) FROM roll_rates GROUP BY era, from_state HAVING SUM(balance) > 0)"
    ).fetchone()[0]
    checks.add("rates_sum_to_one", worst <= 1e-9, f"largest_difference={worst:.1e}")

    # Recompute total rows, unknown months, and consecutive pairs per quarter without staging
    # Equal row counts with loan_months_clean prove the episode join neither dropped nor duplicated rows
    counted = con.execute("SELECT SUM(loans) FROM roll_rates WHERE era = 'all'").fetchone()[0]
    clean_rows = con.execute("SELECT COUNT(*) FROM loan_months_clean").fetchone()[0]
    state_rows = 0
    unknown = 0
    direct = 0
    unknown_pairs = 0
    for quarter in quarters:
        q = quarter.replace("'", "''")
        s_q, u_q, d_q, up_q = con.execute(
            f"""
            WITH states AS (
                SELECT m.loan_id, m.reporting_period AS month,
                       CASE
                           WHEN m.is_exit_month THEN FALSE
                           WHEN e.loan_id IS NOT NULL THEN FALSE
                           ELSE COALESCE(m.months_behind_unknown, FALSE) OR m.months_behind IS NULL
                       END AS is_unknown
                FROM loan_months_clean m
                LEFT JOIN default_episodes e
                  ON e.loan_id = m.loan_id AND e.version = 'adjusted'
                 AND e.acquisition_quarter = '{q}'
                 AND m.reporting_period >= e.default_month
                 AND (m.reporting_period < e.end_month
                      OR (e.end_reason <> 'cured' AND m.reporting_period <= e.end_month))
                WHERE m.acquisition_quarter = '{q}'
            )
            SELECT COUNT(*),
                   COUNT(*) FILTER (WHERE is_unknown),
                   COUNT(*) FILTER (WHERE nm = month + INTERVAL 1 MONTH),
                   COUNT(*) FILTER (WHERE nm = month + INTERVAL 1 MONTH AND (is_unknown OR nu))
            FROM (SELECT is_unknown, LEAD(is_unknown) OVER w AS nu, month, LEAD(month) OVER w AS nm
                  FROM states WINDOW w AS (PARTITION BY loan_id ORDER BY month))
            """
        ).fetchone()
        state_rows += s_q
        unknown += u_q
        direct += d_q
        unknown_pairs += up_q
    checks.add("transitions_equal_known_pairs", counted == direct - unknown_pairs and state_rows == clean_rows,
               f"transitions={counted:,}, consecutive_pairs={direct:,}, pairs_with_unknown_month={unknown_pairs:,}, "
               f"unknown_months_left_out={unknown:,}, state_rows={state_rows:,}, clean_rows={clean_rows:,}")

    absorbing_ok = all(p[STATES.index(s), STATES.index(s)] == 1 for s in ABSORBING)
    leaves_exit = con.execute(
        "SELECT COUNT(*) FROM roll_rates WHERE from_state IN ('paid off', 'credit exit', 'other exit')"
    ).fetchone()[0]
    checks.add("exits_absorb", absorbing_ok and leaves_exit == 0,
               f"exit_states_map_to_themselves={absorbing_ok}, observed_moves_out_of_exit={leaves_exit}")

    worst_proj = con.execute(
        "SELECT MAX(ABS(s - 1)) FROM (SELECT SUM(share) AS s FROM roll_projection GROUP BY horizon)"
    ).fetchone()[0]
    checks.add("projected_shares_sum_to_one", worst_proj <= 1e-9, f"largest_difference={worst_proj:.1e}")


def write_outputs(con, output_dir: Path, sample: bool) -> list[Path]:
    # Export the four committed tables as CSVs and draw the monthly roll-rate chart by era
    # Copy each table directly from DuckDB and plot four key state transitions across sorted eras
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in ("roll_rates", "roll_projection", "roll_absorption", "thirty_day_evidence"):
        path = output_dir / f"{table}.csv"
        con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
        paths.append(path)
    moves = [("current", "1 behind"), ("1 behind", "2 behind"), ("2 behind", "in default"), ("in default", "current")]
    eras = [n for n, _ in sorted(((n, b) for n, b in settings()["eras"].items() if n != "reference_era"),
                                 key=lambda e: e[1][0])]
    rates = {(e, f, t): r for e, f, t, r in con.execute(
        "SELECT era, from_state, to_state, rate_count FROM roll_rates").fetchall()}
    fig, axes = plt.subplots(1, len(moves), figsize=(16, 4.5))
    for ax, (f, t) in zip(axes, moves):
        vals = [100 * rates.get((e, f, t), 0) for e in eras]
        ax.bar(range(len(eras)), vals, color="#2b6cb0" if t != "current" else "#68a063")
        ax.set_xticks(range(len(eras)), eras, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{f} -> {t}", fontsize=10)
        ax.set_ylabel("% of loans per month")
        ax.spines[["top", "right"]].set_visible(False)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    fastest = max(eras, key=lambda e: rates.get((e, "2 behind", "in default"), 0))
    fig.suptitle(f"Two-months-behind loans roll into default fastest in the {fastest} era "
                 f"({100 * rates.get((fastest, '2 behind', 'in default'), 0):.1f}% a month)\n"
                 f"Share of loans moving state in one month ({'sample' if sample else 'full'} database)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    chart = output_dir / "roll_rates_by_era.png"
    fig.savefig(chart, dpi=150)
    plt.close(fig)
    return paths + [chart]


def main() -> None:
    # Stage per-quarter counts in autocommit mode, then build, check, and commit inside one transaction
    # Roll back on check failure and drop temporary staging tables on exit either way
    args = parse_args()
    checks = Checks()
    config = settings()
    cut = date.fromisoformat(config["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        quarters = load_quarters(con)
        stage_quarters(con, config, config["default_definition"]["credit_exit_codes"], quarters, cut)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_roll_rates(con)
            p = transition_matrix(con)
            build_projection_and_absorption(con, p, cut)
            build_thirty_day_evidence(con)
            key = dict(((f, t), r) for f, t, r in con.execute(
                "SELECT from_state, to_state, rate_count FROM roll_rates WHERE era = 'all'").fetchall())
            print(f"Database: {'sample' if args.sample else 'full'}")
            print("Control totals: current->1 behind={:.2%}, 1->2 behind={:.2%}, 2 behind->default={:.2%}, "
                  "default->current={:.2%}".format(key.get(("current", "1 behind"), 0),
                                                   key.get(("1 behind", "2 behind"), 0),
                                                   key.get(("2 behind", "in default"), 0),
                                                   key.get(("in default", "current"), 0)))
            for row in con.execute("SELECT * FROM thirty_day_evidence").fetchall():
                print(f"  30-day evidence {row[0]}: loans={row[1]:,}, default within 12m="
                      f"{(row[3] or 0):.1%}, over life so far={row[4]:.1%}")
            run_checks(con, p, checks, quarters)
            checks.finish()
            record_run(con, "1.16", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        cleanup_staging(con)
        for path in write_outputs(con, output_dir, args.sample):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        try:
            cleanup_staging(con)
        finally:
            con.close()


if __name__ == "__main__":
    main()
