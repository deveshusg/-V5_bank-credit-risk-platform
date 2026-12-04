import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date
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
import pandas as pd

from residential_mortgages.shared import Checks, connect, record_run, settings

VERSIONS = ("reported", "adjusted")
FORBEARANCE = "forbearance"  # label of borrower_assistance_plan 'F' in loan_months_clean
PAID_OFF = "01"
MIN_BALANCE_SHARE = 0.99
STREAM_BATCH_SIZE = 50_000
EPISODE_COLUMNS = [
    "loan_id", "acquisition_quarter", "version", "episode_number", "default_month", "trigger",
    "months_behind_at_default", "balance_at_default", "restructured_in_episode", "cure_month",
    "end_month", "end_reason", "months_in_default",
]


@dataclass
class Rules:
    # Store the default definition parameters loaded from settings.toml
    # Hold integer month counts, credit exit codes, COVID relief bounds, and data cut date
    trigger_months: int
    cure_arrears: int
    cure_restructured: int
    credit_exit_codes: tuple
    covid_start: date
    covid_end: date
    cut: date


def parse_args() -> argparse.Namespace:
    # Choose whether to run against the sample or full database
    # Parse the --sample flag from the command line
    parser = argparse.ArgumentParser(description="Step 1.15 default episodes")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def load_rules(config: dict) -> Rules:
    # Read the default definition and cut date from configuration
    # Convert YYYY-MM strings into first-of-month dates for exact comparisons
    d = config["default_definition"]
    month = lambda s: date.fromisoformat(s + "-01")
    return Rules(
        int(d["arrears_trigger_months"]), int(d["cure_clean_months_arrears"]),
        int(d["cure_clean_months_restructured"]), tuple(d["credit_exit_codes"]),
        month(d["covid_relief_start"]), month(d["covid_relief_end"]), month(config["data"]["data_cut_month"]),
    )


def months_between(start: date, end: date) -> int:
    # Count whole calendar months elapsed between two first-of-month dates
    # Multiply the year difference by twelve and add the month difference
    return (end.year - start.year) * 12 + end.month - start.month


def episodes_for_loan(months: list[tuple], version: str, rules: Rules) -> list[tuple]:
    # Walk one loan's ordered compact monthly tuples and return its default episodes for one version
    # Trigger on arrears, modification turning on, or credit exit; close on exit, cure, or end of history
    episodes: list[tuple] = []
    in_episode = False
    ep_num = 0
    default_month = None
    trigger = ""
    behind_at_default = None
    bal_at_default = None
    restructured = False
    clean = 0
    was_modified = None  # last non-blank modification value; with none yet there is nothing to turn from
    last_positive = None

    adjusted = version == "adjusted"
    trigger_months = rules.trigger_months
    cure_arrears = rules.cure_arrears
    cure_restructured = rules.cure_restructured
    credit_codes = rules.credit_exit_codes
    covid_start = rules.covid_start
    covid_end = rules.covid_end

    for m in months:
        _, period, behind, unknown, modified, plan, exit_code, is_exit, upb, _ = m
        turned_modified = bool(modified) and was_modified is False
        if modified is not None:
            was_modified = bool(modified)
        # Adjusted version: a forbearance month inside the COVID relief window does not count toward arrears
        suspended = adjusted and plan == FORBEARANCE and covid_start <= period <= covid_end
        arrears = not unknown and behind is not None and behind >= trigger_months and not suspended
        credit_exit = bool(is_exit) and exit_code in credit_codes

        if not in_episode:
            if arrears or turned_modified or credit_exit:
                ep_num = len(episodes) + 1
                default_month = period
                trigger = "arrears" if arrears else "restructuring" if turned_modified else "credit_exit"
                behind_at_default = behind
                bal_at_default = upb if upb > 0 else last_positive
                restructured = turned_modified
                clean = 0
                if is_exit:
                    reason = "credit_exit" if credit_exit else "other_exit"
                    episodes.append((
                        ep_num, default_month, trigger, behind_at_default, bal_at_default,
                        restructured, None, period, reason, 1,
                    ))
                else:
                    in_episode = True
        else:
            restructured |= turned_modified
            if is_exit:
                reason = "credit_exit" if credit_exit else "other_exit"
                episodes.append((
                    ep_num, default_month, trigger, behind_at_default, bal_at_default,
                    restructured, None, period, reason, months_between(default_month, period) + 1,
                ))
                in_episode = False
            elif unknown or (suspended and (behind or 0) > 0):
                pass  # unknown or suspended month: the clean-month counter pauses
            elif behind == 0 and not turned_modified:
                clean += 1
                need = cure_restructured if restructured else cure_arrears
                if clean >= need:
                    episodes.append((
                        ep_num, default_month, trigger, behind_at_default, bal_at_default,
                        restructured, period, period, "cured", months_between(default_month, period) + 1,
                    ))
                    in_episode = False
            else:
                clean = 0  # behind again or a new restructuring: probation starts over

        if upb > 0:
            last_positive = upb

    if in_episode:
        last = months[-1][1]
        reason = "still_in_default" if last >= rules.cut else "stopped_reporting"
        episodes.append((
            ep_num, default_month, trigger, behind_at_default, bal_at_default,
            restructured, None, last, reason, months_between(default_month, last) + 1,
        ))
    return episodes


def known_answer_tests(rules: Rules, checks: Checks) -> None:
    # Run the state machine on thirteen hand-made loans with expected episode outputs
    # Construct compact tuples matching the database row layout and verify every case via Checks
    def loan(start: str, behind: list, **changes) -> list[tuple]:
        y, mo = map(int, start.split("-"))
        out = []
        for i, b in enumerate(behind):
            period = date(y + (mo - 1 + i) // 12, (mo - 1 + i) % 12 + 1, 1)
            row = [
                None,
                period,
                None if b == "?" else b,
                b == "?",
                changes.get("modified", {}).get(i, False),
                changes.get("plan", {}).get(i, "none"),
                changes.get("exit_code", {}).get(i, None),
                changes.get("is_exit", {}).get(i, False),
                changes.get("upb", {}).get(i, 100_000.0),
                changes.get("deferral", {}).get(i, "none"),
            ]
            out.append(tuple(row))
        return out

    def summary(eps: list[tuple]) -> list[tuple]:
        return [(e[0], e[2], e[1].isoformat()[:7], e[8], e[7].isoformat()[:7]) for e in eps]

    rows_mod = lambda start, n: {i: True for i in range(start, n)}
    cases = [
        ("1 arrears then 3 clean months", loan("2010-01", [1, 2, 3, 0, 0, 0, 0]), "reported",
         [(1, "arrears", "2010-03", "cured", "2010-06")]),
        ("2 behind again in probation resets the counter", loan("2010-01", [1, 2, 3, 0, 1, 0, 0, 0]), "reported",
         [(1, "arrears", "2010-03", "cured", "2010-08")]),
        ("3 modification while 2 behind needs 12 clean months",
         loan("2010-01", [1, 2] + [0] * 13, modified=rows_mod(2, 15)), "reported",
         [(1, "restructuring", "2010-03", "cured", "2011-03")]),
        ("4 modification while current", loan("2010-01", [0, 0] + [0] * 13, modified=rows_mod(2, 15)), "reported",
         [(1, "restructuring", "2010-03", "cured", "2011-03")]),
        ("5 in default then exit 09", loan("2010-01", [3, 4, 5, 6], exit_code={3: "09"}, is_exit={3: True}),
         "reported", [(1, "arrears", "2010-01", "credit_exit", "2010-04")]),
        ("6 performing then short sale 03", loan("2010-01", [0, 0, 0], exit_code={2: "03"}, is_exit={2: True}),
         "reported", [(1, "credit_exit", "2010-03", "credit_exit", "2010-03")]),
        ("7 unknown months pause the counter", loan("2010-01", [3, 0, "?", "?", 0, 0]), "reported",
         [(1, "arrears", "2010-01", "cured", "2010-06")]),
        ("8a COVID forbearance, reported version",
         loan("2020-05", [1, 2, 3, 4, 5, 6, 7, 7, 0, 0, 0], plan={i: FORBEARANCE for i in range(8)}), "reported",
         [(1, "arrears", "2020-07", "cured", "2021-03")]),
        ("8b COVID forbearance, adjusted version: no default",
         loan("2020-05", [1, 2, 3, 4, 5, 6, 7, 7, 0, 0, 0], plan={i: FORBEARANCE for i in range(8)}), "adjusted",
         []),
        ("9 modification flag turning off has no effect",
         loan("2010-01", [3, 0, 0, 0, 0], modified={0: True, 1: False, 2: False, 3: False, 4: False}), "reported",
         [(1, "arrears", "2010-01", "cured", "2010-04")]),
        ("10 cure then 3 behind again: second episode", loan("2010-01", [3, 0, 0, 0, 1, 2, 3, 3]), "reported",
         [(1, "arrears", "2010-01", "cured", "2010-04"), (2, "arrears", "2010-07", "still_in_default", "2010-08")]),
        ("11a 2 behind, then 3+ only inside a COVID forbearance plan, still 8 behind after it ends: reported",
         loan("2020-01", [0, 1, 2, 3, 4, 5, 6, 7, 8, 8], plan={i: FORBEARANCE for i in range(3, 9)}), "reported",
         [(1, "arrears", "2020-04", "still_in_default", "2020-10")]),
        ("11b same loan, adjusted: no default during the plan; default the first month after it ends",
         loan("2020-01", [0, 1, 2, 3, 4, 5, 6, 7, 8, 8], plan={i: FORBEARANCE for i in range(3, 9)}), "adjusted",
         [(1, "arrears", "2020-10", "still_in_default", "2020-10")]),
    ]
    for name, months, version, expected in cases:
        cut = months[-1][1]  # each test loan is open up to the cut unless it cured or exited
        case_rules = Rules(
            rules.trigger_months, rules.cure_arrears, rules.cure_restructured, rules.credit_exit_codes,
            rules.covid_start, rules.covid_end, cut,
        )
        got = summary(episodes_for_loan(months, version, case_rules))
        checks.add(f"known_answer_{name.split()[0]}", got == expected,
                   f"{name}: got {got}" + ("" if got == expected else f", expected {expected}"))


def cure_outcomes(months: list[tuple], rules: Rules) -> list[tuple[int, str]]:
    # Measure 12-month point-in-time cure outcomes from first reaching k = 1..6 months behind
    # Locate all first-hit indices in one pass over the loan's rows and evaluate each 12-month window
    first_idx: list[int] = []
    next_k = 1
    for i, m in enumerate(months):
        if not m[3] and m[2] is not None and m[2] >= next_k:
            limit = min(m[2], 6)
            while next_k <= limit:
                first_idx.append(i)
                next_k += 1
            if next_k > 6:
                break

    results: list[tuple[int, str]] = []
    n_months = len(months)
    credit_codes = rules.credit_exit_codes
    cut = rules.cut
    for k_idx, start in enumerate(first_idx):
        start_row = months[start]
        start_period = start_row[1]
        end = date(start_period.year + 1, start_period.month, 1)
        outcome = None
        helped = False
        was_mod = bool(start_row[4])
        for idx in range(start + 1, n_months):
            _, period, behind, unknown, modified, _, exit_code, is_exit, _, deferral = months[idx]
            if period > end:
                break
            helped |= (bool(modified) and not was_mod) or deferral != "none"
            if modified is not None:
                was_mod = bool(modified)
            if is_exit:
                outcome = ("paid_off" if exit_code == PAID_OFF
                           else "credit_exit" if exit_code in credit_codes else "other_exit")
                break
            if not unknown and behind == 0:
                outcome = "current_after_modification_or_deferral" if helped else "current_on_own"
                break
        if outcome is None:
            outcome = "still_behind" if end <= cut else "window_not_complete"
        results.append((k_idx + 1, outcome))
    return results


def flush_episodes(con, episode_rows: list[tuple]) -> None:
    # Insert a buffered batch of episode tuples into the staged episodes table
    # Convert tuples via from_records to preserve explicit SQL column types without per-row dicts
    if not episode_rows:
        return
    frame = pd.DataFrame.from_records(episode_rows, columns=EPISODE_COLUMNS)
    con.execute("INSERT INTO stage_default_episodes SELECT * FROM frame")
    episode_rows.clear()


def cleanup_staging(con) -> None:
    # Drop the on-disk staging table if left behind by a completed or failed run
    # Execute in autocommit mode so cleanup succeeds after commit, rollback, or staging errors
    con.execute("DROP TABLE IF EXISTS stage_default_episodes")


def stage_quarters(con, rules: Rules, quarters: list[str]) -> Counter:
    # Stream one acquisition quarter at a time in autocommit mode to stage episodes and count cure outcomes
    # Read qualifying loans (trigger or 1+ behind) once per quarter as compact tuples and free before the next
    con.execute("DROP TABLE IF EXISTS stage_default_episodes")
    con.execute(
        """
        CREATE TABLE stage_default_episodes (
            loan_id VARCHAR, acquisition_quarter VARCHAR, version VARCHAR, episode_number INTEGER,
            default_month DATE, trigger VARCHAR, months_behind_at_default INTEGER, balance_at_default DOUBLE,
            restructured_in_episode BOOLEAN, cure_month DATE, end_month DATE, end_reason VARCHAR,
            months_in_default INTEGER
        )
        """
    )
    codes = ", ".join(f"'{c}'" for c in rules.credit_exit_codes)
    credit_codes = set(rules.credit_exit_codes)
    trigger_months = rules.trigger_months
    cure_counts: Counter = Counter()

    def process_loan(
        loan_id: str,
        quarter: str,
        loan_rows: list[tuple],
        has_trigger: bool,
        has_one_plus: bool,
        episode_rows: list[tuple],
    ) -> None:
        # Evaluate episode state machines and cure outcomes for one finished loan buffer
        # Append episode tuples for triggered loans and tally cure outcomes for 1+-behind loans
        if has_trigger:
            for version in VERSIONS:
                for ep in episodes_for_loan(loan_rows, version, rules):
                    episode_rows.append((loan_id, quarter, version, *ep))
        if has_one_plus:
            for pair in cure_outcomes(loan_rows, rules):
                cure_counts[pair] += 1

    for quarter in quarters:
        q = quarter.replace("'", "''")
        cur = con.execute(
            f"""
            SELECT loan_id, reporting_period, months_behind, months_behind_unknown, modified, forbearance_plan,
                   exit_code, is_exit_month, COALESCE(current_upb, 0)::DOUBLE, payment_deferral
            FROM loan_months_clean
            WHERE acquisition_quarter = '{q}' AND loan_id IN (
                SELECT loan_id FROM loan_months_clean
                WHERE acquisition_quarter = '{q}'
                GROUP BY 1
                HAVING MAX(months_behind) >= 1
                    OR MAX(CASE WHEN NOT months_behind_unknown THEN months_behind END) >= {trigger_months}
                    OR BOOL_OR(modified)
                    OR BOOL_OR(is_exit_month AND exit_code IN ({codes}))
            )
            ORDER BY loan_id, reporting_period
            """
        )
        episode_rows: list[tuple] = []
        loan_rows: list[tuple] = []
        current_loan_id = None
        has_trigger = False
        has_one_plus = False

        while True:
            batch = cur.fetchmany(STREAM_BATCH_SIZE)
            if not batch:
                break
            for r in batch:
                loan_id = r[0]
                if loan_id != current_loan_id:
                    if loan_rows:
                        process_loan(current_loan_id, quarter, loan_rows, has_trigger, has_one_plus, episode_rows)
                        loan_rows.clear()
                        if len(episode_rows) >= STREAM_BATCH_SIZE:
                            flush_episodes(con, episode_rows)
                    current_loan_id = loan_id
                    has_trigger = False
                    has_one_plus = False
                loan_rows.append(r)
                behind = r[2]
                if not r[3] and behind is not None:
                    if behind >= 1:
                        has_one_plus = True
                    if behind >= trigger_months:
                        has_trigger = True
                if r[4] or (r[7] and r[6] in credit_codes):
                    has_trigger = True
            del batch

        if loan_rows:
            process_loan(current_loan_id, quarter, loan_rows, has_trigger, has_one_plus, episode_rows)
            loan_rows.clear()
        flush_episodes(con, episode_rows)
        del cur

    return cure_counts


def build_final_tables(con, cure_counts: Counter) -> None:
    # Promote staged default episodes and materialise cure rates inside the active transaction
    # Rename stage_default_episodes without copying and compute cure shares from aggregated counts
    con.execute("DROP TABLE IF EXISTS default_episodes")
    con.execute("ALTER TABLE stage_default_episodes RENAME TO default_episodes")
    if cure_counts:
        cure_frame = pd.DataFrame(
            [(k, outcome, count) for (k, outcome), count in cure_counts.items()],
            columns=["months_behind_reached", "outcome", "loans"],
        )
        con.execute(
            """
            CREATE OR REPLACE TABLE cure_rates_by_arrears AS
            SELECT CAST(months_behind_reached AS INTEGER) AS months_behind_reached,
                   CAST(outcome AS VARCHAR) AS outcome,
                   CAST(loans AS BIGINT) AS loans,
                   CAST(loans AS BIGINT) / SUM(CAST(loans AS BIGINT)) OVER (
                       PARTITION BY CAST(months_behind_reached AS INTEGER)
                   ) AS share
            FROM cure_frame
            ORDER BY 1, 2
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TABLE cure_rates_by_arrears (
                months_behind_reached INTEGER, outcome VARCHAR, loans BIGINT, share DOUBLE
            )
            """
        )


def run_checks(con, rules: Rules, checks: Checks, quarters: list[str]) -> None:
    # Validate episode ordering, balances, version monotonicity, and SQL recompute of first defaults
    # Run the SQL recompute one acquisition quarter at a time to bound window memory on full data
    bad_order, overlaps = con.execute(
        """
        SELECT COUNT(*) FILTER (WHERE default_month > end_month),
               COUNT(*) FILTER (WHERE default_month <= prev_end)
        FROM (SELECT loan_id, version, episode_number, default_month, end_month,
                     LAG(end_month) OVER (PARTITION BY loan_id, version ORDER BY episode_number) AS prev_end
              FROM default_episodes)
        """
    ).fetchone()
    checks.add("episodes_in_order_no_overlap", bad_order == 0 and overlaps == 0,
               f"default_after_end={bad_order}, overlapping={overlaps}")

    total, with_balance = con.execute(
        "SELECT COUNT(*), COUNT(*) FILTER (WHERE balance_at_default > 0) FROM default_episodes"
    ).fetchone()
    share = with_balance / total if total else 1.0
    if share >= MIN_BALANCE_SHARE:
        checks.add("balance_at_default_present", True, f"{with_balance:,} of {total:,} episodes ({share:.2%})")
    else:
        checks.warn("balance_at_default_present", f"only {with_balance:,} of {total:,} episodes ({share:.2%})")

    by_version = dict(con.execute("SELECT version, COUNT(*) FROM default_episodes GROUP BY 1").fetchall())
    checks.add("adjusted_not_above_reported", by_version.get("adjusted", 0) <= by_version.get("reported", 0),
               f"reported={by_version.get('reported', 0):,}, adjusted={by_version.get('adjusted', 0):,}")

    # Recompute first default month per loan over every loan-month in each quarter and sum mismatches
    codes = ", ".join(f"'{c}'" for c in rules.credit_exit_codes)
    stored_ep1 = dict(
        con.execute("SELECT version, COUNT(*) FROM default_episodes WHERE episode_number = 1 GROUP BY 1").fetchall()
    )
    recomp_total = {"reported": 0, "adjusted": 0}
    matched_total = {"reported": 0, "adjusted": 0}
    for quarter in quarters:
        q = quarter.replace("'", "''")
        r_tot, r_match, a_tot, a_match = con.execute(
            f"""
            WITH tagged AS (
                SELECT loan_id, reporting_period, months_behind, months_behind_unknown, is_exit_month, exit_code,
                       forbearance_plan,
                       COALESCE(modified AND NOT LAST_VALUE(modified IGNORE NULLS) OVER (
                           PARTITION BY loan_id ORDER BY reporting_period
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), FALSE) AS turned_modified
                FROM loan_months_clean
                WHERE acquisition_quarter = '{q}'
            ),
            recomp AS (
                SELECT loan_id,
                       MIN(reporting_period) FILTER (
                           WHERE (NOT months_behind_unknown AND months_behind >= {rules.trigger_months})
                              OR turned_modified OR (is_exit_month AND exit_code IN ({codes}))
                       ) AS rep_first,
                       MIN(reporting_period) FILTER (
                           WHERE (NOT months_behind_unknown AND months_behind >= {rules.trigger_months}
                                  AND NOT (forbearance_plan = '{FORBEARANCE}'
                                           AND reporting_period BETWEEN DATE '{rules.covid_start}'
                                           AND DATE '{rules.covid_end}'))
                              OR turned_modified OR (is_exit_month AND exit_code IN ({codes}))
                       ) AS adj_first
                FROM tagged
                GROUP BY 1
                HAVING rep_first IS NOT NULL OR adj_first IS NOT NULL
            ),
            stored AS (
                SELECT loan_id,
                       MAX(default_month) FILTER (WHERE version = 'reported') AS rep_stored,
                       MAX(default_month) FILTER (WHERE version = 'adjusted') AS adj_stored
                FROM default_episodes
                WHERE acquisition_quarter = '{q}' AND episode_number = 1
                GROUP BY 1
            )
            SELECT
                COUNT(*) FILTER (WHERE r.rep_first IS NOT NULL),
                COUNT(*) FILTER (WHERE r.rep_first IS NOT NULL AND r.rep_first = s.rep_stored),
                COUNT(*) FILTER (WHERE r.adj_first IS NOT NULL),
                COUNT(*) FILTER (WHERE r.adj_first IS NOT NULL AND r.adj_first = s.adj_stored)
            FROM recomp r
            LEFT JOIN stored s USING (loan_id)
            """
        ).fetchone()
        recomp_total["reported"] += r_tot
        matched_total["reported"] += r_match
        recomp_total["adjusted"] += a_tot
        matched_total["adjusted"] += a_match

    for version in VERSIONS:
        missing = recomp_total[version] - matched_total[version]
        extra = stored_ep1.get(version, 0) - matched_total[version]
        checks.add(
            f"first_default_month_matches_sql_{version}",
            missing == 0 and extra == 0,
            f"rows differing from recompute: missing={missing:,}, extra={extra:,}",
        )

    for version in VERSIONS:
        rows = con.execute(
            "SELECT YEAR(default_month), trigger, COUNT(*) FROM default_episodes WHERE version = ? "
            "GROUP BY ALL ORDER BY 1, 2",
            [version],
        ).fetchall()
        years = {}
        for y, t, n in rows:
            years.setdefault(y, []).append(f"{t[:5]}={n}")
        print(f"Episodes by year ({version}): " + "; ".join(f"{y}: {', '.join(v)}" for y, v in years.items()))


def write_outputs(con, output_dir: Path, sample: bool, covid_window: tuple[date, date]) -> list[Path]:
    # Export yearly episode summary CSV, cure-rate CSV, and comparison bar chart
    # Query the committed tables and write outputs to the sample or full folder
    output_dir.mkdir(parents=True, exist_ok=True)
    by_year = output_dir / "default_episodes_by_year.csv"
    con.execute(
        f"""COPY (SELECT YEAR(default_month) AS year, version, trigger, COUNT(*) AS episodes,
                         SUM(balance_at_default) AS balance
                  FROM default_episodes GROUP BY ALL ORDER BY 1, 2, 3) TO '{by_year}' (HEADER)"""
    )
    cures = output_dir / "cure_rates_by_arrears.csv"
    con.execute(f"COPY (SELECT * FROM cure_rates_by_arrears) TO '{cures}' (HEADER)")

    rows = con.execute(
        """SELECT YEAR(default_month), COUNT(*) FILTER (WHERE version = 'reported'),
                  COUNT(*) FILTER (WHERE version = 'adjusted')
           FROM default_episodes GROUP BY 1 ORDER BY 1"""
    ).fetchall()
    chart = output_dir / "defaults_by_year_reported_vs_adjusted.png"
    fig, ax = plt.subplots(figsize=(12, 5))
    years = [r[0] for r in rows]
    ax.bar([y - 0.2 for y in years], [r[1] for r in rows], width=0.4, color="#a0aec0", label="As reported")
    ax.bar([y + 0.2 for y in years], [r[2] for r in rows], width=0.4, color="#c53030",
           label="COVID adjusted (main version)")
    start, end = covid_window
    ax.axvspan(start.year - 0.5, end.year + 0.5, color="#f6e05e", alpha=0.2,
               label=f"COVID relief window {start.year}-{end.year}")
    ax.set_ylabel("Default episodes")
    peak = max(rows, key=lambda r: r[2])
    removed = sum(r[1] - r[2] for r in rows if start.year <= r[0] <= end.year)
    ax.set_title(f"Adjusted defaults peak in {peak[0]} ({peak[2]:,} episodes); the COVID adjustment changes "
                 f"{start.year}-{end.year} episodes by {-removed:+,}\n"
                 f"Default episodes by year of default ({'sample' if sample else 'full'} database)",
                 loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(chart, dpi=150)
    plt.close(fig)
    return [by_year, cures, chart]


def main() -> None:
    # Stage per-quarter work in autocommit mode, then promote, validate, and commit in one transaction
    # Roll back final tables on check failure and drop any staged table on exit either way
    args = parse_args()
    checks = Checks()
    rules = load_rules(settings())
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    known_answer_tests(rules, checks)
    con = connect(sample=args.sample, read_only=False)
    try:
        quarters = [r[0] for r in con.execute(
            "SELECT DISTINCT acquisition_quarter FROM loans ORDER BY 1").fetchall()]
        cure_counts = stage_quarters(con, rules, quarters)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_final_tables(con, cure_counts)
            totals = con.execute(
                """SELECT version, COUNT(*), COUNT(DISTINCT loan_id), COUNT(*) FILTER (WHERE episode_number > 1),
                          COUNT(*) FILTER (WHERE end_reason = 'cured')
                   FROM default_episodes GROUP BY 1 ORDER BY 1 DESC"""
            ).fetchall()
            print(f"Database: {'sample' if args.sample else 'full'}")
            print("Control totals: " + "; ".join(
                f"{v}: episodes={n:,}, loans={l:,}, re-defaults={r:,}, cured={c:,}" for v, n, l, r, c in totals))
            run_checks(con, rules, checks, quarters)
            checks.finish()
            record_run(con, "1.15", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        cleanup_staging(con)
        for path in write_outputs(con, output_dir, args.sample, (rules.covid_start, rules.covid_end)):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        try:
            cleanup_staging(con)
        finally:
            con.close()


if __name__ == "__main__":
    main()
