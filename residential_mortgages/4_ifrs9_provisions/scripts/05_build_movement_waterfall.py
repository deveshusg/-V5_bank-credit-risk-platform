import argparse
from datetime import date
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
import numpy as np
import pandas as pd

import ecl_common
from residential_mortgages.shared import Checks, connect, record_run

# Cause order of the waterfall, credit-exit codes treated as write-offs, check sample size and tolerance
# Credit exits follow Module 1's default definition (02 third-party sale, 03 short sale, 09 deed-in-lieu/REO, 15 note sale)
CAUSE_ORDER = (
    "new loans",
    "derecognised: paid off",
    "derecognised: other exit",
    "write-off (credit exit)",
    "transfer to stage 1",
    "transfer to stage 2",
    "transfer to stage 3",
    "unwind of discount",
    "changes in risk parameters",
)
CREDIT_EXIT_CODES = ("02", "03", "09", "15")
PYTHON_SPOT_CAP = 2_000
RECONCILE_TOLERANCE = 1e-6
STAGING_TABLES = ("stage_movement_pairs", "stage_allowance_movement", "stage_transfer_loans")


def parse_args() -> argparse.Namespace:
    # Choose whether to build the allowance movement on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 4.5 allowance movement waterfall")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def cleanup_staging(con) -> None:
    # Remove intermediate staging tables left by this or an earlier failed run
    # Drop each one in autocommit mode so no old copies are held
    for tbl in STAGING_TABLES:
        con.execute(f"DROP TABLE IF EXISTS {tbl}")


def to_date(val) -> date:
    # Normalise a DuckDB date return value into a Python date
    # Return date values directly and parse anything else from its ISO text
    return val if isinstance(val, date) else date.fromisoformat(str(val)[:10])


def movement_pairs(con) -> list[tuple[str, date, date]]:
    # Consecutive month-ends (one month apart) and consecutive Decembers among the staged snapshots
    # Same pairing as the stage transitions of step 4.1
    snaps = [to_date(r[0]) for r in con.execute("SELECT DISTINCT snapshot_month FROM ecl_by_loan ORDER BY 1").fetchall()]
    pairs = [("monthly", a, b) for a, b in zip(snaps, snaps[1:]) if ecl_common.months_between(a, b) == 1]
    decs = [s for s in snaps if s.month == 12]
    pairs += [("annual", a, b) for a, b in zip(decs, decs[1:]) if ecl_common.months_between(a, b) == 12]
    return pairs


def loan_moves_sql(om: date, cm: date) -> str:
    # One row per loan in either book of a snapshot pair with opening and closing stage and ECL and the exit type
    # ECL at the closing stage but opening inputs: 12-month (Stage 1), lifetime (Stage 2), PIT LGD x EAD (Stage 3)
    codes = ", ".join(f"'{c}'" for c in CREDIT_EXIT_CODES)
    return f"""
        WITH o AS (
            SELECT e.loan_id, e.stage, e.ecl_weighted AS ecl, e.ecl_12m_weighted AS e12, e.ecl_lifetime_weighted AS elt,
                   i.pit_lgd_now * i.ead_now AS e3, f.note_rate
            FROM ecl_by_loan e
            JOIN forward_lgd_inputs i USING (snapshot_month, loan_id)
            JOIN forward_ead_inputs f USING (snapshot_month, loan_id)
            WHERE e.snapshot_month = DATE '{om}'
        ),
        c AS (SELECT loan_id, stage, ecl_weighted AS ecl FROM ecl_by_loan WHERE snapshot_month = DATE '{cm}')
        SELECT COALESCE(o.loan_id, c.loan_id) AS loan_id, o.stage AS o_stage, c.stage AS c_stage, o.ecl AS o_ecl, c.ecl AS c_ecl,
               CASE c.stage WHEN 1 THEN o.e12 WHEN 2 THEN o.elt ELSE o.e3 END AS ecl_at_closing_stage,
               o.ecl * GREATEST(o.note_rate, 0.0) / 1200.0 * {ecl_common.months_between(om, cm)} AS unwind,
               CASE WHEN w.exit_code = '01' AND w.exit_month <= DATE '{cm}' THEN 'derecognised: paid off'
                    WHEN w.exit_code IN ({codes}) AND w.exit_month <= DATE '{cm}' THEN 'write-off (credit exit)'
                    ELSE 'derecognised: other exit' END AS exit_cause
        FROM o FULL OUTER JOIN c USING (loan_id)
        LEFT JOIN workout_cash_flows w ON w.loan_id = COALESCE(o.loan_id, c.loan_id)
    """


def stage_movements(con, pairs: list[tuple[str, date, date]]) -> None:
    # Per pair, the cause amounts and loan counts by stage, staged in autocommit one pair at a time
    # Transfers take the loan's opening ECL out of its old stage and put the re-measured ECL into its new stage
    con.execute(
        "CREATE TABLE stage_allowance_movement (cadence VARCHAR, opening_month DATE, closing_month DATE, stage INTEGER, "
        "cause VARCHAR, amount DOUBLE, loans BIGINT)"
    )
    con.execute(
        "CREATE TABLE stage_transfer_loans (opening_month DATE, closing_month DATE, loan_id VARCHAR, o_stage INTEGER, "
        "c_stage INTEGER, transfer_effect DOUBLE)"
    )
    for cadence, om, cm in pairs:
        con.execute(
            f"""
            INSERT INTO stage_allowance_movement
            WITH m AS ({loan_moves_sql(om, cm)}),
            both_books AS (SELECT *, CASE WHEN o_stage = c_stage THEN o_ecl ELSE ecl_at_closing_stage END AS after_transfer
                           FROM m WHERE o_stage IS NOT NULL AND c_stage IS NOT NULL),
            lines AS (
                SELECT c_stage AS stage, 'new loans' AS cause, c_ecl AS amount, loan_id FROM m WHERE o_stage IS NULL
                UNION ALL
                SELECT o_stage, exit_cause, -o_ecl, loan_id FROM m WHERE c_stage IS NULL
                UNION ALL
                SELECT o_stage, 'transfer to stage ' || c_stage, -o_ecl, loan_id FROM both_books WHERE o_stage <> c_stage
                UNION ALL
                SELECT c_stage, 'transfer to stage ' || c_stage, ecl_at_closing_stage, loan_id FROM both_books WHERE o_stage <> c_stage
                UNION ALL
                SELECT c_stage, 'unwind of discount', unwind, loan_id FROM both_books
                UNION ALL
                SELECT c_stage, 'changes in risk parameters', c_ecl - after_transfer - unwind, loan_id FROM both_books
            )
            SELECT '{cadence}', DATE '{om}', DATE '{cm}', stage, cause, SUM(amount), COUNT(*)
            FROM lines GROUP BY stage, cause
            """
        )
        con.execute(
            f"""
            INSERT INTO stage_transfer_loans
            SELECT DATE '{om}', DATE '{cm}', loan_id, o_stage, c_stage, ecl_at_closing_stage - o_ecl
            FROM ({loan_moves_sql(om, cm)})
            WHERE o_stage IS NOT NULL AND c_stage IS NOT NULL AND o_stage <> c_stage
            """
        )


def promote_tables(con) -> None:
    # allowance_movement (causes by stage plus a total over stages) and allowance_movement_summary (opening, causes, closing)
    # Opening and closing allowances come from ecl_by_loan, so the summary residual tests the waterfall
    order = " ".join(f"WHEN '{c}' THEN {i + 1}" for i, c in enumerate(CAUSE_ORDER))
    con.execute(
        f"""
        CREATE OR REPLACE TABLE allowance_movement AS
        WITH s AS (
            SELECT cadence, opening_month, closing_month, stage::VARCHAR AS stage, cause, amount, loans
            FROM stage_allowance_movement
            UNION ALL
            SELECT cadence, opening_month, closing_month, 'total', cause, SUM(amount),
                   SUM(loans) FILTER (WHERE cause NOT LIKE 'transfer%' OR cause = 'transfer to stage ' || stage)
            FROM stage_allowance_movement GROUP BY 1, 2, 3, 5
        )
        SELECT cadence, opening_month, closing_month, stage, CASE cause {order} END AS cause_order, cause, amount, loans
        FROM s ORDER BY cadence, opening_month, stage, cause_order
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE allowance_movement_summary AS
        WITH bal AS (
            SELECT snapshot_month, stage::VARCHAR AS stage, SUM(ecl_weighted) AS allowance FROM ecl_by_loan GROUP BY 1, 2
            UNION ALL
            SELECT snapshot_month, 'total', SUM(ecl_weighted) FROM ecl_by_loan GROUP BY 1
        ),
        keys AS (
            SELECT DISTINCT a.cadence, a.opening_month, a.closing_month, b.stage
            FROM allowance_movement a, (SELECT DISTINCT stage FROM bal) b
        ),
        mv AS (SELECT cadence, opening_month, stage, SUM(amount) AS movement FROM allowance_movement GROUP BY 1, 2, 3)
        SELECT k.cadence, k.opening_month, k.closing_month, k.stage,
               COALESCE(o.allowance, 0.0) AS opening_allowance, COALESCE(mv.movement, 0.0) AS total_movement,
               COALESCE(c.allowance, 0.0) AS closing_allowance,
               COALESCE(o.allowance, 0.0) + COALESCE(mv.movement, 0.0) - COALESCE(c.allowance, 0.0) AS residual
        FROM keys k
        LEFT JOIN bal o ON o.snapshot_month = k.opening_month AND o.stage = k.stage
        LEFT JOIN bal c ON c.snapshot_month = k.closing_month AND c.stage = k.stage
        LEFT JOIN mv ON mv.cadence = k.cadence AND mv.opening_month = k.opening_month AND mv.stage = k.stage
        ORDER BY 1, 2, 4
        """
    )


def run_checks(con, checks: Checks, sample: bool) -> None:
    # Waterfall reconciles per stage and in total, loan counts reconcile with ifrs9_stages, transfers recomputed in Python
    # Every check reads opening and closing figures from the source tables rather than from the waterfall itself
    r = con.execute(
        f"""
        SELECT COUNT(*), COUNT(DISTINCT (cadence, opening_month)),
               COUNT(*) FILTER (WHERE ABS(residual) > {RECONCILE_TOLERANCE} * GREATEST(ABS(opening_allowance), ABS(closing_allowance), 1.0)),
               MAX(ABS(residual))
        FROM allowance_movement_summary
        """
    ).fetchone()
    checks.add("opening_plus_causes_equals_closing", r[2] == 0,
               f"pair-stage rows={r[0]:,} over {r[1]} snapshot pairs, outside {RECONCILE_TOLERANCE:g} x allowance={r[2]}, "
               f"max_abs_residual=${r[3]:.2e}")

    c = con.execute(
        """
        WITH cnt AS (SELECT snapshot_month, COUNT(*) AS n FROM ifrs9_stages GROUP BY 1),
        mv AS (
            SELECT cadence, opening_month, closing_month,
                   SUM(loans) FILTER (WHERE cause = 'changes in risk parameters') AS both_books,
                   SUM(loans) FILTER (WHERE cause = 'new loans') AS new_loans,
                   SUM(loans) FILTER (WHERE cause LIKE 'derecognised%' OR cause LIKE 'write-off%') AS left_book
            FROM allowance_movement WHERE stage = 'total' GROUP BY 1, 2, 3
        )
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE COALESCE(both_books, 0) + COALESCE(left_book, 0) <> o.n
                                OR COALESCE(both_books, 0) + COALESCE(new_loans, 0) <> c.n)
        FROM mv JOIN cnt o ON o.snapshot_month = mv.opening_month JOIN cnt c ON c.snapshot_month = mv.closing_month
        """
    ).fetchone()
    checks.add("loan_counts_reconcile_with_ifrs9_stages", c[1] == 0,
               f"pairs={c[0]}, pairs where both books + derecognised <> opening count or both + new <> closing count={c[1]}")

    # Second way: re-derive each sampled transfer from ifrs9_stages and the raw ECL columns in pandas
    limit = "" if sample else f"ORDER BY HASH(t.loan_id, t.opening_month) LIMIT {PYTHON_SPOT_CAP}"
    t = con.execute(
        f"""
        SELECT t.transfer_effect, so.stage AS o_stage, sc.stage AS c_stage, e.ecl_weighted, e.ecl_12m_weighted,
               e.ecl_lifetime_weighted, i.pit_lgd_now, i.ead_now
        FROM stage_transfer_loans t
        JOIN ifrs9_stages so ON so.snapshot_month = t.opening_month AND so.loan_id = t.loan_id
        JOIN ifrs9_stages sc ON sc.snapshot_month = t.closing_month AND sc.loan_id = t.loan_id
        JOIN ecl_by_loan e ON e.snapshot_month = t.opening_month AND e.loan_id = t.loan_id
        JOIN forward_lgd_inputs i ON i.snapshot_month = t.opening_month AND i.loan_id = t.loan_id
        {limit}
        """
    ).df()
    remeasured = np.select(
        [t.c_stage == 1, t.c_stage == 2], [t.ecl_12m_weighted, t.ecl_lifetime_weighted], t.pit_lgd_now * t.ead_now
    )
    worst = float(np.max(np.abs(remeasured - t.ecl_weighted - t.transfer_effect))) if len(t) else 0.0
    total = con.execute("SELECT COUNT(*) FROM stage_transfer_loans").fetchone()[0]
    checks.add("stage_transfer_step_python_recompute", worst < 1e-6 and (t.o_stage != t.c_stage).all(),
               f"transfers recomputed={len(t):,} of {total:,}, max_abs_diff=${worst:.2e}")


def plot_waterfalls(con, output_dir: Path, sample: bool) -> Path:
    # Total-allowance waterfall for the latest month and the latest December-to-December pair
    # Bars float from the running total; increases red, decreases green, opening and closing grey
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    titles = []
    for ax, cadence in zip(axes, ("monthly", "annual")):
        om, cm = con.execute(
            f"SELECT MAX(opening_month), MAX(closing_month) FROM allowance_movement WHERE cadence = '{cadence}'"
        ).fetchone()
        steps = con.execute(
            f"SELECT cause, amount FROM allowance_movement WHERE cadence = '{cadence}' AND opening_month = DATE '{om}' "
            "AND stage = 'total' ORDER BY cause_order"
        ).fetchall()
        o, c = con.execute(
            f"SELECT opening_allowance, closing_allowance FROM allowance_movement_summary WHERE cadence = '{cadence}' "
            f"AND opening_month = DATE '{om}' AND stage = 'total'"
        ).fetchone()
        labels, bottoms, heights, colours = ["opening"], [0.0], [o], ["#a0aec0"]
        run = o
        for cause, amt in steps:
            labels.append(cause.replace("derecognised: ", "derecog.: ").replace("changes in ", ""))
            bottoms.append(run if amt >= 0 else run + amt)
            heights.append(abs(amt))
            colours.append("#c53030" if amt >= 0 else "#2f855a")
            run += amt
        labels.append("closing")
        bottoms.append(0.0)
        heights.append(c)
        colours.append("#a0aec0")
        x = np.arange(len(labels))
        ax.bar(x, heights, bottom=bottoms, color=colours, width=0.7)
        for xi, b, h in zip(x, bottoms, heights):
            ax.annotate(f"\\${h / 1e3:,.0f}k", (xi, b + h), ha="center", va="bottom", fontsize=7, xytext=(0, 2),
                        textcoords="offset points")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"\\${v / 1e6:.1f}m"))
        ax.set_title(f"{pd.Timestamp(om):%Y-%m} to {pd.Timestamp(cm):%Y-%m}", loc="left", fontsize=10)
        titles.append((cadence, om, cm, o, c))
    axes[0].set_ylabel("Loss allowance ($)")
    (_, om_m, cm_m, o_m, c_m), (_, om_a, cm_a, o_a, c_a) = titles
    fig.suptitle(
        f"Loss allowance moved from \\${o_a / 1e6:,.2f}m to \\${c_a / 1e6:,.2f}m over {pd.Timestamp(om_a):%Y} to "
        f"{pd.Timestamp(cm_a):%Y}, and \\${o_m / 1e6:,.2f}m to \\${c_m / 1e6:,.2f}m in the latest month\n"
        f"IFRS 9 allowance movement by cause, all stages (increases red, decreases green; "
        f"{'sample' if sample else 'full'} database)",
        x=0.01, ha="left", fontsize=12,
    )
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    path = output_dir / "allowance_waterfall.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    # Build allowance_movement and allowance_movement_summary, run every check, commit, then write outputs
    # Per-pair movements are staged in autocommit; result tables and checks sit in one transaction
    args = parse_args()
    checks = Checks()
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        cleanup_staging(con)
        pairs = movement_pairs(con)
        stage_movements(con, pairs)
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            promote_tables(con)
            print(f"Database: {'sample' if args.sample else 'full'}; pairs: "
                  f"{sum(p[0] == 'monthly' for p in pairs)} monthly, {sum(p[0] == 'annual' for p in pairs)} annual")
            for cadence in ("monthly", "annual"):
                row = con.execute(
                    f"SELECT opening_month, closing_month, opening_allowance, closing_allowance FROM allowance_movement_summary "
                    f"WHERE cadence = '{cadence}' AND stage = 'total' ORDER BY opening_month DESC LIMIT 1"
                ).fetchone()
                print(f"Latest {cadence}: {row[0]} -> {row[1]}: allowance ${row[2]:,.0f} -> ${row[3]:,.0f}")
            run_checks(con, checks, args.sample)
            checks.finish()
            record_run(con, "4.5", Path(__file__).name, args.sample, checks)
            print(f"record_run: step=4.5 script={Path(__file__).name} db={'sample' if args.sample else 'full'} "
                  f"checks={checks.passed}/{checks.total} warnings={checks.warnings}")
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
            cleanup_staging(con)

        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "allowance_movement.csv"
        con.execute(f"COPY (SELECT * FROM allowance_movement ORDER BY cadence, opening_month, stage, cause_order) "
                    f"TO '{csv_path}' (HEADER)")
        for path in (csv_path, plot_waterfalls(con, output_dir, args.sample)):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
