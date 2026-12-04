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

from residential_mortgages.shared import Checks, connect, record_run, settings

COSTS = ["foreclosure_costs", "preservation_repair_costs", "asset_recovery_costs", "misc_holding_expenses",
         "holding_taxes"]
PROCEEDS = ["net_sales_proceeds", "credit_enhancement_proceeds", "repurchase_make_whole_proceeds",
            "other_foreclosure_proceeds"]
RECENT_SALE_MONTHS = 6  # proceeds arrive about 90 days after the sale, so the last 6 months are left out
LTV_BANDS = ("CASE WHEN v IS NULL THEN 'unknown' WHEN v <= 60 THEN '1: <=60' WHEN v <= 80 THEN '2: 60-80' "
             "WHEN v <= 90 THEN '3: 80-90' WHEN v <= 100 THEN '4: 90-100' WHEN v <= 120 THEN '5: 100-120' "
             "ELSE '6: >120' END")
HPI_BANDS = ("CASE WHEN v IS NULL THEN 'unknown' WHEN v < -0.2 THEN '1: fell over 20%' WHEN v < -0.1 THEN "
             "'2: fell 10-20%' WHEN v < 0 THEN '3: fell 0-10%' WHEN v < 0.1 THEN '4: rose 0-10%' ELSE '5: rose over 10%' END")
EXIT_LABELS = "CASE w.exit_code WHEN '02' THEN 'third-party sale' WHEN '03' THEN 'short sale' " \
              "WHEN '09' THEN 'deed-in-lieu or REO sale' WHEN '15' THEN 'note sale' ELSE w.exit_code END"


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.24 default outcomes and losses")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def era_case(config: dict, column: str) -> str:
    eras = sorted(((n, b) for n, b in config["eras"].items() if n != "reference_era"), key=lambda e: e[1][0])
    return "CASE " + " ".join(f"WHEN YEAR({column}) BETWEEN {s} AND {e} THEN '{n}'" for n, (s, e) in eras) + " END"


def build_resolutions(con, config: dict) -> None:
    # How each adjusted default episode ended; "cured after modification or deferral" when either happened in it
    con.execute(
        f"""
        CREATE OR REPLACE TABLE default_resolutions AS
        SELECT e.loan_id, e.episode_number, e.default_month, {era_case(config, 'e.default_month')} AS era,
               e.trigger, e.balance_at_default,
               CASE
                   WHEN e.end_reason = 'cured' AND (e.restructured_in_episode OR EXISTS (
                        SELECT 1 FROM loan_months_clean m WHERE m.loan_id = e.loan_id
                          AND m.reporting_period BETWEEN e.default_month AND e.end_month
                          AND m.payment_deferral <> 'none')) THEN 'cured after modification or deferral'
                   WHEN e.end_reason = 'cured' THEN 'cured'
                   WHEN e.end_reason = 'credit_exit' THEN 'credit exit'
                   WHEN e.end_reason = 'other_exit' AND w.exit_code = '01' THEN 'paid off'
                   WHEN e.end_reason = 'other_exit' THEN 'other exit'
                   ELSE 'unresolved'
               END AS resolution,
               CASE WHEN e.end_reason IN ('still_in_default', 'stopped_reporting') THEN NULL
                    ELSE e.months_in_default END AS months_to_resolution, e.end_month
        FROM default_episodes e
        LEFT JOIN workout_cash_flows w ON w.loan_id = e.loan_id AND w.exit_month = e.end_month
        WHERE e.version = 'adjusted'
        """
    )


def build_losses(con, cut: date) -> None:
    # One row per credit exit: balance at default, estimated unpaid interest, costs, proceeds, net loss, timing,
    # forced-sale discount; sales in the last 6 months before the cut are flagged and left out of summaries
    cost_sum = " + ".join(f"COALESCE(w.{c}, 0)" for c in COSTS)
    proceeds_sum = " + ".join(f"COALESCE(w.{p}, 0)" for p in PROCEEDS)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE credit_exit_losses AS
        WITH base AS (
            SELECT w.loan_id, w.exit_code, {EXIT_LABELS} AS exit_type, w.exit_month, e.default_month,
                   e.balance_at_default, w.upb_at_removal::DOUBLE AS upb_at_removal, l.note_rate::DOUBLE AS note_rate,
                   w.last_paid_date, w.foreclosure_date, w.disposition_date,
                   GREATEST(DATEDIFF('month', w.last_paid_date, w.exit_month), 0) AS months_unpaid,
                   {', '.join(f'COALESCE(w.{c}, 0)::DOUBLE AS {c}' for c in COSTS + PROCEEDS)},
                   ({cost_sum})::DOUBLE AS total_costs, ({proceeds_sum})::DOUBLE AS total_proceeds,
                   w.foreclosure_writeoff::DOUBLE AS foreclosure_writeoff, w.net_sales_proceeds IS NULL AS proceeds_missing,
                   x.indexed_value_at_disposition, d.current_ltv_indexed AS ltv_at_default,
                   d.indexed_property_value AS indexed_value_at_default, l.property_state
            FROM workout_cash_flows w
            JOIN loans_clean l USING (loan_id)
            LEFT JOIN default_episodes e ON e.loan_id = w.loan_id AND e.version = 'adjusted'
                 AND e.end_reason = 'credit_exit' AND e.end_month = w.exit_month
            LEFT JOIN ltv_at_exit x ON x.loan_id = w.loan_id AND x.exit_month = w.exit_month
            LEFT JOIN ltv_at_default d ON d.loan_id = e.loan_id AND d.episode_number = e.episode_number
            WHERE w.exit_code IN ('02', '03', '09', '15')
        )
        -- a blank note rate gives no unpaid-interest estimate: counted as 0 (warned in the checks), so the
        -- loss is never blank and never silently dropped from the sums
        SELECT *,
               COALESCE(balance_at_default * note_rate / 1200 * months_unpaid, 0) AS unpaid_interest_estimate,
               upb_at_removal + COALESCE(balance_at_default * note_rate / 1200 * months_unpaid, 0) + total_costs - total_proceeds
                   AS net_loss,
               (upb_at_removal + COALESCE(balance_at_default * note_rate / 1200 * months_unpaid, 0) + total_costs - total_proceeds)
                   / balance_at_default AS loss_rate,
               DATEDIFF('month', default_month, foreclosure_date) AS months_default_to_foreclosure,
               DATEDIFF('month', default_month, COALESCE(disposition_date, exit_month)) AS months_default_to_sale,
               -- property sales only (not note sales, 15), and only with a valued disposition
               CASE WHEN exit_code IN ('02', '03', '09')
                    THEN net_sales_proceeds / NULLIF(indexed_value_at_disposition, 0) - 1 END AS forced_sale_discount,
               indexed_value_at_disposition / NULLIF(indexed_value_at_default, 0) - 1 AS house_price_change_to_sale,
               COALESCE(disposition_date, exit_month) > DATE '{cut}' - INTERVAL {RECENT_SALE_MONTHS} MONTH
                   AS recent_sale_left_out
        FROM base
        """
    )


def build_summaries(con, config: dict) -> None:
    # Loss rate (balance-weighted) by era, state, LTV at default, exit type, LTV at default x exit type and
    # house price change to sale
    dims = {
        "era of default": era_case(config, "default_month"),
        "state": "property_state",
        "current LTV at default": LTV_BANDS.replace("v", "ltv_at_default"),
        "exit type": "exit_type",
        "current LTV at default x exit type": LTV_BANDS.replace("v", "ltv_at_default") + " || ' | ' || exit_type",
        "house price change default to sale": HPI_BANDS.replace("v", "house_price_change_to_sale"),
    }
    parts = " UNION ALL ".join(
        f"SELECT '{name}' AS dimension, CAST({expr} AS VARCHAR) AS value, COUNT(*) AS losses, "
        f"SUM(balance_at_default) AS balance_at_default, SUM(net_loss) AS net_loss, "
        f"SUM(net_loss) / SUM(balance_at_default) AS loss_rate, MEDIAN(loss_rate) AS median_loss_rate "
        f"FROM credit_exit_losses WHERE NOT recent_sale_left_out AND balance_at_default > 0 GROUP BY 1, 2"
        for name, expr in dims.items())
    con.execute(f"CREATE OR REPLACE TABLE loss_rate_summary AS {parts} ORDER BY 1, 2")


def build_modification_and_ead(con) -> None:
    # Principal forgiven and interest-free balance on cures through modification; balance drift into default
    con.execute(
        """
        CREATE OR REPLACE TABLE modification_losses AS
        SELECT r.loan_id, r.episode_number, r.default_month, r.balance_at_default,
               COALESCE(MAX(m.principal_forgiveness), 0)::DOUBLE AS principal_forgiven,
               COALESCE(MAX(m.mod_non_interest_upb), 0)::DOUBLE AS interest_free_balance
        FROM default_resolutions r
        -- only the months of this episode, so another episode's modification is not counted here
        LEFT JOIN loan_months m ON m.loan_id = r.loan_id
             AND m.reporting_period BETWEEN r.default_month AND r.end_month
        WHERE r.resolution = 'cured after modification or deferral'
        GROUP BY 1, 2, 3, 4
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE ead_drift AS
        SELECT e.loan_id, e.episode_number, e.default_month, e.trigger, e.balance_at_default,
               m6.current_upb::DOUBLE AS balance_6m_before, m12.current_upb::DOUBLE AS balance_12m_before,
               e.balance_at_default / NULLIF(m6.current_upb, 0) AS ratio_to_6m_before,
               e.balance_at_default / NULLIF(m12.current_upb, 0) AS ratio_to_12m_before
        FROM default_episodes e
        LEFT JOIN loan_months_clean m6 ON m6.loan_id = e.loan_id AND m6.reporting_period = e.default_month - INTERVAL 6 MONTH
        LEFT JOIN loan_months_clean m12
               ON m12.loan_id = e.loan_id AND m12.reporting_period = e.default_month - INTERVAL 12 MONTH
        WHERE e.version = 'adjusted'
        """
    )


def build_development(con, cut: date) -> None:
    # Development triangle by default year and months since default, with each amount at its own date where the
    # data has one: write-offs at the removal month, sale proceeds at the disposition month; the net loss (or a
    # gain, kept apart so losses never fall) when it is final, the later of the two. Other proceeds and costs have
    # no date of their own and sit at the disposition month. Recoveries after write-off = proceeds of sales that
    # happened after the removal month. Open balance = episodes not yet resolved, and credit exits whose sale is
    # not done, at each month; a year is closed when nothing of it is open at the cut and no sale is recent
    con.execute(
        f"""
        CREATE OR REPLACE TABLE loss_development AS
        WITH ex AS (
            SELECT YEAR(default_month) AS default_year, net_loss, total_proceeds, foreclosure_writeoff,
                   DATEDIFF('month', default_month, exit_month) AS k_writeoff,
                   DATEDIFF('month', default_month, COALESCE(disposition_date, exit_month)) AS k_sale,
                   GREATEST(DATEDIFF('month', default_month, exit_month),
                            DATEDIFF('month', default_month, COALESCE(disposition_date, exit_month))) AS k_final,
                   DATE_TRUNC('month', disposition_date) > exit_month AND COALESCE(foreclosure_writeoff, 0) > 0
                       AS sold_after_writeoff,
                   loan_id, default_month, recent_sale_left_out
            FROM credit_exit_losses WHERE default_month IS NOT NULL
        ),
        eps AS (  -- zero-based month since default when nothing is left open; NULL = still open at the cut;
                  -- k_last = the last age observed by the cut (later ages of this episode are not seen yet)
            SELECT YEAR(r.default_month) AS default_year, r.balance_at_default,
                   CASE WHEN r.resolution = 'unresolved' THEN NULL
                        WHEN r.resolution = 'credit exit'
                            THEN GREATEST(DATEDIFF('month', r.default_month, r.end_month), x.k_final)
                        ELSE DATEDIFF('month', r.default_month, r.end_month) END AS k_closed,
                   DATEDIFF('month', r.default_month, DATE '{cut}') AS k_last,
                   COALESCE(x.recent_sale_left_out, FALSE) AS recent
            FROM default_resolutions r
            LEFT JOIN ex x ON x.loan_id = r.loan_id AND x.default_month = r.default_month
        ),
        years AS (
            SELECT default_year, SUM(balance_at_default) AS total_balance,
                   COUNT(*) FILTER (WHERE k_closed IS NULL OR recent) = 0 AS year_closed,
                   DATEDIFF('month', MAKE_DATE(default_year, 1, 1), DATE '{cut}') AS last_k
            FROM eps GROUP BY 1
        ),
        grid AS (SELECT y.*, k AS months_since_default FROM years y, range(0, y.last_k + 1) t(k)),
        -- an episode leaves the open balance when it closes, or after its last observed age if still open then
        closed AS (SELECT default_year, LEAST(COALESCE(k_closed, k_last + 1), k_last + 1) AS k,
                          SUM(balance_at_default) AS b FROM eps GROUP BY 1, 2),
        flows AS (
            SELECT default_year, k, SUM(losses) AS losses, SUM(gains) AS gains, SUM(recoveries) AS recoveries,
                   SUM(after_wo) AS recoveries_after_write_off, SUM(write_offs) AS write_offs
            FROM (SELECT default_year, k_final AS k, GREATEST(net_loss, 0) AS losses, LEAST(net_loss, 0) AS gains,
                         0 AS recoveries, 0 AS after_wo, 0 AS write_offs FROM ex
                  UNION ALL
                  SELECT default_year, k_sale, 0, 0, total_proceeds,
                         CASE WHEN sold_after_writeoff THEN total_proceeds ELSE 0 END, 0 FROM ex
                  UNION ALL
                  SELECT default_year, k_writeoff, 0, 0, 0, 0, COALESCE(foreclosure_writeoff, 0) FROM ex)
            GROUP BY 1, 2
        )
        SELECT g.default_year, g.months_since_default,
               SUM(COALESCE(f.losses, 0)) OVER w AS cumulative_losses,
               SUM(COALESCE(f.gains, 0)) OVER w AS cumulative_gains,
               SUM(COALESCE(f.recoveries, 0)) OVER w AS cumulative_recoveries,
               SUM(COALESCE(f.recoveries_after_write_off, 0)) OVER w AS cumulative_recoveries_after_write_off,
               SUM(COALESCE(f.write_offs, 0)) OVER w AS cumulative_write_offs,
               g.total_balance - SUM(COALESCE(c.b, 0)) OVER w AS open_balance,
               g.year_closed
        FROM grid g
        LEFT JOIN flows f ON f.default_year = g.default_year AND f.k = g.months_since_default
        LEFT JOIN closed c ON c.default_year = g.default_year AND c.k = g.months_since_default
        WINDOW w AS (PARTITION BY g.default_year ORDER BY g.months_since_default)
        ORDER BY 1, 2
        """
    )


def known_answer_losses(cut: date) -> list[str]:
    # Two hand-made credit exits run through build_losses in a throwaway in-memory database
    # A: balance 100,000 at 6%, last paid Jan 2020, removed Jul 2020 -> 6 months x 500 = 3,000 interest;
    #    costs 5,000, proceeds 70,000 -> net loss 100,000 + 3,000 + 5,000 - 70,000 = 38,000 (38%);
    #    index value at disposition 80,000 -> forced-sale discount 70 / 80 - 1 = -12.5%
    # B: the same as a note sale (15): forced-sale discount not computed
    m = duckdb.connect()
    cols = ", ".join(f"{c} DOUBLE" for c in COSTS + PROCEEDS)
    m.execute(f"CREATE TABLE workout_cash_flows (loan_id VARCHAR, exit_code VARCHAR, exit_month DATE, "
              f"upb_at_removal DOUBLE, last_paid_date DATE, foreclosure_date DATE, disposition_date DATE, "
              f"foreclosure_writeoff DOUBLE, {cols})")
    vals = {"foreclosure_costs": 5000, "net_sales_proceeds": 70000}
    for loan, code in (("A", "09"), ("B", "15")):
        m.execute(f"INSERT INTO workout_cash_flows VALUES (?, ?, DATE '2020-07-01', 100000, DATE '2020-01-01', NULL, "
                  f"DATE '2020-08-15', NULL, {', '.join(str(vals.get(c, 0)) for c in COSTS + PROCEEDS)})", [loan, code])
    m.execute("CREATE TABLE loans_clean AS SELECT * FROM (VALUES ('A', 6.0, 'CA'), ('B', 6.0, 'CA')) "
              "t(loan_id, note_rate, property_state)")
    m.execute("CREATE TABLE default_episodes AS SELECT loan_id, 'adjusted' AS version, 'credit_exit' AS end_reason, "
              "DATE '2020-07-01' AS end_month, DATE '2020-04-01' AS default_month, 100000.0 AS balance_at_default, "
              "1 AS episode_number FROM loans_clean")
    m.execute("CREATE TABLE ltv_at_exit AS SELECT loan_id, DATE '2020-07-01' AS exit_month, "
              "80000.0 AS indexed_value_at_disposition FROM loans_clean")
    m.execute("CREATE TABLE ltv_at_default AS SELECT loan_id, 1 AS episode_number, 100.0 AS current_ltv_indexed, "
              "100000.0 AS indexed_property_value FROM loans_clean")
    build_losses(m, cut)
    got = {r[0]: r[1:] for r in m.execute("SELECT loan_id, unpaid_interest_estimate, net_loss, loss_rate, "
                                          "forced_sale_discount FROM credit_exit_losses").fetchall()}
    m.close()
    want = {"A": (3000.0, 38000.0, 0.38, -0.125), "B": (3000.0, 38000.0, 0.38, None)}
    close = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-9)
    return [f"{k}: got {got.get(k)}, expected {v}" for k, v in want.items()
            if k not in got or not all(close(a, b) for a, b in zip(got[k], v))]


def run_checks(con, checks: Checks, cut: date) -> None:
    # Net loss parts add up (from the raw workout fields); loss rates mostly in [-0.5, 1.5];
    # every credit exit has a default episode; triangle never falls for closed years
    parts_sql = (" + ".join(f"COALESCE(w.{c}, 0)" for c in COSTS) + " - (" +
                 " + ".join(f"COALESCE(w.{p}, 0)" for p in PROCEEDS) + ")")
    off = con.execute(
        f"""SELECT COUNT(*) FROM credit_exit_losses c JOIN workout_cash_flows w USING (loan_id, exit_month)
            WHERE ABS(c.net_loss - (w.upb_at_removal + c.balance_at_default * l_rate / 1200 * c.months_unpaid
                                    + {parts_sql})) > 0.01""".replace(
            "l_rate", "(SELECT note_rate FROM loans_clean l WHERE l.loan_id = c.loan_id)")
    ).fetchone()[0]
    checks.add("net_loss_parts_add_up", off == 0, f"losses_off_by_more_than_1_cent={off}")
    wrong = known_answer_losses(cut)
    checks.add("known_answer_losses", not wrong, "2 hand-made exits; " + ("; ".join(wrong) or "all match"))
    bad_balance = con.execute("SELECT COUNT(*) FROM credit_exit_losses WHERE default_month IS NOT NULL "
                              "AND (balance_at_default IS NULL OR balance_at_default <= 0)").fetchone()[0]
    checks.add("balance_at_default_positive", bad_balance == 0, f"credit_exits_with_blank_or_zero_balance={bad_balance}")
    note_discount = con.execute("SELECT COUNT(*) FROM credit_exit_losses WHERE exit_code = '15' "
                                "AND forced_sale_discount IS NOT NULL").fetchone()[0]
    checks.add("no_forced_sale_discount_on_note_sales", note_discount == 0, f"note_sales_with_discount={note_discount}")
    unresolved_closed = con.execute(
        "SELECT COUNT(*) FROM loss_development l WHERE year_closed AND open_balance > 0.005 AND months_since_default = "
        "(SELECT MAX(months_since_default) FROM loss_development d WHERE d.default_year = l.default_year)").fetchone()[0]
    checks.add("closed_years_have_no_open_balance", unresolved_closed == 0,
               f"closed_years_with_balance_still_open={unresolved_closed}")
    outside, total = con.execute(
        "SELECT COUNT(*) FILTER (WHERE loss_rate < -0.5 OR loss_rate > 1.5), COUNT(*) FROM credit_exit_losses "
        "WHERE NOT recent_sale_left_out").fetchone()
    if outside:
        checks.warn("loss_rate_range", f"{outside} of {total} losses outside -50% to 150%")
    else:
        checks.add("loss_rate_range", True, f"all {total} losses between -50% and 150%")
    blank_loss, no_rate = con.execute(
        "SELECT COUNT(*) FILTER (WHERE net_loss IS NULL OR loss_rate IS NULL), COUNT(*) FILTER (WHERE note_rate IS NULL) "
        "FROM credit_exit_losses WHERE default_month IS NOT NULL").fetchone()
    checks.add("every_credit_exit_has_a_loss", blank_loss == 0, f"credit_exits_with_blank_loss={blank_loss}")
    if no_rate:
        checks.warn("note_rate_missing", f"{no_rate} credit exits without a note rate: unpaid interest counted as 0")
    orphans = con.execute("SELECT COUNT(*) FROM credit_exit_losses WHERE default_month IS NULL").fetchone()[0]
    checks.add("every_credit_exit_has_a_default", orphans == 0, f"credit_exits_without_episode={orphans}")
    falls = con.execute(
        """SELECT COUNT(*) FROM (SELECT year_closed, cumulative_losses - LAG(cumulative_losses) OVER w AS a,
                                        cumulative_recoveries - LAG(cumulative_recoveries) OVER w AS b
                                 FROM loss_development WINDOW w AS (PARTITION BY default_year ORDER BY months_since_default))
           WHERE year_closed AND (a < -0.005 OR b < -0.005)"""
    ).fetchone()[0]
    checks.add("triangle_never_falls_for_closed_years", falls == 0, f"steps_down={falls}")


def write_outputs(con, output_dir: Path, sample: bool) -> list[Path]:
    # CSVs and two charts: loss rate by current LTV at default, months from default to sale
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in ("default_resolutions", "credit_exit_losses", "loss_rate_summary", "modification_losses", "ead_drift",
                  "loss_development"):
        path = output_dir / f"{table}.csv"
        con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
        paths.append(path)
    rows = con.execute("SELECT value, loss_rate, losses FROM loss_rate_summary WHERE dimension = 'current LTV at default' "
                       "ORDER BY value").fetchall()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([r[0] for r in rows], [100 * r[1] for r in rows], color="#c53030")
    for i, r in enumerate(rows):
        ax.text(i, 100 * r[1], f"{100 * r[1]:.0f}% (n={r[2]})", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Loss rate (% of balance at default)")
    known = [r for r in rows if r[0] != "unknown"]
    ax.set_title(f"Loss rate {known[0][1]:.0%} at LTV {known[0][0][3:]} against "
                 f"{known[-1][1]:.0%} at {known[-1][0][3:]}\n"
                 f"Credit exits, balance-weighted ({'sample' if sample else 'full'} database)", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart1 = output_dir / "loss_rate_by_ltv_at_default.png"
    fig.savefig(chart1, dpi=150)
    plt.close(fig)
    months = [r[0] for r in con.execute("SELECT months_default_to_sale FROM credit_exit_losses "
                                        "WHERE months_default_to_sale IS NOT NULL AND NOT recent_sale_left_out").fetchall()]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(months, bins=range(0, max(months) + 3, 3), color="#2b6cb0")
    med = sorted(months)[len(months) // 2]
    ax.axvline(med, color="#1a202c", ls="--", label=f"median {med} months")
    ax.set_xlabel("Months from default to sale")
    ax.set_ylabel("Credit exits")
    ax.legend(frameon=False)
    ax.set_title(f"Half of credit exits take {med} months or more from default to sale\n"
                 f"Months from default to sale, sales in the last {RECENT_SALE_MONTHS} months before the cut left out "
                 f"({'sample' if sample else 'full'} database)", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart2 = output_dir / "months_default_to_sale.png"
    fig.savefig(chart2, dpi=150)
    plt.close(fig)
    return paths + [chart1, chart2]


def main() -> None:
    # Build the six tables and check them inside one transaction; CSVs and charts after commit
    # A failed check rolls back so the earlier tables stay in place
    args = parse_args()
    checks = Checks()
    config = settings()
    cut = date.fromisoformat(config["data"]["data_cut_month"] + "-01")
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / ("sample" if args.sample else "full")
    con = connect(sample=args.sample, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            build_resolutions(con, config)
            build_losses(con, cut)
            build_summaries(con, config)
            build_modification_and_ead(con)
            build_development(con, cut)
            res = con.execute("SELECT resolution, COUNT(*) FROM default_resolutions GROUP BY 1 ORDER BY 2 DESC").fetchall()
            loss = con.execute(
                "SELECT COUNT(*), SUM(net_loss) / SUM(balance_at_default), MEDIAN(months_default_to_sale), "
                "MEDIAN(forced_sale_discount), COUNT(*) FILTER (WHERE recent_sale_left_out) FROM credit_exit_losses "
                "WHERE balance_at_default > 0").fetchone()
            drift = con.execute("SELECT MEDIAN(ratio_to_12m_before) FROM ead_drift").fetchone()[0]
            print(f"Database: {'sample' if args.sample else 'full'}")
            print("Control totals: resolutions " + ", ".join(f"{k}={v:,}" for k, v in res))
            print(f"  credit exits={loss[0]:,}, loss rate={loss[1]:.1%}, median months default to sale={loss[2]}, "
                  f"median forced-sale discount={loss[3]:.1%}, recent sales left out={loss[4]}; "
                  f"median balance at default / 12 months before={drift:.3f}")
            run_checks(con, checks, cut)
            checks.finish()
            record_run(con, "1.24", Path(__file__).name, args.sample, checks)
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
