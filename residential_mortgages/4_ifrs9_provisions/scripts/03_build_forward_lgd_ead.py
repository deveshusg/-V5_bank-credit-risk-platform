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
import numpy as np
import pandas as pd

import ecl_common
from residential_mortgages.shared import Checks, check_close_to_recompute, connect, record_run, settings

# Scenario design: weights, stress length, upside lift length, unemployment shifts and reversion, horizon
# One block so the README, the table and the chart quote the same rules
SCENARIO_WEIGHTS = {"base": 0.50, "upside": 0.25, "downside": 0.25}
HORIZON_MONTHS = 360
STRESS_MONTHS = 60
UPSIDE_MONTHS = 24
UPSIDE_UNEMPLOYMENT_SHIFT = -0.5
UNEMPLOYMENT_REVERSION_MONTHS = 24
GROWTH_WINDOW_START = date(2000, 1, 1)
DOWNSIDE_PEAK_YEARS = (2006, 2007)
DOWNSIDE_UNEMPLOYMENT_YEAR = 2007
CHECK_MONTHS = (0, 1, 12, 24, 60, 120, 240, 360)


def parse_args() -> argparse.Namespace:
    # Choose whether to build forward LGD and EAD inputs on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 4.3 forward-looking LGD and EAD")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def to_date(val) -> date:
    # Normalise a DuckDB date return value into a Python date
    # Return date values directly and parse anything else from its ISO text
    return val if isinstance(val, date) else date.fromisoformat(str(val)[:10])


def build_scenarios(con, dev_cut: date, cut_date: date) -> pd.DataFrame:
    # Three national scenarios for months 0..360: house price index factor vs now and unemployment level
    # Base = development long-run growth; downside = observed 60 months from the 2006-2007 peak; upside = base + 1 sd for 2 years
    econ = con.execute(
        "SELECT period, national_house_price_index_sa::DOUBLE AS hpi, unemployment_rate_pct::DOUBLE AS unemp, "
        "unemployment_known_pct::DOUBLE AS unemp_known FROM economy_monthly ORDER BY period"
    ).df()
    econ["period"] = pd.to_datetime(econ["period"]).dt.date
    e = econ.set_index("period")
    dev = econ[(econ.period >= GROWTH_WINDOW_START) & (econ.period <= dev_cut) & econ.hpi.notna()]
    first, last = dev.iloc[0], dev.iloc[-1]
    months = ecl_common.months_between(first.period, last.period)
    growth = (last.hpi / first.hpi) ** (12.0 / months) - 1.0
    dec = dev[[p.month == 12 for p in dev.period]].set_index(dev[[p.month == 12 for p in dev.period]].period.map(lambda p: p.year))["hpi"]
    annual = (dec / dec.shift(1) - 1.0).dropna()
    sd = float(annual.std(ddof=1))

    peak_rows = econ[[p.year in DOWNSIDE_PEAK_YEARS for p in econ.period]]
    peak = peak_rows.loc[peak_rows.hpi.idxmax(), "period"]
    low_rows = econ[[p.year == DOWNSIDE_UNEMPLOYMENT_YEAR for p in econ.period]]
    low = low_rows.loc[low_rows.unemp.idxmin(), "period"]
    unemp_now = float(e.loc[cut_date, "unemp_known"])

    rows = []
    for t in range(HORIZON_MONTHS + 1):
        down_hist = e.loc[ecl_common.add_months(peak, min(t, STRESS_MONTHS)), "hpi"] / e.loc[peak, "hpi"]
        hpi = {
            "base": (1.0 + growth) ** (t / 12.0),
            "upside": (1.0 + growth + sd) ** (min(t, UPSIDE_MONTHS) / 12.0) * (1.0 + growth) ** (max(t - UPSIDE_MONTHS, 0) / 12.0),
            "downside": down_hist * (1.0 + growth) ** (max(t - STRESS_MONTHS, 0) / 12.0),
        }
        # Unemployment shifts hold for the stress years, then return linearly to the base level over 24 months
        fade = 1.0 if t <= STRESS_MONTHS else max(0.0, 1.0 - (t - STRESS_MONTHS) / UNEMPLOYMENT_REVERSION_MONTHS)
        down_u = e.loc[ecl_common.add_months(low, min(t, STRESS_MONTHS)), "unemp"] - e.loc[low, "unemp"]
        shift = {"base": 0.0, "upside": (UPSIDE_UNEMPLOYMENT_SHIFT if t > 0 else 0.0) * fade, "downside": down_u * fade}
        for sc in SCENARIO_WEIGHTS:
            rows.append((sc, t, float(hpi[sc]), float(shift[sc]), unemp_now + float(shift[sc]), SCENARIO_WEIGHTS[sc]))
    scen = pd.DataFrame(rows, columns=["scenario", "months_ahead", "hpi_factor", "unemployment_change",
                                       "unemployment_level", "weight"])
    scen.attrs.update(growth=growth, sd=sd, peak=peak, low=low, unemp_now=unemp_now, years=len(annual))
    return scen


def scenario_recompute_sql(dev_cut: date, cut_date: date) -> str:
    # The same scenario table a second way, in SQL straight from economy_monthly
    # Used only by the scenario check; mirrors the rules of build_scenarios with window and self-join arithmetic
    weights = " UNION ALL ".join(f"SELECT '{k}' AS scenario, {v} AS weight" for k, v in SCENARIO_WEIGHTS.items())
    return f"""
        WITH e AS (SELECT period, national_house_price_index_sa::DOUBLE AS h, unemployment_rate_pct::DOUBLE AS u
                   FROM economy_monthly),
        dev AS (SELECT ARG_MIN(h, period) AS h0, ARG_MAX(h, period) AS h1, DATE_DIFF('month', MIN(period), MAX(period)) AS n
                FROM e WHERE period BETWEEN DATE '{GROWTH_WINDOW_START}' AND DATE '{dev_cut}' AND h IS NOT NULL),
        g AS (SELECT POWER(h1 / h0, 12.0 / n) - 1.0 AS g FROM dev),
        decs AS (SELECT YEAR(period) AS y, h FROM e
                 WHERE MONTH(period) = 12 AND period BETWEEN DATE '{GROWTH_WINDOW_START}' AND DATE '{dev_cut}' AND h IS NOT NULL),
        sd AS (SELECT STDDEV_SAMP(d.h / p.h - 1.0) AS sd FROM decs d JOIN decs p ON p.y = d.y - 1),
        pk AS (SELECT ARG_MAX(period, h) AS pm FROM e WHERE YEAR(period) IN {DOWNSIDE_PEAK_YEARS}),
        lo AS (SELECT ARG_MIN(period, u) AS um FROM e WHERE YEAR(period) = {DOWNSIDE_UNEMPLOYMENT_YEAR}),
        now AS (SELECT unemployment_known_pct::DOUBLE AS u_now FROM economy_monthly WHERE period = DATE '{cut_date}'),
        t AS (SELECT range AS t FROM range(0, {HORIZON_MONTHS} + 1)),
        paths AS (
            SELECT t.t,
                   POWER(1.0 + g.g, t.t / 12.0) AS base_h,
                   POWER(1.0 + g.g + sd.sd, LEAST(t.t, {UPSIDE_MONTHS}) / 12.0)
                       * POWER(1.0 + g.g, GREATEST(t.t - {UPSIDE_MONTHS}, 0) / 12.0) AS up_h,
                   e2.h / e1.h * POWER(1.0 + g.g, GREATEST(t.t - {STRESS_MONTHS}, 0) / 12.0) AS down_h,
                   CASE WHEN t.t <= {STRESS_MONTHS} THEN 1.0
                        ELSE GREATEST(0.0, 1.0 - (t.t - {STRESS_MONTHS}) / {UNEMPLOYMENT_REVERSION_MONTHS}.0) END AS fade,
                   u2.u - u1.u AS down_u, now.u_now
            FROM t, g, sd, pk, lo, now, e e1, e e2, e u1, e u2
            WHERE e1.period = pk.pm AND e2.period = pk.pm + TO_MONTHS(LEAST(t.t, {STRESS_MONTHS})::INTEGER)
              AND u1.period = lo.um AND u2.period = lo.um + TO_MONTHS(LEAST(t.t, {STRESS_MONTHS})::INTEGER)
        ),
        long AS (
            SELECT 'base' AS scenario, t, base_h AS hpi_factor, 0.0 AS chg, u_now FROM paths
            UNION ALL SELECT 'upside', t, up_h, CASE WHEN t > 0 THEN {UPSIDE_UNEMPLOYMENT_SHIFT} * fade ELSE 0.0 END, u_now FROM paths
            UNION ALL SELECT 'downside', t, down_h, down_u * fade, u_now FROM paths
        )
        SELECT l.scenario, l.t::BIGINT AS months_ahead, l.hpi_factor, l.chg AS unemployment_change,
               l.u_now + l.chg AS unemployment_level, w.weight
        FROM long l JOIN ({weights}) w USING (scenario)
    """


def cure_linear_pit_sql(terms: dict[str, float]) -> str:
    # Stage 1 cure model linear predictor of Module 3 at the snapshot's current drivers (unstressed, as for PIT LGD)
    # Same term mapping as step 3.3's point-in-time P(no cure): current known-at LTV, months behind, era, occupancy, purpose
    term_sql = {
        "ltv_ratio": "(COALESCE(b.current_ltv_known, 0.0)::DOUBLE / 100.0)",
        "months_behind_at_default": "COALESCE(b.months_behind, 0)::DOUBLE",
        "is_restructuring": "0.0",
        "hpi_chg_12m": "COALESCE(hchg.hpi_chg_12m, 0.0)",
        "era_crisis": "(YEAR(b.snapshot_month) BETWEEN 2007 AND 2009)::DOUBLE",
        "era_pandemic": "(YEAR(b.snapshot_month) IN (2020, 2021))::DOUBLE",
        "era_boom": "(YEAR(b.snapshot_month) BETWEEN 2004 AND 2006)::DOUBLE",
        "era_early2000s": "(YEAR(b.snapshot_month) BETWEEN 2000 AND 2003)::DOUBLE",
        "occ_I": "(b.occupancy = 'investor')::DOUBLE",
        "occ_S": "(b.occupancy = 'second home')::DOUBLE",
        "purp_C": "(b.loan_purpose = 'cash-out refinance')::DOUBLE",
        "purp_R": "(b.loan_purpose = 'rate-term refinance')::DOUBLE",
    }
    if "intercept" not in terms:
        raise ValueError("lgd_model_terms has no kept intercept for stage1_cure")
    parts = [repr(float(terms["intercept"]))]
    for name, coef in terms.items():
        if name == "intercept":
            continue
        if name not in term_sql:
            raise ValueError(f"Unsupported stage1_cure term in lgd_model_terms: {name}")
        parts.append(f"({repr(float(coef))} * {term_sql[name]})")
    return " + ".join(parts)


def build_input_tables(con) -> None:
    # forward_lgd_inputs and forward_ead_inputs for every staged loan of every snapshot
    # Module 3 components (lgd_components, cure model, loan_ead); Stage 3 uses the drawn balance as EAD (EAD ratio 1)
    terms = dict(con.execute(
        "SELECT term, coefficient FROM lgd_model_terms WHERE stage = 'stage1_cure' AND kept"
    ).fetchall())
    used = dict(con.execute(
        "SELECT parameter, BOOL_AND(segment <> 'pooled') FROM lgd_components "
        "WHERE parameter IN ('forced_sale_discount', 'costs_over_ead') AND used_for_scoring GROUP BY 1"
    ).fetchall())
    fsd_seg = "b.occupancy" if used.get("forced_sale_discount") else "'pooled'"
    cost_seg = "b.occupancy" if used.get("costs_over_ead") else "'pooled'"
    eta = cure_linear_pit_sql(terms)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE forward_lgd_inputs AS
        WITH snaps AS (SELECT DISTINCT snapshot_month FROM ifrs9_stages),
        state_hpi_chg AS (
            SELECT h1.state, s.snapshot_month,
                   (h1.house_price_index_known_sa / NULLIF(h13.house_price_index_known_sa, 0.0) - 1.0)::DOUBLE AS hpi_chg_12m
            FROM snaps s
            JOIN state_house_prices_monthly h1 ON h1.period = s.snapshot_month - INTERVAL 1 MONTH
            LEFT JOIN state_house_prices_monthly h13
              ON h13.state = h1.state AND h13.period = s.snapshot_month - INTERVAL 13 MONTH
        ),
        idx_states AS (SELECT DISTINCT state FROM state_house_prices_monthly),
        base AS (
            SELECT s.snapshot_month, s.loan_id, s.stage,
                   CASE WHEN b.balance > 0.0 AND b.current_ltv_known > 0.0
                        THEN 100.0 * b.balance::DOUBLE / b.current_ltv_known::DOUBLE ELSE 0.0 END AS property_value_now,
                   1.0 - 1.0 / (1.0 + EXP(-GREATEST(LEAST({eta}, 500.0), -500.0))) AS p_no_cure,
                   fsd.value AS forced_sale_discount,
                   cst.value AS costs_over_ead,
                   CASE WHEN s.stage = 3 THEN GREATEST(b.balance::DOUBLE, 0.0) ELSE e.ifrs9_ead::DOUBLE END AS ead_now
            FROM ifrs9_stages s
            JOIN book_snapshots b ON b.snapshot_month = s.snapshot_month AND b.loan_id = s.loan_id
            LEFT JOIN loan_ead e ON e.snapshot_month = s.snapshot_month AND e.loan_id = s.loan_id
            LEFT JOIN idx_states ist ON ist.state = b.property_state
            LEFT JOIN state_hpi_chg hchg ON hchg.state = COALESCE(ist.state, 'US') AND hchg.snapshot_month = b.snapshot_month
            LEFT JOIN lgd_components fsd
              ON fsd.parameter = 'forced_sale_discount' AND fsd.used_for_scoring AND fsd.segment = {fsd_seg}
            LEFT JOIN lgd_components cst
              ON cst.parameter = 'costs_over_ead' AND cst.used_for_scoring AND cst.segment = {cost_seg}
        )
        SELECT snapshot_month, loan_id, stage, property_value_now, p_no_cure, forced_sale_discount, costs_over_ead, ead_now,
               {ecl_common.forward_lgd_sql('p_no_cure', 'property_value_now', '1.0', 'forced_sale_discount',
                                           'costs_over_ead', 'ead_now')} AS pit_lgd_now
        FROM base
        ORDER BY snapshot_month, loan_id
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE forward_ead_inputs AS
        SELECT s.snapshot_month, s.loan_id, s.stage,
               GREATEST(b.balance::DOUBLE, 0.0) AS balance,
               COALESCE(b.note_rate, 0.0)::DOUBLE AS note_rate,
               COALESCE(b.remaining_term, GREATEST(l.loan_term - b.months_on_book, 12))::INTEGER AS remaining_term,
               b.remaining_term IS NULL AS term_from_original,
               CASE WHEN s.stage = 3 OR b.balance <= 0.0 THEN 1.0 ELSE e.ifrs9_ead::DOUBLE / b.balance::DOUBLE END AS ead_ratio
        FROM ifrs9_stages s
        JOIN book_snapshots b ON b.snapshot_month = s.snapshot_month AND b.loan_id = s.loan_id
        JOIN loans_clean l ON l.loan_id = s.loan_id
        LEFT JOIN loan_ead e ON e.snapshot_month = s.snapshot_month AND e.loan_id = s.loan_id
        ORDER BY s.snapshot_month, s.loan_id
        """
    )


def forward_grid_sql(months: tuple[int, ...]) -> str:
    # Forward LGD and EAD for every staged loan, scenario and a set of check months (those within the remaining term)
    # Reuses the ecl_common SQL expressions that 4.4 will use for the full monthly path
    ead_t = f"{ecl_common.scheduled_balance_sql('e.balance', 'e.note_rate', 'e.remaining_term', 'c.months_ahead')} * e.ead_ratio"
    lgd_t = ecl_common.forward_lgd_sql("l.p_no_cure", "l.property_value_now", "c.hpi_factor", "l.forced_sale_discount",
                                       "l.costs_over_ead", ead_t)
    return f"""
        SELECT l.snapshot_month, l.loan_id, c.scenario, c.months_ahead, e.remaining_term,
               {ecl_common.scheduled_balance_sql('e.balance', 'e.note_rate', 'e.remaining_term', 'c.months_ahead')} AS scheduled_balance,
               {ead_t} AS ead_t, {lgd_t} AS lgd_t
        FROM forward_lgd_inputs l
        JOIN forward_ead_inputs e USING (snapshot_month, loan_id)
        JOIN ecl_scenarios c ON c.months_ahead IN {months}
    """


def run_checks(con, checks: Checks, scen: pd.DataFrame, dev_cut: date, cut_date: date) -> None:
    # Known answers, scenario recompute, keys, month-0 LGD vs Module 3, LGD bounds and ordering, balance schedule
    # Each compares the stored inputs with a separate calculation from source tables
    for name, ok, detail in ecl_common.run_self_tests():
        checks.add(name, ok, detail)

    w = con.execute("SELECT scenario, SUM(weight) / COUNT(*), COUNT(*) FROM ecl_scenarios GROUP BY 1").fetchall()
    total = sum(r[1] for r in w)
    checks.add("scenario_weights_sum_to_1", abs(total - 1.0) < 1e-12 and all(r[2] == HORIZON_MONTHS + 1 for r in w),
               f"weights={ {r[0]: r[1] for r in w} }, sum={total:.12f}, months per scenario={sorted({r[2] for r in w})}")

    cols = ["hpi_factor", "unemployment_change", "unemployment_level", "weight"]
    check_close_to_recompute(con, checks, "scenario_paths_second_way_recompute",
                             "SELECT * FROM ecl_scenarios", scenario_recompute_sql(dev_cut, cut_date),
                             ["scenario", "months_ahead"], cols, tolerance=1e-12)

    for table in ("forward_lgd_inputs", "forward_ead_inputs"):
        k = con.execute(
            f"""
            SELECT (SELECT COUNT(*) FROM {table}), (SELECT COUNT(*) FROM ifrs9_stages),
                   (SELECT COUNT(*) FROM (SELECT 1 FROM {table} GROUP BY snapshot_month, loan_id HAVING COUNT(*) > 1)),
                   (SELECT COUNT(*) FROM ifrs9_stages s ANTI JOIN {table} t USING (snapshot_month, loan_id)),
                   (SELECT COUNT(*) FROM {table} t ANTI JOIN ifrs9_stages s USING (snapshot_month, loan_id)),
                   (SELECT COUNT(*) FROM {table} t JOIN ifrs9_stages s USING (snapshot_month, loan_id) WHERE t.stage <> s.stage)
            """
        ).fetchone()
        checks.add(f"{table}_keys_match_ifrs9_stages", k[0] == k[1] and k[2:] == (0, 0, 0, 0),
                   f"rows={k[0]:,}, ifrs9_stages={k[1]:,}, dup_keys={k[2]}, missing={k[3]}, extra={k[4]}, stage_mismatch={k[5]}")

    n = con.execute(
        """
        SELECT COUNT(*) FILTER (WHERE p_no_cure IS NULL OR forced_sale_discount IS NULL OR costs_over_ead IS NULL
                                OR ead_now IS NULL OR property_value_now IS NULL),
               COUNT(*) FILTER (WHERE NOT p_no_cure BETWEEN 0 AND 1 OR NOT pit_lgd_now BETWEEN 0 AND 1 OR ead_now < 0)
        FROM forward_lgd_inputs
        """
    ).fetchone()
    e = con.execute(
        "SELECT COUNT(*) FILTER (WHERE ead_ratio IS NULL OR note_rate < 0 OR remaining_term < 1 OR ead_ratio < 1.0 - 1e-12) "
        "FROM forward_ead_inputs"
    ).fetchone()[0]
    checks.add("forward_inputs_complete_and_in_range", n == (0, 0) and e == 0,
               f"lgd_inputs_null={n[0]}, lgd_out_of_range={n[1]}, ead_inputs_bad={e}")

    m0 = con.execute(
        f"""
        WITH g AS ({forward_grid_sql((0,))})
        SELECT (SELECT COUNT(*) FROM loan_lgd), COUNT(*), COUNT(DISTINCT (g.snapshot_month, g.loan_id)),
               MAX(ABS(g.lgd_t - m.pit_lgd)), COUNT(*) FILTER (WHERE ABS(g.lgd_t - m.pit_lgd) > 1e-9),
               MAX(ABS(g.ead_t - m.ifrs9_ead))
        FROM g JOIN loan_lgd m USING (snapshot_month, loan_id)
        """
    ).fetchone()
    checks.add("forward_lgd_month_0_equals_module_3_pit_lgd",
               m0[2] == m0[0] and m0[1] == 3 * m0[0] and m0[4] == 0 and m0[5] < 1e-6,
               f"loan_lgd rows={m0[0]:,}, matched loans={m0[2]:,} x 3 scenarios, max_lgd_diff={m0[3]:.2e}, "
               f"outside_1e-9={m0[4]}, max_ead_diff={m0[5]:.2e}")

    b = con.execute(
        f"""
        WITH g AS ({forward_grid_sql(CHECK_MONTHS)} WHERE c.months_ahead <= e.remaining_term)
        SELECT COUNT(*), COUNT(*) FILTER (WHERE NOT lgd_t BETWEEN 0 AND 1 OR lgd_t IS NULL),
               COUNT(*) FILTER (WHERE ead_t < 0 OR ead_t IS NULL)
        FROM g
        """
    ).fetchone()
    checks.add("forward_lgd_in_0_1_and_ead_non_negative", b[1] == 0 and b[2] == 0,
               f"loan-scenario-months checked={b[0]:,} (months {CHECK_MONTHS} within term), lgd_outside={b[1]}, negative_ead={b[2]}")

    o = con.execute(
        f"""
        WITH g AS ({forward_grid_sql((12,))} WHERE c.months_ahead <= e.remaining_term),
        p AS (
            SELECT snapshot_month, loan_id,
                   MAX(lgd_t) FILTER (WHERE scenario = 'downside') AS downside,
                   MAX(lgd_t) FILTER (WHERE scenario = 'base') AS base,
                   MAX(lgd_t) FILTER (WHERE scenario = 'upside') AS upside
            FROM g GROUP BY 1, 2
        )
        SELECT COUNT(*), COUNT(*) FILTER (WHERE downside < base - 1e-12 OR base < upside - 1e-12),
               AVG(downside), AVG(base), AVG(upside)
        FROM p
        """
    ).fetchone()
    checks.add("month_12_lgd_downside_ge_base_ge_upside", o[1] == 0,
               f"loans={o[0]:,}, order_broken={o[1]}, mean LGD downside={o[2]:.3%}, base={o[3]:.3%}, upside={o[4]:.3%}")

    s = con.execute(
        f"""
        WITH g AS (
            SELECT e.snapshot_month, e.loan_id, e.balance, t.t,
                   {ecl_common.scheduled_balance_sql('e.balance', 'e.note_rate', 'e.remaining_term', 't.t')} AS bal
            FROM forward_ead_inputs e,
                 (SELECT UNNEST([0, 1, 12, 60, 120, 240]) AS t) t
            WHERE t.t < e.remaining_term
            UNION ALL
            SELECT snapshot_month, loan_id, balance, remaining_term - 1,
                   {ecl_common.scheduled_balance_sql('balance', 'note_rate', 'remaining_term', 'remaining_term - 1')}
            FROM forward_ead_inputs
            UNION ALL
            SELECT snapshot_month, loan_id, balance, remaining_term,
                   {ecl_common.scheduled_balance_sql('balance', 'note_rate', 'remaining_term', 'remaining_term')}
            FROM forward_ead_inputs
        ),
        d AS (SELECT *, bal - LAG(bal) OVER (PARTITION BY snapshot_month, loan_id ORDER BY t) AS step FROM g)
        SELECT COUNT(DISTINCT (snapshot_month, loan_id)),
               COUNT(*) FILTER (WHERE t = 0 AND ABS(bal - balance) > 1e-6),
               COUNT(*) FILTER (WHERE step > 1e-9)
        FROM d
        """
    ).fetchone()
    at_maturity = con.execute(
        f"SELECT MAX(ABS({ecl_common.scheduled_balance_sql('balance', 'note_rate', 'remaining_term', 'remaining_term')})) "
        "FROM forward_ead_inputs"
    ).fetchone()[0]
    checks.add("scheduled_balance_starts_at_balance_never_rises_and_ends_at_0",
               s[1] == 0 and s[2] == 0 and at_maturity == 0.0,
               f"loans={s[0]:,}, start_mismatch={s[1]}, rises={s[2]}, max_balance_at_maturity={at_maturity}")


def plot_scenarios(scen: pd.DataFrame, output_dir: Path, sample: bool) -> Path:
    # House price and unemployment paths by scenario over the first 10 years
    # Two panels with direct labels at the right end of each line
    colours = {"base": "#2d3748", "upside": "#2f855a", "downside": "#c53030"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    s = scen[scen.months_ahead <= 120]
    for sc, colour in colours.items():
        g = s[s.scenario == sc]
        w = SCENARIO_WEIGHTS[sc]
        axes[0].plot(g.months_ahead, g.hpi_factor, color=colour, lw=2)
        axes[0].annotate(f"{sc} ({w:.0%})", (120, g.hpi_factor.iloc[-1]), color=colour, xytext=(4, 0),
                         textcoords="offset points", va="center", fontsize=9)
        axes[1].plot(g.months_ahead, g.unemployment_level, color=colour, lw=2)
        # Unemployment lines meet after the reversion, so each is labelled where it stands apart
        at = {"base": 100, "upside": 30, "downside": int(g.loc[g.unemployment_level.idxmax(), "months_ahead"])}[sc]
        level = float(g.loc[g.months_ahead == at, "unemployment_level"].iloc[0])
        axes[1].annotate(sc, (at, level), color=colour, xytext=(0, 6),
                         textcoords="offset points", ha="center", fontsize=9)
    trough = scen[scen.scenario == "downside"].hpi_factor.min()
    peak_u = scen[scen.scenario == "downside"].unemployment_level.max()
    axes[0].set_title("House price index vs today", loc="left", fontsize=10)
    axes[1].set_title("Unemployment rate (%)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xlabel("Months ahead")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, 140)
    fig.suptitle(
        f"Downside scenario: house prices fall {1 - trough:.0%} and unemployment peaks at {peak_u:.1f}%\n"
        f"IFRS 9 forward-looking scenarios from the data cut, weights 50/25/25 ({'sample' if sample else 'full'} database)",
        x=0.01, ha="left", fontsize=12,
    )
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    path = output_dir / "scenario_paths.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    # Build ecl_scenarios, forward_lgd_inputs and forward_ead_inputs, run every check, commit, then write outputs
    # All tables are single set-based queries, so everything sits in one transaction
    args = parse_args()
    checks = Checks()
    cut_date = ecl_common.parse_month(settings()["data"]["data_cut_month"])
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")

    con = connect(sample=args.sample, read_only=False)
    try:
        dev_cut = to_date(con.execute("SELECT MAX(snapshot_month) FROM model_sample_pd WHERE split = 'train'").fetchone()[0])
        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            scen = build_scenarios(con, dev_cut, cut_date)
            con.execute("CREATE OR REPLACE TABLE ecl_scenarios AS SELECT * FROM scen ORDER BY scenario, months_ahead")
            build_input_tables(con)
            a = scen.attrs
            print(
                f"Database: {'sample' if args.sample else 'full'}; base house price growth {a['growth']:.2%} a year "
                f"(2000-01 to {dev_cut:%Y-%m}), upside +{a['sd']:.2%} (sd of {a['years']} annual growths) for "
                f"{UPSIDE_MONTHS} months, downside from the {a['peak']:%Y-%m} peak, unemployment now {a['unemp_now']:.1f}%"
            )
            ctrl = con.execute(
                "SELECT COUNT(*), AVG(pit_lgd_now) FILTER (WHERE stage < 3), AVG(pit_lgd_now) FILTER (WHERE stage = 3) "
                "FROM forward_lgd_inputs"
            ).fetchone()
            print(f"forward inputs rows={ctrl[0]:,}; mean PIT LGD now Stage 1/2={ctrl[1]:.3%}, Stage 3={ctrl[2]:.3%}")
            run_checks(con, checks, scen, dev_cut, cut_date)
            checks.finish()
            record_run(con, "4.3", Path(__file__).name, args.sample, checks)
            print(f"record_run: step=4.3 script={Path(__file__).name} db={'sample' if args.sample else 'full'} "
                  f"checks={checks.passed}/{checks.total} warnings={checks.warnings}")
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")

        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "ecl_scenarios.csv"
        scen.to_csv(csv_path, index=False)
        for path in (csv_path, plot_scenarios(scen, output_dir, args.sample)):
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
