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
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

import ecl_common
from residential_mortgages.shared import Checks, check_close_to_recompute, connect, record_run, settings

# Scenario names in column order, checking parameters and the Module 3 comparison gate
# The weights themselves live in ecl_scenarios (step 4.3)
SCENARIOS = ("base", "upside", "downside")
PYTHON_SPOT_CAP = 2_000
PYTHON_CHUNK = 20_000
RELATIVE_TOLERANCE = 1e-9
MODULE3_GAP_WARN = 0.50
MACRO_TERM_SCENARIO_VALUE = {
    "state_hpi_change_12m": "hpi_factor - 1.0",
    "unemployment_change_12m": "unemployment_change",
}
STAGING_TABLES = ("stage_pd_coefficients", "stage_ecl_rows", "stage_newton", "stage_scenario_multiplier", "stage_ecl_paths")


def parse_args() -> argparse.Namespace:
    # Choose whether to compute scenario-weighted ECL on the sample or full database
    # Configure an ArgumentParser accepting the standard --sample flag
    parser = argparse.ArgumentParser(description="Step 4.4 scenario-weighted ECL")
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


def scenario_logit_shifts(con) -> dict[str, float]:
    # Shift of the 12-month PIT PD log-odds under each scenario, from the Module 2 PIT model's kept economic terms
    # shift = sum of coefficient x (scenario 12-month change - base 12-month change); base is 0, so base PD = PIT PD
    terms = con.execute(
        "SELECT term, coefficient FROM pit_pd_model WHERE model = 'with_economy' AND kept "
        "AND term NOT IN ('intercept', 'score_logodds')"
    ).fetchall()
    shifts = {}
    for sc in SCENARIOS:
        total = 0.0
        for term, coef in terms:
            if term not in MACRO_TERM_SCENARIO_VALUE:
                raise ValueError(f"No scenario mapping for PIT model term {term}")
            expr = MACRO_TERM_SCENARIO_VALUE[term]
            x_s, x_b = con.execute(
                f"SELECT MAX({expr}) FILTER (WHERE scenario = '{sc}'), MAX({expr}) FILTER (WHERE scenario = 'base') "
                "FROM ecl_scenarios WHERE months_ahead = 12"
            ).fetchone()
            total += float(coef) * (x_s - x_b)
        shifts[sc] = total
    return shifts


def stage_rows(con, shifts: dict[str, float]) -> None:
    # Every staged loan with segment, age, expected life, PIT PD and the 12-month PD under each scenario
    # Score-only fallback rows (no economy in the PIT PD) keep the PIT PD in every scenario
    targets = ",\n".join(
        f"CASE WHEN p.used_score_only_fallback OR l.stage = 3 THEN l.pit_pd_12m "
        f"ELSE 1.0 / (1.0 + EXP(-(LN(l.pit_pd_12m / (1.0 - l.pit_pd_12m)) + {shifts[sc]!r}))) END AS pd_12m_{sc}"
        for sc in SCENARIOS
    )
    con.execute(
        f"""
        CREATE TABLE stage_ecl_rows AS
        SELECT l.snapshot_month, l.loan_id, l.stage, l.segment, l.months_on_book AS age, l.expected_life_months AS life,
               l.pit_pd_12m, {targets}
        FROM lifetime_pd l
        LEFT JOIN pit_pd p ON p.snapshot_month = l.snapshot_month AND p.loan_id = l.loan_id
        """
    )


def ecl_path_sql(snap: date, cap: float) -> str:
    # Monthly ECL contributions of every performing loan of one snapshot under the three scenarios, summed per loan
    # marginal PD(t) x LGD_t x EAD at the start of month t x (1 + r/12)^-t; 12-month sum to min(12, life), lifetime sum to life
    # shortcut: one row per loan per future month (about 250 per loan) is fine on the sample but heavy on a full
    # snapshot of ~20 million loans; if the full run is too slow, split each snapshot by acquisition quarter
    ead_prev = f"({ecl_common.scheduled_balance_sql('balance', 'note_rate', 'remaining_term', 't - 1')} * ead_ratio)"
    hazards = ",\n".join(
        f"LEAST(m_{sc} * hdb, {cap} * (1.0 - hp)) AS hd_{sc}" for sc in SCENARIOS
    )
    surv = ",\n".join(
        f"EXP(SUM(LN(1.0 - hd_{sc} - hp)) OVER w - LN(1.0 - hd_{sc} - hp)) AS s_{sc}" for sc in SCENARIOS
    )
    contrib = ",\n".join(
        f"s_{sc} * hd_{sc} * "
        + ecl_common.forward_lgd_sql("p_no_cure", "pv", f"f_{sc}", "fsd", "cost", "ead_prev")
        + f" * ead_prev * df AS c_{sc}"
        for sc in SCENARIOS
    )
    sums = ",\n".join(
        f"SUM(c_{sc}) FILTER (WHERE t <= LEAST(12, life)) AS ecl_12m_{sc}, SUM(c_{sc}) AS ecl_lifetime_{sc}"
        for sc in SCENARIOS
    )
    mults = ", ".join(f"m{sc}.m AS m_{sc}" for sc in SCENARIOS)
    mjoins = "\n".join(
        f"JOIN stage_scenario_multiplier m{sc} ON m{sc}.snapshot_month = r.snapshot_month AND m{sc}.loan_id = r.loan_id "
        f"AND m{sc}.scenario = '{sc}'"
        for sc in SCENARIOS
    )
    factors = ", ".join(f"c{sc}.hpi_factor AS f_{sc}" for sc in SCENARIOS)
    fjoins = "\n".join(
        f"JOIN ecl_scenarios c{sc} ON c{sc}.scenario = '{sc}' AND c{sc}.months_ahead = g.t" for sc in SCENARIOS
    )
    return f"""
        WITH l AS (
            SELECT r.snapshot_month, r.loan_id, r.segment, r.age, r.life, {mults},
                   i.p_no_cure, i.property_value_now AS pv, i.forced_sale_discount AS fsd, i.costs_over_ead AS cost,
                   e.balance, e.note_rate, e.remaining_term, e.ead_ratio
            FROM stage_ecl_rows r
            {mjoins}
            JOIN forward_lgd_inputs i ON i.snapshot_month = r.snapshot_month AND i.loan_id = r.loan_id
            JOIN forward_ead_inputs e ON e.snapshot_month = r.snapshot_month AND e.loan_id = r.loan_id
            WHERE r.snapshot_month = DATE '{snap}' AND r.stage < 3
        ),
        g AS (
            SELECT l.*, t.t, c.default_hazard AS hdb, c.prepayment_hazard AS hp
            FROM l, range(1, l.life + 1) t(t), lifetime_pd_curve c
            WHERE c.segment = l.segment AND c.months_on_book = l.age + t.t
        ),
        h AS (
            SELECT g.*, {hazards}, {factors}, {ead_prev} AS ead_prev,
                   POWER(1.0 + GREATEST(note_rate, 0.0) / 1200.0, -t) AS df
            FROM g
            {fjoins}
        ),
        s AS (
            SELECT *, {surv}
            FROM h
            WINDOW w AS (PARTITION BY loan_id ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        ),
        c AS (SELECT snapshot_month, loan_id, t, life, {contrib} FROM s)
        SELECT snapshot_month, loan_id, {sums}
        FROM c
        GROUP BY 1, 2
    """


def stage_scenario_ecl(con) -> list[date]:
    # Solve the scenario multipliers and sum each loan's monthly ECL, one snapshot at a time, in autocommit
    # Base uses the 4.2 multiplier (base PD = PIT PD); upside and downside are solved with the shared Newton solver
    curve = con.execute("SELECT * FROM lifetime_pd_curve").df()
    coef = ecl_common.pd_coefficients_frame(curve, int(curve.months_on_book.max()))
    con.execute("CREATE TABLE stage_pd_coefficients AS SELECT * FROM coef")
    con.execute(
        "CREATE TABLE stage_scenario_multiplier (snapshot_month DATE, loan_id VARCHAR, scenario VARCHAR, "
        "target DOUBLE, m DOUBLE, capped BOOLEAN, final_residual DOUBLE)"
    )
    cols = ", ".join(f"ecl_12m_{sc} DOUBLE, ecl_lifetime_{sc} DOUBLE" for sc in SCENARIOS)
    con.execute(f"CREATE TABLE stage_ecl_paths (snapshot_month DATE, loan_id VARCHAR, {cols})")
    snaps = [to_date(r[0]) for r in con.execute("SELECT DISTINCT snapshot_month FROM stage_ecl_rows ORDER BY 1").fetchall()]
    for snap in snaps:
        con.execute(
            f"""
            INSERT INTO stage_scenario_multiplier
            SELECT snapshot_month, loan_id, 'base', pit_pd_12m, multiplier, multiplier_capped, final_residual
            FROM loan_pd_multiplier WHERE snapshot_month = DATE '{snap}'
            """
        )
        for sc in SCENARIOS[1:]:
            ecl_common.solve_pd_multipliers(
                con,
                f"SELECT loan_id, segment, age, pd_12m_{sc} AS target FROM stage_ecl_rows "
                f"WHERE snapshot_month = DATE '{snap}' AND stage < 3",
                "stage_pd_coefficients",
            )
            con.execute(
                f"INSERT INTO stage_scenario_multiplier SELECT DATE '{snap}', loan_id, '{sc}', target, m, m >= m_cap, resid "
                "FROM stage_newton"
            )
        con.execute(f"INSERT INTO stage_ecl_paths {ecl_path_sql(snap, ecl_common.HAZARD_CAP_SHARE)}")
    con.execute("DROP TABLE IF EXISTS stage_newton")
    return snaps


def promote_tables(con) -> None:
    # ecl_by_loan, ecl_summary and ecl_scenario_summary from the staged rows, inside the transaction
    # Stage 1 takes the 12-month ECL, Stage 2 the lifetime ECL; Stage 3 = PIT LGD now x EAD now in every scenario
    weights = dict(con.execute("SELECT scenario, MAX(weight) FROM ecl_scenarios GROUP BY 1").fetchall())
    per_sc = ",\n".join(
        f"CASE WHEN r.stage = 3 THEN i.pit_lgd_now * i.ead_now ELSE p.ecl_12m_{sc} END AS ecl_12m_{sc},\n"
        f"CASE WHEN r.stage = 3 THEN i.pit_lgd_now * i.ead_now ELSE p.ecl_lifetime_{sc} END AS ecl_lifetime_{sc}"
        for sc in SCENARIOS
    )
    chosen = ",\n".join(
        f"CASE WHEN stage = 1 THEN ecl_12m_{sc} ELSE ecl_lifetime_{sc} END AS ecl_{sc}" for sc in SCENARIOS
    )
    w = lambda pre: " + ".join(f"{weights[sc]!r} * {pre}{sc}" for sc in SCENARIOS)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE ecl_by_loan AS
        WITH x AS (
            SELECT r.snapshot_month, r.loan_id, r.stage, e.balance AS gross_carrying_amount, i.ead_now,
                   {', '.join(f'r.pd_12m_{sc}' for sc in SCENARIOS)},
                   {per_sc}
            FROM stage_ecl_rows r
            JOIN forward_lgd_inputs i ON i.snapshot_month = r.snapshot_month AND i.loan_id = r.loan_id
            JOIN forward_ead_inputs e ON e.snapshot_month = r.snapshot_month AND e.loan_id = r.loan_id
            LEFT JOIN stage_ecl_paths p ON p.snapshot_month = r.snapshot_month AND p.loan_id = r.loan_id
        ),
        y AS (SELECT *, {chosen} FROM x)
        SELECT *, {w('ecl_')} AS ecl_weighted, {w('ecl_12m_')} AS ecl_12m_weighted,
               {w('ecl_lifetime_')} AS ecl_lifetime_weighted, {w('ecl_')} - ecl_base AS nonlinearity
        FROM y
        ORDER BY snapshot_month, loan_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE ecl_summary AS
        SELECT snapshot_month, stage, COUNT(*) AS loans, SUM(gross_carrying_amount) AS gross_carrying_amount,
               SUM(ecl_weighted) AS ecl, SUM(ecl_weighted) / NULLIF(SUM(gross_carrying_amount), 0) AS coverage_ratio
        FROM ecl_by_loan GROUP BY 1, 2 ORDER BY 1, 2
        """
    )
    rows = " UNION ALL ".join(
        f"SELECT snapshot_month, '{sc}' AS scenario, {weights[sc]!r} AS weight, ecl_{sc} AS ecl, stage FROM ecl_by_loan"
        for sc in SCENARIOS
    ) + " UNION ALL SELECT snapshot_month, 'weighted', 1.0, ecl_weighted, stage FROM ecl_by_loan"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE ecl_scenario_summary AS
        SELECT snapshot_month, scenario, MAX(weight) AS weight, SUM(ecl) AS ecl,
               SUM(ecl) FILTER (WHERE stage = 1) AS ecl_stage1, SUM(ecl) FILTER (WHERE stage = 2) AS ecl_stage2,
               SUM(ecl) FILTER (WHERE stage = 3) AS ecl_stage3
        FROM ({rows}) GROUP BY 1, 2 ORDER BY 1, 2
        """
    )


def python_recompute(con, sample: bool) -> tuple[int, float]:
    # Month-by-month ECL in numpy for every performing loan on the sample (hash-random 2,000 on full)
    # Same inputs as SQL but a separate calculation: gathered hazards, cumulative products, annuity and LGD formulas
    limit = "" if sample else f"ORDER BY HASH(r.loan_id, r.snapshot_month) LIMIT {PYTHON_SPOT_CAP}"
    df = con.execute(
        f"""
        SELECT r.segment, r.age, r.life, e.balance, e.note_rate, e.remaining_term, e.ead_ratio,
               i.p_no_cure, i.property_value_now AS pv, i.forced_sale_discount AS fsd, i.costs_over_ead AS cost,
               {', '.join(f'(SELECT m FROM stage_scenario_multiplier m WHERE m.snapshot_month = r.snapshot_month AND m.loan_id = r.loan_id AND m.scenario = {sc!r}) AS m_{sc}' for sc in SCENARIOS)},
               {', '.join(f'b.ecl_12m_{sc}, b.ecl_lifetime_{sc}' for sc in SCENARIOS)}
        FROM stage_ecl_rows r
        JOIN forward_lgd_inputs i USING (snapshot_month, loan_id)
        JOIN forward_ead_inputs e USING (snapshot_month, loan_id)
        JOIN ecl_by_loan b USING (snapshot_month, loan_id)
        WHERE r.stage < 3 {limit}
        """
    ).df()
    curve = con.execute("SELECT segment, months_on_book, default_hazard, prepayment_hazard FROM lifetime_pd_curve "
                        "ORDER BY segment, months_on_book").df()
    segs = sorted(curve.segment.unique())
    h_d = np.stack([curve[curve.segment == s].default_hazard.to_numpy() for s in segs])
    h_p = np.stack([curve[curve.segment == s].prepayment_hazard.to_numpy() for s in segs])
    fac = {sc: con.execute(f"SELECT hpi_factor FROM ecl_scenarios WHERE scenario = '{sc}' ORDER BY months_ahead").df()
           .hpi_factor.to_numpy() for sc in SCENARIOS}
    worst = 0.0
    for start in range(0, len(df), PYTHON_CHUNK):
        d = df.iloc[start : start + PYTHON_CHUNK]
        life = d.life.to_numpy()
        t = np.arange(1, life.max() + 1)[None, :]
        live = t <= life[:, None]
        seg = np.searchsorted(segs, d.segment.to_numpy())[:, None]
        idx = np.minimum(d.age.to_numpy()[:, None] + t, h_d.shape[1] - 1)
        hdb, hp = h_d[seg, idx], h_p[seg, idx]
        r = np.maximum(d.note_rate.to_numpy(), 0.0)[:, None] / 1200.0
        n = d.remaining_term.to_numpy()[:, None].astype(float)
        bal = d.balance.to_numpy()[:, None]
        k = t - 1
        gr = 1.0 + r
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sched = np.where(r == 0, bal * (1.0 - k / n), bal * (gr**n - gr**k) / (gr**n - 1.0))
        ead = np.where(k >= n, 0.0, sched) * d.ead_ratio.to_numpy()[:, None]
        disc = gr ** (-t.astype(float))
        for sc in SCENARIOS:
            hd = np.minimum(d[f"m_{sc}"].to_numpy()[:, None] * hdb, ecl_common.HAZARD_CAP_SHARE * (1.0 - hp))
            hd, hpm = np.where(live, hd, 0.0), np.where(live, hp, 0.0)
            s_prev = np.concatenate([np.ones((len(d), 1)), np.cumprod(1.0 - hd - hpm, axis=1)[:, :-1]], axis=1)
            f = fac[sc][np.minimum(t, len(fac[sc]) - 1)]
            with np.errstate(divide="ignore", invalid="ignore"):
                sev = 1.0 - d.pv.to_numpy()[:, None] * f * (1.0 - d.fsd.to_numpy()[:, None]) / ead + d.cost.to_numpy()[:, None]
                lgd = np.where(ead <= 0, 0.0, np.clip(d.p_no_cure.to_numpy()[:, None] * np.maximum(sev, 0.0), 0.0, 1.0))
            c = np.where(live, s_prev * hd * lgd * ead * disc, 0.0)
            e12 = np.where(t <= np.minimum(12, life)[:, None], c, 0.0).sum(axis=1)
            elt = c.sum(axis=1)
            for mine, stored in ((e12, d[f"ecl_12m_{sc}"].to_numpy()), (elt, d[f"ecl_lifetime_{sc}"].to_numpy())):
                worst = max(worst, float(np.max(np.abs(mine - stored) / np.maximum(np.abs(stored), 1e-6))))
    return len(df), worst


def run_checks(con, checks: Checks, sample: bool, latest_dec: date) -> None:
    # Keys, bounds, stage rules, ordering, Python month-by-month recompute, summaries and the Module 3 comparison
    # Each recomputes from source tables or by a separate calculation
    for name, ok, detail in ecl_common.run_self_tests():
        checks.add(name, ok, detail)

    k = con.execute(
        """
        SELECT (SELECT COUNT(*) FROM ecl_by_loan), (SELECT COUNT(*) FROM ifrs9_stages),
               (SELECT COUNT(*) FROM (SELECT 1 FROM ecl_by_loan GROUP BY snapshot_month, loan_id HAVING COUNT(*) > 1)),
               (SELECT COUNT(*) FROM ifrs9_stages s ANTI JOIN ecl_by_loan e USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM ecl_by_loan e ANTI JOIN ifrs9_stages s USING (snapshot_month, loan_id)),
               (SELECT COUNT(*) FROM ecl_by_loan e JOIN ifrs9_stages s USING (snapshot_month, loan_id) WHERE e.stage <> s.stage)
        """
    ).fetchone()
    checks.add("every_staged_loan_has_one_ecl_row", k[0] == k[1] and k[2:] == (0, 0, 0, 0),
               f"ecl_by_loan={k[0]:,}, ifrs9_stages={k[1]:,}, dup_keys={k[2]}, missing={k[3]}, extra={k[4]}, stage_mismatch={k[5]}")

    m = con.execute(
        "SELECT COUNT(*), COUNT(*) FILTER (WHERE capped), MAX(ABS(final_residual)), "
        "COUNT(*) FILTER (WHERE m IS NULL OR m <= 0) FROM stage_scenario_multiplier"
    ).fetchone()
    checks.add("scenario_multipliers_solved", m[1] == 0 and m[3] == 0 and (m[2] or 0) < 1e-9,
               f"loan-scenario multipliers={m[0]:,}, capped={m[1]}, max_residual={m[2] or 0:.1e}, non_positive={m[3]}")

    b = con.execute(
        f"""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE {' OR '.join(f'ecl_{sc} < 0 OR ecl_{sc} IS NULL OR ecl_{sc} > ead_now * (1 + 1e-12)' for sc in SCENARIOS)}),
               COUNT(*) FILTER (WHERE {' OR '.join(f'ecl_lifetime_{sc} < ecl_12m_{sc} - 1e-12' for sc in SCENARIOS)}),
               COUNT(*) FILTER (WHERE stage = 1 AND ({' OR '.join(f'ecl_{sc} <> ecl_12m_{sc}' for sc in SCENARIOS)})),
               COUNT(*) FILTER (WHERE stage = 2 AND ({' OR '.join(f'ecl_{sc} <> ecl_lifetime_{sc}' for sc in SCENARIOS)})),
               COUNT(*) FILTER (WHERE stage = 1 AND ecl_weighted <> ecl_12m_weighted)
                 + COUNT(*) FILTER (WHERE stage = 2 AND ecl_weighted <> ecl_lifetime_weighted)
        FROM ecl_by_loan
        """
    ).fetchone()
    checks.add("ecl_bounds_and_stage_horizon", b[1:] == (0, 0, 0, 0, 0),
               f"rows={b[0]:,}, outside_0_to_ead={b[1]}, lifetime_below_12m={b[2]}, stage1_not_12m={b[3]}, "
               f"stage2_not_lifetime={b[4]}, weighted_mismatch={b[5]}")

    s3 = con.execute(
        """
        SELECT COUNT(*), MAX(ABS(e.ecl_weighted - i.pit_lgd_now * i.ead_now))
        FROM ecl_by_loan e JOIN forward_lgd_inputs i USING (snapshot_month, loan_id) WHERE e.stage = 3
        """
    ).fetchone()
    checks.add("stage3_ecl_equals_pit_lgd_times_ead", (s3[1] or 0.0) < 1e-6,
               f"stage 3 rows={s3[0]:,}, max_abs_diff={s3[1] or 0:.2e}")

    o = con.execute(
        """
        SELECT COUNT(*), COUNT(*) FILTER (WHERE d.ecl < b.ecl - 1e-6 OR b.ecl < u.ecl - 1e-6)
        FROM ecl_scenario_summary b
        JOIN ecl_scenario_summary u ON u.snapshot_month = b.snapshot_month AND u.scenario = 'upside'
        JOIN ecl_scenario_summary d ON d.snapshot_month = b.snapshot_month AND d.scenario = 'downside'
        WHERE b.scenario = 'base'
        """
    ).fetchone()
    checks.add("scenario_totals_downside_ge_base_ge_upside", o[1] == 0, f"snapshots={o[0]}, order_broken={o[1]}")

    n, worst = python_recompute(con, sample)
    checks.add("ecl_python_month_by_month_recompute", worst <= RELATIVE_TOLERANCE,
               f"performing loans recomputed={n:,} x 3 scenarios x (12-month, lifetime), max_relative_diff={worst:.1e}")

    check_close_to_recompute(
        con, checks, "ecl_summary_recomputed_from_stages_and_book",
        "SELECT snapshot_month, stage, loans, gross_carrying_amount, ecl FROM ecl_summary",
        """
        SELECT s.snapshot_month, s.stage, COUNT(*) AS loans, SUM(GREATEST(b.balance, 0.0)) AS gross_carrying_amount,
               SUM(e.ecl_weighted) AS ecl
        FROM ifrs9_stages s
        JOIN book_snapshots b USING (snapshot_month, loan_id)
        JOIN ecl_by_loan e USING (snapshot_month, loan_id)
        GROUP BY 1, 2
        """,
        ["snapshot_month", "stage"], ["loans", "gross_carrying_amount", "ecl"], tolerance=1e-4,
    )
    check_close_to_recompute(
        con, checks, "ecl_scenario_summary_recomputed",
        "SELECT snapshot_month, scenario, ecl FROM ecl_scenario_summary WHERE scenario <> 'weighted'",
        f"""
        SELECT snapshot_month, scenario, SUM(CASE WHEN stage = 1 THEN e12 ELSE elt END) AS ecl
        FROM (SELECT snapshot_month, stage, UNNEST({list(SCENARIOS)}) AS scenario,
                     UNNEST([{', '.join(f'ecl_12m_{sc}' for sc in SCENARIOS)}]) AS e12,
                     UNNEST([{', '.join(f'ecl_lifetime_{sc}' for sc in SCENARIOS)}]) AS elt
              FROM ecl_by_loan)
        GROUP BY 1, 2
        """,
        ["snapshot_month", "scenario"], ["ecl"], tolerance=1e-4,
    )

    nl = con.execute(
        "SELECT SUM(nonlinearity), SUM(ecl_base), COUNT(*) FILTER (WHERE nonlinearity < -1e-9) FROM ecl_by_loan "
        f"WHERE snapshot_month = DATE '{latest_dec}'"
    ).fetchone()
    detail = (f"latest December {latest_dec}: weighted - base ECL = ${nl[0]:,.0f} ({nl[0] / nl[1]:+.1%} of base); "
              f"loans with a negative effect={nl[2]:,}")
    if nl[0] < 0:
        checks.warn("nonlinearity_effect_non_negative", detail)
    else:
        checks.add("nonlinearity_effect_non_negative", True, detail)

    cmp_ = con.execute(
        f"""
        SELECT COUNT(*), SUM(e.ecl_weighted), SUM(x.ifrs9_ecl_proxy), SUM(e.ecl_base)
        FROM ecl_by_loan e JOIN expected_loss x USING (snapshot_month, loan_id)
        WHERE e.snapshot_month = DATE '{latest_dec}' AND e.stage = 1
        """
    ).fetchone()
    gap = cmp_[1] / cmp_[2] - 1.0
    detail = (f"{latest_dec} Stage 1 ({cmp_[0]:,} loans): 4.4 weighted 12-month ECL=${cmp_[1]:,.0f} (base ${cmp_[3]:,.0f}) "
              f"vs Module 3 proxy=${cmp_[2]:,.0f} ({gap:+.1%}); the proxy is one-period PD x LGD x EAD discounted 6 months, "
              f"4.4 spreads default over 12 months with amortising EAD, monthly discounting and scenario LGD")
    if abs(gap) > MODULE3_GAP_WARN:
        checks.warn("stage1_ecl_vs_module3_12m_proxy", detail)
    else:
        checks.add("stage1_ecl_vs_module3_12m_proxy", True, detail)


def plot_coverage(con, output_dir: Path, sample: bool) -> Path:
    # Coverage ratio (ECL / gross carrying amount) by stage across December snapshots and the last 24 month-ends
    # Log scale so Stage 1 and Stage 3 coverage are both readable; direct labels at the latest snapshot
    df = con.execute("SELECT snapshot_month, stage, coverage_ratio FROM ecl_summary ORDER BY 1, 2").df()
    colours = {1: "#2b6cb0", 2: "#dd6b20", 3: "#c53030"}
    fig, ax = plt.subplots(figsize=(12, 5.5))
    latest = {}
    for st, g in df.groupby("stage"):
        g = g.dropna()
        ax.plot(pd.to_datetime(g.snapshot_month), g.coverage_ratio, color=colours[st], lw=2, marker="o", ms=2.5)
        latest[st] = float(g.coverage_ratio.iloc[-1])
        ax.annotate(f"Stage {st} {latest[st]:.2%}", (pd.to_datetime(g.snapshot_month.iloc[-1]), latest[st]),
                    color=colours[st], xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=2))
    ax.set_ylabel("ECL / gross carrying amount (log scale)")
    ax.set_title(
        f"Latest coverage: Stage 1 {latest.get(1, np.nan):.2%}, Stage 2 {latest.get(2, np.nan):.2%}, "
        f"Stage 3 {latest.get(3, np.nan):.2%} of the gross carrying amount\n"
        f"Scenario-weighted IFRS 9 loss allowance by stage, December books and last 24 month-ends "
        f"({'sample' if sample else 'full'} database)",
        loc="left", fontsize=11,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    path = output_dir / "ecl_coverage_by_stage.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    # Build ecl_by_loan, ecl_summary and ecl_scenario_summary, run every check, commit, then write outputs
    # Heavy per-snapshot projection is staged in autocommit first; results and checks sit in one transaction
    args = parse_args()
    checks = Checks()
    output_dir = MODULE_DIR / "outputs" / ("sample" if args.sample else "full")

    con = connect(sample=args.sample, read_only=False)
    try:
        cleanup_staging(con)
        shifts = scenario_logit_shifts(con)
        stage_rows(con, shifts)
        snaps = stage_scenario_ecl(con)
        latest_dec = max(s for s in snaps if s.month == 12)

        con.execute("BEGIN TRANSACTION")
        committed = False
        try:
            promote_tables(con)
            print(f"Database: {'sample' if args.sample else 'full'}; snapshots={len(snaps)}; PIT PD log-odds shift "
                  + ", ".join(f"{sc}={v:+.4f}" for sc, v in shifts.items()))
            for r in con.execute(
                f"SELECT stage, loans, gross_carrying_amount, ecl, coverage_ratio FROM ecl_summary "
                f"WHERE snapshot_month = DATE '{snaps[-1]}' ORDER BY stage"
            ).fetchall():
                print(f"{snaps[-1]} Stage {r[0]}: loans={r[1]:,}, gross carrying amount=${r[2]:,.0f}, ECL=${r[3]:,.0f}, "
                      f"coverage={r[4]:.3%}")
            run_checks(con, checks, args.sample, latest_dec)
            checks.finish()
            record_run(con, "4.4", Path(__file__).name, args.sample, checks)
            print(f"record_run: step=4.4 script={Path(__file__).name} db={'sample' if args.sample else 'full'} "
                  f"checks={checks.passed}/{checks.total} warnings={checks.warnings}")
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
            cleanup_staging(con)

        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for table in ("ecl_summary", "ecl_scenario_summary"):
            path = output_dir / f"{table}.csv"
            con.execute(f"COPY (SELECT * FROM {table} ORDER BY ALL) TO '{path}' (HEADER)")
            paths.append(path)
        paths.append(plot_coverage(con, output_dir, args.sample))
        for path in paths:
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
