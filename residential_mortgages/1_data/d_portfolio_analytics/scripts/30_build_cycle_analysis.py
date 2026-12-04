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

EPISODES = {"2008": (date(2006, 1, 1), date(2014, 12, 1)), "2020": (date(2019, 1, 1), date(2024, 12, 1))}
APC_EQUAL_COHORTS = (2004, 2005)  # the one constraint: these two adjacent vintages share one effect
MIN_APC_R2 = 0.3


def parse_args() -> argparse.Namespace:
    # Choose the sample or full database
    # The full run is done by hand by the user
    parser = argparse.ArgumentParser(description="Step 1.27 cycle analysis")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    return parser.parse_args()


def monthly_rates(con) -> pd.DataFrame:
    # Monthly default, prepayment and cure rates: events this month over the performing (or in default) loans
    # at the end of last month; open loans from the roll-forward, loans in default from the adjusted episodes
    return con.execute(
        """
        WITH in_default AS (
            SELECT CAST(range AS DATE) AS month, COUNT(*) AS n
            FROM default_episodes e, range(e.default_month,
                 CASE WHEN e.end_reason = 'cured' THEN e.end_month ELSE e.end_month + INTERVAL 1 MONTH END,
                 INTERVAL 1 MONTH)
            WHERE e.version = 'adjusted' GROUP BY 1
        ),
        ev AS (
            SELECT p.month, p.open_loans, p.exits_paid_off,
                   COALESCE(d.n, 0) AS in_default,
                   (SELECT COUNT(*) FROM default_episodes e WHERE e.version = 'adjusted' AND e.default_month = p.month)
                       AS defaults,
                   (SELECT COUNT(*) FROM default_episodes e WHERE e.version = 'adjusted' AND e.cure_month = p.month)
                       AS cures
            FROM portfolio_roll_forward p LEFT JOIN in_default d USING (month)
        )
        SELECT month, defaults / NULLIF(LAG(open_loans - in_default) OVER w, 0) AS default_rate,
               exits_paid_off / NULLIF(LAG(open_loans - in_default) OVER w, 0) AS prepayment_rate,
               cures / NULLIF(LAG(in_default) OVER w, 0) AS cure_rate
        FROM ev WINDOW w AS (ORDER BY month) ORDER BY month
        """
    ).df()


def seasonal_ratios(r: pd.DataFrame, series: str) -> pd.DataFrame:
    # Each month's rate over its 2x12 centred average, kept for full years and scaled to average 1 within each year
    s = r[["month", series]].dropna().copy()
    centred = s[series].rolling(12, center=True).mean().rolling(2).mean().shift(-1)  # 2x12 centred average
    s["ratio"] = s[series] / centred.replace(0, np.nan)
    s = s.dropna()
    s["year"], s["month_of_year"] = s["month"].dt.year, s["month"].dt.month
    s = s[s.groupby("year")["ratio"].transform("count") == 12]
    s["ratio"] = s["ratio"] / s.groupby("year")["ratio"].transform("mean")
    return pd.DataFrame({"series": series, "year": s["year"].astype(int), "month_of_year": s["month_of_year"].astype(int),
                         "ratio_to_centred_average": s["ratio"].astype(float)})


def build_duration_and_seasonality(con, rates: pd.DataFrame) -> pd.DataFrame:
    # Downturn duration on the 12-month default rate (compounded monthly rates) against the long-run average;
    # seasonality = each month's rate over its centred 12-month average, scaled to average 1 within each year
    lra = con.execute("SELECT value FROM default_rate_summary WHERE measure = 'long_run_average'").fetchone()[0]
    r = rates.copy()
    r["default_rate_12m"] = 1 - (1 - r["default_rate"].fillna(0)).rolling(12).apply(np.prod, raw=True)
    rows = []
    for name, (start, end) in EPISODES.items():
        w = r[(r["month"].dt.date >= start) & (r["month"].dt.date <= end)].dropna(subset=["default_rate_12m"])
        is_above = w["default_rate_12m"] > lra
        # Continuous spells above average: a new spell starts at each month that is above after one that is not
        spell_id = (is_above & ~is_above.shift(fill_value=False)).cumsum()[is_above]
        spell_lengths = spell_id.value_counts()
        peak = w.loc[w["default_rate_12m"].idxmax()]
        after = w[(w["month"] > peak["month"]) & (w["default_rate_12m"] <= lra)]
        back = None if after.empty else int((after["month"].iloc[0] - peak["month"]).days // 30.44 + 0.5)
        rows.append((name, int(is_above.sum()), int(spell_lengths.max()) if len(spell_lengths) else 0,
                     len(spell_lengths), float(peak["default_rate_12m"]), peak["month"].date(), back, float(lra)))
    duration = pd.DataFrame(rows, columns=["episode", "months_above_long_run_average", "longest_continuous_months_above",
                                           "spells_above", "peak_12m_default_rate", "peak_month",
                                           "months_from_peak_first_back_to_average", "long_run_average"])
    con.execute("CREATE OR REPLACE TABLE downturn_duration AS SELECT * FROM duration")

    seas = pd.concat([seasonal_ratios(r, series) for series in ("default_rate", "prepayment_rate", "cure_rate")])
    con.execute(
        """CREATE OR REPLACE TABLE seasonality AS
           SELECT series, month_of_year, AVG(ratio_to_centred_average) AS seasonal_factor, COUNT(*) AS years
           FROM seas GROUP BY 1, 2 ORDER BY 1, 2"""
    )
    con.execute("CREATE OR REPLACE TEMP TABLE seasonality_by_year AS SELECT * FROM seas")
    return r


def fit_apc(cells: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    # Weighted least squares of cell rates on age, period and cohort dummies; the two equal vintages share one dummy
    cells = cells.assign(cohort_group=cells["cohort"].replace({APC_EQUAL_COHORTS[1]: APC_EQUAL_COHORTS[0]}))
    x = pd.get_dummies(cells[["age", "period", "cohort_group"]].astype(str), drop_first=True).astype(float)
    x.insert(0, "intercept", 1.0)
    w = np.sqrt(cells["rows"].to_numpy(float))
    beta, *_ = np.linalg.lstsq(x.to_numpy() * w[:, None], cells["rate"].to_numpy() * w, rcond=None)
    fitted = x.to_numpy() @ beta
    y, wt = cells["rate"].to_numpy(), cells["rows"].to_numpy(float)
    r2 = 1 - np.sum(wt * (y - fitted) ** 2) / np.sum(wt * (y - np.average(y, weights=wt)) ** 2)
    return pd.DataFrame({"term": x.columns, "effect": beta}), float(r2)


def build_apc(con) -> float:
    # 12-month default rate on December books split into age, period (calendar year) and cohort (vintage) effects
    # Weighted least squares on cell rates with dummies; constraint: vintages 2004 and 2005 share one effect
    cells = con.execute(
        """SELECT YEAR(b.snapshot_month) - YEAR(l.origination_month) AS age, YEAR(b.snapshot_month) AS period,
                  YEAR(l.origination_month) AS cohort, COUNT(*) AS rows, AVG((b.outcome_12m = 'default')::INT) AS rate
           FROM book_snapshots b JOIN loans_clean l USING (loan_id)
           WHERE MONTH(b.snapshot_month) = 12 AND b.default_status_adjusted = 'performing'
             AND b.outcome_12m IN ('default', 'no_default') GROUP BY 1, 2, 3"""
    ).df()
    effects, r2 = fit_apc(cells)
    con.execute("CREATE OR REPLACE TEMP TABLE apc_cells AS SELECT * FROM cells")
    effects[["component", "level"]] = effects["term"].str.extract(r"^(age|period|cohort_group)_(.*)$")
    effects.loc[effects["term"] == "intercept", ["component", "level"]] = ["intercept", "base"]
    effects["component"] = effects["component"].replace({"cohort_group": "cohort"})
    effects["note"] = (f"weighted least squares on {len(cells)} cells; vintages {APC_EQUAL_COHORTS[0]} and "
                       f"{APC_EQUAL_COHORTS[1]} share one effect; R-squared {r2:.3f}; descriptive, not for prediction")
    con.execute("CREATE OR REPLACE TABLE age_period_cohort AS SELECT component, level, effect, note FROM effects")
    return float(r2)


def build_history(con, cut: str) -> None:
    # By vintage: defaults and payoffs within 60 months beside unemployment and house prices at origination
    # Rates use only loans whose 60 months ended by the data cut (NULL for younger vintages), so unseen events
    # are not counted as none; first default and payoff per loan are found once, not per loan
    con.execute(
        f"""
        CREATE OR REPLACE TABLE historical_comparison AS
        WITH de AS (SELECT loan_id, MIN(default_month) AS first_default FROM default_episodes
                    WHERE version = 'adjusted' GROUP BY 1),
        po AS (SELECT loan_id, MIN(reporting_period) FILTER (WHERE is_exit_month AND exit_code = '01') AS payoff_month,
                      MAX(reporting_period) AS last_seen
               FROM loan_months_clean GROUP BY 1),
        l0 AS (SELECT l.*, l.origination_month + INTERVAL 60 MONTH <= DATE '{cut}-01' AS window_over,
                      de.first_default <= l.origination_month + INTERVAL 60 MONTH AS d60,
                      po.payoff_month <= l.origination_month + INTERVAL 60 MONTH AS p60,
                      po.last_seen >= l.origination_month + INTERVAL 60 MONTH AS seen_to_60
               FROM loans_clean l LEFT JOIN de USING (loan_id) LEFT JOIN po USING (loan_id)),
        -- observed = the 60 months are over and the loan was seen to month 60 or defaulted or paid off inside them;
        -- a loan that stopped reporting or left for another reason earlier is censored, not counted as no event
        l AS (SELECT *, window_over AND (COALESCE(d60, FALSE) OR COALESCE(p60, FALSE) OR COALESCE(seen_to_60, FALSE))
                            AS window_complete FROM l0)
        SELECT YEAR(l.origination_month) AS vintage, COUNT(*) AS loans,
               COUNT(*) FILTER (WHERE window_complete) AS loans_with_full_60m,
               AVG(COALESCE(d60, FALSE)::INT) FILTER (WHERE window_complete) AS default_within_60m,
               AVG(COALESCE(p60, FALSE)::INT) FILTER (WHERE window_complete) AS paid_off_within_60m,
               AVG(e.unemployment_known_pct)::DOUBLE AS unemployment_at_origination,
               AVG(e.national_hpi_known_sa / e12.national_hpi_known_sa - 1)::DOUBLE AS hpi_change_12m_at_origination
        FROM l
        LEFT JOIN economy_monthly e ON e.period = l.origination_month
        LEFT JOIN economy_monthly e12 ON e12.period = l.origination_month - INTERVAL 12 MONTH
        GROUP BY 1 ORDER BY 1
        """
    )


def run_checks(con, r2: float, checks: Checks) -> None:
    # Tables non-empty with unique and complete keys; seasonal ratios average 1 per year and a known seasonal
    # pattern is recovered; stored APC effects rebuild the observed book rate; APC R-squared reported
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("downturn_duration", "seasonality", "age_period_cohort", "historical_comparison")}
    keys = con.execute(
        """SELECT (SELECT COUNT(DISTINCT episode) FROM downturn_duration),
                  (SELECT COUNT(DISTINCT (series, month_of_year)) FROM seasonality),
                  (SELECT COUNT(DISTINCT (component, level)) FROM age_period_cohort),
                  (SELECT COUNT(DISTINCT vintage) FROM historical_comparison),
                  (SELECT COUNT(DISTINCT YEAR(origination_month)) FROM loans_clean)"""
    ).fetchone()
    episodes = {r[0] for r in con.execute("SELECT episode FROM downturn_duration").fetchall()}
    checks.add("tables_have_unique_complete_keys",
               all(counts.values()) and episodes == set(EPISODES) and counts["seasonality"] == 36 == keys[1]
               and keys[0] == counts["downturn_duration"] and keys[2] == counts["age_period_cohort"]
               and keys[3] == counts["historical_comparison"] == keys[4],
               ", ".join(f"{k}={v}" for k, v in counts.items()) + f", vintages in loans_clean={keys[4]}")
    worst = con.execute("SELECT MAX(ABS(m - 1)) FROM (SELECT AVG(ratio_to_centred_average) AS m "
                        "FROM seasonality_by_year GROUP BY series, year)").fetchone()[0]
    checks.add("seasonal_ratios_average_1_per_year", worst <= 1e-9, f"largest_difference={worst:.1e}")
    # Known answer: a level-0.01 series times a fixed month pattern (mean 1) must give back that pattern
    pattern = 1 + 0.3 * np.sin(np.arange(12) * np.pi / 6)
    months = pd.date_range("2000-01-01", periods=72, freq="MS")
    known = seasonal_ratios(pd.DataFrame({"month": months, "x": 0.01 * pattern[months.month - 1]}), "x")
    err = float(np.max(np.abs(known["ratio_to_centred_average"].to_numpy() - pattern[known["month_of_year"] - 1])))
    checks.add("seasonality_recovers_known_pattern", len(known) > 0 and err < 1e-9, f"years={len(known) // 12}, max_error={err:.1e}")
    # Known answer: exact additive age + period + cohort rates (the two equal vintages sharing an effect) fit with R2 = 1
    g = pd.DataFrame([(a, p, p - a) for p in range(2000, 2010) for a in range(0, 6)], columns=["age", "period", "cohort"])
    g["rows"] = 100
    g["rate"] = 0.01 + 0.002 * g["age"] + 0.001 * (g["period"] - 2000) + 0.0005 * g["cohort"].clip(upper=2004).sub(1994)
    _, known_r2 = fit_apc(g)
    checks.add("apc_recovers_known_effects", known_r2 > 1 - 1e-9, f"known-answer R-squared={known_r2:.12f}")
    # Stored effects summed per cell in SQL must rebuild the observed book rate (weighted residuals sum to zero)
    fitted_avg, observed_avg = con.execute(
        f"""WITH e AS (SELECT component, level, effect FROM age_period_cohort)
            SELECT SUM(c.rows * ((SELECT effect FROM e WHERE component = 'intercept')
                       + COALESCE(a.effect, 0) + COALESCE(p.effect, 0) + COALESCE(k.effect, 0))) / SUM(c.rows),
                   SUM(c.rows * c.rate) / SUM(c.rows)
            FROM apc_cells c
            LEFT JOIN e a ON a.component = 'age' AND a.level = c.age::VARCHAR
            LEFT JOIN e p ON p.component = 'period' AND p.level = c.period::VARCHAR
            LEFT JOIN e k ON k.component = 'cohort' AND k.level =
                 (CASE WHEN c.cohort = {APC_EQUAL_COHORTS[1]} THEN {APC_EQUAL_COHORTS[0]} ELSE c.cohort END)::VARCHAR"""
    ).fetchone()
    checks.add("apc_effects_rebuild_book_rate", abs(fitted_avg - observed_avg) < 1e-9,
               f"fitted={fitted_avg:.6%}, observed={observed_avg:.6%}")
    # R-squared floor: cells are small and noisy, so 0.3 only screens out a broken fit, not a poor model
    checks.add("apc_reproduces_observed_rates", r2 >= MIN_APC_R2, f"weighted R-squared={r2:.3f} (at least {MIN_APC_R2})")


def write_chart(r: pd.DataFrame, lra: float, duration: list, path: Path, sample: bool) -> None:
    # 12-month default rate over time with the long-run average and the two downturn windows shaded
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, (start, end) in EPISODES.items():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#fed7d7", alpha=0.5)
        ax.text(pd.Timestamp(start), 0.97, f" {name} episode", transform=ax.get_xaxis_transform(), fontsize=9)
    ax.plot(r["month"], 100 * r["default_rate_12m"], color="#c53030", lw=2, label="12-month default rate (adjusted)")
    ax.axhline(100 * lra, color="#4a5568", ls="--", lw=1, label=f"Long-run average {lra:.2%}")
    ax.set_ylabel("%")
    ax.legend(frameon=False)
    ax.set_title("; ".join(f"{d[0]}: {d[1]} months above average (longest run {d[2]}), peak {d[4]:.2%}"
                           for d in duration) + "\n"
                 f"12-month default rate, monthly ({'sample' if sample else 'full'} database)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
            rates = monthly_rates(con)
            series = build_duration_and_seasonality(con, rates)
            r2 = build_apc(con)
            build_history(con, settings()["data"]["data_cut_month"])
            lra = con.execute("SELECT value FROM default_rate_summary WHERE measure = 'long_run_average'").fetchone()[0]
            print(f"Database: {'sample' if args.sample else 'full'}")
            duration = con.execute("SELECT * FROM downturn_duration").fetchall()
            for row in duration:
                print(f"  {row[0]} episode: {row[1]} months above the long-run average {row[7]:.2%} "
                      f"({row[3]} runs, longest {row[2]}), peak {row[4]:.2%} in {row[5]}, "
                      f"first back to average {row[6]} months after the peak")
            print(f"  age-period-cohort R-squared={r2:.3f}")
            run_checks(con, r2, checks)
            checks.finish()
            record_run(con, "1.27", Path(__file__).name, args.sample, checks)
            con.execute("COMMIT")
            committed = True
        finally:
            if not committed:
                con.execute("ROLLBACK")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for table in ("downturn_duration", "seasonality", "age_period_cohort", "historical_comparison"):
            path = output_dir / f"{table}.csv"
            con.execute(f"COPY (SELECT * FROM {table}) TO '{path}' (HEADER)")
            paths.append(path)
        chart = output_dir / "default_cycles_2008_and_2020.png"
        write_chart(series, lra, duration, chart, args.sample)
        for path in paths + [chart]:
            print(f"Wrote {path.relative_to(REPO_ROOT)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
