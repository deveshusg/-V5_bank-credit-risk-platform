import argparse
import csv
import platform
import re
import sys
from pathlib import Path
from urllib.parse import quote

import duckdb

# Add the repository root to the import path when running this script directly
# Resolve the directory containing update_readme.py and insert it if missing
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import (
    Checks,
    connect,
    now_ist,
    regulatory_parameters,
    settings,
)

TEMPLATE_PATH = REPO_ROOT / "docs" / "readme_template.md"
README_PATH = REPO_ROOT / "README.md"
TOKEN_PATTERN = re.compile(r"\{\{([a-zA-Z0-9_.]+)\}\}")
LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

# Restrict full-database reads strictly to compact summary tables
# Prevent accidental scans of loan-level tables or raw Parquet files
FULL_ALLOWED_TABLES = frozenset(
    {
        "run_log",
        "load_log",
        "reconciliation_by_quarter",
        "economy_monthly",
        "state_house_prices",
        "economy_sources",
    }
)

MODULE_1_STEPS = [
    ("1.01", "01_set_up_database.py", "a_load_and_reconcile", "Renames legacy tables, rebuilds `loan_months` view, validates schema and control counts"),
    ("1.02", "02_reconcile_to_load_log.py", "a_load_and_reconcile", "Reconciles loans, monthly rows, and original UPB against `load_log` (and published totals when provided)"),
    ("1.03", "03_build_economic_data.py", "a_load_and_reconcile", "Rebuilds national and state macroeconomic series from 1991 with publication-lagged known-at values"),
    ("1.04", "04_check_samples.py", "a_load_and_reconcile", "Verifies the sample database and 10% development subset against the full database"),
    ("1.04b", "05_build_provisional_outcome.py", "a_load_and_reconcile", "Builds provisional 24-month early screening outcomes (`bad`, `good`, `excluded`, `not_yet_observed`)"),
    ("1.05", "06_build_data_dictionary.py", "b_data_review", "Builds field layout, data dictionary, grain checks, and restatement summary"),
    ("1.06", "07_check_data_quality.py", "b_data_review", "Check missingness by vintage, blank-vs-filled bad rates, duplicates, and key integrity"),
    ("1.07", "08_check_monthly_history.py", "b_data_review", "Check monthly history gaps, post-exit rows, silent stops, seasoned loans, and servicer changes"),
    ("1.08", "09_profile_fields.py", "b_data_review", "Profile distributions, percentiles, round-value spikes, outliers, and impossible values"),
    ("1.09", "10_screen_field_pairs.py", "b_data_review", "Screen origination fields via information value, correlations, Cramer's V, and VIF"),
    ("1.10", "11_profile_by_vintage_and_state.py", "b_data_review", "Profile portfolio stability across eras, states, and active loan-months"),
    ("1.11a", "12_concentration_sellers_and_areas.py", "b_data_review", "Analyse seller and servicer concentration and MSA/ZIP3 pooling thresholds"),
    ("1.11b", "13_check_risk_story.py", "b_data_review", "Check risk monotonicity by purpose within score bands and occupancy within LTV bands"),
    ("1.12a", "14_audit_leakage.py", "b_data_review", "Audit field timing classes (`origination`, `lag_1m`, `quarantined`) and prior screens"),
    ("1.12b", "15_build_feature_catalogue.py", "b_data_review", "Build the approved feature register joining dictionary, leakage, and screening outputs"),
    ("1.13", "16_build_clean_tables.py", "c_clean_data_and_defaults", "Build narrow typed clean loan and monthly tables, workout cash flows, and estimated early balances"),
    ("1.14", "17_build_roll_forward.py", "c_clean_data_and_defaults", "Build monthly loan-count and balance roll-forward bridges and re-aging flags"),
    ("1.15", "18_build_default_episodes.py", "c_clean_data_and_defaults", "Identify default episodes, cures, probation, re-defaults, and COVID deferral sensitivity"),
    ("1.16", "19_build_roll_rates.py", "c_clean_data_and_defaults", "Compute monthly delinquency transition matrices, 6–36 month projections, and 30-day evidence"),
    ("1.17", "20_build_emergence_and_thresholds.py", "c_clean_data_and_defaults", "Measure months from first missed payment to default and 60/90/120-day threshold sensitivity"),
    ("1.18", "21_build_vintage_curves.py", "c_clean_data_and_defaults", "Build cumulative default, prepayment (SMM/CPR), and competing-risk curves by vintage"),
    ("1.19", "22_build_current_ltv.py", "c_clean_data_and_defaults", "Calculate indexed and downward-only current LTV, negative equity, and peak-to-trough HPI"),
    ("1.20", "23_build_book_snapshots.py", "c_clean_data_and_defaults", "Build December and trailing 24-month book snapshots, 12-month outcomes, and downturn checks"),
    ("1.21", "24_build_population_waterfall.py", "d_portfolio_analytics", "Build the population waterfall and compare excluded loans and sample vs full"),
    ("1.22", "25_build_loan_month_features.py", "d_portfolio_analytics", "Build monthly origination, lagged behavioural, and macroeconomic features with IV and stability"),
    ("1.23", "26_build_segmentation_tests.py", "d_portfolio_analytics", "Test segmentation splits, risk pockets, informative missingness, and segment sufficiency"),
    ("1.24", "27_build_default_outcomes.py", "d_portfolio_analytics", "Analyse default resolutions, loss components, unpaid interest, forced-sale discounts, and loss triangles"),
    ("1.25", "28_build_forbearance.py", "d_portfolio_analytics", "Analyse modifications, deferrals, COVID relief, and post-relief re-default behaviour"),
    ("1.26", "29_build_economy_links.py", "d_portfolio_analytics", "Link quarterly default, cure, prepayment, and loss rates to lagged macroeconomic series"),
    ("1.27", "30_build_cycle_analysis.py", "d_portfolio_analytics", "Measure downturn duration and recovery, seasonality, and age-period-cohort effects"),
    ("1.28", "31_build_portfolio_mix.py", "d_portfolio_analytics", "Summarise book composition, risk grids, concentration, early payment default, and occupancy flags"),
    ("1.29", "32_build_representativeness.py", "d_portfolio_analytics", "Compare the current book against history, date lending shifts, and set monitoring baselines"),
    ("1.30", "33_build_survivorship.py", "d_portfolio_analytics", "Assess survivorship bias from seasoned late-acquired loans and the 2000 panel start"),
    ("1.22b", "34_build_feature_waterfall.py", "e_model_inputs", "Trace the waterfall from glossary fields to the final feature sets and walkthrough notebook"),
    ("1.31", "35_build_model_samples.py", "e_model_inputs", "Build deterministic train, test, and out-of-time model samples for PD, LGD, and EAD"),
    ("1.32", "36_write_findings.py", "e_model_inputs", "Rerun key screens on real defaults and write Module 1 findings and downstream hand-off"),
    ("1.33", "37_write_module_report.py", "e_model_inputs", "Generate the consolidated Module 1 summary report from validated database tables"),
]

# Map each step with full-run disk artifacts to the files expected in outputs/full/
# Step 1.01 writes no CSV/PNG so downstream full files in a_load_and_reconcile prove it ran
FULL_OUTPUT_FILES: dict[str, tuple[str, list[str], str]] = {
    "1.01": ("a_load_and_reconcile", ["reconciliation_by_quarter.csv", "economy_monthly.csv"], "any"),
    "1.02": ("a_load_and_reconcile", ["reconciliation_by_quarter.csv"], "all"),
    "1.03": ("a_load_and_reconcile", ["economy_monthly.csv", "house_prices_and_unemployment.png"], "all"),
    "1.04b": ("a_load_and_reconcile", ["provisional_outcome_counts.csv"], "all"),
    "1.05": ("b_data_review", ["data_dictionary.csv", "monthly_fill_rate_by_decade.png"], "all"),
}

YET_TO_BE_BUILT = "Yet to be built"
YET_TO_BE_RUN = "Yet to be run"
YET_TO_BE_RUN_FULL = "Yet to be run (full data)"
NOT_REFRESHED_FULL = "Not refreshed (run update_readme.py --include-full)"

FUTURE_METRIC_KEYS = [
    "default_rate_12m",
    "default_episodes",
    "cure_rate",
    "pd_oot_gini",
    "pd_oot_ks",
    "pd_rating_grades",
    "pd_ttc_rate",
    "downturn_lgd",
    "ead_uplift",
    "el_vs_ecl_bridge",
    "total_ecl",
    "ecl_by_stage",
    "ecl_weighted",
    "ecl_waterfall_tie",
    "irb_vs_std_rwa",
    "output_floor_impact",
    "portfolio_raroc",
    "stressed_cet1_min",
    "reverse_stress_shock",
    "mrm_models_registered",
    "mrm_findings",
    "mrm_traffic_lights",
]


def parse_args() -> argparse.Namespace:
    # Parse command-line options controlling whether full-database summaries are queried
    # Provide an --include-full flag defaulting to False so sample-only runs stay fast
    parser = argparse.ArgumentParser(
        description="Populate README.md from docs/readme_template.md and DuckDB tables."
    )
    parser.add_argument(
        "--include-full",
        action="store_true",
        help="Read small summary tables from the full database (read-only).",
    )
    return parser.parse_args()


def encode_badge(text: str) -> str:
    # URL-encode dynamic shields.io badge segments including literal hyphens
    # Encode all reserved characters with quote() and replace '-' with '%2D'
    return quote(text, safe="").replace("-", "%2D")


def table_exists(con: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    # Check whether a table or view exists in the main schema of a connection
    # Query information_schema.tables for an exact table_name match in main
    row = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables "
        "WHERE table_schema = 'main' AND table_name = ?",
        [table_name],
    ).fetchone()
    return bool(row and row[0] > 0)


def full_table_ready(con: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    # Enforce the summary-table allowlist before checking table presence in full DB
    # Raise ValueError for any non-allowlisted table and return table_exists() otherwise
    if table_name not in FULL_ALLOWED_TABLES:
        raise ValueError(f"Full-database read blocked for table outside allowlist: {table_name}")
    return table_exists(con, table_name)


def format_upb(amount: float) -> str:
    # Format an original principal balance dollar figure into a compact headline string
    # Display trillions for >= 1e12 and billions otherwise alongside the exact integer dollar total
    val = float(amount)
    if val >= 1e12:
        short = f"${val / 1e12:.2f}T"
    elif val >= 1e9:
        short = f"${val / 1e9:.2f}B"
    else:
        short = f"${val / 1e6:.2f}M"
    return f"{short} (${val:,.0f})"


def quarter_counts(first_q: str, last_q: str) -> tuple[int, int, int, int]:
    # Parse YYYYQ# start and end quarters into inclusive quarter count, year count, and endpoints
    # Convert year and quarter digits to integers and compute inclusive differences
    y1, q1 = int(first_q[:4]), int(first_q[5])
    y2, q2 = int(last_q[:4]), int(last_q[5])
    n_quarters = (y2 - y1) * 4 + (q2 - q1) + 1
    n_years = y2 - y1 + 1
    return n_quarters, n_years, y1, y2


def format_quarter_span(first_q: str, last_q: str) -> tuple[str, str]:
    # Derive quarter count and year span strings from first and last quarter labels
    # Format inclusive quarter and year counts together with their endpoint labels
    n_quarters, n_years, y1, y2 = quarter_counts(first_q, last_q)
    return f"{n_quarters} ({first_q}–{last_q})", f"{n_years} ({y1}–{y2})"


def latest_run_map(con: duckdb.DuckDBPyConnection) -> dict[str, tuple[int, int, int]]:
    # Read the latest run_log audit entry per step from a DuckDB connection
    # Return a dictionary mapping step ID to (checks_passed, checks_total, warnings)
    if not table_exists(con, "run_log"):
        return {}
    rows = con.execute(
        """
        SELECT step, checks_passed, checks_total, warnings
        FROM (
            SELECT
                step,
                checks_passed,
                checks_total,
                warnings,
                ROW_NUMBER() OVER (PARTITION BY step ORDER BY finished_at_ist DESC) AS rn
            FROM run_log
        )
        WHERE rn = 1
        """
    ).fetchall()
    return {step: (int(p), int(t), int(w)) for step, p, t, w in rows}


def step_script_exists(stage_folder: str, script_name: str) -> bool:
    # Check whether a Module 1 script file has been created in its stage folder
    # Construct the relative path under residential_mortgages/1_data and test existence
    path = REPO_ROOT / "residential_mortgages" / "1_data" / stage_folder / "scripts" / script_name
    return path.is_file()


def full_outputs_on_disk(step_id: str) -> bool:
    # Detect whether full-run CSV or PNG artifacts already exist on disk for a step
    # Inspect outputs/full/ under the step's stage folder without opening mortgages.duckdb
    spec = FULL_OUTPUT_FILES.get(step_id)
    if spec is None:
        return False
    stage_folder, filenames, mode = spec
    full_dir = REPO_ROOT / "residential_mortgages" / "1_data" / stage_folder / "outputs" / "full"
    matches = [(full_dir / name).is_file() for name in filenames]
    return any(matches) if mode == "any" else all(matches)


def evaluate_step_status(
    exists: bool,
    run_info: tuple[int, int, int] | None,
) -> tuple[str, str]:
    # Determine human-readable build status and check summary for one Module 1 step
    # Combine file presence with latest run_log pass/warning counts using singular/plural grammar
    if not exists:
        return "Planned", YET_TO_BE_BUILT
    if run_info is None:
        return YET_TO_BE_RUN, YET_TO_BE_RUN
    passed, total, warnings = run_info
    warn_word = "warning" if warnings == 1 else "warnings"
    detail = f"{passed}/{total} checks passed, {warnings} {warn_word}"
    if passed < total or total == 0:
        return "Built, failed", detail
    if warnings > 0:
        return "Built, warnings", detail
    return "Built and passed", detail


def build_regulatory_table() -> str:
    # Render a Markdown table of regulatory parameters directly from regulatory_parameters.toml
    # Iterate over all parameter sections loaded via shared.regulatory_parameters()
    params = regulatory_parameters()
    lines = [
        "| Parameter | Value | Source | Paragraph | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    acronyms = {"pd": "PD", "lgd": "LGD", "ead": "EAD", "ltv": "LTV", "rwa": "RWA", "ecl": "ECL"}
    for name, info in params.items():
        label = " ".join(acronyms.get(word, word.title()) for word in name.split("_"))
        raw_val = info.get("value", "")
        if name == "default_days_past_due":
            display_val = f"{raw_val} days (3 months)"
        elif name == "mortgage_asset_correlation":
            display_val = f"{raw_val:.2f}"
        elif isinstance(raw_val, float) and raw_val < 1:
            display_val = f"{raw_val * 100:.2f}% ({raw_val})"
        else:
            display_val = str(raw_val)
        source = str(info.get("source", ""))
        paragraph = str(info.get("paragraph", ""))
        note = str(info.get("note", "—")).replace("|", "/")
        lines.append(f"| {label} | {display_val} | {source} | {paragraph} | {note} |")
    return "\n".join(lines)


def collect_sample_tokens(
    con: duckdb.DuckDBPyConnection,
    cfg: dict,
) -> dict[str, str]:
    # Query the sample DuckDB database read-only to populate all sample.* metric tokens
    # Fall back to YET_TO_BE_BUILT whenever a target table is not yet present
    tokens: dict[str, str] = {}
    cut_month = cfg["data"]["data_cut_month"]

    # Choose the headline chart shown under the status line
    # The default rate history (step 1.20) leads once built; until then no chart sits at the top
    headline_chart = "residential_mortgages/1_data/c_clean_data_and_defaults/outputs/sample/default_rate_history.png"
    if table_exists(con, "default_rate_history") and (REPO_ROOT / headline_chart).exists():
        tokens["top.visual"] = f"![12-month default rate, {cfg['data']['first_quarter'][:4]}-{cut_month[:4]}]({headline_chart})"
    else:
        tokens["top.visual"] = ""

    sample_loan_count: int | None = None
    if table_exists(con, "loans"):
        n_loans, orig_upb, n_states, min_q, max_q = con.execute(
            """
            SELECT
                COUNT(*),
                SUM(orig_upb),
                COUNT(DISTINCT property_state),
                MIN(acquisition_quarter),
                MAX(acquisition_quarter)
            FROM loans
            """
        ).fetchone()
        sample_loan_count = int(n_loans)
        tokens["sample.loans"] = f"{sample_loan_count:,}"
        tokens["sample.orig_upb"] = format_upb(orig_upb)
        tokens["sample.loan_states"] = f"{int(n_states):,}"
        quarters_str, years_str = format_quarter_span(min_q, max_q)
        tokens["sample.quarters"] = quarters_str
        tokens["sample.years"] = years_str
    else:
        for k in ["loans", "orig_upb", "loan_states", "quarters", "years"]:
            tokens[f"sample.{k}"] = YET_TO_BE_BUILT

    if sample_loan_count is not None and table_exists(con, "load_log"):
        full_ledger_loans = con.execute("SELECT SUM(loans) FROM load_log").fetchone()[0]
        pct = (100.0 * sample_loan_count / float(full_ledger_loans)) if full_ledger_loans else 0.0
        tokens["sample.sample_pct"] = f"{pct:.2f}%"
    else:
        tokens["sample.sample_pct"] = YET_TO_BE_BUILT

    if table_exists(con, "loan_months"):
        n_months = con.execute(
            "SELECT COUNT(*) FROM loan_months WHERE strftime(reporting_period, '%Y-%m') <= ?",
            [cut_month],
        ).fetchone()[0]
        tokens["sample.loan_months"] = f"{int(n_months):,}"
    else:
        tokens["sample.loan_months"] = YET_TO_BE_BUILT

    if table_exists(con, "reconciliation_by_quarter"):
        q_cnt = con.execute("SELECT COUNT(*) FROM reconciliation_by_quarter").fetchone()[0]
        tokens["sample.reconcile_quarters_checked"] = f"{int(q_cnt):,}"
    else:
        tokens["sample.reconcile_quarters_checked"] = YET_TO_BE_BUILT

    if table_exists(con, "economy_monthly"):
        em_cnt, em_min, em_max = con.execute(
            "SELECT COUNT(*), MIN(period), MAX(period) FROM economy_monthly"
        ).fetchone()
        tokens["sample.economy_months"] = (
            f"{int(em_cnt):,} ({em_min.strftime('%Y-%m')} to {em_max.strftime('%Y-%m')})"
        )
        hpi_min, hpi_max, ff_min, ff_max = con.execute(
            """
            SELECT
                MIN(national_house_price_index_sa),
                MAX(national_house_price_index_sa),
                MIN(federal_funds_rate_pct),
                MAX(federal_funds_rate_pct)
            FROM economy_monthly
            WHERE period >= DATE '2000-01-01' AND strftime(period, '%Y-%m') <= ?
            """,
            [cut_month],
        ).fetchone()
        unemp_peak_date, unemp_peak = con.execute(
            """
            SELECT period, unemployment_rate_pct
            FROM economy_monthly
            WHERE period >= DATE '2000-01-01' AND strftime(period, '%Y-%m') <= ?
            ORDER BY unemployment_rate_pct DESC NULLS LAST
            LIMIT 1
            """,
            [cut_month],
        ).fetchone()
        tokens["sample.hpi_min_2000_2025"] = f"{float(hpi_min):.2f}"
        tokens["sample.hpi_max_2000_2025"] = f"{float(hpi_max):.2f}"
        tokens["sample.unemp_peak"] = f"{float(unemp_peak):.1f}%"
        tokens["sample.unemp_peak_date"] = unemp_peak_date.strftime("%Y-%m")
        tokens["sample.fedfunds_range"] = f"{float(ff_min):.2f}%–{float(ff_max):.2f}%"
    else:
        for k in [
            "economy_months",
            "hpi_min_2000_2025",
            "hpi_max_2000_2025",
            "unemp_peak",
            "unemp_peak_date",
            "fedfunds_range",
        ]:
            tokens[f"sample.{k}"] = YET_TO_BE_BUILT

    if table_exists(con, "state_house_prices"):
        shp_cnt, shp_states, shp_min, shp_max = con.execute(
            """
            SELECT COUNT(*), COUNT(DISTINCT state), MIN(quarter_label), MAX(quarter_label)
            FROM state_house_prices
            """
        ).fetchone()
        n_shp_states = int(shp_states)
        tokens["sample.hpi_states"] = f"{n_shp_states:,}"
        tokens["sample.state_hpi_rows"] = f"{int(shp_cnt):,}"
        tokens["sample.state_hpi_series"] = (
            f"{n_shp_states:,} ({n_shp_states - 1} jurisdictions + US fallback)"
        )
        tokens["sample.state_hpi_span"] = f"{shp_min}–{shp_max}"
        tokens["sample.state_hpi_start_year"] = str(shp_min)[:4]
    else:
        for k in [
            "hpi_states",
            "state_hpi_rows",
            "state_hpi_series",
            "state_hpi_span",
            "state_hpi_start_year",
        ]:
            tokens[f"sample.{k}"] = YET_TO_BE_BUILT

    if table_exists(con, "sample_checks"):
        max_psi = con.execute(
            "SELECT MAX(sample_value) FROM sample_checks WHERE measure = 'psi'"
        ).fetchone()[0]
        pass_rows, fail_rows, mismatch_total = con.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE result = 'PASS'),
                COUNT(*) FILTER (WHERE result = 'FAIL'),
                COALESCE(SUM(
                    CASE
                        WHEN measure LIKE '%mismatch%' OR measure = 'missing_in_full'
                        THEN CAST(sample_value AS BIGINT)
                        ELSE 0
                    END
                ), 0)
            FROM sample_checks
            """
        ).fetchone()
        tokens["sample.max_psi"] = f"{float(max_psi):.4f}"
        tokens["sample.sample_checks_passed"] = (
            f"{int(pass_rows)} PASS rows ({int(fail_rows)} FAIL)"
        )
        tokens["sample.sample_checks_mismatches"] = f"{int(mismatch_total):,}"
    else:
        tokens["sample.max_psi"] = YET_TO_BE_BUILT
        tokens["sample.sample_checks_passed"] = YET_TO_BE_BUILT
        tokens["sample.sample_checks_mismatches"] = YET_TO_BE_BUILT

    if table_exists(con, "provisional_outcome"):
        counts = dict(
            con.execute(
                "SELECT outcome, COUNT(*) FROM provisional_outcome GROUP BY outcome"
            ).fetchall()
        )
        n_bad = int(counts.get("bad", 0))
        n_good = int(counts.get("good", 0))
        n_excl = int(counts.get("excluded", 0))
        n_nyo = int(counts.get("not_yet_observed", 0))
        mature = n_bad + n_good
        mature_rate = (100.0 * n_bad / mature) if mature > 0 else 0.0
        tokens["sample.prov_bad"] = f"{n_bad:,}"
        tokens["sample.prov_good"] = f"{n_good:,}"
        tokens["sample.prov_excluded"] = f"{n_excl:,}"
        tokens["sample.prov_not_yet_observed"] = f"{n_nyo:,}"
        tokens["sample.provisional_bad_rate_mature"] = (
            f"{mature_rate:.2f}% ({n_bad:,} / {mature:,} mature)"
        )
        peak_row = con.execute(
            """
            SELECT
                LEFT(acquisition_quarter, 4) AS acq_year,
                100.0 * COUNT(*) FILTER (WHERE outcome = 'bad')
                / NULLIF(COUNT(*) FILTER (WHERE outcome IN ('bad', 'good')), 0) AS bad_pct
            FROM provisional_outcome
            GROUP BY 1
            HAVING COUNT(*) FILTER (WHERE outcome IN ('bad', 'good')) >= 50
            ORDER BY bad_pct DESC
            LIMIT 1
            """
        ).fetchone()
        tokens["sample.prov_peak_year"] = str(peak_row[0]) if peak_row else YET_TO_BE_BUILT
        tokens["sample.prov_peak_year_rate"] = (
            f"{float(peak_row[1]):.2f}%" if peak_row else YET_TO_BE_BUILT
        )
    else:
        for k in [
            "prov_bad",
            "prov_good",
            "prov_excluded",
            "prov_not_yet_observed",
            "provisional_bad_rate_mature",
            "prov_peak_year",
            "prov_peak_year_rate",
        ]:
            tokens[f"sample.{k}"] = YET_TO_BE_BUILT

    if table_exists(con, "data_dictionary"):
        dict_counts = dict(
            con.execute('SELECT "table", COUNT(*) FROM data_dictionary GROUP BY "table"').fetchall()
        )
        n_loans_cols = int(dict_counts.get("loans", 0))
        n_lm_cols = int(dict_counts.get("loan_months", 0))
        tokens["sample.dict_fields"] = f"{n_loans_cols + n_lm_cols:,}"
        tokens["sample.dict_loans_fields"] = f"{n_loans_cols:,}"
        tokens["sample.dict_loan_months_fields"] = f"{n_lm_cols:,}"
    else:
        for k in ["dict_fields", "dict_loans_fields", "dict_loan_months_fields"]:
            tokens[f"sample.{k}"] = YET_TO_BE_BUILT

    layout_csv = REPO_ROOT / "residential_mortgages" / "1_data" / "b_data_review" / "fannie_mae_layout.csv"
    if layout_csv.is_file():
        with open(layout_csv, newline="", encoding="utf-8") as handle:
            tokens["sample.glossary_fields"] = f"{sum(1 for _ in csv.DictReader(handle)):,}"
    else:
        tokens["sample.glossary_fields"] = YET_TO_BE_BUILT

    for key in FUTURE_METRIC_KEYS:
        tokens[f"sample.{key}"] = YET_TO_BE_BUILT
    # Module 1 headline numbers, read from their tables once steps 1.15 and 1.20 have run
    if table_exists(con, "default_episodes"):
        n_eps, cured = con.execute(
            "SELECT COUNT(*), AVG((end_reason = 'cured')::INT) FROM default_episodes WHERE version = 'adjusted'"
        ).fetchone()
        tokens["sample.default_episodes"] = f"{int(n_eps):,} (COVID adjusted)"
        tokens["sample.cure_rate"] = f"{100 * float(cured):.1f}% of episodes cured"
    if table_exists(con, "default_rate_summary"):
        lra = con.execute("SELECT value FROM default_rate_summary WHERE measure = 'long_run_average'").fetchone()[0]
        tokens["sample.default_rate_12m"] = f"{100 * float(lra):.2f}%"

    return tokens


def collect_full_tokens(include_full: bool) -> tuple[dict[str, str], dict[str, tuple[int, int, int]]]:
    # Populate full.* metric tokens either as placeholders or from read-only full summary tables
    # Validate every table name via full_table_ready() before querying mortgages.duckdb
    full_keys = [
        "loans",
        "loan_months",
        "orig_upb",
        "quarters",
        "years",
        "hpi_states",
        "economy_months",
        "provisional_bad_rate_mature",
    ] + FUTURE_METRIC_KEYS

    if not include_full:
        return {f"full.{k}": YET_TO_BE_RUN_FULL for k in full_keys}, {}

    tokens: dict[str, str] = {f"full.{k}": YET_TO_BE_BUILT for k in full_keys}
    con = connect(sample=False, read_only=True)
    try:
        full_runs = latest_run_map(con) if full_table_ready(con, "run_log") else {}
        if full_table_ready(con, "load_log"):
            n_loans, n_months, orig_upb, min_q, max_q = con.execute(
                """
                SELECT
                    SUM(loans),
                    SUM(parquet_rows),
                    SUM(orig_upb_total),
                    MIN(quarter),
                    MAX(quarter)
                FROM load_log
                """
            ).fetchone()
            tokens["full.loans"] = f"{int(n_loans):,}"
            tokens["full.loan_months"] = f"{int(n_months):,} (as loaded)"
            tokens["full.orig_upb"] = format_upb(orig_upb)
            quarters_str, years_str = format_quarter_span(min_q, max_q)
            tokens["full.quarters"] = quarters_str
            tokens["full.years"] = years_str

        if full_table_ready(con, "state_house_prices"):
            n_states = con.execute(
                "SELECT COUNT(DISTINCT state) FROM state_house_prices"
            ).fetchone()[0]
            tokens["full.hpi_states"] = f"{int(n_states):,}"

        if full_table_ready(con, "economy_monthly"):
            em_cnt, em_min, em_max = con.execute(
                "SELECT COUNT(*), MIN(period), MAX(period) FROM economy_monthly"
            ).fetchone()
            tokens["full.economy_months"] = (
                f"{int(em_cnt):,} ({em_min.strftime('%Y-%m')} to {em_max.strftime('%Y-%m')})"
            )

        prov_csv = (
            REPO_ROOT
            / "residential_mortgages"
            / "1_data"
            / "a_load_and_reconcile"
            / "outputs"
            / "full"
            / "provisional_outcome_counts.csv"
        )
        if prov_csv.is_file():
            with open(prov_csv, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            n_bad = sum(int(r["bad"]) for r in rows)
            n_good = sum(int(r["good"]) for r in rows)
            mature = n_bad + n_good
            rate = (100.0 * n_bad / mature) if mature > 0 else 0.0
            tokens["full.provisional_bad_rate_mature"] = (
                f"{rate:.2f}% ({n_bad:,} / {mature:,} mature)"
            )
        elif step_script_exists("a_load_and_reconcile", "05_build_provisional_outcome.py"):
            tokens["full.provisional_bad_rate_mature"] = YET_TO_BE_RUN
    finally:
        con.close()

    return tokens, full_runs


def build_run_order_tables(
    include_full: bool,
    sample_runs: dict[str, tuple[int, int, int]],
    full_runs: dict[str, tuple[int, int, int]],
) -> tuple[str, str, int, dict[str, int]]:
    # Build visible Markdown rows for built Module 1 scripts and a <details> table for planned rows
    # Return the two rendered Markdown blocks, built count, and exact cell-level placeholder counts
    built_lines = [
        "| # | Step | Script | Stage folder | What it does | Status | Sample result | Full-run status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    planned_lines = [
        "| # | Step | Script | Stage folder | What it will do | Status | Sample result | Full-run status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    step_counts = {
        "numbers_filled": 0,
        "yet_to_be_built": 0,
        "yet_to_be_run": 0,
        "not_refreshed": 0,
        "planned": 0,
    }
    built_count = 0
    passed_count = 0
    planned_count = 0

    for idx, (step_id, script_name, stage_folder, desc) in enumerate(MODULE_1_STEPS, start=1):
        exists = step_script_exists(stage_folder, script_name)
        status_label, sample_result = evaluate_step_status(exists, sample_runs.get(step_id))

        if step_id == "1.04":
            full_status = "Sample-only check"
        elif not exists:
            full_status = "Planned"
        elif not include_full:
            if full_outputs_on_disk(step_id):
                full_status = NOT_REFRESHED_FULL
            else:
                full_status = YET_TO_BE_RUN_FULL
        else:
            full_label, full_detail = evaluate_step_status(exists, full_runs.get(step_id))
            full_status = (
                f"{full_label} ({full_detail})" if full_detail != YET_TO_BE_RUN else YET_TO_BE_RUN
            )

        for cell_val, is_sample_cell in [(status_label, False), (sample_result, True), (full_status, False)]:
            if cell_val == YET_TO_BE_BUILT:
                step_counts["yet_to_be_built"] += 1
            elif cell_val.startswith(YET_TO_BE_RUN):
                step_counts["yet_to_be_run"] += 1
            elif cell_val == NOT_REFRESHED_FULL:
                step_counts["not_refreshed"] += 1
            elif cell_val == "Planned":
                step_counts["planned"] += 1
            elif is_sample_cell and any(ch.isdigit() for ch in cell_val):
                step_counts["numbers_filled"] += 1

        script_cell = f"`{script_name}`"
        if step_id == "1.22b":
            script_cell = "`34_build_feature_waterfall.py` (`+ 34_feature_waterfall.ipynb`)"
        row_md = (
            f"| {idx:02d} | {step_id} | {script_cell} | `{stage_folder}` | {desc} | "
            f"{status_label} | {sample_result} | {full_status} |"
        )
        if exists:
            built_count += 1
            # A step counts as passed only when its last sample run passed every check
            # Scripts written but not yet run on the sample database stay out of this count
            if status_label in ("Built and passed", "Built, warnings"):
                passed_count += 1
            built_lines.append(row_md)
        else:
            planned_count += 1
            planned_lines.append(row_md)

    built_md = "\n".join(built_lines)
    planned_md = "\n".join(
        [
            "<details>",
            f"<summary>Planned Module 1 scripts ({planned_count} remaining)</summary>",
            "",
            *planned_lines,
            "",
            "</details>",
        ]
    )
    return built_md, planned_md, (built_count, passed_count), step_counts


def build_token_map(include_full: bool) -> tuple[dict[str, str], dict[str, int]]:
    # Assemble the complete token replacement dictionary from configs and databases
    # Combine config, metadata, step tables, regulatory table, sample metrics, and full metrics
    cfg = settings()
    first_q = cfg["data"]["first_quarter"]
    last_q = cfg["data"]["last_quarter"]
    n_quarters, n_years, y1, y2 = quarter_counts(first_q, last_q)

    tokens: dict[str, str] = {
        "config.first_quarter": first_q,
        "config.last_quarter": last_q,
        "config.data_cut_month": cfg["data"]["data_cut_month"],
        "config.quarters_count": f"{n_quarters:,}",
        "config.years_count": f"{n_years:,}",
        "config.year_span": f"{y1}-{y2}",
        "meta.refreshed_at_ist": now_ist().strftime("%Y-%m-%d %H:%M IST"),
        "meta.mode": (
            "Sample + Full database summary"
            if include_full
            else "Sample database + full-data placeholders"
        ),
        "badge.python": encode_badge(platform.python_version()),
        "badge.duckdb": encode_badge(duckdb.__version__),
        "reg.table": build_regulatory_table(),
    }

    sample_con = connect(sample=True, read_only=True)
    try:
        sample_runs = latest_run_map(sample_con)
        tokens.update(collect_sample_tokens(sample_con, cfg))
    finally:
        sample_con.close()

    full_tokens, full_runs = collect_full_tokens(include_full)
    tokens.update(full_tokens)

    built_md, planned_md, (built_count, passed_count), step_counts = build_run_order_tables(
        include_full=include_full,
        sample_runs=sample_runs,
        full_runs=full_runs,
    )
    total_m1 = len(MODULE_1_STEPS)
    tokens["module.1.run_order_built_table"] = built_md
    tokens["module.1.run_order_planned_details"] = planned_md
    tokens["module.1.total_scripts"] = str(total_m1)
    tokens["module.1.progress"] = f"{built_count} / {total_m1} scripts written, {passed_count} run and passed on the sample database"
    tokens["module.1.status"] = (
        "Complete" if built_count == total_m1 else f"In progress ({built_count}/{total_m1})"
    )
    for mod_num in range(2, 8):
        tokens[f"module.{mod_num}.status"] = "Planned"

    tokens["badge.status"] = encode_badge(f"Module 1: {passed_count}/{total_m1} passed")
    return tokens, step_counts


def render_and_validate(
    template_text: str,
    tokens: dict[str, str],
    step_counts: dict[str, int],
    checks: Checks,
) -> tuple[str, dict[str, int]]:
    # Substitute every template token, verify links and placeholders, and return rendered markdown
    # Combine token-level counts with generated run-order step cell counts
    template_tokens = TOKEN_PATTERN.findall(template_text)
    missing_tokens = sorted({tok for tok in template_tokens if tok not in tokens})
    checks.add(
        "template_tokens_defined",
        len(missing_tokens) == 0,
        "all template tokens resolved"
        if not missing_tokens
        else f"missing tokens: {missing_tokens}",
    )

    counts = {
        "numbers_filled": step_counts["numbers_filled"],
        "tokens_filled": len(template_tokens) - len(missing_tokens),
        "yet_to_be_built": step_counts["yet_to_be_built"],
        "yet_to_be_run": step_counts["yet_to_be_run"],
        "not_refreshed": step_counts["not_refreshed"],
        "planned": step_counts["planned"],
    }

    def replace_match(match: re.Match) -> str:
        # Replace one regex token match and increment the appropriate placeholder or numeric counter
        # Skip generated run-order table blobs because their cells are already counted in step_counts
        key = match.group(1)
        val = tokens.get(key, match.group(0))
        if key in {"module.1.run_order_built_table", "module.1.run_order_planned_details"}:
            return val
        if val == YET_TO_BE_BUILT:
            counts["yet_to_be_built"] += 1
        elif val.startswith(YET_TO_BE_RUN):
            counts["yet_to_be_run"] += 1
        elif val == NOT_REFRESHED_FULL:
            counts["not_refreshed"] += 1
        elif val == "Planned":
            counts["planned"] += 1
        elif (
            key.startswith("sample.")
            or key.startswith("full.")
            or key.startswith("config.")
        ) and any(ch.isdigit() for ch in val):
            counts["numbers_filled"] += 1
        return val

    rendered = TOKEN_PATTERN.sub(replace_match, template_text)
    leftover = TOKEN_PATTERN.findall(rendered)
    checks.add(
        "no_tokens_left",
        len(leftover) == 0,
        "0 unreplaced tokens remaining in README.md"
        if not leftover
        else f"leftover tokens: {leftover}",
    )

    broken_links = []
    local_links_checked = 0
    for target in LINK_PATTERN.findall(rendered):
        clean_target = target.strip().split()[0]
        if (
            clean_target.startswith("http://")
            or clean_target.startswith("https://")
            or clean_target.startswith("#")
            or clean_target.startswith("mailto:")
        ):
            continue
        local_links_checked += 1
        path_only = clean_target.split("#", 1)[0]
        if not (REPO_ROOT / path_only).exists():
            broken_links.append(path_only)

    checks.add(
        "linked_files_exist",
        len(broken_links) == 0,
        f"all {local_links_checked} local links and images exist"
        if not broken_links
        else f"broken links: {broken_links}",
    )

    return rendered, counts


def main() -> None:
    # Render README.md from docs/readme_template.md and print validation results
    # Fail without overwriting if any template token or linked file check fails
    args = parse_args()
    checks = Checks()
    template_text = TEMPLATE_PATH.read_text(encoding="utf-8")
    tokens, step_counts = build_token_map(include_full=args.include_full)
    rendered, counts = render_and_validate(template_text, tokens, step_counts, checks)

    if checks.passed == checks.total:
        README_PATH.write_text(rendered, encoding="utf-8")

    print(
        f"Summary: {counts['numbers_filled']} numbers filled "
        f"({counts['tokens_filled']} tokens total), "
        f"{counts['yet_to_be_built']} \"Yet to be built\" placeholders, "
        f"{counts['yet_to_be_run']} \"Yet to be run\" placeholders, "
        f"{counts['not_refreshed']} \"Not refreshed\" full placeholders, "
        f"{counts['planned']} \"Planned\" placeholders"
    )
    checks.finish()


if __name__ == "__main__":
    main()
