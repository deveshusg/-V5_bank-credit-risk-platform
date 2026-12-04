import argparse
import subprocess
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
# Step 1.04 checks the sample against the full database, so it runs only on the full run
FULL_ONLY = {"1.04"}
# Every Module 1 script in run order with its step number
SCRIPTS = [
    ("1.01", "a_load_and_reconcile/scripts/01_set_up_database.py"),
    ("1.02", "a_load_and_reconcile/scripts/02_reconcile_to_load_log.py"),
    ("1.03", "a_load_and_reconcile/scripts/03_build_economic_data.py"),
    ("1.04", "a_load_and_reconcile/scripts/04_check_samples.py"),
    ("1.04b", "a_load_and_reconcile/scripts/05_build_provisional_outcome.py"),
    ("1.05", "b_data_review/scripts/06_build_data_dictionary.py"),
    ("1.06", "b_data_review/scripts/07_check_data_quality.py"),
    ("1.07", "b_data_review/scripts/08_check_monthly_history.py"),
    ("1.08", "b_data_review/scripts/09_profile_fields.py"),
    ("1.09", "b_data_review/scripts/10_screen_field_pairs.py"),
    ("1.10", "b_data_review/scripts/11_profile_by_vintage_and_state.py"),
    ("1.11a", "b_data_review/scripts/12_concentration_sellers_and_areas.py"),
    ("1.11b", "b_data_review/scripts/13_check_risk_story.py"),
    ("1.12a", "b_data_review/scripts/14_audit_leakage.py"),
    ("1.12b", "b_data_review/scripts/15_build_feature_catalogue.py"),
    ("1.13", "c_clean_data_and_defaults/scripts/16_build_clean_tables.py"),
    ("1.14", "c_clean_data_and_defaults/scripts/17_build_roll_forward.py"),
    ("1.15", "c_clean_data_and_defaults/scripts/18_build_default_episodes.py"),
    ("1.16", "c_clean_data_and_defaults/scripts/19_build_roll_rates.py"),
    ("1.17", "c_clean_data_and_defaults/scripts/20_build_emergence_and_thresholds.py"),
    ("1.18", "c_clean_data_and_defaults/scripts/21_build_vintage_curves.py"),
    ("1.19", "c_clean_data_and_defaults/scripts/22_build_current_ltv.py"),
    ("1.20", "c_clean_data_and_defaults/scripts/23_build_book_snapshots.py"),
    ("1.21", "d_portfolio_analytics/scripts/24_build_population_waterfall.py"),
    ("1.22", "d_portfolio_analytics/scripts/25_build_loan_month_features.py"),
    ("1.23", "d_portfolio_analytics/scripts/26_build_segmentation_tests.py"),
    ("1.24", "d_portfolio_analytics/scripts/27_build_default_outcomes.py"),
    ("1.25", "d_portfolio_analytics/scripts/28_build_forbearance.py"),
    ("1.26", "d_portfolio_analytics/scripts/29_build_economy_links.py"),
    ("1.27", "d_portfolio_analytics/scripts/30_build_cycle_analysis.py"),
    ("1.28", "d_portfolio_analytics/scripts/31_build_portfolio_mix.py"),
    ("1.29", "d_portfolio_analytics/scripts/32_build_representativeness.py"),
    ("1.30", "d_portfolio_analytics/scripts/33_build_survivorship.py"),
    ("1.22b", "e_model_inputs/scripts/34_build_feature_waterfall.py"),
    ("1.31", "e_model_inputs/scripts/35_build_model_samples.py"),
    ("1.32", "e_model_inputs/scripts/36_write_findings.py"),
    ("1.33", "e_model_inputs/scripts/37_write_module_report.py"),
]


def main() -> None:
    # Run every Module 1 script in order on the sample or full database; stop at the first failure
    # --from <step> starts part-way, e.g. --from 1.15 after fixing the default definition
    parser = argparse.ArgumentParser(description="Run all of Module 1 in order")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    parser.add_argument("--from", dest="start", default=SCRIPTS[0][0], help="first step to run, e.g. 1.15")
    args = parser.parse_args()
    steps = [s for s, _ in SCRIPTS]
    if args.start not in steps:
        sys.exit(f"Unknown step {args.start}; steps are {', '.join(steps)}")
    for step, script in SCRIPTS[steps.index(args.start):]:
        if args.sample and step in FULL_ONLY:
            print(f"=== Step {step}: {script} skipped on the sample run (it compares the sample with the full database)",
                  flush=True)
            continue
        print(f"=== Step {step}: {script} (started {time.strftime('%H:%M:%S')})", flush=True)
        t0 = time.time()
        result = subprocess.run([sys.executable, str(MODULE_DIR / script)] + (["--sample"] if args.sample else []))
        print(f"--- Step {step} took {(time.time() - t0) / 60:.1f} min", flush=True)
        if result.returncode != 0:
            sys.exit(f"Stopped: step {step} failed (exit code {result.returncode}). Fix it, then rerun with --from {step}")
    print("Module 1 finished: every step passed" + (" (step 1.04 runs on the full run only)." if args.sample else "."))


if __name__ == "__main__":
    main()
