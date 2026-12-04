import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from residential_mortgages.shared import connect

MODULE_DIR = Path(__file__).resolve().parent
# Every Module 2 script in run order with its step number
SCRIPTS = [
    ("2.1", "scripts/01_build_application_scorecard.py"),
    ("2.2", "scripts/02_build_behavioural_scorecard.py"),
    ("2.3", "scripts/03_build_point_in_time_pd.py"),
    ("2.4", "scripts/04_build_through_the_cycle_pd.py"),
    ("2.5", "scripts/05_check_calibration.py"),
    ("2.6", "scripts/06_build_master_rating_scale.py"),
    ("2.7", "scripts/07_validate_pd.py"),
]


def main() -> None:
    # Run every Module 2 script in order on the sample or full database; stop at the first failure
    # --from <step> starts part-way, e.g. --from 2.1 after fixing an earlier step
    parser = argparse.ArgumentParser(description="Run all of Module 2 in order")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    parser.add_argument("--from", dest="start", default=SCRIPTS[0][0], help="first step to run, e.g. 2.1")
    args = parser.parse_args()
    steps = [s for s, _ in SCRIPTS]
    if args.start not in steps:
        sys.exit(f"Unknown step {args.start}; steps are {', '.join(steps)}")
    for step, script in SCRIPTS[steps.index(args.start):]:
        print(f"=== Step {step}: {script} (started {time.strftime('%H:%M:%S')})", flush=True)
        t0 = time.time()
        result = subprocess.run([sys.executable, str(MODULE_DIR / script)] + (["--sample"] if args.sample else []))
        print(f"--- Step {step} took {(time.time() - t0) / 60:.1f} min", flush=True)
        if result.returncode != 0:
            sys.exit(f"Stopped: step {step} failed (exit code {result.returncode}). Fix it, then rerun with --from {step}")
    print("Module 2 finished: every step passed.")
    # Read overall model verdict from pd_model_verdict separately from script run status
    # Connect read-only so any missing verdict table fails gracefully without mutating the database
    con = connect(sample=args.sample, read_only=True)
    try:
        row = con.execute(
            "SELECT verdict, light, note FROM pd_model_verdict WHERE criterion = 'overall_model_verdict'"
        ).fetchone()
    except Exception:
        row = None
    finally:
        con.close()
    if row is not None:
        print(f"Model verdict ({'sample' if args.sample else 'full'}): {row[0]} ({row[1]}) — {row[2]}")


if __name__ == "__main__":
    main()
