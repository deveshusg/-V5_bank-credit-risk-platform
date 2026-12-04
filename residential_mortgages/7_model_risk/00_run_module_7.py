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
SCRIPTS = [
    ("7.1", "scripts/01_build_model_inventory.py"),
    ("7.2", "scripts/02_write_conceptual_soundness.py"),
    ("7.3", "scripts/03_write_validation_reports.py"),
    ("7.4", "scripts/04_build_monitoring_dashboard.py"),
]


def main() -> None:
    # Run every built Module 7 script in order on the sample or full database; stop on first failure
    # Support --from <step> to resume part-way after fixing an earlier step
    parser = argparse.ArgumentParser(description="Run all of Module 7 in order")
    parser.add_argument("--sample", action="store_true", help="run on the sample database")
    parser.add_argument("--from", dest="start", default=SCRIPTS[0][0], help="first step to run, e.g. 7.1")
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
    print("Module 7 finished: every step passed.")
    # Read optional module verdict table separately from script run status
    # Connect read-only so a missing verdict table fails gracefully without mutating the database
    con = connect(sample=args.sample, read_only=True)
    try:
        row = con.execute(
            "SELECT verdict, light, note FROM model_risk_verdict WHERE criterion = 'overall_model_verdict'"
        ).fetchone()
    except Exception:
        row = None
    finally:
        con.close()
    if row is not None:
        print(f"Model verdict ({'sample' if args.sample else 'full'}): {row[0]} ({row[1]}) -- {row[2]}")


if __name__ == "__main__":
    main()
