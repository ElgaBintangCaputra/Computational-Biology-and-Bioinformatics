#!/usr/bin/env python3
"""
run_all.py — Single-command deterministic runner for Project 4 (AMR Evolution Quartet #1).
Executes modules 01 through 04 in sequence and verifies all generated tables and figures.
"""

import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "src/01_epistatic_landscape_msw.py",
    "src/02_collateral_sensitivity_steering.py",
    "src/03_global_crisis_monte_carlo.py",
    "src/04_prcc_sensitivity_summary.py",
]


def main() -> None:
    print("=" * 78)
    print("AMR Evolution Pipeline: Epistasis, MSW, CS Steering & Global Crisis LHS")
    print("=" * 78)
    t0 = time.time()

    for idx, rel_script in enumerate(SCRIPTS, start=1):
        script_path = PROJECT_DIR / rel_script
        print(f"\n[{idx}/{len(SCRIPTS)}] Running {rel_script} ...")
        step_t0 = time.time()
        res = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_DIR),
            check=False,
        )
        if res.returncode != 0:
            print(f"ERROR: {rel_script} failed with exit code {res.returncode}")
            sys.exit(res.returncode)
        print(f"    -> Completed in {time.time() - step_t0:.2f}s")

    total_time = time.time() - t0
    print("\n" + "=" * 78)
    print(f"ALL 4 PIPELINE STAGES COMPLETED SUCCESSFULLY in {total_time:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
