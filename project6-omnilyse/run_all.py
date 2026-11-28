#!/usr/bin/env python3
"""
Master execution runner for Project 6 (AMR Quartet Project 3): OMNILYSE.
Executes steps 01 through 04 sequentially with deterministic seeding and verifies outputs.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parent
    scripts = [
        "src/01_escape_probability_framework.py",
        "src/02_lipid2_vana_hgt_dynamics.py",
        "src/03_falsifiable_hypothesis_regime_test.py",
        "src/04_pkpd_immune_synergy_ode.py",
    ]

    print("=" * 78)
    print("PROJECT 6 (AMR QUARTET #3) - OMNILYSE PIPELINE RUNNER")
    print("Scope: Gram-Positive Resistance-Suppressing Multi-Mechanism Population Genetics")
    print("Safety Boundary: Mathematical & Stochastic Evolutionary Modeling Only")
    print("=" * 78)

    t0 = time.time()
    for rel_script in scripts:
        script_path = project_root / rel_script
        print(f"\n[RUNNING] {rel_script} ...")
        step_start = time.time()
        res = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(project_root),
            check=False,
        )
        if res.returncode != 0:
            print(f"[ERROR] {rel_script} failed with exit code {res.returncode}")
            return res.returncode
        print(f"[DONE] {rel_script} ({time.time() - step_start:.2f}s)")

    expected_outputs = [
        "results/tables/01_naive_vs_realistic_escape_rates.csv",
        "results/tables/01_phase_diagram_escape_prob.csv",
        "results/figures/01_naive_vs_correlated_escape_curves.png",
        "results/tables/02_lipid2_vana_vs_pyrophosphate_dynamics.csv",
        "results/figures/02_stochastic_clearance_vs_escape_time.png",
        "results/tables/03_hypothesis_falsification_boundary.csv",
        "results/tables/03_regime_comparison_metrics.csv",
        "results/figures/03_falsification_phase_boundary.png",
        "results/tables/04_pkpd_immune_trajectories.csv",
        "results/figures/04_pkpd_mutant_suppression_window.png",
    ]

    missing = [p for p in expected_outputs if not (project_root / p).exists()]
    if missing:
        print(f"\n[ERROR] Missing expected outputs: {missing}")
        return 1

    print("\n" + "=" * 78)
    print(f"ALL 4 PIPELINE STAGES COMPLETED SUCCESSFULLY in {time.time() - t0:.2f}s.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
