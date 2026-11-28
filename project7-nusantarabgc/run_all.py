#!/usr/bin/env python3
"""
Single-command reproducible pipeline runner for Project 4 (NusantaraBGC).
Executes stages 01 through 05 sequentially with strict verification checks.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Step 01: Curate Indonesian vs. Global Extreme BGC & MIBiG Reference Catalogs", "src/01_curate_extreme_metagenome_bgcs.py"),
    ("Step 02: Biogeography & Baas Becking Hypothesis Statistical Testing (FDR)", "src/02_biogeography_hypothesis_test.py"),
    ("Step 03: RDKit Morgan Fingerprint Chemical Space & GCF Novelty Network", "src/03_rdkit_novelty_network.py"),
    ("Step 04: Multi-Criteria Prioritization vs. Simple Naive & Random Baselines", "src/04_prioritization_vs_naive_baseline.py"),
    ("Step 05: RDKit 2D Chemical Depiction of Top Prioritized Orphan BGC Scaffolds", "src/05_depict_top_scaffolds.py"),
]


def main() -> int:
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    print("=" * 84)
    print(" NusantaraBGC — Comparative Extreme Microbiome BGC Mining & RDKit Novelty Pipeline")
    print("=" * 84)
    t0 = time.time()

    for label, rel_script in STEPS:
        script_path = PROJECT_ROOT / rel_script
        print(f"\n>>> Running {label}")
        print(f"    Script: {script_path}")
        step_start = time.time()
        res = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            check=False,
        )
        if res.returncode != 0:
            print(f"[ERROR] {rel_script} exited with code {res.returncode}", file=sys.stderr)
            return res.returncode
        print(f"    Completed in {time.time() - step_start:.2f}s")

    total_s = time.time() - t0
    print("\n" + "=" * 84)
    print(f" All 5 NusantaraBGC pipeline stages completed successfully in {total_s:.2f}s.")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
