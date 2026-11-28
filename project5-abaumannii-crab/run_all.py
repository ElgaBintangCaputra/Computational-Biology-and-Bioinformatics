"""
Single-command reproducible orchestrator for Project 5:
Acinetobacter baumannii (CRAB) Comparative Pangenomics, AbaR Resistance Island
Architecture, and Efflux/Porin Companion Module.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Step 01: Fetch NCBI Acinetobacter baumannii Genomes & Resistome Matrix", "src/01_fetch_ncbi_abaumannii.py"),
    ("Step 02: Pangenome Core/Accessory & AbaR Resistance Island Architecture", "src/02_pangenome_abar_architecture.py"),
    ("Step 03: Carbapenemase Phylogeography & Mobile Genetic Element Context", "src/03_carbapenemase_phylogeography.py"),
    ("Step 04: Efflux (adeRS/adeN) & Porin (carO) Companion Module vs Naive Baseline", "src/04_efflux_porin_companion_module.py"),
    ("Step 05: comM AbaR Resistance Island & Tn2006/Tn2008 Synteny Visualization", "src/05_island_synteny_visualization.py"),
]


def main() -> int:
    print("=" * 84)
    print("ACINETOBACTER BAUMANNII (CRAB) PANGENOMICS & ABAR ISLAND PIPELINE")
    print("=" * 84)
    t0 = time.time()

    for label, rel_script in STEPS:
        script_path = PROJECT_ROOT / rel_script
        print(f"\n>>> Running {label} ({rel_script})...")
        step_t0 = time.time()
        res = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            check=False,
        )
        if res.returncode != 0:
            print(f"[ERROR] Failed at {rel_script} with exit code {res.returncode}")
            return res.returncode
        print(f"    Completed in {time.time() - step_t0:.2f}s")

    print("\n" + "=" * 84)
    print(f"ALL 5 PIPELINE STEPS COMPLETED SUCCESSFULLY IN {time.time() - t0:.2f}s")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
