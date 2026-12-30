"""
run_all.py
==========
Single reproducible CLI entry point for the ColiAudit pipeline.

Usage:
  python run_all.py                 # Offline deterministic run (Modules 01 -> 02 -> 03)
  python run_all.py --refresh-ncbi  # Re-stream fresh data from NCBI FTP first (Module 00 -> 03)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(script_rel: str) -> None:
    script = ROOT / script_rel
    print(f"\n{'=' * 72}\nRunning {script_rel}\n{'=' * 72}", flush=True)
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(script)], cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({script_rel}) with exit code {proc.returncode}")
    print(f"[OK] {script_rel} finished in {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the ColiAudit end-to-end E. coli AMR audit pipeline.")
    parser.add_argument(
        "--refresh-ncbi",
        action="store_true",
        help="Re-download and filter the raw E. coli AST cohort from NCBI Pathogen Detection FTP.",
    )
    args = parser.parse_args()

    t_start = time.time()
    steps = [
        "src/01_cohort_data_audit.py",
        "src/02_gene_association_and_discordance.py",
        "src/03_leakage_and_domain_benchmark.py",
    ]
    if args.refresh_ncbi:
        steps.insert(0, "src/00_download_ncbi_cohort.py")

    for step in steps:
        run_step(step)

    print(f"\n{'=' * 72}\nColiAudit pipeline completed successfully in {time.time() - t_start:.1f}s.\n{'=' * 72}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
