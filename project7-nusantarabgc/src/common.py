"""
Shared utilities, configuration loading, Benjamini-Hochberg FDR correction,
and publication-grade plotting setup for NusantaraBGC.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Sequence

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Load config.yaml from project root."""
    path = config_path or (PROJECT_ROOT / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs() -> None:
    """Ensure all required data and results subdirectories exist."""
    for rel in [
        "data/raw",
        "data/processed",
        "results/tables",
        "results/figures",
        "reports",
    ]:
        (PROJECT_ROOT / rel).mkdir(parents=True, exist_ok=True)


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> np.ndarray:
    """
    Compute Benjamini-Hochberg False Discovery Rate (FDR) adjusted q-values.
    Preserves original ordering and clips q-values to [0.0, 1.0].
    """
    p_arr = np.asarray(p_values, dtype=float)
    n = len(p_arr)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_arr)
    ranked_p = p_arr[order]
    ranks = np.arange(1, n + 1, dtype=float)
    raw_q = ranked_p * n / ranks
    # Enforce monotonicity from largest rank downwards
    mono_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    mono_q = np.clip(mono_q, 0.0, 1.0)
    q_out = np.empty(n, dtype=float)
    q_out[order] = mono_q
    return q_out


def set_publication_style() -> None:
    """Configure Matplotlib/Seaborn aesthetics for publication-grade figures."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
