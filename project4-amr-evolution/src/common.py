"""
src/common.py — Shared helpers, deterministic RNG seeding, paths, and publication
matplotlib styling for Project 4: AMR Evolution, CS Steering, & Global Crisis LHS.
"""

from pathlib import Path
from typing import Any, Dict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def ensure_dirs() -> None:
    """Create all output directories if they do not exist."""
    for d in (DATA_PROCESSED_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_config() -> Dict[str, Any]:
    """Load configuration dictionary from config.yaml."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_rng(offset: int = 0) -> np.random.Generator:
    """Return a deterministic NumPy PCG64 Generator seeded from config.yaml."""
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"]) + int(offset)
    return np.random.default_rng(seed)


def set_publication_style() -> None:
    """Apply clean, high-contrast publication figure styling."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "grid.alpha": 0.30,
        "grid.linestyle": "--",
    })
