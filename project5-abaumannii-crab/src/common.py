"""
Shared utilities, configuration loader, statistical helpers (Benjamini-Hochberg FDR,
Fisher's exact test with Haldane-Anscombe odds ratios, Jaccard distances, bootstrap CIs),
and publication plotting theme for Project 5 (Acinetobacter baumannii CRAB).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_directories(cfg: Dict[str, Any] | None = None) -> Dict[str, Path]:
    """Ensure all required data and results subdirectories exist."""
    if cfg is None:
        cfg = load_config()
    paths_cfg = cfg["paths"]
    resolved: Dict[str, Path] = {}
    for key, rel_path in paths_cfg.items():
        full_path = PROJECT_ROOT / rel_path
        full_path.mkdir(parents=True, exist_ok=True)
        resolved[key] = full_path
    return resolved


def set_publication_style() -> None:
    """Configure matplotlib for high-DPI publication-grade biological figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def benjamini_hochberg_fdr(p_values: Iterable[float]) -> np.ndarray:
    """
    Compute Benjamini-Hochberg FDR-adjusted q-values in [0, 1].
    Preserves original ordering and guarantees monotonicity.
    """
    p_arr = np.asarray(list(p_values), dtype=float)
    n = len(p_arr)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_arr)
    ranked_p = p_arr[order]
    ranks = np.arange(1, n + 1, dtype=float)
    q_ranked = ranked_p * (n / ranks)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q_out = np.empty(n, dtype=float)
    q_out[order] = q_ranked
    return q_out


def fisher_2x2_with_or(
    a_both: int,
    b_only1: int,
    c_only2: int,
    d_neither: int,
) -> Tuple[float, float, float, float]:
    """
    Perform two-sided Fisher's exact test on a 2x2 contingency table and
    compute the Haldane-Anscombe corrected Odds Ratio and 95% confidence interval.
    """
    table = np.array([[a_both, b_only1], [c_only2, d_neither]], dtype=int)
    _, p_val = stats.fisher_exact(table, alternative="two-sided")

    # Haldane-Anscombe +0.5 correction avoids division by zero
    a_c = a_both + 0.5
    b_c = b_only1 + 0.5
    c_c = c_only2 + 0.5
    d_c = d_neither + 0.5
    odds_ratio = (a_c * d_c) / (b_c * c_c)
    se_log_or = np.sqrt(1.0 / a_c + 1.0 / b_c + 1.0 / c_c + 1.0 / d_c)
    log_or = np.log(odds_ratio)
    ci_low = float(np.exp(log_or - 1.96 * se_log_or))
    ci_high = float(np.exp(log_or + 1.96 * se_log_or))
    return float(odds_ratio), ci_low, ci_high, float(p_val)


def pairwise_jaccard_distance(binary_matrix: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Jaccard distance matrix (1 - intersection/union)
    across rows of a binary (0/1) presence/absence matrix.
    """
    X = (np.asarray(binary_matrix) > 0).astype(float)
    n = X.shape[0]
    inter = X @ X.T
    row_sums = X.sum(axis=1, keepdims=True)
    union = row_sums + row_sums.T - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, inter / union, 1.0)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return dist
