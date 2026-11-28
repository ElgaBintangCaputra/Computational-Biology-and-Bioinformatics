"""
Common utilities, mathematical population genetics primitives, and plotting styles
for Project 6 (AMR Quartet Project 3): OMNILYSE.

STRICT SCOPE & SAFETY BOUNDARY:
- Purely mathematical, analytical, and stochastic population genetics / PK-PD modeling.
- No de novo chemical structure generation, peptide sequence design, SMILES, or synthesis.
- Explicitly restricted to Gram-Positive pathogens (Staphylococcus aureus MRSA/VISA/VRSA
  and Enterococcus faecium VRE) where peptidoglycan & Lipid II are accessible without
  an outer membrane barrier.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_omnilyse"))

import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"


def ensure_directories() -> None:
    """Ensure results and reports directories exist."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load configuration parameters from config.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_pub_style() -> None:
    """Configure Matplotlib for publication-grade figures."""
    plt.rcParams.update(
        {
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
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def compute_naive_single_target_escape(n_cum: float, mu_1: float) -> float:
    """
    Naive Baseline 1: Classical Luria-Delbruck / Moran single-target escape probability.
    P_{naive,1} = 1 - exp(-N_{cum} * mu_1)
    Uses -expm1(-x) to preserve floating-point accuracy across 300 orders of magnitude.
    """
    if n_cum < 0 or mu_1 < 0:
        raise ValueError("n_cum and mu_1 must be non-negative.")
    hazard = float(n_cum) * float(mu_1)
    prob = float(-np.expm1(-hazard))
    return float(np.clip(prob, 0.0, 1.0))


def compute_naive_independent_multitarget_rate(mu_loci: Sequence[float]) -> float:
    """
    Naive Baseline 2 per-division rate: Independent locus multiplication model.
    mu_{naive,indep} = prod_{i=1}^k mu_i
    For k=3 and mu_i = 1e-9, yields the flawed 10^-27 per-division rate.
    """
    if not mu_loci:
        raise ValueError("mu_loci must contain at least one locus mutation rate.")
    arr = np.asarray(mu_loci, dtype=np.float64)
    if np.any(arr < 0):
        raise ValueError("All mutation rates must be non-negative.")
    return float(np.prod(arr))


def compute_naive_independent_escape(n_cum: float, mu_loci: Sequence[float]) -> float:
    """
    Naive Baseline 2 escape probability:
    P_{naive,indep} = 1 - exp(-N_{cum} * prod_{i=1}^k mu_i)
    """
    if n_cum < 0:
        raise ValueError("n_cum must be non-negative.")
    rate = compute_naive_independent_multitarget_rate(mu_loci)
    prob = float(-np.expm1(-float(n_cum) * rate))
    return float(np.clip(prob, 0.0, 1.0))


def compute_realistic_escape_components(
    mu_loci: Sequence[float],
    rho: float,
    mu_pleio_base: float,
    gamma_hgt: float,
    i_reservoir: float = 1.0,
    fitness_cost: float = 0.0,
) -> dict[str, float]:
    """
    Compute the decomposed hazard rates of our Realistic Correlated + HGT Escape Model:
      lambda_eff = mu_indep(k, rho) + mu_pleio(rho, c) + gamma_hgt_eff(gamma_hgt, I_res, c)

    Key properties:
    1. When rho == 0 and gamma_hgt == 0:
       mu_indep(k, 0) = prod_{i=1}^k mu_i (e.g., 10^-27 for k=3, mu_i=1e-9),
       mu_pleio(0) = 0, gamma_hgt_eff = 0 -> recovers the exact naive 10^-27 limit.
    2. For rho > 0:
       Pleiotropic envelope mutations (mprF, dltABCD, walKR/vraSR cell-wall thickening)
       couple targets with rate mu_pleio_base * (rho ** 1.5) * exp(-4.0 * fitness_cost),
       while effective multi-locus rate scales as (prod mu_i)^(1 - rho).
    3. For gamma_hgt > 0 and i_reservoir > 0:
       Preformed HGT operons (e.g., vanA Tn1546) enter at gamma_hgt * i_reservoir * exp(-1.5 * fitness_cost).
    """
    if not (0.0 <= rho <= 1.0):
        raise ValueError(f"Correlation parameter rho must be in [0, 1], got {rho}")
    if gamma_hgt < 0.0 or mu_pleio_base < 0.0 or i_reservoir < 0.0:
        raise ValueError("Rates and reservoir indicator must be non-negative.")
    if not (0.0 <= fitness_cost < 1.0):
        raise ValueError(f"fitness_cost must be in [0, 1), got {fitness_cost}")

    base_prod = compute_naive_independent_multitarget_rate(mu_loci)
    if base_prod == 0.0:
        mu_indep_corr = 0.0
    else:
        mu_indep_corr = float(base_prod ** (1.0 - rho))

    pleio_survival_factor = float(np.exp(-6.5 * fitness_cost))
    mu_pleio = float(mu_pleio_base * (rho ** 2.0) * pleio_survival_factor)

    hgt_survival_factor = float(np.exp(-1.5 * fitness_cost))
    gamma_eff = float(gamma_hgt * i_reservoir * hgt_survival_factor)

    total_rate = float(mu_indep_corr + mu_pleio + gamma_eff)
    return {
        "mu_indep_correlated": mu_indep_corr,
        "mu_pleiotropic": mu_pleio,
        "gamma_hgt_effective": gamma_eff,
        "total_effective_rate": total_rate,
    }


def compute_realistic_escape_probability(
    n_cum: float,
    mu_loci: Sequence[float],
    rho: float,
    mu_pleio_base: float,
    gamma_hgt: float,
    i_reservoir: float = 1.0,
    fitness_cost: float = 0.0,
) -> float:
    """
    Realistic Correlated + HGT Escape Probability:
    P_{escape}(N_{cum}, rho, gamma_{HGT}) =
        1 - exp(-N_{cum} * [mu_{indep}(k, rho) + mu_{pleio}(rho) + gamma_{HGT} * I_{reservoir}])
    """
    if n_cum < 0.0:
        raise ValueError("n_cum must be non-negative.")
    comps = compute_realistic_escape_components(
        mu_loci=mu_loci,
        rho=rho,
        mu_pleio_base=mu_pleio_base,
        gamma_hgt=gamma_hgt,
        i_reservoir=i_reservoir,
        fitness_cost=fitness_cost,
    )
    hazard = float(n_cum) * comps["total_effective_rate"]
    prob = float(-np.expm1(-hazard))
    return float(np.clip(prob, 0.0, 1.0))
