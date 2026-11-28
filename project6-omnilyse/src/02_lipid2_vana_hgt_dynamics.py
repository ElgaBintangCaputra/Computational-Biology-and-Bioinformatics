#!/usr/bin/env python3
"""
Step 02: Stochastic Gillespie / Tau-Leaping Population Dynamics of Lipid II
Escape Routes in Gram-Positive Bacteria (S. aureus MRSA/VISA/VRSA & E. faecium VRE).

Models two distinct evolutionary escape routes:
- Route A (D-Ala-D-Ala Terminal Binders, e.g., Vancomycin class):
  Vulnerable to horizontal acquisition of vanA/vanB operon (D-Ala-D-Ala -> D-Ala-D-Lac,
  1,000x affinity loss, low fitness cost c=0.06) and stepwise VISA wall thickening.
- Route B (Lipid II Pyrophosphate-Sugar Backbone Binder + Catalytic Endolysin):
  Bypasses vanA D-Ala-D-Lac substitution (pyrophosphate is invariant to vanA),
  but subject to pleiotropic surface-charge/envelope thickening decoys with high
  metabolic fitness cost (c in [0.18, 0.34]).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FIGURES_DIR,
    TABLES_DIR,
    ensure_directories,
    load_config,
    set_pub_style,
)


def simulate_tau_leaping_cohort(
    rng: np.random.Generator,
    n_replicates: int,
    max_days: float,
    dt: float,
    n0_wt: float,
    carrying_capacity: float,
    r_wt: float,
    k_kill_wt: float,
    mu_escape: float,
    gamma_hgt: float,
    fitness_cost: float,
    k_kill_mut_residual: float,
    emergence_threshold: float = 1.0e5,
) -> dict[str, Any]:
    """
    Vectorized stochastic tau-leaping simulation across M=n_replicates trajectories.
    Tracks Wild-Type (N_wt), Chromosomal Pleiotropic Mutant (N_mut), and HGT-Acquired (N_hgt)
    Gram-positive bacterial subpopulations under bactericidal therapy and innate immune drag.
    """
    n_steps = int(np.round(max_days / dt))
    time_grid = np.linspace(0.0, max_days, n_steps + 1)

    n_wt = np.full(n_replicates, float(n0_wt), dtype=np.float64)
    n_mut = np.zeros(n_replicates, dtype=np.float64)
    n_hgt = np.zeros(n_replicates, dtype=np.float64)

    emergence_time = np.full(n_replicates, np.nan, dtype=np.float64)
    clearance_time = np.full(n_replicates, np.nan, dtype=np.float64)

    wt_median_traj = np.zeros(n_steps + 1, dtype=np.float64)
    res_median_traj = np.zeros(n_steps + 1, dtype=np.float64)
    res_q90_traj = np.zeros(n_steps + 1, dtype=np.float64)
    escape_cum_frac = np.zeros(n_steps + 1, dtype=np.float64)

    wt_median_traj[0] = float(np.median(n_wt))
    res_median_traj[0] = 0.0
    res_q90_traj[0] = 0.0
    escape_cum_frac[0] = 0.0

    r_mut = r_wt * (1.0 - fitness_cost)
    r_hgt = r_wt * (1.0 - min(fitness_cost, 0.06))  # vanA inducible operon has low basal cost

    for step in range(1, n_steps + 1):
        t_now = time_grid[step]
        n_tot = n_wt + n_mut + n_hgt
        logistic_factor = np.clip(1.0 - n_tot / carrying_capacity, 0.0, 1.0)

        # Saturable innate neutrophil phagocytosis (saturates above 10^8 CFU)
        immune_rate = 1.6 / (1.0 + n_tot / 1.0e8)

        # Wild-type division, de novo pleiotropic mutation, HGT acquisition, and killing
        wt_births_mean = np.maximum(n_wt * r_wt * logistic_factor * dt, 0.0)
        wt_deaths_mean = np.maximum(n_wt * (k_kill_wt + immune_rate) * dt, 0.0)

        mut_de_novo_mean = np.maximum(wt_births_mean * mu_escape, 0.0)
        hgt_transfer_mean = np.maximum(wt_births_mean * gamma_hgt, 0.0)

        mut_events = rng.poisson(lam=np.minimum(mut_de_novo_mean, 1e9)).astype(np.float64)
        hgt_events = rng.poisson(lam=np.minimum(hgt_transfer_mean, 1e9)).astype(np.float64)

        # Update wild-type population (hybrid Gaussian/Poisson tau-leaping)
        net_wt_change = wt_births_mean - wt_deaths_mean - mut_events - hgt_events
        wt_noise = rng.normal(0.0, np.sqrt(np.maximum(wt_births_mean + wt_deaths_mean, 0.0)))
        n_wt = np.maximum(n_wt + net_wt_change + wt_noise, 0.0)
        n_wt = np.where(n_wt < 1.0, 0.0, n_wt)

        # Update chromosomal pleiotropic mutant population
        mut_births_mean = np.maximum(n_mut * r_mut * logistic_factor * dt, 0.0)
        mut_deaths_mean = np.maximum(n_mut * (k_kill_mut_residual + immune_rate) * dt, 0.0)
        mut_births = np.where(
            mut_births_mean < 100.0,
            rng.poisson(lam=mut_births_mean),
            mut_births_mean + rng.normal(0.0, np.sqrt(mut_births_mean)),
        )
        mut_deaths = np.where(
            mut_deaths_mean < 100.0,
            rng.poisson(lam=mut_deaths_mean),
            mut_deaths_mean + rng.normal(0.0, np.sqrt(mut_deaths_mean)),
        )
        n_mut = np.maximum(n_mut + mut_events + mut_births - mut_deaths, 0.0)
        n_mut = np.where(n_mut < 1.0, 0.0, n_mut)

        # Update HGT-acquired resistant population (vanA)
        hgt_births_mean = np.maximum(n_hgt * r_hgt * logistic_factor * dt, 0.0)
        hgt_deaths_mean = np.maximum(n_hgt * (0.25 * k_kill_mut_residual + immune_rate) * dt, 0.0)
        hgt_births = np.where(
            hgt_births_mean < 100.0,
            rng.poisson(lam=hgt_births_mean),
            hgt_births_mean + rng.normal(0.0, np.sqrt(hgt_births_mean)),
        )
        hgt_deaths = np.where(
            hgt_deaths_mean < 100.0,
            rng.poisson(lam=hgt_deaths_mean),
            hgt_deaths_mean + rng.normal(0.0, np.sqrt(hgt_deaths_mean)),
        )
        n_hgt = np.maximum(n_hgt + hgt_events + hgt_births - hgt_deaths, 0.0)
        n_hgt = np.where(n_hgt < 1.0, 0.0, n_hgt)

        n_res = n_mut + n_hgt
        newly_emerged = np.isnan(emergence_time) & (n_res >= emergence_threshold)
        emergence_time[newly_emerged] = t_now

        newly_cleared = np.isnan(clearance_time) & ((n_wt + n_res) < 1.0)
        clearance_time[newly_cleared] = t_now

        wt_median_traj[step] = float(np.median(n_wt))
        res_median_traj[step] = float(np.median(n_res))
        res_q90_traj[step] = float(np.percentile(n_res, 90))
        escape_cum_frac[step] = float(np.mean(~np.isnan(emergence_time)))

    escaped_mask = ~np.isnan(emergence_time)
    cleared_mask = (n_wt + n_mut + n_hgt) < 1.0
    escape_prob = float(np.mean(escaped_mask))
    clearance_prob = float(np.mean(cleared_mask))

    # Compute tau_50 (median time to resistance emergence; >max_days if <50% escape)
    if escape_prob >= 0.50:
        filled_times = np.where(np.isnan(emergence_time), max_days + 10.0, emergence_time)
        tau_50 = float(np.median(filled_times))
    else:
        tau_50 = float(max_days)  # right-censored at 30 days (>30d)

    mean_emerged_day = (
        float(np.mean(emergence_time[escaped_mask])) if np.any(escaped_mask) else np.nan
    )

    return {
        "time_grid": time_grid,
        "wt_median_traj": wt_median_traj,
        "res_median_traj": res_median_traj,
        "res_q90_traj": res_q90_traj,
        "escape_cum_frac": escape_cum_frac,
        "escape_prob": escape_prob,
        "clearance_prob": clearance_prob,
        "tau_50_days": tau_50,
        "tau_50_censored": escape_prob < 0.50,
        "mean_emergence_day_among_escaped": mean_emerged_day,
    }


def run_lipid2_dynamics() -> None:
    ensure_directories()
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"] + 101)
    p = cfg["lipid2_dynamics_params"]

    n_rep = int(p["n_replicates"])
    max_days = float(p["max_days"])
    dt = float(p["dt_days"])
    n0 = float(p["initial_inoculum_N0"])
    K = float(p["carrying_capacity_K"])
    r_wt = float(p["growth_rate_wt_per_day"])
    k_kill = float(p["bactericidal_kill_rate_per_day"])

    regimes = [
        {
            "regime_id": "route0_single_target_monotherapy",
            "regime_label": "Single-Target Antibiotic Monotherapy (rpoB/gyrA)",
            "target_chemistry": "Single Protein Enzyme Pocket",
            "vana_affinity_fold_loss": 1.0,
            "mu_escape": 1.5e-7,
            "gamma_hgt": 0.0,
            "fitness_cost": 0.03,
            "k_kill_mut_residual": 1.2,
            "color": "#d62728",
            "ls": "-",
        },
        {
            "regime_id": "routeA1_glycopeptide_polymicrobial_vana_hgt",
            "regime_label": "Route A1: D-Ala-D-Ala Glycopeptide (Polymicrobial vanA HGT Reservoir)",
            "target_chemistry": "Lipid II C-terminal D-Ala-D-Ala Dipeptide",
            "vana_affinity_fold_loss": float(p["vana_affinity_fold_loss_glycopeptide"]),
            "mu_escape": float(p["mu_visa_stepwise"]),
            "gamma_hgt": float(p["gamma_hgt_vana_polymicrobial"]),
            "fitness_cost": float(p["fitness_cost_vana"]),
            "k_kill_mut_residual": 1.5,
            "color": "#ff7f0e",
            "ls": "--",
        },
        {
            "regime_id": "routeA2_glycopeptide_visa_stepwise",
            "regime_label": "Route A2: D-Ala-D-Ala Glycopeptide (Low-HGT / VISA Wall-Thickening Route)",
            "target_chemistry": "Lipid II C-terminal D-Ala-D-Ala Dipeptide",
            "vana_affinity_fold_loss": float(p["vana_affinity_fold_loss_glycopeptide"]),
            "mu_escape": float(p["mu_visa_stepwise"]),
            "gamma_hgt": float(p["gamma_hgt_vana_low_reservoir"]),
            "fitness_cost": float(p["fitness_cost_visa"]),
            "k_kill_mut_residual": 3.2,
            "color": "#9467bd",
            "ls": "-.",
        },
        {
            "regime_id": "routeB1_pyrophosphate_binder_monotherapy",
            "regime_label": "Route B1: Lipid II Pyrophosphate-Binder Single Agent (vanA-Invariant, mprF Route)",
            "target_chemistry": "Lipid II Pyrophosphate-MurNAc Sugar Cage",
            "vana_affinity_fold_loss": float(p["vana_affinity_fold_loss_pyrophosphate"]),
            "mu_escape": float(p["mu_pyro_single_agent_pleio"]),
            "gamma_hgt": 0.0,  # Pyrophosphate is invariant to vanA D-Ala-D-Lac remodeling
            "fitness_cost": float(p["fitness_cost_pyro_single"]),
            "k_kill_mut_residual": 4.2,
            "color": "#1f77b4",
            "ls": ":",
        },
        {
            "regime_id": "routeB2_pyrophosphate_plus_endolysin_dual",
            "regime_label": "Route B2: Dual Pyrophosphate-Binder + Catalytic Endolysin Regimen",
            "target_chemistry": "Lipid II Pyrophosphate Cage + Peptidoglycan Crossbridge Bond",
            "vana_affinity_fold_loss": float(p["vana_affinity_fold_loss_pyrophosphate"]),
            "mu_escape": float(p["mu_pyro_endolysin_dual_pleio"]),
            "gamma_hgt": 0.0,  # Invariant to vanA D-Ala-D-Lac substitution
            "fitness_cost": float(p["fitness_cost_pyro_endolysin_dual"]),
            "k_kill_mut_residual": 6.8,
            "color": "#2ca02c",
            "ls": "-",
        },
    ]

    summary_rows = []
    sim_results = {}

    for reg in regimes:
        res = simulate_tau_leaping_cohort(
            rng=rng,
            n_replicates=n_rep,
            max_days=max_days,
            dt=dt,
            n0_wt=n0,
            carrying_capacity=K,
            r_wt=r_wt,
            k_kill_wt=k_kill,
            mu_escape=reg["mu_escape"],
            gamma_hgt=reg["gamma_hgt"],
            fitness_cost=reg["fitness_cost"],
            k_kill_mut_residual=reg["k_kill_mut_residual"],
        )
        sim_results[reg["regime_id"]] = res

        summary_rows.append(
            {
                "regime_id": reg["regime_id"],
                "regime_label": reg["regime_label"],
                "target_chemistry": reg["target_chemistry"],
                "n_replicates": n_rep,
                "initial_inoculum_N0_cfu": n0,
                "vana_affinity_fold_loss": reg["vana_affinity_fold_loss"],
                "mu_chromosomal_pleio_per_div": reg["mu_escape"],
                "gamma_hgt_vana_per_div": reg["gamma_hgt"],
                "metabolic_fitness_cost_c": reg["fitness_cost"],
                "clearance_probability_30d": res["clearance_prob"],
                "escape_probability_30d": res["escape_prob"],
                "tau_50_resistance_emergence_days": res["tau_50_days"],
                "tau_50_right_censored_gt_30d": res["tau_50_censored"],
                "mean_emergence_day_among_escaped": res[
                    "mean_emergence_day_among_escaped"
                ],
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    out_csv = TABLES_DIR / "02_lipid2_vana_vs_pyrophosphate_dynamics.csv"
    df_summary.to_csv(out_csv, index=False)

    # -------------------------------------------------------------------------
    # Figure 2: 3-Panel Stochastic Escape & Clearance Dynamics
    # -------------------------------------------------------------------------
    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Cumulative Probability of Resistance Emergence over 30 Days
    ax0 = axes[0]
    for reg in regimes:
        res = sim_results[reg["regime_id"]]
        ax0.plot(
            res["time_grid"],
            100.0 * res["escape_cum_frac"],
            color=reg["color"],
            linestyle=reg["ls"],
            linewidth=2.3,
            label=reg["regime_label"].split("(")[0].strip(),
        )
    ax0.axhline(50.0, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
    ax0.text(1.0, 52.0, "tau_50 Emergence Median (50%)", fontsize=8, fontweight="bold")
    ax0.set_xlabel("Treatment Duration (Days)")
    ax0.set_ylabel("Cumulative Escape Incidence (%)")
    ax0.set_title("A. Stochastic Resistance Emergence Kinetics (M=500)")
    ax0.set_xlim(0, max_days)
    ax0.set_ylim(-2, 103)
    ax0.legend(loc="center right", frameon=True, fontsize=7.8)

    # Panel B: 90th-Percentile Resistant Subpopulation Trajectories (Log10 CFU)
    ax1 = axes[1]
    for reg in regimes:
        res = sim_results[reg["regime_id"]]
        ax1.plot(
            res["time_grid"],
            np.log10(np.maximum(res["res_q90_traj"], 1.0)),
            color=reg["color"],
            linestyle=reg["ls"],
            linewidth=2.2,
            label=reg["regime_label"].split("(")[0].strip(),
        )
    ax1.axhline(5.0, color="#555555", linestyle=":", linewidth=1.1)
    ax1.text(1.0, 5.2, "Clinical Relapse Threshold (10^5 CFU)", fontsize=8)
    ax1.set_xlabel("Treatment Duration (Days)")
    ax1.set_ylabel("Log10 Resistant Burden (90th Percentile CFU)")
    ax1.set_title("B. Resistant Subpopulation Outgrowth (Route A vs. Route B)")
    ax1.set_xlim(0, max_days)
    ax1.set_ylim(0, 10.5)

    # Panel C: 30-Day Clearance Probability vs Fitness Cost & vanA Vulnerability
    ax2 = axes[2]
    y_pos = np.arange(len(regimes))
    clear_pcts = [100.0 * sim_results[r["regime_id"]]["clearance_prob"] for r in regimes]
    esc_pcts = [100.0 * sim_results[r["regime_id"]]["escape_prob"] for r in regimes]
    short_names = [
        "Single-Target Mono",
        "Route A1: Vancomycin (vanA HGT)",
        "Route A2: Vancomycin (VISA)",
        "Route B1: Pyrophosphate Mono",
        "Route B2: Pyrophosphate + Endolysin",
    ]
    bar_w = 0.38
    ax2.barh(
        y_pos + bar_w / 2,
        clear_pcts,
        height=bar_w,
        color="#2ca02c",
        alpha=0.88,
        label="30-Day Clearance (%)",
    )
    ax2.barh(
        y_pos - bar_w / 2,
        esc_pcts,
        height=bar_w,
        color="#d62728",
        alpha=0.85,
        label="30-Day Escape (%)",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_names, fontsize=8.5)
    ax2.set_xlabel("Cohort Probability Across M=500 Replicates (%)")
    ax2.set_title("C. Clearance vs. Evolutionary Escape by Target Chemistry")
    ax2.set_xlim(0, 108)
    ax2.legend(loc="center right", frameon=True, fontsize=8)

    fig.suptitle(
        "Gram-Positive Lipid II Escape Routes: vanA D-Ala-D-Lac HGT (Route A) vs. Pyrophosphate + Endolysin (Route B)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_fig = FIGURES_DIR / "02_stochastic_clearance_vs_escape_time.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    print(f"[Step 02] Saved {out_csv.relative_to(TABLES_DIR.parent.parent)}")
    print(f"[Step 02] Saved {out_fig.relative_to(FIGURES_DIR.parent.parent)}")


if __name__ == "__main__":
    run_lipid2_dynamics()
