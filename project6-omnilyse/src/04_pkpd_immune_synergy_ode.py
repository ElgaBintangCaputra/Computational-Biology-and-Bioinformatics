#!/usr/bin/env python3
"""
Step 04: Coupled PK/PD Hill-Function Bactericidal Kinetics & Host Innate Neutrophil
Clearance Saturation ODE Model.

Demonstrates why multi-mechanism resistance-suppressing regimens (Lipid II
pyrophosphate binder + catalytic endolysin) require both:
1. Narrowing/closing the Mutant Selection Window (MSW) via high metabolic fitness
   cost (c = 0.34) and collateral synergy (low EC50_mut), AND
2. Reducing total bacterial burden below the host neutrophil phagocytic saturation
   threshold (N_sat ~ 10^8 CFU/g) so innate immunity eradicates residual persisters/mutants.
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


def drug_concentration_q12h(
    t_hours: float | np.ndarray,
    c_max: float,
    half_life_h: float,
    interval_h: float = 12.0,
) -> float | np.ndarray:
    """
    Pulsatile multi-dose pharmacokinetic concentration profile C(t) with exponential decay
    and steady-state accumulation factor.
    """
    k_el = np.log(2.0) / half_life_h
    t_arr = np.asarray(t_hours, dtype=np.float64)
    dose_idx = np.floor(t_arr / interval_h)
    t_since_dose = t_arr - dose_idx * interval_h
    # Superposition of current and prior doses
    r_decay = np.exp(-k_el * interval_h)
    accum = (1.0 - np.power(r_decay, dose_idx + 1.0)) / (1.0 - r_decay)
    c_t = c_max * accum * np.exp(-k_el * t_since_dose)
    return c_t


def hill_kill_rate(
    c_mg_l: float | np.ndarray,
    e_max: float,
    ec50: float,
    kappa: float,
) -> float | np.ndarray:
    """Pharmacodynamic Hill equation kill rate E(C) = Emax * C^kappa / (EC50^kappa + C^kappa)."""
    c_pow = np.power(np.maximum(c_mg_l, 0.0), kappa)
    ec_pow = np.power(ec50, kappa)
    return e_max * (c_pow / (ec_pow + c_pow))


def simulate_pkpd_immune_ode(
    t_max_h: float,
    dt_h: float,
    n0_wt: float,
    n0_mut: float,
    c_max: float,
    half_life_h: float,
    interval_h: float,
    ec50_wt: float,
    ec50_mut: float,
    kappa: float,
    e_max: float,
    r_wt: float,
    fitness_cost_mut: float,
    carrying_capacity: float,
    mu_eff: float,
    immune_kill_max: float,
    immune_n_sat: float,
) -> dict[str, np.ndarray]:
    """
    4th-order Runge-Kutta (RK4) integration of coupled susceptible (S) and
    pleiotropic resistant (R) bacterial subpopulations under pulsatile PK/PD
    and saturable neutrophil phagocytosis.
    """
    n_steps = int(np.round(t_max_h / dt_h))
    t_grid = np.linspace(0.0, t_max_h, n_steps + 1)

    s_traj = np.zeros(n_steps + 1, dtype=np.float64)
    r_traj = np.zeros(n_steps + 1, dtype=np.float64)
    c_traj = np.zeros(n_steps + 1, dtype=np.float64)
    imm_traj = np.zeros(n_steps + 1, dtype=np.float64)

    s_traj[0] = float(n0_wt)
    r_traj[0] = float(n0_mut)
    c_traj[0] = float(drug_concentration_q12h(0.0, c_max, half_life_h, interval_h))
    imm_traj[0] = float(immune_kill_max / (1.0 + (n0_wt + n0_mut) / immune_n_sat))

    r_mut = r_wt * (1.0 - fitness_cost_mut)

    def rhs(t_val: float, s_val: float, r_val: float) -> tuple[float, float]:
        s_pos = max(s_val, 0.0)
        r_pos = max(r_val, 0.0)
        n_tot = s_pos + r_pos
        logistic = max(1.0 - n_tot / carrying_capacity, 0.0)

        c_val = float(drug_concentration_q12h(t_val, c_max, half_life_h, interval_h))
        k_drug_s = float(hill_kill_rate(c_val, e_max, ec50_wt, kappa))
        k_drug_r = float(hill_kill_rate(c_val, e_max, ec50_mut, kappa))
        k_imm = immune_kill_max / (1.0 + n_tot / immune_n_sat)

        ds = (
            r_wt * s_pos * logistic * (1.0 - mu_eff)
            - (k_drug_s + k_imm) * s_pos
        )
        dr = (
            r_mut * r_pos * logistic
            + mu_eff * r_wt * s_pos * logistic
            - (k_drug_r + k_imm) * r_pos
        )
        return ds, dr

    for i in range(n_steps):
        t_curr = t_grid[i]
        s_curr = s_traj[i]
        r_curr = r_traj[i]

        k1_s, k1_r = rhs(t_curr, s_curr, r_curr)
        k2_s, k2_r = rhs(
            t_curr + 0.5 * dt_h,
            max(s_curr + 0.5 * dt_h * k1_s, 0.0),
            max(r_curr + 0.5 * dt_h * k1_r, 0.0),
        )
        k3_s, k3_r = rhs(
            t_curr + 0.5 * dt_h,
            max(s_curr + 0.5 * dt_h * k2_s, 0.0),
            max(r_curr + 0.5 * dt_h * k2_r, 0.0),
        )
        k4_s, k4_r = rhs(
            t_curr + dt_h,
            max(s_curr + dt_h * k3_s, 0.0),
            max(r_curr + dt_h * k3_r, 0.0),
        )

        s_next = max(s_curr + (dt_h / 6.0) * (k1_s + 2 * k2_s + 2 * k3_s + k4_s), 0.0)
        r_next = max(r_curr + (dt_h / 6.0) * (k1_r + 2 * k2_r + 2 * k3_r + k4_r), 0.0)

        # Extinction absorption boundary below 0.1 CFU/g
        if s_next < 0.1:
            s_next = 0.0
        if r_next < 0.1:
            r_next = 0.0

        t_next = t_grid[i + 1]
        s_traj[i + 1] = s_next
        r_traj[i + 1] = r_next
        c_traj[i + 1] = float(
            drug_concentration_q12h(t_next, c_max, half_life_h, interval_h)
        )
        imm_traj[i + 1] = float(
            immune_kill_max / (1.0 + (s_next + r_next) / immune_n_sat)
        )

    return {
        "time_hours": t_grid,
        "susceptible_cfu": s_traj,
        "resistant_cfu": r_traj,
        "total_cfu": s_traj + r_traj,
        "drug_conc_mg_l": c_traj,
        "effective_immune_kill_per_h": imm_traj,
    }


def run_pkpd_ode() -> None:
    ensure_directories()
    cfg = load_config()
    p = cfg["pkpd_ode_params"]

    t_max = float(p["t_max_hours"])
    dt = float(p["dt_hours"])
    interval = float(p["dosing_interval_hours"])
    c_max = float(p["C_max_mg_L"])
    half_life = float(p["half_life_hours"])
    ec50_wt = float(p["EC50_wt_mg_L"])
    ec50_mut_mono = float(p["EC50_mut_monotherapy_mg_L"])
    ec50_mut_dual = float(p["EC50_mut_dual_regimen_mg_L"])
    kappa = float(p["hill_kappa"])
    e_max = float(p["Emax_kill_per_hour"])
    r_wt = float(p["growth_rate_wt_per_hour"])
    K = float(p["carrying_capacity_cfu"])
    cost_mono = float(p["fitness_cost_mut_mono"])
    cost_dual = float(p["fitness_cost_mut_dual"])
    imm_max = float(p["immune_kill_max_per_hour"])
    n_sat = float(p["immune_N_sat_cfu"])

    regimes = [
        {
            "regime_id": "pkpd_1_monotherapy_high_burden_relapse",
            "regime_label": "Single-Agent Monotherapy (N0=5e8 CFU/g, EC50_mut=24 mg/L, c=0.08)",
            "n0_wt": 5.0e8,
            "n0_mut": 25.0,
            "ec50_mut": ec50_mut_mono,
            "fitness_cost": cost_mono,
            "mu_eff": 2.0e-8,
            "imm_max": imm_max,
            "color": "#d62728",
            "ls": "-",
        },
        {
            "regime_id": "pkpd_2_dual_pyro_endolysin_immunocompetent_clearance",
            "regime_label": "Dual Pyrophosphate + Endolysin (N0=5e8 CFU/g, EC50_mut=2.8 mg/L, c=0.34, Immunocompetent)",
            "n0_wt": 5.0e8,
            "n0_mut": 25.0,
            "ec50_mut": ec50_mut_dual,
            "fitness_cost": cost_dual,
            "mu_eff": 1.2e-10,
            "imm_max": imm_max,
            "color": "#2ca02c",
            "ls": "-",
        },
        {
            "regime_id": "pkpd_3_dual_neutropenic_hyperdense_pleiotropic_failure",
            "regime_label": "Dual Regimen Failure Mode: Severe Neutropenia + VISA Pleiotropic Mutant (N0=3e9, EC50_mut=75 mg/L, c=0.10)",
            "n0_wt": 3.0e9,
            "n0_mut": 150.0,
            "ec50_mut": 75.0,
            "fitness_cost": 0.10,
            "mu_eff": 1.0e-8,
            "imm_max": 0.04,
            "color": "#ff7f0e",
            "ls": "--",
        },
        {
            "regime_id": "pkpd_4_dual_subsaturation_inoculum_rapid_sterilization",
            "regime_label": "Dual Pyrophosphate + Endolysin Sub-Saturation Burden (N0=2e7 < N_sat)",
            "n0_wt": 2.0e7,
            "n0_mut": 2.0,
            "ec50_mut": ec50_mut_dual,
            "fitness_cost": cost_dual,
            "mu_eff": 1.2e-10,
            "imm_max": imm_max,
            "color": "#1f77b4",
            "ls": "-.",
        },
    ]

    traj_rows = []
    results_map: dict[str, dict[str, np.ndarray]] = {}

    for reg in regimes:
        sim = simulate_pkpd_immune_ode(
            t_max_h=t_max,
            dt_h=dt,
            n0_wt=reg["n0_wt"],
            n0_mut=reg["n0_mut"],
            c_max=c_max,
            half_life_h=half_life,
            interval_h=interval,
            ec50_wt=ec50_wt,
            ec50_mut=reg["ec50_mut"],
            kappa=kappa,
            e_max=e_max,
            r_wt=r_wt,
            fitness_cost_mut=reg["fitness_cost"],
            carrying_capacity=K,
            mu_eff=reg["mu_eff"],
            immune_kill_max=reg["imm_max"],
            immune_n_sat=n_sat,
        )
        results_map[reg["regime_id"]] = sim

        # Save hourly snapshots (every 1.0 hour) to keep CSV concise and readable
        step_stride = max(1, int(np.round(1.0 / dt)))
        for idx in range(0, len(sim["time_hours"]), step_stride):
            traj_rows.append(
                {
                    "regime_id": reg["regime_id"],
                    "regime_label": reg["regime_label"],
                    "time_hours": float(sim["time_hours"][idx]),
                    "drug_conc_mg_L": float(sim["drug_conc_mg_l"][idx]),
                    "susceptible_cfu_g": float(sim["susceptible_cfu"][idx]),
                    "resistant_cfu_g": float(sim["resistant_cfu"][idx]),
                    "total_cfu_g": float(sim["total_cfu"][idx]),
                    "log10_total_cfu_g": float(
                        np.log10(max(sim["total_cfu"][idx], 0.1))
                    ),
                    "log10_resistant_cfu_g": float(
                        np.log10(max(sim["resistant_cfu"][idx], 0.1))
                    ),
                    "effective_immune_kill_per_h": float(
                        sim["effective_immune_kill_per_h"][idx]
                    ),
                }
            )

    df_traj = pd.DataFrame(traj_rows)
    out_csv = TABLES_DIR / "04_pkpd_immune_trajectories.csv"
    df_traj.to_csv(out_csv, index=False)

    # -------------------------------------------------------------------------
    # Figure 4: 3-Panel PK/PD Mutant Selection Window & Immune Saturation Dynamics
    # -------------------------------------------------------------------------
    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.3))

    # Panel A: Pulsatile PK Profile vs Mutant Selection Window (MSW) Boundaries
    ax0 = axes[0]
    ref_sim = results_map["pkpd_2_dual_pyro_endolysin_immunocompetent_clearance"]
    t_h = ref_sim["time_hours"]
    c_t = ref_sim["drug_conc_mg_l"]
    ax0.plot(t_h, c_t, color="#1f77b4", linewidth=1.8, label="Pulsatile Drug Conc C(t) q12h")
    ax0.axhline(
        ec50_mut_mono,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Monotherapy Mutant EC50 ({ec50_mut_mono} mg/L)",
    )
    ax0.axhline(
        ec50_mut_dual,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.8,
        label=f"Dual Synergistic Mutant EC50 ({ec50_mut_dual} mg/L)",
    )
    ax0.axhline(
        ec50_wt,
        color="#333333",
        linestyle=":",
        linewidth=1.4,
        label=f"Wild-Type EC50 ({ec50_wt} mg/L)",
    )
    ax0.fill_between(
        t_h,
        ec50_wt,
        ec50_mut_mono,
        color="#d62728",
        alpha=0.10,
        label="Monotherapy Mutant Selection Window (MSW)",
    )
    ax0.set_xlabel("Time (Hours)")
    ax0.set_ylabel("Plasma / Tissue Concentration (mg/L)")
    ax0.set_title("A. Pulsatile PK vs. Mutant Selection Window (MSW)")
    ax0.set_xlim(0, 96)
    ax0.set_ylim(0, 68)
    ax0.legend(loc="upper right", frameon=True, fontsize=7.6)

    # Panel B: Resistant Mutant Subpopulation Trajectories (R(t))
    ax1 = axes[1]
    short_p_labels = {
        "pkpd_1_monotherapy_high_burden_relapse": "Monotherapy (Mutant Outgrowth inside MSW)",
        "pkpd_2_dual_pyro_endolysin_immunocompetent_clearance": "Dual Pyro+Endolysin (Immunocompetent Eradication)",
        "pkpd_3_dual_neutropenic_hyperdense_pleiotropic_failure": "Dual Failure Mode (Neutropenic + Pleiotropic VISA)",
        "pkpd_4_dual_subsaturation_inoculum_rapid_sterilization": "Dual Sub-Saturation Burden (Rapid Clearance)",
    }
    for reg in regimes:
        sim = results_map[reg["regime_id"]]
        ax1.plot(
            sim["time_hours"],
            np.log10(np.maximum(sim["resistant_cfu"], 0.1)),
            color=reg["color"],
            linestyle=reg["ls"],
            linewidth=2.3,
            label=short_p_labels[reg["regime_id"]],
        )
    ax1.axhline(
        np.log10(n_sat),
        color="black",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label="Neutrophil Saturation N_sat (10^8 CFU/g)",
    )
    ax1.set_xlabel("Time (Hours)")
    ax1.set_ylabel("Log10 Resistant Subpopulation R(t) (CFU/g)")
    ax1.set_title("B. Mutant Subpopulation Suppression vs. Relapse")
    ax1.set_xlim(0, t_max)
    ax1.set_ylim(-1.1, 10.5)
    ax1.legend(loc="center right", frameon=True, fontsize=7.4)

    # Panel C: Total Bacterial Burden & Neutrophil Saturation Transition
    ax2 = axes[2]
    for reg in regimes:
        sim = results_map[reg["regime_id"]]
        ax2.plot(
            sim["time_hours"],
            np.log10(np.maximum(sim["total_cfu"], 0.1)),
            color=reg["color"],
            linestyle=reg["ls"],
            linewidth=2.2,
            label=short_p_labels[reg["regime_id"]],
        )
    ax2.axhline(
        np.log10(n_sat),
        color="black",
        linestyle="--",
        linewidth=1.3,
        alpha=0.75,
    )
    ax2.text(
        4.0,
        8.22,
        "Immune Saturation Threshold N_sat = 10^8 CFU/g",
        fontsize=8,
        fontweight="bold",
    )
    ax2.set_xlabel("Time (Hours)")
    ax2.set_ylabel("Log10 Total Bacterial Burden S(t)+R(t) (CFU/g)")
    ax2.set_title("C. Total Bacterial Clearance & Immune Unsaturation")
    ax2.set_xlim(0, t_max)
    ax2.set_ylim(-1.1, 10.5)

    fig.suptitle(
        "Coupled PK/PD & Innate Immune Saturation ODEs: Why Resistance Suppression Requires Sub-Saturation Transition",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_fig = FIGURES_DIR / "04_pkpd_mutant_suppression_window.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    print(f"[Step 04] Saved {out_csv.relative_to(TABLES_DIR.parent.parent)}")
    print(f"[Step 04] Saved {out_fig.relative_to(FIGURES_DIR.parent.parent)}")


if __name__ == "__main__":
    run_pkpd_ode()
