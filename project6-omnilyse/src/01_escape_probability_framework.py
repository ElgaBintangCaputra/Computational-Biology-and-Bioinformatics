#!/usr/bin/env python3
"""
Step 01: Mathematical & Stochastic Escape Probability Framework
Refuting the Naive 10^-27 Independent-Mutation Fallacy in Gram-Positive
Multi-Mechanism Regimens.

Compares:
1. Simple Naive Baseline 1: Single-Target Monotherapy (Luria-Delbruck / Moran)
   P_{naive,1} = 1 - exp(-N_{cum} * mu_1)
2. Simple Naive Baseline 2: Independent Multi-Target Multiplication Model
   P_{naive,indep} = 1 - exp(-N_{cum} * prod_{i=1}^k mu_i) -> 10^-27 per division for k=3
3. Realistic Correlated + HGT Escape Model (Our Contribution):
   P_{escape}(N_{cum}, rho, gamma_{HGT}) =
     1 - exp(-N_{cum} * [mu_{indep}(k, rho) + mu_{pleio}(rho) + gamma_{HGT} * I_{reservoir}])
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FIGURES_DIR,
    TABLES_DIR,
    compute_naive_independent_escape,
    compute_naive_independent_multitarget_rate,
    compute_naive_single_target_escape,
    compute_realistic_escape_components,
    compute_realistic_escape_probability,
    ensure_directories,
    load_config,
    set_pub_style,
)


def run_escape_framework() -> None:
    ensure_directories()
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])

    params = cfg["escape_model_params"]
    mu_1 = float(params["mu_single_locus"])
    mu_loci = [float(x) for x in params["mu_loci"]]
    mu_pleio_base = float(params["mu_pleio_base"])
    turnover = float(params["turnover_factor"])
    n0_grid = [float(x) for x in params["N0_grid"]]
    rho_grid = [float(x) for x in params["rho_grid"]]
    gamma_grid = [float(x) for x in params["gamma_hgt_grid"]]

    # -------------------------------------------------------------------------
    # Table 1: Direct regimen comparison across clinical inoculum burdens N0
    # -------------------------------------------------------------------------
    regimen_profiles = [
        {
            "regimen_id": "naive_baseline_1_single_target",
            "regimen_label": "Naive Baseline 1: Single-Target Monotherapy (rpoB/gyrA)",
            "model_type": "naive_single",
            "rho": 0.0,
            "gamma_hgt": 0.0,
            "i_reservoir": 0.0,
            "fitness_cost": 0.02,
        },
        {
            "regimen_id": "naive_baseline_2_independent_3target_fallacy",
            "regimen_label": "Naive Baseline 2: Independent 3-Target Myth (10^-27 rate)",
            "model_type": "naive_indep",
            "rho": 0.0,
            "gamma_hgt": 0.0,
            "i_reservoir": 0.0,
            "fitness_cost": 0.0,
        },
        {
            "regimen_id": "realistic_dual_pyrophosphate_endolysin_low_rho",
            "regimen_label": "Realistic Dual Pyrophosphate + Endolysin (vanA-invariant, rho=0.02, c=0.34)",
            "model_type": "realistic",
            "rho": 0.02,
            "gamma_hgt": 0.0,
            "i_reservoir": 0.0,
            "fitness_cost": 0.34,
        },
        {
            "regimen_id": "realistic_pleiotropic_envelope_visa_moderate_rho",
            "regimen_label": "Realistic Pleiotropic Envelope Coupling (mprF/walKR VISA, rho=0.15, c=0.15)",
            "model_type": "realistic",
            "rho": 0.15,
            "gamma_hgt": 1.0e-10,
            "i_reservoir": 1.0,
            "fitness_cost": 0.15,
        },
        {
            "regimen_id": "realistic_glycopeptide_vana_hgt_reservoir",
            "regimen_label": "Realistic Glycopeptide in Polymicrobial vanA HGT Reservoir (gamma=2.5e-8)",
            "model_type": "realistic",
            "rho": 0.10,
            "gamma_hgt": 2.5e-8,
            "i_reservoir": 1.0,
            "fitness_cost": 0.06,
        },
    ]

    naive_indep_rate = compute_naive_independent_multitarget_rate(mu_loci)
    comparison_rows = []

    for prof in regimen_profiles:
        for n0 in n0_grid:
            n_cum = n0 * turnover
            if prof["model_type"] == "naive_single":
                eff_rate = mu_1
                p_analytical = compute_naive_single_target_escape(n_cum, mu_1)
                mu_indep_c, mu_pleio_c, gamma_c = mu_1, 0.0, 0.0
            elif prof["model_type"] == "naive_indep":
                eff_rate = naive_indep_rate
                p_analytical = compute_naive_independent_escape(n_cum, mu_loci)
                mu_indep_c, mu_pleio_c, gamma_c = naive_indep_rate, 0.0, 0.0
            else:
                comps = compute_realistic_escape_components(
                    mu_loci=mu_loci,
                    rho=prof["rho"],
                    mu_pleio_base=mu_pleio_base,
                    gamma_hgt=prof["gamma_hgt"],
                    i_reservoir=prof["i_reservoir"],
                    fitness_cost=prof["fitness_cost"],
                )
                eff_rate = comps["total_effective_rate"]
                mu_indep_c = comps["mu_indep_correlated"]
                mu_pleio_c = comps["mu_pleiotropic"]
                gamma_c = comps["gamma_hgt_effective"]
                p_analytical = compute_realistic_escape_probability(
                    n_cum=n_cum,
                    mu_loci=mu_loci,
                    rho=prof["rho"],
                    mu_pleio_base=mu_pleio_base,
                    gamma_hgt=prof["gamma_hgt"],
                    i_reservoir=prof["i_reservoir"],
                    fitness_cost=prof["fitness_cost"],
                )

            # Poisson Monte Carlo simulation (N=2000 virtual patient infections)
            lam = n_cum * eff_rate
            if lam < 1e-6:
                p_mc = p_analytical
            elif lam > 50.0:
                p_mc = 1.0
            else:
                escapes = rng.poisson(lam=lam, size=2000) > 0
                p_mc = float(np.mean(escapes))

            p_naive2 = compute_naive_independent_escape(n_cum, mu_loci)
            fold_inflation_vs_10e27 = (
                p_analytical / p_naive2 if p_naive2 > 0 else np.nan
            )

            comparison_rows.append(
                {
                    "regimen_id": prof["regimen_id"],
                    "regimen_label": prof["regimen_label"],
                    "N0_cfu": n0,
                    "N_cum_divisions": n_cum,
                    "rho_pleiotropic": prof["rho"],
                    "gamma_hgt_per_div": prof["gamma_hgt"],
                    "fitness_cost": prof["fitness_cost"],
                    "mu_indep_component": mu_indep_c,
                    "mu_pleio_component": mu_pleio_c,
                    "gamma_hgt_component": gamma_c,
                    "total_effective_rate_per_div": eff_rate,
                    "escape_prob_analytical": p_analytical,
                    "escape_prob_monte_carlo": p_mc,
                    "log10_escape_prob": float(np.log10(max(p_analytical, 1e-30))),
                    "fold_inflation_over_naive_10e27": fold_inflation_vs_10e27,
                }
            )

    df_comp = pd.DataFrame(comparison_rows)
    out_table1 = TABLES_DIR / "01_naive_vs_realistic_escape_rates.csv"
    df_comp.to_csv(out_table1, index=False)

    # -------------------------------------------------------------------------
    # Table 2: Full Phase Diagram across (N0, rho, gamma_HGT)
    # -------------------------------------------------------------------------
    phase_rows = []
    for n0 in [1.0e7, 1.0e9, 1.0e11]:
        n_cum = n0 * turnover
        p_naive1 = compute_naive_single_target_escape(n_cum, mu_1)
        p_naive2 = compute_naive_independent_escape(n_cum, mu_loci)
        for rho in rho_grid:
            for gamma in gamma_grid:
                comps = compute_realistic_escape_components(
                    mu_loci=mu_loci,
                    rho=rho,
                    mu_pleio_base=mu_pleio_base,
                    gamma_hgt=gamma,
                    i_reservoir=1.0 if gamma > 0 else 0.0,
                    fitness_cost=0.18,
                )
                p_real = compute_realistic_escape_probability(
                    n_cum=n_cum,
                    mu_loci=mu_loci,
                    rho=rho,
                    mu_pleio_base=mu_pleio_base,
                    gamma_hgt=gamma,
                    i_reservoir=1.0 if gamma > 0 else 0.0,
                    fitness_cost=0.18,
                )
                dominant_driver = "Independent Loci"
                if comps["gamma_hgt_effective"] >= max(
                    comps["mu_pleiotropic"], comps["mu_indep_correlated"]
                ) and comps["gamma_hgt_effective"] > 0:
                    dominant_driver = "HGT Cassette (vanA)"
                elif comps["mu_pleiotropic"] > comps["mu_indep_correlated"]:
                    dominant_driver = "Pleiotropic Envelope (mprF/walKR)"

                phase_rows.append(
                    {
                        "N0_cfu": n0,
                        "N_cum_divisions": n_cum,
                        "rho": rho,
                        "gamma_hgt": gamma,
                        "effective_rate_per_div": comps["total_effective_rate"],
                        "escape_prob_realistic": p_real,
                        "escape_prob_naive_single": p_naive1,
                        "escape_prob_naive_indep_10e27": p_naive2,
                        "log10_escape_prob_realistic": float(
                            np.log10(max(p_real, 1e-30))
                        ),
                        "log10_inflation_over_naive_10e27": float(
                            np.log10(max(p_real, 1e-30) / max(p_naive2, 1e-30))
                        ),
                        "dominant_escape_pathway": dominant_driver,
                    }
                )

    df_phase = pd.DataFrame(phase_rows)
    out_table2 = TABLES_DIR / "01_phase_diagram_escape_prob.csv"
    df_phase.to_csv(out_table2, index=False)

    # -------------------------------------------------------------------------
    # Figure 1: 3-Panel Publication-Grade Escape Probability Analysis
    # -------------------------------------------------------------------------
    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Escape probability vs Inoculum Burden N0
    ax0 = axes[0]
    palette = {
        "naive_baseline_1_single_target": ("#d62728", "o", "-"),
        "realistic_glycopeptide_vana_hgt_reservoir": ("#ff7f0e", "s", "--"),
        "realistic_pleiotropic_envelope_visa_moderate_rho": ("#9467bd", "^", "-."),
        "realistic_dual_pyrophosphate_endolysin_low_rho": ("#2ca02c", "D", "-"),
        "naive_baseline_2_independent_3target_fallacy": ("#1f77b4", "x", ":"),
    }
    short_labels = {
        "naive_baseline_1_single_target": "Naive Baseline 1: Single-Target (mu=1e-9)",
        "realistic_glycopeptide_vana_hgt_reservoir": "Glycopeptide + vanA HGT (gamma=2.5e-8)",
        "realistic_pleiotropic_envelope_visa_moderate_rho": "Pleiotropic VISA-like Envelope (rho=0.15)",
        "realistic_dual_pyrophosphate_endolysin_low_rho": "Dual Pyrophosphate + Endolysin (rho=0.02, c=0.34)",
        "naive_baseline_2_independent_3target_fallacy": "Naive Baseline 2: Indep 3-Target Myth (10^-27)",
    }

    for reg_id, (color, marker, ls) in palette.items():
        sub = df_comp[df_comp["regimen_id"] == reg_id].sort_values("N0_cfu")
        ax0.plot(
            np.log10(sub["N0_cfu"]),
            sub["log10_escape_prob"],
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.2,
            markersize=6,
            label=short_labels[reg_id],
        )

    ax0.axhline(-2.0, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
    ax0.text(
        5.1,
        -1.7,
        "1% Clinical Escape Threshold",
        fontsize=8,
        fontweight="bold",
        color="#333333",
    )
    ax0.set_xlabel("Log10 Initial Bacterial Inoculum N0 (CFU)")
    ax0.set_ylabel("Log10 Escape Probability P(escape)")
    ax0.set_title("A. Refuting the 10^-27 Independent-Locus Fallacy")
    ax0.set_ylim(-23, 0.8)
    ax0.legend(loc="lower right", frameon=True, fontsize=7.5)

    # Panel B: 2D Phase Diagram across (rho, gamma_HGT) at N0 = 10^9 CFU
    ax1 = axes[1]
    sub_n9 = df_phase[np.isclose(df_phase["N0_cfu"], 1.0e9)]
    piv = sub_n9.pivot(
        index="gamma_hgt", columns="rho", values="log10_escape_prob_realistic"
    )
    im = ax1.imshow(
        piv.values,
        aspect="auto",
        origin="lower",
        cmap="magma",
        vmin=-18.0,
        vmax=0.0,
    )
    ax1.set_xticks(range(len(piv.columns)))
    ax1.set_xticklabels([f"{c:.2f}" for c in piv.columns], rotation=45)
    ax1.set_yticks(range(len(piv.index)))
    ax1.set_yticklabels([f"{g:.0e}" if g > 0 else "0" for g in piv.index])
    ax1.set_xlabel("Pleiotropic Envelope Correlation (rho)")
    ax1.set_ylabel("HGT Cassette Acquisition Rate (gamma_HGT / div)")
    ax1.set_title("B. Escape Phase Diagram at N0 = 10^9 CFU")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Log10 P(escape)")

    # Panel C: Orders of Magnitude Inflation Over the 10^-27 Naive Claim
    ax2 = axes[2]
    for gamma_val, col, lbl in [
        (0.0, "#2ca02c", "No HGT Reservoir (gamma = 0)"),
        (1.0e-10, "#1f77b4", "Low HGT Reservoir (gamma = 10^-10)"),
        (1.0e-8, "#d62728", "Polymicrobial vanA Reservoir (gamma = 10^-8)"),
    ]:
        sub_g = sub_n9[
            np.isclose(sub_n9["gamma_hgt"], gamma_val, atol=0.0, rtol=1e-6)
        ].sort_values("rho")
        ax2.plot(
            sub_g["rho"],
            sub_g["log10_inflation_over_naive_10e27"],
            marker="o",
            linewidth=2.2,
            color=col,
            label=lbl,
        )

    ax2.set_xlabel("Pleiotropic Envelope Correlation (rho)")
    ax2.set_ylabel("Log10 Fold-Inflation Over Naive 10^-27 Model")
    ax2.set_title("C. Collapse of the 10^-27 Myth Under Pleiotropy & HGT")
    ax2.legend(loc="lower right", frameon=True, fontsize=8)

    fig.suptitle(
        "Gram-Positive Multi-Mechanism Escape Framework: Naive 10^-27 Myth vs. Pleiotropic & HGT Reality",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_fig = FIGURES_DIR / "01_naive_vs_correlated_escape_curves.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    print(f"[Step 01] Saved {out_table1.relative_to(TABLES_DIR.parent.parent)}")
    print(f"[Step 01] Saved {out_table2.relative_to(TABLES_DIR.parent.parent)}")
    print(f"[Step 01] Saved {out_fig.relative_to(FIGURES_DIR.parent.parent)}")


if __name__ == "__main__":
    run_escape_framework()
