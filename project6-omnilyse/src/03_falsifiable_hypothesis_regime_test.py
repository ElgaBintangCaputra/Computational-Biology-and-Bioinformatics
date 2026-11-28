#!/usr/bin/env python3
"""
Step 03: Explicit Falsifiable Hypothesis (H0 vs H1) & Failure Boundary Detection.

Falsifiable Hypothesis (H1):
  "A dual-mechanism resistance-suppressing regimen (Lipid II pyrophosphate binder +
   orthogonal catalytic endolysin) maintains a >=100-fold lower 30-day resistance
   emergence probability than standard two-drug combination therapy across clinically
   relevant bacterial burdens (N0 <= 10^10 CFU), with absolute P_escape < 5%."

Falsification Criterion & Failure Regime Identification:
  Sweeps across pleiotropic envelope correlation rho in [0, 0.5], HGT rate gamma_HGT
  in [0, 10^-6], metabolic fitness cost c in [0.02, 0.42], and inoculum N0 in [10^6, 10^11].
  Identifies the exact Failure Boundary (rho*, gamma*, N0*, c*) where pleiotropic
  cell-wall thickening/charge remodeling (walKR/vraSR/mprF) collapses the >=100-fold
  suppression margin.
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
    compute_realistic_escape_probability,
    ensure_directories,
    load_config,
    set_pub_style,
)


def evaluate_hypothesis_point(
    n0_cfu: float,
    turnover_factor: float,
    rho_dual: float,
    gamma_hgt: float,
    fitness_cost_dual: float,
    mu_pleio_base: float = 2.0e-8,
    suppression_threshold: float = 100.0,
    max_dual_escape: float = 0.05,
) -> dict[str, Any]:
    """
    Evaluate the falsifiable hypothesis H1 at a specific parameter point (N0, rho, gamma_HGT, c).
    Compares standard 2-drug combination therapy against the dual pyrophosphate-binder +
    catalytic endolysin regimen.
    """
    n_cum = float(n0_cfu) * float(turnover_factor)

    # Standard 2-drug combination baseline (e.g., two conventional protein-target drugs
    # with point mutation rates 1e-8 each, basal envelope correlation 0.12, low fitness cost 0.06,
    # and full susceptibility to HGT resistance cassettes in polymicrobial reservoirs)
    p_std_2drug = compute_realistic_escape_probability(
        n_cum=n_cum,
        mu_loci=[1.0e-8, 1.0e-8],
        rho=0.12,
        mu_pleio_base=mu_pleio_base,
        gamma_hgt=max(gamma_hgt, 2.0e-9),
        i_reservoir=1.0,
        fitness_cost=0.06,
    )

    # Dual Pyrophosphate-Binder + Catalytic Endolysin Regimen
    # Invariant to vanA D-Ala-D-Lac substitution (99.9% HGT insulation against vanA;
    # residual 0.001 factor represents ultra-rare mobile envelope-modifying elements),
    # but vulnerable to chromosomal pleiotropic envelope correlation rho_dual.
    p_dual = compute_realistic_escape_probability(
        n_cum=n_cum,
        mu_loci=[1.0e-9, 1.0e-9, 1.0e-9],
        rho=rho_dual,
        mu_pleio_base=mu_pleio_base,
        gamma_hgt=gamma_hgt,
        i_reservoir=0.001,
        fitness_cost=fitness_cost_dual,
    )

    fold_suppression = float(p_std_2drug / max(p_dual, 1e-30))
    passes_fold = fold_suppression >= suppression_threshold
    passes_abs = p_dual <= max_dual_escape
    h1_supported = bool(passes_fold and passes_abs)

    if h1_supported:
        failure_mode = "NONE (H1 Supported: >=100x Suppression & P_escape <= 5%)"
    elif not passes_fold and not passes_abs:
        failure_mode = "FALSIFIED: Pleiotropic Collapse (<100x Suppression & High Absolute Escape)"
    elif not passes_fold:
        failure_mode = "FALSIFIED: Relative Suppression Margin < 100-fold"
    else:
        failure_mode = "FALSIFIED: Hyper-Dense Inoculum Exceeds 5% Absolute Escape Ceiling"

    return {
        "N0_cfu": n0_cfu,
        "N_cum_divisions": n_cum,
        "rho_pleiotropic": rho_dual,
        "gamma_hgt": gamma_hgt,
        "fitness_cost_dual": fitness_cost_dual,
        "p_escape_standard_2drug": p_std_2drug,
        "p_escape_dual_pyro_endolysin": p_dual,
        "fold_suppression_ratio": fold_suppression,
        "log10_fold_suppression": float(np.log10(max(fold_suppression, 1e-10))),
        "h1_supported": h1_supported,
        "hypothesis_verdict": "H1_SUPPORTED" if h1_supported else "H1_FALSIFIED",
        "failure_mode": failure_mode,
    }


def run_falsification_test() -> None:
    ensure_directories()
    cfg = load_config()
    esc_p = cfg["escape_model_params"]
    fal_p = cfg["falsification_params"]

    turnover = float(esc_p["turnover_factor"])
    mu_pleio_base = float(esc_p["mu_pleio_base"])
    thresh = float(fal_p["suppression_fold_threshold"])
    max_esc = float(fal_p["max_acceptable_dual_escape_prob"])

    rho_sweep = [float(x) for x in fal_p["rho_sweep"]]
    gamma_sweep = [float(x) for x in fal_p["gamma_sweep"]]
    cost_sweep = [float(x) for x in fal_p["fitness_cost_sweep"]]
    n0_list = [1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10, 1.0e11]

    # -------------------------------------------------------------------------
    # Table 1: Full Parameter Sweep & Critical Falsification Boundary (rho*)
    # -------------------------------------------------------------------------
    sweep_rows = []
    for n0 in n0_list:
        for cost in cost_sweep:
            for gamma in gamma_sweep:
                for rho in rho_sweep:
                    res = evaluate_hypothesis_point(
                        n0_cfu=n0,
                        turnover_factor=turnover,
                        rho_dual=rho,
                        gamma_hgt=gamma,
                        fitness_cost_dual=cost,
                        mu_pleio_base=mu_pleio_base,
                        suppression_threshold=thresh,
                        max_dual_escape=max_esc,
                    )
                    sweep_rows.append(res)

    df_sweep = pd.DataFrame(sweep_rows)

    # Extract exact critical failure boundary rho* for each (N0, fitness_cost, gamma_hgt)
    boundary_rows = []
    for (n0, cost, gamma), grp in df_sweep.groupby(
        ["N0_cfu", "fitness_cost_dual", "gamma_hgt"]
    ):
        grp_sorted = grp.sort_values("rho_pleiotropic")
        failed = grp_sorted[~grp_sorted["h1_supported"]]
        if len(failed) > 0:
            first_fail = failed.iloc[0]
            rho_star = float(first_fail["rho_pleiotropic"])
            boundary_reached = True
            fail_reason = str(first_fail["failure_mode"])
        else:
            rho_star = np.nan
            boundary_reached = False
            fail_reason = "Robust across entire tested rho in [0, 0.5]"

        rho0_row = grp_sorted.iloc[0]
        rho_max_row = grp_sorted.iloc[-1]

        boundary_rows.append(
            {
                "N0_cfu": n0,
                "fitness_cost_dual": cost,
                "gamma_hgt": gamma,
                "critical_rho_star_falsification": rho_star,
                "falsification_boundary_crossed": boundary_reached,
                "fold_suppression_at_rho_0": float(rho0_row["fold_suppression_ratio"]),
                "fold_suppression_at_rho_0_50": float(
                    rho_max_row["fold_suppression_ratio"]
                ),
                "p_escape_dual_at_rho_0": float(
                    rho0_row["p_escape_dual_pyro_endolysin"]
                ),
                "p_escape_dual_at_rho_0_50": float(
                    rho_max_row["p_escape_dual_pyro_endolysin"]
                ),
                "primary_falsification_mechanism": fail_reason,
            }
        )

    df_boundary = pd.DataFrame(boundary_rows)
    out_boundary = TABLES_DIR / "03_hypothesis_falsification_boundary.csv"
    df_boundary.to_csv(out_boundary, index=False)

    # -------------------------------------------------------------------------
    # Table 2: Named Clinical Regime Comparison Metrics (H1 Supported vs Falsified)
    # -------------------------------------------------------------------------
    named_regimes = [
        {
            "clinical_scenario_id": "S1_moderate_bacteremia_orthogonal_envelope",
            "clinical_scenario_label": "Moderate MRSA Bacteremia (N0=10^7 CFU, Low Pleiotropy rho=0.02, High Cost c=0.34)",
            "N0_cfu": 1.0e7,
            "rho": 0.02,
            "gamma_hgt": 0.0,
            "fitness_cost": 0.34,
        },
        {
            "clinical_scenario_id": "S2_high_burden_endocarditis_orthogonal",
            "clinical_scenario_label": "High-Burden Vegetative Endocarditis (N0=10^9 CFU, Low Pleiotropy rho=0.03, High Cost c=0.34)",
            "N0_cfu": 1.0e9,
            "rho": 0.03,
            "gamma_hgt": 1.0e-10,
            "fitness_cost": 0.34,
        },
        {
            "clinical_scenario_id": "S3_polymicrobial_vre_wound_vana_reservoir",
            "clinical_scenario_label": "Polymicrobial VRE Wound with vanA HGT Reservoir (N0=10^8 CFU, rho=0.06, gamma=10^-8)",
            "N0_cfu": 1.0e8,
            "rho": 0.06,
            "gamma_hgt": 1.0e-8,
            "fitness_cost": 0.34,
        },
        {
            "clinical_scenario_id": "S4_visa_pre_thickened_wall_cross_resistance_FAILURE",
            "clinical_scenario_label": "VISA Pre-Thickened walKR/mprF Envelope Cross-Protection (N0=10^9 CFU, rho=0.25, c=0.15) [FAILURE REGIME]",
            "N0_cfu": 1.0e9,
            "rho": 0.25,
            "gamma_hgt": 1.0e-9,
            "fitness_cost": 0.15,
        },
        {
            "clinical_scenario_id": "S5_hyper_dense_uncontrolled_abscess_low_cost_FAILURE",
            "clinical_scenario_label": "Undrained Hyper-Dense Abscess with Compensated Mutant (N0=10^10 CFU, rho=0.20, c=0.08) [FAILURE REGIME]",
            "N0_cfu": 1.0e10,
            "rho": 0.20,
            "gamma_hgt": 1.0e-8,
            "fitness_cost": 0.08,
        },
        {
            "clinical_scenario_id": "S6_extreme_biofilm_pleiotropic_collapse_FAILURE",
            "clinical_scenario_label": "Extreme Prosthetic Biofilm Burden (N0=10^11 CFU, rho=0.35, c=0.08) [FAILURE REGIME]",
            "N0_cfu": 1.0e11,
            "rho": 0.35,
            "gamma_hgt": 1.0e-7,
            "fitness_cost": 0.08,
        },
    ]

    regime_rows = []
    for sc in named_regimes:
        ev = evaluate_hypothesis_point(
            n0_cfu=sc["N0_cfu"],
            turnover_factor=turnover,
            rho_dual=sc["rho"],
            gamma_hgt=sc["gamma_hgt"],
            fitness_cost_dual=sc["fitness_cost"],
            mu_pleio_base=mu_pleio_base,
            suppression_threshold=thresh,
            max_dual_escape=max_esc,
        )
        ev["clinical_scenario_id"] = sc["clinical_scenario_id"]
        ev["clinical_scenario_label"] = sc["clinical_scenario_label"]
        regime_rows.append(ev)

    df_regimes = pd.DataFrame(regime_rows)
    cols_order = [
        "clinical_scenario_id",
        "clinical_scenario_label",
        "N0_cfu",
        "rho_pleiotropic",
        "gamma_hgt",
        "fitness_cost_dual",
        "p_escape_standard_2drug",
        "p_escape_dual_pyro_endolysin",
        "fold_suppression_ratio",
        "log10_fold_suppression",
        "h1_supported",
        "hypothesis_verdict",
        "failure_mode",
    ]
    df_regimes = df_regimes[cols_order]
    out_regimes = TABLES_DIR / "03_regime_comparison_metrics.csv"
    df_regimes.to_csv(out_regimes, index=False)

    # -------------------------------------------------------------------------
    # Figure 3: 3-Panel Falsification Phase Diagram & Failure Boundary
    # -------------------------------------------------------------------------
    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.3))

    # Panel A: 2D Phase Boundary across (rho, Log10 N0) at c=0.34, gamma=1e-9
    ax0 = axes[0]
    sub_hm = df_sweep[
        np.isclose(df_sweep["fitness_cost_dual"], 0.34, atol=0.0, rtol=1e-6)
        & np.isclose(df_sweep["gamma_hgt"], 1.0e-9, atol=0.0, rtol=1e-6)
    ]
    piv_supp = sub_hm.pivot(
        index="N0_cfu", columns="rho_pleiotropic", values="log10_fold_suppression"
    )
    im0 = ax0.imshow(
        piv_supp.values,
        aspect="auto",
        origin="lower",
        cmap="RdYlGn",
        vmin=0.0,
        vmax=4.5,
    )
    # Overlay contour for 100-fold suppression threshold (log10 = 2.0)
    X_grid, Y_grid = np.meshgrid(
        np.arange(len(piv_supp.columns)), np.arange(len(piv_supp.index))
    )
    cs = ax0.contour(
        X_grid,
        Y_grid,
        piv_supp.values,
        levels=[2.0],
        colors=["black"],
        linewidths=2.4,
        linestyles="--",
    )
    ax0.clabel(cs, fmt={2.0: "100x Boundary (rho*)"}, fontsize=8.5)
    ax0.set_xticks(range(len(piv_supp.columns)))
    ax0.set_xticklabels([f"{c:.2f}" for c in piv_supp.columns], rotation=45)
    ax0.set_yticks(range(len(piv_supp.index)))
    ax0.set_yticklabels([f"10^{int(np.log10(n))}" for n in piv_supp.index])
    ax0.set_xlabel("Pleiotropic Envelope Correlation (rho)")
    ax0.set_ylabel("Initial Bacterial Burden N0 (CFU)")
    ax0.set_title("A. Hypothesis Falsification Phase Boundary (c = 0.34)")
    cbar0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
    cbar0.set_label("Log10 Fold-Suppression vs. 2-Drug Combo")

    # Panel B: Fold-Suppression Collapse Curve vs rho across Fitness Costs (N0 = 10^9)
    ax1 = axes[1]
    sub_n9 = df_sweep[
        np.isclose(df_sweep["N0_cfu"], 1.0e9, atol=0.0, rtol=1e-6)
        & np.isclose(df_sweep["gamma_hgt"], 1.0e-9, atol=0.0, rtol=1e-6)
    ]
    for cost_val, col, mk in [
        (0.42, "#1b7837", "o"),
        (0.34, "#2ca02c", "s"),
        (0.15, "#ff7f0e", "^"),
        (0.02, "#d62728", "v"),
    ]:
        sub_c = sub_n9[
            np.isclose(sub_n9["fitness_cost_dual"], cost_val, atol=0.0, rtol=1e-6)
        ].sort_values("rho_pleiotropic")
        ax1.plot(
            sub_c["rho_pleiotropic"],
            sub_c["log10_fold_suppression"],
            color=col,
            marker=mk,
            linewidth=2.2,
            label=f"Fitness Cost c = {cost_val:.2f}",
        )
    ax1.axhline(2.0, color="black", linestyle="--", linewidth=1.5)
    ax1.fill_between(
        [0.0, 0.5],
        -1.0,
        2.0,
        color="#d62728",
        alpha=0.12,
        label="Falsification Zone (<100x Suppression)",
    )
    ax1.set_xlabel("Pleiotropic Envelope Correlation (rho)")
    ax1.set_ylabel("Log10 Fold-Suppression Ratio (P_std / P_dual)")
    ax1.set_title("B. Critical Failure Threshold rho* at N0 = 10^9 CFU")
    ax1.set_xlim(0.0, 0.50)
    ax1.set_ylim(-0.2, 5.2)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.8)

    # Panel C: Clinical Scenario Verdict Comparison (S1-S6)
    ax2 = axes[2]
    y_idx = np.arange(len(df_regimes))
    colors_bar = [
        "#2ca02c" if sup else "#d62728" for sup in df_regimes["h1_supported"]
    ]
    short_sc_labels = [
        "S1: MRSA Bacteremia (10^7, rho=0.02)",
        "S2: Endocarditis (10^9, rho=0.04)",
        "S3: VRE Wound vanA (10^8, rho=0.06)",
        "S4: VISA Cross-Resist (10^9, rho=0.25)*",
        "S5: Undrained Abscess (10^10, c=0.08)*",
        "S6: Extreme Biofilm (10^11, rho=0.35)*",
    ]
    ax2.barh(
        y_idx,
        df_regimes["log10_fold_suppression"],
        color=colors_bar,
        alpha=0.88,
        edgecolor="black",
        linewidth=0.7,
    )
    ax2.axvline(2.0, color="black", linestyle="--", linewidth=1.6, label="100x Criterion")
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(short_sc_labels, fontsize=8.5)
    ax2.set_xlabel("Log10 Fold-Suppression Ratio vs. Standard 2-Drug Combo")
    ax2.set_title("C. Clinical Regimes: H1 Supported (Green) vs. Falsified (Red*)")
    ax2.legend(loc="upper right", frameon=True, fontsize=8)

    fig.suptitle(
        "Falsifiable Hypothesis Test: Identifying the Pleiotropic & Inoculum Failure Boundary (rho*, N0*)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_fig = FIGURES_DIR / "03_falsification_phase_boundary.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    print(f"[Step 03] Saved {out_boundary.relative_to(TABLES_DIR.parent.parent)}")
    print(f"[Step 03] Saved {out_regimes.relative_to(TABLES_DIR.parent.parent)}")
    print(f"[Step 03] Saved {out_fig.relative_to(FIGURES_DIR.parent.parent)}")


if __name__ == "__main__":
    run_falsification_test()
