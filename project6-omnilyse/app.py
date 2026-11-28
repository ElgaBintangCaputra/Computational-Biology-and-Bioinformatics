"""
Interactive Streamlit Dashboard for Project 6 (AMR Quartet #3): OMNILYSE
Refuting the 10^-27 Zero-Resistance Fallacy: Mathematical & Stochastic Population
Genetics of Multi-Mechanism Gram-Positive Regimens.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from common import (
    FIGURES_DIR,
    TABLES_DIR,
    compute_naive_independent_escape,
    compute_naive_single_target_escape,
    compute_realistic_escape_components,
    compute_realistic_escape_probability,
    load_config,
)

st.set_page_config(
    page_title="OmniLyse | Genetika Populasi Stokastik Regimen Multi-Mekanisme Gram-Positif",
    layout="wide",
)

st.title(
    "🛡️ OmniLyse: Pemodelan genetika populasi stokastik terhadap resistensi silang pleiotropik selubung sel dan transfer gen horizontal vanA pada regimen terapi multi-mekanisme Gram-positif"
)
st.markdown(
    """
**Scientific Scope & Safety Boundary:**
- **Strictly Mathematical & Stochastic Population/Evolutionary Modeling Only** (No *de novo* molecular structures, SMILES, peptide sequences, or synthesis recipes).
- **Gram-Positive Biological Boundary:** Restricted to *Staphylococcus aureus* (MRSA/VISA/VRSA) and *Enterococcus faecium* (VRE), where cell-wall peptidoglycan and **Lipid II** are accessible without a Gram-negative outer membrane barrier.
- **Core Thesis:** Explicitly refutes the naive independent-mutation multiplication myth ($10^{-9} \\times 10^{-9} \\times 10^{-9} = 10^{-27}$) by incorporating **pleiotropic cell-envelope cross-resistance** ($\\rho$, e.g., *mprF*, *dltABCD*, *walKR/vraSR* VISA wall thickening) and **horizontal gene transfer** ($\\gamma_{\\text{HGT}}$, e.g., `vanA` operon remodeling D-Ala-D-Ala $\\rightarrow$ D-Ala-D-Lac).
"""
)

cfg = load_config()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Refuting the 10^-27 Fallacy",
        "2. Lipid II Route A (vanA HGT) vs Route B (Pyrophosphate)",
        "3. Falsifiable Hypothesis & Failure Boundary (rho*)",
        "4. Coupled PK/PD & Neutrophil Saturation ODEs",
    ]
)

with tab1:
    st.subheader("Analytical & Stochastic Escape Probability Framework")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        log10_n0 = st.slider("Log10 Initial Bacterial Burden N0 (CFU)", 5.0, 11.0, 9.0, 0.5)
        rho_val = st.slider("Pleiotropic Envelope Correlation (rho)", 0.0, 0.50, 0.05, 0.01)
        log10_gamma = st.slider(
            "Log10 HGT Rate gamma_HGT (set -12 for 0)", -12.0, -6.0, -10.0, 0.5
        )
        c_val = st.slider("Metabolic Fitness Cost (c_mut)", 0.0, 0.45, 0.34, 0.02)

        n0_val = 10.0 ** log10_n0
        n_cum_val = n0_val * float(cfg["escape_model_params"]["turnover_factor"])
        gamma_val = 0.0 if log10_gamma <= -11.9 else 10.0 ** log10_gamma
        mu_loci = [1.0e-9, 1.0e-9, 1.0e-9]

        p_naive1 = compute_naive_single_target_escape(n_cum_val, 1.0e-9)
        p_naive2 = compute_naive_independent_escape(n_cum_val, mu_loci)
        p_real = compute_realistic_escape_probability(
            n_cum=n_cum_val,
            mu_loci=mu_loci,
            rho=rho_val,
            mu_pleio_base=2.0e-8,
            gamma_hgt=gamma_val,
            i_reservoir=1.0 if gamma_val > 0 else 0.0,
            fitness_cost=c_val,
        )
        comps = compute_realistic_escape_components(
            mu_loci=mu_loci,
            rho=rho_val,
            mu_pleio_base=2.0e-8,
            gamma_hgt=gamma_val,
            i_reservoir=1.0 if gamma_val > 0 else 0.0,
            fitness_cost=c_val,
        )

        st.metric("Naive Baseline 1 (Single-Target P_escape)", f"{p_naive1:.4e}")
        st.metric("Naive Baseline 2 (Independent 10^-27 Myth)", f"{p_naive2:.4e}")
        st.metric("Realistic Correlated + HGT P_escape", f"{p_real:.4e}")
        st.caption(
            f"Effective hazard decomposition: mu_indep={comps['mu_indep_correlated']:.2e}, "
            f"mu_pleio={comps['mu_pleiotropic']:.2e}, gamma_HGT_eff={comps['gamma_hgt_effective']:.2e}"
        )

    with col_b:
        fig1_path = FIGURES_DIR / "01_naive_vs_correlated_escape_curves.png"
        if fig1_path.exists():
            st.image(str(fig1_path), use_container_width=True)
        t1_path = TABLES_DIR / "01_naive_vs_realistic_escape_rates.csv"
        if t1_path.exists():
            st.dataframe(pd.read_csv(t1_path), use_container_width=True)

with tab2:
    st.subheader(
        "Stochastic Gillespie / Tau-Leaping Dynamics (M=500 Replicates): Route A (vanA) vs Route B (Pyrophosphate + Endolysin)"
    )
    fig2_path = FIGURES_DIR / "02_stochastic_clearance_vs_escape_time.png"
    if fig2_path.exists():
        st.image(str(fig2_path), use_container_width=True)
    t2_path = TABLES_DIR / "02_lipid2_vana_vs_pyrophosphate_dynamics.csv"
    if t2_path.exists():
        st.dataframe(pd.read_csv(t2_path), use_container_width=True)

with tab3:
    st.subheader(
        "Explicit Falsifiable Hypothesis Test (H0 vs H1) & Critical Failure Boundary (rho*, gamma*, N0*)"
    )
    st.info(
        "**Falsifiable Hypothesis (H1):** A dual-mechanism resistance-suppressing regimen "
        "(Lipid II pyrophosphate binder + orthogonal catalytic endolysin) maintains a >=100-fold "
        "lower 30-day resistance emergence probability than standard two-drug combination therapy "
        "across clinically relevant bacterial burdens (N0 <= 10^10 CFU), with absolute P_escape <= 5%."
    )
    fig3_path = FIGURES_DIR / "03_falsification_phase_boundary.png"
    if fig3_path.exists():
        st.image(str(fig3_path), use_container_width=True)
    t3_reg_path = TABLES_DIR / "03_regime_comparison_metrics.csv"
    if t3_reg_path.exists():
        st.markdown("#### Named Clinical Regimes & Failure Modes")
        st.dataframe(pd.read_csv(t3_reg_path), use_container_width=True)
    t3_bnd_path = TABLES_DIR / "03_hypothesis_falsification_boundary.csv"
    if t3_bnd_path.exists():
        st.markdown("#### Critical Pleiotropic Falsification Threshold (rho*) Table")
        st.dataframe(pd.read_csv(t3_bnd_path), use_container_width=True)

with tab4:
    st.subheader(
        "Coupled PK/PD Hill Bactericidal Kinetics & Host Innate Neutrophil Saturation (N_sat = 10^8 CFU/g)"
    )
    fig4_path = FIGURES_DIR / "04_pkpd_mutant_suppression_window.png"
    if fig4_path.exists():
        st.image(str(fig4_path), use_container_width=True)
    t4_path = TABLES_DIR / "04_pkpd_immune_trajectories.csv"
    if t4_path.exists():
        st.dataframe(pd.read_csv(t4_path).head(100), use_container_width=True)
