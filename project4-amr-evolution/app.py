#!/usr/bin/env python3
"""
app.py — Interactive 4-Tab Streamlit Dashboard for Project 4 (AMR Quartet #1):
Evolutionary Dynamics of Antimicrobial Resistance, Collateral Sensitivity Breakdown,
Global Crisis Latin Hypercube Sampling (LHS), and PRCC Sensitivity Analysis.
"""

from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

st.set_page_config(
    page_title="Collatera | Evolusi AMR, Collateral Sensitivity & LHS Krisis Global",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Collatera: Pemodelan trajektori mutasi epistatik di jendela seleksi mutan, batas kegagalan kemudi collateral sensitivity, dan proyeksi Monte Carlo krisis resistensi antimikroba")
st.markdown(
    """
    **Epistatic Mutant Selection Window (MSW) • Collateral Sensitivity MDP Steering Breakdown • Coupled Global Crisis LHS ($N=2,000$) • PRCC Sensitivity**
    *Config-Driven Bio-HPC & Quantitative Evolutionary Pharmacology Dashboard*
    """
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Epistatic Landscape & MSW",
    "2️⃣ Collateral Sensitivity & Falsification",
    "3️⃣ Global Crisis ODE & LHS Fan Charts",
    "4️⃣ PRCC Sensitivity & Executive Audit",
])

with tab1:
    st.subheader("Module 01: $K=4$ Epistatic Fitness Landscape (TEM-1 $\\rightarrow$ TEM-52) & Mutant Selection Window")
    fig1 = FIGURES_DIR / "01_msw_mutational_trajectories.png"
    if fig1.exists():
        st.image(str(fig1), caption="Figure 1: Pharmacodynamic Fitness Curves, K=4 Epistatic Hypercube, Fixation Time, and Clonal Relay Inside MSW", use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 16-Genotype Empirically Calibrated Epistatic Landscape")
        f1_table = TABLES_DIR / "01_fitness_landscape_genotypes.csv"
        if f1_table.exists():
            st.dataframe(pd.read_csv(f1_table), use_container_width=True)
    with col_b:
        st.markdown("#### Stochastic Wright-Fisher Fixation Across Concentration Regimes")
        f2_table = TABLES_DIR / "01_msw_fixation_trajectories.csv"
        if f2_table.exists():
            st.dataframe(pd.read_csv(f2_table), use_container_width=True)

with tab2:
    st.subheader("Module 02: MDP / Collateral Sensitivity Steering vs. Naive Baselines & Breakdown Regime ($\\sigma^*_{\\text{strain}}$)")
    st.info(
        "**Falsifiable Hypothesis Tested:** *MDP / Collateral Sensitivity steering suppresses multi-drug resistance below "
        "Naive Random Cycling, Fixed Periodic Cycling, and Static Monotherapy across all inter-strain heterogeneity levels "
        "$\\sigma_{\\text{strain}} \\in [0.0, 2.0]$.*  \n"
        "**Outcome:** **FALSIFIED** above the critical breakdown threshold $\\sigma^*_{\\text{strain}} \\ge 1.00\\text{ }\\log_2\\text{ MIC}$ "
        "where true collateral sensitivity pairs flip sign into cross-resistance!"
    )
    fig2 = FIGURES_DIR / "02_steering_breakdown_sigma.png"
    if fig2.exists():
        st.image(str(fig2), caption="Figure 2: Reference CS Matrix, Evolutionary Trajectories, Falsification Curve across σ_strain, and Statistical Power Collapse", use_container_width=True)

    st.markdown("#### Hypothesis Falsification Statistical Table (Mann-Whitney U & Effect Size vs Naive Baselines)")
    h2_table = TABLES_DIR / "02_hypothesis_falsification_test.csv"
    if h2_table.exists():
        st.dataframe(pd.read_csv(h2_table), use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("#### Reference 6-Antibiotic Collateral Sensitivity Matrix ($\\Delta \\log_2 \\text{MIC}$)")
        cs_table = TABLES_DIR / "02_cs_matrix_baseline.csv"
        if cs_table.exists():
            st.dataframe(pd.read_csv(cs_table), use_container_width=True)
    with col_d:
        st.markdown("#### Full Policy Benchmark Across Strain Heterogeneity Grid")
        b2_table = TABLES_DIR / "02_steering_vs_naive_baselines.csv"
        if b2_table.exists():
            st.dataframe(pd.read_csv(b2_table), use_container_width=True)

with tab3:
    st.subheader("Module 03: Coupled Global Crisis ODE vs. Naive Log-Linear Baseline & LHS ($N=2,000$) Fan Charts")
    st.warning(
        "**Falsifiable Hypothesis Tested:** *Doubling R&D discovery rate alone ($2\\times \\alpha_{\\text{disc}}$ without antibiotic stewardship) "
        "shifts the median critical therapeutic coverage threshold window ($C(t) < 0.35$) by $\\ge 15$ years.*  \n"
        "**Outcome:** **FALSIFIED!** Autocatalytic exponential resistance selection ($\\beta_{\\text{sel}} R$) and bilinear erosion ($\\delta A R$) "
        "consume linear R&D additions, delaying the median crisis window by less than 15 years unless combined with Global Stewardship."
    )
    fig3 = FIGURES_DIR / "03_global_crisis_fanchart_lhs.png"
    if fig3.exists():
        st.image(str(fig3), caption="Figure 3: Out-of-Sample Holdout Benchmark (2010–2025), Probabilistic LHS Fan Charts (50%/80%/95% CI), Crisis Window Distributions, and Phase Plane", use_container_width=True)

    st.markdown("#### Crisis Window Credible Intervals (50%, 80%, 95% CI) & R&D-Only Hypothesis Test")
    ci_table = TABLES_DIR / "03_crisis_window_credible_intervals.csv"
    if ci_table.exists():
        st.dataframe(pd.read_csv(ci_table), use_container_width=True)

    col_e, col_f = st.columns(2)
    with col_e:
        st.markdown("#### Out-of-Sample Holdout Benchmark (2010–2025): Coupled ODE vs Naive Log-Linear")
        bench3_table = TABLES_DIR / "03_ode_vs_naive_loglinear_benchmark.csv"
        if bench3_table.exists():
            st.dataframe(pd.read_csv(bench3_table), use_container_width=True)
    with col_f:
        st.markdown("#### Curated Historical Antibacterial Pipeline & MDR Dataset (1980–2025)")
        hist_table = DATA_DIR / "historical_amr_pipeline_1980_2025.csv"
        if hist_table.exists():
            st.dataframe(pd.read_csv(hist_table), use_container_width=True)

with tab4:
    st.subheader("Module 04: Partial Rank Correlation Coefficient (PRCC) Sensitivity & Executive Hypothesis Summary")
    fig4 = FIGURES_DIR / "04_prcc_tornado_plot.png"
    if fig4.exists():
        st.image(str(fig4), caption="Figure 4: PRCC Global Sensitivity Tornado Plot (95% Bootstrap CI) & 2D Policy Response Surface", use_container_width=True)

    st.markdown("#### Executive Summary of All Falsifiable Hypotheses & Naive Baseline Comparisons")
    exec_table = TABLES_DIR / "04_executive_summary_hypotheses.csv"
    if exec_table.exists():
        st.dataframe(pd.read_csv(exec_table), use_container_width=True)

    st.markdown("#### Partial Rank Correlation Coefficients (PRCC) with 1,000-Bootstrap 95% CI")
    prcc_table = TABLES_DIR / "04_prcc_sensitivity.csv"
    if prcc_table.exists():
        st.dataframe(pd.read_csv(prcc_table), use_container_width=True)
