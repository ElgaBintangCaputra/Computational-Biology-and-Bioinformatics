"""
Interactive Streamlit Dashboard for Project 5:
Acinetobacter baumannii (CRAB) Comparative Pangenomics, AbaR Resistance Island
Architecture, and Efflux/Porin Companion Module.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

st.set_page_config(
    page_title="Baumannome | Pangenomika comM-AbaR & Efluksi-Porin A. baumannii",
    page_icon="🦠",
    layout="wide",
)

st.title("🦠 Baumannome: Pangenomika komparatif arsitektur pulau resistensi comM-AbaR dan kontribusi mutasi efluksi–porin terhadap eskalasi MIC meropenem pada genom klinis Acinetobacter baumannii")
st.markdown(
    """
    **80% Primary Pillar:** Comparative Pangenomics ($N=60$ NCBI Clinical & Reference Genomes), `comM`-integrated
    **AbaR Resistance Islands** (`AbaR1`, `AbaR3`, `AbaR4`, `AbGRI1`, `AbGRI2`), Mobile Genetic Elements
    (`ISAba1`, `Tn2006`, `Tn2008`, `Tn2009`, `ISAba125`), and Carbapenemase Phylogeography.  
    **20% Companion Module:** Outer Membrane Porin (`carO`) Disruption and RND Efflux Regulator (`adeRS`, `adeN`)
    Quantitative $\\log_2(\\text{MIC})$ Escalation Benchmarked Against a **Simple Naive Baseline (`blaOXA-23` Single-Gene Rule)**.
    """
)

cohort_path = PROCESSED_DIR / "abaumannii_ncbi_cohort.csv"
matrix_path = PROCESSED_DIR / "abaumannii_gene_presence_matrix.csv"

if not cohort_path.exists():
    st.error("Processed data not found. Run `python run_all.py` first.")
    st.stop()

cohort_df = pd.read_csv(cohort_path)
matrix_df = pd.read_csv(matrix_path)
summary_df = pd.read_csv(TABLES_DIR / "01_cohort_metadata_summary.csv")
abar_df = pd.read_csv(TABLES_DIR / "02_pangenome_abar_summary.csv")
fdr_df = pd.read_csv(TABLES_DIR / "02_resistance_cooccurrence_fdr.csv")
phylo_df = pd.read_csv(TABLES_DIR / "03_carbapenemase_lineage_distribution.csv")
bench_df = pd.read_csv(TABLES_DIR / "04_naive_vs_multifeature_benchmark.csv")
reg_df = pd.read_csv(TABLES_DIR / "04_efflux_porin_mic_regression.csv")
hyp_df = pd.read_csv(TABLES_DIR / "04_hypothesis_falsification_summary.csv")
coords_df = pd.read_csv(TABLES_DIR / "05_abar_cassette_coordinates.csv")

col1, col2, col3, col4 = st.columns(4)
col1.metric("NCBI Genomes Analyzed", f"{len(cohort_df)}")
col2.metric("CRAB Resistance Rate (>=8 µg/mL)", f"{100.0 * cohort_df['crab_resistant_binary'].mean():.1f}%")
col3.metric("comM AbaR Disruption Rate", f"{100.0 * cohort_df['comM_disrupted'].mean():.1f}%")
col4.metric("FDR-Significant Co-occurring Pairs", f"{int(fdr_df['significant_fdr_005'].sum())} / {len(fdr_df)}")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Cohort & AbaR Pangenomics",
        "2. Carbapenemase Phylogeography & MGEs",
        "3. Companion Module: Efflux/Porin vs Naive Baseline",
        "4. comM AbaR Island Synteny Explorer",
    ]
)

with tab1:
    st.subheader("International Clone Metadata & Pangenome Partitioning")
    st.dataframe(summary_df, use_container_width=True)
    st.subheader("AbaR Resistance Island Architecture Summary (`comM` Hotspot)")
    st.dataframe(abar_df, use_container_width=True)

    fig_pangenome = FIGURES_DIR / "02_pangenome_abar_heatmap.png"
    if fig_pangenome.exists():
        st.image(str(fig_pangenome), caption="Pangenome Resistome Matrix, Accessory Genome Size & Pairwise Jaccard Distance")

    st.subheader("Benjamini-Hochberg FDR Co-occurrence Table (Top 25 Pairs)")
    st.dataframe(fdr_df.head(25), use_container_width=True)

with tab2:
    st.subheader("Carbapenemase & Transposon Distribution Across Clones and Geographic Regions")
    selected_clones = st.multiselect(
        "Filter by International Clone Lineage:",
        options=list(phylo_df["clone_lineage"].unique()),
        default=list(phylo_df["clone_lineage"].unique()),
    )
    st.dataframe(phylo_df[phylo_df["clone_lineage"].isin(selected_clones)], use_container_width=True)

    fig_phylo = FIGURES_DIR / "03_carbapenemase_clones_network.png"
    if fig_phylo.exists():
        st.image(str(fig_phylo), caption="Carbapenemase Phylogeography, Transposon Contexts & Bipartite Network")

with tab3:
    st.subheader("Falsifiable Hypotheses ($H_1$ vs $H_2$) & Simple Naive Baseline Benchmark")
    st.dataframe(hyp_df, use_container_width=True)

    st.subheader("5-Fold Stratified Cross-Validation Benchmark: Naive Baseline vs. Efflux+Porin")
    st.dataframe(bench_df, use_container_width=True)

    st.subheader("Multivariable OLS Regression: Additive Genetic Shifts in $\\log_2(\\text{MIC}_{\\text{MEM}})$")
    st.dataframe(reg_df, use_container_width=True)

    fig_comp = FIGURES_DIR / "04_naive_baseline_vs_efflux_porin.png"
    if fig_comp.exists():
        st.image(str(fig_comp), caption="Simple Naive Baseline vs. Efflux/Porin Quantitative MIC Escalation")

with tab4:
    st.subheader("Comparative Synteny of `comM` AbaR Resistance Islands (`AbaR1`, `AbaR4`, `AbGRI1`) & `AbGRI2`")
    fig_syn = FIGURES_DIR / "05_abar_synteny_architecture.png"
    if fig_syn.exists():
        st.image(str(fig_syn), caption="Comparative Genetic Architecture of comM AbaR Islands and Transposon Cassettes")
    st.subheader("Normalized Island Cassette Coordinate Table")
    st.dataframe(coords_df, use_container_width=True)
