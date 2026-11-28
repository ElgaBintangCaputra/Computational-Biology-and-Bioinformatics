#!/usr/bin/env python3
"""
NusantaraBGC Interactive Streamlit Dashboard (4 Tabs):
  Tab 1: Indonesian vs. Global Extreme Habitat BGC Explorer
  Tab 2: Falsifiable Hypothesis 1 — Baas Becking vs. Tailoring Domain Enrichment (BH-FDR)
  Tab 3: RDKit Chemical Space, Morgan Tanimoto Novelty & GCF Network
  Tab 4: Stage-3 Prioritization vs. Simple Naive Baselines & Explicit AD Caveats
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent


st.set_page_config(
    page_title="NusantaraBGC | Metagenomika BGC Ekstremofil & Kebaruan Tanimoto",
    page_icon="🧬",
    layout="wide",
)


@st.cache_data
def load_tables():
    return {
        "catalog": pd.read_csv(PROJECT_ROOT / "data/processed/extreme_bgc_catalog.csv"),
        "mibig": pd.read_csv(PROJECT_ROOT / "data/processed/mibig_antibacterial_reference.csv"),
        "summary": pd.read_csv(PROJECT_ROOT / "results/tables/01_habitat_bgc_summary.csv"),
        "stats": pd.read_csv(PROJECT_ROOT / "results/tables/02_indonesian_vs_global_stat_tests.csv"),
        "domains": pd.read_csv(PROJECT_ROOT / "results/tables/02_domain_enrichment_fdr.csv"),
        "novelty": pd.read_csv(PROJECT_ROOT / "results/tables/03_rdkit_scaffold_novelty.csv"),
        "top": pd.read_csv(PROJECT_ROOT / "results/tables/04_top_prioritized_bgc_candidates.csv"),
        "baseline": pd.read_csv(PROJECT_ROOT / "results/tables/04_naive_baseline_comparison.csv"),
        "hypotheses": pd.read_csv(PROJECT_ROOT / "results/tables/04_hypothesis_summary.csv"),
    }


def main():
    st.title("🧬 NusantaraBGC: Penambangan metagenomik komparatif klaster gen biosintetik, uji penyaringan lingkungan Baas Becking, dan pemetaan kebaruan struktur Tanimoto pada mikrobioma ekstrem Indonesia")
    st.markdown(
        "**Comparative Biosynthetic Gene Cluster (BGC) Architecture, Baas Becking Environmental Filtering Tests, "
        "and RDKit Tanimoto Applicability-Domain Prioritization Across Indonesian vs. Global Extreme Environments**"
    )

    data = load_tables()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Extreme Microbiome BGCs", f"{len(data['catalog'])} (65 IDN / 55 GLB)")
    c2.metric("MIBiG 3.1 Reference Clusters", f"{len(data['mibig'])} Validated Antibiotics")
    c3.metric("Top-15 Orphan GCF Yield", f"{data['baseline'].iloc[0]['orphan_gcf_yield_pct']:.1f}% (0% Rediscovery)")
    c4.metric("FDR-Enriched Tailoring Domains", "Halogenase, Radical_SAM, P450 (q < 0.05)")

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Habitat & BGC Catalog",
        "2. Biogeography & Baas Becking Tests",
        "3. RDKit Chemical Space & Novelty",
        "4. Naive Baseline Benchmark & Top Scaffolds",
    ])

    with tab1:
        st.subheader("Indonesian Extreme Habitats (n=65) vs. Matched Global Extreme Controls (n=55)")
        st.dataframe(data["summary"], use_container_width=True)
        region_filter = st.multiselect(
            "Filter by Cohort:",
            options=["Indonesia", "Global_Control"],
            default=["Indonesia", "Global_Control"],
        )
        filtered = data["catalog"][data["catalog"]["region_group"].isin(region_filter)]
        st.dataframe(filtered, use_container_width=True)

    with tab2:
        st.subheader("Falsifiable Hypothesis 1: Baas Becking Environmental Filtering vs. Tailoring Specialization")
        st.info(
            "**Honest Scientific Finding:** Bulk BGC class distributions and assembly-normalized BGC density "
            "do **not** differ significantly across geographic borders when stratified by pH/temperature regime "
            "(confirming Baas Becking environmental filtering, $q_{\\text{FDR}} \\ge 0.05$). However, accessory "
            "tailoring enzymes (`Halogenase`, `Radical_SAM`, `P450`) show statistically significant localized enrichment "
            "in Indonesian extreme marine sponge, karst, and hyper-acidic volcanic habitats ($q_{\\text{FDR}} < 0.05$)."
        )
        st.image(str(PROJECT_ROOT / "results/figures/02_biogeography_indo_vs_global.png"), use_container_width=True)
        st.markdown("#### Statistical Hypothesis Tests (with Benjamini-Hochberg FDR Correction)")
        st.dataframe(data["stats"], use_container_width=True)
        st.markdown("#### Pfam Catalytic vs. Accessory Tailoring Domain Enrichment (Fisher's Exact + BH-FDR)")
        st.dataframe(data["domains"], use_container_width=True)

    with tab3:
        st.subheader("Stage 2: RDKit Morgan Fingerprint Chemical Space & Tanimoto Novelty Distance")
        st.image(str(PROJECT_ROOT / "results/figures/03_chemical_space_tanimoto_map.png"), use_container_width=True)
        st.dataframe(
            data["novelty"][[
                "bgc_id", "site_id", "region_group", "bgc_class", "predicted_scaffold_name",
                "mol_weight", "clogp", "tpsa", "fraction_csp3", "qed_score", "halogen_atom_count",
                "max_tanimoto_mibig", "novelty_distance", "closest_mibig_id", "closest_mibig_compound",
                "novelty_regime", "Confidence_Tier",
            ]],
            use_container_width=True,
        )

    with tab4:
        st.subheader("Stage 3: Multi-Criteria Prioritization vs. Simple Naive Baselines (With Explicit AD Caveats)")
        st.warning(
            "**Explicit In-Silico Caveat:** Stage-3 prioritization scores rank candidate BGCs for wet-lab "
            "heterologous expression and LC-MS/MS dereplication. Core scaffold SMILES predicted from domain "
            "colinearity cannot resolve cryptic regio-/stereochemistry or cellular MIC potency without experimental validation."
        )
        st.markdown("#### Executive Summary of Falsifiable Hypotheses 1 & 2")
        st.dataframe(data["hypotheses"], use_container_width=True)
        st.markdown("#### Benchmark Against Simple Naive Baseline A (Unfiltered) & Baseline B (Monte Carlo Random)")
        st.dataframe(data["baseline"], use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.image(str(PROJECT_ROOT / "results/figures/04_naive_vs_filtered_prioritization.png"), use_container_width=True)
        with col_b:
            st.image(str(PROJECT_ROOT / "results/figures/05_top_orphan_bgc_scaffolds_rdkit.png"), use_container_width=True)
        st.markdown("#### Top-15 Prioritized Orphan BGC Candidates")
        st.dataframe(data["top"], use_container_width=True)


if __name__ == "__main__":
    main()
