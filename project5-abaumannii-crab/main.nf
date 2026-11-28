#!/usr/bin/env nextflow
nextflow.enable.dsl=2

/*
 * Nextflow DSL2 Pipeline: Acinetobacter baumannii (CRAB) Comparative Pangenomics,
 * AbaR Resistance Island Architecture & Efflux/Porin Companion Module
 */

params.project_dir = projectDir

process FETCH_NCBI_COHORT {
    tag "ncbi_entrez_cohort_N60"
    output:
    path "data/processed/abaumannii_ncbi_cohort.csv", emit: cohort
    path "data/processed/abaumannii_gene_presence_matrix.csv", emit: matrix
    path "results/tables/01_cohort_metadata_summary.csv", emit: summary

    script:
    """
    python ${params.project_dir}/src/01_fetch_ncbi_abaumannii.py
    """
}

process PANGENOME_ABAR_ARCHITECTURE {
    tag "pangenome_abar_fdr"
    input:
    path cohort
    path matrix

    output:
    path "results/tables/02_pangenome_abar_summary.csv", emit: abar_summary
    path "results/tables/02_resistance_cooccurrence_fdr.csv", emit: fdr_table
    path "results/figures/02_pangenome_abar_heatmap.png", emit: heatmap

    script:
    """
    python ${params.project_dir}/src/02_pangenome_abar_architecture.py
    """
}

process CARBAPENEMASE_PHYLOGEOGRAPHY {
    tag "oxa23_oxa24_ndm1_clones"
    input:
    path cohort
    path matrix

    output:
    path "results/tables/03_carbapenemase_lineage_distribution.csv", emit: lineage_dist
    path "results/figures/03_carbapenemase_clones_network.png", emit: network_fig

    script:
    """
    python ${params.project_dir}/src/03_carbapenemase_phylogeography.py
    """
}

process EFFLUX_PORIN_COMPANION {
    tag "naive_baseline_vs_carO_adeRS"
    input:
    path cohort
    path matrix

    output:
    path "results/tables/04_naive_vs_multifeature_benchmark.csv", emit: benchmark
    path "results/tables/04_efflux_porin_mic_regression.csv", emit: regression
    path "results/tables/04_hypothesis_falsification_summary.csv", emit: falsification
    path "results/figures/04_naive_baseline_vs_efflux_porin.png", emit: companion_fig

    script:
    """
    python ${params.project_dir}/src/04_efflux_porin_companion_module.py
    """
}

process ISLAND_SYNTENY_VISUALIZATION {
    tag "comM_abar_tn2006_synteny"
    input:
    path cohort
    path abar_summary

    output:
    path "results/tables/05_abar_cassette_coordinates.csv", emit: coords
    path "results/figures/05_abar_synteny_architecture.png", emit: synteny_fig

    script:
    """
    python ${params.project_dir}/src/05_island_synteny_visualization.py
    """
}

workflow {
    ch_ncbi = FETCH_NCBI_COHORT()
    ch_abar = PANGENOME_ABAR_ARCHITECTURE(ch_ncbi.cohort, ch_ncbi.matrix)
    CARBAPENEMASE_PHYLOGEOGRAPHY(ch_ncbi.cohort, ch_ncbi.matrix)
    EFFLUX_PORIN_COMPANION(ch_ncbi.cohort, ch_ncbi.matrix)
    ISLAND_SYNTENY_VISUALIZATION(ch_ncbi.cohort, ch_abar.abar_summary)
}
