#!/usr/bin/env nextflow
nextflow.enable.dsl=2

// =============================================================================
// NusantaraBGC: Nextflow DSL2 Pipeline for Comparative Extreme Microbiome BGCs
// =============================================================================

params.project_dir = "$projectDir"
params.outdir      = "$projectDir/results"

process STEP01_CURATE_BGCS {
    publishDir "${params.project_dir}", mode: 'copy', overwrite: true

    output:
    path "data/processed/extreme_bgc_catalog.csv", emit: catalog
    path "data/processed/mibig_antibacterial_reference.csv", emit: mibig
    path "results/tables/01_habitat_bgc_summary.csv", emit: summary

    script:
    """
    python ${params.project_dir}/src/01_curate_extreme_metagenome_bgcs.py
    """
}

process STEP02_BIOGEOGRAPHY_TEST {
    publishDir "${params.project_dir}", mode: 'copy', overwrite: true

    input:
    path catalog

    output:
    path "results/tables/02_indonesian_vs_global_stat_tests.csv", emit: stats
    path "results/tables/02_domain_enrichment_fdr.csv", emit: domains
    path "results/figures/02_biogeography_indo_vs_global.png", emit: fig

    script:
    """
    python ${params.project_dir}/src/02_biogeography_hypothesis_test.py
    """
}

process STEP03_RDKIT_NOVELTY {
    publishDir "${params.project_dir}", mode: 'copy', overwrite: true

    input:
    path catalog
    path mibig

    output:
    path "results/tables/03_rdkit_scaffold_novelty.csv", emit: novelty
    path "results/tables/03_gcf_network_edges.csv", emit: edges
    path "results/figures/03_chemical_space_tanimoto_map.png", emit: fig

    script:
    """
    python ${params.project_dir}/src/03_rdkit_novelty_network.py
    """
}

process STEP04_PRIORITIZATION_BASELINE {
    publishDir "${params.project_dir}", mode: 'copy', overwrite: true

    input:
    path novelty
    path domains

    output:
    path "results/tables/04_top_prioritized_bgc_candidates.csv", emit: candidates
    path "results/tables/04_naive_baseline_comparison.csv", emit: baseline
    path "results/tables/04_hypothesis_summary.csv", emit: hypotheses
    path "results/figures/04_naive_vs_filtered_prioritization.png", emit: fig

    script:
    """
    python ${params.project_dir}/src/04_prioritization_vs_naive_baseline.py
    """
}

process STEP05_DEPICT_SCAFFOLDS {
    publishDir "${params.project_dir}", mode: 'copy', overwrite: true

    input:
    path candidates
    path mibig

    output:
    path "results/figures/05_top_orphan_bgc_scaffolds_rdkit.png", emit: fig

    script:
    """
    python ${params.project_dir}/src/05_depict_top_scaffolds.py
    """
}

workflow {
    s1 = STEP01_CURATE_BGCS()
    s2 = STEP02_BIOGEOGRAPHY_TEST(s1.catalog)
    s3 = STEP03_RDKIT_NOVELTY(s1.catalog, s1.mibig)
    s4 = STEP04_PRIORITIZATION_BASELINE(s3.novelty, s2.domains)
    STEP05_DEPICT_SCAFFOLDS(s4.candidates, s1.mibig)
}
