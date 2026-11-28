"""
Comprehensive Pytest Suite for Project 5:
Acinetobacter baumannii (CRAB) Comparative Pangenomics, AbaR Resistance Island
Architecture, and Efflux/Porin Companion Module.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common import benjamini_hochberg_fdr, fisher_2x2_with_or, load_config, pairwise_jaccard_distance


def test_config_and_80_20_scope() -> None:
    """Verify config.yaml enforces deterministic seed=42 and 80/20 primary/companion scope."""
    cfg = load_config()
    assert cfg["project"]["random_seed"] == 42
    assert pytest.approx(cfg["project"]["primary_pillar_weight"], rel=1e-3) == 0.80
    assert pytest.approx(cfg["project"]["companion_module_weight"], rel=1e-3) == 0.20
    assert cfg["ncbi"]["cohort_size"] == 60


def test_step01_cohort_and_resistome_matrix_completeness() -> None:
    """Verify Step 01 generates 60 curated NCBI genomes including canonical references."""
    cohort_path = PROJECT_ROOT / "data" / "processed" / "abaumannii_ncbi_cohort.csv"
    matrix_path = PROJECT_ROOT / "data" / "processed" / "abaumannii_gene_presence_matrix.csv"
    summary_path = PROJECT_ROOT / "results" / "tables" / "01_cohort_metadata_summary.csv"

    assert cohort_path.exists()
    assert matrix_path.exists()
    assert summary_path.exists()

    cohort_df = pd.read_csv(cohort_path)
    matrix_df = pd.read_csv(matrix_path)

    assert len(cohort_df) == 60
    assert len(matrix_df) == 60
    assert cohort_df.isna().sum().sum() == 0
    assert matrix_df.isna().sum().sum() == 0

    canonical = {"AYE", "ACICU", "ATCC_17978", "AB5075-UW", "MDR-ZJ06", "MDR-TJ", "TCDC-AB0715"}
    assert canonical.issubset(set(cohort_df["strain_id"]))

    # Binary presence columns must only contain 0 or 1
    marker_cols = [c for c in matrix_df.columns if c not in ("strain_id", "clone_lineage", "abar_island_type")]
    assert len(marker_cols) >= 20
    vals = np.unique(matrix_df[marker_cols].to_numpy())
    assert set(vals).issubset({0, 1})


def test_benjamini_hochberg_and_fisher_statistics() -> None:
    """Verify BH-FDR q-value monotonicity and Haldane-Anscombe zero-cell stability."""
    raw_p = [0.0001, 0.004, 0.015, 0.048, 0.22, 0.85]
    q_vals = benjamini_hochberg_fdr(raw_p)
    assert len(q_vals) == len(raw_p)
    assert np.all((q_vals >= 0.0) & (q_vals <= 1.0))
    assert np.all(np.diff(q_vals) >= -1e-12)
    assert np.all(q_vals >= np.asarray(raw_p) - 1e-12)

    # Zero-cell contingency table should remain finite via Haldane-Anscombe +0.5
    odds_ratio, ci_l, ci_h, p_val = fisher_2x2_with_or(20, 0, 1, 35)
    assert np.isfinite(odds_ratio) and odds_ratio > 10.0
    assert 0.0 < ci_l < odds_ratio < ci_h
    assert 0.0 <= p_val <= 1.0


def test_step02_pangenome_abar_and_fdr_outputs() -> None:
    """Verify Step 02 AbaR summary, FDR co-occurrence table, and heatmap figure."""
    abar_path = PROJECT_ROOT / "results" / "tables" / "02_pangenome_abar_summary.csv"
    fdr_path = PROJECT_ROOT / "results" / "tables" / "02_resistance_cooccurrence_fdr.csv"
    fig_path = PROJECT_ROOT / "results" / "figures" / "02_pangenome_abar_heatmap.png"

    assert abar_path.exists()
    assert fdr_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 25000

    abar_df = pd.read_csv(abar_path)
    fdr_df = pd.read_csv(fdr_path)

    assert abar_df["n_isolates"].sum() == 60
    assert {"AbGRI1", "AbaR1", "AbaR4", "Intact_comM"}.issubset(set(abar_df["abar_island_type"]))
    assert np.all((fdr_df["q_value_bh_fdr"] >= 0.0) & (fdr_df["q_value_bh_fdr"] <= 1.0))
    assert int(fdr_df["significant_fdr_005"].sum()) >= 15


def test_step03_carbapenemase_phylogeography_outputs() -> None:
    """Verify Step 03 phylogeography table and network figure."""
    table_path = PROJECT_ROOT / "results" / "tables" / "03_carbapenemase_lineage_distribution.csv"
    fig_path = PROJECT_ROOT / "results" / "figures" / "03_carbapenemase_clones_network.png"

    assert table_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 25000

    phylo_df = pd.read_csv(table_path)
    assert phylo_df["n_isolates"].sum() == 60
    assert "Southeast Asia" in set(phylo_df["region"])
    assert "IC2" in set(phylo_df["clone_lineage"])


def test_step04_naive_baseline_and_hypothesis_falsification() -> None:
    """
    Verify Step 04 evaluates the Simple Naive Baseline (`blaOXA-23` single-gene rule)
    and tests Falsifiable Hypotheses H1 (falsified for binary calling) and H2
    (supported for continuous log2 MIC escalation).
    """
    bench_path = PROJECT_ROOT / "results" / "tables" / "04_naive_vs_multifeature_benchmark.csv"
    reg_path = PROJECT_ROOT / "results" / "tables" / "04_efflux_porin_mic_regression.csv"
    hyp_path = PROJECT_ROOT / "results" / "tables" / "04_hypothesis_falsification_summary.csv"
    fig_path = PROJECT_ROOT / "results" / "figures" / "04_naive_baseline_vs_efflux_porin.png"

    assert bench_path.exists()
    assert reg_path.exists()
    assert hyp_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 25000

    bench_df = pd.read_csv(bench_path).set_index("model_id")
    assert "Naive_Baseline_SingleGene_blaOXA23" in bench_df.index
    assert "Full_Carbapenemase_plus_Efflux_Porin" in bench_df.index

    # Quantitative R^2 must substantially improve from carbapenemase-only to Full (+carO +adeRS/N)
    r2_naive = bench_df.loc["Naive_Baseline_SingleGene_blaOXA23", "cv_log2_mic_r2"]
    r2_carb = bench_df.loc["Carbapenemase_plus_ISAba1_OXA51", "cv_log2_mic_r2"]
    r2_full = bench_df.loc["Full_Carbapenemase_plus_Efflux_Porin", "cv_log2_mic_r2"]
    assert r2_full > r2_carb + 0.10
    assert r2_full > r2_naive + 0.30

    hyp_df = pd.read_csv(hyp_path).set_index("hypothesis_id")
    assert "FALSIFIED" in hyp_df.loc["H1_Binary_CRAB_Classification", "verdict"]
    assert "SUPPORTED" in hyp_df.loc["H2_Quantitative_MIC_Escalation", "verdict"]


def test_step05_synteny_architecture_outputs() -> None:
    """Verify Step 05 comM AbaR island synteny coordinate table and figure."""
    coords_path = PROJECT_ROOT / "results" / "tables" / "05_abar_cassette_coordinates.csv"
    fig_path = PROJECT_ROOT / "results" / "figures" / "05_abar_synteny_architecture.png"

    assert coords_path.exists()
    assert fig_path.exists() and fig_path.stat().st_size > 25000

    coords_df = pd.read_csv(coords_path)
    assert set(coords_df["track_order"]) == {1, 2, 3, 4, 5}
    assert np.all(coords_df["end_norm"] > coords_df["start_norm"])


def test_pairwise_jaccard_distance_properties() -> None:
    """Verify pairwise Jaccard distance matrix is symmetric, zero-diagonal, and bounded in [0, 1]."""
    X = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=int)
    D = pairwise_jaccard_distance(X)
    assert D.shape == (3, 3)
    assert np.allclose(D, D.T)
    assert np.allclose(np.diag(D), 0.0)
    assert D[0, 1] == pytest.approx(0.0)
    assert D[0, 2] == pytest.approx(1.0)
