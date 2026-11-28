"""
Comprehensive pytest suite for Project 4 (NusantaraBGC):
Comparative Extreme Microbiome BGC Mining & RDKit Scaffold Novelty Analysis.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common import benjamini_hochberg_fdr, load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_01_all_pipeline_artifacts_exist(cfg):
    """Verify all required CSV tables and 300-DPI PNG figures exist and are non-empty."""
    for key, rel_path in cfg["paths"].items():
        full_path = PROJECT_ROOT / rel_path
        assert full_path.exists(), f"Missing output artifact for {key}: {full_path}"
        assert full_path.stat().st_size > 100, f"Artifact is empty: {full_path}"


def test_02_cohort_sample_sizes_and_habitat_metadata(cfg):
    """Verify N=120 extreme BGCs (n=65 Indonesia, n=55 Global Controls) and N=40 MIBiG references."""
    df_bgc = pd.read_csv(PROJECT_ROOT / cfg["paths"]["extreme_bgc_catalog"])
    df_mibig = pd.read_csv(PROJECT_ROOT / cfg["paths"]["mibig_reference"])

    assert len(df_bgc) == 120
    assert int((df_bgc["region_group"] == "Indonesia").sum()) == 65
    assert int((df_bgc["region_group"] == "Global_Control").sum()) == 55
    assert df_bgc["site_id"].nunique() == 9
    assert len(df_mibig) == 40
    assert set(df_bgc["bgc_class"].unique()).issubset(set(cfg["bgc_classes"]))


def test_03_rdkit_smiles_chemical_validity(cfg):
    """Verify 100% of core scaffold SMILES in BGC catalog and MIBiG library parse cleanly in RDKit."""
    df_nov = pd.read_csv(PROJECT_ROOT / cfg["paths"]["rdkit_novelty"])
    df_mibig = pd.read_csv(PROJECT_ROOT / cfg["paths"]["mibig_reference"])

    for smi in df_nov["core_scaffold_smiles"]:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid RDKit SMILES in extreme_bgc_catalog: {smi}"
        assert mol.GetNumAtoms() >= 10

    for smi in df_mibig["canonical_smiles"]:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid RDKit SMILES in MIBiG reference: {smi}"
        assert mol.GetNumAtoms() >= 10


def test_04_tanimoto_similarity_and_novelty_distance_bounds(cfg):
    """Verify Tanimoto similarity S_max in [0, 1] and exact identity d_nov = 1 - S_max."""
    df_nov = pd.read_csv(PROJECT_ROOT / cfg["paths"]["rdkit_novelty"])

    s_max = df_nov["max_tanimoto_mibig"].values
    d_nov = df_nov["novelty_distance"].values

    assert np.all((s_max >= 0.0) & (s_max <= 1.0))
    assert np.all((d_nov >= 0.0) & (d_nov <= 1.0))
    assert np.allclose(s_max + d_nov, 1.0, atol=1e-4)


def test_05_benjamini_hochberg_fdr_mathematical_properties():
    """Verify Benjamini-Hochberg FDR function enforces monotonicity, bounds [0, 1], and q >= p."""
    raw_p = [0.0004, 0.012, 0.003, 0.25, 0.62, 0.88]
    q_vals = benjamini_hochberg_fdr(raw_p)

    assert len(q_vals) == len(raw_p)
    assert np.all((q_vals >= 0.0) & (q_vals <= 1.0))
    assert np.all(q_vals >= np.asarray(raw_p) - 1e-12)

    order = np.argsort(raw_p)
    sorted_q = q_vals[order]
    assert np.all(np.diff(sorted_q) >= -1e-12)


def test_06_hypothesis_1a_baas_becking_null_on_bulk_classes_and_density(cfg):
    """
    Verify Falsifiable Hypothesis 1A: bulk BGC class composition and BGC density
    do NOT differ significantly between Indonesia and Global Controls (q_FDR >= 0.05),
    whereas environmental regime strongly selects BGC density (Kruskal-Wallis q_FDR < 0.001).
    """
    df_tests = pd.read_csv(PROJECT_ROOT / cfg["paths"]["stat_tests"]).set_index("test_id")

    assert df_tests.loc["H1_BULK_CLASS_CHI2", "q_value_fdr"] >= 0.05
    assert not bool(df_tests.loc["H1_BULK_CLASS_CHI2", "significant_fdr_005"])

    assert df_tests.loc["H1_BGC_DENSITY_MWU", "q_value_fdr"] >= 0.05
    assert not bool(df_tests.loc["H1_BGC_DENSITY_MWU", "significant_fdr_005"])

    assert df_tests.loc["BAAS_BECKING_REGIME_KRUSKAL", "q_value_fdr"] < 0.001
    assert bool(df_tests.loc["BAAS_BECKING_REGIME_KRUSKAL", "significant_fdr_005"])


def test_07_hypothesis_1b_localized_tailoring_domain_enrichment_fdr(cfg):
    """
    Verify Falsifiable Hypothesis 1B: accessory tailoring domains (Halogenase, Radical_SAM, P450)
    survive BH-FDR correction (q < 0.05), while core catalytic synthases remain in the null zone.
    """
    df_dom = pd.read_csv(PROJECT_ROOT / cfg["paths"]["domain_enrichment"]).set_index("pfam_domain")

    for tailor_dom in ["Halogenase", "Radical_SAM", "P450"]:
        assert df_dom.loc[tailor_dom, "q_value_fdr"] < 0.05, f"{tailor_dom} should be FDR-significant"
        assert df_dom.loc[tailor_dom, "log2_odds_ratio"] > 0.8

    for core_dom in ["Condensation", "Adenylation", "Ketosynthase", "Acyltransferase", "Thioesterase"]:
        assert df_dom.loc[core_dom, "q_value_fdr"] >= 0.05, f"Core domain {core_dom} should retain H0"


def test_08_hypothesis_2_prioritization_outperforms_simple_naive_baselines(cfg):
    """
    Verify Falsifiable Hypothesis 2: AD-constrained prioritization achieves 100% orphan GCF yield
    and 0% rediscovery penalty rate, significantly outperforming Simple Naive Baselines A and B.
    """
    df_comp = pd.read_csv(PROJECT_ROOT / cfg["paths"]["baseline_comparison"])
    assert len(df_comp) == 3

    proposed = df_comp.iloc[0]
    naive_a = df_comp.iloc[1]
    naive_b = df_comp.iloc[2]

    assert proposed["orphan_gcf_yield_pct"] == 100.0
    assert proposed["rediscovery_penalty_rate_pct"] == 0.0
    assert proposed["orphan_gcf_yield_pct"] > naive_a["orphan_gcf_yield_pct"]
    assert proposed["rediscovery_penalty_rate_pct"] < naive_a["rediscovery_penalty_rate_pct"]
    assert proposed["mean_prioritization_score"] > naive_a["mean_prioritization_score"]
    assert proposed["mean_prioritization_score"] > naive_b["mean_prioritization_score"]
    assert naive_a["p_value_vs_proposed"] < 0.05
    assert naive_b["p_value_vs_proposed"] < 0.01


def test_09_applicability_domain_tiers_and_explicit_caveats(cfg):
    """Verify every top prioritized BGC candidate carries a valid Confidence_Tier and limitation note."""
    df_top = pd.read_csv(PROJECT_ROOT / cfg["paths"]["top_candidates"])
    assert len(df_top) == cfg["prioritization"]["top_k"]

    valid_tiers = {"High", "Moderate", "Exploratory-Low"}
    assert set(df_top["Confidence_Tier"].unique()).issubset(valid_tiers)
    assert (df_top["Confidence_Tier"] == "High").all()

    ad_min = cfg["rdkit_params"]["applicability_domain_novelty_min"]
    ad_max = cfg["rdkit_params"]["applicability_domain_novelty_max"]
    assert ((df_top["novelty_distance"] >= ad_min) & (df_top["novelty_distance"] <= ad_max)).all()
    assert df_top["In_Silico_Limitation_Note"].str.contains("Stage-3 Exploratory In-Silico Rank").all()


def test_10_gcf_network_edge_threshold_integrity(cfg):
    """Verify all edges in the GCF scaffold similarity network meet the Tanimoto threshold."""
    df_edges = pd.read_csv(PROJECT_ROOT / cfg["paths"]["gcf_edges"])
    thresh = float(cfg["rdkit_params"]["gcf_similarity_threshold"])

    assert len(df_edges) > 20
    assert (df_edges["tanimoto_similarity"] >= thresh).all()
    assert (df_edges["tanimoto_similarity"] <= 1.0).all()
