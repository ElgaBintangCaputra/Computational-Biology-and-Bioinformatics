"""
test_coliaudit.py
=================
Comprehensive unit & integration test suite for ColiAudit (14 tests).
Validates:
- Raw NCBI cohort provenance SHA-256 and processed cohort integrity
- AST_phenotypes and AMR_genotypes parsers (ND/I filtering & MISTRANSLATION exclusion)
- Mechanistic regex gene classification (excluding intrinsic chromosomal blaEC)
- Benjamini-Hochberg FDR monotonicity & clinical AST VME/ME/MCC math
- Strict zero-leakage across SNP-Cluster, BioProject, Country, and Cross-Domain splits
- Output table schema completeness, figure existence, and numerical consistency
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("coliaudit_common", PROJECT_ROOT / "src" / "common.py")
_common = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_common)

benjamini_hochberg = _common.benjamini_hochberg
build_mechanistic_matcher = _common.build_mechanistic_matcher
compute_clinical_ast_metrics = _common.compute_clinical_ast_metrics
load_config = _common.load_config
make_snp_cluster_group = _common.make_snp_cluster_group
normalize_country = _common.normalize_country
parse_amr_genotypes = _common.parse_amr_genotypes
parse_ast_phenotypes = _common.parse_ast_phenotypes
resolve_path = _common.resolve_path
sha256_file = _common.sha256_file


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def clean_df(cfg):
    return pd.read_csv(resolve_path(cfg["project"]["clean_cohort_file"]), sep="\t", dtype=str, keep_default_na=False)


def test_raw_cohort_sha256_matches_manifest(cfg):
    raw_path = resolve_path(cfg["project"]["raw_cohort_file"])
    manifest_path = resolve_path(cfg["project"]["manifest_file"])
    assert raw_path.exists(), "Raw NCBI cohort file missing"
    assert manifest_path.exists(), "Provenance manifest missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert sha256_file(raw_path) == manifest["output_sha256"]


def test_ast_parser_handles_nd_and_quotes():
    parsed = parse_ast_phenotypes('"ampicillin=R,ceftriaxone=S,gentamicin=ND,ciprofloxacin=I"')
    assert parsed == {
        "ampicillin": "R",
        "ceftriaxone": "S",
        "gentamicin": "ND",
        "ciprofloxacin": "I",
    }
    assert parse_ast_phenotypes("NULL") == {}
    assert parse_ast_phenotypes("") == {}


def test_amr_genotype_parser_filters_defective_tags():
    raw = '"blaTEM-1,gyrA_S83L=POINT,tet(A)=MISTRANSLATION,blaCTX-M-15=PARTIAL,sul1=HMM,blaTEM-1"'
    functional = parse_amr_genotypes(raw, allowed_tags=("COMPLETE", "POINT", "HMM"))
    assert functional == ["blaTEM-1", "gyrA_S83L", "sul1"]
    assert "tet(A)" not in functional
    assert "blaCTX-M-15" not in functional


def test_mechanistic_matcher_excludes_intrinsic_blaEC(cfg):
    amp_spec = next(d for d in cfg["target_drugs"] if d["name"] == "ampicillin")
    is_amp = build_mechanistic_matcher(amp_spec["mechanistic_patterns"])
    assert is_amp("blaTEM-1") is True
    assert is_amp("blaCTX-M-15") is True
    assert is_amp("ampC_C-42T") is True
    assert is_amp("blaEC") is False
    assert is_amp("blaEC-5") is False
    assert is_amp("mcr-1.1") is False


def test_country_normalizer():
    assert normalize_country("USA: California") == "USA"
    assert normalize_country("Netherlands") == "Netherlands"
    assert normalize_country("NULL") == "Unknown"
    assert normalize_country("") == "Unknown"


def test_benjamini_hochberg_monotonic_and_bounded():
    p = np.array([0.001, 0.04, 0.02, 0.5, 0.0001])
    q = benjamini_hochberg(p)
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert np.all(q >= p - 1e-12)
    order = np.argsort(p)
    assert np.all(np.diff(q[order]) >= -1e-12)


def test_clinical_ast_vme_me_definitions():
    # 10 samples: 4 R (3 TP, 1 FN -> VME=25%), 6 S (5 TN, 1 FP -> ME=16.67%)
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    m = compute_clinical_ast_metrics(y_true, y_pred)
    assert m["tp"] == 3 and m["fn"] == 1 and m["fp"] == 1 and m["tn"] == 5
    assert pytest.approx(m["vme_pct"], abs=1e-6) == 25.0
    assert pytest.approx(m["me_pct"], abs=1e-4) == 100.0 / 6.0


def test_clean_cohort_strictly_ecoli_and_actionable(clean_df):
    assert len(clean_df) == 8627
    assert (clean_df["species_taxid"] == "562").all()
    assert clean_df["target_acc"].nunique() == len(clean_df)
    assert set(clean_df["epi_type_clean"].unique()) <= {"clinical", "environmental/other", "unknown"}


def test_snp_group_never_collapses_singletons(clean_df):
    groups = make_snp_cluster_group(clean_df)
    unclustered = clean_df["PDS_acc"].str.strip() == ""
    singleton_groups = groups[unclustered]
    assert len(set(singleton_groups)) == int(unclustered.sum())


def test_zero_group_leakage_across_all_grouped_cv_regimes(cfg, clean_df):
    sub = clean_df.loc[clean_df["ast_ceftriaxone"].isin(["R", "S"])].reset_index(drop=True)
    y = (sub["ast_ceftriaxone"] == "R").astype(int).values
    X_dummy = np.zeros((len(sub), 1))
    splitter = StratifiedGroupKFold(n_splits=int(cfg["modeling"]["n_splits"]))

    for col in ["snp_group", "bioproject_acc", "country"]:
        groups = sub[col].values
        for tr, te in splitter.split(X_dummy, y, groups):
            assert set(groups[tr]).isdisjoint(set(groups[te])), f"Leakage detected in {col}"


def test_cross_domain_splits_are_strictly_disjoint(clean_df):
    clin_ids = set(clean_df.loc[clean_df["epi_type_clean"] == "clinical", "target_acc"])
    env_ids = set(clean_df.loc[clean_df["epi_type_clean"] == "environmental/other", "target_acc"])
    assert len(clin_ids) > 3000 and len(env_ids) > 3000
    assert clin_ids.isdisjoint(env_ids)


def test_module_01_02_03_tables_exist_and_have_no_nans_in_key_metrics():
    tables_dir = resolve_path("results/tables")
    expected_tables = [
        "01_cohort_attrition_audit.csv",
        "01_ast_status_and_drugs.csv",
        "01_amr_tag_quality_audit.csv",
        "01_sampling_bias_bioproject_country.csv",
        "02_gene_drug_associations.csv",
        "02_bystander_cocarriage_summary.csv",
        "02_genotype_phenotype_discordance.csv",
        "02_ciprofloxacin_domain_penetrance.csv",
        "03_leakage_benchmark_all_models.csv",
        "03_mechanistic_feature_ablation.csv",
        "03_domain_top_model_weights.csv",
        "03_headline_mcc_degradation.csv",
    ]
    for fname in expected_tables:
        p = tables_dir / fname
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty table: {fname}"

    bench = pd.read_csv(tables_dir / "03_leakage_benchmark_all_models.csv")
    assert len(bench) == 6 * 3 * 6  # 6 drugs x 3 models x 6 regimes
    for col in ["mcc_mean", "macro_f1_mean", "balanced_acc_mean", "vme_pct_mean", "me_pct_mean"]:
        assert bench[col].notna().all(), f"NaN found in {col}"


def test_headline_scientific_findings_consistent_with_tables():
    tables_dir = resolve_path("results/tables")
    byst = pd.read_csv(tables_dir / "02_bystander_cocarriage_summary.csv")
    # Every drug has >70% off-target bystander genes among FDR-significant positive associations
    assert (byst["pct_sig_bystander"] >= 70.0).all()

    head = pd.read_csv(tables_dir / "03_headline_mcc_degradation.csv", index_col=0)
    # Study/Country degradation exceeds SNP-cluster degradation across every antibiotic
    assert (head["delta_BP_vs_Rand"] < head["delta_SNP_vs_Rand"]).all()
    assert (head["delta_Ctry_vs_Rand"] < head["delta_SNP_vs_Rand"]).all()


def test_all_three_publication_figures_exist():
    figs_dir = resolve_path("results/figures")
    for fname in [
        "fig1_cohort_bias_audit.png",
        "fig2_gene_association_and_cocarriage.png",
        "fig3_generalization_leakage_audit.png",
    ]:
        p = figs_dir / fname
        assert p.exists() and p.stat().st_size > 50_000, f"Missing or tiny figure: {fname}"
