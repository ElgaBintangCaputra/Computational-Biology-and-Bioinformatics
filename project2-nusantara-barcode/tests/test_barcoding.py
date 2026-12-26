"""Unit test komprehensif untuk IchthyoCode (K2P, k-mer, PopGen, Tajima's D, ORF Table 2, Audit Median Asimetris, Medoid Bersih, Model Produksi & Open-Set Rejection)."""

import importlib
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from Bio import Phylo

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

k2p_mod = importlib.import_module("03_distance_barcode_gap")
div_mod = importlib.import_module("03b_diversity_selection")
phy_mod = importlib.import_module("04_phylogeny")
ml_mod = importlib.import_module("05_ml_species_id")


def test_k2p_identical_sequences_is_zero():
    seq = "ATGCGATACGCTTGAATGC"
    assert k2p_mod.k2p_distance(seq, seq) == 0.0


def test_k2p_transition_vs_transversion_and_multiple_hit_correction():
    ref = "AAAAAAAAAA"
    ts = "GAAAAAAAAA"  # 1 transisi (p = 0.1, q = 0)
    tv = "TAAAAAAAAA"  # 1 transversi (p = 0, q = 0.1)
    d_ts = k2p_mod.k2p_distance(ref, ts)
    d_tv = k2p_mod.k2p_distance(ref, tv)
    assert d_ts > 0.10  # K2P mengoreksi multiple hits sehingga sedikit > p-distance 0.10
    assert d_tv > 0.10
    assert d_ts > d_tv  # pada proporsi sama, rumus -0.5*ln(1-2p) > -0.25*ln(1-2q)-0.5*ln(1-q)


def test_k2p_handles_gaps_and_ambiguities():
    seq1 = "ATG-NNATGC"
    seq2 = "ATGCGAATGC"
    # Hanya 7 posisi valid dibandingkan dan semuanya identik
    assert k2p_mod.k2p_distance(seq1, seq2) == 0.0
    assert np.isnan(k2p_mod.k2p_distance("NNNN", "----"))


def test_kmer_vector_sums_to_one():
    idx = ml_mod.buat_kamus_kmer(4)
    vec = ml_mod.hitung_vektor_kmer("ATGCGATACGCTTGAATGC", 4, idx)
    assert len(vec) == 256
    assert np.isclose(vec.sum(), 1.0)


def test_population_stats_monomorphic():
    stats = div_mod.statistik_populasi(["ATGCATGC", "ATGCATGC", "ATGCATGC", "ATGCATGC"])
    assert stats["h"] == 1
    assert stats["S"] == 0
    assert stats["pi"] == 0.0
    assert np.isnan(stats["tajimas_D"])


def test_tajimas_d_negative_on_rare_singleton():
    # 1 mutasi langka (singleton) di antara 8 sekuens identik -> Tajima's D harus negatif (< 0)
    seqs = ["AAAAAAAAAA"] * 7 + ["GAAAAAAAAA"]
    stats = div_mod.statistik_populasi(seqs)
    assert stats["h"] == 2
    assert stats["S"] == 1
    assert stats["tajimas_D"] < 0


def test_vertebrate_mitochondrial_orf_verification():
    # Kodon TGA adalah Tryptophan (bukan stop!) di mitokondria vertebrata (Tabel 2), sedangkan TAA adalah stop
    seqs = ["ATG" + "TGA" * 5 + "CTG", "ATG" + "TGA" * 5 + "CTG"]
    best_frame, stops = div_mod.verifikasi_orf_mitokondria(seqs, table_id=2)
    assert best_frame == 0
    assert stops[0] == 0


def test_asymmetric_median_audit_protects_both_clean_clusters(tmp_path):
    """
    Memastikan jika 1 spesimen spesies B salah label (identik dengan spesies A):
    1) Hanya spesimen B_bad yang ditandai Exclude_From_Reference.
    2) Klaster bersih A TIDAK ikut dituduh (proteksi asimetris).
    3) Inti bersih spesies B (B1, B2, B3) TIDAK ikut dituduh (proteksi median-robust).
    """
    ids = [
        "A1|Lutjanus_a|Lutjanidae",
        "A2|Lutjanus_a|Lutjanidae",
        "A3|Lutjanus_a|Lutjanidae",
        "B1|Epinephelus_b|Epinephelidae",
        "B2|Epinephelus_b|Epinephelidae",
        "B3|Epinephelus_b|Epinephelidae",
        "B_bad|Epinephelus_b|Epinephelidae",
    ]
    mat = np.array([
        [0.000, 0.002, 0.002, 0.220, 0.220, 0.220, 0.000],
        [0.002, 0.000, 0.002, 0.220, 0.220, 0.220, 0.002],
        [0.002, 0.002, 0.000, 0.220, 0.220, 0.220, 0.002],
        [0.220, 0.220, 0.220, 0.000, 0.002, 0.002, 0.220],
        [0.220, 0.220, 0.220, 0.002, 0.000, 0.002, 0.220],
        [0.220, 0.220, 0.220, 0.002, 0.002, 0.000, 0.220],
        [0.000, 0.002, 0.002, 0.220, 0.220, 0.220, 0.000],
    ])
    csv_path = tmp_path / "dist.csv"
    pd.DataFrame(mat, index=ids, columns=ids).to_csv(csv_path)
    audit = div_mod.audit_misannotation(csv_path)
    flagged_ids = set(audit["seq_id"])
    assert flagged_ids == {"B_bad|Epinephelus_b|Epinephelidae"}
    assert audit.iloc[0]["action_recommended"] == "Exclude_From_Reference"


def test_species_medoid_selection_excludes_mislabelled_outlier():
    ids = [
        "B1|Epinephelus_b|Epinephelidae",
        "B2|Epinephelus_b|Epinephelidae",
        "B_bad|Epinephelus_b|Epinephelidae",
    ]
    mat = np.array([
        [0.000, 0.002, 0.220],
        [0.002, 0.000, 0.220],
        [0.220, 0.220, 0.000],
    ])
    dist_df = pd.DataFrame(mat, index=ids, columns=ids)
    meta = pd.DataFrame([
        {"accession": "B1", "species": "Epinephelus b", "family": "Epinephelidae", "country": "Indonesia", "length": 650},
        {"accession": "B2", "species": "Epinephelus b", "family": "Epinephelidae", "country": "China", "length": 660},
        {"accession": "B_bad", "species": "Epinephelus b", "family": "Epinephelidae", "country": "Indonesia", "length": 700},
    ])
    chosen = phy_mod.pilih_medoid_bersih_per_spesies(meta, dist_df, exclude_accs={"B_bad"})
    assert chosen.iloc[0]["accession"] == "B1"


def test_final_model_bundle_excludes_flagged_accessions():
    model_path = PROJECT_DIR / "results" / "models" / "species_id_model.joblib"
    if not model_path.exists():
        return
    bundle = joblib.load(model_path)
    ref_accs = set(bundle["ref_accessions"])
    for bad in ("PQ813541.1", "PQ812464.1", "PQ813508.1"):
        assert bad not in ref_accs
    assert len(ref_accs) == 226


def test_open_set_unknown_species_rejection_on_foreign_dna():
    model_path = PROJECT_DIR / "results" / "models" / "species_id_model.joblib"
    if not model_path.exists():
        return
    bundle = joblib.load(model_path)
    rng = np.random.default_rng(12345)
    random_dna = "".join(rng.choice(["A", "C", "G", "T"], size=650))
    res = ml_mod.identifikasi_sekuens(random_dna, bundle)
    assert res["status"] == "UNKNOWN_OR_OUT_OF_REFERENCE"


def test_clean_species_tree_places_ep_malabaricus_inside_epinephelidae():
    tf = PROJECT_DIR / "results" / "trees" / "iqtree_species.treefile"
    if not tf.exists():
        return
    tree = Phylo.read(tf, "newick")
    ep_tips = [t for t in tree.get_terminals() if "Epinephelidae" in t.name]
    mrca_ep = tree.common_ancestor(ep_tips)
    mrca_names = [t.name for t in mrca_ep.get_terminals()]
    # Semua 10 spesies Epinephelidae (termasuk E. malabaricus) harus monofiletik tanpa Lutjanidae!
    assert len(ep_tips) == 10
    assert all("Epinephelidae" in n for n in mrca_names)
