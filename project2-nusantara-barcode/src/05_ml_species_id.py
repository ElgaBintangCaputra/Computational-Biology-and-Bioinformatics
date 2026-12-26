"""
05_ml_species_id.py
===================
Langkah 5: Identifikasi Spesies Ikan Berbasis Machine Learning (Alignment-Free 6-mer),
Studi Ablasi Dampak Audit Kualitas GenBank, & Deteksi Spesies Asing (Open-Set Rejection).

Peningkatan Metodologis:
1. Perbandingan model yang ADIL: `LinearSVC` dibungkus dalam `Pipeline(Normalizer("l2"), LinearSVC)`
   agar tidak dirugikan oleh skala frekuensi 6-mer yang kecil (~0.001).
2. Evaluasi stabil: **Repeated Stratified K-Fold (5 x 3-fold = 15 evaluasi)** melaporkan
   `Mean ± SD` untuk Akurasi CV dan Macro-F1 pada 3 rezim ablasi:
   (1) Raw GenBank, (2) Post-Audit Clean, dan (3) Post-Audit + Resolusi Kompleks Thunnus.
3. Model produksi final (`species_id_model.joblib`) dilatih HANYA pada dataset **bersih pasca-audit**
   (`clean_mask`) sehingga tidak teracuni spesimen salah label lintas-famili/kongenerik.
4. Kalibrasi ambang penolakan **Open-Set (`UNKNOWN_OR_OUT_OF_REFERENCE`)**: menghitung batas
   kemiripan kosinus 6-mer dari distribusi intra- vs interspesies sehingga DNA ikan asing
   (di luar 29 spesies referensi) atau DNA acak TIDAK dipaksa ditebak menjadi kakap/kerapu.
"""

import itertools
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio import SeqIO
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from common import get_paths, load_config, setup_logger

BASES = ("A", "C", "G", "T")


def buat_kamus_kmer(k: int) -> dict[str, int]:
    return {"".join(km): idx for idx, km in enumerate(itertools.product(BASES, repeat=k))}


def hitung_vektor_kmer(seq: str, k: int, kmer_index: dict[str, int]) -> np.ndarray:
    """Ubah string DNA menjadi vektor frekuensi k-mer ternormalisasi (jumlah = 1)."""
    seq = seq.upper().replace("-", "")
    vec = np.zeros(len(kmer_index), dtype=np.float32)
    valid = 0
    for i in range(len(seq) - k + 1):
        km = seq[i : i + k]
        idx = kmer_index.get(km)
        if idx is not None:
            vec[idx] += 1.0
            valid += 1
    if valid > 0:
        vec /= valid
    return vec


def kalibrasi_ambang_unknown(X_clean: np.ndarray, y_clean: np.ndarray) -> dict[str, float]:
    """
    Kalibrasi batas kemiripan kosinus 6-mer untuk deteksi spesies asing (open-set rejection)
    dari kemiripan 1-NN intraspesies vs interspesies (non-Thunnus).
    """
    norms = np.linalg.norm(X_clean, axis=1, keepdims=True) + 1e-12
    X_norm = X_clean / norms
    sim_mat = X_norm @ X_norm.T
    np.fill_diagonal(sim_mat, -1.0)

    intra_nn, inter_nn = [], []
    n = len(y_clean)
    for i in range(n):
        same = [j for j in range(n) if y_clean[j] == y_clean[i] and j != i]
        diff = [
            j for j in range(n)
            if y_clean[j] != y_clean[i]
            and not ({y_clean[i], y_clean[j]} == {"Thunnus albacares", "Thunnus obesus"})
        ]
        if same:
            intra_nn.append(float(np.max(sim_mat[i, same])))
        if diff:
            inter_nn.append(float(np.max(sim_mat[i, diff])))

    p05_intra = float(np.percentile(intra_nn, 5))
    p95_inter = float(np.percentile(inter_nn, 95))
    # Titik tengah yang aman antara batas atas kemiripan antar-spesies dan batas bawah sesama spesies
    threshold = round(float(np.clip(0.5 * (p05_intra + p95_inter), 0.55, 0.85)), 4)
    return {
        "unknown_cosine_threshold": threshold,
        "intra_nn_p05": round(p05_intra, 4),
        "inter_nn_p95": round(p95_inter, 4),
    }


def identifikasi_sekuens(seq: str, bundle: dict) -> dict:
    """
    Memprediksi spesies dari sekuens kueri baru sekaligus mendeteksi apakah sekuens
    berada di luar 29 spesies referensi (Open-Set Unknown Rejection) atau masuk kompleks Thunnus.
    """
    k = bundle["k"]
    kmer_index = bundle["kmer_index"]
    vec = hitung_vektor_kmer(seq, k, kmer_index).reshape(1, -1)

    probs = bundle["rf_model"].predict_proba(vec)[0]
    classes = bundle["rf_model"].classes_
    top_idx = np.argsort(probs)[::-1][:3]
    top_preds = [(classes[i], float(probs[i])) for i in top_idx]

    ref_vecs = bundle["ref_matrix"]
    norms = np.linalg.norm(ref_vecs, axis=1) * (np.linalg.norm(vec) + 1e-12)
    sims = (ref_vecs @ vec.T).ravel() / (norms + 1e-12)
    nn_idx = np.argsort(sims)[::-1][:3]
    nearest = [
        {
            "accession": bundle["ref_accessions"][i],
            "species": bundle["ref_species"][i],
            "cosine_sim": round(float(sims[i]), 4),
        }
        for i in nn_idx
    ]

    cos_thr = float(bundle.get("unknown_cosine_threshold", 0.65))
    prob_thr = float(bundle.get("unknown_prob_threshold", 0.40))
    top_sp, top_prob = top_preds[0]
    top_cos = nearest[0]["cosine_sim"]

    if top_cos < cos_thr or top_prob < prob_thr:
        status = "UNKNOWN_OR_OUT_OF_REFERENCE"
        reason = (
            f"Kemiripan kosinus 6-mer tertinggi ({top_cos:.3f} < ambang {cos_thr:.3f}) atau "
            f"keyakinan RF ({top_prob*100:.1f}% < {prob_thr*100:.0f}%) terlalu rendah. "
            "Sekuens kemungkinan bukan termasuk 29 spesies ikan referensi (atau kualitas DNA buruk)."
        )
    elif top_sp in ("Thunnus albacares", "Thunnus obesus"):
        status = "AMBIGUOUS_THUNNUS_COMPLEX"
        reason = (
            f"Teridentifikasi sebagai kompleks mitokondria {top_sp} (cos={top_cos:.3f}, RF={top_prob*100:.1f}%). "
            "Karena introgresi mtDNA alami antara T. albacares dan T. obesus, konfirmasi spesies final "
            "memerlukan penanda nukleus (mis. ITS1/SNP)."
        )
    else:
        status = "IDENTIFIED"
        reason = (
            f"Teridentifikasi tegas sebagai {top_sp} "
            f"(kemiripan kosinus 6-mer={top_cos:.3f} >= {cos_thr:.3f}, keyakinan RF={top_prob*100:.1f}%)."
        )

    return {
        "status": status,
        "decision_reason": reason,
        "top_rf": top_preds,
        "nearest_matches": nearest,
        "thresholds": {"cosine": cos_thr, "rf_prob": prob_thr},
    }


def evaluasi_rezim_repeated(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    n_repeats: int,
    seed: int,
    models: dict,
    regime_label: str,
) -> tuple[list[dict], np.ndarray, str, float]:
    """Evaluasi RepeatedStratifiedKFold (Mean ± SD) + prediksi OOF tunggal untuk confusion matrix."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    single_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    rows = []
    best_preds = None
    best_name = None
    best_acc = -1.0

    for name, clf in models.items():
        fold_accs, fold_f1s = [], []
        for tr_idx, te_idx in rskf.split(X, y):
            est = clone(clf)
            est.fit(X[tr_idx], y[tr_idx])
            p = est.predict(X[te_idx])
            fold_accs.append(accuracy_score(y[te_idx], p))
            fold_f1s.append(f1_score(y[te_idx], p, average="macro"))

        mean_acc = float(np.mean(fold_accs))
        sd_acc = float(np.std(fold_accs, ddof=1))
        mean_f1 = float(np.mean(fold_f1s))
        sd_f1 = float(np.std(fold_f1s, ddof=1))

        rows.append({
            "Dataset_Regime": regime_label,
            "N_Sekuens": len(y),
            "Model": name,
            "CV_Accuracy": round(mean_acc, 4),
            "CV_Accuracy_SD": round(sd_acc, 4),
            "Macro_F1": round(mean_f1, 4),
            "Macro_F1_SD": round(sd_f1, 4),
        })

        if mean_acc >= best_acc:
            best_acc = mean_acc
            best_name = name
            best_preds = cross_val_predict(clone(clf), X, y, cv=single_cv)

    return rows, best_preds, best_name, best_acc


def main():
    cfg = load_config()
    paths = get_paths(cfg)
    logger = setup_logger(paths["log_file"])
    logger.info("== Langkah 5: Identifikasi Spesies Bebas-Alignment (6-mer + ML, Ablasi Audit & Open-Set) ==")

    k = cfg["ml"]["k"]
    n_splits = cfg["ml"]["cv_folds"]
    n_repeats = cfg["ml"].get("cv_repeats", 5)
    seed = cfg["ml"]["random_state"]
    prob_thr = cfg["ml"].get("unknown_prob_threshold", 0.40)
    kmer_index = buat_kamus_kmer(k)

    meta = pd.read_csv(paths["tables_dir"] / "02_aligned_metadata.csv")
    valid_acc = set(meta["accession"])

    raw_fasta = paths["processed_dir"] / "coi_raw.fasta"
    aln_fasta = paths["processed_dir"] / "coi_aligned_trimmed.fasta"
    source_fasta = raw_fasta if raw_fasta.exists() else aln_fasta

    raw_recs = [
        r for r in SeqIO.parse(source_fasta, "fasta")
        if r.id.split("|")[0] in valid_acc
    ]

    X = np.vstack([hitung_vektor_kmer(str(r.seq), k, kmer_index) for r in raw_recs])
    y = np.array([r.id.split("|")[1].replace("_", " ") for r in raw_recs])
    accs = np.array([r.id.split("|")[0] for r in raw_recs])

    models = {
        "1-NN Cosine (Baseline mirip BLAST)": KNeighborsClassifier(n_neighbors=1, metric="cosine"),
        "Linear SVM (L2-Norm 6-mer)": make_pipeline(
            Normalizer(norm="l2"), LinearSVC(C=1.0, random_state=seed)
        ),
        "Random Forest (6-mer)": RandomForestClassifier(
            n_estimators=300, random_state=seed, n_jobs=-1
        ),
    }

    # 1. Rezim Raw GenBank (n=229)
    raw_rows, _, _, _ = evaluasi_rezim_repeated(
        X, y, n_splits, n_repeats, seed, models,
        f"1. Raw GenBank (n={len(y)}, Sebelum Pembersihan Audit)",
    )

    # 2. Identifikasi clean_mask dari hasil Audit Presisi GenBank (Langkah 3b)
    ablation_rows = list(raw_rows)
    audit_path = paths["tables_dir"] / "03b_genbank_audit.csv"
    excl_accs = set()
    if audit_path.exists():
        audit_df = pd.read_csv(audit_path)
        if "action_recommended" in audit_df.columns:
            excl_accs = set(
                audit_df.loc[audit_df["action_recommended"] == "Exclude_From_Reference", "accession"]
            )
    clean_mask = np.array([a not in excl_accs for a in accs], dtype=bool)
    X_clean, y_clean, accs_clean = X[clean_mask], y[clean_mask], accs[clean_mask]

    # 2. Rezim Post-Audit Clean
    clean_rows, clean_best_preds, clean_best_name, clean_best_acc = evaluasi_rezim_repeated(
        X_clean, y_clean, n_splits, n_repeats, seed, models,
        f"2. Post-Audit Clean (n={len(y_clean)}, Tanpa {len(excl_accs)} Spesimen Mislabel/Outlier)",
    )
    ablation_rows.extend(clean_rows)

    # 3. Rezim Post-Audit + Resolusi Kompleks Introgresi Thunnus
    y_thunnus_merged = np.array([
        "Thunnus albacares/obesus (mtDNA complex)"
        if sp in ("Thunnus albacares", "Thunnus obesus")
        else sp
        for sp in y_clean
    ])
    thunnus_rows, _, _, _ = evaluasi_rezim_repeated(
        X_clean, y_thunnus_merged, n_splits, n_repeats, seed, models,
        f"3. Post-Audit + Thunnus Complex Resolved (n={len(y_clean)})",
    )
    ablation_rows.extend(thunnus_rows)

    comp_df = (
        pd.DataFrame(clean_rows)[["Model", "CV_Accuracy", "CV_Accuracy_SD", "Macro_F1", "Macro_F1_SD"]]
        .sort_values("CV_Accuracy", ascending=False)
    )
    comp_df.to_csv(paths["tables_dir"] / "05_ml_comparison.csv", index=False)
    logger.info(f"Performa Model Pasca-Audit ({n_repeats}x{n_splits}-Fold Repeated CV, n={len(y_clean)}):\n" + comp_df.to_string(index=False))

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(paths["tables_dir"] / "05_ml_ablation_audit.csv", index=False)
    logger.info("Studi Ablasi Dampak Audit GenBank:\n" + ablation_df.to_string(index=False))

    # Plot Confusion Matrix pada dataset BERSIH pasca-audit (menunjukkan sisa galat hanya di Thunnus!)
    labels = sorted(set(y_clean))
    cm = confusion_matrix(y_clean, clean_best_preds, labels=labels)
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, cbar=False, ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix Pasca-Audit (n={len(y_clean)}) — {clean_best_name} "
        f"(Repeated CV={clean_best_acc*100:.2f}%)",
        fontweight="bold",
    )
    ax.set_xlabel("Prediksi Spesies")
    ax.set_ylabel("Spesies Sebenarnya")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(paths["figures_dir"] / "05_confusion_matrix.png", dpi=220)
    plt.close()

    # Kalibrasi ambang open-set & latih model final HANYA pada dataset BERSIH pasca-audit!
    cal = kalibrasi_ambang_unknown(X_clean, y_clean)
    logger.info(
        f"Kalibrasi Open-Set Unknown Rejection: cosine_thr={cal['unknown_cosine_threshold']} "
        f"(intra_p05={cal['intra_nn_p05']}, inter_p95={cal['inter_nn_p95']}, rf_prob_thr={prob_thr})"
    )

    rf_final = RandomForestClassifier(
        n_estimators=300, random_state=seed, n_jobs=-1
    ).fit(X_clean, y_clean)

    joblib.dump(
        {
            "k": k,
            "kmer_index": kmer_index,
            "rf_model": rf_final,
            "ref_matrix": X_clean,
            "ref_species": y_clean.tolist(),
            "ref_accessions": accs_clean.tolist(),
            "excluded_accessions": sorted(excl_accs),
            "unknown_cosine_threshold": cal["unknown_cosine_threshold"],
            "unknown_prob_threshold": prob_thr,
            "open_set_calibration": cal,
        },
        paths["models_dir"] / "species_id_model.joblib",
    )
    logger.info(f"Model produksi final disimpan (n={len(y_clean)} bersih, mengecualikan {sorted(excl_accs)}).")
    logger.info("Selesai Langkah 5.")


if __name__ == "__main__":
    main()
