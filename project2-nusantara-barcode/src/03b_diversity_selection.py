"""
03b_diversity_selection.py
==========================
Langkah 3b (Audit Presisi Asimetris GenBank Berbasis Median, Genetika Populasi, & Verifikasi ORF):
1. Audit otomatis kesalahan label (Median-Robust Asymmetric Precision GenBank Audit):
   - Menggunakan **median** jarak intraspesifik (tahan terhadap outlier minoritas) sehingga
     inti klaster bersih dari spesies yang terkontaminasi (mis. 5 sekuens asli E. malabaricus)
     TIDAK ikut tertuduh hanya karena 2–3 spesimen salah label menaikkan rata-rata aritmetika!
   - Tidak menuduh klaster referensi spesies lain yang bersih (median_intra <= 0.02) ketika
     didekati spesimen salah label dari genus/famili lain.
   - Memisahkan tegas 3 kategori tindakan:
     a) `Exclude_From_Reference`: salah label lintas-famili atau outlier >5% K2P yang lebih
        dekat ke spesies lain dibanding klaster nominalnya sendiri.
     b) `Require_Nuclear_Marker`: introgresi / divergensi dangkal kongenerik (<2% K2P,
        mis. Thunnus albacares vs Thunnus obesus).
     c) `Review_Taxonomy`: divergensi intraspesifik >5% K2P tetapi masih jauh lebih dekat
        ke spesiesnya sendiri dibanding spesies lain (kompleks kriptik/filogeografi).
2. Verifikasi Open Reading Frame (ORF) Kode Genetik Mitokondria Vertebrata (Translasi Tabel 2 NCBI)
   & analisis variasi per posisi kodon (Posisi 1, 2, vs 3) serta Sliding Window pi(x) penuh.
3. Statistik genetika populasi (h, Hd, S, pi, Tajima's D) dan Barcode Gap
   **Sebelum vs Sesudah Pembersihan Audit** (`03b_audit_impact_summary.csv`).
"""

import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio import AlignIO, Phylo
from Bio.Seq import Seq

from common import PROJECT_DIR, get_paths, load_config, setup_logger

VALID = {"A", "C", "G", "T"}


def tajimas_d(n: int, S: int, k_hat: float) -> float:
    """Menghitung Tajima's D dari jumlah sampel n, situs segregasi S, dan rata-rata selisih berpasangan k_hat."""
    if n < 4 or S == 0:
        return np.nan
    a1 = sum(1.0 / i for i in range(1, n))
    a2 = sum(1.0 / (i * i) for i in range(1, n))
    b1 = (n + 1.0) / (3.0 * (n - 1.0))
    b2 = (2.0 * (n * n + n + 3.0)) / (9.0 * n * (n - 1.0))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (n + 2.0) / (a1 * n) + a2 / (a1 * a1)
    e1 = c1 / a1
    e2 = c2 / (a1 * a1 + a2)
    denom = math.sqrt(max(1e-12, e1 * S + e2 * S * (S - 1)))
    theta_w = S / a1
    return (k_hat - theta_w) / denom


def statistik_populasi(seqs: list[str]) -> dict:
    n = len(seqs)
    L = len(seqs[0])
    counts = Counter(seqs)
    h = len(counts)
    hd = (n / (n - 1.0)) * (1.0 - sum((c / n) ** 2 for c in counts.values())) if n > 1 else 0.0

    S = 0
    for col in range(L):
        bases = {s[col] for s in seqs if s[col] in VALID}
        if len(bases) > 1:
            S += 1

    diffs = []
    valid_lens = []
    for i in range(n):
        for j in range(i + 1, n):
            d = 0
            v = 0
            for a, b in zip(seqs[i], seqs[j]):
                if a in VALID and b in VALID:
                    v += 1
                    if a != b:
                        d += 1
            diffs.append(d)
            valid_lens.append(v)

    k_hat = float(np.mean(diffs)) if diffs else 0.0
    pi = float(np.mean([d / v for d, v in zip(diffs, valid_lens) if v > 0])) if diffs else 0.0
    td = tajimas_d(n, S, k_hat)
    return {
        "h": h,
        "Hd": round(hd, 4),
        "S": S,
        "pi": round(pi, 5),
        "tajimas_D": round(td, 3) if not np.isnan(td) else np.nan,
    }


def verifikasi_orf_mitokondria(seqs: list[str], table_id: int = 2) -> tuple[int, dict[int, int]]:
    """
    Mengecek ketiga kerangka baca (reading frame 0, 1, 2) menggunakan Kode Genetik
    Mitokondria Vertebrata (NCBI Translation Table 2) untuk menemukan frame fungsional
    bebas stop codon internal (uji bebas pseudogen NUMT).
    """
    stop_counts = {}
    for frame in (0, 1, 2):
        total_stops = 0
        for s in seqs:
            clean = "".join(c if c in VALID else "N" for c in s[frame:])
            trim_len = (len(clean) // 3) * 3
            if trim_len < 3:
                continue
            aa = str(Seq(clean[:trim_len]).translate(table=table_id))
            total_stops += aa[:-1].count("*")
        stop_counts[frame] = total_stops
    best_frame = min(stop_counts, key=stop_counts.get)
    return best_frame, stop_counts


def analisis_posisi_kodon(seqs: list[str]) -> pd.DataFrame:
    """Bandingkan GC%, % situs polimorfik, dan verifikasi ORF pada posisi kodon ke-1, ke-2, dan ke-3."""
    L = len(seqs[0])
    best_frame, stop_counts = verifikasi_orf_mitokondria(seqs, table_id=2)
    rows = []
    for pos in (0, 1, 2):
        col_idx = (best_frame + pos) % 3
        cols = list(range(col_idx, L, 3))
        poly = 0
        gc = 0
        tot = 0
        for c in cols:
            bases = [s[c] for s in seqs if s[c] in VALID]
            if len(set(bases)) > 1:
                poly += 1
            gc += sum(1 for b in bases if b in ("G", "C"))
            tot += len(bases)
        rows.append({
            "Posisi_Kodon": f"Posisi {pos + 1}",
            "Jumlah_Situs": len(cols),
            "Situs_Polimorfik": poly,
            "Persen_Polimorfik": round(100 * poly / max(1, len(cols)), 1),
            "GC_Persen": round(100 * gc / max(1, tot), 1),
            "ORF_Frame_Terpilih": best_frame + 1,
            "Total_Internal_Stop_ORF": stop_counts[best_frame],
        })
    return pd.DataFrame(rows)


def hitung_sliding_window_pi_penuh(seqs: list[str], win: int = 45, step: int = 15) -> tuple[list[float], list[float]]:
    """Menghitung keragaman nukleotida per situs pi(x) dengan koreksi n/(n-1) pada seluruh sekuens."""
    L = len(seqs[0])
    site_pi = np.zeros(L, dtype=float)
    for c in range(L):
        col_b = [s[c] for s in seqs if s[c] in VALID]
        n_b = len(col_b)
        if n_b <= 1:
            site_pi[c] = 0.0
            continue
        freqs = Counter(col_b)
        sum_sq = sum((cnt / n_b) ** 2 for cnt in freqs.values())
        site_pi[c] = (n_b / (n_b - 1.0)) * (1.0 - sum_sq)

    win_centers, win_pi = [], []
    for start in range(0, L - win + 1, step):
        win_centers.append(start + win / 2.0)
        win_pi.append(float(np.mean(site_pi[start : start + win])))
    return win_centers, win_pi


def audit_misannotation(dist_csv: Path, threshold: float = 0.05) -> pd.DataFrame:
    """
    Deteksi otomatis asimetris berbasis MEDIAN (Median-Robust Precision GenBank Audit):
    - Memakai median jarak ke sesama spesies (`median_intra`) agar klaster inti yang bersih
      tidak terdistorsi oleh minoritas spesimen salah label di dalam spesies yang sama.
    - Tidak menuduh klaster referensi spesies lain yang bersih (`median_intra <= 0.02`) ketika
      ada spesimen outlier dari genus/famili lain yang mendekatinya.
    """
    df = pd.read_csv(dist_csv, index_col=0)
    ids = df.index.tolist()
    sp = [i.split("|")[1].replace("_", " ") for i in ids]
    genus = [s.split(" ")[0] for s in sp]
    fam = [i.split("|")[2] for i in ids]

    median_intra_all = np.zeros(len(ids), dtype=float)
    mean_intra_all = np.zeros(len(ids), dtype=float)
    for idx in range(len(ids)):
        same_idx = [j for j, s in enumerate(sp) if s == sp[idx] and j != idx]
        if same_idx:
            vals = df.iloc[idx, same_idx].values.astype(float)
            median_intra_all[idx] = float(np.median(vals))
            mean_intra_all[idx] = float(np.mean(vals))

    flagged = []
    for idx, seq_id in enumerate(ids):
        own_sp = sp[idx]
        own_gen = genus[idx]
        own_fam = fam[idx]
        med_intra = median_intra_all[idx]
        mean_intra = mean_intra_all[idx]

        other_idx = [j for j, s in enumerate(sp) if s != own_sp]
        nearest_other_pos = other_idx[int(np.argmin(df.iloc[idx, other_idx].values))]
        min_inter = float(df.iloc[idx, nearest_other_pos])
        other_sp = sp[nearest_other_pos]
        other_gen = genus[nearest_other_pos]
        other_fam = fam[nearest_other_pos]
        other_med_intra = median_intra_all[nearest_other_pos]

        # Normal: kompak di spesies sendiri dan lebih dekat ke spesies sendiri daripada ke spesies lain
        if med_intra <= threshold and min_inter >= max(0.02, med_intra):
            continue

        # Cek Asimetri: Referensi bersih yang hanya didekati spesimen salah label lintas-genus
        if med_intra <= 0.02 and own_gen != other_gen and other_med_intra > threshold:
            continue

        if min_inter < 0.02 and med_intra > threshold:
            status = "Suspek Kuat Mislabel Spesimen (Identik Spesies Lain)"
            action = "Exclude_From_Reference"
        elif med_intra > threshold and own_fam != other_fam:
            status = "Outlier Lintas-Famili / Suspek Mislabel"
            action = "Exclude_From_Reference"
        elif med_intra > threshold and min_inter < med_intra:
            status = "Outlier Kongenerik / Suspek Misidentifikasi dalam Genus (>5% K2P)"
            action = "Exclude_From_Reference"
        elif min_inter < 0.02 and own_gen == other_gen:
            status = f"Introgresi / Divergensi Dangkal Kongenerik ({own_gen})"
            action = "Require_Nuclear_Marker"
        elif med_intra > threshold:
            status = "Divergensi Intraspesifik Tinggi (Kompleks Kriptik / Filogeografi)"
            action = "Review_Taxonomy"
        else:
            continue

        flagged.append({
            "seq_id": seq_id,
            "accession": seq_id.split("|")[0],
            "nominal_species": own_sp,
            "nominal_family": own_fam,
            "median_dist_to_own_species": round(med_intra, 4),
            "mean_dist_to_own_species": round(mean_intra, 4),
            "nearest_other_seq": ids[nearest_other_pos],
            "nearest_other_species": other_sp,
            "min_dist_to_other": round(min_inter, 4),
            "status_audit": status,
            "action_recommended": action,
        })
    return pd.DataFrame(flagged)


def hitung_barcode_gap_dari_matriks(dist_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Hitung Barcode Gap per spesies dan metrik ringkasan dari matriks jarak K2P."""
    ids = dist_df.index.tolist()
    mat = dist_df.values.astype(float)
    species_list = [rid.split("|")[1].replace("_", " ") for rid in ids]
    family_list = [rid.split("|")[2] for rid in ids]
    sp_arr = np.array(species_list)
    fam_map = dict(zip(species_list, family_list))

    intra_vals, inter_vals = [], []
    n = len(ids)
    for i in range(n):
        for j in range(i + 1, n):
            if species_list[i] == species_list[j]:
                intra_vals.append(mat[i, j])
            else:
                inter_vals.append(mat[i, j])

    gap_rows = []
    for sp in sorted(set(species_list)):
        idx_sp = np.where(sp_arr == sp)[0]
        idx_other = np.where(sp_arr != sp)[0]
        sub_intra = mat[np.ix_(idx_sp, idx_sp)]
        iu = np.triu_indices(len(idx_sp), k=1)
        intra_dists = sub_intra[iu]
        max_intra = float(np.max(intra_dists)) if len(intra_dists) > 0 else 0.0
        mean_intra = float(np.mean(intra_dists)) if len(intra_dists) > 0 else 0.0

        sub_inter = mat[np.ix_(idx_sp, idx_other)]
        min_inter = float(np.min(sub_inter))
        min_pos = np.unravel_index(np.argmin(sub_inter), sub_inter.shape)
        nn_species = species_list[idx_other[min_pos[1]]]
        gap = min_inter - max_intra
        gap_rows.append({
            "species": sp,
            "family": fam_map[sp],
            "n_seq": len(idx_sp),
            "mean_intra_k2p": round(mean_intra, 4),
            "max_intra_k2p": round(max_intra, 4),
            "min_inter_k2p": round(min_inter, 4),
            "nearest_neighbor": nn_species,
            "barcode_gap": round(gap, 4),
            "has_gap": gap > 0,
        })

    gap_df = pd.DataFrame(gap_rows).sort_values("barcode_gap", ascending=False)
    stats = {
        "n_seq": n,
        "n_species": len(gap_df),
        "mean_intra": round(float(np.mean(intra_vals)), 4),
        "max_intra": round(float(np.max(intra_vals)), 4),
        "mean_inter": round(float(np.mean(inter_vals)), 4),
        "min_inter": round(float(np.min(inter_vals)), 4),
        "ratio_inter_intra": round(float(np.mean(inter_vals)) / max(1e-9, float(np.mean(intra_vals))), 1),
        "n_positive_gap": int(gap_df["has_gap"].sum()),
    }
    return gap_df, stats


def cek_monofili_pohon(treefile: Path, exclude_accs: set[str] | None = None) -> pd.DataFrame:
    """Uji apakah tiap spesies membentuk klad monofiletik di pohon IQ-TREE 2 (mentah & opsional pasca-audit)."""
    if not treefile.exists():
        return pd.DataFrame()
    tree = Phylo.read(treefile, "newick")
    if exclude_accs:
        for tip in list(tree.get_terminals()):
            if tip.name.split("|")[0] in exclude_accs:
                tree.prune(tip)
    tips = tree.get_terminals()
    by_sp = {}
    for t in tips:
        sp = t.name.split("|")[1].replace("_", " ")
        by_sp.setdefault(sp, []).append(t)

    rows = []
    for sp, sp_tips in sorted(by_sp.items()):
        mrca = tree.common_ancestor(sp_tips)
        mrca_tips = mrca.get_terminals()
        is_mono = len(mrca_tips) == len(sp_tips)
        rows.append({
            "species": sp,
            "n_tips": len(sp_tips),
            "n_tips_in_mrca": len(mrca_tips),
            "monophyletic": is_mono,
        })
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    paths = get_paths(cfg)
    logger = setup_logger(paths["log_file"])
    logger.info("== Langkah 3b: Audit Presisi Median GenBank, Genetika Populasi, & Verifikasi ORF ==")

    aln = AlignIO.read(paths["processed_dir"] / "coi_aligned_trimmed.fasta", "fasta")
    seqs = [str(r.seq).upper() for r in aln]
    ids = [r.id for r in aln]
    dist_csv = paths["tables_dir"] / "03_k2p_distance_matrix.csv"
    dist_df = pd.read_csv(dist_csv, index_col=0)

    # 1. Audit Presisi GenBank Berbasis Median
    audit_df = audit_misannotation(dist_csv)
    audit_df.to_csv(paths["tables_dir"] / "03b_genbank_audit.csv", index=False)
    excl_accs = (
        set(audit_df.loc[audit_df["action_recommended"] == "Exclude_From_Reference", "accession"])
        if not audit_df.empty
        else set()
    )
    logger.info(
        f"  Audit Presisi GenBank (Median-Robust): {len(audit_df)} entri ditandai "
        f"({len(excl_accs)} spesimen direkomendasikan Exclude_From_Reference: {sorted(excl_accs)})."
    )
    if not audit_df.empty:
        logger.info("\n" + audit_df.to_string(index=False))

    # 2. Statistik Genetika Populasi (Mentah & Pasca-Audit)
    by_sp_raw, by_sp_clean = {}, {}
    for rid, s in zip(ids, seqs):
        acc = rid.split("|")[0]
        sp = rid.split("|")[1].replace("_", " ")
        by_sp_raw.setdefault(sp, []).append(s)
        if acc not in excl_accs:
            by_sp_clean.setdefault(sp, []).append(s)

    pop_raw = pd.DataFrame([
        {"species": sp, "n": len(ss), **statistik_populasi(ss)} for sp, ss in sorted(by_sp_raw.items())
    ])
    pop_clean = pd.DataFrame([
        {"species": sp, "n": len(ss), **statistik_populasi(ss)} for sp, ss in sorted(by_sp_clean.items())
    ])
    pop_raw.to_csv(paths["tables_dir"] / "03b_population_genetics.csv", index=False)
    pop_clean.to_csv(paths["tables_dir"] / "03b_population_genetics_post_audit.csv", index=False)
    logger.info(
        f"  Rata-rata pi per spesies: Raw={pop_raw['pi'].mean():.5f} -> Post-Audit={pop_clean['pi'].mean():.5f} | "
        f"Rata-rata Hd: Raw={pop_raw['Hd'].mean():.3f} -> Post-Audit={pop_clean['Hd'].mean():.3f}"
    )

    # 3. Barcode Gap Before vs After Cleaning
    gap_raw, stats_raw = hitung_barcode_gap_dari_matriks(dist_df)
    clean_ids = [i for i in dist_df.index if i.split("|")[0] not in excl_accs]
    gap_clean, stats_clean = hitung_barcode_gap_dari_matriks(dist_df.loc[clean_ids, clean_ids])
    gap_clean.to_csv(paths["tables_dir"] / "03b_barcode_gap_post_audit.csv", index=False)

    em_pi_raw = float(pop_raw.loc[pop_raw["species"] == "Epinephelus malabaricus", "pi"].iloc[0])
    em_pi_clean = float(pop_clean.loc[pop_clean["species"] == "Epinephelus malabaricus", "pi"].iloc[0])
    em_gap_raw = float(gap_raw.loc[gap_raw["species"] == "Epinephelus malabaricus", "barcode_gap"].iloc[0])
    em_gap_clean = float(gap_clean.loc[gap_clean["species"] == "Epinephelus malabaricus", "barcode_gap"].iloc[0])
    la_gap_raw = float(gap_raw.loc[gap_raw["species"] == "Lutjanus argentimaculatus", "barcode_gap"].iloc[0])
    la_gap_clean = float(gap_clean.loc[gap_clean["species"] == "Lutjanus argentimaculatus", "barcode_gap"].iloc[0])

    impact_df = pd.DataFrame([
        {"Metrik": "Jumlah Sekuens", "Sebelum_Audit_Raw": stats_raw["n_seq"], "Sesudah_Audit_Clean": stats_clean["n_seq"]},
        {"Metrik": "Rata-rata Jarak Intraspesifik K2P", "Sebelum_Audit_Raw": stats_raw["mean_intra"], "Sesudah_Audit_Clean": stats_clean["mean_intra"]},
        {"Metrik": "Maksimum Jarak Intraspesifik K2P", "Sebelum_Audit_Raw": stats_raw["max_intra"], "Sesudah_Audit_Clean": stats_clean["max_intra"]},
        {"Metrik": "Rata-rata Jarak Interspesifik K2P", "Sebelum_Audit_Raw": stats_raw["mean_inter"], "Sesudah_Audit_Clean": stats_clean["mean_inter"]},
        {"Metrik": "Rasio Inter/Intra K2P (x)", "Sebelum_Audit_Raw": stats_raw["ratio_inter_intra"], "Sesudah_Audit_Clean": stats_clean["ratio_inter_intra"]},
        {"Metrik": "Spesies dengan Barcode Gap > 0", "Sebelum_Audit_Raw": f"{stats_raw['n_positive_gap']}/29", "Sesudah_Audit_Clean": f"{stats_clean['n_positive_gap']}/29"},
        {"Metrik": "Rata-rata Keragaman Nukleotida (pi)", "Sebelum_Audit_Raw": round(float(pop_raw["pi"].mean()), 5), "Sesudah_Audit_Clean": round(float(pop_clean["pi"].mean()), 5)},
        {"Metrik": "E. malabaricus pi (distorsi mislabel)", "Sebelum_Audit_Raw": em_pi_raw, "Sesudah_Audit_Clean": em_pi_clean},
        {"Metrik": "E. malabaricus Barcode Gap (K2P)", "Sebelum_Audit_Raw": em_gap_raw, "Sesudah_Audit_Clean": em_gap_clean},
        {"Metrik": "L. argentimaculatus Barcode Gap (K2P)", "Sebelum_Audit_Raw": la_gap_raw, "Sesudah_Audit_Clean": la_gap_clean},
    ])
    impact_df.to_csv(paths["tables_dir"] / "03b_audit_impact_summary.csv", index=False)
    logger.info("  Dampak Audit GenBank (Before vs After):\n" + impact_df.to_string(index=False))

    # 4. Statistik Posisi Kodon & Verifikasi ORF Mitokondria (Table 2)
    codon_df = analisis_posisi_kodon(seqs)
    codon_df.to_csv(paths["tables_dir"] / "03b_codon_position_stats.csv", index=False)
    logger.info("  Statistik Posisi Kodon & Verifikasi ORF Mitokondria:\n" + codon_df.to_string(index=False))

    # 5. Sliding window keragaman nukleotida sepanjang 636 bp COI pada seluruh sekuens bersih
    clean_seqs = [s for rid, s in zip(ids, seqs) if rid.split("|")[0] not in excl_accs]
    win_centers, win_pi = hitung_sliding_window_pi_penuh(clean_seqs, win=45, step=15)

    # Plot 2 panel: (Kiri) Sliding Window Variabilitas COI, (Kanan) Posisi Kodon 1 vs 2 vs 3
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(win_centers, win_pi, lw=2.3, color="#1f77b4")
    axes[0].fill_between(win_centers, win_pi, alpha=0.2, color="#1f77b4")
    axes[0].set_title(
        f"Profil Sliding-Window Keragaman Nukleotida COI (636 bp, n={len(clean_seqs)} bersih)",
        fontweight="bold",
    )
    axes[0].set_xlabel("Posisi Nukleotida (bp)")
    axes[0].set_ylabel("Keragaman Nukleotida (π per Situs)")

    x = np.arange(len(codon_df))
    w = 0.35
    axes[1].bar(x - w / 2, codon_df["Persen_Polimorfik"], width=w, color="#d62728", label="% Situs Polimorfik")
    axes[1].bar(x + w / 2, codon_df["GC_Persen"], width=w, color="#2ca02c", label="GC %")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(codon_df["Posisi_Kodon"])
    axes[1].set_title("Variabilitas & GC% per Posisi Kodon Gen COI (ORF Terverifikasi)", fontweight="bold")
    axes[1].set_ylabel("Persentase (%)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(paths["figures_dir"] / "03b_diversity_codon_stats.png", dpi=220)
    plt.close()
    logger.info("Selesai Langkah 3b.")


if __name__ == "__main__":
    main()
