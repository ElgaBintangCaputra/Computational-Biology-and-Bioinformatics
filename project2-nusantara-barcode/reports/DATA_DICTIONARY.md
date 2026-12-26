# 📋 Kamus Data & Dokumentasi Input–Proses–Output (Project 2: IchthyoCode)

Dokumen ini merinci **setiap file input, proses transformasi, dan file output** pada pipeline **IchthyoCode**.

---

## 1. Alur Lengkap Input → Proses → Output

| Tahap | Skrip | Input Utama | Proses yang Dilakukan | Output yang Dihasilkan |
|---|---|---|---|---|
| **1. Akuisisi & QC Sekuens** | `src/01_fetch_sequences.py` | `config.yaml` (29 spesies ikan) + NCBI Entrez | Unduh catatan GenBank (`.gb`) ber-cache; ekstrak `country` & `lat_lon`; saring panjang (`>= 550 bp`), basa ambigu (`<= 1%`), hapus duplikat tanpa lokasi, prioritaskan sampel Indonesia (`max 8/spesies`) | `data/raw/*.gb`, `data/processed/coi_raw.fasta`, `results/tables/01_sequence_metadata.csv` |
| **2. Alignment & Trimming** | `src/02_align.py` | `data/processed/coi_raw.fasta` | Multiple Sequence Alignment dengan `MAFFT --auto`; buang kolom dengan cakupan `< 80%` dan sekuens dengan cakupan `< 85%` | `data/processed/coi_aligned_raw.fasta`, `coi_aligned_trimmed.fasta` (229 × 636 bp), `results/tables/02_aligned_metadata.csv` |
| **3. Jarak K2P & Barcode Gap** | `src/03_distance_barcode_gap.py` | `coi_aligned_trimmed.fasta` | Hitung jarak evolusi Kimura 2-Parameter (transisi vs transversi) berpasangan; evaluasi intra- vs interspesifik dan *nearest neighbor* per spesies | `results/tables/03_k2p_distance_matrix.csv`, `03_barcode_gap_per_species.csv`, `03_distance_summary.csv`, `results/figures/03_barcode_gap_plot.png` |
| **4. Audit Presisi GenBank & PopGen** | `src/03b_diversity_selection.py` | `coi_aligned_trimmed.fasta`, `03_k2p_distance_matrix.csv` | Audit asimetris berbasis **median** untuk deteksi mislabel tanpa menuduh klaster bersih; verifikasi ORF mitokondria vertebrata (Tabel 2); hitung $h, H_d, S, \pi$, *Tajima's D*, & dampak pembersihan *Before vs After* | `03b_genbank_audit.csv`, `03b_audit_impact_summary.csv`, `03b_barcode_gap_post_audit.csv`, `03b_population_genetics.csv`, `03b_population_genetics_post_audit.csv`, `03b_codon_position_stats.csv`, `03b_diversity_codon_stats.png` |
| **5. Rekonstruksi Filogeni & Uji Monofili** | `src/04_phylogeny.py` | `coi_aligned_trimmed.fasta`, `03_k2p_distance_matrix.csv`, `03b_genbank_audit.csv` | Pilih **medoid bersih** per spesies (bebas spesimen `Exclude_From_Reference`); bangun pohon NJ & Maximum-Likelihood **IQ-TREE 2** (`-m MFP -B 1000 -seed 42`); uji monofili pohon penuh sebelum vs sesudah audit | `04_species_representatives.csv`, `03b_monophyly_check.csv`, `results/trees/nj_full.nwk`, `iqtree_species.treefile`, `iqtree_full.treefile`, `results/figures/04_*.png` & `.pdf` |
| **6. Klasifikasi ML 6-mer & Open-Set** | `src/05_ml_species_id.py` | `02_aligned_metadata.csv`, `03b_genbank_audit.csv`, `coi_raw.fasta` | Ekstraksi fitur 6-mer (4.096 dim); **Repeated 5×3-Fold Stratified CV** (`Mean ± SD`) membandingkan 1-NN Cosine, L2-Norm Linear SVM, dan Random Forest pada 3 rezim ablasi; latih model produksi HANYA pada data bersih ($n=226$) + kalibrasi ambang deteksi spesies asing (*open-set rejection*) | `05_ml_comparison.csv`, `05_ml_ablation_audit.csv`, `results/models/species_id_model.joblib`, `results/figures/05_confusion_matrix.png` |
| **7. Peta Geografis** | `src/06_map.py` | `02_aligned_metadata.csv` | Gabungkan koordinat asli GenBank & *centroid* negara secara transparan untuk visualisasi sebaran Indo-Pasifik | `results/tables/06_metadata_with_coords.csv`, `results/figures/06_sampling_map.html`, `06_country_distribution.png` |

---

## 2. Kamus Kolom Output Penting

- **`03_barcode_gap_per_species.csv`** & **`03b_barcode_gap_post_audit.csv`**: `species`, `family`, `n_seq`, `mean_intra_k2p`, `max_intra_k2p`, `min_inter_k2p`, `nearest_neighbor`, `barcode_gap` (`min_inter - max_intra`), `has_gap` (`True`/`False`).
- **`03b_genbank_audit.csv`**: `seq_id`, `accession`, `nominal_species`, `nominal_family`, `median_dist_to_own_species` (tahan outlier), `mean_dist_to_own_species`, `nearest_other_seq`, `nearest_other_species`, `min_dist_to_other`, `status_audit`, `action_recommended` (`Exclude_From_Reference` / `Require_Nuclear_Marker` / `Review_Taxonomy`).
- **`03b_audit_impact_summary.csv`**: Perbandingan langsung *Before vs After Cleaning* ($n=229 \to n=226$) pada jarak K2P, rasio inter/intra, jumlah spesies dengan Barcode Gap positif, dan keragaman nukleotida $\pi$.
- **`03b_population_genetics.csv`** & **`03b_population_genetics_post_audit.csv`**: `h` (jumlah haplotipe unik), `Hd` (keragaman haplotipe 0–1), `S` (situs segregasi), `pi` (keragaman nukleotida per situs), `tajimas_D` (statistik uji netralitas).
- **`03b_codon_position_stats.csv`**: `Posisi_Kodon` (1, 2, 3), `Jumlah_Situs` (212 kodon), `Situs_Polimorfik`, `Persen_Polimorfik`, `GC_Persen`, `ORF_Frame_Terpilih`, `Total_Internal_Stop_ORF` (verifikasi translasi Kode Genetik Mitokondria Vertebrata Tabel 2 NCBI = 0 stop codon internal).
- **`03b_monophyly_check.csv`**: Uji monofili pohon ML IQ-TREE 2 sebelum (`monophyletic`) dan sesudah (`monophyletic_post_audit`) pembersihan 3 spesimen salah label.
- **`04_species_representatives.csv`**: Daftar 29 medoid bersih yang dipakai membangun pohon tingkat spesies `iqtree_species.treefile`.
- **`05_ml_ablation_audit.csv`**: Studi ablasi Repeated 5×3-Fold Stratified CV (`CV_Accuracy ± SD`, `Macro_F1 ± SD`) pada 3 rezim dataset: (1) Raw GenBank ($n=229$), (2) Post-Audit Clean ($n=226$), dan (3) Post-Audit + Resolusi Kompleks Introgresi *Thunnus* ($n=226$).
