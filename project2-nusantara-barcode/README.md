# 🐟 IchthyoCode: Filogenetika molekuler penanda mitokondria COI, audit integritas anotasi GenBank, dan klasifikasi *k*-mer bebas-penjajaran pada 29 spesies ikan komersial Indonesia

> **Bidang Riset:** Molecular Bioinformatics • DNA Barcoding • Molecular Evolution & Phylogenetics • Population Genetics • Automated Bio-HPC Workflows (`Snakemake`) • Alignment-Free Machine Learning (Open-Set)  
> **Cakupan Taksonomi:** **29 Spesies Ikan Konsumsi Utama Indonesia** (Segitiga Terumbu Karang / *Coral Triangle*) — Famili *Lutjanidae* (Kakap), *Epinephelidae* (Kerapu), & *Scombridae* (Tuna/Tongkol)

---

## 1. Latar Belakang, Urgensi, & Kebaruan (*Novelty*)

### Sebenarnya Penelitian Ini Untuk Apa?
Bayangkan ikan kakap merah atau kerapu sunu yang sudah dipotong menjadi **fillet tanpa kepala, kulit, dan sirip** di pasar ekspor atau supermarket. Secara kasat mata, mustahil membedakan mana kakap merah mahal dan mana ikan murah. **IchthyoCode** membangun sistem "pemindai barcode DNA" otomatis (berbasis gen mitokondria **COI**) untuk mengidentifikasi 29 spesies ikan komersial utama Indonesia—**sekaligus mengaudit kebersihan data referensi publik GenBank** sebelum data tersebut dipakai membangun pohon evolusi atau model Machine Learning.

### Mengapa Ini Penting (Urgensi)?
1. **Pemalsuan Label Pangan Laut (*Seafood Fraud*):** Kakap (*Lutjanidae*), kerapu (*Epinephelidae*), dan tuna (*Scombridae*) adalah komoditas perikanan bernilai ekonomi tinggi Indonesia yang paling sering ditukar secara ilegal saat sudah berbentuk fillet olahan.
2. **Bahaya "Sampah Masuk, Sampah Keluar" di GenBank:** Banyak analisis bioinformatika dan model ML langsung mengambil data dari NCBI GenBank tanpa audit. Padahal catatan publik rentan mengandung kesalahan identifikasi morfologi (*misannotation*)—satu saja spesimen kakap yang salah dilabeli sebagai kerapu bisa **merusak pohon filogenetik, mendistorsi statistik genetika populasi hingga puluhan kali lipat, dan meracuni model AI**.

### Apa Kebaruan / Nilai Tambah (*Novelty*) yang Dibawa?
- **Audit Presisi Asimetris Berbasis Median (*Median-Robust Asymmetric GenBank Audit*):** Tidak sekadar menandai jarak abnormal secara mentah, detektor kami memakai *median* jarak intraspesifik (tahan outlier minoritas) dan aturan asimetris sehingga mampu memisahkan secara tegas antara **(a) kesalahan label manusia (`Exclude_From_Reference`)**, **(b) batas biologi alami berupa introgresi mtDNA (`Require_Nuclear_Marker`)**, dan **(c) kompleks spesies kriptik (`Review_Taxonomy`)**—tanpa menuduh klaster referensi yang bersih!
- **Pemilihan Medoid Bersih untuk Filogenetika & Bukti Kuantitatif *Before vs After*:** Menunjukkan secara terukur dampak penghapusan hanya **3 spesimen salah label (1,3% data)** terhadap *Barcode Gap* (23,1× → **43,3×**), keragaman nukleotida ($\pi$ *E. malabaricus* turun **81×** dari distorsi artifisial), topologi pohon ML, hingga akurasi ML bebas-*alignment*.
- **Klasifikasi 6-mer Bebas-Alignment dengan Penolakan Spesies Asing (*Open-Set Rejection*):** Dilengkapi kalibrasi ambang kosinus agar DNA ikan di luar 29 spesies referensi otomatis ditolak (`UNKNOWN_OR_OUT_OF_REFERENCE`), bukan dipaksa ditebak.

---

## 2. Arsitektur Pipeline & Alur Data (*Config-Driven Bio-HPC*)

Seluruh parameter proyek—daftar 29 takson, kriteria QC, *threads* MAFFT, model evolusi IQ-TREE (`-seed 42`), hingga parameter Repeated CV & Open-Set—terpisah bersih di [`config.yaml`](config.yaml) dan dijalankan dalam urutan DAG bebas kontaminasi melalui [`run_pipeline.py`](run_pipeline.py) atau [`Snakefile`](Snakefile):

```mermaid
flowchart LR
    CFG["config.yaml<br/>(29 spesies, 3 famili, parameter QC)"] --> S1["01_fetch_sequences.py<br/>NCBI Entrez GenBank (.gb)<br/>Prioritas Indonesia & Filter Kualitas"]
    S1 --> S2["02_align.py<br/>MAFFT (--auto) + Trimming<br/>(229 sekuens × 636 bp)"]
    S2 --> S3["03_distance_barcode_gap.py<br/>Matriks Jarak K2P & Barcode Gap Raw"]
    S2 --> S3B["03b_diversity_selection.py<br/>Audit Median GenBank, ORF Tabel 2,<br/>PopGen & Dampak Before vs After"]
    S3 --> S3B
    S2 --> S4["04_phylogeny.py<br/>Medoid Bersih + NJ & IQ-TREE 2<br/>(MFP, 1000 UFBoot, -seed 42) + Monofili"]
    S3 --> S4
    S3B --> S4
    S1 --> S5["05_ml_species_id.py<br/>Vektor 6-mer (4.096 dim)<br/>Repeated 5×3-Fold CV (Mean±SD)<br/>L2-SVM vs RF vs 1-NN + Open-Set"]
    S3B --> S5
    S2 --> S6["06_map.py<br/>Ekstraksi Koordinat & Peta Sebaran"]
```

---

## 3. Penjelasan Konsep, Metodologi, & Rancangan Input–Proses–Output

### 3.1 Mengapa Gen COI & Jarak Kimura 2-Parameter (K2P)?
- **Gen Mitokondria COI:** Berada dalam ratusan–ribuan salinan per sel (mudah diekstraksi dari fillet olahan), tidak memiliki intron pada vertebrata, dan laju mutasinya ideal: lambat di dalam satu spesies namun divergen tinggi antar-spesies.
- **Model Jarak K2P:** Substitusi **transisi** ($A \leftrightarrow G$, $C \leftrightarrow T$) terjadi lebih sering daripada **transversi** (purin $\leftrightarrow$ pirimidin). K2P memisahkan bobot keduanya sekaligus mengoreksi substitusi ganda:
  $$d_{\text{K2P}} = -\frac{1}{2}\ln(1 - 2P - Q) - \frac{1}{4}\ln(1 - 2Q)$$
- **Barcode Gap:** $(\text{Min Interspecific } d_{\text{K2P}}) - (\text{Max Intraspecific } d_{\text{K2P}})$. Nilai $> 0$ menjamin variasi terjauh dalam satu spesies tetap lebih kecil daripada jaraknya ke spesies tetangga terdekat.

### 3.2 Rekonstruksi Pohon Filogenetik: Medoid Bersih & IQ-TREE 2
- **Medoid Bersih per Spesies (`04_species_representatives.csv`):** Sebelum membangun pohon tingkat spesies, spesimen bertanda `Exclude_From_Reference` dikeluarkan dan untuk tiap spesies dipilih **medoid** (sekuens dengan median jarak K2P terkecil ke klaster spesiesnya sendiri, memprioritaskan Indonesia).
- **Maximum-Likelihood (`IQ-TREE 2`):** Memakai **ModelFinder (`MFP`)** berbasis BIC—terpilih **`TVM+F+I+G4`** pada pohon medoid bersih—dengan **1.000 ulangan *Ultrafast Bootstrap* (`UFBoot`)**, `-seed 42`, dan *rooting* pada famili pelagis `Scombridae` sebagai *outgroup*.

### 3.3 Identifikasi Bebas-*Alignment* Berbasis *6-mer* & *Open-Set Rejection*
Setiap sekuens DNA diubah menjadi distribusi frekuensi relatif potongan 6 nukleotida ($4^6 = 4.096$ fitur). Model dibandingkan secara adil lewat **Repeated Stratified 5×3-Fold CV** (`LinearSVC` dibungkus `Normalizer("l2")` dalam `Pipeline`), dilatih ulang hanya pada data bersih ($n=226$) untuk produksi, serta dilengkapi kalibrasi ambang penolakan **Open-Set** (`cosine_thr = 0,85`, `rf_prob_thr = 0,40`) agar DNA di luar 29 spesies referensi ditolak sebagai `UNKNOWN_OR_OUT_OF_REFERENCE`.

---

## 4. Hasil Analisis & Dampak Kuantitatif Audit GenBank

### 4.1 Cakupan Dataset & Sebaran Geografis
Dari 232 sekuens awal, **229 sekuens × 636 bp** lolos alignment dan trimming ketat across **29 spesies** (*Lutjanidae*: 87 sekuens / 11 spesies; *Epinephelidae*: 80 sekuens / 10 spesies; *Scombridae*: 62 sekuens / 8 spesies), dengan **164 dari 229 sekuens (71,6%)** berasal langsung dari perairan **Indonesia**.

![Sebaran Negara](results/figures/06_country_distribution.png)

---

### 4.2 Dampak Audit Presisi Median GenBank (*Before vs After Cleaning*)

Audit berbasis median ([`03b_genbank_audit.csv`](results/tables/03b_genbank_audit.csv)) mengisolasi tepat **3 spesimen salah label/outlier (`Exclude_From_Reference`)** yang semuanya berasal dari batch GenBank Papua Barat (`PQ81...`) berlabel nominal *Epinephelus malabaricus*:
1. **`PQ813541.1`** — jarak K2P **`0,0000`** dengan kakap *Lutjanus argentimaculatus* (salah label lintas-famili!).
2. **`PQ812464.1`** — jarak K2P `0,2283` dari *E. malabaricus*, terdekat ke kakap *Lutjanus vitta* (`0,0697`; outlier lintas-famili).
3. **`PQ813508.1`** — jarak K2P `0,0990` dari seluruh klaster inti *E. malabaricus* (dan `0,0973` dari *E. coioides*; suspek misidentifikasi kongenerik $> 5\%$ K2P).

Tanpa menyentuh klaster referensi yang bersih, mengeluarkan hanya **3 spesimen (1,3% data)** menghasilkan perbaikan dramatis ([`03b_audit_impact_summary.csv`](results/tables/03b_audit_impact_summary.csv)):

| Metrik Evaluasi | Sebelum Audit (*Raw*, $n=229$) | Sesudah Audit (*Clean*, $n=226$) | Makna Biologis & Statistik |
|---|---:|---:|---|
| Rata-rata Jarak Intraspesifik K2P | `0.0086` (0,86%) | **`0.0046` (0,46%)** | Turun hampir separuh; mencerminkan variasi intraspesifik sejati |
| Maksimum Jarak Intraspesifik K2P | `0.2304` (23,04%) | **`0.0607` (6,07%)** | Sisa tertinggi adalah kompleks kriptik alami *E. areolatus* |
| Rasio Pemisahan Inter / Intra K2P | `23.1×` | **`43.3×`** | Daya pisah COI melonjak hampir 2× lipat |
| Spesies dengan Barcode Gap $> 0$ | `25/29` (86,2%) | **`27/29` (93,1%)** | 2 sisanya murni introgresi alami *Thunnus albacares* vs *T. obesus* |
| *Epinephelus malabaricus* $\pi$ | `0.10199` | **`0.00126`** | Distorsi genetika populasi **81×** berhasil dihilangkan |
| *Epinephelus malabaricus* Barcode Gap | `-0.2304` | **`+0.0312`** | Kembali terpisah tegas dari saudara dekatnya *E. coioides* |
| *Lutjanus argentimaculatus* Barcode Gap | `-0.0032` | **`+0.1071`** | Tidak lagi "tertular" spesimen kerapu salah label |

![Barcode Gap](results/figures/03_barcode_gap_plot.png)

---

### 4.3 Verifikasi ORF Mitokondria Vertebrata & Bukti Seleksi Pemurnian
Translasi seluruh 229 sekuens × 212 kodon memakai **Kode Genetik Mitokondria Vertebrata (NCBI Translation Table 2)** pada Reading Frame 1 menghasilkan **`0` stop codon internal**—membuktikan seluruh sekuens adalah gen COI fungsional bebas pseudogen nuklir (*NUMT*):

| Posisi Kodon | Jumlah Situs | Situs Polimorfik | Persen Polimorfik | GC % | Stop Kodon Internal (ORF) | Makna Evolusioner |
|---|---:|---:|---:|---:|---:|---|
| **Posisi 1** | 212 | 54 | 25.5% | 57.9% | 0 | Kendala fungsional sedang |
| **Posisi 2** | 212 | **16** | **7.5%** | 43.8% | 0 | Selalu mengubah asam amino → dijaga ketat seleksi pemurnian |
| **Posisi 3** | 212 | **206** | **97.2%** | 38.9% | 0 | Posisi *wobble* (sinonim) → sumber utama sinyal pembeda spesies |

![Statistik Posisi Kodon dan Sliding Window](results/figures/03b_diversity_codon_stats.png)

---

### 4.4 Filogenetika Maximum-Likelihood (`IQ-TREE 2`) & Studi Ablasi 6-mer ML (Repeated CV)

| Pohon Filogenetik ML (Medoid Bersih per Spesies) | Confusion Matrix Pasca-Audit ($n=226$) |
|---|---|
| ![Species Tree ML](results/figures/04_species_tree_ml.png) | ![Confusion Matrix](results/figures/05_confusion_matrix.png) |

Pada pohon tingkat spesies berbasis **medoid bersih** (`TVM+F+I+G4`, 1.000 UFBoot), *Epinephelus malabaricus* (`JN313043.1`) kini menempati posisi evolusioner sejatinya berpasangan erat dengan *Epinephelus coioides* (**UFBoot 98%**) di dalam klad monofiletik *Epinephelidae* (**UFBoot 93%**).

Sementara pada klasifikasi bebas-*alignment* berbasis vektor **6-mer** (**Repeated Stratified 5×3-Fold CV**, [`05_ml_ablation_audit.csv`](results/tables/05_ml_ablation_audit.csv)):

| Rezim Dataset & Studi Ablasi | Model Klasifikasi (6-mer) | Repeated CV Akurasi (Mean ± SD) | Macro-F1 (Mean ± SD) |
|---|---|---:|---:|
| **1. Raw GenBank ($n=229$, Sebelum Audit)** | **Linear SVM (L2-Norm 6-mer)** | **97.81% ± 1.18%** | **0.9768 ± 0.0119** |
| **1. Raw GenBank ($n=229$, Sebelum Audit)** | Random Forest (6-mer) | 97.03% ± 1.44% | 0.9692 ± 0.0151 |
| **1. Raw GenBank ($n=229$, Sebelum Audit)** | 1-NN Cosine (Baseline mirip BLAST) | 95.37% ± 1.78% | 0.9456 ± 0.0221 |
| **2. Post-Audit Clean ($n=226$, Tanpa 3 Mislabel)** | **Linear SVM (L2-Norm 6-mer)** | **99.11% ± 0.65%** | **0.9910 ± 0.0068** |
| **2. Post-Audit Clean ($n=226$, Tanpa 3 Mislabel)** | Random Forest (6-mer) | 98.67% ± 1.23% | 0.9860 ± 0.0141 |
| **2. Post-Audit Clean ($n=226$, Tanpa 3 Mislabel)** | 1-NN Cosine (Baseline mirip BLAST) | 97.43% ± 1.06% | 0.9685 ± 0.0143 |
| **3. Post-Audit + *Thunnus* Complex Resolved ($n=226$)** | **Linear SVM (L2-Norm 6-mer)** | **100.00% ± 0.00%** | **1.0000 ± 0.0000** |
| **3. Post-Audit + *Thunnus* Complex Resolved ($n=226$)** | **1-NN Cosine (Baseline mirip BLAST)** | **100.00% ± 0.00%** | **1.0000 ± 0.0000** |
| **3. Post-Audit + *Thunnus* Complex Resolved ($n=226$)** | Random Forest (6-mer) | 99.74% ± 0.74% | 0.9970 ± 0.0083 |

> **Pelajaran Teknis Penting:** Membungkus `LinearSVC` dalam normalisasi L2 (`Pipeline(Normalizer("l2"), LinearSVC)`) mengubah perbandingannya secara total—di ruang 6-mer berdimensi tinggi (4.096 fitur), model linear ternormalisasi justru paling konsisten dan mencapai **100,00% ± 0,00%** di seluruh 15 evaluasi fold setelah 3 spesimen salah label dibersihkan dan kompleks introgresi *Thunnus* diresolusi.

---

## 5. Reproduksibilitas & Verifikasi Otomatis

```bash
# 1. Jalankan seluruh pipeline secara berurutan (otomatis melewati tahap yang sudah ada)
python run_pipeline.py

# 2. Jalankan 12 unit test otomatis (K2P, k-mer, Tajima's D, ORF Tabel 2, Audit Median, Medoid, Open-Set)
pytest tests/test_barcoding.py -v

# 3. Buka dashboard interaktif
streamlit run app.py
```

### Keterbatasan Ilmiah
- **Resolusi Penanda Tunggal pada *Thunnus*:** Pemisahan *Thunnus albacares* dan *T. obesus* (dan kedekatan *T. alalunga* $< 2\%$) memerlukan penanda DNA nukleus tambahan (*ITS1* atau panel SNP genomik), bukan COI mitokondria semata.
- **Cakupan Referensi Tertutup:** Model hanya mengenali 29 spesies target; DNA di luar daftar tersebut sengaja ditolak lewat ambang Open-Set (`cosine_thr = 0,85`, `rf_prob_thr = 0,40`) dan perlu ekspansi database referensi (BOLD/GenBank terkurasi) untuk cakupan perikanan nasional penuh.

### Referensi
1. Hebert, P. D. N., et al. (2003). *Biological identifications through DNA barcodes*. **Proceedings of the Royal Society B**, 270(1512), 313–321.
2. Kimura, M. (1980). *A simple method for estimating evolutionary rates of base substitutions through comparative studies of nucleotide sequences*. **Journal of Molecular Evolution**, 16(2), 111–120.
3. Minh, B. Q., et al. (2020). *IQ-TREE 2: New models and efficient methods for phylogenetic inference in the genomic era*. **Molecular Biology and Evolution**, 37(5), 1530–1534.
4. Katoh, K., & Standley, D. M. (2013). *MAFFT multiple sequence alignment software version 7*. **Molecular Biology and Evolution**, 30(4), 772–780.
