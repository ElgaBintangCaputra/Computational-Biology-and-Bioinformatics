# 🧬 Computational Biology and Bioinformatics — Research Portfolio

Kumpulan **2 Proyek Riset Inti Bioinformatika & Biologi Komputasi** (*end-to-end*, berbasis data publik, pengujian hipotesis falsifiabel, pembanding *naive baseline*, & kode Python reprodusibel) yang berfokus pada **bioinformatika molekuler & filogenetika** serta **pemodelan evolusi resistensi antimikroba (AMR)**.

---

## 📁 Peta Proyek, Linimasa Riset (2026) & Dokumentasi Input–Proses–Output

| Proyek | Periode Pembuatan (2026) | Judul Ilmiah & Fokus Bidang Riset | Kamus Data (Input–Proses–Output) | Dokumentasi & Dashboard |
|---|---:|---|---|---|
| **[`project2-nusantara-barcode/`](project2-nusantara-barcode/README.md)** | **Januari – Maret 2026** | **IchthyoCode: Filogenetika molekuler penanda mitokondria COI, audit integritas anotasi GenBank, dan klasifikasi *k*-mer bebas-penjajaran pada 29 spesies ikan komersial Indonesia** (229→226 sekuens COI bersih, MAFFT, IQ-TREE 2 `TVM+F+I+G4` Medoid Bersih, K2P `43.3×`, Verifikasi ORF Mitokondria Tabel 2, Audit Median Asimetris GenBank, Repeated CV 6-mer L2-SVM `99.11% → 100.00%` + Open-Set Rejection, `Snakefile`, 12/12 `pytest`) | [`DATA_DICTIONARY.md`](project2-nusantara-barcode/reports/DATA_DICTIONARY.md) | [`README.md`](project2-nusantara-barcode/README.md) • [`app.py`](project2-nusantara-barcode/app.py) |
| **[`project4-amr-evolution/`](project4-amr-evolution/README.md)** | **Mei – Juni 2026** | **Collatera: Pemodelan trajektori mutasi epistatik di jendela seleksi mutan, batas kegagalan kemudi *collateral sensitivity*, dan proyeksi Monte Carlo krisis resistensi antimikroba** ($K=4$ lanskap epistatik TEM-1→TEM-52, MDP 6-antibiotik vs *Naive Random/Periodic Cycling* pada $\sigma_{\text{strain}} \in [0, 2]$, $N=2.000$ LHS Fan Chart 50/80/95% CI, PRCC) | [`DATA_DICTIONARY.md`](project4-amr-evolution/reports/DATA_DICTIONARY.md) | [`README.md`](project4-amr-evolution/README.md) • [`Snakefile`](project4-amr-evolution/Snakefile) • [`app.py`](project4-amr-evolution/app.py) |
