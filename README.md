# 🧬 Computational Biology and Bioinformatics — Research Portfolio

Kumpulan **2 Proyek Riset Inti Bioinformatika & Biologi Komputasi** (*end-to-end*, 100% berbasis data publik nyata dari NCBI, pengujian hipotesis falsifiabel, audit kualitas data, dan kode Python reprodusibel dengan pengujian otomatis `pytest`) yang berfokus pada **filogenetika molekuler & DNA barcoding** serta **audit genomik-klinis resistensi antimikroba (AMR) pada *Escherichia coli***.

---

## 📁 Peta Proyek, Linimasa Riset (2026) & Dokumentasi Input–Proses–Output

| Proyek | Periode (2026) | Judul Ilmiah & Fokus Bidang Riset | Kamus Data (Input–Proses–Output) | Dokumentasi & Verifikasi |
|---|---:|---|---|---|
| **[`project2-nusantara-barcode/`](project2-nusantara-barcode/README.md)** | **Jan – Mar 2026** | **IchthyoCode:** Filogenetika molekuler penanda mitokondria COI, audit integritas anotasi GenBank, dan klasifikasi *k*-mer bebas-penjajaran pada 29 spesies ikan komersial Indonesia (229→226 sekuens COI bersih, MAFFT, IQ-TREE 2 `TVM+F+I+G4` Medoid Bersih, K2P `43.3×`, Verifikasi ORF Mitokondria Tabel 2, Audit Median Asimetris GenBank, Repeated CV 6-mer L2-SVM `99.11% → 100.00%` + Open-Set Rejection, `Snakefile`) | [`DATA_DICTIONARY.md`](project2-nusantara-barcode/reports/DATA_DICTIONARY.md) | [`README.md`](project2-nusantara-barcode/README.md) • [`app.py`](project2-nusantara-barcode/app.py) • `12/12 pytest` |
| **[`project4-ecoli-amr-audit/`](project4-ecoli-amr-audit/README.md)** | **Nov – Des 2026** | **ColiAudit:** Audit kualitas data AST, jalan pintas *co-carriage* plasmid MDR, dan generalisasi lintas-domain (Klinis vs Lingkungan/Pangan) pada prediksi resistensi antimikroba *Escherichia coli* (10.992→8.627 isolat *E. coli* `taxid=562` nyata dari NCBI `PDG000000004.6556`, 6 antibiotik prioritas, Fisher's Exact + BH-FDR, 71–94% sinyal *bystander*, audit kebocoran Random vs SNP-Cluster vs BioProject vs Country vs One-Health VME/ME, ablasi fitur mekanistik) | [`DATA_DICTIONARY.md`](project4-ecoli-amr-audit/reports/DATA_DICTIONARY.md) | [`README.md`](project4-ecoli-amr-audit/README.md) • [`run_all.py`](project4-ecoli-amr-audit/run_all.py) • `14/14 pytest` |
