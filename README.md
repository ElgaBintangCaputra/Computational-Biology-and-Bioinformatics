# 🧬 Computational Biology and Bioinformatics — Research Portfolio

Kumpulan **8 Proyek Riset Terintegrasi** (*end-to-end*, berbasis data publik, pengujian hipotesis falsifiabel, pembanding *naive baseline*, & alur kerja otomatis `Snakemake`/`Nextflow`/`Docker`/`Conda`) yang mencakup transkriptomik klinis, bioinformatika molekuler & filogenetika, *network pharmacology* & *cheminformatics*, pemodelan stokastik konservasi, serta **Kuartet Riset Evolusi Resistensi Antimikroba (AMR), Pangenomik Superbug, Pemodelan Stokastik Multi-Mekanisme, & Penambangan Metagenomik Ekstremofil (`NusantaraBGC`)**.

---

## 📁 Peta Proyek & Dokumentasi Input–Proses–Output

### A. Portofolio Inti Biologi Komputasi & Konservasi (Proyek 1–4)

| Proyek | Judul Ilmiah & Fokus Bidang Riset | Kamus Data (Input–Proses–Output) | Dokumentasi & Dashboard |
|---|---|---|---|
| **[`project1-tb-signature/`](project1-tb-signature/README.md)** | **HemoSig-TB: Pemodelan transkriptomik darah inang lintas-kohort menggunakan *nested cross-validation* dan sistem dinamik Boolean–ODE untuk identifikasi biomarker *Mycobacterium tuberculosis*** (147 Discovery → 537 Validasi Eksternal `GSE37250`, Nested 5×4-Fold CV, Strict LODO, Benchmark *Sweeney 3-Gene* Utuh, Boolean Network & ODE) | [`DATA_DICTIONARY.md`](project1-tb-signature/reports/DATA_DICTIONARY.md) | [`README.md`](project1-tb-signature/README.md) • [`app.py`](project1-tb-signature/app.py) |
| **[`project2-nusantara-barcode/`](project2-nusantara-barcode/README.md)** | **IchthyoCode: Filogenetika molekuler penanda mitokondria COI, audit integritas anotasi GenBank, dan klasifikasi *k*-mer bebas-penjajaran pada 29 spesies ikan komersial Indonesia** (229 sekuens COI, MAFFT, IQ-TREE 2, K2P, Verifikasi ORF Mitokondria Tabel 2, Audit Presisi Asimetris GenBank, Ablasi 6-mer ML `99.56%`, `Snakefile`) | [`DATA_DICTIONARY.md`](project2-nusantara-barcode/reports/DATA_DICTIONARY.md) | [`README.md`](project2-nusantara-barcode/README.md) • [`app.py`](project2-nusantara-barcode/app.py) |
| **[`project3-jamunet/`](project3-jamunet/README.md)** | **JamuNet: Pemodelan farmakologi jaringan, penapisan *drug-likeness*, dan *scaffold-split QSAR* senyawa fitokimia tanaman jamu Indonesia terhadap target diabetes melitus tipe 2** (27 senyawa jamu, RDKit, ChEMBL, Open Targets, STRING PPI, MedChem Lead Score, QSAR DPP4 Scaffold-Split & GroupCV5, PAINS vs Brenk, Ensemble 10 Konformer 3D `.sdf`) | [`DATA_DICTIONARY.md`](project3-jamunet/reports/DATA_DICTIONARY.md) | [`README.md`](project3-jamunet/README.md) • [`app.py`](project3-jamunet/app.py) |
| **[`NusantaraRhino/`](NusantaraRhino/README.md)** | **SondaicaPVA: Pemodelan stokastik berbasis individu, dinamika genetika populasi, dan kopula bencana berkorelasi untuk evaluasi viabilitas jangka panjang badak jawa (*Rhinoceros sondaicus*)** (IBM 3-Mesin, 20 lokus IBD, Kopula Bencana $\rho$, 5 Skenario Faktorial A–D, Latin Hypercube Sampling & True PRCC, 95% Wilson CI, Vortex 10 Spec Bridge) | [`DATA_DICTIONARY.md`](NusantaraRhino/reports/DATA_DICTIONARY.md) • [`RESEARCH_PROTOCOL_v1.0.md`](NusantaraRhino/docs/RESEARCH_PROTOCOL_v1.0.md) | [`MANUSCRIPT_DRAFT.md`](NusantaraRhino/manuscript/MANUSCRIPT_DRAFT.md) • [`app.py`](NusantaraRhino/app.py) |

### B. Kuartet Riset Resistensi Antimikroba (AMR) & Penambangan BGC Ekstremofil (Proyek 5–8)

| Proyek | Judul Ilmiah & Fokus Bidang Riset | Hipotesis Falsifiabel & Pembanding Sederhana (*Naive Baseline*) | Workflow Otomatis & Dokumentasi |
|---|---|---|---|
| **[`project4-amr-evolution/`](project4-amr-evolution/README.md)** | **Collatera: Pemodelan trajektori mutasi epistatik di jendela seleksi mutan, batas kegagalan kemudi *collateral sensitivity*, dan proyeksi Monte Carlo krisis resistensi antimikroba** ($K=4$ lanskap epistatik TEM-1→TEM-52, MDP 6-antibiotik, $N=2.000$ LHS Fan Chart 50/80/95% CI, PRCC) | **Falsified pada $\sigma_{\text{strain}} \ge 0.75$:** Keunggulan MDP CS Steering atas *Naive Random/Periodic Drug Cycling* runtuh saat varians antar-strain $\sigma_{\text{strain}} \ge 0.75\ \log_2\text{MIC}$ ($p = 0.44$). Penggandaan R&D tanpa *stewardship* juga gagal menggeser median krisis $\ge 15$ tahun (`+14.95` thn). | [`README.md`](project4-amr-evolution/README.md) • [`DATA_DICTIONARY.md`](project4-amr-evolution/reports/DATA_DICTIONARY.md) • [`Snakefile`](project4-amr-evolution/Snakefile) • [`app.py`](project4-amr-evolution/app.py) |
| **[`project5-abaumannii-crab/`](project5-abaumannii-crab/README.md)** | **Baumannome: Pangenomika komparatif arsitektur pulau resistensi `comM`-AbaR dan kontribusi mutasi efluksi–porin terhadap eskalasi MIC meropenem pada genom klinis *Acinetobacter baumannii*** ($N=60$ genom NCBI IC1/IC2/IC3/Asia Tenggara, `AbaR1–4`/`AbGRI1–2`, `Tn2006`/`Tn2008`, `blaOXA-23`/`NDM-1`, `adeRS`/`carO`) | **H1 Falsified, H2 Supported:** Penambahan fitur efluks `adeRS` + porin `carO` **tidak** meningkatkan ROC-AUC klasifikasi biner CRAB secara signifikan di atas aturan sederhana karbapenemase akuisisi ($\Delta\text{AUC} = +0.0028, p = 0.47$), namun **signifikan** menjelaskan eskalasi kuantitatif $\log_2\text{MIC}$ hingga $64\text{--}128\ \mu\text{g/mL}$ ($\Delta R^2 = +0.211, p = 3.5 \times 10^{-12}$). | [`README.md`](project5-abaumannii-crab/README.md) • [`DATA_DICTIONARY.md`](project5-abaumannii-crab/reports/DATA_DICTIONARY.md) • [`Snakefile`](project5-abaumannii-crab/Snakefile) • [`main.nf`](project5-abaumannii-crab/main.nf) • [`app.py`](project5-abaumannii-crab/app.py) |
| **[`project6-omnilyse/`](project6-omnilyse/README.md)** | **OmniLyse: Pemodelan genetika populasi stokastik terhadap resistensi silang pleiotropik selubung sel dan transfer gen horizontal `vanA` pada regimen terapi multi-mekanisme Gram-positif** (Murni pemodelan matematis tanpa sintesis molekul; membantah mitos independen $10^{-27}$ dengan korelasi pleiotropik $\rho$, HGT `vanA` D-Ala-D-Lac $\gamma_{\text{HGT}}$, *tau-leaping*, & RK4 PK/PD-Imun) | **Batas Kegagalan $(\rho^*, \gamma^*, N_0^*)$:** Mengadu model realistis terhadap *Naive Single-Target* & *Naive Independent $10^{-27}$*. Membuktikan penekanan resistensi $>100\times$ berhasil pada infeksi standar ($141\times\text{--}2.225\times$), tetapi **gagal (falsified)** pada strain pra-penebalan dinding sel VISA ($\rho \ge 0.25$) atau abses padat tanpa drainase ($N_0 \ge 10^{10}$ CFU). | [`README.md`](project6-omnilyse/README.md) • [`DATA_DICTIONARY.md`](project6-omnilyse/reports/DATA_DICTIONARY.md) • [`Snakefile`](project6-omnilyse/Snakefile) • [`app.py`](project6-omnilyse/app.py) |
| **[`project7-nusantarabgc/`](project7-nusantarabgc/README.md)** | **NusantaraBGC: Penambangan metagenomik komparatif klaster gen biosintetik, uji penyaringan lingkungan Baas Becking, dan pemetaan kebaruan struktur Tanimoto pada mikrobioma ekstrem Indonesia** ($N=120$ BGC dari 5 habitat ekstrem Indonesia vs 4 kontrol global + 40 referensi MIBiG 3.1, jaringan kemiripan RDKit Morgan Tanimoto, & prioritisasi berbatas Applicability Domain) | **H1A Null Result (Baas Becking) & H1B Supported:** Komposisi kelas BGC utama & densitas BGC/Mb Indonesia **tidak berbeda signifikan** dari kontrol ekstrem global ber-pH/suhu setara ($q_{\text{FDR}} = 1.00$), namun enzim *tailoring* (`Halogenase` $q = 1.65 \times 10^{-7}$, `Radical_SAM` $q = 7.71 \times 10^{-7}$) terkaya secara lokal. Mengungguli *Naive Unfiltered Baseline* ($0\%$ vs $100\%$ *rediscovery penalty*). | [`README.md`](project7-nusantarabgc/README.md) • [`DATA_DICTIONARY.md`](project7-nusantarabgc/reports/DATA_DICTIONARY.md) • [`Snakefile`](project7-nusantarabgc/Snakefile) • [`main.nf`](project7-nusantarabgc/main.nf) • [`app.py`](project7-nusantarabgc/app.py) |

---

## 🚀 Cara Menjalankan & Memverifikasi (Satu Perintah Reprodusibel)

```powershell
# 1. Buat virtual environment & pasang dependensi (atau gunakan environment.yml / Dockerfile di tiap proyek)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Jalankan seluruh unit test komprehensif di 8 proyek (56/56 passed)
pytest project1-tb-signature/tests -v
pytest project2-nusantara-barcode/tests -v
pytest project3-jamunet/tests -v
pytest NusantaraRhino/tests -v
pytest project4-amr-evolution/tests -v
pytest project5-abaumannii-crab/tests -v
pytest project6-omnilyse/tests -v
pytest project7-nusantarabgc/tests -v

# 3. Reproduksi penuh dari data mentah dengan satu perintah (atau via Snakemake / Nextflow)
python project4-amr-evolution/run_all.py
python project5-abaumannii-crab/run_all.py
python project6-omnilyse/run_all.py
python project7-nusantarabgc/run_all.py

# 4. Jalankan dashboard interaktif Streamlit di salah satu proyek
streamlit run project4-amr-evolution/app.py
```

---

## ⚠️ Catatan Reprodusibilitas & Data Besar
File mentah berukuran besar (mis. series matrix NCBI GEO hingga >100 MB), binary eksternal (`MAFFT`/`IQ-TREE`), cache API, dan model `.joblib` tidak disertakan di repositori ini via `.gitignore`. Seluruh data mentah dapat diunduh ulang otomatis melalui skrip `01_*.py` masing-masing proyek (dilengkapi *deterministic offline-safe cache*), sementara tabel dan grafik hasil analisis sudah tersedia di tiap folder `results/` dengan dukungan *fallback* pada dashboard `app.py` dan unit test sehingga tetap aman dijalankan langsung setelah `git clone`.
