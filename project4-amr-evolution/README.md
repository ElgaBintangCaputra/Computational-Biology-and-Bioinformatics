# 🧬 Collatera: Pemodelan trajektori mutasi epistatik di jendela seleksi mutan, batas kegagalan kemudi *collateral sensitivity*, dan proyeksi Monte Carlo krisis resistensi antimikroba

> **Bidang Riset:** Evolutionary Pharmacology & Population Genetics • Epistatic Fitness Landscapes & Mutant Selection Window (MSW) • Markov Decision Process (MDP) Evolutionary Steering • Nonlinear Coupled Dynamical Systems & Monte Carlo Uncertainty Quantification (`LHS` & `PRCC`) • Automated Bio-HPC Workflows (`Snakemake`)  
> **Cakupan Sistem Biologi:** Lanskap Epistasis $K=4$ Lokus ($\beta$-Laktamase **TEM-1 $\rightarrow$ TEM-52 ESBL**, $2^4=16$ Genotipe) • Panel Sensitivitas Kolateral 6 Antibiotik Klinis (`CIP`, `GEN`, `CAZ`, `MEM`, `TET`, `COL`) • Deret Waktu Historis Antibiotik & MDR Global **1980–2025** & Proyeksi Probabilistik **2025–2060** ($N = 2.000$ Trajektori LHS)

---

## 1. Latar Belakang & Urgensi Riset

Resistensi Antimikroba (*Antimicrobial Resistance* / **AMR**) bukan sekadar persoalan klinis statis, melainkan **proses evolusi darwiniyah multiskala** yang berlangsung di dalam tubuh pasien hingga ekosistem kesehatan global. Banyak pemodelan AMR konvensional jatuh ke dalam tiga kelemahan metodologis fatal:
1. **Mengabaikan Epistasis & *Mutant Selection Window* (MSW):** Menganggap mutasi resistensi bersifat aditif murni, padahal evolusi enzim seperti $\beta$-laktamase **TEM-1 $\rightarrow$ TEM-52** dikendalikan oleh **Sign Epistasis** (mutasi penstabil termodinamika global **M182T** menyelamatkan cacat pelipatan protein dari mutasi situs aktif **G238S**) yang dipercepat secara drastis ketika dosis obat jatuh di dalam rentang **MSW ($\text{MIC}_{\text{WT}} \le c < \text{MPC}$)**.
2. **Klaim Naif Kemudi Evolusi (*Collateral Sensitivity Steering*) Tanpa Uji Ketahanan Galur Klinis:** Banyak literatur mengklaim siklus rotasi obat berbasis *Collateral Sensitivity* (CS) mampu menekan resistensi selamanya, tetapi hanya mengujinya pada matriks galur laboratorium tunggal tanpa menguji **kapan strategi tersebut runtuh (*breakdown regime*)** akibat heterogenitas genetik antar-isolat klinis ($\sigma_{\text{strain}}$).
3. **Prediksi "Tahun Kiamat Antibiotik" Tunggal yang Deterministik:** Meramalkan krisis AMR global dengan satu angka tahun tunggal atau regresi log-linier sederhana tanpa memperhitungkan umpan balik erosi bilinier antara beban resistensi $R(t)$ dan penyusutan arsenal antibiotik $A(t)$ beserta distribusi ketidakpastian parameter.

### Pertanyaan Riset & Hipotesis yang Dapat Difalsifikasi (*Falsifiable Hypotheses*)
1. **($H_1$ — Lanskap Epistasis & MSW):** Bagaimana interaksi *sign epistasis* pada lanskap $K=4$ lokus ($2^4=16$ genotipe) dan konsentrasi di dalam **Mutant Selection Window ($0{,}125 \le c < 4{,}0\text{ }\mu\text{g/mL}$)** mempercepat waktu fiksasi populasi Wright-Fisher ($N_e = 10^7$), dan bagaimana **Transfer Gen Horizontal (HGT, $\gamma_{\text{HGT}} = 5 \times 10^{-7}$)** meruntuhkan perlindungan dosis **Supra-MPC ($c \ge 4{,}0\text{ }\mu\text{g/mL}$)**?
2. **($H_2$ — Falsifikasi Keunggulan Universal Kemudi MDP *Collateral Sensitivity*):** Apakah pengendali *Markov Decision Process* (MDP) berbasis matriks *Collateral Sensitivity* mampu menekan resistensi multi-obat (MDR) di bawah **Naive Baselines** (*Naive Random Drug Cycling*, *Fixed Periodic Cycling*, dan *Static Monotherapy*) pada seluruh tingkat variasi antar-galur klinis $\sigma_{\text{strain}} \in [0{,}0 \dots 2{,}0]$, ataukah terdapat ambang kritis **$\sigma^*_{\text{strain}}$** di mana kemudi CS runtuh secara statistik ($p \ge 0{,}05$)?
3. **($H_3$ — Falsifikasi Kebijakan "Penggandaan R&D Saja Cukup"):** Apakah menggandakan laju penemuan antibiotik baru sebesar $2\times$ lipat (`RD_Doubling_Only`) **tanpa** pengendalian seleksi/transmisi (*Antibiotic Stewardship*) mampu menggeser median jendela krisis cakupan terapi ($C(t) < C_{\text{crit}} = 0{,}35$) minimal **$\ge 15$ tahun**?
4. **($H_4$ — Benchmark *Out-of-Sample Holdout* 2010–2025):** Seberapa besar penurunan galat prediksi (*RMSE* & *MAE*) yang dicapai oleh model mekanistik **Coupled Dynamical ODE** ($dA/dt, dR/dt$) dibandingkan **Naive Log-Linear Extrapolation Baseline** pada data *holdout* 2010–2025?

---

## 2. Arsitektur Pipeline & Alur Data (*Config-Driven Bio-HPC*)

Seluruh parameter biologis, matriks interaksi 6 antibiotik, batas konsentrasi MSW, hingga distribusi prior *Latin Hypercube Sampling* ($N=2.000$) dipisahkan secara modular di [`config.yaml`](config.yaml) dan dieksekusi secara deterministik (`random_seed: 42`) melalui [`run_all.py`](run_all.py) maupun [`Snakefile`](Snakefile):

```mermaid
flowchart LR
    CFG["config.yaml<br/>(Seed=42, K=4 Epistasis,<br/>6-Drug CS Matrix, LHS N=2000)"] --> S1["01_epistatic_landscape_msw.py<br/>Lanskap 16 Genotipe TEM-1→TEM-52<br/>Simulasi Stokastik Wright-Fisher ± HGT"]
    CFG --> S2["02_collateral_sensitivity_steering.py<br/>MDP CS Steering vs 3 Naive Baselines<br/>Uji Falsifikasi σ_strain ∈ [0.0, 2.0]"]
    CFG --> S3["03_global_crisis_monte_carlo.py<br/>Kurasi Historis 1980–2025 & Holdout Benchmark<br/>Coupled ODE + LHS (N=2000, 2025–2060)"]
    S1 --> S4["04_prcc_sensitivity_summary.py<br/>Sensitivitas Global PRCC (1000 Bootstrap)<br/>Permukaan Respons Kebijakan & Audit Hipotesis"]
    S2 --> S4
    S3 --> S4
```

---

## 3. Metodologi Matematika, Formulasi Model, & Rancangan Input–Proses–Output

### 3.1 Lanskap Kebugaran Farmakodinamik Hill & Matriks Transisi Wright-Fisher + HGT
Untuk setiap genotipe biner $g \in \{0,1\}^4$ ($16$ genotipe dari `0000` *wild-type* hingga `1111` mutan kuadrupel ESBL), kebugaran replikasi bersih pada konsentrasi antibiotik $c$ dimodelkan dengan persamaan inhibisi farmakodinamik Hill:
$$w(g, c) = \frac{w_0(g)}{1 + \left(\frac{c}{\text{MIC}(g)}\right)^\kappa}$$
di mana $w_0(g) = 1 - s_0(g)$ adalah kebugaran bebas-obat dan $\kappa = 1{,}85$ adalah koefisien kecuraman Hill. Pada setiap generasi populasi berkapasitas efektif $N_e = 10^7$, frekuensi genotipe $p_t \in \Delta^{15}$ diperbarui melalui seleksi proporsional diikuti matriks transisi stokastik-baris $M$ ($\sum_j M_{ij} = 1$) yang menggabungkan mutasi titik ($\mu = 10^{-8}$ per situs untuk jarak Hamming $d_H(i,j)=1$) dan influks plasmid HGT ($\gamma_{\text{HGT}} = 5 \times 10^{-7}$ menuju kaset resisten penuh `1111`), lalu diambil sampelnya melalui distribusi multinomial Wright-Fisher.

### 3.2 Kemudi *Markov Decision Process* (MDP) *Collateral Sensitivity* & Model Perturbasi Galur Klinis
Pengendali MDP memilih antibiotik $a_t \in \{\text{CIP}, \text{GEN}, \text{CAZ}, \text{MEM}, \text{TET}, \text{COL}\}$ pada setiap siklus klinis dengan meminimalkan fungsi nilai Bellman 2-langkah berbasis matriks sensitivitas kolateral referensi laboratorium $M_{\text{ref}} \in \mathbb{R}^{6 \times 6}$. Namun, isolat klinis pasien ke-$k$ memiliki matriks respons sejati yang terperturbasi oleh variasi genetik antar-galur $\sigma_{\text{strain}}$:
$$M_{\text{true}}^{(k)}[i, j] = M_{\text{ref}}[i, j] + \mathcal{N}\left(0{,}22\,\sigma_{\text{strain}},\, \sigma_{\text{strain}}^2\right) \quad (i \neq j)$$
Ketika $\sigma_{\text{strain}}$ melampaui ambang kritis $\sigma^*_{\text{strain}}$, pasangan obat yang diprediksi bersifat *collateral sensitivity* ($M_{\text{ref}}[i,j] < 0$) berbalik tanda menjadi **resistensi silang** ($M_{\text{true}}^{(k)}[i,j] > 0$).

### 3.3 Sistem ODE Terkopel Krisis AMR Global & *Latin Hypercube Sampling* ($N=2.000$)
Interaksi makroskopik antara **Arsenal Antibiotik Efektif $A(t)$** dan **Indeks Beban Resistensi Multi-Obat Global $R(t)$** dimodelkan sebagai sistem dinamik non-linier terkopel:
$$\frac{dA}{dt} = m_{\text{RD}}\,\alpha_{\text{disc}} - m_{\text{eros}}\,\delta_{\text{erosion}}\,A(t)R(t) - \mu_{\text{obs}}\,A(t)$$
$$\frac{dR}{dt} = m_{\text{sel}}\,\beta_{\text{sel}}\,R(t)\left(1 - \frac{R(t)}{K_R}\right)\left(1 + 0{,}85\,\frac{R(t)}{A(t)+1}\right) - \gamma_{\text{contain}}\,R(t)\frac{A(t)}{A(t)+8}$$
$$C(t) = \frac{A(t)}{A(t) + \eta_{\text{coupling}}\,R(t)}$$
di mana $C(t) \in (0, 1)$ adalah **Indeks Cakupan Terapeutik Efektif** dengan ambang krisis klinis **$C_{\text{crit}} = 0{,}35$**.

### 3.4 Dokumentasi Lengkap Input → Proses → Output

| Tahap | Modul | Input | Proses Utama | Output (`results/` & `data/`) |
|---|---|---|---|---|
| **1** | `src/01_epistatic_landscape_msw.py` | `config.yaml` (`msw_landscape`) | Konstruksi 16 genotipe ($K=4$ lokus TEM-1 $\rightarrow$ TEM-52); evaluasi kurva Hill & simulasi stokastik Wright-Fisher ($N_e=10^7$, 40 replikasi $\times$ 12 konsentrasi $\times$ $\pm$HGT) | `01_fitness_landscape_genotypes.csv`, `01_msw_fixation_trajectories.csv`, `01_msw_mutational_trajectories.png` |
| **2** | `src/02_collateral_sensitivity_steering.py` | `config.yaml` (`collateral_sensitivity`) | Simulasi 36 siklus klinis $\times$ 80 galur pasien per $\sigma_{\text{strain}} \in [0{,}0 \dots 2{,}0]$ membandingkan MDP CS Steering vs 3 *Naive Baselines*; uji Mann-Whitney U & deteksi ambang runtuh $\sigma^*_{\text{strain}}$ | `02_cs_matrix_baseline.csv`, `02_steering_vs_naive_baselines.csv`, `02_hypothesis_falsification_test.csv`, `02_steering_breakdown_sigma.png` |
| **3** | `src/03_global_crisis_monte_carlo.py` | `config.yaml` (`global_crisis_lhs`) | Kurasi data historis 1980–2025; *out-of-sample holdout benchmark* (2010–2025) Coupled ODE vs Naive Log-Linear; $N=2.000$ simulasi LHS (2025–2060) *fan charts* 50%/80%/95% CI & uji falsifikasi R&D $2\times$ | `historical_amr_pipeline_1980_2025.csv`, `03_monte_carlo_fan_chart.csv`, `03_crisis_window_credible_intervals.csv`, `03_ode_vs_naive_loglinear_benchmark.csv`, `03_global_crisis_fanchart_lhs.png` |
| **4** | `src/04_prcc_sensitivity_summary.py` | Sampel LHS $N=2.000$ & tabel Modul 01–03 | Perhitungan *Partial Rank Correlation Coefficients* (PRCC) + 1.000 *bootstrap* 95% CI; pemetaan kontur kebijakan 2D ($\alpha_{\text{disc}} \times \beta_{\text{sel}}$); sintesis audit 4 hipotesis utama | `04_prcc_sensitivity.csv`, `04_executive_summary_hypotheses.csv`, `04_prcc_tornado_plot.png` |

---

## 4. Hasil Analisis, Uji Falsifikasi Hipotesis, & Interpretasi Mendalam Setiap Visualisasi

### 4.1 Lanskap Epistasis $K=4$ Lokus, *Sign Epistasis* M182T+G238S, & Dinamika *Mutant Selection Window* (MSW)
Pada lanskap 16 genotipe ([`01_fitness_landscape_genotypes.csv`](results/tables/01_fitness_landscape_genotypes.csv)), mutasi situs aktif **G238S** (`0010`) meningkatkan MIC dari $0{,}125$ menjadi $0{,}90\text{ }\mu\text{g/mL}$, tetapi menderita penalti stabilitas protein yang berat ($w_0 = 0{,}875$, biaya kebugaran $s_0 = 12{,}5\%$). Sebaliknya, mutasi penstabil global **M182T** (`1000`, $\text{MIC} = 0{,}18\text{ }\mu\text{g/mL}$) memperbaiki pelipatan G238S ketika bergabung pada genotipe ganda **`1010` (M182T+G238S)**, memulihkan kebugaran bebas-obat menjadi **$w_0 = 0{,}958$** sekaligus menghasilkan lonjakan epistasis positif **$\Delta \varepsilon = +0{,}7634\text{ }\log_2\text{ MIC}$** di atas ekspektasi aditif (dan mencapai **$\Delta \varepsilon = +1{,}3500\text{ }\log_2\text{ MIC}$** pada mutan kuadrupel `1111` dengan $\text{MIC} = 18{,}5\text{ }\mu\text{g/mL}$).

| Rezim Konsentrasi | Konsentrasi $c$ ($\mu\text{g/mL}$) | Mode: Mutasi Titik Saja (Prob. Fiksasi) | Median Generasi Fiksasi (Mutasi Titik) | Mode: Mutasi + HGT Plasmid (Prob. Fiksasi) | Median Generasi Fiksasi (Mutasi + HGT) | Genotipe Dominan Akhir |
|---|---:|---:|---:|---:|---:|---|
| **Sub-MIC** | `0.015` | **0.000** | `1200.0` (Tidak fiksasi) | **0.000** | `1200.0` (Tidak fiksasi) | `0000` (*Wild-Type* menang) |
| **Mid-MSW** | `0.500` | **1.000** | **`353.0`** (IQR: 208–427) | **1.000** | **`7.0`** (IQR: 7–8) | `1110` / `1111` (Fiksasi cepat) |
| **Mid-MSW** | `1.000` | **1.000** | **`164.0`** (IQR: 143–211) | **1.000** | **`9.0`** (IQR: 6–14) | `1110` / `1111` (Puncak seleksi MSW) |
| **Supra-MPC** | `4.000` | **0.075** | `1200.0` (Terhambat) | **1.000** | **`327.0`** (IQR: 136–670) | `0000` (Tanpa HGT) vs `1111` (+HGT) |
| **Supra-MPC** | `8.000` | **0.025** | `1200.0` (Terhambat) | **0.250** | `1200.0` (10× lipat tanpa HGT) | `0000` (Supra-MPC menekan mutasi titik) |

![MSW Mutational Trajectories](results/figures/01_msw_mutational_trajectories.png)

> **Interpretasi Gambar 1 (`01_msw_mutational_trajectories.png`):**
> - **Panel A (Kurva Farmakodinamik Hill & Batas MSW):** Zona kuning membatasi **Mutant Selection Window ($0{,}125\text{–}4{,}0\text{ }\mu\text{g/mL}$)**. Di zona Sub-MIC ($<0{,}125\text{ }\mu\text{g/mL}$), kurva biru *wild-type* `0000` berada paling atas. Begitu konsentrasi memasuki MSW, `0000` kolaps, sementara mutan langkah-1 (`0100` E104K) dan mutan penyelamatan epistasis langkah-2 (`1010` M182T+G238S, kurva hijau) mengambil alih keunggulan selektif.
> - **Panel B (Hiperkubus Epistasis $K=4$):** Jalur merah tebal menyoroti koridor evolusi paling aksesibel (`0000` $\rightarrow$ `0100` $\rightarrow$ `1100`/`0110` $\rightarrow$ `1110` $\rightarrow$ `1111`) yang menghindari lembah kebugaran (*fitness valley*) mutan tunggal tak-stabil.
> - **Panel C (Waktu Fiksasi vs Konsentrasi & Pembajakan HGT):** Tanpa HGT (kurva biru), dosis **Supra-MPC ($\ge 4{,}0\text{ }\mu\text{g/mL}$)** berhasil mencegah fiksasi mutasi titik (probabilitas fiksasi turun ke $7{,}5\%$ pada $4{,}0\text{ }\mu\text{g/mL}$ dan $0\%$ pada $16{,}0\text{ }\mu\text{g/mL}$). Namun ketika **influks plasmid HGT ($\gamma_{\text{HGT}} = 5 \times 10^{-7}$, kurva merah putus-putus)** aktif, perlindungan Supra-MPC pada $4{,}0\text{ }\mu\text{g/mL}$ ditembus $100\%$ dalam median `327` generasi!
> - **Panel D (Estafet Klon Bertahap di Dalam MSW):** Memperlihatkan suksesi klonal klasik (*clonal relay*) pada $c = 1{,}0\text{ }\mu\text{g/mL}$: *wild-type* `0000` digantikan secara berurutan oleh gelombang transien mutan 1-langkah dan 2-langkah sebelum dikuasai oleh triad TEM-52 (`1110`) dan ESBL penuh (`1111`).

---

### 4.2 Kemudi Evolusi *Collateral Sensitivity* (MDP) vs *Naive Baselines* & Kejujuran Ilmiah tentang Rezim Keruntuhan ($\sigma^*_{\text{strain}}$)

Kami menguji **Hipotesis Falsifikasi $H_2$** pada 80 galur klinis independen untuk setiap tingkat heterogenitas matriks sensitivitas kolateral $\sigma_{\text{strain}} \in [0{,}00,\, 0{,}25,\, 0{,}50,\, 0{,}75,\, 1{,}00,\, 1{,}50,\, 2{,}00]$ selama 36 siklus terapi ([`02_hypothesis_falsification_test.csv`](results/tables/02_hypothesis_falsification_test.csv)):

| Heterogenitas Galur $\sigma_{\text{strain}}$ ($\log_2$ MIC) | Peluang Pembalikan Tanda CS (*Sign-Flip*) | MDP CS Steering (Mean MDR $\log_2$ MIC) | Naive Random Cycling (Mean MDR) | Naive Periodic Cycling (Mean MDR) | Static Monotherapy (Mean MDR) | Ukuran Efek *Cohen's d* (vs Random) | Nilai-$p$ Mann-Whitney U (vs Random / Periodic) | Status Hipotesis Keunggulan MDP CS |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`0.00`** | 0.0% | **2.7058** | 3.7492 | 3.7522 | 4.1434 | **+3.66** | $1{,}61 \times 10^{-27}$ / $4{,}69 \times 10^{-28}$ | **SUPPORTED** (Menang telak atas semua baseline) |
| **`0.25`** | 5.1% | **3.5348** | 4.2083 | 4.2876 | 4.0240 | **+1.04** | $7{,}00 \times 10^{-9}$ / $8{,}02 \times 10^{-12}$ | **SUPPORTED** (Penekanan MDR sangat signifikan) |
| **`0.50`** | 20.9% | **3.9922** | 4.4574 | 4.4260 | 4.7180 | **+0.41** | $0{,}0083$ / $0{,}0174$ | **SUPPORTED** (Batas atas signifikansi klinis) |
| **`0.75` ($\sigma^*_{\text{strain}}$)** | **32.9%** | **4.5945** | 4.6688 | 4.6422 | 4.5088 | **+0.06** | **$0{,}4397$ / $0{,}5034$ ($p \ge 0{,}05$)** | **FALSIFIED (Titik Runtuh $\sigma^*_{\text{strain}} = 0{,}75$!)** |
| **`1.00`** | **36.0%** | **4.2172** | 4.3490 | 4.3146 | 4.5217 | +0.09 | $0{,}3658$ / $0{,}4063$ ($p \ge 0{,}05$) | **FALSIFIED** (Tidak berbeda dari rotasi acak) |
| **`1.50`** | **44.6%** | **4.6222** | 4.7601 | 4.7180 | 4.7164 | +0.09 | $0{,}3813$ / $0{,}4586$ ($p \ge 0{,}05$) | **FALSIFIED** (Kehilangan daya kemudi kolateral) |
| **`2.00`** | **47.3%** | **4.3430** | 4.3934 | **4.2520** | 4.3516 | +0.03 | $0{,}5075$ / $0{,}7010$ ($p \ge 0{,}05$) | **FALSIFIED** (Lebih buruk $-0{,}09$ dari Periodic!) |

![Collateral Sensitivity Breakdown](results/figures/02_steering_breakdown_sigma.png)

> **Interpretasi Gambar 2 (`02_steering_breakdown_sigma.png`) — Mengapa Kemudi CS Runtuh pada $\sigma^*_{\text{strain}} = 0{,}75$?**
> - **Panel A (Matriks Referensi CS 6-Antibiotik):** Sel biru menunjukkan pasangan *collateral sensitivity* timbal-balik yang kuat pada galur referensi (mis. adaptasi terhadap aminoglikosida `GEN` menurunkan MIC `CIP` sebesar $-0{,}90\text{ }\log_2$ dan `TET` sebesar $-0{,}75\text{ }\log_2$ akibat penurunan potensial membran $\Delta \Psi$).
> - **Panel B (Trajektori Waktu Siklus Klinis):** Pada heterogenitas rendah ($\sigma_{\text{strain}} = 0{,}25$, kurva hijau solid), pengendali MDP mengunci populasi dalam siklus resiprokal yang menahan MDR di $3{,}53\text{ }\log_2\text{ MIC}$. Namun pada $\sigma_{\text{strain}} = 1{,}50$ (kurva merah solid), trajektori MDP melonjak ke $4{,}62\text{ }\log_2\text{ MIC}$—berimpit dengan *Naive Random Cycling*.
> - **Panel C & D (Kurva Falsifikasi & Mekanisme *Sign-Flip*):** Begitu $\sigma_{\text{strain}}$ menyentuh ambang kritis **$\sigma^*_{\text{strain}} = 0{,}75\text{ }\log_2\text{ MIC}$** (zona merah muda), peluang bahwa interaksi kolateral negatif pada matriks referensi telah berbalik tanda menjadi **resistensi silang positif** pada isolat pasien mencapai **32,9%** (kurva oranye Panel D). Akibatnya, kurva signifikansi $-\log_{10}(p)$ (Panel D) jatuh menembus garis ambang $\alpha = 0{,}05$! Temuan ini memberikan peringatan klinis penting: **rotasi antibiotik berbasis CS tidak boleh diterapkan secara buta menggunakan tabel referensi tunggal apabila simpangan latar belakang genetik galur lokal rumah sakit $\sigma_{\text{strain}} \ge 0{,}75\text{ }\log_2\text{ MIC}$.**

---

### 4.3 Sistem Dinamik Krisis AMR Global: Benchmark *Holdout* (2010–2025) & Simulasi *Latin Hypercube Sampling* ($N=2.000$)

#### A. Benchmark *Out-of-Sample Holdout* (Data Latih 1980–2009 $\rightarrow$ Uji *Holdout* 2010–2025)
Sebelum memproyeksikan masa depan (2025–2060), kami menguji validitas model **Coupled Dynamical ODE** melawan **Naive Log-Linear Extrapolation Baseline** ($\ln C(t) = \beta_0 + \beta_1 t$) yang sama-sama dikalibrasi hanya pada periode **1980–2009** dan diuji secara *out-of-sample* pada periode **2010–2025** ([`03_ode_vs_naive_loglinear_benchmark.csv`](results/tables/03_ode_vs_naive_loglinear_benchmark.csv)):

| Model Prediksi (Latih: 1980–2009) | Holdout RMSE (2010–2025) | Holdout MAE (2010–2025) | Holdout MAPE (%) | Prediksi $C(2025)$ vs Observasi (`0.5060`) | Keunggulan Relatif |
|---|---:|---:|---:|---:|---|
| **Coupled Dynamical ODE ($dA/dt, dR/dt$)** | **`0.00165`** | **`0.00131`** | **`0.219%`** | **`0.5046`** (Galat: `0.0014`) | **73,8× lebih akurat (RMSE)** |
| **Naive Log-Linear Extrapolation Baseline** | `0.12185` | `0.11127` | `18.887%` | `0.6929` (Bias optimis: `+0.1869`) | Gagal menangkap percepatan erosi pasca-2005 |

#### B. Distribusi Interval Kredibel (50%, 80%, 95% CI) Jendela Krisis ($C(t) < 0{,}35$) & Falsifikasi Hipotesis "R&D Saja Cukup" ($H_3$)
Dari $N=2.000$ trajektori *Latin Hypercube Sampling* ([`03_crisis_window_credible_intervals.csv`](results/tables/03_crisis_window_credible_intervals.csv)), berikut adalah distribusi probabilistik tahun ketika cakupan terapeutik efektif jatuh di bawah ambang kritis klinis $C_{\text{crit}} = 0{,}35$:

| Skenario Kebijakan Global (2025–2060) | Median Tahun Lintas Krisis ($C < 0{,}35$) | 50% Credible Interval (IQR) | 80% Credible Interval | 95% Credible Interval | Prob. Krisis $\le 2040$ | Prob. Krisis $\le 2050$ | Prob. Krisis $\le 2060$ | Median Tunda vs BAU (Tahun) | Uji Hipotesis Tunda $\ge 15$ Tahun ($H_3$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1. Baseline Business-as-Usual (BAU)** | **`2036.53`** | `2034.89–2038.35` | `2033.57–2040.95` | `2032.52–2044.10` | **85.70%** | **99.85%** | **100.0%** | `+0.00` | Baseline Referensi |
| **2. R&D Doubling Only ($2\times$ Discovery, Tanpa Stewardship)** | **`2051.58`** | `2044.50–2064.24` | `2040.32–2090+` | `2037.44–2090+` | 8.80% | 45.60% | **68.75%** | **`+14.95`** | **FALSIFIED ($< 15$ thn; 68,8% tetap krisis $\le 2060$!)** |
| **3. Global Stewardship Only ($-38\%$ Seleksi $\beta_{\text{sel}}$, $1\times$ R&D)** | **`2047.75`** | `2043.53–2053.46` | `2040.35–2062.27` | `2038.12–2076.09` | 8.90% | 61.75% | 87.40% | `+11.10` | FALSIFIED ($< 15$ thn jika tanpa R&D baru) |
| **4. Combined Stewardship + $2\times$ R&D Pull-Incentive** | **`>2090.0`** | `>2090` | `2070.41–2090+` | `2057.66–2090+` | **0.00%** | **0.50%** | **3.80%** | **`+52.27`** | **PASSES (Menekan risiko krisis 2060 ke 3,8%!)** |

![Global Crisis Fan Chart LHS](results/figures/03_global_crisis_fanchart_lhs.png)

> **Interpretasi Gambar 3 (`03_global_crisis_fanchart_lhs.png`):**
> - **Panel A (Validasi Historis 1980–2009 & Benchmark Holdout 2010–2025):** Garis putus-putus merah (*Naive Log-Linear*) gagal total menangkap pembengkokan kurva ke bawah pasca-2005 akibat umpan balik non-linier penyusutan arsenal dan lonjakan resistensi Gram-negatif (`RMSE = 0.1219`), sedangkan model **Coupled ODE** (kurva hijau solid) menempel presisi pada titik-titik observasi *holdout* (`RMSE = 0.0017`).
> - **Panel B (Fan Chart Probabilistik 50%, 80%, 95% CI, 2025–2060):** Alih-alih menampilkan satu garis deterministik, pita ketidakpastian LHS memperlihatkan bahwa skenario **Baseline BAU** (merah) menembus ambang kritis $C_{\text{crit}} = 0{,}35$ pada rentang 95% CI **2032,5–2044,1** (median **2036,5**).
> - **Panel C (Distribusi Tahun Krisis & Falsifikasi Hipotesis "R&D Saja Cukup"):** Menggandakan laju penemuan R&D sebesar $2\times$ lipat **tanpa** *stewardship* (histogram oranye) hanya menggeser median sebesar **+14,95 tahun** (gagal mencapai ambang $\ge 15$ tahun dan masih menyisakan **68,75% probabilitas krisis sebelum 2060**!). Mengapa? Karena pertumbuhan resistensi bersifat eksponensial-otokatalitik ($\beta_{\text{sel}} R$), sehingga setiap obat baru yang diluncurkan ke lingkungan dengan beban $R(t)$ tinggi langsung mengalami erosi dipercepat ($-\delta_{\text{erosion}} A R$). Hanya kombinasi **Stewardship + $2\times$ R&D** (hijau di Panel B & D) yang mampu membalikkan arah lintasan ruang fase $(R(t), A(t))$ menjauhi separatriks krisis!

---

### 4.4 Analisis Sensitivitas Global PRCC (*Partial Rank Correlation Coefficients*) & Sintesis Eksekutif Hipotesis

Analisis sensitivitas global pada $N=2.000$ sampel LHS dengan 1.000 ulangan *bootstrap* ([`04_prcc_sensitivity.csv`](results/tables/04_prcc_sensitivity.csv)) mengurutkan daya ungkit (*leverage*) ke-8 parameter model terhadap cakupan terapi tahun 2050 ($C_{2050}$) dan tahun lintas krisis ($T_{\text{crit}}$):

| Parameter Model | Deskripsi Mekanistik | PRCC terhadap $C(2050)$ | 95% Bootstrap CI ($C_{2050}$) | PRCC terhadap Tahun Krisis $T_{\text{crit}}$ | Statistik-$t$ ($C_{2050}$) | Nilai-$p$ | Arah Pengaruh |
|---|---|---:|---:|---:|---:|---:|---|
| **`alpha_disc` ($\alpha_{\text{disc}}$)** | Laju penemuan obat efektif baru per tahun | **`+0.9312`** | `[+0.9220, +0.9392]` | **`+0.8828`** | `+113.98` | `< 1e-300` | Positif (Pelindung Utama Arsenal) |
| **`delta_erosion` ($\delta_{\text{erosion}}$)** | Laju erosi bilinier arsenal oleh beban resistensi ($A \times R$) | **`-0.9174`** | `[-0.9269, -0.9071]` | **`-0.8751`** | `-102.83` | `< 1e-300` | Negatif (Perusak Utama Arsenal) |
| **`r_carrying_cap` ($K_R$)** | Kapasitas tampung maksimum prevalensi MDR global | **`-0.8812`** | `[-0.8947, -0.8662]` | **`-0.8037`** | `-83.19` | `< 1e-300` | Negatif (Mempercepat Krisis) |
| **`eta_coupling` ($\eta_{\text{coupling}}$)** | Skala kopling beban klinis terhadap cakupan terapi | **`-0.8392`** | `[-0.8576, -0.8200]` | **`-0.9290`** | `-68.86` | `< 1e-300` | Negatif (Mempercepat Krisis) |
| **`beta_sel` ($\beta_{\text{sel}}$)** | Laju seleksi eksponensial & transmisi resistensi | **`-0.8071`** | `[-0.8297, -0.7855]` | **`-0.8147`** | `-60.99` | `< 1e-300` | Negatif (Target *Stewardship*) |
| **`mu_obsolescence` ($\mu_{\text{obs}}$)** | Laju penyusutan intrinsik / penarikan obat | **`-0.7777`** | `[-0.8005, -0.7519]` | **`-0.7466`** | `-55.20` | `< 1e-300` | Negatif (Mempercepat Krisis) |
| **`initial_r_2025_noise` ($R_{2025}$)** | Ketidakpastian prevalensi awal tahun 2025 | **`-0.6039`** | `[-0.6378, -0.5695]` | **`-0.8477`** | `-33.81` | `2.07e-198` | Negatif (Sensitivitas Kondisi Awal) |
| **`gamma_contain` ($\gamma_{\text{contain}}$)** | Penekanan balik beban resistensi oleh keragaman arsenal | **`+0.5833`** | `[+0.5455, +0.6187]` | **`+0.5304`** | `+32.04` | `4.72e-182` | Positif (Pelindung Sekunder) |

![PRCC Tornado Plot & Policy Surface](results/figures/04_prcc_tornado_plot.png)

> **Interpretasi Gambar 4 (`04_prcc_tornado_plot.png`):**
> - **Panel A (Diagram Tornado PRCC ± 95% Bootstrap CI):** Memperlihatkan bahwa tiga parameter perusak (**$\delta_{\text{erosion}} = -0{,}92$**, **$K_R = -0{,}88$**, dan **$\beta_{\text{sel}} = -0{,}81$**) secara kolektif mengimbangi bahkan melampaui daya ungkit tunggal penemuan obat baru (**$\alpha_{\text{disc}} = +0{,}93$**).
> - **Panel B (Permukaan Respons Kebijakan 2D & Kontur Iso-Delay):** Sumbu horizontal adalah pengganda R&D ($m_{\text{RD}}$) dan sumbu vertikal adalah pengganda laju seleksi ($m_{\text{sel}}$). Tanda silang oranye (`2. R&D 2x Only`) jatuh tepat di sisi kiri garis kontur **`+15 yr delay`**, sedangkan bintang hijau (`4. Combined Stewardship + 2x R&D`) melompat jauh ke zona hijau tua (`> +25 yr delay`).

---

## 5. Ringkasan Eksekutif Audit Hipotesis & Keterbatasan Ilmiah

Seluruh hasil uji hipotesis dikompilasi secara otomatis di [`results/tables/04_executive_summary_hypotheses.csv`](results/tables/04_executive_summary_hypotheses.csv):

| ID Hipotesis | Pernyataan Hipotesis yang Diuji | Pembanding *Naive / Null Baseline* | Bukti Kuantitatif & Statistik Utama | Keputusan Akhir |
|---|---|---|---|---|
| **`H1_MSW_SteppingStone`** | Konsentrasi di dalam MSW ($0{,}125\text{–}4{,}0\text{ }\mu\text{g/mL}$) mempercepat fiksasi ESBL 4-langkah lewat *sign epistasis*, sedangkan Supra-MPC memblokir mutasi titik kecuali ditembus HGT. | Model mutasi titik tanpa HGT pada Supra-MPC | Mid-MSW ($1{,}0\text{ }\mu\text{g/mL}$) Prob. Fiksasi = `1.00` (Median `164` gen); Supra-MPC ($4{,}0\text{ }\mu\text{g/mL}$) Mutasi Titik = `0.075` vs +HGT = `1.00` (`327` gen) | **SUPPORTED** *(Dengan catatan kegagalan Supra-MPC akibat HGT)* |
| **`H2_CS_Universal_Steering`** | Kemudi MDP *Collateral Sensitivity* menekan MDR di bawah *Naive Random Cycling*, *Periodic Cycling*, dan *Static Monotherapy* pada seluruh tingkat variasi galur $\sigma_{\text{strain}} \in [0{,}0, 2{,}0]$. | *Naive Random Drug Cycling* & *Fixed 6-Drug Periodic Cycling* | Pada $\sigma=0{,}25$: MDP = `3.53` vs Random = `4.21` ($p=7{,}00 \times 10^{-9}$); **Runtuh pada $\sigma^*_{\text{strain}} = 0{,}75$** ($p=0{,}44 \ge 0{,}05$, *sign-flip* = `32.9%`) | **FALSIFIED pada $\sigma^*_{\text{strain}} \ge 0{,}75\text{ }\log_2\text{ MIC}$** |
| **`H3_RD_Doubling_15Yr`** | Menggandakan laju penemuan R&D antibiotik ($2\times \alpha_{\text{disc}}$) sendirian tanpa *stewardship* mampu menggeser median jendela krisis ($C < 0{,}35$) minimal $\ge 15$ tahun. | *Baseline BAU* vs *Combined Stewardship + 2x R&D* | *R&D-Doubling-Only* Median Tunda = **`+14.95` thn (`< 15` thn, 68,8% tetap krisis $\le 2060$)**; *Combined Stewardship + 2x R&D* = **`+52.27` thn** | **FALSIFIED** *(R&D saja gagal tanpa Stewardship)* |
| **`H4_ODE_vs_Naive_Holdout`** | Sistem mekanistik *Coupled ODE* ($A \times R$) menghasilkan galat prediksi *out-of-sample* (2010–2025) lebih rendah daripada *Naive Log-Linear Extrapolation* (dilatih 1980–2009). | *Naive Log-Linear Extrapolation* ($\ln C(t) = \beta_0 + \beta_1 t$) | Holdout RMSE 2010–2025: **Coupled ODE = `0.00165`** vs **Naive Log-Linear = `0.12185`** (**73,8× lebih akurat**) | **SUPPORTED** |

---

## 6. Cara Menjalankan Pipeline, Pengujian Otomatis (`pytest`), & Dashboard Interaktif

```bash
# 1. Jalankan seluruh tahapan pipeline secara deterministik (Modul 01 s/d 04)
python run_all.py

# 2. Jalankan suite verifikasi unit & integrasi (8 pengujian pytest)
pytest tests/ -v

# 3. Jalankan antarmuka eksplorasi interaktif Streamlit (4 Tab)
streamlit run app.py

# 4. (Opsional Linux / Cluster Bio-HPC) Jalankan melalui Snakemake
snakemake --cores 4
```

### Referensi Ilmiah Utama
1. Weinreich, D. M., Delaney, N. F., DePristo, M. A., & Hartl, D. L. (2006). *Darwinian evolution can follow only very few mutational paths to fitter proteins*. **Science**, 312(5770), 111–114.
2. Imamovic, L., & Sommer, M. O. A. (2013). *Use of collateral sensitivity networks to design drug cycling protocols that avoid resistance development*. **Science Translational Medicine**, 5(204), 204ra132.
3. Lázár, V., et al. (2014). *Genome-wide analysis captures the determinants of the antibiotic cross-resistance interaction network*. **Nature Communications**, 5, 4352.
4. Naghavi, M., et al. [GRAM Project] (2024). *Global burden of bacterial antimicrobial resistance 1990–2021: a systematic analysis with forecasts to 2050*. **The Lancet**, 404(10459), 1199–1226.
