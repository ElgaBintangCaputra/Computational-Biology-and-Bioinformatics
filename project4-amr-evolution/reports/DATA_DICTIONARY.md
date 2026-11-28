# 📋 Kamus Data & Dokumentasi Input–Proses–Output (Project 4: AMR Evolution, Collateral Sensitivity & Global Crisis LHS)

Dokumen ini merinci **setiap file input, proses pemodelan matematika/evolusi, uji hipotesis yang dapat difalsifikasi (*falsifiable hypotheses*), pembanding *naive baseline*, dan seluruh kolom file output** pada pipeline **Project 4 (AMR Quartet #1)**.

---

## 1. Alur Lengkap Input → Proses → Output

| Tahap | Skrip | Input Utama | Proses Komputasi & Biologi yang Dilakukan | Output yang Dihasilkan |
|---|---|---|---|---|
| **1. Lanskap Epistasis & MSW** | `src/01_epistatic_landscape_msw.py` | `config.yaml` (`msw_landscape`, $K=4$ lokus TEM-1 $\rightarrow$ TEM-52, $N_e = 10^7$, $\mu = 10^{-8}$, $\gamma_{\text{HGT}} = 5 \times 10^{-7}$) | Membangun hiperkubus 16 genotipe (`0000` s/d `1111`) dengan *sign epistasis* (penyelamatan pelipatan G238S oleh stabilisator global M182T); menghitung kebugaran farmakodinamik Hill $w(g,c)$ pada 12 konsentrasi obat (Sub-MIC, **Mutant Selection Window [MSW]**, Supra-MPC); menjalankan simulasi stokastik Wright-Fisher multinomial dengan dan tanpa transfer gen horizontal (HGT) | `results/tables/01_fitness_landscape_genotypes.csv`, `results/tables/01_msw_fixation_trajectories.csv`, `results/figures/01_msw_mutational_trajectories.png` |
| **2. Kemudi Sensitivitas Kolateral (CS) & Uji Falsifikasi** | `src/02_collateral_sensitivity_steering.py` | `config.yaml` (`collateral_sensitivity`, matriks referensi 6 antibiotik: `CIP`, `GEN`, `CAZ`, `MEM`, `TET`, `COL`, $\sigma_{\text{strain}} \in [0.0, 2.0]$) | Memodelkan pengendali *Markov Decision Process* (MDP) 2-langkah Bellman berbasis matriks CS referensi; membandingkan terhadap **3 Naive Baselines** (*Naive Random Drug Cycling*, *Fixed Periodic Cycling*, *Static Monotherapy*); menguji **Hipotesis Falsifikasi $H_2$** pada 80 galur klinis $\times$ 7 tingkat heterogenitas $\sigma_{\text{strain}}$ untuk menemukan ambang keruntuhan $\sigma^*_{\text{strain}}$ menggunakan uji Mann-Whitney U dan *Cohen's d* | `results/tables/02_cs_matrix_baseline.csv`, `results/tables/02_steering_vs_naive_baselines.csv`, `results/tables/02_hypothesis_falsification_test.csv`, `results/figures/02_steering_breakdown_sigma.png` |
| **3. Sistem Dinamik Krisis AMR Global & Monte Carlo LHS** | `src/03_global_crisis_monte_carlo.py` | `config.yaml` (`global_crisis_lhs`, $N=2.000$ sampel LHS, 4 skenario kebijakan 2025–2060, ambang kritis $C_{\text{crit}} = 0.35$) | Mengurasi data deret waktu historis 1980–2025 (persetujuan NCE antibakteri FDA/EMA/WHO & indeks prevalensi MDR patogen prioritas GRAM/GLASS); melakukan *out-of-sample holdout benchmark* (latih 1980–2009, uji 2010–2025) membandingkan **Coupled Dynamical ODE** ($dA/dt, dR/dt$) vs **Naive Log-Linear Extrapolation**; menjalankan $N=2.000$ simulasi *Latin Hypercube Sampling* (LHS) untuk menghasilkan interval kredibel 50%, 80%, 95% (*fan charts*) dan menguji **Hipotesis Falsifikasi $H_3$** (apakah penggandaan R&D $2\times$ tanpa *stewardship* mampu menggeser median krisis $\ge 15$ tahun) | `data/processed/historical_amr_pipeline_1980_2025.csv`, `data/processed/lhs_parameter_samples_2000.csv`, `results/tables/03_monte_carlo_fan_chart.csv`, `results/tables/03_crisis_window_credible_intervals.csv`, `results/tables/03_ode_vs_naive_loglinear_benchmark.csv`, `results/figures/03_global_crisis_fanchart_lhs.png` |
| **4. Sensitivitas Global PRCC & Sintesis Eksekutif** | `src/04_prcc_sensitivity_summary.py` | Sampel LHS $N=2.000$ & tabel hasil Modul 01–03 | Menghitung *Partial Rank Correlation Coefficients* (PRCC) seluruh parameter ODE terhadap cakupan terapi $C_{2050}$ dan tahun lintas krisis $T_{\text{crit}}$ dengan 1.000 *bootstrap* 95% CI dan nilai-$p$ uji-$t$; menyusun tabel audit eksekutif 4 hipotesis utama beserta peta kontur respons kebijakan 2D ($\alpha_{\text{disc}} \times \beta_{\text{sel}}$) | `results/tables/04_prcc_sensitivity.csv`, `results/tables/04_executive_summary_hypotheses.csv`, `results/figures/04_prcc_tornado_plot.png` |

---

## 2. Kamus Kolom Output Penting

- **`data/processed/historical_amr_pipeline_1980_2025.csv`**:
  - `year`: Tahun kalender observasi (1980–2025, 46 tahun).
  - `new_antibacterial_approvals_annual`: Jumlah persetujuan tahunan senyawa antibakteri sistemik baru (FDA/EMA/WHO pipeline benchmark).
  - `cumulative_approvals_since_1980`: Akumulasi persetujuan antibiotik sejak 1980.
  - `novel_class_milestone`: Tonggak penemuan kelas kimia antibakteri baru (mis. *Fluoroquinolones*, *Carbapenems*, *Oxazolidinones*, *Cyclic Lipopeptides*).
  - `effective_antibiotic_arsenal_A`: Indeks arsenal antibiotik aktif klinis $A(t)$ setelah dikurangi erosi resistensi dan penarikan toksisitas.
  - `global_mdr_prevalence_index_R`: Indeks beban resistensi multi-obat (*Multi-Drug Resistance*) global $R(t)$ tertimbang pada patogen prioritas WHO.
  - `effective_therapeutic_coverage_C`: Indeks cakupan terapeutik efektif $C(t) = A(t) / [A(t) + \eta R(t)] \in (0, 1)$.
  - `dataset_split`: Partisi validasi waktu (`Train_1980_2009` vs `Holdout_Test_2010_2025`).

- **`results/tables/01_fitness_landscape_genotypes.csv`**:
  - `genotype_id` & `genotype_bitstring`: Identitas biner 4-lokus (`0000` = *wild-type* TEM-1 s/d `1111` = mutan kuadrupel ESBL TEM-52 hiper-ekspresi).
  - `hamming_steps`: Jarak Hamming (jumlah langkah mutasi titik dari `0000`).
  - `drug_free_fitness_w0` & `fitness_cost_s0`: Kebugaran replikasi relatif tanpa antibiotik ($w_0$) dan biaya kebugaran ($s_0 = 1 - w_0$).
  - `mic_ug_ml` & `log2_mic_fold_vs_wt`: Nilai *Minimum Inhibitory Concentration* ($\mu\text{g/mL}$) dan kenaikan $\log_2(\text{MIC}/\text{MIC}_{\text{WT}})$.
  - `additive_expected_log2_mic` & `epistatic_deviation_log2`: Prediksi aditif murni dari mutan tunggal dan simpangan epistasis ($\Delta \varepsilon > 0$ menunjukkan *positive/sign epistasis*).
  - `fitness_sub_mic_0.04`, `fitness_mid_msw_1.00`, `fitness_supra_mpc_8.00`: Kebugaran bersih $w(g,c)$ pada tiga rezim konsentrasi.

- **`results/tables/01_msw_fixation_trajectories.csv`**:
  - `evolution_mode` & `include_hgt`: Rezim evolusi (`Point_Mutation_Only` vs `Point_Mutation_Plus_HGT`).
  - `concentration_ug_ml` & `concentration_regime`: Konsentrasi obat ($\mu\text{g/mL}$) dan klasifikasi rezim (`Sub-MIC`, `MSW (Mutant Selection Window)`, `Supra-MPC`).
  - `fixation_probability`: Proporsi replikasi Wright-Fisher ($N_e = 10^7$) yang mencapai fiksasi resistensi tingkat tinggi ($\text{MIC} \ge \text{MPC}$).
  - `median_generations_to_fixation`, `iqr25_generations`, `iqr75_generations`: Median dan rentang interkuartil generasi bakteri menuju fiksasi.
  - `mean_mutational_steps` & `modal_dominant_genotype`: Rata-rata jumlah mutasi per sel di akhir simulasi dan genotipe pemenang.

- **`results/tables/02_hypothesis_falsification_test.csv`**:
  - `sigma_strain`: Simpangan baku heterogenitas matriks sensitivitas kolateral antar-galur klinis ($\sigma_{\text{strain}} \in [0.0, 2.0]\text{ }\log_2\text{ MIC}$).
  - `cs_sign_flip_probability`: Proporsi pasangan sensitivitas kolateral negatif pada matriks referensi ($\Delta \log_2 \text{MIC} < 0$) yang berbalik tanda menjadi resistensi silang ($\Delta \log_2 \text{MIC} > 0$) pada galur klinis pasien.
  - `mdp_mean_mdr_log2_mic`, `naive_random_mean_mdr_log2_mic`, `naive_periodic_mean_mdr_log2_mic`, `static_mono_mean_mdr_log2_mic`: Rata-rata beban MDR akhir ($\log_2 \text{MIC}$) untuk keempat strategi.
  - `mdr_reduction_vs_random_log2`, `mdr_reduction_vs_periodic_log2`, `cohens_d_vs_random`: Besaran penurunan resistensi oleh kemudi MDP CS dan ukuran efek *Cohen's d*.
  - `mwu_pvalue_mdp_less_than_random`, `mwu_pvalue_mdp_less_than_periodic`, `mwu_pvalue_mdp_less_than_mono`: Nilai-$p$ uji non-parametrik Mann-Whitney U satu arah.
  - `beats_all_naive_baselines_at_alpha_0.05` & `hypothesis_status`: Keputusan statistik apakah hipotesis keunggulan universal kemudi CS **SUPPORTED** atau **FALSIFIED** pada nilai $\sigma_{\text{strain}}$ tersebut.

- **`results/tables/03_crisis_window_credible_intervals.csv`**:
  - `scenario` & `scenario_label`: Empat skenario kebijakan global (`Baseline_BAU`, `RD_Doubling_Only`, `Stewardship_Only`, `Combined_Stewardship_RD`).
  - `median_crossing_year`, `ci50_low_year`, `ci50_high_year`, `ci80_low_year`, `ci80_high_year`, `ci95_low_year`, `ci95_high_year`: Distribusi tahun ketika cakupan terapi efektif $C(t)$ jatuh di bawah ambang klinis kritis $C_{\text{crit}} = 0.35$ dari $N=2.000$ trajektori LHS.
  - `prob_crisis_by_2040`, `prob_crisis_by_2050`, `prob_crisis_by_2060`: Probabilitas kumulatif terjadinya krisis sebelum tahun 2040, 2050, dan 2060.
  - `median_delay_vs_bau_years`, `ci95_delay_low_years`, `ci95_delay_high_years`: Pergeseran median tahun krisis relatif terhadap `Baseline_BAU`.
  - `passes_15yr_shift_hypothesis` & `hypothesis_evaluation`: Evaluasi eksplisit Hipotesis Falsifikasi $H_3$ (apakah pergeseran median $\ge 15$ tahun).

- **`results/tables/04_prcc_sensitivity.csv` & `04_executive_summary_hypotheses.csv`**:
  - `outcome_metric`, `parameter`, `parameter_label`, `prcc`, `abs_prcc`, `ci95_low`, `ci95_high`, `t_statistic`, `p_value`, `direction`: Koefisien korelasi peringkat parsial (PRCC) beserta interval kepercayaan *bootstrap* 95% dan signifikansi statistik.
  - `hypothesis_id`, `module`, `hypothesis_statement`, `naive_or_null_baseline`, `key_quantitative_metric`, `statistical_evidence`, `decision_outcome`: Ringkasan eksekutif keempat uji hipotesis dan pembanding *naive baseline*.
