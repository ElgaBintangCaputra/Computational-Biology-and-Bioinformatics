# ColiAudit

**Auditing Data Quality, Co-Carriage Shortcuts, and Cross-Domain Generalization in *Escherichia coli* Antimicrobial Resistance (AMR) Prediction**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Data: NCBI PDG000000004.6556](https://img.shields.io/badge/NCBI%20Pathogen%20Detection-PDG000000004.6556-0F766E)](https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Escherichia_coli_Shigella/)
[![Tests: 14/14 Passed](https://img.shields.io/badge/pytest-14%2F14%20passed-16A34A)](tests/test_coliaudit.py)

---

## 1. Motivation & Core Research Question

Machine-learning pipelines that predict phenotypic antimicrobial resistance (AST: *Resistant* vs. *Susceptible*) from bacterial genome annotations routinely report >95% accuracy under naive **Random Cross-Validation**. Yet when deployed in a new hospital, country, or food-safety surveillance program, those models frequently suffer severe diagnostic failures — especially **Very Major Errors (VME: false-susceptible calls)**, where a truly resistant pathogen is misclassified as treatable.

**ColiAudit** audits **10,992 real *Escherichia coli* (`taxid=562`) isolates** extracted directly from **603,150 genomes** in the official NCBI Pathogen Detection release `PDG000000004.6556` (paired with AMRFinderPlus v4.2.7 genotypes, laboratory AST phenotypes, and `389,691` NCBI phylogenetic SNP cluster assignments `PDS_acc`) to answer three falsifiable questions:

1. **RQ1 (Data Hygiene & Bias):** How much of NCBI's public *E. coli* AST cohort is corrupted by non-actionable labels (`=ND`, `=I`), defective gene tags (`PARTIAL`, `MISTRANSLATION`), and geographic/BioProject concentration bias?
2. **RQ2 (Co-Carriage Shortcuts & Discordance):** Among AMR genes statistically enriched for resistance to a given antibiotic (Fisher's Exact Test + BH-FDR), what fraction are **off-target bystander genes** co-carried on multidrug-resistance (MDR) plasmids, and how do resistance mechanisms differ between **Clinical (Human)** vs. **Environmental/Food** *E. coli*?
3. **RQ3 (Multi-Level Generalization & Ablation):** Across 6 priority antibiotics and 3 classifier families, how much performance drop comes from **phylogenetic SNP-cluster leakage** vs. **BioProject/Country batch shift** vs. **One-Health Clinical ↔ Environmental shift**, and does stripping off-target bystander genes improve out-of-domain generalization?

---

## 2. Headline Verified Findings

### A. Data Hygiene & Sampling Bias Audit (`src/01_cohort_data_audit.py`)
* **21.5% Non-Actionable AST Records:** Out of **10,992** *E. coli* isolates with a populated `AST_phenotypes` field (from **530,538** *E. coli* genomes scanned), **2,365 isolates (21.5%)** contain *only* `ND` (*Not Determined*, `36,826` entries), `I` (*Intermediate*, `2,503`), `DD`, or `NS` — leaving **8,627 valid binary (`R`/`S`) isolates** (`4,069` clinical, `4,558` environmental/other) across **78 BioProjects**, **31+ countries**, and **1,882 unique NCBI SNP clusters**.
* **Severe Surveillance Concentration:** **90.5%** of valid binary-AST *E. coli* isolates originate from just 3 countries (**USA `69.7%`**, **Canada `15.0%`**, **Netherlands `5.9%`**), and the top 3 BioProjects (`PRJNA292663`, `PRJNA809394`, `PRJNA966974`) account for **68.2%** of the global cohort.
* **Genotype Quality Tags:** AMRFinderPlus calls include `1,476` `PARTIAL_END_OF_CONTIG`, `707` `PARTIAL`, and `295` `MISTRANSLATION` entries alongside `56,720` `COMPLETE` and `15,397` `POINT` mutations.

![ColiAudit Data Hygiene & Sampling Bias Audit](results/figures/fig1_cohort_bias_audit.png)

### B. Co-Carriage Bystander Contamination & One-Health Ciprofloxacin Penetrance Shift (`src/02_gene_association_and_discordance.py`)
* **71.1%–94.2% Bystander Signal:** Across all 6 priority antibiotics, the vast majority of statistically FDR-significant enriched AMR genes (`q < 0.05`, `OR >= 2.0`) are **off-target bystander genes** co-carried on MDR plasmids rather than direct mechanistic determinants of the target drug (e.g., `rmtE1` OR=`257.3`, `aac(6')-Ib-cr5` OR=`71.6`, and `aac(3)-IIe` OR=`49.0` for Ceftriaxone; colistin gene `mcr-1.1` appearing among top environmental model weights for Gentamicin and Ceftriaxone).
* **One-Health Ciprofloxacin Breakpoint/Penetrance Discrepancy (+67.5 pp):**
  While isolates with no fluoroquinolone determinant (`0.9%` vs. `0.5%` R) or Multi-QRDR mutations (`90.5%` vs. `90.9%` R) behave identically across domains, intermediate mechanisms diverge sharply:
  * **Single `gyrA` mutation only:** **`4.8%` R** in Clinical (`n=165`) vs. **`72.3%` R** in Environmental/Food (`n=83`).
  * **Plasmid PMQR (`qnr`/`qepA`) only:** **`23.0%` R** in Clinical (`n=113`) vs. **`90.7%` R** in Environmental/Food (`n=193`).
  This reflects the gap between human clinical CLSI/EUCAST resistance breakpoints and lower epidemiological surveillance cutoffs (e.g., NARMS/ECOFF) used in food/livestock BioProjects.

![ColiAudit Mechanistic vs Co-Carriage Association Audit](results/figures/fig2_gene_association_and_cocarriage.png)

### C. Multi-Level Generalization Audit & Mechanistic Ablation (`src/03_leakage_and_domain_benchmark.py`)

| Antibiotic | N (`R`/`S`) | Random 5-Fold MCC | SNP-Cluster Split MCC | BioProject Split MCC | Country Split MCC | Clin → Env MCC (VME%) | Env → Clin MCC (VME%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ampicillin** | 8,194 | 0.9336 | 0.9319 (-0.002) | 0.8624 (-0.071) | 0.8413 (-0.092) | 0.8491 (18.1%) | 0.8637 (8.5%) |
| **Ceftriaxone** | 7,229 | 0.9173 | 0.9067 (-0.011) | 0.7756 (-0.142) | 0.7457 (-0.172) | 0.8111 (12.6%) | 0.8029 (11.8%) |
| **Ciprofloxacin** | 8,119 | 0.9081 | 0.9029 (-0.005) | 0.8359 (-0.072) | 0.8137 (-0.094) | **0.5670 (64.5%)** | 0.8094 (1.8%) |
| **Gentamicin** | 7,790 | 0.9203 | 0.9199 (-0.000) | 0.8725 (-0.048) | 0.8597 (-0.061) | 0.9102 (8.7%) | **0.6643 (24.2%)** |
| **TMP-SMX** | 7,566 | 0.9120 | 0.9058 (-0.006) | 0.8762 (-0.036) | 0.8220 (-0.090) | 0.7830 (17.9%) | 0.8482 (13.5%) |
| **Tetracycline** | 7,429 | 0.9648 | 0.9640 (-0.001) | 0.9426 (-0.022) | 0.8898 (-0.075) | 0.9669 (2.7%) | 0.9344 (6.5%) |

*Table: Primary regularized `LogisticRegression` (`All Functional AMR Genes`, strictly inside leakage-free `Pipeline`). Full 3-model metrics (`LogisticRegression`, `LinearSVC`, `RandomForest`) are stored in `results/tables/03_leakage_benchmark_all_models.csv`.*

Key empirical conclusions:
1. **Study & Domain Shift Dominate Over SNP-Cluster Leakage:** Fine-scale phylogenetic `SNP-Cluster` grouping lowers MCC by only `-0.0004` to `-0.0106`, whereas `BioProject` (`-0.022` to `-0.142`) and `Country` (`-0.061` to `-0.172`) splits cause **10×–30× larger degradation**.
2. **Catastrophic One-Health Diagnostic Failure:** Cross-domain transfer pushes Very Major Errors far above the FDA 1.5% clinical AST guideline — peaking at **64.5% VME** on Ciprofloxacin (`Clin → Env`) and **24.2% VME** on Gentamicin (`Env → Clin`).
3. **Linear Models Outperform Nonlinear Trees Under Shift:** `RandomForest` severely overfits co-carriage patterns, dropping to `0.4341 MCC` (`76.3% VME`) on Gentamicin `Clin → Env` and `0.6190 MCC` (`44.2% VME`) on Ceftriaxone `Env → Clin`.
4. **Mechanistic Feature Ablation (Honest Mixed Result):** Restricting features to **On-Target Mechanistic Determinants only** improves 6-drug mean out-of-domain MCC across `BioProject` (`0.8609 → 0.8726`, `+0.012`), `Country` (`0.8287 → 0.8556`, `+0.027`), and `Env → Clin` (`0.8205 → 0.8581`, `+0.038`; Gentamicin jumps **`+0.217 MCC`** and cuts False Positives 11× from `190` to `17`!). However, it does **not** fix `Clin → Env` transfer (`0.8145 → 0.7903`, `-0.024`) because Ciprofloxacin breakpoint mismatch and TMP-SMX combination-drug synergy (`dfrA` + `sul` vs. `sul` alone) cannot be solved by feature filtering alone.

![ColiAudit Multi-Level Leakage Audit](results/figures/fig3_generalization_leakage_audit.png)

---

## 3. Repository Structure & Reproducibility

```text
project4-ecoli-amr-audit/
├── config.yaml                             # Single source of truth (thresholds, regex rules, CV seeds)
├── run_all.py                              # Single CLI entry point (offline deterministic execution)
├── data/
│   ├── raw/
│   │   ├── ecoli_ast_PDG000000004.6556.tsv.gz   # Official NCBI filtered cohort (0.55 MB, SHA-256 verified)
│   │   └── manifest_PDG000000004.6556.json      # Exact release URLs, timestamps, counts, SHA-256
│   └── processed/
│       └── ecoli_ast_clean.tsv.gz               # Audited N=8,627 binary-AST cohort
├── src/
│   ├── common.py                                # Parsers, BH-FDR, mechanistic matcher, VME/ME/MCC metrics
│   ├── 00_download_ncbi_cohort.py               # Reproducible NCBI Pathogen Detection FTP streamer
│   ├── 01_cohort_data_audit.py                  # Module 1: Data hygiene, QC & sampling bias audit
│   ├── 02_gene_association_and_discordance.py   # Module 2: Fisher+FDR, bystander audit & penetrance shift
│   └── 03_leakage_and_domain_benchmark.py       # Module 3: 3-model x 6-regime leakage audit & ablation
├── results/
│   ├── tables/                                  # 12 verified CSV tables
│   └── figures/                                 # 3 publication-grade 300 DPI PNG figures
├── reports/
│   ├── DATA_DICTIONARY.md                       # Complete schema documentation
│   └── Makalah_Kursus_Lengkap_ColiAudit.docx    # End-to-end Indonesian study monograph
└── tests/
    └── test_coliaudit.py                        # 14 automated pytest unit & zero-leakage tests
```

### Quickstart
```bash
# 1. Run full offline pipeline (Modules 01 -> 02 -> 03) using SHA-256 verified NCBI snapshot
python project4-ecoli-amr-audit/run_all.py

# 2. Verify all 14 unit, schema, and zero-leakage tests
python -m pytest project4-ecoli-amr-audit/tests/test_coliaudit.py -v

# 3. Optional: re-stream latest snapshot directly from NCBI Pathogen Detection FTP
python project4-ecoli-amr-audit/run_all.py --refresh-ncbi
```

---

## 4. Honest Limitations

1. **Categorical `R`/`S` Labels Only (No Harmonized MIC Values):** NCBI Pathogen Detection `AST_phenotypes` aggregates categorical interpretations (`R`/`S`/`I`) submitted under differing CLSI, EUCAST, and NARMS surveillance breakpoints. Our Ciprofloxacin penetrance analysis proves why raw MIC harmonization is necessary for clinical-grade models.
2. **Draft Short-Read Assembly Fragmentation:** Excluding `PARTIAL_END_OF_CONTIG` calls removes defective hits but can slightly increase VME on plasmid-borne genes split across Illumina contig boundaries (as documented transparently in `results/tables/02_genotype_phenotype_discordance.csv`: Ampicillin rule VME `4.09%` vs. `2.02%` when partial calls are retained).
3. **Gene-Presence Representation Does Not Capture Expression or Copy Number:** Binary AMRFinderPlus genotypes cannot measure plasmid copy number, efflux pump overexpression, or unannotated promoter mutations.
4. **Geographic Bias Toward High-Income Countries:** Because `90.5%` of NCBI binary-AST *E. coli* isolates come from USA, Canada, and the Netherlands, direct generalization to Southeast Asian / Indonesian clinical isolates cannot be claimed without local validation cohorts.
