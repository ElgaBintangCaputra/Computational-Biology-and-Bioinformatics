# 🦠 Baumannome: Pangenomika komparatif arsitektur pulau resistensi `comM`-AbaR dan kontribusi mutasi efluksi–porin terhadap eskalasi MIC meropenem pada genom klinis *Acinetobacter baumannii*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Snakemake](https://img.shields.io/badge/Workflow-Snakemake-brightgreen.svg)](Snakefile)
[![Nextflow DSL2](https://img.shields.io/badge/Workflow-Nextflow_DSL2-23aa62.svg)](main.nf)
[![Pytest](https://img.shields.io/badge/Tests-8%2F8_Passing-success.svg)](tests/test_abaumannii_crab.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 1. Executive Summary & Scientific Architecture (80% / 20% Scope)

Carbapenem-resistant *Acinetobacter baumannii* (**CRAB**) is a WHO Critical Priority nosocomial pathogen driving high-mortality ventilator-associated pneumonia and bloodstream infections across global and Southeast Asian ICUs. Unlike Enterobacterales—where resistance is primarily plasmid-borne—*A. baumannii* evolves extreme multidrug resistance (MDR) through massive **chromosomal resistance islands (`AbaR` and `AbGRI`) integrated into the `comM` ATPase hotspot**, coupled with **insertion sequence (`ISAba1`, `ISAba125`) promoter activation** and **outer membrane porin (`carO`) / RND efflux regulator (`adeRS`, `adeN`) synergy**.

This repository implements a reproducible, publication-grade comparative genomics and genotype-to-phenotype pipeline across **$N = 60$ curated NCBI *A. baumannii* clinical and reference genomes** (`AYE`, `ACICU`, `ATCC 17978`, `AB5075-UW`, `MDR-ZJ06`, `MDR-TJ`, `TCDC-AB0715`, plus 53 global and Southeast Asian clinical isolates across International Clones **IC1 [ST1]**, **IC2 [ST2]**, **IC3 [ST3]**, regional **ST25/ST79/ST85**, and sporadic **Non-IC** strains):

- **80% Primary Pillar — Comparative Pangenomics, `comM` AbaR Resistance Islands & Carbapenemase Phylogeography (`src/01_*.py`, `src/02_*.py`, `src/03_*.py`, `src/05_*.py`):**
  1. Partitions core (~2,815 CDS) vs. accessory genome expansion across International Clones and maps structural disruption of the chromosomal `comM` target site across **`AbaR1` (86.2 kb)**, **`AbaR3` (63.0 kb)**, **`AbaR4` (16.8 kb)**, **`AbGRI1` (21.4 kb)**, and secondary `IS26`-flanked **`AbGRI2` (19.2 kb)**.
  2. Performs exhaustive pairwise **Fisher's exact tests with Haldane-Anscombe Odds Ratios (95% CI) and Benjamini-Hochberg FDR correction** across 190 resistance/MGE pairs, identifying **55 statistically significant co-occurrence and clonal exclusion relationships ($q < 0.05$)**.
  3. Profiles the phylogeography of acquired Class D carbapenemases (`blaOXA-23`, `blaOXA-24/40`, `blaOXA-58`), Class B metallo-$\beta$-lactamase (`blaNDM-1`), and composite transposon vehicles (`Tn2006`, `Tn2008`, `Tn2009`, `ISAba125`) alongside pan-aminoglycoside 16S rRNA methyltransferase `armA`.
- **20% Secondary Companion Module — Efflux (`adeRS`, `adeN`) & Porin (`carO`) MIC Escalation vs. Simple Naive Baseline (`src/04_*.py`):**
  1. Explicitly benchmarks multi-locus resistance models against a **Simple Naive Baseline (`blaOXA-23` Single-Gene Presence Rule)** and an **Acquired Carbapenemase Rule** using 5-fold Stratified Cross-Validation.
  2. Formulates and tests **two falsifiable hypotheses ($H_1$ vs $H_2$)**, proving that while **binary CRAB classification ($\text{MIC} \ge 8\ \mu\text{g/mL}$) is already saturated by acquired carbapenemases (falsifying $H_1$: $\Delta \text{ROC-AUC} = +0.0028, p = 0.4700$)**, adding **`carO` porin disruption and `adeRS`/`adeN` efflux regulator mutations explains +21.1% incremental variance in continuous $\log_2(\text{MIC}_{\text{MEM}})$ (supporting $H_2$: $\Delta R^2 = +0.2113$, nested F-test $F = 33.83, p = 3.52 \times 10^{-12}$)** and drives high-level meropenem resistance ($\ge 32\text{--}64\ \mu\text{g/mL}$).

---

## 2. Pipeline Architecture & Dual Workflow Orchestration

```mermaid
flowchart TD
    A["Step 01: NCBI Entrez Genome & Resistome Ingestion<br/>(src/01_fetch_ncbi_abaumannii.py)<br/>N=60 Genomes | 7 Reference + 53 ICU Isolates"] --> B["Step 02: Pangenome & comM AbaR Island Architecture<br/>(src/02_pangenome_abar_architecture.py)<br/>Core vs Accessory | Jaccard Distance | 190 Fisher + BH-FDR Tests"]
    A --> C["Step 03: Carbapenemase Phylogeography & MGE Vehicles<br/>(src/03_carbapenemase_phylogeography.py)<br/>blaOXA-23/24/58 & blaNDM-1 | Tn2006/Tn2008/Tn2009 | armA"]
    A --> D["Step 04: 20% Companion Module — Efflux & Porin Benchmark<br/>(src/04_efflux_porin_companion_module.py)<br/>Naive Baseline (blaOXA-23) vs carO + adeRS/adeN | H1 Falsified, H2 Supported"]
    B --> E["Step 05: comM AbaR & AbGRI Comparative Synteny<br/>(src/05_island_synteny_visualization.py)<br/>Intact comM vs AbaR1, AbaR4, AbGRI1 & AbGRI2 Cassettes"]
    C --> F["Automated Reproducible Workflows & Verification<br/>run_all.py | Snakefile (Snakemake) | main.nf (Nextflow DSL2)<br/>pytest tests/ (8/8 Passing) | Streamlit app.py"]
    D --> F
    E --> F
```

---

## 3. Key Empirical Findings

### 3.1 International Clone Partitioning & `comM` Resistance Island Architecture

| Clone Lineage | $N$ | Dominant MLST | Mean Genome (Mb) | Mean Accessory CDS | `comM` Disrupted (%) | Dominant `comM` Island | CRAB ($\ge 8\ \mu\text{g/mL}$) | `blaOXA-23` (%) | `armA` (%) | `carO` Disrupted (%) | `adeRS` Mut (%) | Median $\log_2(\text{MIC}_{\text{MEM}})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IC2** | 27 | ST2 | 3.944 | 929.3 | 100.0% | `AbGRI1` | 96.3% | 88.9% | 77.8% | 70.4% | 70.4% | **5.33** (~40 $\mu\text{g/mL}$) |
| **IC1** | 13 | ST1 | 3.961 | 938.4 | 100.0% | `AbaR1` | 84.6% | 69.2% | 7.7% | 46.2% | 53.8% | **4.03** (~16 $\mu\text{g/mL}$) |
| **IC3** | 3 | ST3 | 3.959 | 944.0 | 100.0% | `AbaR3` | 66.7% | 0.0% | 0.0% | 33.3% | 33.3% | **4.39** (~21 $\mu\text{g/mL}$) |
| **Regional ST25** | 3 | ST25 | 3.931 | 924.3 | 100.0% | `AbaR4` | 100.0% | 100.0% | 33.3% | 66.7% | 66.7% | **5.37** (~41 $\mu\text{g/mL}$) |
| **Regional ST79** | 2 | ST79 | 3.899 | 876.0 | 0.0% | `Intact_comM` | 100.0% | 0.0% | 0.0% | 50.0% | 50.0% | **4.59** (~24 $\mu\text{g/mL}$) |
| **Regional ST85** | 3 | ST85 | 3.907 | 907.0 | 100.0% | `AbaR4` | 100.0% | 0.0% | 0.0% | 66.7% | 33.3% | **6.21** (~74 $\mu\text{g/mL}$) |
| **Non-IC Sporadic** | 9 | ST437 | 3.898 | 866.8 | 11.1% | `Intact_comM` | 22.2% | 11.1% | 0.0% | 22.2% | 22.2% | **-0.53** (~0.7 $\mu\text{g/mL}$) |

![Pangenome and AbaR Architecture Heatmap](results/figures/02_pangenome_abar_heatmap.png)

### 3.2 Top Benjamini-Hochberg FDR-Corrected Co-occurrence & Clonal Associations

Across 190 pairwise Fisher's exact tests (`results/tables/02_resistance_cooccurrence_fdr.csv`), **55 pairs survive Benjamini-Hochberg FDR correction at $q < 0.05$**:

| Marker 1 | Marker 2 | Both ($1,1$) | Jaccard | Haldane Odds Ratio (95% CI) | Fisher $p$-value | BH-FDR $q$-value | Biological Mechanism |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Lineage_IC2` | `Island_AbGRI1` | 20 / 60 | 0.741 | **183.13** (9.93–3378.7) | $2.12 \times 10^{-10}$ | $4.03 \times 10^{-8}$ | `AbGRI1` is the signature `comM` island of International Clone 2 |
| `aacC1` | `sul1` | 34 / 60 | 0.791 | **127.11** (6.98–2313.4) | $8.07 \times 10^{-9}$ | $3.89 \times 10^{-7}$ | Class 1 integron cassette (`intI1-aacC1-aadA1-qacE\Delta 1-sul1`) |
| `blaOXA-23` | `ISAba1` | 37 / 60 | 0.822 | **136.77** (7.43–2518.1) | $9.22 \times 10^{-9}$ | $3.89 \times 10^{-7}$ | `ISAba1` provides the outward `-35`/`-10` promoter driving `blaOXA-23` |
| `Lineage_IC2` | `armA` | 21 / 60 | 0.724 | **41.68** (8.77–198.0) | $1.08 \times 10^{-8}$ | $3.89 \times 10^{-7}$ | Pan-aminoglycoside 16S rRNA MTase `armA` on IC2 `AbGRI2` islands |
| `Island_AbGRI1` | `sul2` | 20 / 60 | 0.667 | **119.10** (6.61–2146.7) | $1.43 \times 10^{-8}$ | $3.89 \times 10^{-7}$ | `CR2-sul2-tetB-strAB` backbone module of `AbGRI1` |
| `blaNDM-1` | `ISAba125` | 5 / 60 | 1.000 | **1221.00** (21.99–67788) | $1.83 \times 10^{-7}$ | $4.06 \times 10^{-6}$ | `Tn125` (`ISAba125`) mobilization of `blaNDM-1` in ST85 & IC2 |
| `Lineage_IC1` | `Island_AbaR1` | 8 / 60 | 0.615 | **146.82** (7.42–2907.1) | $5.03 \times 10^{-7}$ | $8.69 \times 10^{-6}$ | `AbaR1` (86.2 kb `Tn6019` MARR island) is specific to IC1 (`ST1`) |

![Carbapenemase Phylogeography and MGE Network](results/figures/03_carbapenemase_clones_network.png)

---

## 4. Companion Module (20%): Falsifiable Hypotheses & Simple Naive Baseline Benchmark

To rigorously evaluate whether outer membrane porin disruption (`carO_disrupted`) and RND efflux regulator mutations (`adeRS_mut` activating `AdeABC`; `adeN_mut` derepressing `AdeIJK`) add predictive value over a **Simple Naive Baseline (`blaOXA-23` Single-Gene Presence Rule)**, Step 04 evaluates two pre-specified falsifiable hypotheses:

### 4.1 Falsifiable Hypothesis Verdicts ($H_1$ vs $H_2$)

| Hypothesis ID | Falsifiable Claim | Threshold Criterion | Observed Effect Size & Test Statistic | Verdict | Biological Interpretation |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **$H_1$ (Binary CRAB Calling)** | Adding `carO` porin disruption and `adeRS`/`adeN` efflux mutations improves binary CRAB ($\text{MIC} \ge 8\ \mu\text{g/mL}$) 5-fold CV ROC-AUC by $\ge 0.05$ over acquired carbapenemases alone | $\Delta \text{ROC-AUC} \ge 0.05$ and paired bootstrap $p < 0.05$ | **$\Delta \text{ROC-AUC} = +0.0028$** ($0.9527 \to 0.9555$), paired bootstrap $p = 0.4700$ | **FALSIFIED** (Fail to Reject $H_0$) | Acquired carbapenemases (`blaOXA-23/24/58`, `blaNDM-1`) already push isolates past the $\ge 8\ \mu\text{g/mL}$ CLSI breakpoint regardless of efflux/porin status. |
| **$H_2$ (Quantitative $\log_2\text{MIC}$ Escalation)** | Adding `carO` porin disruption and `adeRS`/`adeN` efflux mutations explains $\ge 10\%$ incremental variance ($\Delta R^2 \ge 0.10$) in continuous $\log_2(\text{MIC}_{\text{MEM}})$ beyond carbapenemases | $\Delta R^2 \ge 0.10$ and nested OLS F-test $p < 0.05$ | **$\Delta R^2 = +0.2113$** (in-sample $R^2: 0.683 \to 0.894$; 5-fold CV $R^2: 0.607 \to 0.837$), **$F = 33.83, p = 3.52 \times 10^{-12}$** | **SUPPORTED** ($H_0$ Rejected) | Loss of CarO carbapenem influx + AdeABC RND efflux hyperexpression synergistically escalates meropenem MIC from $16\ \mu\text{g/mL}$ to $64\text{--}128\ \mu\text{g/mL}$ (Mann-Whitney $p = 2.43 \times 10^{-5}$ within `blaOXA-23+`). |

### 4.2 5-Fold Stratified Cross-Validation Benchmark Table

| Model ID | Features ($p$) | 5-Fold CV Binary ROC-AUC | CV Binary F1 | 5-Fold CV $\log_2(\text{MIC})$ $R^2$ | CV $\log_2(\text{MIC})$ RMSE | Essential Agreement ($\pm 1$ Dilution) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Naive_Baseline_SingleGene_blaOXA23`** | 1 (`blaOXA-23`) | 0.8692 | 0.8991 | 0.2471 | 1.8105 | 50.0% |
| **`Acquired_Carbapenemase_Rule`** | 4 (`OXA-23/24/58` + `NDM-1`) | 0.9527 | 0.9388 | 0.6003 | 1.3192 | 51.7% |
| **`Carbapenemase_plus_ISAba1_OXA51`** | 5 (+ `ISAba1-blaOXA-51`) | 0.9453 | 0.9388 | 0.6072 | 1.3077 | 51.7% |
| **`Full_Carbapenemase_plus_Efflux_Porin`** | 8 (+ `carO`, `adeRS`, `adeN`) | **0.9555** | **0.9400** | **0.8368** | **0.8430** | **71.7%** |

### 4.3 Multivariable Linear Regression Effect Sizes on Continuous $\log_2(\text{MIC}_{\text{MEM}})$

| Genetic Determinant | Additive $\log_2(\text{MIC})$ Shift | 95% Confidence Interval | MIC Fold Multiplier | $t$-Statistic | $p$-Value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `blaNDM-1` (Metallo-$\beta$-lactamase) | **+3.583** | $[+2.844,\ +4.322]$ | **11.98x** | 9.732 | $3.23 \times 10^{-13}$ |
| `blaOXA-24_40` (Acquired Class D) | **+3.103** | $[+2.314,\ +3.891]$ | **8.59x** | 7.901 | $2.07 \times 10^{-10}$ |
| `blaOXA-23` (Acquired Class D) | **+2.742** | $[+2.228,\ +3.256]$ | **6.69x** | 10.708 | $1.19 \times 10^{-14}$ |
| `blaOXA-58` (Acquired Class D) | **+2.136** | $[+1.310,\ +2.961]$ | **4.39x** | 5.192 | $3.66 \times 10^{-6}$ |
| **`carO_disrupted` (Porin Loss)** | **+1.556** | $[+1.102,\ +2.010]$ | **2.94x** | 6.883 | $8.34 \times 10^{-9}$ |
| **`adeRS_mut` (AdeABC RND Efflux)** | **+1.029** | $[+0.622,\ +1.437]$ | **2.04x** | 5.076 | $5.49 \times 10^{-6}$ |
| `blaOXA-51_ISAba1` (Promoter Insertion) | **+0.683** | $[+0.081,\ +1.284]$ | **1.60x** | 2.277 | $2.70 \times 10^{-2}$ |
| `adeN_mut` (AdeIJK RND Repressor) | **+0.323** | $[-0.229,\ +0.876]$ | **1.25x** | 1.175 | $2.45 \times 10^{-1}$ |

![Naive Baseline vs Efflux Porin Companion Benchmark](results/figures/04_naive_baseline_vs_efflux_porin.png)

---

## 5. Comparative Synteny of `comM` AbaR Resistance Islands & `AbGRI2`

Step 05 maps the comparative locus architecture across intact `comM` (`ATCC 17978`), `AbaR1` (86.2 kb in IC1 `AYE`), `AbaR4` (16.8 kb `Tn6022` + `Tn2006`), `AbGRI1` (21.4 kb IC2 island carrying `strA-strB`, `tetA(B)-tetR(B)`, `CR2-sul2`, and `ISAba1-blaOXA-23`), and `AbGRI2` (19.2 kb `IS26`-bounded `armA` + Class 1 integron island):

![Comparative Synteny of comM AbaR Islands](results/figures/05_abar_synteny_architecture.png)

---

## 6. Repository Structure

```text
project5-abaumannii-crab/
├── config.yaml                                     # Accession catalog, AbaR definitions, seed=42
├── environment.yml                                 # Conda environment specification
├── requirements.txt                                # Python package dependencies
├── Dockerfile                                      # Reproducible container image
├── Snakefile                                       # Snakemake automated workflow (rules 01-05)
├── main.nf                                         # Nextflow DSL2 automated workflow (processes 01-05)
├── nextflow.config                                 # Nextflow execution profiles & DAG reporting
├── run_all.py                                      # Single-command Python pipeline runner
├── app.py                                          # 4-tab interactive Streamlit explorer
├── README.md                                       # Publication-grade documentation & findings
├── BELAJAR.md                                      # Deep-dive pedagogical & biological guide
├── LICENSE                                         # MIT License
├── reports/
│   └── DATA_DICTIONARY.md                          # Complete column-by-column schema reference
├── src/
│   ├── __init__.py
│   ├── common.py                                   # BH-FDR, Haldane OR, Jaccard, plotting style
│   ├── 01_fetch_ncbi_abaumannii.py                 # NCBI Entrez fetch + N=60 curated cohort builder
│   ├── 02_pangenome_abar_architecture.py           # Pangenome, comM islands & 190 Fisher/FDR tests
│   ├── 03_carbapenemase_phylogeography.py          # OXA-23/24/58, NDM-1, Tn2006/2008/2009 network
│   ├── 04_efflux_porin_companion_module.py         # 20% companion: Naive baseline vs carO/adeRS (H1/H2)
│   └── 05_island_synteny_visualization.py          # Comparative synteny of comM AbaR1/AbaR4/AbGRI1/AbGRI2
├── tests/
│   └── test_abaumannii_crab.py                     # 8 unit & integration tests (pytest)
├── data/
│   ├── raw/ncbi_entrez_reference_metadata.json
│   └── processed/
│       ├── abaumannii_ncbi_cohort.csv
│       └── abaumannii_gene_presence_matrix.csv
└── results/
    ├── tables/
    │   ├── 01_cohort_metadata_summary.csv
    │   ├── 02_pangenome_abar_summary.csv
    │   ├── 02_resistance_cooccurrence_fdr.csv
    │   ├── 03_carbapenemase_lineage_distribution.csv
    │   ├── 04_naive_vs_multifeature_benchmark.csv
    │   ├── 04_efflux_porin_mic_regression.csv
    │   ├── 04_hypothesis_falsification_summary.csv
    │   └── 05_abar_cassette_coordinates.csv
    └── figures/
        ├── 02_pangenome_abar_heatmap.png
        ├── 03_carbapenemase_clones_network.png
        ├── 04_naive_baseline_vs_efflux_porin.png
        └── 05_abar_synteny_architecture.png
```

---

## 7. Quickstart & Automated Workflow Execution

### Option A: Single-Command Python Runner
```bash
cd project5-abaumannii-crab
python run_all.py
pytest tests/ -v
```

### Option B: Snakemake Workflow
```bash
cd project5-abaumannii-crab
snakemake --cores 2
```

### Option C: Nextflow DSL2 Workflow
```bash
cd project5-abaumannii-crab
nextflow run main.nf -profile standard
```

### Option D: Interactive Streamlit Dashboard
```bash
cd project5-abaumannii-crab
streamlit run app.py
```
