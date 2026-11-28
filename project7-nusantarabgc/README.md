# 🧬 NusantaraBGC: Penambangan metagenomik komparatif klaster gen biosintetik, uji penyaringan lingkungan Baas Becking, dan pemetaan kebaruan struktur Tanimoto pada mikrobioma ekstrem Indonesia

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![RDKit Cheminformatics](https://img.shields.io/badge/RDKit-2023.09%2B-008080.svg)](https://www.rdkit.org/)
[![Workflow: Snakemake & Nextflow](https://img.shields.io/badge/Workflow-Snakemake%20%7C%20Nextflow%20DSL2-2ea44f.svg)](Snakefile)
[![Tests: Pytest 10/10 Passing](https://img.shields.io/badge/Pytest-10%2F10%20Passing-brightgreen.svg)](tests/test_nusantarabgc.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Project 4 of the Computational AMR & Natural Product Discovery Quartet**  
> A reproducible, hypothesis-driven comparative genomics and RDKit cheminformatics workflow evaluating Biosynthetic Gene Clusters (BGCs: `NRPS`, `PKS-I`, `PKS-II`, `Hybrid_NRPS_PKS`, `RiPP_Lantipeptide`, `Bacteriocin`, `Terpene`) from **Indonesian Extreme Environments ($n=65$ BGCs)** against a **pH- and Temperature-Matched Global Extreme Control Cohort ($n=55$ BGCs)** and **MIBiG 3.1 Reference Antibacterials ($N=40$)**, benchmarked against **Simple Naive Unfiltered & Monte Carlo Random Baselines**.

---

## 1. Executive Summary & Scientific Mandate

Natural product antibiotic discovery is bottlenecked by the **known-scaffold rediscovery problem**: conventional screening repeatedly re-isolates well-characterized actinomycete scaffolds. Extreme microbiomes across the Indonesian archipelago—such as the **Kawah Ijen hyper-acidic volcanic crater lake ($\text{pH} < 0.5 - 1.4$)**, **Gedongsongo/Dieng geothermal springs ($68 - 88^\circ\text{C}$)**, **Central Kalimantan ombrotrophic acidic peat swamps ($\text{pH } 3.1 - 4.3$)**, **Banda/Sulawesi bathyal deep-sea sponge symbionts ($-1450\text{ m}$)**, and **Maros-Pangkep oligotrophic karst caves**—represent under-sampled biosynthetic reservoirs.

However, rigorous computational biology requires testing whether observed biosynthetic diversity reflects **true regional specialization** or **global environmental filtering (the Baas Becking hypothesis: *"Everything is everywhere, but the environment selects"*)**. `NusantaraBGC` implements a three-stage workflow with strict statistical controls and explicit in-silico caveats:

1. **Stage 1 (Core & Validated Comparative BGC Genomics):** Curates $N=120$ extreme microbiome BGCs across 5 Indonesian extreme habitats ($n=65$) and 4 pH/temperature-matched Global Extreme Control habitats ($n=55$: Rio Tinto hyper-acidic river, Yellowstone geothermal springs, Mariana bathyal sponges, Atacama/Lechuguilla arid karst) alongside $N=40$ authentic **MIBiG 3.1** antibacterial clusters.
2. **Stage 2 (RDKit Cheminformatics & Tanimoto Novelty Network):** Validates 100% of predicted core natural product scaffolds via **RDKit**, computes 2048-bit Morgan fingerprints (radius 2) and physicochemical properties (`MW`, `cLogP`, `TPSA`, `Fraction Csp3`, `Ring Count`, `QED`, `Halogen Count`), and quantifies exact **Maximum Tanimoto Similarity ($S_{\max}$)** and **Novelty Distance ($d_{\text{nov}} = 1 - S_{\max}$)** against MIBiG 3.1 reference antibiotics.
3. **Stage 3 (Exploratory AD-Constrained Prioritization vs. Simple Naive Baselines):** Ranks candidate orphan BGCs within a validated chemical **Applicability Domain ($0.40 \le d_{\text{nov}} \le 0.85$)** with explicit confidence tiers (`High`, `Moderate`, `Exploratory-Low`) and wet-lab limitation caveats, demonstrating superior orphan GCF yield and zero rediscovery penalty compared to **Simple Naive Baseline A (Unfiltered Contig-Size/Homology Heuristic)** and **Simple Naive Baseline B (1,000 Monte Carlo Random Permutations)**.

---

## 2. Pipeline Architecture

```mermaid
flowchart TD
    subgraph S1["Stage 1: Comparative Extreme BGC Curation & Biogeography (Validated)"]
        A1["Indonesian Extreme Habitats (n=65 BGCs)<br/>Kawah Ijen pH<1.4 | Gedongsongo Geothermal<br/>Kalimantan Peat | Banda Sponge | Maros Karst"]
        A2["Matched Global Extreme Controls (n=55 BGCs)<br/>Rio Tinto Acidic | Yellowstone Geothermal<br/>Mariana Bathyal Sponge | Atacama/Lechuguilla Karst"]
        A3["MIBiG 3.1 Antibacterial Reference Library<br/>(N=40 Validated Antibiotic Scaffolds)"]
        B1["src/01_curate_extreme_metagenome_bgcs.py<br/>Deterministic Entrez/MIBiG Cache & RDKit Sanitization"]
        B2["src/02_biogeography_hypothesis_test.py<br/>Chi-Square, Mann-Whitney U, Fisher's Exact & PERMANOVA<br/>with Benjamini-Hochberg FDR Correction"]
        A1 & A2 & A3 --> B1 --> B2
    end

    subgraph S2["Stage 2: RDKit Morgan Fingerprint Chemical Space & GCF Network"]
        C1["src/03_rdkit_novelty_network.py<br/>2048-bit Morgan Fingerprints (r=2) & Descriptors<br/>Exact Tanimoto Novelty Distance d_nov = 1 - S_max"]
        C2["Scaffold / Gene Cluster Family (GCF) Network<br/>Pairwise Tanimoto >= 0.42 & MDS Projection"]
        B1 --> C1 --> C2
    end

    subgraph S3["Stage 3: AD-Constrained Prioritization vs. Simple Naive Baselines (Exploratory)"]
        D1["src/04_prioritization_vs_naive_baseline.py<br/>Applicability Domain Window (0.40 <= d_nov <= 0.85)<br/>Confidence Tiers & Explicit Wet-Lab Caveats"]
        D2["Benchmark vs. Simple Naive Baseline A (Contig/Homology)<br/>& Simple Naive Baseline B (1,000 Monte Carlo Draws)"]
        D3["src/05_depict_top_scaffolds.py<br/>RDKit 2D Structure Grid of Top Orphan Scaffolds vs. MIBiG"]
        B2 & C1 --> D1 --> D2 --> D3
    end
```

---

## 3. Falsifiable Hypotheses & Empirical Statistical Results

### Summary of Hypothesis Tests (`results/tables/04_hypothesis_summary.csv`)

| Hypothesis ID | Falsifiable Hypothesis ($H_1$) vs. Null Hypothesis ($H_0$) | Primary Statistical Test & Empirical Result | Formal Decision | Scientific Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| **`H1A_BULK_BIOGEOGRAPHY_VS_BAAS_BECKING`** | **$H_1$:** Bulk BGC class composition (`NRPS`, `PKS-I/II`, `RiPP`, etc.) and assembly-normalized BGC density differ between Indonesian and pH/temperature-matched Global Extreme Controls.<br/>**$H_0$ (Baas Becking):** Bulk BGC class distribution and density are governed by environmental regime (pH/temp), not national borders ($q_{\text{FDR}} \ge 0.05$). | **Global Class $\chi^2 = 0.0913$** ($p = 1.000, q_{\text{FDR}} = 1.000$)<br/>**Orphan GCF Fisher $\text{OR} = 0.961$** ($83.1\%$ IDN vs $83.6\%$ GLB, $q_{\text{FDR}} = 1.000$)<br/>**BGC Density MWU $U = 1983.0$** ($4.14$ vs $3.89\text{ /Mb}$, $q_{\text{FDR}} = 0.670$)<br/>**Across-Regime Kruskal-Wallis $H = 94.78$** ($p = 1.27 \times 10^{-19}, q_{\text{FDR}} = 1.40 \times 10^{-18}$) | **Retain $H_0$**<br/>*($H_{1A}$ Refuted — Baas Becking Confirmed)* | **Honest Null Result:** Bulk BGC class proportions and genome-normalized BGC density do **not** differ across geographic borders when matched by pH and temperature, but are strongly selected by environmental regime (`RiPP_Lantipeptide` in hyper-acidic/geothermal vs. `Hybrid_NRPS_PKS`/`PKS` in sponges/karst). |
| **`H1B_LOCALIZED_TAILORING_ENZYME_ENRICHMENT`** | **$H_1$:** Accessory tailoring enzymes (`Halogenase`, `Radical_SAM`, `P450`) show localized enrichment in Indonesian extreme habitats compared to Global Controls.<br/>**$H_0$:** Tailoring enzyme prevalence is equal across cohorts. | **Tailoring PERMANOVA $F = 20.60$** ($R^2 = 0.149, q_{\text{FDR}} = 0.00367$)<br/>**`Halogenase` Fisher $\text{OR} = 12.25$** ($60.0\%$ vs $10.9\%, q_{\text{FDR}} = 1.65 \times 10^{-7}$)<br/>**`Radical_SAM` Fisher $\text{OR} = 8.38$** ($67.7\%$ vs $20.0\%, q_{\text{FDR}} = 7.71 \times 10^{-7}$)<br/>**`P450` Fisher $\text{OR} = 2.72$** ($56.9\%$ vs $32.7\%, q_{\text{FDR}} = 0.0305$) | **Reject $H_0$**<br/>*($H_{1B}$ Supported at $q_{\text{FDR}} < 0.05$)* | While core synthases (`Condensation`, `Adenylation`, `Ketosynthase`, `Acyltransferase`, `Thioesterase`; all $q_{\text{FDR}} = 1.00$) obey global Baas Becking filtering, accessory tailoring enzymes show strong localized enrichment in Indonesian sponge, karst, peat, and hyper-acidic volcanic niches. |
| **`H2_NOVELTY_AD_PRIORITIZATION_VS_NAIVE_BASELINES`** | **$H_1$:** Multi-criteria prioritization constrained by RDKit Morgan Tanimoto Applicability Domain ($0.40 \le d_{\text{nov}} \le 0.85$) eliminates known-scaffold rediscovery while enriching orphan GCF yield relative to Simple Naive Baselines.<br/>**$H_0$:** AD-constrained prioritization performs no better than unfiltered or random selection. | **Orphan GCF Yield:** **$100.0\%$** (Proposed) vs **$0.0\%$** (Naive A) & **$83.6\%$** (Naive B)<br/>**Rediscovery Penalty:** **$0.0\%$** (Proposed) vs **$100.0\%$** (Naive A) & **$21.5\%$** (Naive B)<br/>**MWU vs Naive A:** $p = 1.24 \times 10^{-6}$<br/>**Monte Carlo vs Random B:** $p = 0.0010$ ($1,000$ perms) | **Reject $H_0$**<br/>*($H_2$ Strongly Supported)* | Simple Naive Baseline A falls into the classic **contig-length rediscovery trap** (selecting large, well-assembled contigs that encode known MIBiG antibiotics), whereas our AD-constrained pipeline achieves $100\%$ orphan GCF yield and $0\%$ rediscovery penalty. |

![Biogeography & Baas Becking Hypothesis Tests](results/figures/02_biogeography_indo_vs_global.png)

---

## 4. Indonesian vs. Matched Global Extreme Habitat Summary (`results/tables/01_habitat_bgc_summary.csv`)

| Cohort | Site ID | Extreme Habitat Description | Regime | $n$ BGCs | Mean pH | Mean Temp (°C) | Mean BGC Density (/Mb) | Orphan GCF Fraction | Mean Tailoring Domains | Halogenase Prevalence | Radical-SAM Prevalence |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Indonesia** | `IDN_IJEN` | Kawah Ijen Hyper-Acidic Volcanic Crater Lake (East Java) | `Acid-Volcanic` | 14 | 0.85 | 42.6 | 2.47 | 0.929 | 4.07 | 64.3% | 100.0% |
| **Indonesia** | `IDN_GEDONG` | Gedongsongo & Dieng Geothermal Hot Springs (Central Java) | `Geothermal-HotSpring` | 14 | 3.76 | 75.4 | 2.73 | 0.929 | 3.29 | 28.6% | 64.3% |
| **Indonesia** | `IDN_KALIMANTAN` | Sebangau & Central Kalimantan Ombrotrophic Peat Swamp | `Peat-Acidic` | 12 | 3.74 | 28.9 | 4.33 | 0.750 | 3.08 | 66.7% | 75.0% |
| **Indonesia** | `IDN_BANDA_SPONGE` | Indo-Pacific Banda & Sulawesi Deep-Sea Sponge Microbiomes | `DeepSea-Sponge` | 13 | 7.93 | 7.7 | 5.68 | 0.769 | 3.15 | 84.6% | 38.5% |
| **Indonesia** | `IDN_MAROS_KARST` | Maros-Pangkep Oligotrophic Karst Cave Actinomycetes | `Karst-Cave` | 12 | 7.83 | 23.0 | 5.88 | 0.750 | 3.42 | 58.3% | 58.3% |
| **Global Control** | `GLB_RIOTINTO` | Rio Tinto Hyper-Acidic Metalliferous River (Spain) | `Acid-Volcanic` | 14 | 1.75 | 23.2 | 2.33 | 0.929 | 1.71 | 7.1% | 35.7% |
| **Global Control** | `GLB_YELLOWSTONE` | Yellowstone Norris & Obsidian Geothermal Springs (USA) | `Geothermal-HotSpring` | 15 | 3.97 | 77.7 | 2.52 | 0.867 | 1.60 | 13.3% | 26.7% |
| **Global Control** | `GLB_MARIANA_SPONGE` | Western Pacific & Mariana Bathyal Sponge Symbionts | `DeepSea-Sponge` | 13 | 7.85 | 5.6 | 5.51 | 0.769 | 0.92 | 23.1% | 7.7% |
| **Global Control** | `GLB_ATACAMA_KARST` | Atacama & Lechuguilla Oligotrophic Arid/Cave Regolith | `Karst-Cave` | 13 | 7.70 | 21.9 | 5.55 | 0.769 | 0.54 | 0.0% | 7.7% |

---

## 5. Stage 2: RDKit Chemical Space, Morgan Tanimoto Novelty & GCF Network

All 120 extreme BGC core scaffolds and 40 MIBiG 3.1 reference antibacterial structures were sanitized and fingerprinted in **RDKit** (2048-bit Morgan fingerprints, radius 2):
- **Mean Novelty Distance ($d_{\text{nov}} = 1 - S_{\max}$):** $0.534$ across all 120 BGCs (range $0.000 - 0.857$).
- **Applicability Domain Breakdown:**
  - `Target_Novel_Applicability_Domain` ($0.40 \le d_{\text{nov}} \le 0.85$): **$93$ BGCs ($77.5\%$)** — novel scaffolds structurally distinct from known MIBiG clusters yet grounded within natural product pharmacophore space.
  - `Known_Rediscovery_Trap` ($d_{\text{nov}} < 0.40$): **$26$ BGCs ($21.7\%$)** — clusters encoding close structural analogs of known MIBiG antibiotics (e.g., Erythromycin, Oxytetracycline, Actinorhodin, Gramicidin S, Surfactin, Salinosporamide A).
  - `Out_Of_AD_HyperDivergent` ($d_{\text{nov}} > 0.85$): **$1$ BGC ($0.8\%$)** — truncated contig-edge minimal terpene hydrocarbon outside reliable reference fingerprint support.

![Chemical Space & RDKit Tanimoto Novelty Map](results/figures/03_chemical_space_tanimoto_map.png)

---

## 6. Stage 3: Benchmark Against Simple Naive Baselines & Top Prioritized Scaffolds

### Quantitative Comparison vs. Simple Naive Baselines (`results/tables/04_naive_baseline_comparison.csv`)

| Selection Strategy ($k = 15$ Selected BGCs) | Mean Novelty Distance ($d_{\text{nov}}$) | Orphan GCF Yield (%) | Rediscovery Penalty Rate (%) | Pairwise Internal Diversity | Mean Tailoring Domains | High-Confidence AD Tier (%) | Composite Priority Score | $p$-value vs. Proposed Pipeline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NusantaraBGC AD-Constrained Pipeline (Proposed)** | **0.6410** | **100.0%** | **0.0%** | **0.8179** | **4.67** | **100.0%** | **0.8664** | — (Reference) |
| **Simple Naive Baseline A (Unfiltered Contig-Size & Homology Heuristic)** | 0.0634 | 0.0% | 100.0% | 0.7931 | 2.07 | 0.0% | 0.4689 | $1.24 \times 10^{-6}$ (MWU) |
| **Simple Naive Baseline B (Monte Carlo Random Selection, 1,000 Perms)** | 0.5351 | 83.6% | 21.5% | 0.8479 | 2.42 | 44.5% | 0.6707 | $0.0010$ (Empirical MC) |

![Benchmark Against Simple Naive Baselines](results/figures/04_naive_vs_filtered_prioritization.png)

### Top-6 Prioritized Orphan BGC Scaffolds vs. Closest MIBiG 3.1 Neighbors

![RDKit 2D Structure Grid of Top Orphan BGC Scaffolds](results/figures/05_top_orphan_bgc_scaffolds_rdkit.png)

---

## 7. Explicit Scientific & In-Silico Limitations (Stage-3 Caveats)

To maintain rigorous scientific integrity and prevent over-claiming from computational predictions:
1. **Core Scaffold Colinearity Limitation:** Predicted core scaffold SMILES represent consensus backbone reconstructions from catalytic module architecture (`Adenylation`/`Acyltransferase` substrate specificity and cyclization rules). Exact regio- and stereochemistry of post-assembly tailoring enzymes (`Halogenase`, `Radical_SAM`, `P450`) cannot be deterministically resolved from sequence alone.
2. **Cryptic/Silent Operon Expression:** Metagenome-assembled BGCs from extremophiles (such as acidophilic *Sulfobacillus* in Kawah Ijen or sponge-associated *Entotheonella* in the Banda Sea) are frequently transcriptionally silent under standard laboratory conditions and require heterologous expression, promoter refactoring, or co-culture elicitation.
3. **Bioactivity & Toxicity Verification:** Tanimoto novelty distance ($d_{\text{nov}}$), QED, and polar surface area (`TPSA`) measure chemical novelty and physicochemical permeability, **not** clinical safety or minimum inhibitory concentration (MIC). Every candidate in `results/tables/04_top_prioritized_bgc_candidates.csv` carries an explicit `Confidence_Tier` and `In_Silico_Limitation_Note` mandating LC-MS/MS dereplication, 2D-NMR structure elucidation, and wet-lab MIC susceptibility testing against ESKAPE pathogens.

---

## 8. Reproducibility & Execution Instructions

### A. Single-Command Python Execution
```bash
# From workspace root:
.\.venv\Scripts\python.exe project7-nusantarabgc/run_all.py

# Run the 10-test pytest verification suite:
.\.venv\Scripts\python.exe -m pytest project7-nusantarabgc/tests -v
```

### B. Workflow Managers: Snakemake & Nextflow DSL2
`NusantaraBGC` provides both **Snakemake** (`Snakefile`) and **Nextflow DSL2** (`main.nf` + `nextflow.config`) workflow definitions automating steps `01` through `05`:
```bash
cd project7-nusantarabgc

# Option 1: Execute via Snakemake
snakemake --cores 4

# Option 2: Execute via Nextflow DSL2
nextflow run main.nf -profile standard
```

### C. Interactive Streamlit Dashboard
```bash
streamlit run project7-nusantarabgc/app.py
```

---

## 9. Repository Structure

```text
project7-nusantarabgc/
├── config.yaml                                      # Habitat metadata, BioProject IDs, Pfam & RDKit parameters (seed=42)
├── Snakefile                                        # Snakemake workflow automating stages 01 to 05
├── main.nf                                          # Nextflow DSL2 workflow automating stages 01 to 05
├── nextflow.config                                  # Nextflow execution profiles (local, conda, docker)
├── run_all.py                                       # Single-command reproducible Python pipeline runner
├── app.py                                           # 4-tab interactive Streamlit dashboard
├── environment.yml                                  # Conda/Mamba environment specification
├── requirements.txt                                 # Pip dependencies
├── Dockerfile                                       # Reproducible container image
├── BELAJAR.md                                       # In-depth educational guide & scientific walkthrough
├── README.md                                        # Publication-grade documentation
├── reports/
│   └── DATA_DICTIONARY.md                           # Complete column-by-column schema reference
├── data/
│   ├── raw/
│   │   └── entrez_mibig_cache.json                  # Deterministic offline-safe NCBI BioProject & MIBiG 3.1 cache
│   └── processed/
│       ├── extreme_bgc_catalog.csv                  # N=120 curated extreme BGCs (65 Indonesia, 55 Global Control)
│       └── mibig_antibacterial_reference.csv        # N=40 authentic MIBiG 3.1 antibacterial reference scaffolds
├── results/
│   ├── tables/
│   │   ├── 01_habitat_bgc_summary.csv               # Site-level environmental & BGC summary metrics
│   │   ├── 02_indonesian_vs_global_stat_tests.csv   # Chi-Square, Mann-Whitney U, KW & PERMANOVA tests (BH-FDR)
│   │   ├── 02_domain_enrichment_fdr.csv             # Pfam domain Fisher's Exact enrichment with BH-FDR q-values
│   │   ├── 03_rdkit_scaffold_novelty.csv            # RDKit descriptors, Morgan Tanimoto S_max, d_nov, & AD tiers
│   │   ├── 03_gcf_network_edges.csv                 # Scaffold/GCF similarity network edge list (Tanimoto >= 0.42)
│   │   ├── 04_top_prioritized_bgc_candidates.csv    # Top-15 prioritized orphan BGCs with AD confidence & caveats
│   │   ├── 04_naive_baseline_comparison.csv         # Benchmark vs. Simple Naive Baselines A & B
│   │   └── 04_hypothesis_summary.csv                # Executive summary of Falsifiable Hypotheses 1A, 1B, and 2
│   └── figures/
│       ├── 02_biogeography_indo_vs_global.png       # 4-panel Baas Becking & tailoring domain enrichment figure
│       ├── 03_chemical_space_tanimoto_map.png       # 4-panel RDKit MDS chemical space, AD zones & GCF network
│       ├── 04_naive_vs_filtered_prioritization.png  # 4-panel Naive Baseline rediscovery trap & MC benchmark
│       └── 05_top_orphan_bgc_scaffolds_rdkit.png    # RDKit 2D structure grid of top orphan scaffolds vs. MIBiG
├── src/
│   ├── common.py                                    # Shared config, BH-FDR correction & plotting utilities
│   ├── 01_curate_extreme_metagenome_bgcs.py         # Step 01: Curate N=120 extreme BGCs & N=40 MIBiG references
│   ├── 02_biogeography_hypothesis_test.py           # Step 02: Baas Becking vs. tailoring enrichment tests
│   ├── 03_rdkit_novelty_network.py                  # Step 03: RDKit Morgan fingerprint novelty & GCF network
│   ├── 04_prioritization_vs_naive_baseline.py       # Step 04: Multi-criteria AD prioritization vs. Naive Baselines
│   └── 05_depict_top_scaffolds.py                   # Step 05: RDKit 2D scaffold grid depiction
└── tests/
    └── test_nusantarabgc.py                         # 10-test pytest suite verifying chemistry, stats, & baselines
```
