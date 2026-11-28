# NusantaraBGC Data Dictionary & Schema Reference

This document defines every schema, column, statistical metric, and chemical descriptor across all processed datasets and result tables in `project7-nusantarabgc`.

---

## 1. `data/processed/extreme_bgc_catalog.csv` ($N = 120$ BGCs)

| Column Name | Type | Units / Domain | Description |
| :--- | :--- | :--- | :--- |
| `bgc_id` | `string` | `NUSBGC_001`..`065`, `GLBBGC_001`..`055` | Unique identifier for each Biosynthetic Gene Cluster (BGC). |
| `site_id` | `string` | 9 site codes | Habitat sampling site code (`IDN_IJEN`, `IDN_GEDONG`, `IDN_KALIMANTAN`, `IDN_BANDA_SPONGE`, `IDN_MAROS_KARST`, `GLB_RIOTINTO`, `GLB_YELLOWSTONE`, `GLB_MARIANA_SPONGE`, `GLB_ATACAMA_KARST`). |
| `site_name` | `string` | Text | Full geographical and ecological description of the sampling site. |
| `region_group` | `string` | `Indonesia` \| `Global_Control` | Primary biogeographic comparison cohort ($n=65$ Indonesian vs. $n=55$ Global Extreme Control). |
| `habitat_regime` | `string` | 5 regimes | Extreme environmental regime (`Acid-Volcanic`, `Geothermal-HotSpring`, `Peat-Acidic`, `DeepSea-Sponge`, `Karst-Cave`). |
| `bioproject_accession` | `string` | NCBI/ENA BioProject | Public metagenomic / extremophile genome BioProject accession reference. |
| `assembly_accession` | `string` | Assembly ID | Metagenome-Assembled Genome (MAG) or isolate assembly identifier. |
| `host_taxon` | `string` | Taxonomy | Assigned prokaryotic host lineage (e.g., *Sulfobacillus*, *Candidatus Entotheonella*, *Streptomyces*). |
| `ph` | `float` | pH units ($0.31 - 8.35$) | Measured environmental pH at sampling site. |
| `temperature_c` | `float` | °C ($2.1 - 88.5$) | Measured environmental temperature in degrees Celsius. |
| `elevation_or_depth_m` | `int` | meters ($-2400$ to $+2386$) | Elevation above sea level (positive) or bathyal ocean depth (negative). |
| `assembly_length_kb` | `float` | kilobases (kb) | Total assembly size of the host MAG or isolate genome. |
| `contig_length_kb` | `float` | kilobases (kb) | Length of the contig harboring the BGC. |
| `bgc_length_kb` | `float` | kilobases (kb) | Length of the delineated BGC region. |
| `bgc_density_per_mb` | `float` | BGCs / Mb | Assembly-normalized BGC density across the host genome/MAG. |
| `completeness` | `string` | `Complete` \| `Partial_Contig_Edge` | Whether the cluster is bounded by non-biosynthetic flanking genes or truncated at a contig boundary. |
| `bgc_class` | `string` | 7 canonical classes | Biosynthetic class (`NRPS`, `PKS-I`, `PKS-II`, `Hybrid_NRPS_PKS`, `RiPP_Lantipeptide`, `Bacteriocin`, `Terpene`). |
| `Condensation` .. `Halogenase` | `int` | Count ($\ge 0$) | Copy counts of 9 key Pfam catalytic and tailoring domains (`Condensation`, `Adenylation`, `Ketosynthase`, `Acyltransferase`, `Thioesterase`, `Radical_SAM`, `LanC_like`, `P450`, `Halogenase`). |
| `tailoring_domain_count` | `int` | Count ($\ge 0$) | Sum of accessory tailoring enzymes (`Radical_SAM + LanC_like + P450 + Halogenase`). |
| `domain_architecture_str` | `string` | `Domain:Count;...` | Compact domain string summary. |
| `gcf_id` | `string` | `GCF_*` | Gene Cluster Family (GCF) assignment identifier. |
| `gcf_similarity_score` | `float` | $[0, 1]$ | Sequence/architecture similarity score to closest known reference cluster. |
| `is_orphan_gcf` | `bool` | `True` \| `False` | `True` if cluster lacks high-similarity match to known MIBiG reference GCFs. |
| `predicted_scaffold_name` | `string` | Chemical family name | Curated/reconstructed core natural product scaffold family. |
| `core_scaffold_smiles` | `string` | Canonical SMILES | RDKit-sanitized canonical SMILES of the predicted core scaffold. |

---

## 2. `data/processed/mibig_antibacterial_reference.csv` ($N = 40$ Reference Clusters)

| Column Name | Type | Description |
| :--- | :--- | :--- |
| `mibig_id` | `string` | Authentic MIBiG 3.1 accession (`BGC0000002` to `BGC0001153`). |
| `compound_name` | `string` | Experimentally validated antibacterial natural product name (e.g., Erythromycin A, Vancomycin, Daptomycin, Platensimycin, Abyssomicin C, Salinosporamide A). |
| `bgc_class` | `string` | Canonical BGC biosynthetic class. |
| `producer_taxon` | `string` | Validated producing organism. |
| `target_spectrum` | `string` | Antibacterial mechanism of action and target spectrum. |
| `canonical_smiles` | `string` | RDKit-standardized canonical SMILES string. |

---

## 3. `results/tables/02_indonesian_vs_global_stat_tests.csv` & `02_domain_enrichment_fdr.csv`

| Column Name | Type | Description |
| :--- | :--- | :--- |
| `test_id` / `pfam_domain` | `string` | Identifier of the hypothesis test or Pfam domain. |
| `statistical_test` | `string` | Exact statistical test executed (`Chi-Square`, `Fisher's Exact`, `Mann-Whitney U`, `Kruskal-Wallis`, `PERMANOVA Bray-Curtis`). |
| `effect_size` | `float` | Effect size (`Cramer_V`, `Odds_Ratio`, `Mean_Difference`, `Eta_Squared_H`, `PERMANOVA_R2`). |
| `p_value` | `float` | Raw two-sided $p$-value. |
| `q_value_fdr` | `float` | Benjamini-Hochberg False Discovery Rate (FDR) adjusted $q$-value. |
| `significant_fdr_005` | `bool` | `True` if $q_{\text{FDR}} < 0.05$. |
| `scientific_conclusion` | `string` | Formal decision (`Reject H0` vs. `Retain H0 / Supports Baas Becking Filtering`). |

---

## 4. `results/tables/03_rdkit_scaffold_novelty.csv` & `04_top_prioritized_bgc_candidates.csv`

| Column Name | Type | Units / Domain | Description |
| :--- | :--- | :--- | :--- |
| `mol_weight` | `float` | Daltons (Da) | Exact RDKit molecular weight (`Descriptors.MolWt`). |
| `clogp` | `float` | $\log_{10} P_{\text{oct/wat}}$ | Wildman-Crippen lipophilicity (`Descriptors.MolLogP`). |
| `tpsa` | `float` | $\text{\AA}^2$ | Topological Polar Surface Area (`Descriptors.TPSA`). |
| `fraction_csp3` | `float` | $[0, 1]$ | Fraction of $sp^3$-hybridized carbons measuring 3D architectural saturation. |
| `qed_score` | `float` | $[0, 1]$ | Bickerton Quantitative Estimate of Drug-likeness (`QED.qed`). |
| `halogen_atom_count` | `int` | Count | Number of covalently bound Cl/Br/F/I atoms in the core scaffold. |
| `max_tanimoto_mibig` | `float` | $S_{\max} \in [0, 1]$ | Maximum 2048-bit Morgan fingerprint (radius 2) Tanimoto similarity against the 40 MIBiG 3.1 reference antibiotics. |
| `novelty_distance` | `float` | $d_{\text{nov}} = 1 - S_{\max}$ | Tanimoto chemical novelty distance from the closest known MIBiG antibiotic. |
| `novelty_regime` | `string` | 3 AD zones | `Known_Rediscovery_Trap` ($d_{\text{nov}} < 0.40$), `Target_Novel_Applicability_Domain` ($0.40 \le d_{\text{nov}} \le 0.85$), or `Out_Of_AD_HyperDivergent` ($d_{\text{nov}} > 0.85$). |
| `prioritization_score` | `float` | $[0, 1]$ | Stage-3 composite prioritization score ($0.35 \times \text{NoveltyWindow} + 0.25 \times \text{Tailoring} + 0.25 \times \text{Pharmacophore} + 0.15 \times \text{Completeness}$). |
| `Confidence_Tier` | `string` | `High` \| `Moderate` \| `Exploratory-Low` | Applicability Domain (AD) confidence tier. |
| `In_Silico_Limitation_Note` | `string` | Caveat text | Explicit wet-lab limitation note required before bioactivity interpretation. |
