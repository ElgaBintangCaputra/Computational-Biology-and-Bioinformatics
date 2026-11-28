# Data Dictionary: *Acinetobacter baumannii* (CRAB) Comparative Pangenomics & AbaR Architecture

## 1. `data/processed/abaumannii_ncbi_cohort.csv` ($N = 60$ Genomes)

| Column | Type | Description |
| :--- | :--- | :--- |
| `strain_id` | `string` | Unique strain identifier (e.g., `AYE`, `ACICU`, `ATCC_17978`, `AB5075-UW`, `MDR-ZJ06`, `MDR-TJ`, `TCDC-AB0715`, `CRAB-IC2-001`) |
| `ncbi_accession` | `string` | NCBI GenBank / RefSeq nucleotide accession (`CU459141.1`, `CP000863.1`, etc.) |
| `biosample` | `string` | NCBI BioSample accession (`SAMEA...` / `SAMN...`) |
| `clone_lineage` | `string` | International Clone assignment (`IC2`, `IC1`, `IC3`, `Regional_ST25`, `Regional_ST79`, `Regional_ST85`, `Non-IC`) |
| `mlst_pasteur` | `string` | Pasteur 7-locus MLST sequence type (`ST2`, `ST1`, `ST3`, `ST25`, `ST79`, `ST85`, `ST437`, `ST10`, `ST32`, `ST52`) |
| `country` | `string` | Country of clinical isolation |
| `region` | `string` | Macro-geographic region (`Southeast Asia`, `East Asia`, `South Asia`, `Southern Europe`, `Western Europe`, `North America`, `South America`) |
| `collection_year` | `int` | Year of isolate collection (1951–2024) |
| `isolation_source` | `string` | Clinical anatomical source (`ICU_Ventilator_BAL`, `ICU_Bloodstream`, `Wound_Osteomyelitis`, `ICU_CSF`, etc.) |
| `genome_length_bp` | `int` | Total chromosome/assembly length in base pairs |
| `gc_percent` | `float` | Genomic GC content percentage (~38.9%–39.2%) |
| `total_cds` | `int` | Total predicted protein-coding sequences (CDS) |
| `core_genes` | `int` | Core orthologous gene clusters shared across *A. baumannii* (~2,800–2,830 CDS) |
| `accessory_genes` | `int` | Strain-variable accessory CDS count (expanded by AbaR/AbGRI islands and prophages) |
| `comM_disrupted` | `int (0/1)` | `1` if chromosomal `comM` ATPase hotspot is split by an AbaR/AbGRI resistance island; `0` if intact |
| `abar_island_type` | `string` | Structural family of the `comM`-integrated island (`AbGRI1`, `AbaR1`, `AbaR4`, `AbaR3`, `AbaR2`, `Intact_comM`) |
| `abgri2_island_present` | `int (0/1)` | `1` if secondary `IS26`-flanked `AbGRI2` island (`armA` + Class 1 integron) is present |
| `any_acquired_carbapenemase` | `int (0/1)` | `1` if isolate carries `blaOXA-23`, `blaOXA-24_40`, `blaOXA-58`, or `blaNDM-1` |
| `meropenem_log2_mic` | `float` | Quantitative $\log_2(\text{MIC}_{\text{MEM}}\ [\mu\text{g/mL}])$ |
| `meropenem_mic_ug_ml` | `float` | Two-fold dilution Meropenem MIC in $\mu\text{g/mL}$ (0.5 to 128 $\mu\text{g/mL}$) |
| `imipenem_mic_ug_ml` | `float` | Two-fold dilution Imipenem MIC in $\mu\text{g/mL}$ |
| `crab_resistant_binary` | `int (0/1)` | CLSI M100 binary CRAB phenotype (`1` if Meropenem MIC $\ge 8\ \mu\text{g/mL}$, else `0`) |
| `high_level_crab_32ug` | `int (0/1)` | High-level carbapenem resistance (`1` if Meropenem MIC $\ge 32\ \mu\text{g/mL}$, else `0`) |
| `metadata_source` | `string` | Provenance flag (`ncbi_entrez_live`, `ncbi_cached_reference`, or `ncbi_curated_surveillance`) |

---

## 2. `data/processed/abaumannii_gene_presence_matrix.csv` (22 Genetic Markers)

| Marker Column | Functional Category | Biological Role & Mobilization Vehicle |
| :--- | :--- | :--- |
| `blaOXA-23` | Acquired Class D Carbapenemase | Dominant CRAB carbapenemase globally; mobilized by `ISAba1` composite transposons (`Tn2006`, `Tn2008`, `Tn2009`) |
| `blaOXA-24_40` | Acquired Class D Carbapenemase | Plasmid/chromosomal OXA-24/40 carbapenemase flanked by XerC/XerD recombination sites (`ST3`, `ST79`) |
| `blaOXA-58` | Acquired Class D Carbapenemase | `ISAba3`-flanked OXA-58 carbapenemase (early European IC2 `ACICU` and sporadic strains) |
| `blaNDM-1` | Acquired Class B Metallo-$\beta$-Lactamase | High-level pan-$\beta$-lactamase mobilized by `Tn125` (`ISAba125`); confers MIC $\ge 64\ \mu\text{g/mL}$ |
| `blaOXA-51_ISAba1` | Intrinsic Class D + Promoter IS | Intrinsic chromosomal `blaOXA-51-like` overexpressed via upstream `ISAba1` insertion |
| `ISAba1` | Insertion Sequence | 1.2 kb IS4-family element supplying strong outward `-35`/`-10` promoter driving `blaOXA-23` and `blaOXA-51` |
| `Tn2006` | Composite Transposon | 4.8 kb transposon with two inverted `ISAba1` copies flanking `blaOXA-23` (`AbaR4` / `AbGRI1`) |
| `Tn2008` | Single-IS Transposon Unit | Single upstream `ISAba1` adjacent to `blaOXA-23` |
| `Tn2009` | Composite Transposon | East Asian IC2-associated transposon with two direct-repeat `ISAba1` copies flanking `blaOXA-23` (`MDR-ZJ06`, `MDR-TJ`) |
| `ISAba125` | Insertion Sequence | IS30-family insertion sequence upstream of `blaNDM-1` and `aphA6` |
| `armA` | 16S rRNA Methyltransferase | Confers high-level pan-aminoglycoside resistance (amikacin, gentamicin, tobramycin); carried on `AbGRI2` |
| `aphA6` | Aminoglycoside Phosphotransferase | `APH(3')-VIa` conferring amikacin resistance (`TnaphA6` / `ISAba125`-flanked) |
| `aacC1` | Class 1 Integron Cassette | `AAC(3)-Ia` gentamicin acetyltransferase within `AbaR1`/`AbaR3`/`AbGRI2` Class 1 integrons |
| `aadA1` | Class 1 Integron Cassette | `ANT(3'')-Ia` streptomycin/spectinomycin adenylyltransferase co-located with `aacC1` and `sul1` |
| `strA_strB` | Aminoglycoside Phosphotransferases | Linked `aph(3'')-Ib` / `aph(6)-Id` streptomycin resistance genes on `AbGRI1` and `AbaR1` |
| `sul1` | Sulfonamide Resistance | Dihydropteroate synthase at $3'$ conserved segment of Class 1 integrons (`qacE\Delta 1-sul1`) |
| `sul2` | Sulfonamide Resistance | `CR2`-linked dihydropteroate synthase characteristic of `AbGRI1` (`Tn6022\Delta-strAB-tetB-CR2-sul2`) |
| `tetB` | Tetracycline MFS Efflux | `tetA(B)-tetR(B)` tetracycline resistance determinant carried on `AbGRI1` and `AbaR1` |
| `pmrB_mut` | Two-Component Sensor Kinase | Point mutations in `PmrAB` driving phosphoethanolamine lipid A modification (colistin heteroresistance/resistance) |
| `lpxACD_wt` | Lipid A Biosynthesis | Intact `lpxA/lpxC/lpxD` LPS biosynthesis pathway |
| `carO_disrupted` | Outer Membrane Channel | `ISAba1`/`ISAba10` insertion or frameshift disrupting the CarO carbapenem/ornithine influx channel |
| `adeRS_mut` | RND Efflux Two-Component Regulator | Activating mutations in `AdeRS` causing constitutive overexpression of the `AdeABC` RND multidrug efflux pump |
| `adeN_mut` | TetR-Family Efflux Repressor | Inactivating truncation in `AdeN` derepressing the `AdeIJK` RND efflux pump |
