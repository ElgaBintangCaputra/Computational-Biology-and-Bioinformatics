# 🛡️ OmniLyse: Pemodelan genetika populasi stokastik terhadap resistensi silang pleiotropik selubung sel dan transfer gen horizontal `vanA` pada regimen terapi multi-mekanisme Gram-positif

[![Scope: Gram-Positive AMR Population Genetics](https://img.shields.io/badge/Scope-Gram--Positive_MRSA%2FVISA%2FVRSA_%26_VRE-2ca02c)](#1-strict-scope--safety-boundary)
[![Methodology: Stochastic & PK/PD ODE Modeling](https://img.shields.io/badge/Methodology-Stochastic_Tau--Leaping_%26_PK%2FPD_ODEs-1f77b4)](#3-mathematical-escape-probability-framework)
[![Tests: 9/9 Pytest Passing](https://img.shields.io/badge/Pytest-9%2F9_Passing-brightgreen)](#7-reproducibility--verification)

---

## 1. Strict Scope & Safety Boundary

- **Purely Mathematical & Stochastic Population/Evolutionary Modeling Only:** This repository contains **zero** *de novo* molecular structure generation, **zero** peptide sequence engineering, **zero** SMILES strings, and **zero** chemical synthesis recipes.
- **Explicit Gram-Positive Biological Boundary:** All biophysical and population-genetic parameters are strictly restricted to **Gram-Positive Bacteria** — specifically ***Staphylococcus aureus* (MRSA / VISA / VRSA)** and ***Enterococcus faecium* (`vanA`/`vanB` VRE)** — where the nascent peptidoglycan mesh and membrane-anchored **Lipid II** precursor are directly accessible at the cell surface and division septum without a Gram-negative outer membrane (LPS) barrier.
- **Scientific Framing:** Rather than claiming an impossible "zero-resistance miracle drug," we formulate and test a **"Resistance-Suppressing Multi-Mechanism Regimen"** (combining a non-protein **Lipid II pyrophosphate-sugar cage binder** with an orthogonal **catalytic peptidoglycan endolysin**), explicitly **refuting** the naive $10^{-27}$ independent-mutation multiplication fallacy and mapping the exact failure boundaries where pleiotropic cell-envelope remodeling collapses multi-target suppression.

---

## 2. Critique of the Naive $10^{-27}$ Independent-Mutation Fallacy

A widespread fallacy in multi-target antimicrobial proposals asserts that if single-locus point mutations arise at rate $\mu_i = 10^{-9}$ per cell division, a three-mechanism regimen ($k=3$) will encounter resistance at the product rate:

$$\mu_{\text{naive,indep}} = \prod_{i=1}^3 \mu_i = (10^{-9})^3 = 10^{-27}\text{ per cell division}$$

This calculation fails by **15 to 21 orders of magnitude** in real clinical infections because it assumes:
1. **Zero Pleiotropic Cross-Resistance ($\rho = 0$):** In Gram-positive cocci, single regulatory or cell-envelope mutations — such as **`mprF`** (lysyl-phosphatidylglycerol outer-leaflet surface charge reversal), **`dltABCD`** (teichoic acid D-alanylation), or **`walKR` / `vraSR` / `graSR`** (VISA cell-wall thickening with uncrosslinked peptidoglycan decoy traps) — simultaneously reduce the local concentration and surface binding of multiple cationic or cell-wall-active agents ($\rho > 0$).
2. **Zero Horizontal Gene Transfer ($\gamma_{\text{HGT}} = 0$):** In polymicrobial reservoirs (gut lumen, chronic wounds, indwelling device biofilms), bacteria acquire preformed multi-gene resistance operons (such as the **`vanA` Tn1546 transposon**) via conjugation at rates $\gamma_{\text{HGT}} \in [10^{-11}, 10^{-6}]$ per cell division without evolving sequential point mutations.

---

## 3. Mathematical Escape Probability Framework (`src/01_escape_probability_framework.py`)

Across cumulative bacterial cell divisions $N_{\text{cum}} = \alpha_{\text{turnover}} N_0$ (with $\alpha_{\text{turnover}} = 3.5$ and initial clinical burden $N_0 \in [10^5, 10^{11}]$ CFU), we compare three exact mathematical models:

### 3.1. Simple Naive Baseline 1: Single-Target Monotherapy (Luria-Delbrück / Moran)
$$P_{\text{naive,1}}(N_{\text{cum}}) = 1 - \exp\left(-N_{\text{cum}} \mu_1\right)$$

### 3.2. Simple Naive Baseline 2: Independent Multi-Target Multiplication Model ($10^{-27}$ Myth)
$$P_{\text{naive,indep}}(N_{\text{cum}}) = 1 - \exp\left(-N_{\text{cum}} \prod_{i=1}^k \mu_i\right)$$

### 3.3. Realistic Correlated + HGT Escape Model (Our Contribution)
$$P_{\text{escape}}(N_{\text{cum}}, \rho, \gamma_{\text{HGT}}, c_{\text{mut}}) = 1 - \exp\left(-N_{\text{cum}} \cdot \left[\mu_{\text{indep}}(k, \rho) + \mu_{\text{pleio}}(\rho, c_{\text{mut}}) + \gamma_{\text{HGT,eff}}(\gamma_{\text{HGT}}, I_{\text{reservoir}}, c_{\text{mut}})\right]\right)$$

where:
- $\mu_{\text{indep}}(k, \rho) = \left(\prod_{i=1}^k \mu_i\right)^{1 - \rho}$ recovers $\prod_{i=1}^k \mu_i = 10^{-27}$ at $\rho = 0$.
- $\mu_{\text{pleio}}(\rho, c_{\text{mut}}) = \mu_{\text{pleio,base}} \cdot \rho^{2.0} \cdot \exp(-6.5\, c_{\text{mut}})$ captures pleiotropic cell-envelope cross-protection attenuated by the metabolic fitness penalty $c_{\text{mut}} \in [0, 1)$.
- $\gamma_{\text{HGT,eff}} = \gamma_{\text{HGT}} \cdot I_{\text{reservoir}} \cdot \exp(-1.5\, c_{\text{mut}})$ captures horizontal acquisition of preformed resistance cassettes when the molecular target is vulnerable to mobile modification ($I_{\text{reservoir}} > 0$).

| Regimen / Evolutionary Model | Inoculum $N_0$ (CFU) | Correlation $\rho$ | HGT Rate $\gamma_{\text{HGT}}$ ($\text{div}^{-1}$) | Fitness Cost $c_{\text{mut}}$ | Effective Rate $\lambda_{\text{eff}}$ ($\text{div}^{-1}$) | 30-Day Escape Probability $P_{\text{escape}}$ | Inflation Over Naive $10^{-27}$ Myth |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Naive Baseline 1:** Single-Target Monotherapy | $10^9$ | $0.00$ | $0$ | $0.02$ | $1.00 \times 10^{-9}$ | **$96.98\%$** | $2.77 \times 10^{17}\times$ |
| **Naive Baseline 2:** Independent 3-Target Myth | $10^9$ | $0.00$ | $0$ | $0.00$ | $1.00 \times 10^{-27}$ | **$3.50 \times 10^{-18}$** | $1.00\times$ (Baseline Myth) |
| **Realistic Glycopeptide** in Polymicrobial `vanA` HGT Reservoir | $10^9$ | $0.10$ | $2.5 \times 10^{-8}$ | $0.06$ | $2.29 \times 10^{-8}$ | **$100.0\%$** | $2.86 \times 10^{17}\times$ |
| **Realistic Pleiotropic VISA-like Envelope** (*mprF*/*walKR*) | $10^9$ | $0.15$ | $1.0 \times 10^{-10}$ | $0.15$ | $2.50 \times 10^{-10}$ | **$58.27\%$** | $1.66 \times 10^{17}\times$ |
| **Realistic Dual Pyrophosphate-Binder + Endolysin** (`vanA`-invariant) | $10^9$ | $0.02$ | $0$ | $0.34$ | $8.78 \times 10^{-13}$ | **$0.31\%$** | $8.77 \times 10^{14}\times$ |

![Figure 1: Naive vs Correlated Escape Curves](results/figures/01_naive_vs_correlated_escape_curves.png)

---

## 4. Lipid II Evolutionary Escape Routes: `vanA` HGT vs. Pyrophosphate + Endolysin (`src/02_lipid2_vana_hgt_dynamics.py`)

We simulate $M = 500$ stochastic tau-leaping bacterial population trajectories over 30 days ($N_0 = 10^8$ CFU) across two distinct biochemical targeting routes on Gram-positive **Lipid II**:

1. **Route A (D-Ala-D-Ala Terminal Binders — Vancomycin / Glycopeptide Class):**  
   Binds the C-terminal D-Ala-D-Ala dipeptide via 5 hydrogen bonds. Horizontal acquisition of the **`vanA` operon** remodels the stem terminus to **D-Ala-D-Lac**, removing the central amide NH hydrogen bond donor and inducing lone-pair electrostatic repulsion — a **$1,000\times$ loss in binding affinity** with minimal basal fitness cost ($c = 0.06$ due to VanRS inducible regulation).
2. **Route B (Lipid II Pyrophosphate-MurNAc Cage Binder + Catalytic Endolysin Dual Regimen):**  
   Coordinates the non-peptidic **pyrophosphate-MurNAc linkage** of Lipid II while the catalytic endolysin cleaves conserved peptidoglycan crossbridges. Because `vanA` D-Ala-D-Lac substitution does not alter the pyrophosphate group ($1.05\times$ affinity ratio), **Route B is structurally invariant to `vanA` HGT** ($\gamma_{\text{HGT,vanA}} = 0$). Escape is restricted to rare, high-cost pleiotropic envelope decoy/autolytic remodeling ($c = 0.34$).

| Simulated Regimen ($M=500$ Replicates, $N_0=10^8$ CFU) | Target Chemistry | `vanA` Affinity Loss | Fitness Cost $c$ | 30-Day Clearance Probability | 30-Day Escape Probability | Median Time to Escape $\tau_{50}$ (Days) |
|---|---|---:|---:|---:|---:|---:|
| **Single-Target Monotherapy** (*rpoB*/*gyrA*) | Single Protein Active Site | $1.0\times$ | $0.03$ | $0.0\%$ | $100.0\%$ | **1.05 d** |
| **Route A1:** Vancomycin (Polymicrobial `vanA` HGT Reservoir) | Lipid II C-terminal D-Ala-D-Ala | **$1,000\times$** | $0.06$ | $0.0\%$ | $100.0\%$ | **1.15 d** |
| **Route A2:** Vancomycin (Low-HGT / Stepwise VISA Thickening) | Lipid II C-terminal D-Ala-D-Ala | **$1,000\times$** | $0.15$ | $0.0\%$ | $100.0\%$ | **1.65 d** |
| **Route B1:** Lipid II Pyrophosphate-Binder Single Agent | Lipid II Pyrophosphate-MurNAc Cage | **$1.05\times$** | $0.18$ | $7.2\%$ | $92.8\%$ | **2.20 d** |
| **Route B2:** Dual Pyrophosphate-Binder + Catalytic Endolysin | Pyrophosphate Cage + PG Crossbridge | **$1.05\times$** | **$0.34$** | **$99.8\%$** | **$0.2\%$** | **$>30.0\text{ d}$ (Right-Censored)** |

![Figure 2: Stochastic Clearance vs Escape Time](results/figures/02_stochastic_clearance_vs_escape_time.png)

---

## 5. Explicit Falsifiable Hypothesis ($H_0$ vs. $H_1$) & Failure Boundary Detection (`src/03_falsifiable_hypothesis_regime_test.py`)

### Falsifiable Hypothesis ($H_1$)
> *"A dual-mechanism resistance-suppressing regimen (Lipid II pyrophosphate binder + orthogonal catalytic endolysin) maintains a $\ge 100$-fold lower 30-day resistance emergence probability than standard two-drug combination therapy across clinically relevant bacterial burdens ($N_0 \le 10^{10}$ CFU), with absolute $P_{\text{escape}} \le 5\%$."*

### Falsification Criterion & Failure Boundary $(\rho^*, \gamma^*, N_0^*)$
We sweep across pleiotropic envelope correlation $\rho \in [0, 0.50]$, HGT rate $\gamma_{\text{HGT}} \in [0, 10^{-6}]$, and metabolic fitness cost $c \in [0.02, 0.42]$. We explicitly identify the **Failure Regimes (`S4`–`S6`)** where $H_1$ is **FALSIFIED**:

| Scenario ID | Clinical Gram-Positive Scenario | Burden $N_0$ (CFU) | Correlation $\rho$ | Fitness Cost $c$ | $P_{\text{escape}}$ (Std 2-Drug) | $P_{\text{escape}}$ (Dual Pyro+Endo) | Fold-Suppression Ratio | Verdict ($H_0$ vs $H_1$) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`S1`** | Moderate MRSA Bacteremia (Orthogonal Envelope) | $10^7$ | $0.02$ | $0.34$ | $6.84 \times 10^{-2}$ | $3.07 \times 10^{-5}$ | **$2,225\times$** | **`H1_SUPPORTED`** |
| **`S2`** | High-Burden Vegetative Endocarditis | $10^9$ | $0.03$ | $0.34$ | $9.99 \times 10^{-1}$ | $7.10 \times 10^{-3}$ | **$141\times$** | **`H1_SUPPORTED`** |
| **`S3`** | Polymicrobial VRE Wound (`vanA` HGT Reservoir) | $10^8$ | $0.06$ | $0.34$ | $9.62 \times 10^{-1}$ | $4.85 \times 10^{-3}$ | **$198\times$** | **`H1_SUPPORTED`** |
| **`S4`** | **VISA Pre-Thickened *walKR/mprF* Cross-Protection** | $10^9$ | **$0.25$** | **$0.15$** | $9.99 \times 10^{-1}$ | **$8.09 \times 10^{-1}$** | **$1.24\times$** | **`H1_FALSIFIED` (Failure Regime)** |
| **`S5`** | **Undrained Hyper-Dense Abscess (Compensated Mutant)** | **$10^{10}$** | **$0.20$** | **$0.08$** | $1.00$ | **$1.00$** | **$1.00\times$** | **`H1_FALSIFIED` (Failure Regime)** |
| **`S6`** | **Extreme Prosthetic Biofilm Burden** | **$10^{11}$** | **$0.35$** | **$0.08$** | $1.00$ | **$1.00$** | **$1.00\times$** | **`H1_FALSIFIED` (Failure Regime)** |

![Figure 3: Falsification Phase Boundary](results/figures/03_falsification_phase_boundary.png)

---

## 6. Coupled PK/PD Mutant Selection Window & Innate Immune Saturation (`src/04_pkpd_immune_synergy_ode.py`)

We integrate coupled 4th-order Runge-Kutta (RK4) ODEs modeling pulsatile q12h pharmacokinetics ($C_{\max} = 32\text{ mg/L}, t_{1/2} = 6.5\text{ h}$), Hill bactericidal pharmacodynamics ($\kappa = 2.0, E_{\max} = 1.35\text{ h}^{-1}$), and saturable host neutrophil phagocytosis ($N_{\text{sat}} = 10^8\text{ CFU/g}, k_{\text{imm,max}} = 0.42\text{ h}^{-1}$):

- **Monotherapy Relapse (`pkpd_1`):** Wild-type clears rapidly, but low-cost resistant mutants ($c = 0.06, EC_{50,R} = 120\text{ mg/L}$) fall inside the Mutant Selection Window (MSW) and outgrow even unsaturated neutrophil clearance, rebounding to $10^{10}\text{ CFU/g}$.
- **Dual Regimen Immunocompetent Eradication (`pkpd_2`):** Rapid bulk killing drives total bacterial density below $N_{\text{sat}} = 10^8\text{ CFU/g}$ within 6 hours; collateral synergy ($EC_{50,R} = 2.8\text{ mg/L}$) plus high metabolic fitness cost ($c = 0.34$) and unsaturable neutrophil clearance drive the mutant subpopulation to complete extinction ($0.0\text{ CFU/g}$).
- **Dual Regimen Neutropenic + VISA Pleiotropic Failure (`pkpd_3`):** In severe neutropenia ($k_{\text{imm,max}} = 0.04\text{ h}^{-1}$) with a hyper-dense burden ($3 \times 10^9\text{ CFU/g} = 30 N_{\text{sat}}$) and a compensated pleiotropic VISA envelope mutant ($EC_{50,R} = 75\text{ mg/L}, c = 0.10$), mutant relapse occurs despite dual therapy — proving why debridement/drainage and immune support are indispensable at hyper-dense inocula.

![Figure 4: PK/PD Mutant Suppression Window](results/figures/04_pkpd_mutant_suppression_window.png)

---

## 7. Repository Structure & Reproducibility

```text
project6-omnilyse/
├── config.yaml                                    # All mathematical, stochastic, & PK/PD parameters (seed: 42)
├── run_all.py                                     # Single-command master pipeline runner (steps 01 to 04)
├── Snakefile                                      # Snakemake workflow definition
├── app.py                                         # Interactive 4-tab Streamlit dashboard
├── requirements.txt                               # Pinned Python dependencies
├── environment.yml                                # Conda environment specification
├── Dockerfile                                     # Containerized reproducible execution
├── BELAJAR.md                                     # Deep-dive pedagogical & mathematical derivation guide
├── README.md                                      # Publication-grade project documentation
├── reports/
│   └── DATA_DICTIONARY.md                         # Complete column-by-column schema for all 6 CSV outputs
├── src/
│   ├── common.py                                  # Analytical escape primitives, limit checks, & styling
│   ├── 01_escape_probability_framework.py         # Naive 10^-27 vs Realistic Correlated + HGT framework
│   ├── 02_lipid2_vana_hgt_dynamics.py             # M=500 stochastic tau-leaping Route A vs Route B dynamics
│   ├── 03_falsifiable_hypothesis_regime_test.py   # H0 vs H1 falsification sweep & critical rho* boundary
│   └── 04_pkpd_immune_synergy_ode.py              # Coupled q12h PK/PD Hill + neutrophil saturation ODEs
├── tests/
│   └── test_omnilyse_math.py                      # 9 pytest unit, limit, monotonicity, & safety boundary tests
└── results/
    ├── tables/
    │   ├── 01_naive_vs_realistic_escape_rates.csv
    │   ├── 01_phase_diagram_escape_prob.csv
    │   ├── 02_lipid2_vana_vs_pyrophosphate_dynamics.csv
    │   ├── 03_hypothesis_falsification_boundary.csv
    │   ├── 03_regime_comparison_metrics.csv
    │   └── 04_pkpd_immune_trajectories.csv
    └── figures/
        ├── 01_naive_vs_correlated_escape_curves.png
        ├── 02_stochastic_clearance_vs_escape_time.png
        ├── 03_falsification_phase_boundary.png
        └── 04_pkpd_mutant_suppression_window.png
```

### Quick-Start Commands

```bash
# 1. Execute the full 4-stage mathematical & stochastic modeling pipeline
python project6-omnilyse/run_all.py

# 2. Run the 9-test pytest verification suite
python -m pytest project6-omnilyse/tests -v

# 3. Launch the interactive 4-tab Streamlit dashboard
streamlit run project6-omnilyse/app.py
```
