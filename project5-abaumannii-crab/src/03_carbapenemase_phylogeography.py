"""
Step 03: Carbapenemase Phylogeography & Mobile Genetic Element Context.

80% Primary Pillar (Part 2):
- Profiles the distribution of acquired Class D OXA carbapenemases
  (blaOXA-23, blaOXA-24/40, blaOXA-58), Class B metallo-beta-lactamase
  (blaNDM-1), and intrinsic blaOXA-51-like activated by upstream ISAba1
  across International Clones (IC1, IC2, IC3, ST25, ST79, ST85, Non-IC)
  and geographic regions (Southeast Asia, East Asia, South Asia, Europe, Americas).
- Maps transposon mobilization contexts (Tn2006, Tn2008, Tn2009 for blaOXA-23;
  ISAba125 for blaNDM-1) and pan-aminoglycoside co-resistance (armA, aphA6).

Outputs:
- results/tables/03_carbapenemase_lineage_distribution.csv
- results/figures/03_carbapenemase_clones_network.png
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common import ensure_directories, load_config, set_publication_style


def build_phylogeography_table(cohort_df: pd.DataFrame, matrix_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate carbapenemase and transposon prevalence across lineages and regions."""
    merged = cohort_df.merge(
        matrix_df.drop(columns=["clone_lineage", "abar_island_type"]),
        on="strain_id",
    )
    rows: List[Dict[str, Any]] = []
    for (lineage, region), grp in merged.groupby(["clone_lineage", "region"], sort=False):
        n = len(grp)
        rows.append(
            {
                "clone_lineage": lineage,
                "region": region,
                "n_isolates": n,
                "crab_resistant_n": int(grp["crab_resistant_binary"].sum()),
                "crab_resistant_pct": round(100.0 * float(grp["crab_resistant_binary"].mean()), 1),
                "blaOXA23_n": int(grp["blaOXA-23"].sum()),
                "blaOXA24_40_n": int(grp["blaOXA-24_40"].sum()),
                "blaOXA58_n": int(grp["blaOXA-58"].sum()),
                "blaNDM1_n": int(grp["blaNDM-1"].sum()),
                "blaOXA51_ISAba1_only_n": int(
                    ((grp["blaOXA-51_ISAba1"] == 1) & (grp["any_acquired_carbapenemase"] == 0)).sum()
                ),
                "Tn2006_n": int(grp["Tn2006"].sum()),
                "Tn2008_n": int(grp["Tn2008"].sum()),
                "Tn2009_n": int(grp["Tn2009"].sum()),
                "ISAba125_n": int(grp["ISAba125"].sum()),
                "armA_16S_rmtase_n": int(grp["armA"].sum()),
                "aphA6_amikacin_n": int(grp["aphA6"].sum()),
                "mean_meropenem_log2_mic": round(float(grp["meropenem_log2_mic"].mean()), 2),
            }
        )
    out_df = pd.DataFrame(rows).sort_values(["clone_lineage", "n_isolates"], ascending=[True, False]).reset_index(drop=True)
    return out_df


def plot_carbapenemase_phylogeography(
    cohort_df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    out_fig: Path,
) -> None:
    """
    Create a 4-panel publication visualization of carbapenemase phylogeography:
    (A) Stacked bar chart of carbapenemase genotypes by International Clone lineage
    (B) Regional distribution of carbapenemase & MGE mechanisms (highlighting Southeast Asia & East Asia)
    (C) Transposon vehicle partitioning (Tn2006 vs Tn2008 vs Tn2009) among blaOXA-23+ isolates
    (D) Bipartite association network connecting Clones -> Transposons/Islands -> Resistance Genes
    """
    set_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0))
    plt.subplots_adjust(hspace=0.36, wspace=0.28)

    merged = cohort_df.merge(
        matrix_df.drop(columns=["clone_lineage", "abar_island_type"]),
        on="strain_id",
    )

    # Assign primary carbapenem resistance mechanism per isolate
    def classify_mechanism(row: pd.Series) -> str:
        if row["blaNDM-1"] == 1 and row["blaOXA-23"] == 1:
            return "blaOXA-23 + blaNDM-1 Dual"
        if row["blaNDM-1"] == 1:
            return "blaNDM-1 (ISAba125)"
        if row["blaOXA-23"] == 1:
            return "blaOXA-23 (Tn2006/2008/2009)"
        if row["blaOXA-24_40"] == 1:
            return "blaOXA-24/40 (Plasmid/XerC-XerD)"
        if row["blaOXA-58"] == 1:
            return "blaOXA-58 (ISAba3-flanked)"
        if row["blaOXA-51_ISAba1"] == 1:
            return "Intrinsic blaOXA-51 + upstream ISAba1"
        return "Wild-Type Basal blaOXA-51 (CSAB)"

    merged["primary_mechanism"] = merged.apply(classify_mechanism, axis=1)
    mech_order = [
        "blaOXA-23 (Tn2006/2008/2009)",
        "blaOXA-23 + blaNDM-1 Dual",
        "blaNDM-1 (ISAba125)",
        "blaOXA-24/40 (Plasmid/XerC-XerD)",
        "blaOXA-58 (ISAba3-flanked)",
        "Intrinsic blaOXA-51 + upstream ISAba1",
        "Wild-Type Basal blaOXA-51 (CSAB)",
    ]
    mech_colors = {
        "blaOXA-23 (Tn2006/2008/2009)": "#c51b7d",
        "blaOXA-23 + blaNDM-1 Dual": "#762a83",
        "blaNDM-1 (ISAba125)": "#e08214",
        "blaOXA-24/40 (Plasmid/XerC-XerD)": "#2166ac",
        "blaOXA-58 (ISAba3-flanked)": "#4393c3",
        "Intrinsic blaOXA-51 + upstream ISAba1": "#66bd63",
        "Wild-Type Basal blaOXA-51 (CSAB)": "#bdbdbd",
    }

    # Panel A: Mechanism composition across International Clones
    ax_a = axes[0, 0]
    clone_order = ["IC2", "IC1", "IC3", "Regional_ST25", "Regional_ST79", "Regional_ST85", "Non-IC"]
    ct_clone = pd.crosstab(merged["clone_lineage"], merged["primary_mechanism"]).reindex(
        index=clone_order, columns=mech_order, fill_value=0
    )
    bottom = np.zeros(len(ct_clone))
    x_pos = np.arange(len(ct_clone))
    for mech in mech_order:
        vals = ct_clone[mech].to_numpy()
        if vals.sum() > 0:
            ax_a.bar(
                x_pos,
                vals,
                bottom=bottom,
                label=mech,
                color=mech_colors[mech],
                edgecolor="white",
                width=0.65,
            )
            bottom += vals
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([c.replace("Regional_", "") for c in clone_order], rotation=20)
    ax_a.set_ylabel("Number of Genomes")
    ax_a.set_title("A. Carbapenemase Genotype Distribution Across International Clones")
    ax_a.legend(loc="upper right", frameon=True, fontsize=7.8)

    # Panel B: Geographic region breakdown of transposon & aminoglycoside co-resistance
    ax_b = axes[0, 1]
    reg_summary = (
        merged.groupby("region")[["blaOXA-23", "armA", "aphA6", "blaNDM-1", "blaOXA-24_40"]]
        .mean()
        .mul(100.0)
    )
    reg_order = [
        "Southeast Asia",
        "East Asia",
        "South Asia",
        "Southern Europe",
        "Western Europe",
        "North America",
        "South America",
    ]
    reg_order = [r for r in reg_order if r in reg_summary.index]
    reg_summary = reg_summary.loc[reg_order]
    sns.heatmap(
        reg_summary,
        ax=ax_b,
        annot=True,
        fmt=".0f",
        cmap="OrRd",
        cbar_kws={"label": "Prevalence in Region (%)"},
        linewidths=0.8,
    )
    ax_b.set_title("B. Regional Prevalence (%) of Key Carbapenemase & Pan-Aminoglycoside Markers")
    ax_b.set_xlabel("Acquired Resistance Determinants")
    ax_b.set_ylabel("Geographic Region")
    ax_b.tick_params(axis="x", rotation=20)

    # Panel C: Transposon Vehicle Architecture for blaOXA-23 across Clones & Regions
    ax_c = axes[1, 0]
    oxa23_sub = merged[merged["blaOXA-23"] == 1].copy()
    oxa23_sub["transposon_context"] = np.select(
        [oxa23_sub["Tn2006"] == 1, oxa23_sub["Tn2008"] == 1, oxa23_sub["Tn2009"] == 1],
        ["Tn2006 (ISAba1 inverted)", "Tn2008 (single ISAba1)", "Tn2009 (direct ISAba1, East Asia)"],
        default="Other ISAba1 context",
    )
    tn_ct = pd.crosstab(oxa23_sub["region"], oxa23_sub["transposon_context"])
    tn_cols = [
        c
        for c in [
            "Tn2006 (ISAba1 inverted)",
            "Tn2008 (single ISAba1)",
            "Tn2009 (direct ISAba1, East Asia)",
        ]
        if c in tn_ct.columns
    ]
    tn_ct = tn_ct[tn_cols]
    tn_ct.plot(
        kind="barh",
        stacked=True,
        ax=ax_c,
        color=["#1b9e77", "#7570b3", "#d95f02"],
        edgecolor="white",
        width=0.68,
    )
    ax_c.set_title(f"C. blaOXA-23 Composite Transposon Contexts by Region (n={len(oxa23_sub)} blaOXA-23+)")
    ax_c.set_xlabel("Number of blaOXA-23-Positive Genomes")
    ax_c.set_ylabel("Geographic Region")
    ax_c.legend(title="Transposon Vehicle", loc="lower right", fontsize=8.0)

    # Panel D: Tripartite Clone -> MGE/Island -> Resistance Cargo Co-occurrence Network
    ax_d = axes[1, 1]
    ax_d.set_xlim(0, 10)
    ax_d.set_ylim(0, 10)
    ax_d.axis("off")
    ax_d.set_title("D. Clone -> Mobile Element / Island -> AMR Cargo Co-occurrence Network")

    left_nodes = {
        "IC2 (ST2)": (1.4, 8.2, "#d95f02"),
        "IC1 (ST1)": (1.4, 5.6, "#1b9e77"),
        "ST25 / ST85": (1.4, 3.2, "#7570b3"),
        "ST3 / ST79": (1.4, 1.2, "#e7298a"),
    }
    mid_nodes = {
        "AbGRI1 + AbGRI2": (5.0, 8.5, "#fee0b6"),
        "Tn2006 / Tn2009": (5.0, 6.5, "#f1b6da"),
        "AbaR1 / AbaR3": (5.0, 4.5, "#b8e186"),
        "ISAba125": (5.0, 2.7, "#fdb863"),
        "XerC/D Plasmid": (5.0, 1.0, "#b2abd2"),
    }
    right_nodes = {
        "blaOXA-23": (8.6, 8.4, "#c51b7d"),
        "armA + strA/B + sul2": (8.6, 6.6, "#de77ae"),
        "aacC1 + aadA1 + sul1": (8.6, 4.8, "#4d9221"),
        "blaNDM-1 + aphA6": (8.6, 2.9, "#e08214"),
        "blaOXA-24/40": (8.6, 1.1, "#2166ac"),
    }

    edges = [
        (left_nodes["IC2 (ST2)"], mid_nodes["AbGRI1 + AbGRI2"], 3.8, "#d95f02"),
        (left_nodes["IC2 (ST2)"], mid_nodes["Tn2006 / Tn2009"], 3.5, "#c51b7d"),
        (left_nodes["IC1 (ST1)"], mid_nodes["AbaR1 / AbaR3"], 3.4, "#1b9e77"),
        (left_nodes["IC1 (ST1)"], mid_nodes["Tn2006 / Tn2009"], 2.2, "#1b9e77"),
        (left_nodes["ST25 / ST85"], mid_nodes["ISAba125"], 2.6, "#7570b3"),
        (left_nodes["ST25 / ST85"], mid_nodes["Tn2006 / Tn2009"], 2.0, "#7570b3"),
        (left_nodes["ST3 / ST79"], mid_nodes["XerC/D Plasmid"], 2.5, "#e7298a"),
        (mid_nodes["AbGRI1 + AbGRI2"], right_nodes["armA + strA/B + sul2"], 3.6, "#d95f02"),
        (mid_nodes["AbGRI1 + AbGRI2"], right_nodes["blaOXA-23"], 2.8, "#c51b7d"),
        (mid_nodes["Tn2006 / Tn2009"], right_nodes["blaOXA-23"], 3.8, "#c51b7d"),
        (mid_nodes["AbaR1 / AbaR3"], right_nodes["aacC1 + aadA1 + sul1"], 3.5, "#1b9e77"),
        (mid_nodes["ISAba125"], right_nodes["blaNDM-1 + aphA6"], 3.0, "#e08214"),
        (mid_nodes["XerC/D Plasmid"], right_nodes["blaOXA-24/40"], 2.6, "#2166ac"),
    ]

    for (x1, y1, _), (x2, y2, _), lw, col in edges:
        ax_d.plot([x1 + 0.95, x2 - 0.95], [y1, y2], color=col, lw=lw, alpha=0.55)

    for group_dict, text_col in [(left_nodes, "white"), (mid_nodes, "#1a1a1a"), (right_nodes, "white")]:
        for lbl, (x, y, col) in group_dict.items():
            ax_d.text(
                x,
                y,
                lbl,
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=text_col,
                bbox={"boxstyle": "round,pad=0.42", "facecolor": col, "edgecolor": "#333333", "lw": 1.0},
            )

    ax_d.text(1.4, 9.6, "Clonal Lineage", ha="center", fontsize=9.5, fontweight="bold")
    ax_d.text(5.0, 9.6, "MGE / Island Vehicle", ha="center", fontsize=9.5, fontweight="bold")
    ax_d.text(8.6, 9.6, "Resistance Cargo", ha="center", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Acinetobacter baumannii Carbapenemase Phylogeography & Mobile Genetic Element Architecture",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    dirs = ensure_directories(cfg)

    cohort_df = pd.read_csv(dirs["processed_dir"] / "abaumannii_ncbi_cohort.csv")
    matrix_df = pd.read_csv(dirs["processed_dir"] / "abaumannii_gene_presence_matrix.csv")

    phylo_df = build_phylogeography_table(cohort_df, matrix_df)
    table_out = dirs["tables_dir"] / "03_carbapenemase_lineage_distribution.csv"
    fig_out = dirs["figures_dir"] / "03_carbapenemase_clones_network.png"

    phylo_df.to_csv(table_out, index=False)
    plot_carbapenemase_phylogeography(cohort_df, matrix_df, fig_out)

    print(f"[03] Saved carbapenemase phylogeography distribution table -> {table_out}")
    print(f"[03] Saved carbapenemase clones & MGE network figure -> {fig_out}")


if __name__ == "__main__":
    main()
