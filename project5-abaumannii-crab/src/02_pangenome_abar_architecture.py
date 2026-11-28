"""
Step 02: Pangenome Core/Accessory Partitioning & AbaR Resistance Island Architecture.

80% Primary Pillar (Part 1):
- Evaluates core vs accessory genome architecture across International Clones
  (IC1, IC2, IC3, Regional ST25/ST79/ST85, and Non-IC sporadic strains).
- Profiles comM-integrated AbaR resistance islands (AbaR1, AbaR2, AbaR3, AbaR4,
  AbGRI1, AbGRI2) and Tn2006/Tn2008/Tn2009 transposon structures.
- Computes pairwise Jaccard resistome/MGE distances within vs between lineages.
- Performs exhaustive pairwise Fisher's exact tests with Haldane-Anscombe Odds
  Ratios (95% CI) and Benjamini-Hochberg FDR correction across resistance and
  mobile genetic element markers.

Outputs:
- results/tables/02_pangenome_abar_summary.csv
- results/tables/02_resistance_cooccurrence_fdr.csv
- results/figures/02_pangenome_abar_heatmap.png
"""
from __future__ import annotations

import itertools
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

from src.common import (
    benjamini_hochberg_fdr,
    ensure_directories,
    fisher_2x2_with_or,
    load_config,
    pairwise_jaccard_distance,
    set_publication_style,
)


def compute_abar_summary(cohort_df: pd.DataFrame, matrix_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize AbaR resistance island architectures and associated cargo profiles."""
    merged = cohort_df.merge(
        matrix_df.drop(columns=["clone_lineage", "abar_island_type"]),
        on="strain_id",
    )
    rows: List[Dict[str, Any]] = []
    for island, grp in merged.groupby("abar_island_type", sort=False):
        rows.append(
            {
                "abar_island_type": island,
                "n_isolates": len(grp),
                "cohort_share_pct": round(100.0 * len(grp) / len(merged), 1),
                "dominant_clone": grp["clone_lineage"].mode().iloc[0],
                "comM_disrupted": int(grp["comM_disrupted"].iloc[0]),
                "mean_accessory_genes": round(float(grp["accessory_genes"].mean()), 1),
                "blaOXA23_rate_pct": round(100.0 * float(grp["blaOXA-23"].mean()), 1),
                "Tn2006_rate_pct": round(100.0 * float(grp["Tn2006"].mean()), 1),
                "Tn2009_rate_pct": round(100.0 * float(grp["Tn2009"].mean()), 1),
                "armA_rate_pct": round(100.0 * float(grp["armA"].mean()), 1),
                "aacC1_integron_pct": round(100.0 * float(grp["aacC1"].mean()), 1),
                "strAB_sul2_pct": round(100.0 * float((grp["strA_strB"] & grp["sul2"]).mean()), 1),
                "tetB_rate_pct": round(100.0 * float(grp["tetB"].mean()), 1),
                "median_meropenem_log2_mic": round(float(grp["meropenem_log2_mic"].median()), 2),
                "crab_resistant_pct": round(100.0 * float(grp["crab_resistant_binary"].mean()), 1),
            }
        )
    out_df = pd.DataFrame(rows).sort_values("n_isolates", ascending=False).reset_index(drop=True)
    return out_df


def compute_cooccurrence_fdr(matrix_df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """
    Run pairwise Fisher's exact tests across key AMR, MGE, and lineage indicators,
    applying Benjamini-Hochberg FDR correction.
    """
    work_df = matrix_df.copy()
    work_df["Lineage_IC2"] = (work_df["clone_lineage"] == "IC2").astype(int)
    work_df["Lineage_IC1"] = (work_df["clone_lineage"] == "IC1").astype(int)
    work_df["Island_AbGRI1"] = (work_df["abar_island_type"] == "AbGRI1").astype(int)
    work_df["Island_AbaR1"] = (work_df["abar_island_type"] == "AbaR1").astype(int)

    feature_cols = [
        "Lineage_IC2",
        "Lineage_IC1",
        "Island_AbGRI1",
        "Island_AbaR1",
        "blaOXA-23",
        "blaOXA-24_40",
        "blaNDM-1",
        "ISAba1",
        "Tn2006",
        "Tn2009",
        "ISAba125",
        "armA",
        "aphA6",
        "aacC1",
        "strA_strB",
        "sul1",
        "sul2",
        "tetB",
        "carO_disrupted",
        "adeRS_mut",
    ]

    records: List[Dict[str, Any]] = []
    n_total = len(work_df)

    for m1, m2 in itertools.combinations(feature_cols, 2):
        v1 = work_df[m1].to_numpy(dtype=int)
        v2 = work_df[m2].to_numpy(dtype=int)
        a_both = int(np.sum((v1 == 1) & (v2 == 1)))
        b_only1 = int(np.sum((v1 == 1) & (v2 == 0)))
        c_only2 = int(np.sum((v1 == 0) & (v2 == 1)))
        d_neither = int(np.sum((v1 == 0) & (v2 == 0)))

        odds_ratio, ci_low, ci_high, p_val = fisher_2x2_with_or(a_both, b_only1, c_only2, d_neither)
        jaccard = a_both / max(1, (a_both + b_only1 + c_only2))
        records.append(
            {
                "marker_1": m1,
                "marker_2": m2,
                "n_total": n_total,
                "n_both_11": a_both,
                "n_only1_10": b_only1,
                "n_only2_01": c_only2,
                "n_neither_00": d_neither,
                "jaccard_similarity": round(float(jaccard), 4),
                "odds_ratio_haldane": round(odds_ratio, 3),
                "or_95ci_low": round(ci_low, 3),
                "or_95ci_high": round(ci_high, 3),
                "p_value_fisher": p_val,
            }
        )

    res_df = pd.DataFrame(records)
    res_df["q_value_bh_fdr"] = benjamini_hochberg_fdr(res_df["p_value_fisher"].to_numpy())
    res_df["significant_fdr_005"] = res_df["q_value_bh_fdr"] < alpha
    res_df["association_direction"] = np.where(
        res_df["odds_ratio_haldane"] >= 1.0,
        "Positive_Cooccurrence",
        "Mutual_Exclusion_or_Depleted",
    )
    res_df = res_df.sort_values(["q_value_bh_fdr", "p_value_fisher"]).reset_index(drop=True)
    return res_df


def plot_pangenome_abar_heatmap(
    cohort_df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    abar_summary_df: pd.DataFrame,
    out_fig: Path,
) -> None:
    """
    Generate a 3-panel publication figure:
    (A) Isolate-by-marker resistome & MGE presence heatmap sorted by International Clone
    (B) Accessory genome size & Meropenem log2(MIC) across AbaR resistance island types
    (C) Pairwise Jaccard resistome distance matrix across isolates grouped by lineage
    """
    set_publication_style()
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.28)

    merged = cohort_df.merge(
        matrix_df.drop(columns=["clone_lineage", "abar_island_type"]),
        on="strain_id",
    )
    clone_order = ["IC2", "IC1", "IC3", "Regional_ST25", "Regional_ST79", "Regional_ST85", "Non-IC"]
    merged["clone_cat"] = pd.Categorical(merged["clone_lineage"], categories=clone_order, ordered=True)
    merged = merged.sort_values(["clone_cat", "abar_island_type", "meropenem_log2_mic"], ascending=[True, True, False]).reset_index(drop=True)

    # Panel A: Resistome & MGE Presence Matrix across N=60 genomes
    ax_a = fig.add_subplot(gs[:, 0])
    display_markers = [
        "blaOXA-23",
        "blaOXA-24_40",
        "blaOXA-58",
        "blaNDM-1",
        "blaOXA-51_ISAba1",
        "ISAba1",
        "Tn2006",
        "Tn2008",
        "Tn2009",
        "ISAba125",
        "armA",
        "aphA6",
        "aacC1",
        "aadA1",
        "strA_strB",
        "sul1",
        "sul2",
        "tetB",
        "pmrB_mut",
        "carO_disrupted",
        "adeRS_mut",
        "adeN_mut",
    ]
    mat_vals = merged[display_markers].to_numpy(dtype=float)
    sns.heatmap(
        mat_vals,
        ax=ax_a,
        cmap="YlGnBu",
        cbar_kws={"label": "Marker Presence (1) / Absence (0)", "shrink": 0.65},
        xticklabels=display_markers,
        yticklabels=merged["strain_id"] + " [" + merged["clone_lineage"] + "|" + merged["abar_island_type"] + "]",
        linewidths=0.15,
        linecolor="#e8e8e8",
    )
    ax_a.set_title("A. Acinetobacter baumannii (N=60) Resistome, AbaR Island & MGE Matrix", pad=10)
    ax_a.set_xlabel("Carbapenemase, Transposon, AbaR Cargo & Efflux/Porin Markers")
    ax_a.set_ylabel("NCBI Clinical & Reference Genomes (Sorted by Lineage & Island)")
    ax_a.tick_params(axis="y", labelsize=6.8)
    ax_a.tick_params(axis="x", rotation=45, labelsize=8.5)

    # Panel B: Accessory Genome & Meropenem MIC by comM AbaR Island Architecture
    ax_b = fig.add_subplot(gs[0, 1])
    island_order = ["AbGRI1", "AbaR1", "AbaR4", "AbaR3", "AbaR2", "Intact_comM"]
    island_order = [x for x in island_order if x in merged["abar_island_type"].unique()]
    palette = {
        "AbGRI1": "#d95f02",
        "AbaR1": "#1b9e77",
        "AbaR4": "#7570b3",
        "AbaR3": "#e7298a",
        "AbaR2": "#66a61e",
        "Intact_comM": "#4d4d4d",
    }
    sns.boxplot(
        data=merged,
        x="abar_island_type",
        y="accessory_genes",
        hue="abar_island_type",
        order=island_order,
        palette=palette,
        legend=False,
        ax=ax_b,
        width=0.52,
        fliersize=0,
        boxprops={"alpha": 0.82},
    )
    sns.stripplot(
        data=merged,
        x="abar_island_type",
        y="accessory_genes",
        order=island_order,
        color="#1a1a1a",
        size=4.8,
        jitter=0.18,
        ax=ax_b,
    )
    ax_b.set_title("B. Accessory Genome Expansion Across comM AbaR Island Types", pad=10)
    ax_b.set_xlabel("comM Integration Hotspot Architecture")
    ax_b.set_ylabel("Accessory Gene Count (CDS)")
    ax_b.tick_params(axis="x", rotation=20)

    # Panel C: Pairwise Jaccard Resistome Distance Heatmap across Sorted Isolates
    ax_c = fig.add_subplot(gs[1, 1])
    dist_mat = pairwise_jaccard_distance(mat_vals)
    im = ax_c.imshow(dist_mat, cmap="magma_r", vmin=0.0, vmax=1.0, aspect="auto")
    plt.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04, label="Jaccard Distance (1 - J)")

    # Overlay lineage block boundaries
    lineage_counts = merged.groupby("clone_cat", observed=True).size().to_dict()
    cum = 0
    for lin, cnt in lineage_counts.items():
        if cnt == 0:
            continue
        mid = cum + cnt / 2.0
        ax_c.axhline(cum, color="white", lw=0.9, ls="--")
        ax_c.axvline(cum, color="white", lw=0.9, ls="--")
        ax_c.text(
            mid,
            -1.6,
            lin.replace("Regional_", ""),
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            rotation=25,
        )
        cum += cnt

    ax_c.set_title("C. Pairwise Resistome Jaccard Distance Matrix by Lineage", pad=22)
    ax_c.set_xlabel("Isolate Index (Grouped by International Clone)")
    ax_c.set_ylabel("Isolate Index")

    fig.suptitle(
        "Acinetobacter baumannii Pangenome Partitioning, comM AbaR Islands & MGE Co-occurrence",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    dirs = ensure_directories(cfg)

    cohort_df = pd.read_csv(dirs["processed_dir"] / "abaumannii_ncbi_cohort.csv")
    matrix_df = pd.read_csv(dirs["processed_dir"] / "abaumannii_gene_presence_matrix.csv")

    abar_summary_df = compute_abar_summary(cohort_df, matrix_df)
    fdr_df = compute_cooccurrence_fdr(matrix_df, alpha=cfg["statistics"]["fdr_alpha"])

    abar_out = dirs["tables_dir"] / "02_pangenome_abar_summary.csv"
    fdr_out = dirs["tables_dir"] / "02_resistance_cooccurrence_fdr.csv"
    fig_out = dirs["figures_dir"] / "02_pangenome_abar_heatmap.png"

    abar_summary_df.to_csv(abar_out, index=False)
    fdr_df.to_csv(fdr_out, index=False)
    plot_pangenome_abar_heatmap(cohort_df, matrix_df, abar_summary_df, fig_out)

    n_sig = int(fdr_df["significant_fdr_005"].sum())
    print(f"[02] Saved AbaR resistance island summary -> {abar_out}")
    print(f"[02] Saved FDR co-occurrence table ({n_sig}/{len(fdr_df)} pairs q < 0.05) -> {fdr_out}")
    print(f"[02] Saved pangenome & AbaR architecture heatmap -> {fig_out}")


if __name__ == "__main__":
    main()
