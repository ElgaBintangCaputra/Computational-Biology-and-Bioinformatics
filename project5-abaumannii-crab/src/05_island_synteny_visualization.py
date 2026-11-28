"""
Step 05: comM AbaR Resistance Island & Tn2006/Tn2008/Tn2009 Comparative Synteny Diagram.

80% Primary Pillar (Part 3):
Constructs a locus-level comparative synteny coordinate table and publication
genetic architecture diagram comparing:
1. Intact chromosomal comM ATPase target site (e.g., ATCC 17978)
2. AbaR1 (86.2 kb in IC1 strain AYE: comM_L - Tn6019 - arsenic/mercury operon -
   Tn6018 - Class 1 integron [aacC1-aadA1-sul1] - tetA/tetR(B) - comM_R)
3. AbaR4 (16.8 kb in IC1/IC2: comM_L - Tn6022 backbone [tniCABDE-uspA-sup] -
   nested Tn2006 [ISAba1-blaOXA-23-ATPase-ISAba1] - comM_R)
4. AbGRI1 (21.4 kb in IC2 strain MDR-ZJ06 / TCDC-AB0715: comM_L - Tn6022-derived
   backbone - strA-strB - tetB - sul2 - Tn2006/Tn2009 [ISAba1-blaOXA-23-ISAba1] - comM_R)
5. AbGRI2 (19.2 kb IC2 MDR island: IS26 - armA 16S rRNA methyltransferase -
   msrE-mphE - Class 1 Integron [intI1-aacC1-aadA1-qacEdelta1-sul1] - IS26)

Outputs:
- results/tables/05_abar_cassette_coordinates.csv
- results/figures/05_abar_synteny_architecture.png
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common import ensure_directories, load_config, set_publication_style


def build_cassette_coordinates() -> pd.DataFrame:
    """
    Build normalized visual & genomic coordinates for comparative synteny tracks
    across the five canonical AbaR / AbGRI islands and transposon cassettes.
    """
    tracks: List[Dict[str, Any]] = [
        # Track 1: Intact comM (ATCC 17978)
        {"island_track": "1. Intact comM (CSAB Reference ATCC 17978, 1.5 kb)", "track_order": 1,
         "gene_symbol": "comM (Intact ATPase)", "functional_class": "Chromosomal_Hotspot",
         "start_norm": 3.5, "end_norm": 6.5, "strand": "+", "actual_length_kb": 1.5},

        # Track 2: AbaR1 (IC1 Reference AYE, 86.2 kb)
        {"island_track": "2. AbaR1 in comM (IC1 Reference AYE, 86.2 kb)", "track_order": 2,
         "gene_symbol": "comM_5'", "functional_class": "Chromosomal_Hotspot",
         "start_norm": 0.2, "end_norm": 1.0, "strand": "+", "actual_length_kb": 0.8},
        {"island_track": "2. AbaR1 in comM (IC1 Reference AYE, 86.2 kb)", "track_order": 2,
         "gene_symbol": "tniCABDE (Tn6019)", "functional_class": "Transposon_Backbone",
         "start_norm": 1.05, "end_norm": 2.4, "strand": "+", "actual_length_kb": 12.5},
        {"island_track": "2. AbaR1 in comM (IC1 Reference AYE, 86.2 kb)", "track_order": 2,
         "gene_symbol": "arsCRC + merA", "functional_class": "Heavy_Metal_Resistance",
         "start_norm": 2.45, "end_norm": 3.7, "strand": "+", "actual_length_kb": 14.0},
        {"island_track": "2. AbaR1 in comM (IC1 Reference AYE, 86.2 kb)", "track_order": 2,
         "gene_symbol": "intI1-aacC1-aadA1-sul1", "functional_class": "Aminoglycoside_Sulfonamide",
         "start_norm": 3.75, "end_norm": 5.8, "strand": "+", "actual_length_kb": 24.0},
        {"island_track": "2. AbaR1 in comM (IC1 Reference AYE, 86.2 kb)", "track_order": 2,
         "gene_symbol": "tetA(B)-tetR(B)", "functional_class": "Tetracycline_Efflux",
         "start_norm": 5.85, "end_norm": 7.1, "strand": "-", "actual_length_kb": 11.2},
        {"island_track": "2. AbaR1 in comM (IC1 Reference AYE, 86.2 kb)", "track_order": 2,
         "gene_symbol": "strA-strB", "functional_class": "Aminoglycoside_Sulfonamide",
         "start_norm": 7.15, "end_norm": 8.2, "strand": "+", "actual_length_kb": 9.5},
        {"island_track": "2. AbaR1 in comM (IC1 Reference AYE, 86.2 kb)", "track_order": 2,
         "gene_symbol": "uspA-sup (Tn6019_R)", "functional_class": "Transposon_Backbone",
         "start_norm": 8.25, "end_norm": 9.1, "strand": "+", "actual_length_kb": 13.5},
        {"island_track": "2. AbaR1 in comM (IC1 Reference AYE, 86.2 kb)", "track_order": 2,
         "gene_symbol": "comM_3'", "functional_class": "Chromosomal_Hotspot",
         "start_norm": 9.15, "end_norm": 9.8, "strand": "+", "actual_length_kb": 0.7},

        # Track 3: AbaR4 (Tn6022 + Tn2006 carrying blaOXA-23, 16.8 kb)
        {"island_track": "3. AbaR4 in comM (IC1/IC2 Epidemic Island, 16.8 kb)", "track_order": 3,
         "gene_symbol": "comM_5'", "functional_class": "Chromosomal_Hotspot",
         "start_norm": 0.2, "end_norm": 1.0, "strand": "+", "actual_length_kb": 0.8},
        {"island_track": "3. AbaR4 in comM (IC1/IC2 Epidemic Island, 16.8 kb)", "track_order": 3,
         "gene_symbol": "tniC-tniA-tniB-tniD-tniE (Tn6022)", "functional_class": "Transposon_Backbone",
         "start_norm": 1.05, "end_norm": 3.8, "strand": "+", "actual_length_kb": 7.6},
        {"island_track": "3. AbaR4 in comM (IC1/IC2 Epidemic Island, 16.8 kb)", "track_order": 3,
         "gene_symbol": "ISAba1_L", "functional_class": "IS_Promoter_Element",
         "start_norm": 3.85, "end_norm": 4.75, "strand": "-", "actual_length_kb": 1.2},
        {"island_track": "3. AbaR4 in comM (IC1/IC2 Epidemic Island, 16.8 kb)", "track_order": 3,
         "gene_symbol": "blaOXA-23 (Tn2006)", "functional_class": "Carbapenemase",
         "start_norm": 4.8, "end_norm": 6.2, "strand": "-", "actual_length_kb": 1.6},
        {"island_track": "3. AbaR4 in comM (IC1/IC2 Epidemic Island, 16.8 kb)", "track_order": 3,
         "gene_symbol": "ISAba1_R", "functional_class": "IS_Promoter_Element",
         "start_norm": 6.25, "end_norm": 7.15, "strand": "+", "actual_length_kb": 1.2},
        {"island_track": "3. AbaR4 in comM (IC1/IC2 Epidemic Island, 16.8 kb)", "track_order": 3,
         "gene_symbol": "uspA-sup (Tn6022_R)", "functional_class": "Transposon_Backbone",
         "start_norm": 7.2, "end_norm": 9.1, "strand": "+", "actual_length_kb": 3.7},
        {"island_track": "3. AbaR4 in comM (IC1/IC2 Epidemic Island, 16.8 kb)", "track_order": 3,
         "gene_symbol": "comM_3'", "functional_class": "Chromosomal_Hotspot",
         "start_norm": 9.15, "end_norm": 9.8, "strand": "+", "actual_length_kb": 0.7},

        # Track 4: AbGRI1 (IC2 Reference MDR-ZJ06 / TCDC-AB0715, 21.4 kb)
        {"island_track": "4. AbGRI1 in comM (IC2 Global/Asian Clone, 21.4 kb)", "track_order": 4,
         "gene_symbol": "comM_5'", "functional_class": "Chromosomal_Hotspot",
         "start_norm": 0.2, "end_norm": 0.95, "strand": "+", "actual_length_kb": 0.8},
        {"island_track": "4. AbGRI1 in comM (IC2 Global/Asian Clone, 21.4 kb)", "track_order": 4,
         "gene_symbol": "Tn6022delta-tniAB", "functional_class": "Transposon_Backbone",
         "start_norm": 1.0, "end_norm": 2.4, "strand": "+", "actual_length_kb": 4.5},
        {"island_track": "4. AbGRI1 in comM (IC2 Global/Asian Clone, 21.4 kb)", "track_order": 4,
         "gene_symbol": "strA-strB", "functional_class": "Aminoglycoside_Sulfonamide",
         "start_norm": 2.45, "end_norm": 3.6, "strand": "+", "actual_length_kb": 2.4},
        {"island_track": "4. AbGRI1 in comM (IC2 Global/Asian Clone, 21.4 kb)", "track_order": 4,
         "gene_symbol": "tetA(B)-tetR(B)", "functional_class": "Tetracycline_Efflux",
         "start_norm": 3.65, "end_norm": 4.85, "strand": "-", "actual_length_kb": 2.8},
        {"island_track": "4. AbGRI1 in comM (IC2 Global/Asian Clone, 21.4 kb)", "track_order": 4,
         "gene_symbol": "CR2-sul2", "functional_class": "Aminoglycoside_Sulfonamide",
         "start_norm": 4.9, "end_norm": 5.85, "strand": "+", "actual_length_kb": 2.1},
        {"island_track": "4. AbGRI1 in comM (IC2 Global/Asian Clone, 21.4 kb)", "track_order": 4,
         "gene_symbol": "ISAba1", "functional_class": "IS_Promoter_Element",
         "start_norm": 5.9, "end_norm": 6.7, "strand": "+", "actual_length_kb": 1.2},
        {"island_track": "4. AbGRI1 in comM (IC2 Global/Asian Clone, 21.4 kb)", "track_order": 4,
         "gene_symbol": "blaOXA-23 (Tn2006/Tn2009)", "functional_class": "Carbapenemase",
         "start_norm": 6.75, "end_norm": 8.15, "strand": "+", "actual_length_kb": 2.4},
        {"island_track": "4. AbGRI1 in comM (IC2 Global/Asian Clone, 21.4 kb)", "track_order": 4,
         "gene_symbol": "ISAba1", "functional_class": "IS_Promoter_Element",
         "start_norm": 8.2, "end_norm": 9.05, "strand": "+", "actual_length_kb": 1.2},
        {"island_track": "4. AbGRI1 in comM (IC2 Global/Asian Clone, 21.4 kb)", "track_order": 4,
         "gene_symbol": "comM_3'", "functional_class": "Chromosomal_Hotspot",
         "start_norm": 9.1, "end_norm": 9.8, "strand": "+", "actual_length_kb": 0.7},

        # Track 5: AbGRI2 (IC2 Pan-Aminoglycoside / Class 1 Integron Island, 19.2 kb)
        {"island_track": "5. AbGRI2 Secondary Island (IC2 armA + Class 1 Integron, 19.2 kb)", "track_order": 5,
         "gene_symbol": "IS26_L", "functional_class": "IS_Promoter_Element",
         "start_norm": 0.4, "end_norm": 1.25, "strand": "+", "actual_length_kb": 0.8},
        {"island_track": "5. AbGRI2 Secondary Island (IC2 armA + Class 1 Integron, 19.2 kb)", "track_order": 5,
         "gene_symbol": "armA (16S rRNA MTase)", "functional_class": "Pan_Aminoglycoside_armA",
         "start_norm": 1.3, "end_norm": 3.1, "strand": "+", "actual_length_kb": 3.2},
        {"island_track": "5. AbGRI2 Secondary Island (IC2 armA + Class 1 Integron, 19.2 kb)", "track_order": 5,
         "gene_symbol": "msrE-mphE", "functional_class": "Macrolide_Resistance",
         "start_norm": 3.15, "end_norm": 4.5, "strand": "+", "actual_length_kb": 2.9},
        {"island_track": "5. AbGRI2 Secondary Island (IC2 armA + Class 1 Integron, 19.2 kb)", "track_order": 5,
         "gene_symbol": "intI1-aacC1-aadA1", "functional_class": "Aminoglycoside_Sulfonamide",
         "start_norm": 4.55, "end_norm": 6.8, "strand": "+", "actual_length_kb": 6.4},
        {"island_track": "5. AbGRI2 Secondary Island (IC2 armA + Class 1 Integron, 19.2 kb)", "track_order": 5,
         "gene_symbol": "qacEdelta1-sul1", "functional_class": "Aminoglycoside_Sulfonamide",
         "start_norm": 6.85, "end_norm": 8.4, "strand": "+", "actual_length_kb": 3.8},
        {"island_track": "5. AbGRI2 Secondary Island (IC2 armA + Class 1 Integron, 19.2 kb)", "track_order": 5,
         "gene_symbol": "IS26_R", "functional_class": "IS_Promoter_Element",
         "start_norm": 8.45, "end_norm": 9.35, "strand": "+", "actual_length_kb": 0.8},
    ]
    return pd.DataFrame(tracks)


def draw_gene_arrow(
    ax: plt.Axes,
    x_start: float,
    x_end: float,
    y_center: float,
    height: float,
    strand: str,
    color: str,
    label: str,
) -> None:
    """Draw a directional genetic ORF/cassette arrow with centered annotation."""
    width = x_end - x_start
    head_len = min(0.24, width * 0.28)
    y_bot = y_center - height / 2.0
    y_top = y_center + height / 2.0

    if strand == "+":
        pts = [
            (x_start, y_bot),
            (x_end - head_len, y_bot),
            (x_end, y_center),
            (x_end - head_len, y_top),
            (x_start, y_top),
        ]
    else:
        pts = [
            (x_start + head_len, y_bot),
            (x_end, y_bot),
            (x_end, y_top),
            (x_start + head_len, y_top),
            (x_start, y_center),
        ]
    poly = mpatches.Polygon(pts, closed=True, facecolor=color, edgecolor="#1a1a1a", lw=1.1, zorder=3)
    ax.add_patch(poly)

    text_color = "white" if color in ("#4d4d4d", "#c51b7d", "#762a83", "#1b9e77", "#2166ac") else "#111111"
    ax.text(
        (x_start + x_end) / 2.0,
        y_center,
        label,
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=text_color,
        zorder=4,
    )


def plot_synteny_architecture(coords_df: pd.DataFrame, out_fig: Path) -> None:
    """Render comparative genetic architecture of comM AbaR islands and AbGRI2."""
    set_publication_style()
    fig, ax = plt.subplots(figsize=(15.5, 7.8))

    class_colors = {
        "Chromosomal_Hotspot": "#4d4d4d",
        "Transposon_Backbone": "#b2df8a",
        "Carbapenemase": "#c51b7d",
        "IS_Promoter_Element": "#fdb863",
        "Pan_Aminoglycoside_armA": "#762a83",
        "Aminoglycoside_Sulfonamide": "#2166ac",
        "Tetracycline_Efflux": "#1b9e77",
        "Heavy_Metal_Resistance": "#a6cee3",
        "Macrolide_Resistance": "#fb9a99",
    }

    tracks = sorted(coords_df["track_order"].unique())
    max_track = len(tracks)

    # Draw synteny homology shading ribbons for split comM_5' and comM_3'
    for t_ord in [2, 3, 4]:
        y_curr = (max_track - t_ord + 1) * 1.6
        ax.axvspan(0.2, 0.98, ymin=0.25, ymax=0.78, color="#e0e0e0", alpha=0.18, zorder=0)
        ax.axvspan(9.1, 9.8, ymin=0.25, ymax=0.78, color="#e0e0e0", alpha=0.18, zorder=0)

    for t_ord in tracks:
        sub = coords_df[coords_df["track_order"] == t_ord]
        y_c = (max_track - t_ord + 1) * 1.6
        track_title = sub["island_track"].iloc[0]

        # Backbone line
        ax.plot([0.1, 9.9], [y_c, y_c], color="#666666", lw=2.2, zorder=1)
        ax.text(
            0.1,
            y_c + 0.52,
            track_title,
            ha="left",
            va="bottom",
            fontsize=10.2,
            fontweight="bold",
            color="#111111",
        )

        for _, row in sub.iterrows():
            draw_gene_arrow(
                ax=ax,
                x_start=float(row["start_norm"]),
                x_end=float(row["end_norm"]),
                y_center=y_c,
                height=0.58,
                strand=str(row["strand"]),
                color=class_colors.get(str(row["functional_class"]), "#cccccc"),
                label=str(row["gene_symbol"]),
            )

    legend_handles = [
        mpatches.Patch(facecolor=col, edgecolor="#1a1a1a", label=cls.replace("_", " "))
        for cls, col in class_colors.items()
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=5,
        frameon=True,
        fontsize=8.5,
        title="Functional Module / Resistance Cassette Classification",
        title_fontsize=9.2,
    )

    ax.set_xlim(0.0, 10.2)
    ax.set_ylim(0.6, (max_track + 0.9) * 1.6)
    ax.axis("off")
    ax.set_title(
        "Comparative Synteny & Genetic Architecture of comM AbaR Resistance Islands (AbaR1, AbaR4, AbGRI1) and AbGRI2",
        fontsize=13.2,
        fontweight="bold",
        pad=14,
    )

    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    dirs = ensure_directories(cfg)

    coords_df = build_cassette_coordinates()
    coords_out = dirs["tables_dir"] / "05_abar_cassette_coordinates.csv"
    fig_out = dirs["figures_dir"] / "05_abar_synteny_architecture.png"

    coords_df.to_csv(coords_out, index=False)
    plot_synteny_architecture(coords_df, fig_out)

    print(f"[05] Saved AbaR resistance island synteny coordinates -> {coords_out}")
    print(f"[05] Saved comparative synteny architecture figure -> {fig_out}")


if __name__ == "__main__":
    main()
