#!/usr/bin/env python3
"""
Step 03: RDKit Cheminformatics, Morgan Fingerprint Novelty Distance (d_nov = 1 - S_max),
Physicochemical Descriptors, and Scaffold/GCF Similarity Network Analysis.

Computes 2048-bit Morgan fingerprints (radius 2), exact pairwise Tanimoto similarities
against the 40 MIBiG 3.1 reference antibiotics, and constructs a Scaffold Similarity Network.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, rdFingerprintGenerator
from sklearn.manifold import MDS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common import ensure_dirs, load_config, set_publication_style

RDLogger.DisableLog("rdApp.*")

# Ensure backward/forward compatibility for AllChem.GetMorganFingerprintAsBitVect across RDKit 2023-2026+
if not hasattr(AllChem, "GetMorganFingerprintAsBitVect"):
    def _morgan_bitvect_compat(mol: Chem.Mol, radius: int = 2, nBits: int = 2048):
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nBits)
        return gen.GetFingerprint(mol)
    AllChem.GetMorganFingerprintAsBitVect = _morgan_bitvect_compat


def get_morgan_fp(mol: Chem.Mol, radius: int = 2, n_bits: int = 2048):
    """Compute 2048-bit Morgan fingerprint bit vector via RDKit."""
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def count_halogen_atoms(mol: Chem.Mol) -> int:
    """Count covalently bound halogen atoms (F, Cl, Br, I) in an RDKit molecule."""
    halogens = {9, 17, 35, 53}
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() in halogens)


def compute_scaffold_novelty_table(
    df_bgc: pd.DataFrame,
    df_mibig: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, List[Any], List[Any]]:
    """
    Validate all core scaffold SMILES with RDKit, compute physicochemical properties,
    and determine exact Maximum Tanimoto Similarity (S_max) & Novelty Distance (d_nov = 1 - S_max)
    against the 40 MIBiG 3.1 reference antibacterial compounds.
    """
    radius = int(cfg["rdkit_params"]["morgan_radius"])
    n_bits = int(cfg["rdkit_params"]["morgan_nbits"])
    ad_min = float(cfg["rdkit_params"]["applicability_domain_novelty_min"])
    ad_max = float(cfg["rdkit_params"]["applicability_domain_novelty_max"])

    # Precompute MIBiG reference fingerprints
    mibig_mols: List[Chem.Mol] = []
    mibig_fps: List[Any] = []
    for _, mrow in df_mibig.iterrows():
        mol = Chem.MolFromSmiles(mrow["canonical_smiles"])
        if mol is None:
            raise ValueError(f"Invalid MIBiG SMILES in {mrow['mibig_id']}")
        mibig_mols.append(mol)
        mibig_fps.append(get_morgan_fp(mol, radius=radius, n_bits=n_bits))

    bgc_fps: List[Any] = []
    out_rows: List[Dict[str, Any]] = []

    for _, row in df_bgc.iterrows():
        smi = row["core_scaffold_smiles"]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid BGC scaffold SMILES for {row['bgc_id']}: {smi}")

        fp = get_morgan_fp(mol, radius=radius, n_bits=n_bits)
        bgc_fps.append(fp)

        sims = DataStructs.BulkTanimotoSimilarity(fp, mibig_fps)
        best_idx = int(np.argmax(sims))
        s_max = float(sims[best_idx])
        d_nov = float(1.0 - s_max)
        best_mibig = df_mibig.iloc[best_idx]

        mw = float(Descriptors.MolWt(mol))
        clogp = float(Descriptors.MolLogP(mol))
        tpsa = float(Descriptors.TPSA(mol))
        hbd = int(Descriptors.NumHDonors(mol))
        hba = int(Descriptors.NumHAcceptors(mol))
        rings = int(Descriptors.RingCount(mol))
        fsp3 = float(Descriptors.FractionCSP3(mol))
        qed_val = float(QED.qed(mol))
        n_hal = count_halogen_atoms(mol)

        if d_nov < ad_min:
            novelty_regime = "Known_Rediscovery_Trap"
        elif d_nov <= ad_max:
            novelty_regime = "Target_Novel_Applicability_Domain"
        else:
            novelty_regime = "Out_Of_AD_HyperDivergent"

        out_rec = dict(row)
        out_rec.update({
            "rdkit_valid_smiles": True,
            "mol_weight": round(mw, 2),
            "clogp": round(clogp, 3),
            "tpsa": round(tpsa, 2),
            "hbd": hbd,
            "hba": hba,
            "ring_count": rings,
            "fraction_csp3": round(fsp3, 3),
            "qed_score": round(qed_val, 3),
            "halogen_atom_count": n_hal,
            "max_tanimoto_mibig": round(s_max, 4),
            "novelty_distance": round(d_nov, 4),
            "closest_mibig_id": best_mibig["mibig_id"],
            "closest_mibig_compound": best_mibig["compound_name"],
            "closest_mibig_class": best_mibig["bgc_class"],
            "novelty_regime": novelty_regime,
        })
        out_rows.append(out_rec)

    return pd.DataFrame(out_rows), bgc_fps, mibig_fps


def build_gcf_similarity_network(
    df_novelty: pd.DataFrame,
    df_mibig: pd.DataFrame,
    bgc_fps: List[Any],
    mibig_fps: List[Any],
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """
    Build pairwise Scaffold / GCF Similarity Network edges (Tanimoto >= gcf_similarity_threshold)
    connecting the 120 extreme BGCs among themselves and to the 40 MIBiG reference clusters.
    """
    thresh = float(cfg["rdkit_params"]["gcf_similarity_threshold"])
    node_ids: List[str] = df_novelty["bgc_id"].tolist() + df_mibig["mibig_id"].tolist()
    node_groups: List[str] = df_novelty["region_group"].tolist() + ["MIBiG_Reference"] * len(df_mibig)
    node_classes: List[str] = df_novelty["bgc_class"].tolist() + df_mibig["bgc_class"].tolist()
    all_fps = bgc_fps + mibig_fps

    edges: List[Dict[str, Any]] = []
    n_total = len(all_fps)
    for i in range(n_total):
        sims = DataStructs.BulkTanimotoSimilarity(all_fps[i], all_fps[i + 1:])
        for offset, sim_val in enumerate(sims):
            j = i + 1 + offset
            if sim_val >= thresh:
                edges.append({
                    "source_id": node_ids[i],
                    "target_id": node_ids[j],
                    "source_group": node_groups[i],
                    "target_group": node_groups[j],
                    "source_class": node_classes[i],
                    "target_class": node_classes[j],
                    "tanimoto_similarity": round(float(sim_val), 4),
                    "edge_type": (
                        "BGC_to_MIBiG"
                        if ("MIBiG_Reference" in (node_groups[i], node_groups[j]))
                        else "BGC_to_BGC"
                    ),
                })
    return pd.DataFrame(edges)


def plot_chemical_space_figure(
    df_nov: pd.DataFrame,
    df_mibig: pd.DataFrame,
    df_edges: pd.DataFrame,
    bgc_fps: List[Any],
    mibig_fps: List[Any],
    cfg: Dict[str, Any],
    out_path: Path,
) -> None:
    """Render 4-panel chemical space, novelty distribution, physicochemical map, and GCF network."""
    set_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.0))

    all_fps = bgc_fps + mibig_fps
    n_all = len(all_fps)
    dist_mat = np.zeros((n_all, n_all), dtype=float)
    for i in range(n_all):
        sims = DataStructs.BulkTanimotoSimilarity(all_fps[i], all_fps)
        dist_mat[i, :] = 1.0 - np.asarray(sims, dtype=float)

    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=cfg["project"]["random_seed"], normalized_stress="auto", n_init=4)
    coords = mds.fit_transform(dist_mat)

    n_bgc = len(df_nov)
    coords_bgc = coords[:n_bgc]
    coords_mib = coords[n_bgc:]

    class_palette = {
        "NRPS": "#1f77b4",
        "PKS-I": "#ff7f0e",
        "PKS-II": "#d62728",
        "Hybrid_NRPS_PKS": "#9467bd",
        "RiPP_Lantipeptide": "#2ca02c",
        "Bacteriocin": "#17becf",
        "Terpene": "#bcbd22",
    }

    # ------------------------------------------------------------------
    # Panel A: 2D Morgan Fingerprint Tanimoto MDS Chemical Space
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    for cls_name, color in class_palette.items():
        mask_indo = (df_nov["bgc_class"] == cls_name) & (df_nov["region_group"] == "Indonesia")
        mask_glob = (df_nov["bgc_class"] == cls_name) & (df_nov["region_group"] == "Global_Control")
        ax_a.scatter(
            coords_bgc[mask_indo, 0],
            coords_bgc[mask_indo, 1],
            c=color,
            marker="o",
            s=62,
            alpha=0.88,
            edgecolor="black",
            linewidth=0.6,
            label=f"{cls_name}" if cls_name in class_palette else None,
        )
        ax_a.scatter(
            coords_bgc[mask_glob, 0],
            coords_bgc[mask_glob, 1],
            c=color,
            marker="^",
            s=58,
            alpha=0.72,
            edgecolor="black",
            linewidth=0.5,
        )

    ax_a.scatter(
        coords_mib[:, 0],
        coords_mib[:, 1],
        c="#222222",
        marker="*",
        s=135,
        alpha=0.95,
        edgecolor="gold",
        linewidth=0.7,
        label="MIBiG 3.1 Reference (n=40)",
        zorder=5,
    )
    ax_a.set_xlabel("Morgan Fingerprint Tanimoto MDS Dimension 1")
    ax_a.set_ylabel("Morgan Fingerprint Tanimoto MDS Dimension 2")
    ax_a.set_title(
        "A. Chemical Space of Extreme BGC Scaffolds vs. MIBiG 3.1 Antibiotics\n"
        "(Circles = Indonesia n=65, Triangles = Global Controls n=55, Stars = MIBiG n=40)"
    )
    ax_a.legend(loc="lower left", ncol=2, fontsize=7.5, frameon=True)

    # ------------------------------------------------------------------
    # Panel B: Novelty Distance Distribution & Applicability Domain Zones
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    ad_min = float(cfg["rdkit_params"]["applicability_domain_novelty_min"])
    ad_max = float(cfg["rdkit_params"]["applicability_domain_novelty_max"])
    sns.histplot(
        data=df_nov,
        x="novelty_distance",
        hue="region_group",
        palette={"Indonesia": "#008080", "Global_Control": "#e07a5f"},
        bins=18,
        kde=True,
        alpha=0.55,
        ax=ax_b,
    )
    ax_b.axvspan(0.0, ad_min, color="#e74c3c", alpha=0.14, label=f"Rediscovery Trap (d_nov < {ad_min:.2f})")
    ax_b.axvspan(ad_min, ad_max, color="#2ecc71", alpha=0.14, label=f"Target AD Window ({ad_min:.2f} <= d_nov <= {ad_max:.2f})")
    ax_b.axvspan(ad_max, 1.0, color="#f39c12", alpha=0.16, label=f"Out-of-AD Extrapolation (d_nov > {ad_max:.2f})")
    ax_b.axvline(ad_min, color="#c0392b", linestyle="--", linewidth=1.3)
    ax_b.axvline(ad_max, color="#d35400", linestyle="--", linewidth=1.3)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_xlabel("RDKit Morgan Tanimoto Novelty Distance (d_nov = 1 - S_max vs. MIBiG)")
    ax_b.set_ylabel("Number of Extreme BGCs")
    ax_b.set_title(
        "B. Tanimoto Novelty Distance & Applicability Domain (AD) Boundaries\n"
        "Separating Known Rediscovery Clusters from Validated Novel Scaffolds"
    )
    ax_b.legend(loc="upper left", fontsize=7.8, frameon=True)

    # ------------------------------------------------------------------
    # Panel C: Antibacterial Physicochemical Space (MW vs. TPSA & Fsp3)
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    sc = ax_c.scatter(
        df_nov["mol_weight"],
        df_nov["tpsa"],
        c=df_nov["fraction_csp3"],
        cmap="viridis",
        s=45 + 32 * df_nov["halogen_atom_count"],
        alpha=0.88,
        edgecolor="black",
        linewidth=0.6,
    )
    cbar = plt.colorbar(sc, ax=ax_c)
    cbar.set_label("Fraction Csp3 (3D Saturation)")
    ax_c.axvline(500, color="gray", linestyle=":", linewidth=1.1, label="Lipinski MW = 500 Da")
    ax_c.axhline(140, color="gray", linestyle="--", linewidth=1.1, label="Veber TPSA = 140 A^2")
    ax_c.set_xlabel("Molecular Weight (Da)")
    ax_c.set_ylabel("Topological Polar Surface Area (TPSA, A^2)")
    ax_c.set_title(
        "C. Antibacterial Physicochemical Space (MW vs. TPSA)\n"
        "Point Size Proportional to Halogen Count (Cl/Br); Colored by Fraction Csp3"
    )
    ax_c.legend(loc="upper left", frameon=True)

    # ------------------------------------------------------------------
    # Panel D: Scaffold / Gene Cluster Family (GCF) Similarity Network
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    G = nx.Graph()
    for _, r in df_nov.iterrows():
        G.add_node(r["bgc_id"], group=r["region_group"], novelty=r["novelty_regime"])
    for _, r in df_mibig.iterrows():
        G.add_node(r["mibig_id"], group="MIBiG_Reference", novelty="MIBiG_Reference")
    for _, e in df_edges.iterrows():
        G.add_edge(e["source_id"], e["target_id"], weight=e["tanimoto_similarity"])

    # Plot connected components and sample of singleton orphan nodes
    pos = nx.spring_layout(G, seed=cfg["project"]["random_seed"], k=0.34, iterations=60)
    nx.draw_networkx_edges(G, pos, ax=ax_d, alpha=0.25, edge_color="#555555", width=0.8)

    node_colors = []
    node_sizes = []
    for n, data in G.nodes(data=True):
        grp = data.get("group", "")
        if grp == "MIBiG_Reference":
            node_colors.append("#222222")
            node_sizes.append(65)
        elif grp == "Indonesia":
            node_colors.append("#008080")
            node_sizes.append(48)
        else:
            node_colors.append("#e07a5f")
            node_sizes.append(44)

    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax_d,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="white",
        linewidths=0.5,
        alpha=0.90,
    )
    ax_d.set_title(
        f"D. Scaffold / GCF Tanimoto Network (Tanimoto >= {cfg['rdkit_params']['gcf_similarity_threshold']})\n"
        f"Nodes={G.number_of_nodes()} (Teal=Indonesia, Coral=Global, Black=MIBiG), Edges={G.number_of_edges()}"
    )
    ax_d.axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ensure_dirs()
    cfg = load_config()

    df_bgc = pd.read_csv(PROJECT_ROOT / cfg["paths"]["extreme_bgc_catalog"])
    df_mibig = pd.read_csv(PROJECT_ROOT / cfg["paths"]["mibig_reference"])

    df_nov, bgc_fps, mibig_fps = compute_scaffold_novelty_table(df_bgc, df_mibig, cfg)
    df_edges = build_gcf_similarity_network(df_nov, df_mibig, bgc_fps, mibig_fps, cfg)

    nov_path = PROJECT_ROOT / cfg["paths"]["rdkit_novelty"]
    edges_path = PROJECT_ROOT / cfg["paths"]["gcf_edges"]
    fig_path = PROJECT_ROOT / cfg["paths"]["fig_chemical_space"]

    df_nov.to_csv(nov_path, index=False)
    df_edges.to_csv(edges_path, index=False)
    plot_chemical_space_figure(df_nov, df_mibig, df_edges, bgc_fps, mibig_fps, cfg, fig_path)

    print(f"[03] Saved RDKit Scaffold Novelty Table: {nov_path} (100% valid SMILES: {df_nov['rdkit_valid_smiles'].all()})")
    print(f"     - Mean Novelty Distance (d_nov = 1 - S_max): {df_nov['novelty_distance'].mean():.3f} (range: {df_nov['novelty_distance'].min():.3f} - {df_nov['novelty_distance'].max():.3f})")
    print(f"     - Regime breakdown: {df_nov['novelty_regime'].value_counts().to_dict()}")
    print(f"[03] Saved GCF Similarity Network Edges: {edges_path} (E={len(df_edges)} edges)")
    print(f"[03] Saved Chemical Space & Tanimoto Map Figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
