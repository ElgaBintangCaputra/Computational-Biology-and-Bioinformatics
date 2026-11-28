#!/usr/bin/env python3
"""
Step 05: RDKit 2D Chemical Structure Depiction of Top Prioritized Orphan BGC Scaffolds
Alongside Their Closest MIBiG 3.1 Antibacterial Reference Neighbors.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import List

from PIL import Image
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Draw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common import ensure_dirs, load_config

RDLogger.DisableLog("rdApp.*")


def render_top_scaffolds_grid(
    df_top: pd.DataFrame,
    df_mibig: pd.DataFrame,
    out_path: Path,
) -> None:
    """
    Render a high-resolution RDKit MolsToGridImage comparing the top 6 prioritized
    orphan BGC predicted scaffolds (left columns) with their closest MIBiG 3.1
    reference antibiotic neighbors (right columns).
    """
    mibig_lookup = df_mibig.set_index("mibig_id").to_dict(orient="index")

    mols: List[Chem.Mol] = []
    legends: List[str] = []

    top_subset = df_top.drop_duplicates(subset=["core_scaffold_smiles"]).head(6)
    for _, row in top_subset.iterrows():
        # 1. Orphan BGC predicted scaffold
        mol_bgc = Chem.MolFromSmiles(row["core_scaffold_smiles"])
        AllChem.Compute2DCoords(mol_bgc)
        mols.append(mol_bgc)
        legends.append(
            f"Rank #{row['priority_rank']}: {row['bgc_id']} ({row['site_id']})\n"
            f"{row['bgc_class']} | d_nov={row['novelty_distance']:.2f} | Score={row['prioritization_score']:.2f}\n"
            f"AD Tier: {row['Confidence_Tier']} | Tailoring={row['tailoring_domain_count']}"
        )

        # 2. Closest MIBiG 3.1 antibiotic neighbor
        mib_id = row["closest_mibig_id"]
        mib_info = mibig_lookup[mib_id]
        mol_mib = Chem.MolFromSmiles(mib_info["canonical_smiles"])
        AllChem.Compute2DCoords(mol_mib)
        mols.append(mol_mib)
        legends.append(
            f"Closest MIBiG Neighbor: {mib_id}\n"
            f"{mib_info['compound_name']} ({mib_info['bgc_class']})\n"
            f"Tanimoto S_max={row['max_tanimoto_mibig']:.2f} (d_nov={row['novelty_distance']:.2f})"
        )

    dopts = Draw.MolDrawOptions()
    dopts.legendFontSize = 14
    dopts.bondLineWidth = 1.8

    grid_img = Draw.MolsToGridImage(
        mols,
        molsPerRow=4,
        subImgSize=(420, 340),
        legends=legends,
        useSVG=False,
        returnPNG=False,
        drawOptions=dopts,
    )

    if isinstance(grid_img, Image.Image):
        grid_img.save(out_path, format="PNG", dpi=(300, 300))
    elif isinstance(grid_img, bytes):
        img = Image.open(io.BytesIO(grid_img))
        img.save(out_path, format="PNG", dpi=(300, 300))
    else:
        # Fallback for IPython Image wrapper if returned
        with open(out_path, "wb") as f:
            f.write(grid_img.data)


def main() -> int:
    ensure_dirs()
    cfg = load_config()

    df_top = pd.read_csv(PROJECT_ROOT / cfg["paths"]["top_candidates"])
    df_mibig = pd.read_csv(PROJECT_ROOT / cfg["paths"]["mibig_reference"])
    out_path = PROJECT_ROOT / cfg["paths"]["fig_scaffolds"]

    render_top_scaffolds_grid(df_top, df_mibig, out_path)
    print(f"[05] Saved RDKit 2D Top Orphan BGC Scaffold Grid Image: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
