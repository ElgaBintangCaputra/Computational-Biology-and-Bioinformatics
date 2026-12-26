"""
04_phylogeny.py
===============
Langkah 4: Rekonstruksi Pohon Filogenetik (Neighbor-Joining & Maximum-Likelihood IQ-TREE 2)
+ Pemilihan Medoid Spesies Bersih Pasca-Audit + Uji Monofili (Sebelum vs Sesudah Audit).

Dua metode utama dalam filogenetika:
1. Neighbor-Joining (NJ, berbasis jarak K2P): sangat cepat, menyusun pohon dengan
   mengelompokkan pasangan dengan jarak evolusi terdekat.
2. Maximum-Likelihood (IQ-TREE 2 + ModelFinder + 1000 Ultrafast Bootstrap, `-seed 42`):
   metode statistik berbasis model substitusi DNA terbaik (otomatis dipilih oleh MFP)
   yang menguji keandalan setiap cabang pohon dengan 1.000 ulangan bootstrap secara deterministik!

Peningkatan Kritis Pasca-Audit:
- Pemilihan 1 sekuens perwakilan per spesies (`coi_species_rep.fasta`) MENYINGKIRKAN spesimen
  `Exclude_From_Reference` dari Langkah 3b dan memilih **medoid bersih** (sekuens dengan median
  jarak K2P terkecil ke sesama spesiesnya, memprioritaskan sampel Indonesia) agar pohon tingkat
  spesies bebas kontaminasi lintas-famili (mis. PQ813541.1 yang sebelumnya menyeret
  Epinephelus malabaricus ke klad Lutjanidae!).
- Uji monofili pohon penuh menghitung status monofili **mentah (n=229)** sekaligus
  **pasca-audit (tanpa spesimen Exclude_From_Reference)**.
"""

import importlib
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import Phylo, SeqIO
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor

from common import PROJECT_DIR, get_paths, load_config, setup_logger

FAM_COLORS = {
    "Lutjanidae": "#d62728",
    "Epinephelidae": "#2ca02c",
    "Scombridae": "#1f77b4",
}


def bangun_pohon_nj(dist_csv: Path, out_nwk: Path, outgroup_family: str) -> Phylo.BaseTree.Tree:
    """Bangun pohon Neighbor-Joining dari matriks jarak K2P."""
    df = pd.read_csv(dist_csv, index_col=0)
    names = df.index.tolist()
    lower_tri = []
    for i in range(len(names)):
        lower_tri.append([float(df.iloc[i, j]) for j in range(i + 1)])
    dm = DistanceMatrix(names=names, matrix=lower_tri)
    tree = DistanceTreeConstructor().nj(dm)

    out_tips = [t for t in tree.get_terminals() if outgroup_family in t.name]
    if out_tips:
        try:
            mrca = tree.common_ancestor(out_tips)
            if mrca != tree.root:
                tree.root_with_outgroup(mrca)
        except Exception:
            tree.root_with_outgroup(out_tips[0])

    for clade in tree.get_nonterminals():
        if clade.name and clade.name.startswith("Inner"):
            clade.name = None

    Phylo.write(tree, out_nwk, "newick")
    return tree


def jalankan_iqtree(
    aln_fasta: Path,
    out_prefix: Path,
    iqtree_exe: Path,
    model: str,
    ufboot: int,
    outgroup_family: str,
    logger,
    seed: int = 42,
) -> Phylo.BaseTree.Tree | None:
    """Menjalankan IQ-TREE 2 untuk membangun pohon Maximum-Likelihood + Ultrafast Bootstrap deterministik."""
    if not iqtree_exe.exists():
        logger.warning(f"iqtree2.exe tidak ditemukan di {iqtree_exe}, melewati ML tree.")
        return None

    local_aln = out_prefix.parent / (out_prefix.name + "_input.fasta")
    shutil.copy2(aln_fasta, local_aln)

    cmd = [
        str(iqtree_exe),
        "-s", str(local_aln),
        "-m", model,
        "-B", str(ufboot),
        "-T", "AUTO",
        "-seed", str(seed),
        "-pre", str(out_prefix),
        "-redo",
        "-quiet",
    ]
    logger.info(f"Menjalankan IQ-TREE 2: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    treefile = Path(str(out_prefix) + ".treefile")
    if res.returncode != 0 or not treefile.exists():
        logger.warning(f"IQ-TREE gagal (code {res.returncode}): {res.stderr[:400]}")
        return None

    tree = Phylo.read(treefile, "newick")
    out_tips = [t for t in tree.get_terminals() if outgroup_family in t.name]
    if out_tips:
        try:
            mrca = tree.common_ancestor(out_tips)
            if mrca != tree.root:
                tree.root_with_outgroup(mrca)
        except Exception:
            tree.root_with_outgroup(out_tips[0])
    Phylo.write(tree, treefile, "newick")
    return tree


def pilih_medoid_bersih_per_spesies(
    meta: pd.DataFrame,
    dist_df: pd.DataFrame,
    exclude_accs: set[str] | None = None,
) -> pd.DataFrame:
    """
    Pilih 1 sekuens medoid bersih per spesies:
    1. Singkirkan spesimen `Exclude_From_Reference` hasil audit GenBank.
    2. Hitung median jarak K2P masing-masing sekuens ke sesama spesies bersihnya.
    3. Pilih yang memiliki median jarak terkecil (paling representatif/sentral),
       dengan pemecah seri: prioritas sampel Indonesia lalu panjang sekuens terbesar.
    """
    excl = exclude_accs or set()
    clean_meta = meta[~meta["accession"].isin(excl)].copy()
    acc_to_id = {rid.split("|")[0]: rid for rid in dist_df.index}

    chosen_rows = []
    for sp, grp in clean_meta.groupby("species"):
        grp_ids = [acc_to_id[a] for a in grp["accession"] if a in acc_to_id]
        sub_mat = dist_df.loc[grp_ids, grp_ids].values.astype(float)
        id_to_med = {}
        for i, rid in enumerate(grp_ids):
            others = [sub_mat[i, j] for j in range(len(grp_ids)) if j != i]
            id_to_med[rid.split("|")[0]] = float(np.median(others)) if others else 0.0

        g = grp.copy()
        g["median_intra_k2p"] = g["accession"].map(id_to_med).fillna(9.9)
        g["is_id"] = g["country"].str.lower().eq("indonesia").astype(int)
        # Pembulatan 4 desimal agar perbedaan <0.0001 memecah seri lewat prioritas Indonesia & panjang
        g["med_round"] = g["median_intra_k2p"].round(4)
        best = g.sort_values(["med_round", "is_id", "length"], ascending=[True, False, False]).iloc[0]
        chosen_rows.append(best)

    return pd.DataFrame(chosen_rows)


def buat_fasta_perwakilan_spesies(
    aln_fasta: Path,
    meta_csv: Path,
    out_fasta: Path,
    dist_csv: Path | None = None,
    audit_csv: Path | None = None,
) -> pd.DataFrame:
    """Bangun FASTA perwakilan 1 medoid bersih per spesies (bebas spesimen salah label)."""
    meta = pd.read_csv(meta_csv)
    excl_accs = set()
    if audit_csv is not None and audit_csv.exists():
        adf = pd.read_csv(audit_csv)
        if "action_recommended" in adf.columns:
            excl_accs = set(adf.loc[adf["action_recommended"] == "Exclude_From_Reference", "accession"])

    if dist_csv is not None and dist_csv.exists():
        dist_df = pd.read_csv(dist_csv, index_col=0)
        best = pilih_medoid_bersih_per_spesies(meta, dist_df, excl_accs)
    else:
        clean_meta = meta[~meta["accession"].isin(excl_accs)].copy()
        clean_meta["is_id"] = clean_meta["country"].str.lower().eq("indonesia").astype(int)
        best = clean_meta.sort_values(["is_id", "length"], ascending=[False, False]).drop_duplicates("species")

    best_acc = set(best["accession"])
    recs = [r for r in SeqIO.parse(aln_fasta, "fasta") if r.id.split("|")[0] in best_acc]
    for r in recs:
        parts = r.id.split("|")
        r.id = f"{parts[1]}|{parts[2]}"
        r.description = ""
    SeqIO.write(recs, out_fasta, "fasta")
    return best


def gambar_pohon(tree: Phylo.BaseTree.Tree, title: str, out_png: Path, show_bootstrap: bool = True) -> None:
    """Menggambar pohon filogenetik dengan pewarnaan label berdasarkan famili ikan."""
    n_tips = len(tree.get_terminals())
    fig_h = max(7.5, n_tips * 0.19)
    fig, ax = plt.subplots(figsize=(13, fig_h))

    def label_func(clade):
        if clade.is_terminal():
            return clade.name.replace("_", " ")
        return None

    def branch_label_func(clade):
        if show_bootstrap and not clade.is_terminal() and clade.confidence is not None:
            return f"{int(clade.confidence)}" if clade.confidence >= 70 else None
        return None

    def label_colors(name):
        for fam, col in FAM_COLORS.items():
            if fam in name:
                return col
        return "#333333"

    tree.ladderize()
    Phylo.draw(
        tree,
        label_func=label_func,
        branch_labels=branch_label_func,
        label_colors=label_colors,
        do_show=False,
        axes=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Substitusi per situs (panjang cabang)")
    ax.set_ylabel("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for fam, col in FAM_COLORS.items():
        ax.plot([], [], color=col, lw=4, label=fam)
    ax.legend(title="Famili", loc="lower left", frameon=True)

    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.savefig(out_png.with_suffix(".pdf"))
    plt.close()


def main():
    cfg = load_config()
    paths = get_paths(cfg)
    logger = setup_logger(paths["log_file"])
    logger.info("== Langkah 4: Rekonstruksi Pohon Filogenetik (Medoid Bersih & Uji Monofili) ==")

    trees_dir = PROJECT_DIR / "results" / "trees"
    aln_trim = paths["processed_dir"] / "coi_aligned_trimmed.fasta"
    meta_csv = paths["tables_dir"] / "02_aligned_metadata.csv"
    dist_csv = paths["tables_dir"] / "03_k2p_distance_matrix.csv"
    audit_csv = paths["tables_dir"] / "03b_genbank_audit.csv"
    outgroup = cfg["phylogeny"]["outgroup_family"]

    # 1. Pohon Neighbor-Joining (semua sekuens)
    nj_tree = bangun_pohon_nj(dist_csv, trees_dir / "nj_full.nwk", outgroup)
    gambar_pohon(
        nj_tree,
        "Pohon Filogenetik Neighbor-Joining (K2P) — Seluruh Sekuens COI",
        paths["figures_dir"] / "04_nj_full_tree.png",
        show_bootstrap=False,
    )

    # 2. Pohon Maximum-Likelihood IQ-TREE 2 (medoid bersih per spesies + seluruh sampel)
    iqtree_exe = PROJECT_DIR / "tools" / "iqtree-2.3.6-Windows" / "bin" / "iqtree2.exe"

    sp_fasta = paths["processed_dir"] / "coi_species_rep.fasta"
    rep_df = buat_fasta_perwakilan_spesies(aln_trim, meta_csv, sp_fasta, dist_csv=dist_csv, audit_csv=audit_csv)
    rep_df[["species", "family", "accession", "country", "length", "median_intra_k2p"]].to_csv(
        paths["tables_dir"] / "04_species_representatives.csv", index=False
    )
    em_rep = rep_df.loc[rep_df["species"] == "Epinephelus malabaricus", "accession"].iloc[0]
    logger.info(f"  Perwakilan medoid bersih Epinephelus malabaricus terpilih: {em_rep}")

    ml_sp_tree = jalankan_iqtree(
        sp_fasta,
        trees_dir / "iqtree_species",
        iqtree_exe,
        cfg["phylogeny"]["iqtree_model"],
        cfg["phylogeny"]["iqtree_ufboot"],
        outgroup,
        logger,
        seed=cfg["ml"]["random_state"],
    )
    if ml_sp_tree is not None:
        gambar_pohon(
            ml_sp_tree,
            "Pohon Filogenetik Maximum-Likelihood (IQ-TREE 2, UFBoot=1000) — Medoid Bersih per Spesies",
            paths["figures_dir"] / "04_species_tree_ml.png",
            show_bootstrap=True,
        )

    ml_full_tree = jalankan_iqtree(
        aln_trim,
        trees_dir / "iqtree_full",
        iqtree_exe,
        cfg["phylogeny"]["iqtree_model"],
        cfg["phylogeny"]["iqtree_ufboot"],
        outgroup,
        logger,
        seed=cfg["ml"]["random_state"],
    )
    if ml_full_tree is not None:
        gambar_pohon(
            ml_full_tree,
            "Pohon Filogenetik Maximum-Likelihood (IQ-TREE 2, UFBoot=1000) — Seluruh Sampel COI",
            paths["figures_dir"] / "04_full_tree_ml.png",
            show_bootstrap=True,
        )

    # 3. Uji Monofili Pohon Penuh (Mentah vs Pasca-Audit)
    div_mod = importlib.import_module("03b_diversity_selection")
    full_tf = trees_dir / "iqtree_full.treefile"
    if full_tf.exists():
        excl_accs = set()
        if audit_csv.exists():
            adf = pd.read_csv(audit_csv)
            if "action_recommended" in adf.columns:
                excl_accs = set(adf.loc[adf["action_recommended"] == "Exclude_From_Reference", "accession"])

        mono_raw = div_mod.cek_monofili_pohon(full_tf)
        mono_clean = div_mod.cek_monofili_pohon(full_tf, exclude_accs=excl_accs).rename(
            columns={
                "n_tips": "n_tips_post_audit",
                "n_tips_in_mrca": "n_tips_in_mrca_post_audit",
                "monophyletic": "monophyletic_post_audit",
            }
        )
        mono_merged = mono_raw.merge(mono_clean, on="species", how="left")
        mono_merged.to_csv(paths["tables_dir"] / "03b_monophyly_check.csv", index=False)
        n_raw = int(mono_merged["monophyletic"].sum())
        n_post = int(mono_merged["monophyletic_post_audit"].sum())
        logger.info(
            f"  Uji Monofili IQ-TREE 2: Raw={n_raw}/{len(mono_merged)} -> "
            f"Pasca-Audit={n_post}/{len(mono_merged)} spesies membentuk klad monofiletik murni."
        )

    log_iq = trees_dir / "iqtree_species.iqtree"
    if log_iq.exists():
        for line in log_iq.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Best-fit model according to BIC"):
                logger.info(f"IQ-TREE ModelFinder: {line}")
                break

    logger.info("Selesai Langkah 4.")


if __name__ == "__main__":
    main()
