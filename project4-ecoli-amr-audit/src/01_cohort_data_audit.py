"""
01_cohort_data_audit.py
=======================
Module 1 of ColiAudit:
- Verifies SHA-256 provenance of the raw NCBI Pathogen Detection E. coli AST cohort.
- Audits non-actionable AST records (ND/I/DD/NS-only isolates), missing assembly
  accessions, genome assembly quality, and AMRFinderPlus genotype quality tags
  (COMPLETE/POINT/HMM vs PARTIAL/MISTRANSLATION).
- Quantifies geographic and BioProject sampling concentration bias and One-Health
  (clinical vs environmental/other) stratification.
- Exports clean cohort (`data/processed/ecoli_ast_clean.tsv.gz`), CSV audit tables,
  and publication-grade Figure 1 (`results/figures/fig1_cohort_bias_audit.png`).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    load_config,
    make_snp_cluster_group,
    normalize_country,
    parse_amr_genotype_tags,
    parse_amr_genotypes,
    parse_ast_phenotypes,
    resolve_path,
    sha256_file,
)


def run_cohort_audit(cfg: dict) -> dict:
    raw_path = resolve_path(cfg["project"]["raw_cohort_file"])
    manifest_path = resolve_path(cfg["project"]["manifest_file"])
    clean_path = resolve_path(cfg["project"]["clean_cohort_file"])
    tables_dir = resolve_path("results/tables")
    figs_dir = resolve_path("results/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    clean_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Provenance SHA-256 verification
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(raw_path)
    expected_sha = manifest["output_sha256"]
    if actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {raw_path.name}: {actual_sha} != {expected_sha}")
    print(f"[01] Verified raw cohort SHA-256: {actual_sha[:16]}... ({manifest['release_id']})")

    df = pd.read_csv(raw_path, sep="\t", dtype=str, keep_default_na=False)
    n_raw = len(df)

    # 2. Parse AST phenotypes and audit non-actionable entries (ND / I / DD / NS)
    ast_maps = df["AST_phenotypes"].apply(parse_ast_phenotypes)
    all_status_counts = Counter()
    for m in ast_maps:
        all_status_counts.update(m.values())

    has_binary_rs = ast_maps.apply(lambda m: any(v in ("R", "S") for v in m.values()))
    n_nd_or_nonbinary_only = int((~has_binary_rs).sum())
    n_missing_asm_raw = int((df["asm_acc"].isin(["", "NULL"])).sum())

    # Filter to actionable binary R/S isolates
    clean = df.loc[has_binary_rs].copy().reset_index(drop=True)
    clean_ast_maps = ast_maps.loc[has_binary_rs].reset_index(drop=True)
    n_valid_rs = len(clean)

    # Check assembly quality within binary R/S cohort
    n_missing_asm_valid = int((clean["asm_acc"].isin(["", "NULL"])).sum())
    len_bp = pd.to_numeric(clean["asm_stats_length_bp"], errors="coerce")
    n_contig = pd.to_numeric(clean["asm_stats_n_contig"], errors="coerce")
    n50 = pd.to_numeric(clean["asm_stats_contig_n50"], errors="coerce")

    qc_min_len = cfg["qc"]["ecoli_min_length_bp"]
    qc_max_len = cfg["qc"]["ecoli_max_length_bp"]
    qc_max_ctg = cfg["qc"]["ecoli_max_contigs"]
    qc_pass = (
        len_bp.between(qc_min_len, qc_max_len)
        & (n_contig <= qc_max_ctg)
        & len_bp.notna()
        & n_contig.notna()
    )
    n_qc_pass = int(qc_pass.sum())

    # Normalize metadata
    clean["country"] = clean["geo_loc_name"].apply(normalize_country)
    clean["snp_group"] = make_snp_cluster_group(clean)
    clean["is_clustered"] = (clean["PDS_acc"].str.strip() != "") & (clean["PDS_acc"].str.upper() != "NULL")
    clean["epi_type_clean"] = np.where(
        clean["epi_type"].str.lower() == "clinical",
        "clinical",
        np.where(clean["epi_type"].str.lower().str.contains("environmental"), "environmental/other", "unknown"),
    )

    # 3. Audit AMRFinderPlus genotype quality tags
    functional_tags = tuple(cfg["qc"]["functional_tags"])
    excluded_tags = set(cfg["qc"]["excluded_tags"])
    tag_counter = Counter()
    n_func_list = []
    n_defect_list = []
    func_gene_strs = []

    for gstr in clean["AMR_genotypes"]:
        pairs = parse_amr_genotype_tags(gstr)
        for _, tg in pairs:
            tag_counter[tg] += 1
        func_genes = parse_amr_genotypes(gstr, allowed_tags=functional_tags)
        defect_cnt = sum(1 for _, tg in pairs if tg in excluded_tags)
        n_func_list.append(len(func_genes))
        n_defect_list.append(defect_cnt)
        func_gene_strs.append(",".join(func_genes))

    clean["functional_amr_genes"] = func_gene_strs
    clean["n_functional_amr"] = n_func_list
    clean["n_defective_amr"] = n_defect_list

    # Add binary target columns for the 6 target drugs
    drug_specs = cfg["target_drugs"]
    drug_rows = []
    for dspec in drug_specs:
        dname = dspec["name"]
        col_name = "ast_" + dname.replace("-", "_")
        vals = clean_ast_maps.apply(lambda m: m.get(dname, ""))
        clean[col_name] = vals

        # Count across ALL raw 10,992 isolates to show exact ND/I attrition per drug
        raw_vals = ast_maps.apply(lambda m: m.get(dname, ""))
        vc_raw = raw_vals[raw_vals != ""].value_counts()
        r_n = int(vc_raw.get("R", 0))
        s_n = int(vc_raw.get("S", 0))
        i_n = int(vc_raw.get("I", 0))
        nd_n = int(vc_raw.get("ND", 0))
        other_n = int(vc_raw.sum() - r_n - s_n - i_n - nd_n)
        bin_n = r_n + s_n

        sub_bin = clean.loc[clean[col_name].isin(["R", "S"])]
        clin_sub = sub_bin.loc[sub_bin["epi_type_clean"] == "clinical"]
        env_sub = sub_bin.loc[sub_bin["epi_type_clean"] == "environmental/other"]

        drug_rows.append({
            "drug": dname,
            "display": dspec["display"],
            "drug_class": dspec["drug_class"],
            "raw_total_records": int(vc_raw.sum()),
            "n_binary_rs": bin_n,
            "n_resistant": r_n,
            "n_susceptible": s_n,
            "n_intermediate": i_n,
            "n_not_determined": nd_n,
            "n_other_nonbinary": other_n,
            "pct_resistant_all": round(100.0 * r_n / max(bin_n, 1), 2),
            "n_clinical": len(clin_sub),
            "pct_resistant_clinical": round(100.0 * (clin_sub[col_name] == "R").mean(), 2),
            "n_environmental": len(env_sub),
            "pct_resistant_environmental": round(100.0 * (env_sub[col_name] == "R").mean(), 2),
            "n_bioprojects": int(sub_bin["bioproject_acc"].nunique()),
            "n_countries": int(sub_bin["country"].nunique()),
            "n_clustered_isolates": int(sub_bin["is_clustered"].sum()),
            "n_unique_snp_clusters": int(sub_bin.loc[sub_bin["is_clustered"], "PDS_acc"].nunique()),
        })

    drug_df = pd.DataFrame(drug_rows)
    drug_df.to_csv(tables_dir / "01_ast_status_and_drugs.csv", index=False)

    # 4. Attrition table
    attrition_df = pd.DataFrame([
        {"stage": "1. NCBI PDG000000004.6556 total rows scanned", "count": manifest["total_rows_scanned"], "pct_of_prev": 100.0, "notes": "Escherichia coli + Shigella release"},
        {"stage": "2. Filtered to Escherichia coli (taxid=562)", "count": manifest["total_ecoli_rows"], "pct_of_prev": round(100.0 * manifest["total_ecoli_rows"] / manifest["total_rows_scanned"], 2), "notes": "Excludes Shigella spp."},
        {"stage": "3. Non-empty AST_phenotypes field", "count": n_raw, "pct_of_prev": round(100.0 * n_raw / manifest["total_ecoli_rows"], 2), "notes": f"{n_missing_asm_raw} missing asm_acc in raw subset"},
        {"stage": "4. Actionable binary R/S AST (>=1 drug)", "count": n_valid_rs, "pct_of_prev": round(100.0 * n_valid_rs / n_raw, 2), "notes": f"Removed {n_nd_or_nonbinary_only} ({100.0*n_nd_or_nonbinary_only/n_raw:.1f}%) ND/I-only isolates"},
        {"stage": "5. Passing assembly QC (4.2-6.5 Mb, <=1000 contigs)", "count": n_qc_pass, "pct_of_prev": round(100.0 * n_qc_pass / n_valid_rs, 2), "notes": f"Median len={len_bp.median()/1e6:.2f} Mb, N50={n50.median()/1e3:.1f} kb; {n_missing_asm_valid} missing asm_acc"},
        {"stage": "6. Assigned to NCBI phylogenetic SNP cluster (PDS_acc)", "count": int(clean["is_clustered"].sum()), "pct_of_prev": round(100.0 * clean["is_clustered"].mean(), 2), "notes": f"{clean.loc[clean['is_clustered'], 'PDS_acc'].nunique()} unique SNP clusters; remaining are singletons"},
    ])
    attrition_df.to_csv(tables_dir / "01_cohort_attrition_audit.csv", index=False)

    # 5. AMR genotype tag quality table
    total_calls = sum(tag_counter.values())
    tag_df = pd.DataFrame([
        {
            "genotype_tag": tg,
            "call_count": cnt,
            "pct_of_calls": round(100.0 * cnt / max(total_calls, 1), 3),
            "policy": "RETAINED (functional)" if tg in functional_tags else "EXCLUDED (partial/defective)",
        }
        for tg, cnt in tag_counter.most_common()
    ])
    tag_df.to_csv(tables_dir / "01_amr_tag_quality_audit.csv", index=False)

    # 6. Geographic & BioProject sampling concentration bias
    bias_rows = []
    for rank, (bp, cnt) in enumerate(clean["bioproject_acc"].value_counts().head(15).items(), start=1):
        epi_mode = clean.loc[clean["bioproject_acc"] == bp, "epi_type_clean"].mode().iloc[0]
        ctry_mode = clean.loc[clean["bioproject_acc"] == bp, "country"].mode().iloc[0]
        bias_rows.append({
            "dimension": "BioProject",
            "rank": rank,
            "group": bp,
            "n_isolates": int(cnt),
            "pct_cohort": round(100.0 * cnt / n_valid_rs, 2),
            "dominant_epi_type": epi_mode,
            "dominant_country": ctry_mode,
        })
    for rank, (ctry, cnt) in enumerate(clean["country"].value_counts().head(15).items(), start=1):
        epi_mode = clean.loc[clean["country"] == ctry, "epi_type_clean"].mode().iloc[0]
        bias_rows.append({
            "dimension": "Country",
            "rank": rank,
            "group": ctry,
            "n_isolates": int(cnt),
            "pct_cohort": round(100.0 * cnt / n_valid_rs, 2),
            "dominant_epi_type": epi_mode,
            "dominant_country": ctry,
        })
    bias_df = pd.DataFrame(bias_rows)
    bias_df.to_csv(tables_dir / "01_sampling_bias_bioproject_country.csv", index=False)

    # Save cleaned processed cohort
    clean.to_csv(clean_path, sep="\t", index=False, compression="gzip")

    # 7. Publication Figure 1 (3 panels)
    _plot_fig1(clean, drug_df, n_raw, n_valid_rs, n_nd_or_nonbinary_only, figs_dir / "fig1_cohort_bias_audit.png")

    top3_ctry_pct = 100.0 * clean["country"].value_counts().head(3).sum() / n_valid_rs
    top3_bp_pct = 100.0 * clean["bioproject_acc"].value_counts().head(3).sum() / n_valid_rs
    print(f"[01] Clean binary-AST cohort saved: N={n_valid_rs:,} (removed {n_nd_or_nonbinary_only:,} ND/I-only = {100*n_nd_or_nonbinary_only/n_raw:.1f}%)")
    print(f"[01] Geographic concentration: Top 3 countries = {top3_ctry_pct:.1f}% | Top 3 BioProjects = {top3_bp_pct:.1f}%")
    print(f"[01] One-Health split: clinical={(clean['epi_type_clean']=='clinical').sum():,} | environmental/other={(clean['epi_type_clean']=='environmental/other').sum():,}")
    return {
        "n_raw": n_raw,
        "n_valid_rs": n_valid_rs,
        "n_nd_only": n_nd_or_nonbinary_only,
        "top3_ctry_pct": round(top3_ctry_pct, 2),
        "top3_bp_pct": round(top3_bp_pct, 2),
    }


def _plot_fig1(
    clean: pd.DataFrame,
    drug_df: pd.DataFrame,
    n_raw: int,
    n_valid_rs: int,
    n_nd_only: int,
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: Per-drug AST record composition (R, S, I, ND/Other)
    ax = axes[0]
    y_pos = np.arange(len(drug_df))
    r_vals = drug_df["n_resistant"].values
    s_vals = drug_df["n_susceptible"].values
    i_vals = drug_df["n_intermediate"].values
    nd_vals = drug_df["n_not_determined"].values + drug_df["n_other_nonbinary"].values

    ax.barh(y_pos, r_vals, color="#DC2626", label="Resistant (R)")
    ax.barh(y_pos, s_vals, left=r_vals, color="#2563EB", label="Susceptible (S)")
    ax.barh(y_pos, i_vals, left=r_vals + s_vals, color="#F59E0B", label="Intermediate (I)")
    ax.barh(y_pos, nd_vals, left=r_vals + s_vals + i_vals, color="#94A3B8", label="ND / Unusable")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(drug_df["display"].values, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Number of E. coli Isolates", fontsize=9.5, fontweight="bold")
    ax.set_title("A. AST Label Audit Across 6 Priority Drugs", fontsize=11, fontweight="bold", pad=38, loc="left")
    for i, row in drug_df.iterrows():
        tot = row["raw_total_records"]
        ax.text(tot + 120, i, f"{row['pct_resistant_all']:.1f}% R", va="center", fontsize=8.5, color="#0F172A", fontweight="bold")
    ax.set_xlim(0, drug_df["raw_total_records"].max() * 1.24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Clinical vs Environmental Resistance Prevalence Asymmetry
    ax = axes[1]
    h = 0.36
    ax.barh(y_pos - h / 2, drug_df["pct_resistant_clinical"].values, height=h, color="#0F766E", label="Clinical (Human)")
    ax.barh(y_pos + h / 2, drug_df["pct_resistant_environmental"].values, height=h, color="#D97706", label="Environmental / Food")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(drug_df["display"].values, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Laboratory Resistance Prevalence (% R)", fontsize=9.5, fontweight="bold")
    ax.set_title("B. One-Health Domain Prevalence Shift", fontsize=11, fontweight="bold", pad=38, loc="left")
    for i, row in drug_df.iterrows():
        ax.text(row["pct_resistant_clinical"] + 1.0, i - h / 2, f"{row['pct_resistant_clinical']:.1f}%", va="center", fontsize=8, color="#0F766E", fontweight="bold")
        ax.text(row["pct_resistant_environmental"] + 1.0, i + h / 2, f"{row['pct_resistant_environmental']:.1f}%", va="center", fontsize=8, color="#B45309", fontweight="bold")
    ax.set_xlim(0, 72)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel C: Geographic & BioProject Sampling Bias
    ax = axes[2]
    top_ctry = clean["country"].value_counts().head(6)
    other_ctry = len(clean) - top_ctry.sum()
    labels = list(top_ctry.index) + ["Other (26+ countries)"]
    counts = list(top_ctry.values) + [other_ctry]
    pcts = [100.0 * c / len(clean) for c in counts]
    colors = ["#1E3A8A", "#2563EB", "#3B82F6", "#60A5FA", "#93C5FD", "#BFDBFE", "#94A3B8"]

    yc = np.arange(len(labels))
    ax.barh(yc, pcts, color=colors)
    ax.set_yticks(yc)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Share of Valid Binary-AST Cohort (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("C. Geographic Surveillance Concentration", fontsize=11, fontweight="bold", pad=38, loc="left")
    for i, (cnt, pct) in enumerate(zip(counts, pcts)):
        ax.text(pct + 1.2, i, f"{pct:.1f}% ({cnt:,})", va="center", fontsize=8.5, color="#0F172A")
    ax.set_xlim(0, 95)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    top3_bp = 100.0 * clean["bioproject_acc"].value_counts().head(3).sum() / len(clean)
    fig.suptitle(
        f"ColiAudit Data Hygiene & Sampling Bias Audit (NCBI PDG000000004.6556 | Raw N={n_raw:,} → Valid Binary AST N={n_valid_rs:,}; "
        f"{n_nd_only:,} ND/I-Only Removed; Top 3 BioProjects = {top3_bp:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    run_cohort_audit(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
