"""
02_gene_association_and_discordance.py
======================================
Module 2 of ColiAudit:
- Performs genome-wide AMR gene/point-mutation association testing against
  laboratory AST phenotypes across 6 priority drugs using two-sided Fisher's
  Exact Test, Haldane-Anscombe Odds Ratios (95% CI), and Benjamini-Hochberg FDR.
- Classifies every statistically enriched determinant (FDR q < 0.05, OR >= 2)
  as either ON-TARGET MECHANISTIC or OFF-TARGET BYSTANDER (co-carriage on MDR
  plasmids/integrons).
- Quantifies Genotype-Phenotype Discordance (FDA/CLSI Very Major Error & Major
  Error) for transparent rule-based baselines, compares Clinical vs Environmental
  ciprofloxacin QRDR/PMQR penetrance, and runs a genotype quality-tag ablation
  (functional-only vs including PARTIAL/MISTRANSLATION).
- Generates CSV tables and Figure 2 (`results/figures/fig2_gene_association_and_cocarriage.png`).
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    benjamini_hochberg,
    build_mechanistic_matcher,
    compute_clinical_ast_metrics,
    load_config,
    parse_amr_genotypes,
    resolve_path,
)


def haldane_or_ci(a: int, b: int, c: int, d: int, pseudo: float = 0.5) -> tuple[float, float, float]:
    """
    Compute Haldane-Anscombe corrected Odds Ratio and 95% Wald CI on log-OR scale.
    Table layout:
      a = gene+ & R
      b = gene+ & S
      c = gene- & R
      d = gene- & S
    """
    aa, bb, cc, dd = a + pseudo, b + pseudo, c + pseudo, d + pseudo
    or_val = (aa * dd) / (bb * cc)
    se_log_or = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    log_or = math.log(or_val)
    ci_lo = math.exp(log_or - 1.96 * se_log_or)
    ci_hi = math.exp(log_or + 1.96 * se_log_or)
    return or_val, ci_lo, ci_hi


def classify_cipro_profile(genes: set[str]) -> str:
    """Stratify E. coli ciprofloxacin resistance mechanisms into 4 interpretable classes."""
    has_gyra = any(g.startswith("gyrA_") for g in genes)
    has_parc_or_pare = any(g.startswith(("parC_", "parE_")) for g in genes)
    gyra_cnt = sum(1 for g in genes if g.startswith("gyrA_"))
    has_qnr = any(g.startswith(("qnr", "qepA", "aac(6')-Ib-cr")) for g in genes)

    if (has_gyra and has_parc_or_pare) or gyra_cnt >= 2:
        return "Multi-QRDR\n(gyrA + parC/2x gyrA)"
    if has_gyra and not has_qnr:
        return "Single gyrA\nmutation only"
    if has_qnr and not has_gyra:
        return "Plasmid PMQR\n(qnr/qepA only)"
    if has_gyra and has_qnr:
        return "Single gyrA\n+ Plasmid PMQR"
    return "No known\nFQ determinant"


def run_gene_association_and_discordance(cfg: dict) -> None:
    clean_path = resolve_path(cfg["project"]["clean_cohort_file"])
    tables_dir = resolve_path("results/tables")
    figs_dir = resolve_path("results/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(clean_path, sep="\t", dtype=str, keep_default_na=False)
    df["gene_set"] = df["functional_amr_genes"].apply(
        lambda s: set(g for g in s.split(",") if g)
    )
    all_tags = tuple(cfg["qc"]["functional_tags"] + cfg["qc"]["excluded_tags"])
    df["gene_set_with_defective"] = df["AMR_genotypes"].apply(
        lambda s: set(parse_amr_genotypes(s, allowed_tags=all_tags))
    )

    min_carriers = int(cfg["stats"]["min_gene_carriers"])
    fdr_alpha = float(cfg["stats"]["fdr_alpha"])
    pseudo = float(cfg["stats"]["or_pseudocount"])

    all_assoc_rows: List[dict] = []
    bystander_summary_rows: List[dict] = []
    discordance_rows: List[dict] = []

    for dspec in cfg["target_drugs"]:
        drug = dspec["name"]
        display = dspec["display"]
        col = "ast_" + drug.replace("-", "_")
        is_mech = build_mechanistic_matcher(dspec["mechanistic_patterns"])

        sub = df.loc[df[col].isin(["R", "S"])].copy().reset_index(drop=True)
        y = (sub[col] == "R").astype(int).values
        n_r_tot = int(y.sum())
        n_s_tot = int((1 - y).sum())

        # Count carriers of each functional AMR gene
        gene_counts = Counter()
        for gset in sub["gene_set"]:
            for g in gset:
                gene_counts[g] += 1

        tested_genes = sorted([g for g, c in gene_counts.items() if c >= min_carriers])
        drug_assoc = []
        for g in tested_genes:
            has_g = np.fromiter((1 if g in gs else 0 for gs in sub["gene_set"]), dtype=int, count=len(sub))
            a = int(np.sum((has_g == 1) & (y == 1)))
            b = int(np.sum((has_g == 1) & (y == 0)))
            c = n_r_tot - a
            d = n_s_tot - b
            _, pval = fisher_exact([[a, b], [c, d]], alternative="two-sided")
            or_val, ci_lo, ci_hi = haldane_or_ci(a, b, c, d, pseudo=pseudo)
            mech_flag = is_mech(g)
            drug_assoc.append({
                "drug": drug,
                "display": display,
                "gene": g,
                "role": "On-Target Mechanistic" if mech_flag else "Off-Target Bystander",
                "is_mechanistic": mech_flag,
                "carriers_total": a + b,
                "carriers_R": a,
                "carriers_S": b,
                "noncarriers_R": c,
                "noncarriers_S": d,
                "ppv_pct": round(100.0 * a / max(a + b, 1), 2),
                "odds_ratio": round(or_val, 3),
                "log2_or": round(math.log2(or_val), 3),
                "or_ci95_low": round(ci_lo, 3),
                "or_ci95_high": round(ci_hi, 3),
                "p_value": pval,
            })

        drug_assoc_df = pd.DataFrame(drug_assoc)
        drug_assoc_df["fdr_q"] = benjamini_hochberg(drug_assoc_df["p_value"].values)
        drug_assoc_df["significant_enriched"] = (drug_assoc_df["fdr_q"] < fdr_alpha) & (drug_assoc_df["odds_ratio"] >= 2.0)
        drug_assoc_df = drug_assoc_df.sort_values(["fdr_q", "odds_ratio"], ascending=[True, False])
        all_assoc_rows.append(drug_assoc_df)

        sig_pos = drug_assoc_df[drug_assoc_df["significant_enriched"]]
        n_sig_mech = int(sig_pos["is_mechanistic"].sum())
        n_sig_byst = int((~sig_pos["is_mechanistic"]).sum())
        top_bystanders = sig_pos.loc[~sig_pos["is_mechanistic"]].sort_values("odds_ratio", ascending=False).head(3)["gene"].tolist()
        bystander_summary_rows.append({
            "drug": drug,
            "display": display,
            "n_genes_tested": len(drug_assoc_df),
            "n_sig_enriched_total": len(sig_pos),
            "n_sig_on_target": n_sig_mech,
            "n_sig_bystander": n_sig_byst,
            "pct_sig_bystander": round(100.0 * n_sig_byst / max(len(sig_pos), 1), 1),
            "top_bystander_genes": ", ".join(top_bystanders),
        })

        # Transparent On-Target Presence Rule Discordance Audit (All, Clinical, Environmental, + Defective Tag Sensitivity)
        for subset_label, mask, use_defective in [
            ("All (Functional tags only)", np.ones(len(sub), dtype=bool), False),
            ("All (Incl. PARTIAL/MISTRANSLATION)", np.ones(len(sub), dtype=bool), True),
            ("Clinical only", (sub["epi_type_clean"] == "clinical").values, False),
            ("Environmental/Other only", (sub["epi_type_clean"] == "environmental/other").values, False),
        ]:
            gcol = "gene_set_with_defective" if use_defective else "gene_set"
            sub_m = sub.loc[mask]
            y_m = y[mask]
            y_pred_rule = np.fromiter(
                (1 if any(is_mech(g) for g in gs) else 0 for gs in sub_m[gcol]),
                dtype=int,
                count=len(sub_m),
            )
            m = compute_clinical_ast_metrics(y_m, y_pred_rule)
            discordance_rows.append({
                "drug": drug,
                "display": display,
                "cohort": subset_label,
                **m,
            })

    assoc_df = pd.concat(all_assoc_rows, ignore_index=True)
    bystander_df = pd.DataFrame(bystander_summary_rows)
    discordance_df = pd.DataFrame(discordance_rows)

    assoc_df.to_csv(tables_dir / "02_gene_drug_associations.csv", index=False)
    bystander_df.to_csv(tables_dir / "02_bystander_cocarriage_summary.csv", index=False)
    discordance_df.to_csv(tables_dir / "02_genotype_phenotype_discordance.csv", index=False)

    # Ciprofloxacin Clinical vs Environmental mechanism penetrance breakdown
    cipro_sub = df.loc[df["ast_ciprofloxacin"].isin(["R", "S"])].copy()
    cipro_sub["profile"] = cipro_sub["gene_set"].apply(classify_cipro_profile)
    cipro_sub["is_R"] = (cipro_sub["ast_ciprofloxacin"] == "R").astype(int)
    cipro_rows = []
    profile_order = [
        "No known\nFQ determinant",
        "Plasmid PMQR\n(qnr/qepA only)",
        "Single gyrA\nmutation only",
        "Single gyrA\n+ Plasmid PMQR",
        "Multi-QRDR\n(gyrA + parC/2x gyrA)",
    ]
    for prof in profile_order:
        for dom in ["clinical", "environmental/other"]:
            p_df = cipro_sub[(cipro_sub["profile"] == prof) & (cipro_sub["epi_type_clean"] == dom)]
            n_tot = len(p_df)
            n_r = int(p_df["is_R"].sum())
            cipro_rows.append({
                "profile": prof.replace("\n", " "),
                "profile_multiline": prof,
                "epi_type": dom,
                "n_isolates": n_tot,
                "n_resistant": n_r,
                "pct_resistant": round(100.0 * n_r / max(n_tot, 1), 2),
            })
    cipro_pen_df = pd.DataFrame(cipro_rows)
    cipro_pen_df.to_csv(tables_dir / "02_ciprofloxacin_domain_penetrance.csv", index=False)

    _plot_fig2(bystander_df, assoc_df, cipro_pen_df, profile_order, figs_dir / "fig2_gene_association_and_cocarriage.png")

    print("[02] Completed Fisher+FDR association audit across 6 drugs:")
    for _, r in bystander_df.iterrows():
        print(
            f"     {r['display']:<14s}: {r['n_sig_enriched_total']:3d} FDR-sig enriched genes -> "
            f"{r['n_sig_on_target']:2d} On-Target vs {r['n_sig_bystander']:3d} Bystander ({r['pct_sig_bystander']:4.1f}%)"
        )
    print("[02] Ciprofloxacin Single gyrA / PMQR Penetrance (Clinical vs Environmental):")
    for _, r in cipro_pen_df.iterrows():
        print(f"     {r['profile']:<36s} | {r['epi_type']:<19s} | N={r['n_isolates']:4d} | R={r['pct_resistant']:5.1f}%")


def _plot_fig2(
    bystander_df: pd.DataFrame,
    assoc_df: pd.DataFrame,
    cipro_pen_df: pd.DataFrame,
    profile_order: List[str],
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#0F172A",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=300)

    # Panel A: Co-Carriage Bystander Burden per Drug
    ax = axes[0]
    y_pos = np.arange(len(bystander_df))
    on_t = bystander_df["n_sig_on_target"].values
    byst = bystander_df["n_sig_bystander"].values
    ax.barh(y_pos, on_t, color="#0F766E", label="On-Target Mechanistic")
    ax.barh(y_pos, byst, left=on_t, color="#E11D48", alpha=0.85, label="Off-Target Bystander (Co-Carriage)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bystander_df["display"].values, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("FDR-Significant Enriched AMR Genes (q < 0.05, OR >= 2)", fontsize=9, fontweight="bold")
    ax.set_title("A. Spurious Co-Carriage Signal Burden", fontsize=11, fontweight="bold", loc="left", pad=26)
    for i, r in bystander_df.iterrows():
        tot = r["n_sig_enriched_total"]
        ax.text(tot + 1.8, i, f"{r['pct_sig_bystander']:.0f}% bystander", va="center", fontsize=8.5, fontweight="bold", color="#9F1239")
    ax.set_xlim(0, bystander_df["n_sig_enriched_total"].max() * 1.36)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Top 12 Statistically Enriched Genes for Ceftriaxone (On-Target vs Bystander)
    ax = axes[1]
    cef = assoc_df[(assoc_df["drug"] == "ceftriaxone") & (assoc_df["significant_enriched"])].copy()
    # Select top 7 On-Target and top 5 Off-Target Bystanders by Odds Ratio (carriers >= 25) to illustrate contrast cleanly
    cef_filt = cef[cef["carriers_total"] >= 25]
    top_on = cef_filt[cef_filt["is_mechanistic"]].sort_values("odds_ratio", ascending=False).head(7)
    top_by = cef_filt[~cef_filt["is_mechanistic"]].sort_values("odds_ratio", ascending=False).head(5)
    top_plot = pd.concat([top_on, top_by], ignore_index=True).sort_values("log2_or", ascending=True)

    yp = np.arange(len(top_plot))
    colors = ["#0F766E" if m else "#E11D48" for m in top_plot["is_mechanistic"]]
    ax.hlines(yp, 0, top_plot["log2_or"], color=colors, linewidth=2.2, alpha=0.85)
    ax.scatter(top_plot["log2_or"], yp, color=colors, s=55, zorder=3)
    ax.set_yticks(yp)
    ax.set_yticklabels(top_plot["gene"].values, fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Effect Size: log2(Odds Ratio) for Ceftriaxone Resistance", fontsize=9, fontweight="bold")
    ax.set_title("B. Ceftriaxone: Mechanistic vs Bystander OR", fontsize=11, fontweight="bold", loc="left", pad=26)
    for i, (_, r) in enumerate(top_plot.iterrows()):
        ax.text(r["log2_or"] + 0.18, i, f"OR={r['odds_ratio']:.1f} (n={int(r['carriers_total'])})", va="center", fontsize=7.8, color="#1E293B")
    ax.set_xlim(0, top_plot["log2_or"].max() * 1.42)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel C: Ciprofloxacin Clinical vs Environmental Penetrance by Mechanism
    ax = axes[2]
    x = np.arange(len(profile_order))
    w = 0.38
    clin_vals, env_vals, clin_ns, env_ns = [], [], [], []
    for prof in profile_order:
        rc = cipro_pen_df[(cipro_pen_df["profile_multiline"] == prof) & (cipro_pen_df["epi_type"] == "clinical")].iloc[0]
        re_ = cipro_pen_df[(cipro_pen_df["profile_multiline"] == prof) & (cipro_pen_df["epi_type"] == "environmental/other")].iloc[0]
        clin_vals.append(rc["pct_resistant"])
        env_vals.append(re_["pct_resistant"])
        clin_ns.append(rc["n_isolates"])
        env_ns.append(re_["n_isolates"])

    short_labels = ["No FQ\ngene", "PMQR\nonly", "1x gyrA\nonly", "1x gyrA\n+ PMQR", "Multi-\nQRDR"]
    ax.bar(x - w / 2, clin_vals, width=w, color="#0F766E", label="Clinical (Human)")
    ax.bar(x + w / 2, env_vals, width=w, color="#D97706", label="Environmental / Food")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Phenotypic Ciprofloxacin Resistance (% R)", fontsize=9, fontweight="bold")
    ax.set_title("C. Ciprofloxacin Penetrance Shift (Clin vs Env)", fontsize=11, fontweight="bold", loc="left", pad=26)
    for i in range(len(x)):
        ax.text(x[i] - w / 2 - 0.02, clin_vals[i] + 1.8, f"{clin_vals[i]:.0f}%\n({clin_ns[i]})", ha="center", va="bottom", fontsize=7.0, color="#0F766E", fontweight="bold")
        ax.text(x[i] + w / 2 + 0.02, env_vals[i] + 1.8, f"{env_vals[i]:.0f}%\n({env_ns[i]})", ha="center", va="bottom", fontsize=7.0, color="#B45309", fontweight="bold")
    ax.set_ylim(0, 114)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.3)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "ColiAudit Mechanistic vs. Co-Carriage Association Audit & One-Health Penetrance Shift",
        fontsize=12,
        fontweight="bold",
        y=0.99,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    run_gene_association_and_discordance(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
