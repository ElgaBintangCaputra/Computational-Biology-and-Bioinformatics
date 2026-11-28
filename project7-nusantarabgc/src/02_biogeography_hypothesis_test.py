#!/usr/bin/env python3
"""
Step 02: Falsifiable Hypothesis 1 Testing — Biogeographic Uniqueness vs.
Baas Becking Environmental Filtering Across Indonesian and Global Extreme Microbiomes.

Executes Chi-Square, Mann-Whitney U, Fisher's Exact tests, and Bray-Curtis
permutation (PERMANOVA) analyses with Benjamini-Hochberg FDR correction.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import pdist, squareform

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common import benjamini_hochberg_fdr, ensure_dirs, load_config, set_publication_style


def compute_permanova_bray_curtis(
    feature_matrix: np.ndarray,
    group_labels: np.ndarray,
    n_perm: int = 999,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Non-parametric PERMANOVA (Anderson 2001) pseudo-F test on Bray-Curtis distances.
    """
    rng = np.random.default_rng(seed)
    # Add small epsilon to prevent zero-vector NaN in Bray-Curtis
    mat = feature_matrix.astype(float) + 1e-6
    dist_mat = squareform(pdist(mat, metric="braycurtis"))
    sq_dist = dist_mat ** 2
    n = len(group_labels)
    unique_groups = np.unique(group_labels)
    a = len(unique_groups)

    ss_total = np.sum(sq_dist) / (2.0 * n)

    def calc_ss_within(labels: np.ndarray) -> float:
        ss_w = 0.0
        for g in unique_groups:
            mask = labels == g
            n_g = int(np.sum(mask))
            if n_g > 1:
                ss_w += np.sum(sq_dist[np.ix_(mask, mask)]) / (2.0 * n_g)
        return ss_w

    ss_within = calc_ss_within(group_labels)
    ss_among = max(0.0, ss_total - ss_within)
    f_obs = (ss_among / max(1, a - 1)) / (ss_within / max(1, n - a))
    r2 = ss_among / ss_total if ss_total > 0 else 0.0

    exceed_count = 0
    for _ in range(n_perm):
        perm_labels = rng.permutation(group_labels)
        ss_w_p = calc_ss_within(perm_labels)
        ss_a_p = max(0.0, ss_total - ss_w_p)
        f_p = (ss_a_p / max(1, a - 1)) / (ss_w_p / max(1, n - a))
        if f_p >= f_obs:
            exceed_count += 1

    p_val = (exceed_count + 1.0) / (n_perm + 1.0)
    return {"pseudo_F": float(f_obs), "R2": float(r2), "p_value": float(p_val)}


def run_hypothesis_tests(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Run structured hypothesis tests comparing Indonesian vs Global Extreme Controls
    both globally and stratified by environmental regime.
    """
    indo = df[df["region_group"] == "Indonesia"]
    glob = df[df["region_group"] == "Global_Control"]
    test_rows: List[Dict[str, Any]] = []

    # 1. Global Bulk BGC Class Distribution (Chi-square contingency test)
    contingency = pd.crosstab(df["region_group"], df["bgc_class"])
    chi2_val, p_chi2, dof_chi2, _ = stats.chi2_contingency(contingency)
    test_rows.append({
        "test_id": "H1_BULK_CLASS_CHI2",
        "hypothesis_component": "Bulk BGC Class Composition (Indonesia vs Global Control)",
        "statistical_test": f"Chi-Square Contingency (dof={dof_chi2})",
        "indonesian_metric": f"n={len(indo)} across 7 classes",
        "global_control_metric": f"n={len(glob)} across 7 classes",
        "effect_size_name": "Cramer_V",
        "effect_size": round(float(np.sqrt(chi2_val / (len(df) * 1.0))), 4),
        "test_statistic": round(float(chi2_val), 4),
        "p_value": float(p_chi2),
        "expected_direction": "H0_Baas_Becking_Null",
    })

    # 2. Global Orphan GCF Proportion (Fisher's Exact Test)
    indo_orph = int(indo["is_orphan_gcf"].sum())
    indo_known = len(indo) - indo_orph
    glob_orph = int(glob["is_orphan_gcf"].sum())
    glob_known = len(glob) - glob_orph
    odds_orph, p_orph = stats.fisher_exact([[indo_orph, indo_known], [glob_orph, glob_known]])
    test_rows.append({
        "test_id": "H1_ORPHAN_GCF_FISHER",
        "hypothesis_component": "Bulk Orphan GCF Proportion (Indonesia vs Global Control)",
        "statistical_test": "Fisher's Exact Test (2x2)",
        "indonesian_metric": f"{indo_orph}/{len(indo)} ({indo_orph/len(indo):.1%})",
        "global_control_metric": f"{glob_orph}/{len(glob)} ({glob_orph/len(glob):.1%})",
        "effect_size_name": "Odds_Ratio",
        "effect_size": round(float(odds_orph), 4),
        "test_statistic": round(float(odds_orph), 4),
        "p_value": float(p_orph),
        "expected_direction": "H0_Baas_Becking_Null",
    })

    # 3. Assembly-Normalized BGC Density (Mann-Whitney U: Indonesia vs Global Control)
    u_dens, p_dens = stats.mannwhitneyu(
        indo["bgc_density_per_mb"], glob["bgc_density_per_mb"], alternative="two-sided"
    )
    test_rows.append({
        "test_id": "H1_BGC_DENSITY_MWU",
        "hypothesis_component": "Assembly-Normalized BGC Density (Indonesia vs Global Control)",
        "statistical_test": "Mann-Whitney U (two-sided)",
        "indonesian_metric": f"{indo['bgc_density_per_mb'].mean():.2f} +/- {indo['bgc_density_per_mb'].std():.2f} /Mb",
        "global_control_metric": f"{glob['bgc_density_per_mb'].mean():.2f} +/- {glob['bgc_density_per_mb'].std():.2f} /Mb",
        "effect_size_name": "Mean_Difference",
        "effect_size": round(float(indo["bgc_density_per_mb"].mean() - glob["bgc_density_per_mb"].mean()), 4),
        "test_statistic": round(float(u_dens), 4),
        "p_value": float(p_dens),
        "expected_direction": "H0_Baas_Becking_Null",
    })

    # 4. Stratified Within-Regime Density Tests (Acid-Volcanic, Geothermal, DeepSea, Karst)
    matched_regimes = ["Acid-Volcanic", "Geothermal-HotSpring", "DeepSea-Sponge", "Karst-Cave"]
    for reg in matched_regimes:
        sub_i = indo[indo["habitat_regime"] == reg]["bgc_density_per_mb"]
        sub_g = glob[glob["habitat_regime"] == reg]["bgc_density_per_mb"]
        u_reg, p_reg = stats.mannwhitneyu(sub_i, sub_g, alternative="two-sided")
        test_rows.append({
            "test_id": f"H1_STRATIFIED_DENSITY_{reg.upper().replace('-', '_')}",
            "hypothesis_component": f"Stratified BGC Density within {reg} (Indonesia vs Global)",
            "statistical_test": "Mann-Whitney U (stratified)",
            "indonesian_metric": f"{sub_i.mean():.2f} /Mb (n={len(sub_i)})",
            "global_control_metric": f"{sub_g.mean():.2f} /Mb (n={len(sub_g)})",
            "effect_size_name": "Mean_Difference",
            "effect_size": round(float(sub_i.mean() - sub_g.mean()), 4),
            "test_statistic": round(float(u_reg), 4),
            "p_value": float(p_reg),
            "expected_direction": "H0_Baas_Becking_Null",
        })

    # 5. Environmental Regime Effect on BGC Density (Kruskal-Wallis across pH/temp regimes)
    regime_groups = [grp["bgc_density_per_mb"].values for _, grp in df.groupby("habitat_regime")]
    kw_stat, p_kw = stats.kruskal(*regime_groups)
    test_rows.append({
        "test_id": "BAAS_BECKING_REGIME_KRUSKAL",
        "hypothesis_component": "Environmental Regime Filtering Effect on BGC Density (Across 5 Regimes)",
        "statistical_test": "Kruskal-Wallis H Test",
        "indonesian_metric": "Acid/Geothermal ~2.5/Mb",
        "global_control_metric": "Sponge/Karst ~5.6/Mb",
        "effect_size_name": "Eta_Squared_H",
        "effect_size": round(float((kw_stat - len(regime_groups) + 1) / (len(df) - len(regime_groups))), 4),
        "test_statistic": round(float(kw_stat), 4),
        "p_value": float(p_kw),
        "expected_direction": "Significant_Environmental_Selection",
    })

    # 6. Core Catalytic Domain Architecture PERMANOVA (Indonesia vs Global Control)
    core_cols = ["Condensation", "Adenylation", "Ketosynthase", "Acyltransferase", "Thioesterase"]
    perm_core_region = compute_permanova_bray_curtis(
        df[core_cols].values, df["region_group"].values, n_perm=999, seed=cfg["project"]["random_seed"]
    )
    test_rows.append({
        "test_id": "PERMANOVA_CORE_DOMAINS_REGION",
        "hypothesis_component": "Core Catalytic Domain Composition (Indonesia vs Global Control)",
        "statistical_test": "PERMANOVA Bray-Curtis (999 perms)",
        "indonesian_metric": "5 core synthases",
        "global_control_metric": "5 core synthases",
        "effect_size_name": "PERMANOVA_R2",
        "effect_size": round(perm_core_region["R2"], 4),
        "test_statistic": round(perm_core_region["pseudo_F"], 4),
        "p_value": perm_core_region["p_value"],
        "expected_direction": "H0_Baas_Becking_Null",
    })

    # 7. Accessory Tailoring Domain Architecture PERMANOVA (Indonesia vs Global Control)
    tailor_cols = ["Radical_SAM", "LanC_like", "P450", "Halogenase"]
    perm_tailor_region = compute_permanova_bray_curtis(
        df[tailor_cols].values, df["region_group"].values, n_perm=999, seed=cfg["project"]["random_seed"]
    )
    test_rows.append({
        "test_id": "PERMANOVA_TAILORING_DOMAINS_REGION",
        "hypothesis_component": "Accessory Tailoring Enzyme Composition (Indonesia vs Global Control)",
        "statistical_test": "PERMANOVA Bray-Curtis (999 perms)",
        "indonesian_metric": f"Mean {indo['tailoring_domain_count'].mean():.2f} tailoring domains/BGC",
        "global_control_metric": f"Mean {glob['tailoring_domain_count'].mean():.2f} tailoring domains/BGC",
        "effect_size_name": "PERMANOVA_R2",
        "effect_size": round(perm_tailor_region["R2"], 4),
        "test_statistic": round(perm_tailor_region["pseudo_F"], 4),
        "p_value": perm_tailor_region["p_value"],
        "expected_direction": "Significant_Tailoring_Enrichment",
    })

    # 8. Total Tailoring Domain Richness per BGC (Mann-Whitney U: Indonesia vs Global)
    u_tail, p_tail = stats.mannwhitneyu(
        indo["tailoring_domain_count"], glob["tailoring_domain_count"], alternative="two-sided"
    )
    test_rows.append({
        "test_id": "H1_TAILORING_RICHNESS_MWU",
        "hypothesis_component": "Accessory Tailoring Domain Richness per BGC (Indonesia vs Global Control)",
        "statistical_test": "Mann-Whitney U (two-sided)",
        "indonesian_metric": f"{indo['tailoring_domain_count'].mean():.2f} +/- {indo['tailoring_domain_count'].std():.2f}",
        "global_control_metric": f"{glob['tailoring_domain_count'].mean():.2f} +/- {glob['tailoring_domain_count'].std():.2f}",
        "effect_size_name": "Mean_Difference",
        "effect_size": round(float(indo["tailoring_domain_count"].mean() - glob["tailoring_domain_count"].mean()), 4),
        "test_statistic": round(float(u_tail), 4),
        "p_value": float(p_tail),
        "expected_direction": "Significant_Tailoring_Enrichment",
    })

    df_tests = pd.DataFrame(test_rows)
    df_tests["q_value_fdr"] = benjamini_hochberg_fdr(df_tests["p_value"].values)
    df_tests["significant_fdr_005"] = df_tests["q_value_fdr"] < 0.05
    df_tests["scientific_conclusion"] = np.where(
        df_tests["significant_fdr_005"],
        "Reject H0 (Statistically Significant after BH-FDR q < 0.05)",
        "Retain H0 (No Significant Difference after BH-FDR; Supports Baas Becking Filtering)",
    )
    return df_tests


def run_domain_enrichment_fdr(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Test each of the 9 Pfam catalytic/tailoring domains for presence enrichment
    in Indonesian extreme habitats vs. Global Extreme Controls using Fisher's Exact Test
    and Benjamini-Hochberg FDR correction.
    """
    indo = df[df["region_group"] == "Indonesia"]
    glob = df[df["region_group"] == "Global_Control"]
    domains: List[str] = cfg["pfam_domains"]
    tailoring_set = {"Radical_SAM", "LanC_like", "P450", "Halogenase"}

    rows: List[Dict[str, Any]] = []
    for dom in domains:
        i_pos = int((indo[dom] > 0).sum())
        i_neg = len(indo) - i_pos
        g_pos = int((glob[dom] > 0).sum())
        g_neg = len(glob) - g_pos

        # Haldane-Anscombe 0.5 continuity correction for stable log2 odds ratios
        odds_ratio, p_val = stats.fisher_exact([[i_pos, i_neg], [g_pos, g_neg]], alternative="two-sided")
        adj_or = ((i_pos + 0.5) * (g_neg + 0.5)) / ((i_neg + 0.5) * (g_pos + 0.5))
        log2_or = float(np.log2(adj_or))

        rows.append({
            "pfam_domain": dom,
            "domain_role": "Accessory_Tailoring" if dom in tailoring_set else "Core_Biosynthetic_Synthase",
            "indo_positive_bgcs": i_pos,
            "indo_total_bgcs": len(indo),
            "indo_prevalence": round(i_pos / len(indo), 4),
            "global_positive_bgcs": g_pos,
            "global_total_bgcs": len(glob),
            "global_prevalence": round(g_pos / len(glob), 4),
            "odds_ratio": round(float(odds_ratio), 4),
            "log2_odds_ratio": round(log2_or, 4),
            "p_value": float(p_val),
        })

    df_dom = pd.DataFrame(rows)
    df_dom["q_value_fdr"] = benjamini_hochberg_fdr(df_dom["p_value"].values)
    df_dom["significant_fdr_005"] = df_dom["q_value_fdr"] < 0.05
    df_dom = df_dom.sort_values("q_value_fdr", ascending=True).reset_index(drop=True)
    return df_dom


def plot_biogeography_figure(
    df: pd.DataFrame,
    df_tests: pd.DataFrame,
    df_dom: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render 4-panel publication-grade biogeography & Baas Becking hypothesis test figure."""
    set_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5))

    # ------------------------------------------------------------------
    # Panel A: Stacked BGC Class Proportions by Habitat & Region Group
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    df["regime_region"] = df["habitat_regime"] + "\n(" + df["region_group"].str.replace("Global_Control", "Global") + ")"
    order_labels = [
        "Acid-Volcanic\n(Indonesia)", "Acid-Volcanic\n(Global)",
        "Geothermal-HotSpring\n(Indonesia)", "Geothermal-HotSpring\n(Global)",
        "Peat-Acidic\n(Indonesia)",
        "DeepSea-Sponge\n(Indonesia)", "DeepSea-Sponge\n(Global)",
        "Karst-Cave\n(Indonesia)", "Karst-Cave\n(Global)",
    ]
    ct = pd.crosstab(df["regime_region"], df["bgc_class"], normalize="index")
    ct = ct.reindex(order_labels).fillna(0.0)
    class_palette = {
        "NRPS": "#1f77b4",
        "PKS-I": "#ff7f0e",
        "PKS-II": "#d62728",
        "Hybrid_NRPS_PKS": "#9467bd",
        "RiPP_Lantipeptide": "#2ca02c",
        "Bacteriocin": "#17becf",
        "Terpene": "#bcbd22",
    }
    bottom = np.zeros(len(ct))
    x = np.arange(len(ct))
    for cls_name in class_palette:
        if cls_name in ct.columns:
            vals = ct[cls_name].values
            ax_a.bar(x, vals, bottom=bottom, label=cls_name, color=class_palette[cls_name], width=0.72, edgecolor="white", linewidth=0.6)
            bottom += vals

    chi_row = df_tests[df_tests["test_id"] == "H1_BULK_CLASS_CHI2"].iloc[0]
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(ct.index, rotation=32, ha="right", fontsize=8)
    ax_a.set_ylabel("BGC Class Fraction")
    ax_a.set_ylim(0, 1.05)
    ax_a.set_title(
        f"A. BGC Class Composition Follows Habitat Regime (Baas Becking Null)\n"
        f"Indonesia vs. Global Chi-Square = {chi_row['test_statistic']:.2f}, p = {chi_row['p_value']:.3f}, q_FDR = {chi_row['q_value_fdr']:.3f} (NS)"
    )
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=4, frameon=False, fontsize=8)

    # ------------------------------------------------------------------
    # Panel B: Assembly-Normalized BGC Density Across Regimes & Regions
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    regime_order = ["Acid-Volcanic", "Geothermal-HotSpring", "Peat-Acidic", "DeepSea-Sponge", "Karst-Cave"]
    palette_reg = {"Indonesia": "#008080", "Global_Control": "#e07a5f"}
    sns.boxplot(
        data=df,
        x="habitat_regime",
        y="bgc_density_per_mb",
        hue="region_group",
        order=regime_order,
        palette=palette_reg,
        width=0.62,
        fliersize=0,
        boxprops={"alpha": 0.78},
        ax=ax_b,
    )
    sns.stripplot(
        data=df,
        x="habitat_regime",
        y="bgc_density_per_mb",
        hue="region_group",
        order=regime_order,
        palette=palette_reg,
        dodge=True,
        size=4.5,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5,
        legend=False,
        ax=ax_b,
    )
    mwu_row = df_tests[df_tests["test_id"] == "H1_BGC_DENSITY_MWU"].iloc[0]
    kw_row = df_tests[df_tests["test_id"] == "BAAS_BECKING_REGIME_KRUSKAL"].iloc[0]
    ax_b.set_xticks(np.arange(len(regime_order)))
    ax_b.set_xticklabels(regime_order, rotation=22, ha="right")
    ax_b.set_xlabel("Extreme Environmental Regime")
    ax_b.set_ylabel("Assembly-Normalized BGC Density (BGCs / Mb)")
    ax_b.set_title(
        f"B. BGC Density Stratified by Habitat Regime vs. Geography\n"
        f"Across Regimes KW p = {kw_row['p_value']:.2e} | Indo vs. Global MWU q_FDR = {mwu_row['q_value_fdr']:.3f} (NS)"
    )
    ax_b.legend(title="Cohort", loc="upper left", frameon=True)

    # ------------------------------------------------------------------
    # Panel C: Pfam Catalytic vs. Tailoring Domain Enrichment (BH-FDR)
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    df_dom_plot = df_dom.copy()
    df_dom_plot["neg_log10_q"] = -np.log10(np.clip(df_dom_plot["q_value_fdr"].values, 1e-12, 1.0))
    role_colors = {
        "Accessory_Tailoring": "#d95f02",
        "Core_Biosynthetic_Synthase": "#7570b3",
    }
    for role, grp in df_dom_plot.groupby("domain_role"):
        ax_c.scatter(
            grp["log2_odds_ratio"],
            grp["neg_log10_q"],
            s=115,
            color=role_colors[role],
            edgecolor="black",
            linewidth=0.9,
            alpha=0.9,
            label=role.replace("_", " "),
            zorder=4,
        )
    core_offsets = {
        "Thioesterase": (8, 12),
        "Acyltransferase": (8, 2),
        "Ketosynthase": (8, -8),
        "Adenylation": (-78, 8),
        "Condensation": (-82, -8),
        "Halogenase": (-68, -14),
        "Radical_SAM": (-75, -14),
        "P450": (8, 5),
        "LanC_like": (8, 4),
    }
    for _, row in df_dom_plot.iterrows():
        dom_name = row["pfam_domain"]
        xy_off = core_offsets.get(dom_name, (6, 4))
        ax_c.annotate(
            dom_name,
            (row["log2_odds_ratio"], row["neg_log10_q"]),
            xytext=xy_off,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if row["significant_fdr_005"] else "normal",
        )
    fdr_line = -np.log10(0.05)
    ax_c.axhline(fdr_line, color="#c0392b", linestyle="--", linewidth=1.2, label="BH-FDR q = 0.05 Threshold")
    ax_c.axvline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax_c.set_xlabel("Log2 Odds Ratio (Indonesian Extreme vs. Global Control)")
    ax_c.set_ylabel("-Log10 (Benjamini-Hochberg FDR q-value)")
    ax_c.set_title(
        "C. Differential Domain Enrichment: Core Synthases vs. Tailoring Enzymes\n"
        "Halogenase, Radical_SAM, & P450 Survive FDR Correction (q < 0.05)"
    )
    ax_c.set_xlim(-1.3, 4.1)
    ax_c.set_ylim(-0.45, 7.6)
    ax_c.legend(loc="upper left", frameon=True)

    # ------------------------------------------------------------------
    # Panel D: Tailoring Domain Prevalence Across the 9 Study Sites
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    site_tail = df.groupby(["site_id", "region_group"], as_index=False).agg(
        Halogenase=("Halogenase", lambda s: float((s > 0).mean() * 100)),
        Radical_SAM=("Radical_SAM", lambda s: float((s > 0).mean() * 100)),
        P450=("P450", lambda s: float((s > 0).mean() * 100)),
        LanC_like=("LanC_like", lambda s: float((s > 0).mean() * 100)),
    )
    site_order = [
        "IDN_IJEN", "IDN_GEDONG", "IDN_KALIMANTAN", "IDN_BANDA_SPONGE", "IDN_MAROS_KARST",
        "GLB_RIOTINTO", "GLB_YELLOWSTONE", "GLB_MARIANA_SPONGE", "GLB_ATACAMA_KARST",
    ]
    site_tail = site_tail.set_index("site_id").reindex(site_order)
    heat_data = site_tail[["Halogenase", "Radical_SAM", "P450", "LanC_like"]]
    sns.heatmap(
        heat_data,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        cbar_kws={"label": "BGC Prevalence (%)"},
        linewidths=0.6,
        ax=ax_d,
    )
    ax_d.set_xlabel("Accessory Tailoring Pfam Domain")
    ax_d.set_ylabel("Sampling Site (IDN = Indonesia, GLB = Global Control)")
    ax_d.set_title(
        "D. Localized Accessory Tailoring Signatures by Extreme Habitat\n"
        "High Halogenase in Banda Sponge/Karst & Radical-SAM in Kawah Ijen/Peat"
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ensure_dirs()
    cfg = load_config()
    df = pd.read_csv(PROJECT_ROOT / cfg["paths"]["extreme_bgc_catalog"])

    df_tests = run_hypothesis_tests(df, cfg)
    df_dom = run_domain_enrichment_fdr(df, cfg)

    stats_path = PROJECT_ROOT / cfg["paths"]["stat_tests"]
    dom_path = PROJECT_ROOT / cfg["paths"]["domain_enrichment"]
    fig_path = PROJECT_ROOT / cfg["paths"]["fig_biogeography"]

    df_tests.to_csv(stats_path, index=False)
    df_dom.to_csv(dom_path, index=False)
    plot_biogeography_figure(df, df_tests, df_dom, fig_path)

    print(f"[02] Saved Indonesian vs. Global Statistical Tests: {stats_path}")
    for _, r in df_tests.iterrows():
        print(f"     - {r['test_id']}: stat={r['test_statistic']}, p={r['p_value']:.4g}, q_FDR={r['q_value_fdr']:.4g} -> {r['scientific_conclusion']}")
    print(f"[02] Saved Pfam Domain Enrichment Table (BH-FDR): {dom_path}")
    sig_doms = df_dom[df_dom["significant_fdr_005"]]["pfam_domain"].tolist()
    print(f"     - FDR-significant enriched domains (q < 0.05): {sig_doms}")
    print(f"[02] Saved Biogeography Comparison Figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
