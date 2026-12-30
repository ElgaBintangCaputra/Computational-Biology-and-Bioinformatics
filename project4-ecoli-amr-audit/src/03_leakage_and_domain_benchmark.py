"""
03_leakage_and_domain_benchmark.py
==================================
Module 3 of ColiAudit:
- Benchmarks 3 classifier families (LogisticRegression, LinearSVC, RandomForest)
  inside strictly leakage-free sklearn Pipelines (vocabulary fit inside train fold).
- Evaluates 6 generalization regimes across 6 priority antibiotics:
    1. Random Stratified 5-Fold CV (naive benchmark)
    2. SNP-Cluster StratifiedGroupKFold (phylogenetic outbreak-aware, PDS_acc)
    3. BioProject StratifiedGroupKFold (study/laboratory-aware)
    4. Country StratifiedGroupKFold (geographic-aware)
    5. One-Health Cross-Domain: Clinical -> Environmental/Other
    6. One-Health Cross-Domain: Environmental/Other -> Clinical
- Runs a controlled Mechanistic Feature Ablation (All Functional AMR Genes vs
  On-Target Mechanistic Genes Only) to test whether stripping co-carried
  bystander genes improves out-of-study / out-of-domain generalization.
- Reports MCC, Macro-F1, Balanced Accuracy, PR-AUC, VME%, and ME%, with runtime
  disjoint-group assertions, CSV exports, and Figure 3.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    build_mechanistic_matcher,
    compute_clinical_ast_metrics,
    load_config,
    resolve_path,
)


def _space_tokenize(text: str) -> List[str]:
    return [t for t in text.split(" ") if t]


def build_pipeline(model_name: str, cfg: dict) -> Pipeline:
    mcfg = cfg["modeling"]
    seed = int(mcfg["random_seed"])
    min_df = int(mcfg["min_df"])
    vec = CountVectorizer(
        tokenizer=_space_tokenize,
        token_pattern=None,
        lowercase=False,
        binary=True,
        min_df=min_df,
    )
    if model_name == "LogisticRegression":
        clf = LogisticRegression(
            C=float(mcfg["logreg_c"]),
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
    elif model_name == "LinearSVC":
        clf = LinearSVC(
            C=float(mcfg["linearsvc_c"]),
            class_weight="balanced",
            max_iter=3000,
            random_state=seed,
        )
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=int(mcfg["rf_n_estimators"]),
            min_samples_leaf=int(mcfg["rf_min_samples_leaf"]),
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    return Pipeline([("vec", vec), ("clf", clf)])


def _predict_scores(pipe: Pipeline, X_test: np.ndarray) -> np.ndarray | None:
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X_test)[:, 1]
    if hasattr(pipe, "decision_function"):
        return pipe.decision_function(X_test)
    return None


def evaluate_cv_regime(
    texts: np.ndarray,
    y: np.ndarray,
    model_name: str,
    cfg: dict,
    regime: str,
    groups: np.ndarray | None = None,
) -> Dict[str, float]:
    n_splits = int(cfg["modeling"]["n_splits"])
    seed = int(cfg["modeling"]["random_seed"])

    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(texts, y)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_splits)
        split_iter = splitter.split(texts, y, groups)

    fold_metrics = []
    for tr_idx, te_idx in split_iter:
        if groups is not None:
            tr_groups = set(groups[tr_idx])
            te_groups = set(groups[te_idx])
            if not tr_groups.isdisjoint(te_groups):
                raise AssertionError(f"Group leakage detected in {regime}!")
        if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[te_idx])) < 2:
            continue

        pipe = build_pipeline(model_name, cfg)
        try:
            pipe.fit(texts[tr_idx], y[tr_idx])
        except ValueError:
            # Empty vocabulary in rare on-target-only folds
            continue
        y_pred = pipe.predict(texts[te_idx])
        y_score = _predict_scores(pipe, texts[te_idx])
        fold_metrics.append(compute_clinical_ast_metrics(y[te_idx], y_pred, y_score))

    if not fold_metrics:
        return {"n_folds_valid": 0}

    fdf = pd.DataFrame(fold_metrics)
    return {
        "n_folds_valid": int(len(fdf)),
        "mcc_mean": round(float(fdf["mcc"].mean()), 4),
        "mcc_sd": round(float(fdf["mcc"].std(ddof=1)) if len(fdf) > 1 else 0.0, 4),
        "macro_f1_mean": round(float(fdf["macro_f1"].mean()), 4),
        "balanced_acc_mean": round(float(fdf["balanced_acc"].mean()), 4),
        "pr_auc_mean": round(float(fdf["pr_auc"].mean()), 4),
        "vme_pct_mean": round(float(fdf["vme_pct"].mean()), 2),
        "vme_pct_sd": round(float(fdf["vme_pct"].std(ddof=1)) if len(fdf) > 1 else 0.0, 2),
        "me_pct_mean": round(float(fdf["me_pct"].mean()), 2),
        "me_pct_sd": round(float(fdf["me_pct"].std(ddof=1)) if len(fdf) > 1 else 0.0, 2),
    }


def evaluate_cross_domain(
    texts: np.ndarray,
    y: np.ndarray,
    epi: np.ndarray,
    train_domain: str,
    test_domain: str,
    model_name: str,
    cfg: dict,
) -> Dict[str, float]:
    tr_mask = epi == train_domain
    te_mask = epi == test_domain
    assert not np.any(tr_mask & te_mask), "Train/test domain overlap!"
    pipe = build_pipeline(model_name, cfg)
    pipe.fit(texts[tr_mask], y[tr_mask])
    y_pred = pipe.predict(texts[te_mask])
    y_score = _predict_scores(pipe, texts[te_mask])
    m = compute_clinical_ast_metrics(y[te_mask], y_pred, y_score)
    return {
        "n_train": int(tr_mask.sum()),
        "n_test": int(te_mask.sum()),
        "mcc_mean": round(m["mcc"], 4),
        "mcc_sd": 0.0,
        "macro_f1_mean": round(m["macro_f1"], 4),
        "balanced_acc_mean": round(m["balanced_acc"], 4),
        "pr_auc_mean": round(m["pr_auc"], 4),
        "vme_pct_mean": round(m["vme_pct"], 2),
        "vme_pct_sd": 0.0,
        "me_pct_mean": round(m["me_pct"], 2),
        "me_pct_sd": 0.0,
        "tp": m["tp"],
        "fp": m["fp"],
        "fn": m["fn"],
        "tn": m["tn"],
    }


def run_benchmark(cfg: dict) -> None:
    clean_path = resolve_path(cfg["project"]["clean_cohort_file"])
    tables_dir = resolve_path("results/tables")
    figs_dir = resolve_path("results/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(clean_path, sep="\t", dtype=str, keep_default_na=False)
    models = ["LogisticRegression", "LinearSVC", "RandomForest"]

    bench_rows: List[dict] = []
    ablation_rows: List[dict] = []
    weight_rows: List[dict] = []

    for dspec in cfg["target_drugs"]:
        drug = dspec["name"]
        display = dspec["display"]
        col = "ast_" + drug.replace("-", "_")
        is_mech = build_mechanistic_matcher(dspec["mechanistic_patterns"])

        sub = df.loc[df[col].isin(["R", "S"])].copy().reset_index(drop=True)
        y = (sub[col] == "R").astype(int).values
        all_texts = sub["functional_amr_genes"].apply(lambda s: " ".join(g for g in s.split(",") if g)).values
        mech_texts = sub["functional_amr_genes"].apply(
            lambda s: " ".join(g for g in s.split(",") if g and is_mech(g))
        ).values
        snp_groups = sub["snp_group"].values
        bp_groups = sub["bioproject_acc"].values
        ctry_groups = sub["country"].values
        epi = sub["epi_type_clean"].values

        print(f"[03] Benchmarking {display} (N={len(sub):,}, R={y.sum():,})...", flush=True)

        # 1. Full 3-model benchmark across all 6 evaluation regimes (using All Functional AMR Genes)
        regimes = [
            ("Random_5Fold", None, None),
            ("SNP_Cluster_GroupKFold", snp_groups, None),
            ("BioProject_GroupKFold", bp_groups, None),
            ("Country_GroupKFold", ctry_groups, None),
            ("CrossDomain_Clin_to_Env", None, ("clinical", "environmental/other")),
            ("CrossDomain_Env_to_Clin", None, ("environmental/other", "clinical")),
        ]

        for model_name in models:
            for regime_name, grp, dom_pair in regimes:
                if dom_pair is None:
                    res = evaluate_cv_regime(all_texts, y, model_name, cfg, regime_name, groups=grp)
                else:
                    res = evaluate_cross_domain(all_texts, y, epi, dom_pair[0], dom_pair[1], model_name, cfg)
                bench_rows.append({
                    "drug": drug,
                    "display": display,
                    "model": model_name,
                    "feature_set": "All_Functional_AMR",
                    "regime": regime_name,
                    "n_total": len(sub),
                    **res,
                })

        # 2. Controlled Mechanistic Feature Ablation (LogisticRegression: All vs On-Target Mechanistic Only)
        for feat_label, tx in [("All_Functional_AMR", all_texts), ("On_Target_Mechanistic_Only", mech_texts)]:
            for regime_name, grp, dom_pair in regimes:
                if dom_pair is None:
                    res = evaluate_cv_regime(tx, y, "LogisticRegression", cfg, regime_name, groups=grp)
                else:
                    res = evaluate_cross_domain(tx, y, epi, dom_pair[0], dom_pair[1], "LogisticRegression", cfg)
                ablation_rows.append({
                    "drug": drug,
                    "display": display,
                    "model": "LogisticRegression",
                    "feature_set": feat_label,
                    "regime": regime_name,
                    "n_total": len(sub),
                    **res,
                })

        # 3. Extract top positive LogisticRegression weights in Clinical vs Environmental domains
        for dom_label in ["clinical", "environmental/other"]:
            mask_d = epi == dom_label
            pipe = build_pipeline("LogisticRegression", cfg)
            pipe.fit(all_texts[mask_d], y[mask_d])
            feats = pipe.named_steps["vec"].get_feature_names_out()
            coefs = pipe.named_steps["clf"].coef_[0]
            top_idx = np.argsort(coefs)[::-1][:10]
            for rank, idx in enumerate(top_idx, start=1):
                gname = str(feats[idx])
                weight_rows.append({
                    "drug": drug,
                    "display": display,
                    "domain": dom_label,
                    "rank": rank,
                    "gene": gname,
                    "coef": round(float(coefs[idx]), 4),
                    "role": "On-Target Mechanistic" if is_mech(gname) else "Off-Target Bystander",
                })

    bench_df = pd.DataFrame(bench_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    weights_df = pd.DataFrame(weight_rows)

    bench_df.to_csv(tables_dir / "03_leakage_benchmark_all_models.csv", index=False)
    ablation_df.to_csv(tables_dir / "03_mechanistic_feature_ablation.csv", index=False)
    weights_df.to_csv(tables_dir / "03_domain_top_model_weights.csv", index=False)

    # Compact headline summary table for LogisticRegression (primary interpretable model)
    lr_df = bench_df[bench_df["model"] == "LogisticRegression"].copy()
    piv_mcc = lr_df.pivot(index="display", columns="regime", values="mcc_mean")
    order_disp = [d["display"] for d in cfg["target_drugs"]]
    col_order = [
        "Random_5Fold",
        "SNP_Cluster_GroupKFold",
        "BioProject_GroupKFold",
        "Country_GroupKFold",
        "CrossDomain_Clin_to_Env",
        "CrossDomain_Env_to_Clin",
    ]
    piv_mcc = piv_mcc.reindex(index=order_disp, columns=col_order)
    piv_mcc["delta_SNP_vs_Rand"] = (piv_mcc["SNP_Cluster_GroupKFold"] - piv_mcc["Random_5Fold"]).round(4)
    piv_mcc["delta_BP_vs_Rand"] = (piv_mcc["BioProject_GroupKFold"] - piv_mcc["Random_5Fold"]).round(4)
    piv_mcc["delta_Ctry_vs_Rand"] = (piv_mcc["Country_GroupKFold"] - piv_mcc["Random_5Fold"]).round(4)
    piv_mcc.to_csv(tables_dir / "03_headline_mcc_degradation.csv")

    print("\n[03] Headline MCC Degradation Table (LogisticRegression, All Functional AMR Genes):")
    print(piv_mcc.to_string())

    # Print Mechanistic Ablation delta summary
    ab_piv = ablation_df.pivot_table(
        index=["display", "regime"], columns="feature_set", values="mcc_mean"
    ).reset_index()
    ab_piv["delta_mech_minus_all"] = (ab_piv["On_Target_Mechanistic_Only"] - ab_piv["All_Functional_AMR"]).round(4)
    print("\n[03] Mechanistic Ablation Summary (Mean Delta MCC = On-Target Only minus All Genes):")
    for reg in col_order:
        sub_r = ab_piv[ab_piv["regime"] == reg]
        print(
            f"     {reg:<26s}: mean All={sub_r['All_Functional_AMR'].mean():.4f} | "
            f"mean OnTarget={sub_r['On_Target_Mechanistic_Only'].mean():.4f} | "
            f"delta={sub_r['delta_mech_minus_all'].mean():+.4f}"
        )

    _plot_fig3(lr_df, ablation_df, order_disp, figs_dir / "fig3_generalization_leakage_audit.png")


def _plot_fig3(
    lr_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    order_disp: List[str],
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#0F172A",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), dpi=300)

    # Panel A: MCC Generalization Ladder (Random -> SNP -> BioProject -> Country)
    ax = axes[0]
    cv_regimes = [
        ("Random_5Fold", "Random 5-Fold", "#1D4ED8"),
        ("SNP_Cluster_GroupKFold", "SNP-Cluster Split", "#0891B2"),
        ("BioProject_GroupKFold", "BioProject Split", "#D97706"),
        ("Country_GroupKFold", "Country Split", "#DC2626"),
    ]
    x = np.arange(len(order_disp))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (reg_key, reg_lbl, color), off in zip(cv_regimes, offsets):
        vals = [
            lr_df[(lr_df["display"] == d) & (lr_df["regime"] == reg_key)]["mcc_mean"].iloc[0]
            for d in order_disp
        ]
        ax.bar(x + off, vals, width=w, color=color, label=reg_lbl, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(order_disp, fontsize=8.5, fontweight="bold", rotation=22, ha="right")
    ax.set_ylabel("Matthews Correlation Coefficient (MCC)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.55, 1.03)
    ax.set_title("A. Generalization Ladder Across CV Splits", fontsize=11, fontweight="bold", loc="left", pad=38)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Clinical Diagnostic Risk — Very Major Error (VME%) in One-Health Transfer
    ax = axes[1]
    vme_regimes = [
        ("Random_5Fold", "Random 5-Fold VME", "#64748B"),
        ("CrossDomain_Clin_to_Env", "Clinical → Env VME", "#DC2626"),
        ("CrossDomain_Env_to_Clin", "Env → Clinical VME", "#D97706"),
    ]
    w2 = 0.25
    offs2 = [-w2, 0.0, w2]
    max_vme = 0.0
    for (reg_key, reg_lbl, color), off in zip(vme_regimes, offs2):
        vals = [
            lr_df[(lr_df["display"] == d) & (lr_df["regime"] == reg_key)]["vme_pct_mean"].iloc[0]
            for d in order_disp
        ]
        max_vme = max(max_vme, max(vals))
        bars = ax.bar(x + off, vals, width=w2, color=color, label=reg_lbl, alpha=0.92)
        for b, v in zip(bars, vals):
            if v >= 12.0:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#7F1D1D")
    ax.axhline(1.5, color="#0F172A", linestyle="--", linewidth=1.2, label="FDA VME Limit (1.5%)")
    ax.set_xticks(x)
    ax.set_xticklabels(order_disp, fontsize=8.5, fontweight="bold", rotation=22, ha="right")
    ax.set_ylabel("Very Major Error — False Susceptible (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(72.0, max_vme * 1.15))
    ax.set_title("B. One-Health Transfer Diagnostic Failure (VME)", fontsize=11, fontweight="bold", loc="left", pad=38)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Mechanistic Feature Ablation (All Functional AMR vs On-Target Mechanistic Only)
    ax = axes[2]
    ab_regimes = ["Random_5Fold", "BioProject_GroupKFold", "Country_GroupKFold", "CrossDomain_Clin_to_Env", "CrossDomain_Env_to_Clin"]
    ab_labels = ["Random\n5-Fold", "BioProject\nSplit", "Country\nSplit", "Clin → Env\nTransfer", "Env → Clin\nTransfer"]
    xa = np.arange(len(ab_regimes))
    wa = 0.35
    all_means = [
        ablation_df[(ablation_df["feature_set"] == "All_Functional_AMR") & (ablation_df["regime"] == r)]["mcc_mean"].mean()
        for r in ab_regimes
    ]
    mech_means = [
        ablation_df[(ablation_df["feature_set"] == "On_Target_Mechanistic_Only") & (ablation_df["regime"] == r)]["mcc_mean"].mean()
        for r in ab_regimes
    ]
    b1 = ax.bar(xa - wa / 2, all_means, width=wa, color="#475569", label="All Functional AMR")
    b2 = ax.bar(xa + wa / 2, mech_means, width=wa, color="#0F766E", label="On-Target Mechanistic")
    for bar, v in zip(b1, all_means):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, color="#334155", fontweight="bold")
    for bar, v in zip(b2, mech_means):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, color="#0F766E", fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(ab_labels, fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Mean MCC Across 6 Antibiotics", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.65, 1.01)
    ax.set_title("C. Bystander Removal Ablation (6-Drug Mean)", fontsize=11, fontweight="bold", loc="left", pad=38)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "ColiAudit Multi-Level Leakage Audit: Study/Domain Shift Dominates Over SNP-Cluster Leakage (LogisticRegression)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    if "--replot-only" in sys.argv:
        tables_dir = resolve_path("results/tables")
        figs_dir = resolve_path("results/figures")
        bench_df = pd.read_csv(tables_dir / "03_leakage_benchmark_all_models.csv")
        ablation_df = pd.read_csv(tables_dir / "03_mechanistic_feature_ablation.csv")
        lr_df = bench_df[bench_df["model"] == "LogisticRegression"].copy()
        order_disp = [d["display"] for d in cfg["target_drugs"]]
        _plot_fig3(lr_df, ablation_df, order_disp, figs_dir / "fig3_generalization_leakage_audit.png")
        print("[03] Re-rendered Figure 3 from saved CSV tables.")
        return 0
    run_benchmark(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
