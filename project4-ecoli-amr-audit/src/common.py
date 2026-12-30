"""
common.py
=========
Shared configuration, NCBI Pathogen Detection parsers, mechanistic gene-class
tagging, statistical helpers, and clinical AST evaluation metrics for ColiAudit.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path: Path | None = None) -> dict:
    """Load config.yaml from project root or explicit path."""
    path = config_path or (PROJECT_ROOT / "config.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_path: str) -> Path:
    """Resolve a project-relative path against PROJECT_ROOT."""
    p = Path(rel_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ast_phenotypes(ast_raw: str) -> Dict[str, str]:
    """
    Parse NCBI Pathogen Detection AST_phenotypes string into {drug_lower: STATUS}.
    Example: '"ampicillin=R,ceftriaxone=S,gentamicin=ND"' ->
             {'ampicillin': 'R', 'ceftriaxone': 'S', 'gentamicin': 'ND'}
    """
    cleaned = str(ast_raw).strip().strip('"')
    if not cleaned or cleaned.upper() == "NULL":
        return {}
    result: Dict[str, str] = {}
    for tok in cleaned.split(","):
        tok = tok.strip().strip('"')
        if "=" not in tok:
            continue
        drug, status = tok.rsplit("=", 1)
        drug_k = drug.strip().lower()
        st_v = status.strip().upper()
        if drug_k and st_v:
            result[drug_k] = st_v
    return result


def parse_amr_genotypes(
    amr_raw: str,
    allowed_tags: Sequence[str] = ("COMPLETE", "POINT", "HMM"),
) -> List[str]:
    """
    Parse NCBI AMRFinderPlus AMR_genotypes into a deduplicated list of gene symbols.

    NCBI format encodes complete exact matches without '=TAG' (implicitly COMPLETE),
    while point mutations, HMM hits, partial hits, and mistranslations carry '=TAG'
    (e.g., 'gyrA_S83L=POINT', 'blaTEM-1=PARTIAL', 'tet(A)=MISTRANSLATION').
    """
    cleaned = str(amr_raw).strip().strip('"')
    if not cleaned or cleaned.upper() == "NULL":
        return []
    allowed_set = set(allowed_tags)
    seen = set()
    genes: List[str] = []
    for tok in cleaned.split(","):
        tok = tok.strip().strip('"')
        if not tok or tok.upper() == "NULL":
            continue
        if "=" in tok:
            gene, tag = tok.split("=", 1)
            tag = tag.strip().upper()
        else:
            gene, tag = tok, "COMPLETE"
        gene = gene.strip()
        if gene and tag in allowed_set and gene not in seen:
            seen.add(gene)
            genes.append(gene)
    return genes


def parse_amr_genotype_tags(amr_raw: str) -> List[Tuple[str, str]]:
    """Return list of (gene_symbol, tag) pairs for full quality auditing."""
    cleaned = str(amr_raw).strip().strip('"')
    if not cleaned or cleaned.upper() == "NULL":
        return []
    out: List[Tuple[str, str]] = []
    for tok in cleaned.split(","):
        tok = tok.strip().strip('"')
        if not tok or tok.upper() == "NULL":
            continue
        if "=" in tok:
            gene, tag = tok.split("=", 1)
            out.append((gene.strip(), tag.strip().upper()))
        else:
            out.append((tok, "COMPLETE"))
    return out


def normalize_country(geo_loc_name: str) -> str:
    """Extract canonical country prefix from NCBI geo_loc_name (e.g., 'USA: CA' -> 'USA')."""
    raw = str(geo_loc_name).strip()
    if not raw or raw.upper() in ("NULL", "MISSING", "NOT COLLECTED", "NOT APPLICABLE"):
        return "Unknown"
    country = raw.split(":", 1)[0].strip()
    return country if country else "Unknown"


def build_mechanistic_matcher(patterns: Sequence[str]):
    """Compile regex patterns identifying on-target mechanistic AMR determinants for a drug."""
    compiled = [re.compile(p) for p in patterns]

    def is_mechanistic(gene_symbol: str) -> bool:
        return any(rx.search(gene_symbol) is not None for rx in compiled)

    return is_mechanistic


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """
    Compute Benjamini-Hochberg FDR adjusted q-values.
    Guarantees monotonic non-decreasing q-values when ordered by p-value and caps at 1.0.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked_p = p[order]
    ranks = np.arange(1, n + 1, dtype=float)
    q_ranked = ranked_p * n / ranks
    # Enforce monotonicity from largest p to smallest p
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty(n, dtype=float)
    q[order] = q_ranked
    return q


def compute_clinical_ast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> Dict[str, float]:
    """
    Compute both ML classification metrics and FDA/CLSI diagnostic AST error rates.

    Definitions (positive class 1 = Resistant [R], negative class 0 = Susceptible [S]):
    - VME (Very Major Error, false-susceptible rate) = FN / (TP + FN)
      Clinically critical: predicts Susceptible when isolate is actually Resistant.
    - ME  (Major Error, false-resistant rate) = FP / (FP + TN)
      Predicts Resistant when isolate is actually Susceptible.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()

    vme = float(fn / (tp + fn)) if (tp + fn) > 0 else np.nan
    me = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
    mcc = float(matthews_corrcoef(y_t, y_p)) if len(np.unique(y_t)) > 1 else np.nan
    macro_f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else np.nan
    pr_auc = (
        float(average_precision_score(y_t, y_score))
        if (y_score is not None and len(np.unique(y_t)) > 1)
        else np.nan
    )

    return {
        "n": int(len(y_t)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "mcc": mcc,
        "macro_f1": macro_f1,
        "balanced_acc": bal_acc,
        "pr_auc": pr_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "vme_pct": 100.0 * vme if not np.isnan(vme) else np.nan,
        "me_pct": 100.0 * me if not np.isnan(me) else np.nan,
    }


def make_snp_cluster_group(df: pd.DataFrame) -> np.ndarray:
    """
    Assign every isolate to its NCBI phylogenetic SNP cluster (PDS_acc), or
    a unique singleton ID ('SINGLETON_<target_acc>') if unclustered.
    """
    pds = df["PDS_acc"].fillna("").astype(str).str.strip()
    tgt = df["target_acc"].astype(str).str.strip()
    return np.where((pds != "") & (pds.str.upper() != "NULL"), pds, "SINGLETON_" + tgt)
