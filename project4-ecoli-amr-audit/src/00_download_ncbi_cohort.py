"""
00_download_ncbi_cohort.py
==========================
Reproducible streaming fetcher for real Escherichia coli clinical/surveillance
isolates with laboratory-confirmed Antimicrobial Susceptibility Testing (AST)
phenotypes, AMRFinderPlus genotypes, and NCBI phylogenetic SNP clusters (PDS_acc)
from the official NCBI Pathogen Detection FTP release (PDG000000004.6556).

Why stream instead of saving the full 537 MB file?
- The complete E. coli / Shigella release contains hundreds of thousands of
  genomes, most without laboratory AST phenotypes.
- Streaming filters strictly for taxid=562 (Escherichia coli) with non-empty
  AST_phenotypes, saving a compact, self-contained, SHA256-verified TSV.GZ
  cohort (~2-10 MB) that makes the entire downstream pipeline 100% offline
  reproducible.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import requests

RELEASE_ID = "PDG000000004.6556"
BASE_URL = "https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Escherichia_coli_Shigella/latest_snps"
CLUSTER_URL = f"{BASE_URL}/Clusters/{RELEASE_ID}.reference_target.cluster_list.tsv"
AMR_META_URL = f"{BASE_URL}/AMR/{RELEASE_ID}.amr.metadata.tsv"

KEEP_COLS = [
    "target_acc",
    "biosample_acc",
    "bioproject_acc",
    "asm_acc",
    "scientific_name",
    "species_taxid",
    "geo_loc_name",
    "collection_date",
    "epi_type",
    "host",
    "isolation_source",
    "source_type",
    "asm_level",
    "asm_stats_contig_n50",
    "asm_stats_length_bp",
    "asm_stats_n_contig",
    "computed_types",
    "number_drugs_resistant",
    "number_drugs_intermediate",
    "number_drugs_susceptible",
    "number_drugs_tested",
    "number_amr_genes",
    "number_core_amr_genes",
    "AST_phenotypes",
    "AMR_genotypes",
    "AMR_genotypes_core",
    "amrfinder_version",
    "refgene_db_version",
    "amrfinder_analysis_type",
    "amrfinder_applied",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_cluster_map(url: str) -> Dict[str, str]:
    """Stream official NCBI SNP cluster_list.tsv and map target_acc -> PDS_acc."""
    print(f"[1/3] Streaming SNP cluster mapping from:\n      {url}", flush=True)
    t0 = time.time()
    cluster_map: Dict[str, str] = {}
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        lines = (ln.decode("utf-8", errors="replace") for ln in r.iter_lines())
        header_line = next(lines)
        header = header_line.rstrip("\r\n").split("\t")
        print(f"      cluster_list header: {header}", flush=True)

        # Dynamically resolve cluster and target columns
        pds_col = next((i for i, c in enumerate(header) if "PDS" in c or "cluster" in c.lower()), 0)
        tgt_col = next((i for i, c in enumerate(header) if "target" in c.lower()), 1)
        print(f"      Using cluster col [{pds_col}]={header[pds_col]}, target col [{tgt_col}]={header[tgt_col]}", flush=True)

        n_rows = 0
        for ln in lines:
            if not ln:
                continue
            parts = ln.split("\t")
            if len(parts) <= max(pds_col, tgt_col):
                continue
            pds = parts[pds_col].strip()
            tgt = parts[tgt_col].strip()
            if tgt and pds and pds != "NULL":
                cluster_map[tgt] = pds
            n_rows += 1
    print(f"      Loaded {len(cluster_map):,} clustered isolates from {n_rows:,} rows in {time.time() - t0:.1f}s", flush=True)
    return cluster_map


def parse_ast_tokens(ast_raw: str) -> List[tuple[str, str]]:
    """Parse NCBI AST_phenotypes string like 'ampicillin=R,cefotaxime=S'."""
    cleaned = ast_raw.strip().strip('"')
    if not cleaned or cleaned == "NULL":
        return []
    out = []
    for tok in cleaned.split(","):
        tok = tok.strip().strip('"')
        if "=" in tok:
            drug, status = tok.rsplit("=", 1)
            out.append((drug.strip().lower(), status.strip().upper()))
    return out


def stream_ecoli_ast(url: str, cluster_map: Dict[str, str], out_gz: Path) -> Dict:
    """Stream AMR metadata TSV and write filtered E. coli AST cohort."""
    print(f"\n[2/3] Streaming AMR metadata from:\n      {url}", flush=True)
    t0 = time.time()
    out_gz.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    ecoli_rows = 0
    ecoli_ast_rows = 0
    clustered_ast_rows = 0
    bioprojects: Counter = Counter()
    countries: Counter = Counter()
    epi_types: Counter = Counter()
    drug_status: Dict[str, Counter] = {}
    sample_ast: List[str] = []
    sample_amr: List[str] = []

    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        total_bytes = int(r.headers.get("Content-Length", 0))
        print(f"      Remote size: {total_bytes / (1024**2):.1f} MB", flush=True)

        lines = (ln.decode("utf-8", errors="replace") for ln in r.iter_lines())
        header_line = next(lines)
        header = header_line.rstrip("\r\n").split("\t")
        col_idx = {c: i for i, c in enumerate(header)}

        missing = [c for c in KEEP_COLS if c not in col_idx]
        if missing:
            raise ValueError(f"Missing expected columns in NCBI TSV: {missing}")

        idx_taxid = col_idx["species_taxid"]
        idx_sciname = col_idx["scientific_name"]
        idx_ast = col_idx["AST_phenotypes"]
        idx_tested = col_idx["number_drugs_tested"]
        idx_target = col_idx["target_acc"]
        idx_bp = col_idx["bioproject_acc"]
        idx_geo = col_idx["geo_loc_name"]
        idx_epi = col_idx["epi_type"]
        idx_amr = col_idx["AMR_genotypes"]
        keep_indices = [col_idx[c] for c in KEEP_COLS]

        with gzip.open(out_gz, "wt", encoding="utf-8", newline="") as gz_f:
            writer = csv.writer(gz_f, delimiter="\t", lineterminator="\n")
            writer.writerow(KEEP_COLS + ["PDS_acc"])

            for ln in lines:
                if not ln:
                    continue
                total_rows += 1
                if total_rows % 100000 == 0:
                    print(
                        f"      Scanned {total_rows:,} rows | E. coli: {ecoli_rows:,} | "
                        f"E. coli w/ AST: {ecoli_ast_rows:,} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                parts = ln.split("\t")
                if len(parts) < len(header):
                    continue

                taxid = parts[idx_taxid].strip()
                sciname = parts[idx_sciname].strip()
                if taxid != "562" and not sciname.startswith("Escherichia coli"):
                    continue
                ecoli_rows += 1

                ast_val = parts[idx_ast].strip()
                tested_val = parts[idx_tested].strip()
                if not ast_val or ast_val == "NULL" or tested_val in ("", "0", "NULL"):
                    continue

                tgt = parts[idx_target].strip()
                pds = cluster_map.get(tgt, "")
                row_out = [parts[i].strip() for i in keep_indices] + [pds]
                writer.writerow(row_out)

                ecoli_ast_rows += 1
                if pds:
                    clustered_ast_rows += 1

                bp = parts[idx_bp].strip()
                if bp and bp != "NULL":
                    bioprojects[bp] += 1
                geo = parts[idx_geo].strip().split(":")[0].strip()
                if geo and geo != "NULL":
                    countries[geo] += 1
                epi = parts[idx_epi].strip() or "missing"
                epi_types[epi] += 1

                for drug, st in parse_ast_tokens(ast_val):
                    if drug not in drug_status:
                        drug_status[drug] = Counter()
                    drug_status[drug][st] += 1

                if len(sample_ast) < 3:
                    sample_ast.append(ast_val[:180])
                    sample_amr.append(parts[idx_amr].strip()[:180])

    elapsed = time.time() - t0
    size_mb = out_gz.stat().st_size / (1024**2)
    digest = sha256_file(out_gz)

    print(f"\n[3/3] Completed in {elapsed:.1f}s -> {out_gz} ({size_mb:.2f} MB, SHA256={digest[:16]}...)", flush=True)
    print(f"      Total rows scanned       : {total_rows:,}")
    print(f"      Total E. coli (taxid=562): {ecoli_rows:,}")
    print(f"      E. coli with real AST    : {ecoli_ast_rows:,}")
    print(f"      Assigned NCBI SNP cluster: {clustered_ast_rows:,} ({100.0 * clustered_ast_rows / max(ecoli_ast_rows, 1):.1f}%)")
    print(f"      Unique BioProjects       : {len(bioprojects):,}")
    print(f"      Unique Countries         : {len(countries):,}")
    print(f"      epi_type breakdown       : {dict(epi_types.most_common(6))}")

    print("\nTop 20 Antibiotics by Tested Count (R / S / I):")
    ranked_drugs = sorted(drug_status.items(), key=lambda kv: sum(kv[1].values()), reverse=True)
    top_drugs_summary = []
    for drug, cnt in ranked_drugs[:20]:
        tot = sum(cnt.values())
        r_n = cnt.get("R", 0)
        s_n = cnt.get("S", 0)
        i_n = cnt.get("I", 0)
        other = tot - r_n - s_n - i_n
        r_pct = 100.0 * r_n / max(r_n + s_n, 1)
        print(f"  {drug:<32s} total={tot:6d} | R={r_n:6d} | S={s_n:6d} | I={i_n:5d} | other={other:4d} | R/(R+S)={r_pct:5.1f}%")
        top_drugs_summary.append({
            "drug": drug, "total": tot, "R": r_n, "S": s_n, "I": i_n, "other": other, "r_pct_binary": round(r_pct, 2)
        })

    print("\nSample AST_phenotypes strings:")
    for s in sample_ast:
        print("  ", s)
    print("\nSample AMR_genotypes strings:")
    for s in sample_amr:
        print("  ", s)

    manifest = {
        "release_id": RELEASE_ID,
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "amr_metadata_url": AMR_META_URL,
        "cluster_list_url": CLUSTER_URL,
        "output_file": out_gz.name,
        "output_sha256": digest,
        "output_size_bytes": out_gz.stat().st_size,
        "total_rows_scanned": total_rows,
        "total_ecoli_rows": ecoli_rows,
        "ecoli_ast_rows": ecoli_ast_rows,
        "clustered_ast_rows": clustered_ast_rows,
        "unique_bioprojects": len(bioprojects),
        "unique_countries": len(countries),
        "top_bioprojects": bioprojects.most_common(10),
        "top_countries": countries.most_common(10),
        "epi_type_counts": dict(epi_types),
        "top_20_drugs": top_drugs_summary,
    }
    manifest_path = out_gz.parent / f"manifest_{RELEASE_ID}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved provenance manifest -> {manifest_path}", flush=True)
    return manifest


def main() -> int:
    proj_root = Path(__file__).resolve().parents[1]
    out_gz = proj_root / "data" / "raw" / f"ecoli_ast_{RELEASE_ID}.tsv.gz"
    cluster_map = fetch_cluster_map(CLUSTER_URL)
    stream_ecoli_ast(AMR_META_URL, cluster_map, out_gz)
    return 0


if __name__ == "__main__":
    sys.exit(main())
