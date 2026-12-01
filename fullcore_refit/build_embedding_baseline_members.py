#!/usr/bin/env python3
"""Freeze finalized K-means and GMM external full-core refit selections."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from common import fullcore_root, FIXED_SEEDS, sha256_file, write_json, write_tsv

PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
DATA = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
OUT = fullcore_root(PROJECT) / "inputs"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources = []
    for method in ("kmeans_xgb", "gmm_anchor", "kmeans_lda"):
        rows = []
        for fold in range(1, 7):
            reps = range(1, 10) if method == "kmeans_lda" else range(1, 4)
            for rep in reps:
                if method == "kmeans_xgb":
                    path = DATA / "kmeans_xgb_reproduction_v1/results" / f"outer_fold_{fold:02d}/fold_{fold}_selected_summary.tsv"
                    with path.open(newline="") as handle: candidate = next(csv.DictReader(handle, delimiter="\t"))
                elif method == "gmm_anchor":
                    path = DATA / "gmm_anchor_deterministic_v1/results/unsupervised" / f"outer_fold_{fold:02d}/selected_hyperparameters.json"
                    candidate = json.loads(path.read_text())
                else:
                    codebook_rep, lda_rep = (rep - 1) // 3 + 1, (rep - 1) % 3 + 1
                    path = DATA / "kmeans_lda_reproduction_v1/replications" / f"codebook_{codebook_rep}_lda_{lda_rep}/selected_candidates.tsv"
                    with path.open(newline="") as handle:
                        selected = list(csv.DictReader(handle, delimiter="\t"))
                    candidate = next(row for row in selected if int(row["outer_fold"]) == fold)
                    if candidate["representation"] != "lda": raise RuntimeError("Expected LDA candidate")
                rows.append({"task_id": len(rows) + 1, "member_id": f"fold{fold:02d}_seed{rep:02d}",
                             "source_outer_fold": fold, "seed_index": rep,
                             "seed": (20260818 + rep if method == "gmm_anchor" else FIXED_SEEDS[rep - 1]),
                             "candidate_json": json.dumps(candidate, sort_keys=True, separators=(",", ":")),
                             "selected_candidate_path": str(path), "selected_candidate_sha256": sha256_file(path),
                             "method": method})
                sources.append({"method": method, "fold": fold, "rep": rep,
                                "selected_candidate_path": str(path), "sha256": sha256_file(path)})
        write_tsv(OUT / f"{method}_members.tsv", rows)
    write_json(OUT / "embedding_baseline_selections.json", {"n_xgb": 18, "n_gmm": 18,
               "n_lda": 54, "sources": sources, "implementation_sha256": sha256_file(Path(__file__))})
    print("Frozen 18 K-means XGB, 18 GMM and 54 K-means LDA external members")


if __name__ == "__main__": main()
