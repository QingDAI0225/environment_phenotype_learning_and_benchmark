#!/usr/bin/env python3
"""Apply frozen full-core K-means models to the PacBio packed panel."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
CODE = Path(__file__).resolve().parents[2] / 'fullcore_refit'
sys.path.insert(0, str(CODE))
from common import prediction_rows, read_tsv, sha256_file, write_json, write_tsv  # noqa: E402
from embedding_baseline_member import kmeans_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("kmeans_xgb", "kmeans_lda"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    n_seeds = 3 if args.method == "kmeans_xgb" else 9
    if not 1 <= args.task_id <= 6 * n_seeds:
        raise ValueError(args.task_id)
    fold, seed = divmod(args.task_id - 1, n_seeds)
    member = f"member_fold{fold + 1:02d}_seed{seed + 1:02d}"
    old = ROOT / "embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1" / args.method / "members" / member
    source = old / "model.pkl"
    prior = json.loads((old / "COMPLETE.json").read_text())
    if sha256_file(source) != prior["model_sha256"]:
        raise RuntimeError(f"Frozen model changed: {source}")
    with source.open("rb") as handle:
        fitted = pickle.load(handle)
    out = ROOT / "pacbio_validation/external_test" / args.method / "members" / member
    out.mkdir(parents=True, exist_ok=True)
    packed = ROOT / "pacbio_validation/external_test/packed_panel"
    values = np.load(packed / "embeddings.npy", mmap_mode="r")
    rows = read_tsv(packed / "samples.tsv")
    if values.shape != (148, 2000, 4096) or len(rows) != 148:
        raise RuntimeError("PacBio packed panel has unexpected dimensions")
    if args.method == "kmeans_xgb":
        family = fitted["candidate"]["candidate_family"]
        features = kmeans_features(fitted["codebook"], values, family, fitted["training_cluster_p95"])
        probabilities = fitted["classifier"].predict_proba(fitted["feature_scaler"].transform(features))
    else:
        codebook = fitted["codebook"]
        counts = np.vstack([np.bincount(codebook.predict(np.asarray(sample)), minlength=codebook.n_clusters)
                            for sample in values])
        features = fitted["lda"].transform(counts)
        probabilities = fitted["classifier"].predict_proba(fitted["feature_scaler"].transform(features))
    write_tsv(out / "predictions.tsv", prediction_rows(rows, probabilities))
    write_json(out / "COMPLETE.json", {"n_panel": len(rows), "source_model": str(source),
        "source_model_sha256": sha256_file(source), "packed_complete_sha256": sha256_file(packed / "COMPLETE.json"),
        "predictions_sha256": sha256_file(out / "predictions.tsv"), "implementation_sha256": sha256_file(Path(__file__))})
    print("[COMPLETE]", out)


if __name__ == "__main__":
    main()
