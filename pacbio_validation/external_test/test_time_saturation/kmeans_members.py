#!/usr/bin/env python3
"""Apply frozen ONT K-means models to PacBio read subsets."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
CODE = Path(__file__).resolve().parents[3] / 'fullcore_refit'
sys.path.insert(0, str(CODE))
from common import ENVIRONMENTS, read_tsv, sha256_file, write_json, write_tsv  # noqa: E402
from embedding_baseline_member import kmeans_features  # noqa: E402

PANEL = ROOT / "pacbio_validation/external_test"
OUT = Path(__file__).resolve().parent
OLD = ROOT / "embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1"


def features(assignments, distances, selected, k, family, p95):
    labels = assignments[selected]
    counts = np.bincount(labels, minlength=k).astype(np.float64)
    abundance = counts / counts.sum()
    if family == "abundance":
        return abundance
    d = distances[selected]
    mean = np.zeros(k); sd = np.zeros(k); high = np.zeros(k)
    for cluster in np.flatnonzero(counts):
        observed = d[labels == cluster]
        mean[cluster] = observed.mean()
        sd[cluster] = observed.std(ddof=1) if len(observed) > 1 else 0.0
        high[cluster] = np.mean(observed > p95[cluster])
    return np.concatenate((abundance, mean, sd, high))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("kmeans_xgb", "kmeans_lda"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    n_seeds = 3 if args.method == "kmeans_xgb" else 9
    if not 1 <= args.task_id <= 6 * n_seeds:
        raise ValueError(args.task_id)
    fold, seed = divmod(args.task_id - 1, n_seeds)
    member = f"member_fold{fold + 1:02d}_seed{seed + 1:02d}"
    source = OLD / args.method / "members" / member
    model_path = source / "model.pkl"
    if sha256_file(model_path) != json.loads((source / "COMPLETE.json").read_text())["model_sha256"]:
        raise RuntimeError("Frozen K-means model changed")
    with model_path.open("rb") as handle:
        fitted = pickle.load(handle)
    matrix = np.load(PANEL / "packed_panel/embeddings.npy", mmap_mode="r")
    samples = read_tsv(PANEL / "packed_panel/samples.tsv")
    if matrix.shape != (148, 2000, 4096) or len(samples) != 148:
        raise RuntimeError("Unexpected PacBio packed panel")
    alignment = json.loads((OUT / "READ_ALIGNMENT.json").read_text())
    if alignment["packed_complete_sha256"] != sha256_file(PANEL / "packed_panel/COMPLETE.json") or \
            alignment["subset_indices_sha256"] != sha256_file(OUT / "subset_indices.npz"):
        raise RuntimeError("Read alignment audit changed")
    with np.load(OUT / "subset_indices.npz", allow_pickle=False) as handle:
        subset_samples = handle["sample_ids"].astype(str).tolist()
        depths = handle["depths"].astype(int).tolist()
        replicates = handle["replicates"].astype(int).tolist()
        indices = handle["indices"]
    if subset_samples != [row["biosample_accession"] for row in samples]:
        raise RuntimeError("K-means packed order differs from shared read subsets")
    codebook = fitted["codebook"]
    assignments = []
    distances = []
    for sample in matrix:
        values = np.asarray(sample)
        labels = codebook.predict(values)
        assignments.append(labels)
        if args.method == "kmeans_xgb" and fitted["candidate"]["candidate_family"] != "abundance":
            distances.append(np.linalg.norm(values - codebook.cluster_centers_[labels], axis=1))
        else:
            distances.append(None)
    if args.method == "kmeans_xgb":
        family = fitted["candidate"]["candidate_family"]
        p95 = fitted["training_cluster_p95"]
        expected = kmeans_features(codebook, np.asarray(matrix[:1]), family, p95)[0]
        observed = features(assignments[0], distances[0], np.arange(2000), codebook.n_clusters, family, p95)
        if not np.allclose(expected, observed, rtol=0, atol=1e-12):
            raise RuntimeError("Subset feature construction differs from frozen full-depth code")
    output = OUT / args.method / "members" / member
    output.mkdir(parents=True, exist_ok=True)
    result = []
    for condition, (depth, replicate) in enumerate(zip(depths, replicates, strict=True)):
        if args.method == "kmeans_xgb":
            x = np.vstack([features(assignments[index], distances[index], indices[condition, index, :depth].astype(int),
                                    codebook.n_clusters, family, p95) for index in range(148)])
        else:
            counts = np.vstack([np.bincount(assignments[index][indices[condition, index, :depth].astype(int)],
                                            minlength=codebook.n_clusters) for index in range(148)])
            x = fitted["lda"].transform(counts)
        probabilities = fitted["classifier"].predict_proba(fitted["feature_scaler"].transform(x))
        for sample, prob in zip(samples, probabilities, strict=True):
            result.append({"method": args.method, "member": member,
                "depth": depth, "replicate": replicate, "biosample_accession": sample["biosample_accession"],
                "panel": sample["panel"], "true_label": sample["environment"],
                **{f"prob_{label}": float(value) for label, value in zip(ENVIRONMENTS, prob, strict=True)}})
        if replicate == 10:
            print(f"[PROGRESS] {member} depth={depth}", flush=True)
    write_tsv(output / "predictions.tsv", result)
    write_json(output / "COMPLETE.json", {"source_model_sha256": sha256_file(model_path),
        "packed_complete_sha256": sha256_file(PANEL / "packed_panel/COMPLETE.json"),
        "subset_indices_sha256": sha256_file(OUT / "subset_indices.npz"),
        "script_sha256": sha256_file(Path(__file__)), "predictions_sha256": sha256_file(output / "predictions.tsv"),
        "n_rows": len(result)})
    print("[COMPLETE]", output)


if __name__ == "__main__":
    main()
