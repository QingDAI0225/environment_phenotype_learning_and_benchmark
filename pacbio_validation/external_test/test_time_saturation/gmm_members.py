#!/usr/bin/env python3
"""Apply ONT GMM soft assignment models to PacBio read subsets."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
CODE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(CODE / "fullcore_refit"), str(CODE / "gmm_soft_assignment/shared"),
                str(CODE / "gmm_soft_assignment/mixture_model")]
from common import fullcore_root, ENVIRONMENTS, read_tsv, sha256_file, write_json, write_tsv  # noqa: E402
from run_nested_cv import downstream_probabilities  # noqa: E402

PANEL = ROOT / "pacbio_validation/external_test"
OUT = ROOT / "pacbio_validation/external_test/test_time_saturation"
MODELS = fullcore_root(ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.task_id <= 18:
        raise ValueError(args.task_id)
    fold, seed = divmod(args.task_id - 1, 3)
    member = f"member_fold{fold + 1:02d}_seed{seed + 1:02d}"
    source = MODELS / "gmm_soft_assignment/members" / member
    model_path = source / "model.pkl"
    if sha256_file(model_path) != json.loads((source / "COMPLETE.json").read_text())["model_sha256"]:
        raise RuntimeError("Frozen GMM model changed")
    with model_path.open("rb") as handle:
        fitted = pickle.load(handle)
    pca = PANEL / "pca" / f"gmm_fold_{fold + 1:02d}"
    matrix = np.load(pca / "panel.npy", mmap_mode="r")
    samples = read_tsv(pca / "panel_samples.tsv")
    if matrix.shape != (len(samples), 2000, 256):
        raise RuntimeError("Unexpected PacBio GMM PCA shape")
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
        raise RuntimeError("GMM PCA row order differs from shared subsets")
    gmm = fitted["gmm"]
    responsibilities = [gmm.predict_proba(sample[:, :gmm.n_features_in_]) for sample in matrix]
    output = OUT / "gmm_soft_assignment/members" / member
    output.mkdir(parents=True, exist_ok=True)
    result = []
    for condition, (depth, replicate) in enumerate(zip(depths, replicates, strict=True)):
        membership = np.vstack([r[indices[condition, index, :depth].astype(int)].mean(axis=0)
                                for index, r in enumerate(responsibilities)])
        probabilities = downstream_probabilities(fitted["transform"], fitted["classifier"], membership)
        for sample, prob in zip(samples, probabilities, strict=True):
            result.append({"method": "gmm_soft_assignment", "member": member,
                "depth": depth, "replicate": replicate, "biosample_accession": sample["biosample_accession"],
                "source_panel": sample["source_panel"], "true_label": sample["environment"],
                **{f"prob_{label}": float(value) for label, value in zip(ENVIRONMENTS, prob, strict=True)}})
    write_tsv(output / "predictions.tsv", result)
    write_json(output / "COMPLETE.json", {"source_model_sha256": sha256_file(model_path),
        "pca_complete_sha256": sha256_file(pca / "COMPLETE.json"),
        "subset_indices_sha256": sha256_file(OUT / "subset_indices.npz"),
        "script_sha256": sha256_file(Path(__file__)), "predictions_sha256": sha256_file(output / "predictions.tsv"),
        "n_rows": len(result)})
    print("[COMPLETE]", output)


if __name__ == "__main__":
    main()
