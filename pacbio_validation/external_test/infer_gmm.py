#!/usr/bin/env python3
"""Apply the full-core ONT GMM soft assignment models to PacBio reads."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "fullcore_refit"), str(CODE / "gmm_soft_assignment/shared"), str(CODE / "gmm_soft_assignment/mixture_model")]
from common import fullcore_root, prediction_rows, read_tsv, sha256_file, write_json, write_tsv  # noqa: E402
from run_nested_cv import downstream_probabilities  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", type=int, required=True)
    args = p.parse_args()
    if not 1 <= args.task_id <= 18:
        raise ValueError(args.task_id)
    fold, seed = divmod(args.task_id - 1, 3)
    member = f"member_fold{fold + 1:02d}_seed{seed + 1:02d}"
    member_dir = fullcore_root(ROOT) / "gmm_soft_assignment/members" / member
    source = member_dir / "model.pkl"
    previous = json.loads((member_dir / "COMPLETE.json").read_text())
    if sha256_file(source) != previous["model_sha256"]:
        raise RuntimeError(f"Frozen GMM model changed: {source}")
    with source.open("rb") as handle:
        fitted = pickle.load(handle)
    transformed = ROOT / "pacbio_validation/external_test/pca" / f"gmm_fold_{fold + 1:02d}"
    matrix = np.load(transformed / "panel.npy", mmap_mode="r")
    rows = read_tsv(transformed / "panel_samples.tsv")
    if matrix.shape != (len(rows), 2000, 256):
        raise RuntimeError("Unexpected transformed panel shape")
    gmm = fitted["gmm"]
    membership = np.vstack([gmm.predict_proba(sample[:, :gmm.n_features_in_]).mean(axis=0) for sample in matrix])
    probabilities = downstream_probabilities(fitted["transform"], fitted["classifier"], membership)
    out = ROOT / "pacbio_validation/external_test/gmm_soft_assignment/members" / member
    out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / "predictions.tsv", prediction_rows(rows, probabilities))
    write_json(out / "COMPLETE.json", {"n_panel": len(rows), "source_model_sha256": sha256_file(source),
        "pca_complete_sha256": sha256_file(transformed / "COMPLETE.json"),
        "predictions_sha256": sha256_file(out / "predictions.tsv"), "implementation_sha256": sha256_file(Path(__file__))})
    print("[COMPLETE]", out)


if __name__ == "__main__":
    main()
