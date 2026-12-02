#!/usr/bin/env python3
"""Fit GMM soft assignment on the ONT core and predict PacBio environments."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import sklearn

PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "gmm_soft_assignment/shared"))
sys.path.insert(0, str(CODE / "gmm_soft_assignment/mixture_model"))
from run_nested_cv import (Candidate, ENV_TO_INDEX, downstream_probabilities,
                           fit_downstream_classifier, fit_gmm, gmm_memberships, stable_seed)  # noqa: E402
from common import fullcore_root, prediction_rows, read_tsv, sha256_file, write_json, write_tsv  # noqa: E402

DATA = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
OUT = fullcore_root(PROJECT)


def main() -> None:
    task_id = int(sys.argv[1])
    tasks = read_tsv(OUT / "inputs/gmm_soft_assignment_members.tsv")
    task = tasks[task_id - 1]
    if int(task["task_id"]) != task_id: raise RuntimeError("GMM manifest task mismatch")
    fold = int(task["source_outer_fold"])
    candidate = json.loads(task["candidate_json"])
    selected = Candidate(model="unsupervised", pca_dim=int(candidate["pca_dim"]),
                         n_anchors=int(candidate["n_anchors"]), c_value=float(candidate["c_value"]),
                         composition_transform=str(candidate["composition_transform"]),
                         classifier_type=str(candidate["classifier_type"]),
                         l1_ratio=float(candidate["l1_ratio"]))
    cache = OUT / "gmm_pca_cache" / f"fold_{fold:02d}"
    if not (cache / "COMPLETE.json").is_file(): raise RuntimeError(f"Missing PCA cache {cache}")
    core = np.load(cache / "core.npy", mmap_mode="r")
    panel = np.load(cache / "panel.npy", mmap_mode="r")
    core_rows = read_tsv(cache / "core_samples.tsv")
    panel_rows = read_tsv(cache / "panel_samples.tsv")
    if core.shape != (150, 2000, 256) or panel.shape != (len(panel_rows), 2000, 256):
        raise RuntimeError("PCA cache dimension mismatch")
    for index, row in enumerate(core_rows):
        if int(row["sample_index"]) != index: raise RuntimeError("Core sample order mismatch")
    transformed = {index: core[index] for index in range(150)}
    panel_indexed = [{**row, "sample_index": str(150 + index)} for index, row in enumerate(panel_rows)]
    transformed.update({150 + index: panel[index] for index in range(len(panel_rows))})
    gmm_seed = stable_seed("fullcore_gmm", fold, selected.pca_dim, selected.n_anchors, task["seed"])
    gmm = fit_gmm(transformed, core_rows, selected.pca_dim, selected.n_anchors,
                  100000, 500, gmm_seed)
    train_x = gmm_memberships(transformed, core_rows, selected.pca_dim, gmm)
    panel_x = gmm_memberships(transformed, panel_indexed, selected.pca_dim, gmm)
    labels = np.asarray([ENV_TO_INDEX[row["environment"]] for row in core_rows], dtype=np.int64)
    classifier_seed = stable_seed("fullcore_anchor_downstream", fold, selected.pca_dim,
                                  selected.n_anchors, task["seed"])
    transform, classifier = fit_downstream_classifier(train_x, labels, selected, 1e-6, classifier_seed)
    probabilities = downstream_probabilities(transform, classifier, panel_x)
    out = OUT / "gmm_soft_assignment/members" / f"member_{task['member_id']}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "model.pkl").open("wb") as handle:
        pickle.dump({"gmm": gmm, "transform": transform, "classifier": classifier,
                     "candidate": selected, "gmm_seed": gmm_seed,
                     "classifier_seed": classifier_seed}, handle)
    write_tsv(out / "predictions.tsv", prediction_rows(panel_rows, probabilities))
    write_json(out / "COMPLETE.json", {"task": task,
        "selected_sha256": sha256_file(Path(task["selected_candidate_path"])),
        "pca_cache_complete_sha256": sha256_file(cache / "COMPLETE.json"),
        "model_sha256": sha256_file(out / "model.pkl"),
        "predictions_sha256": sha256_file(out / "predictions.tsv"),
        "implementation_sha256": sha256_file(Path(__file__)),
        "gmm_source_sha256": sha256_file(CODE / "gmm_soft_assignment/mixture_model/run_nested_cv.py"),
        "sklearn_version": sklearn.__version__, "n_core": len(core_rows), "n_panel": len(panel_rows)})
    print(f"[COMPLETE] {out}")


if __name__ == "__main__": main()
