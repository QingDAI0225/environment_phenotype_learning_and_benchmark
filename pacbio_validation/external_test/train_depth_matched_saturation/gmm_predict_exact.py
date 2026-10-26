#!/usr/bin/env python3
"""Replay original ONT GMM refit, verify predictions, and apply to PacBio."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
PANEL = ROOT / "pacbio_validation/external_test"
FIXED = PANEL / "test_time_saturation"
OUT = Path(__file__).resolve().parent
ANALYSES = ROOT / "embedding_results/method_benchmark_data_20260503/analyses"
SOURCE = ANALYSES / "environment_attention_optuna_expanded56_v2/embedding"
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)
SEEDS = (20260819, 20260820, 20260821)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 7), required=True)
    args = parser.parse_args()
    root = ANALYSES / ("main_aligned_matched_depth_2000_replay_v1" if args.depth == 2000
                       else "main_aligned_matched_depth_9depth_v1")
    snapshot = root / "code_snapshot"
    sys.path[:0] = [str(snapshot / x) for x in
                    ("matched_depth_retrain", "anchor_allocation", "embedding_depth_retrain",
                     "environment_attention_optuna", "shared")]
    from gmm_anchor import (classifier_seed, gmm_seed, matrix_rows, pca_seed,
                            read_membership, sample_memberships)  # noqa: E402
    from dataset import asset_identities, file_map, load_bags, read_subsets  # noqa: E402
    from run_nested_cv import (Candidate, downstream_probabilities, fit_downstream_classifier,
                               fit_gmm, fit_pca_bags)  # noqa: E402
    from splits import split_sample_ids  # noqa: E402
    source = root / "gmm_anchor" / f"depth_{args.depth:04d}" / f"outer_fold_{args.fold:02d}"
    marker = json.loads((source / "COMPLETE.json").read_text())
    for name in ("selected_candidate.json", "seed_predictions.tsv"):
        if marker["artifacts"][name] != sha(source / name):
            raise RuntimeError(f"Archived GMM result changed: {source / name}")
    manifest = root / "frozen_subsets/sampled_read_id_manifest.tsv"
    original_manifest = json.loads((SOURCE / f"outer_fold_{args.fold:02d}/run_manifest.json").read_text())
    split_path = Path(original_manifest["split_manifest"])
    if marker["identity"]["inputs"].get(str(split_path)) != sha(split_path) or \
       marker["identity"]["inputs"].get(str(manifest)) != sha(manifest):
        raise RuntimeError("Archived split or read subsets changed")
    splits = read_tsv(split_path)
    core = {row["biosample_accession"]: row for row in splits if int(row["outer_fold"]) == args.fold}
    train_order = sorted(set().union(*(split_sample_ids(splits, args.fold, inner, "inner_train")
                                       for inner in range(1, 6))))
    test_order = sorted(split_sample_ids(splits, args.fold, 0, "outer_test"))
    if len(train_order) != 125 or len(test_order) != 25:
        raise RuntimeError("ONT outer split changed")
    subset = read_subsets(manifest, args.depth, set(train_order + test_order))
    required = {sample: subset[(1, sample)] for sample in train_order}
    required.update({sample: set().union(*(subset[(rep, sample)] for rep in range(1, 11)))
                     for sample in test_order})
    # The archived run-index contents drifted, but its embedding paths remain
    # usable only when each read asset matches the frozen asset manifest.
    run_index = Path(original_manifest["embedding"]["run_index"])
    core_index = {row["biosample_accession"]: row for row in read_tsv(run_index)}
    paths = file_map(core_index, required)
    assets = asset_identities(Path(original_manifest["embedding"]["asset_manifest"]),
                              {path for sample in paths.values() for path in sample.values()})
    raw = load_bags(paths, assets)
    all_order = train_order + test_order
    matrix, row_map = matrix_rows(raw, all_order)
    fit_rows = [row_map[s] for s in train_order]
    eval_rows = [row_map[s] for s in test_order]
    pca, transformed = fit_pca_bags(matrix, fit_rows, eval_rows, 256, 50000,
        pca_seed(args.depth, args.fold, "outer", True))
    selected_row = json.loads((source / "selected_candidate.json").read_text())
    candidate = Candidate(**{field: selected_row[field] for field in Candidate.__dataclass_fields__})
    if candidate.candidate_id != selected_row["candidate_id"]:
        raise RuntimeError("Selected GMM candidate changed")
    labels = {sample: CLASSES.index(core[sample]["environment"]) for sample in all_order}
    y_train = np.asarray([labels[s] for s in train_order])
    samples = read_tsv(PANEL / "packed_panel/samples.tsv")
    sample_ids = [row["biosample_accession"] for row in samples]
    if len(samples) != 148:
        raise RuntimeError("PacBio panel changed")
    with np.load(FIXED / "subset_indices.npz", allow_pickle=False) as handle:
        if handle["sample_ids"].astype(str).tolist() != sample_ids:
            raise RuntimeError("PacBio subset order changed")
        positions = [i for i, value in enumerate(handle["depths"]) if int(value) == args.depth]
        indices = (handle["indices"][positions, :, :args.depth].astype(np.int32)
                   if args.depth < 2000 else
                   np.broadcast_to(np.arange(2000, dtype=np.int32), (1, 148, 2000)))
    if len(indices) != (1 if args.depth == 2000 else 10):
        raise RuntimeError("PacBio test replicates changed")
    packed = np.load(PANEL / "packed_panel/embeddings.npy", mmap_mode="r")
    pacbio = [pca.transform(np.asarray(packed[i])).astype(np.float32)[:, :candidate.pca_dim]
              for i in range(len(samples))]
    archived = {(int(row["seed_index"]), row["sample_id"]): row
                for row in read_tsv(source / "seed_predictions.tsv") if int(row["replicate"]) == 1}
    archived_iterations = json.loads((source / "outer_gmm_iterations.json").read_text())
    result = np.empty((3, len(indices), 148, 5), dtype=np.float32)
    refits = []
    parity_errors = []
    for seed_index, seed in enumerate(SEEDS, start=1):
        model = fit_gmm(transformed, fit_rows, candidate.pca_dim, candidate.n_anchors,
            100000, 500, gmm_seed(args.depth, args.fold, "outer", candidate.pca_dim,
                                  candidate.n_anchors, seed, True))
        train_x = sample_memberships(transformed, fit_rows, candidate.pca_dim, model)
        transform, classifier = fit_downstream_classifier(train_x, y_train, candidate, 1e-6,
            classifier_seed(args.depth, args.fold, "outer", candidate.pca_dim,
                            candidate.n_anchors, seed, True))
        positions = {sample: {read_id: i for i, read_id in enumerate(sorted(raw[sample]))}
                     for sample in test_order}
        ont_x = np.vstack([read_membership(
            transformed[int(row_map[sample]["sample_index"])][
                [positions[sample][read_id] for read_id in sorted(subset[(1, sample)])],
                :candidate.pca_dim], model) for sample in test_order])
        ont_prob = downstream_probabilities(transform, classifier, ont_x)
        expected = np.asarray([[float(archived[(seed_index, sample)][f"prob_{label}"])
                                for label in CLASSES] for sample in test_order])
        error = float(np.abs(ont_prob - expected).max())
        print(f"[PARITY] depth={args.depth} fold={args.fold} seed={seed_index} "
              f"iterations={model.n_iter_}/{archived_iterations[str(seed_index)]} "
              f"max_abs_error={error:.9g}", flush=True)
        if error > 5e-5:
            raise RuntimeError(f"ONT GMM refit parity failed: {source}, seed={seed_index}, error={error:g}")
        parity_errors.append(error)
        for rep in range(len(indices)):
            x = np.vstack([read_membership(pacbio[i][indices[rep, i]], model)
                           for i in range(len(samples))])
            result[seed_index - 1, rep] = downstream_probabilities(transform, classifier, x)
        refits.append((model, transform, classifier))
        print(f"[PREDICT] GMM depth={args.depth} fold={args.fold} seed={seed_index}", flush=True)
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=-1), 1, atol=1e-5):
        raise RuntimeError("Invalid PacBio GMM probabilities")
    target = OUT / "gmm_anchor" / f"depth_{args.depth:04d}" / f"outer_fold_{args.fold:02d}"
    target.mkdir(parents=True, exist_ok=True)
    output = target / "probabilities.npz"
    np.savez_compressed(output, probabilities=result, sample_ids=np.asarray(sample_ids))
    with (target / "fitted_model.pkl").open("wb") as f:
        pickle.dump((pca, refits), f, protocol=pickle.HIGHEST_PROTOCOL)
    (target / "COMPLETE.json").write_text(json.dumps({
        "source": str(source), "source_selected_sha256": sha(source / "selected_candidate.json"),
        "source_seed_predictions_sha256": sha(source / "seed_predictions.tsv"),
        "pacbio_subset_sha256": sha(FIXED / "subset_indices.npz"),
        "pacbio_packed_complete_sha256": sha(PANEL / "packed_panel/COMPLETE.json"),
        "script_sha256": sha(Path(__file__)), "parity_max_abs_error": max(parity_errors),
        "model_sha256": sha(target / "fitted_model.pkl"),
        "probabilities_sha256": sha(output), "shape": list(result.shape)}, indent=2, sort_keys=True) + "\n")
    print(f"[COMPLETE] GMM depth={args.depth} fold={args.fold} ONT parity={max(parity_errors):.3g}", flush=True)


if __name__ == "__main__":
    main()
