#!/usr/bin/env python3
"""Reproduce the formal GMM anchor model, then refit at frozen read depths."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "anchor_allocation"), str(ROOT / "matched_depth_retrain"),
                str(ROOT / "shared")]

from method_benchmark_common import parse_read_id, read_tsv, shift0_files  # noqa: E402
from common import (DEPTHS, ENVIRONMENTS, checked_complete, complete, manifest,
                    read_ids, write_json_immutable, write_tsv_immutable)  # noqa: E402
from run_nested_cv import (Candidate, downstream_probabilities, fit_downstream_classifier,
                           fit_gmm, fit_pca_bags, gmm_memberships, labels,
                           cache_directory,
                           project_heldout_folds, resolve_splits, score, selection_key,
                           split_by_heldout, stable_seed)  # noqa: E402

SEEDS = (20260819, 20260820, 20260821)
PCA_DIMS = (32, 64, 128, 256)
ANCHORS = (32, 64, 128)


def load_pca_cache_by_hash(directory: Path) -> tuple[dict[int, np.ndarray], list[dict[str, str]]]:
    """Read the historical PCA cache after content checks; mtimes may be refreshed."""
    payload = json.loads((directory / "COMPLETE.json").read_text())
    for name, expected in payload["artifacts"].items():
        artifact = directory / name
        digest = hashlib.sha256()
        with artifact.open("rb") as source:
            for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
                digest.update(chunk)
        expected_sha = expected if isinstance(expected, str) else expected["sha256"]
        if digest.hexdigest() != expected_sha:
            raise RuntimeError(f"Historical PCA cache content changed: {artifact}")
    matrix = np.load(directory / "transformed.npy", mmap_mode="r")
    rows = read_tsv(directory / "samples.tsv")
    if matrix.shape[0] != len(rows):
        raise RuntimeError(f"Historical PCA cache row mismatch: {directory}")
    return {int(row["sample_index"]): matrix[int(row["cache_index"])] for row in rows}, rows


def candidates() -> list[Candidate]:
    output = []
    for dim in PCA_DIMS:
        for k in ANCHORS:
            for transform in ("none", "standard", "clr_standard"):
                for classifier in ("logistic_l2", "logistic_elasticnet", "shrinkage_lda"):
                    if classifier == "shrinkage_lda":
                        output.append(Candidate("unsupervised", dim, k,
                                                composition_transform=transform,
                                                classifier_type=classifier))
                    else:
                        for c in (0.01, 0.1, 1.0, 10.0):
                            for ratio in ((0.1, 0.5, 0.9) if classifier == "logistic_elasticnet" else (0.0,)):
                                output.append(Candidate("unsupervised", dim, k, c_value=c,
                                                        composition_transform=transform,
                                                        classifier_type=classifier, l1_ratio=ratio))
    if len(output) != 612 or len({c.candidate_id for c in output}) != 612:
        raise RuntimeError("Formal GMM grid is not 612 unique candidates")
    return output


def stable_read_membership(values: np.ndarray, model: object) -> np.ndarray:
    """Normalize finite GMM responsibilities before averaging a read subset."""
    probabilities = np.asarray(model.predict_proba(values.astype(np.float64, copy=False)),
                               dtype=np.float64)
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise RuntimeError("Invalid GMM read responsibilities")
    totals = probabilities.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise RuntimeError("GMM produced a zero-responsibility read")
    composition = (probabilities / totals).mean(axis=0)
    return composition / composition.sum()


def stable_memberships(transformed: dict[int, np.ndarray], rows: list[dict],
                       dim: int, model: object) -> np.ndarray:
    # Preserve exact formal-model output whenever its original numerical guard passes.
    try:
        return gmm_memberships(transformed, rows, dim, model)
    except RuntimeError as exc:
        if str(exc) != "GMM sample memberships do not sum to one":
            raise
    return np.vstack([stable_read_membership(
        transformed[int(row["sample_index"])][:, :dim], model) for row in rows])


def packed_inputs(args: argparse.Namespace):
    packed = args.packed_dir
    saved = json.loads((packed / "COMPLETE.json").read_text())
    if saved["reads_per_sample"] != 2000 or saved["normalization"] != "per_read_l2":
        raise RuntimeError("Expected original 2000-read L2-normalized packed asset")
    for name in ("embeddings.npy", "samples.tsv"):
        observed = (packed / name).stat()
        expected = saved["artifacts"][name]
        if observed.st_size != expected["size_bytes"]:
            raise RuntimeError(f"Changed packed asset: {name}")
        digest = hashlib.sha256()
        with (packed / name).open("rb") as source:
            for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected["sha256"]:
            raise RuntimeError(f"Packed asset content hash mismatch: {name}")
    rows = read_tsv(packed / "samples.tsv")
    if len(rows) != 150 or [int(r["sample_index"]) for r in rows] != list(range(150)):
        raise RuntimeError("Invalid packed sample order")
    matrix = np.load(packed / "embeddings.npy", mmap_mode="r")
    if matrix.shape != (300000, 4096) or matrix.dtype != np.float32:
        raise RuntimeError("Invalid packed embedding dimensions")
    return matrix, rows


def depth_matrix(matrix: np.ndarray, rows: list[dict], subsets: dict,
                 core: dict, train_ids: set[str], depth: int, train_replicate: int):
    blocks, selected_ids, reduced_rows = [], {}, []
    start = 0
    for row in rows:
        sample = row["biosample_accession"]
        files = shift0_files(Path(core[sample]["embedding_path_l20_frag4000"]), "L20")
        ids = [parse_read_id(path) for path in files]
        if len(ids) != 2000 or len(set(ids)) != 2000:
            raise RuntimeError(f"Packed read mapping is not one-to-one: {sample}")
        expected_hash = hashlib.sha256("\n".join(path.name for path in files).encode()).hexdigest()
        if row["selected_read_files_sha256"] != expected_hash:
            raise RuntimeError(f"Read order changed since packing: {sample}")
        if depth == 2000:
            continue
        required = (subsets[(train_replicate, sample)] if sample in train_ids else
                    set().union(*(subsets[(rep, sample)] for rep in range(1, 11))))
        if not required <= set(ids):
            raise RuntimeError(f"Frozen read ID missing in packed bag: {sample}")
        indexes = [i for i, read_id in enumerate(ids) if read_id in required]
        selected_ids[sample] = [ids[i] for i in indexes]
        block = np.asarray(matrix[int(row["row_start"]):int(row["row_stop"])][indexes], dtype=np.float32)
        blocks.append(block)
        reduced_rows.append({**row, "row_start": start, "row_stop": start + len(block)})
        start += len(block)
    if depth == 2000:
        return matrix, rows, None
    return np.concatenate(blocks), reduced_rows, selected_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    parser.add_argument("--outer-fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--train-replicate", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--packed-dir", type=Path, required=True)
    parser.add_argument("--run-index", type=Path, required=True)
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--pca-cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    seeds = tuple(seed + args.train_replicate - 1 for seed in SEEDS)
    matrix, rows = packed_inputs(args)
    core = {r["biosample_accession"]: r for r in read_tsv(args.run_index)}
    if set(core) != {r["biosample_accession"] for r in rows}:
        raise RuntimeError("Run index differs from packed core sample set")
    reference = args.reference_root / "unsupervised" / f"outer_fold_{args.outer_fold:02d}"
    historical = json.loads((reference / "run_manifest.json").read_text())
    if historical["packed_complete_sha256"] != hashlib.sha256(
            (args.packed_dir / "COMPLETE.json").read_bytes()).hexdigest():
        raise RuntimeError("Reference GMM used a different packed asset")
    if historical["implementation_sha256"]["run_nested_cv.py"] != hashlib.sha256(
            (ROOT / "anchor_allocation" / "run_nested_cv.py").read_bytes()).hexdigest():
        raise RuntimeError("Original GMM implementation no longer matches")
    if historical["software"]["numpy"] != np.__version__ or historical["software"]["sklearn"] != sklearn.__version__:
        raise RuntimeError("Runtime NumPy/scikit-learn versions differ from original GMM")
    expected_args = {
        "seeds": "20260819,20260820,20260821",
        "unsupervised_pca_dims": "32,64,128,256",
        "unsupervised_anchor_counts": "32,64,128",
        "composition_transforms": "none,standard,clr_standard",
        "unsupervised_classifiers": "logistic_l2,logistic_elasticnet,shrinkage_lda",
        "c_grid": "0.01,0.1,1,10",
        "elasticnet_l1_ratios": "0.1,0.5,0.9",
        "gmm_fit_read_cap": 100000,
        "gmm_max_iter": 500,
        "pca_fit_read_cap": 50000,
        "clr_pseudocount": 1e-6,
    }
    for key, expected in expected_args.items():
        if historical["args"].get(key) != expected:
            raise RuntimeError(f"Original GMM parameter differs: {key}")
    packed_complete = json.loads((args.packed_dir / "COMPLETE.json").read_text())
    # The original run index was lost. The reconstructed index is core-only and
    # cannot have the original byte hash; read-file order is checked against
    # every packed samples.tsv fingerprint in depth_matrix below.
    original_index_sha = packed_complete["run_index_sha256"]
    reconstructed_index_sha = hashlib.sha256(args.run_index.read_bytes()).hexdigest()
    if reconstructed_index_sha != original_index_sha and len(core) != 150:
        raise RuntimeError("Reconstructed run index is not the full core panel")
    _, outer_train, outer_test, inner_folds = resolve_splits(rows, args.outer_fold)
    train_ids = {r["biosample_accession"] for r in outer_train}
    test_ids = {r["biosample_accession"] for r in outer_test}
    original = {r["sample_id"] for r in read_tsv(reference / "outer_predictions.tsv")}
    if test_ids != original:
        raise RuntimeError("Outer test split differs from original GMM")
    historical_cache_root = args.pca_cache_dir
    cache_completions = []
    if args.depth == 2000:
        for inner_number in range(1, 6):
            cache_complete = cache_directory(historical_cache_root, args.outer_fold,
                                             f"inner_{inner_number:02d}") / "COMPLETE.json"
            reference_unit = reference / "inner_units" / f"task_{(inner_number - 1) * 12 + 1:04d}.COMPLETE.json"
            expected = json.loads(reference_unit.read_text())["identity"]["pca_cache_complete_sha256"]
            if hashlib.sha256(cache_complete.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Inner {inner_number} PCA cache completion differs from accepted GMM run")
            cache_completions.append(cache_complete)
        outer_complete = cache_directory(historical_cache_root, args.outer_fold, "outer_refit") / "COMPLETE.json"
        if hashlib.sha256(outer_complete.read_bytes()).hexdigest() != historical["pca_cache_complete_sha256"]:
            raise RuntimeError("Outer PCA cache completion differs from accepted GMM run")
        cache_completions.append(outer_complete)
    subsets = ({} if args.depth == 2000 else
               read_ids(args.subset_manifest, args.depth, set(core)))
    if args.depth == 2000 and not historical_cache_root.is_dir():
        raise RuntimeError("Historical PCA cache required for accepted full-depth GMM reference")
    output = (args.out_dir / "gmm_anchor" / f"depth_{args.depth:04d}" /
              f"train_rep_{args.train_replicate:02d}" / f"outer_fold_{args.outer_fold:02d}")
    identity = manifest([
        args.packed_dir / "COMPLETE.json", args.packed_dir / "samples.tsv",
        args.run_index, args.subset_manifest, reference / "run_manifest.json",
        reference / "outer_predictions.tsv", reference / "selected_hyperparameters.json",
        *cache_completions,
    ], [Path(__file__), ROOT / "anchor_allocation" / "run_nested_cv.py",
        ROOT / "matched_depth_retrain" / "common.py",
        ROOT / "shared" / "method_benchmark_common.py"],
        method="gmm_anchor", depth=args.depth, outer_fold=args.outer_fold,
        seeds=list(seeds), pca_fit_read_cap=50000, gmm_fit_read_cap=100000,
        gmm_max_iter=500, clr_pseudocount=1e-6, candidate_count=612,
        training_replicate=args.train_replicate, test_replicates=list(range(1, 11)), align_main=True,
        packed_original_run_index_sha256=original_index_sha,
        reconstructed_run_index_sha256=reconstructed_index_sha)
    if args.validate_only:
        depth_matrix(matrix, rows, subsets, core, train_ids, args.depth, args.train_replicate)
        print(f"[OK] depth={args.depth} fold={args.outer_fold}; packed/reference/split/runtime verified")
        return
    if checked_complete(output, identity):
        print(f"[SKIP] {output}")
        return
    work_matrix, work_rows, selected_ids = depth_matrix(matrix, rows, subsets, core, train_ids,
                                                         args.depth, args.train_replicate)
    row_map = {r["biosample_accession"]: r for r in work_rows}
    candidates_all = candidates()
    groups = defaultdict(list)
    for candidate in candidates_all:
        groups[(candidate.pca_dim, candidate.n_anchors)].append(candidate)
    cv = defaultdict(list)
    failures = []
    for inner in inner_folds:
        fit, val = split_by_heldout(outer_train, inner["heldout"])
        fit_rows = [row_map[r["biosample_accession"]] for r in fit]
        val_rows = [row_map[r["biosample_accession"]] for r in val]
        if args.depth == 2000:
            transformed, cache_rows = load_pca_cache_by_hash(
                cache_directory(historical_cache_root, args.outer_fold, f"inner_{int(inner['fold']):02d}"))
            if {r["biosample_accession"] for r in cache_rows} != {r["biosample_accession"] for r in outer_train}:
                raise RuntimeError("Full-depth inner PCA cache sample panel mismatch")
        else:
            _, transformed = fit_pca_bags(work_matrix, fit_rows, val_rows, 256, 50000,
                                          stable_seed("anchor_pca", args.outer_fold, inner["fold"]))
        for (dim, k), group in groups.items():
            members = []
            try:
                for seed in seeds:
                    model = fit_gmm(transformed, fit_rows, dim, k, 100000, 500,
                                    stable_seed("anchor_gmm", args.outer_fold, inner["fold"], dim, k, seed))
                    members.append((stable_memberships(transformed, fit_rows, dim, model),
                                    stable_memberships(transformed, val_rows, dim, model)))
            except RuntimeError as exc:
                if "GMM did not converge" not in str(exc):
                    raise
                failures.append({"inner_fold": int(inner["fold"]), "pca_dim": dim,
                                 "n_anchors": k, "reason": str(exc)})
                continue
            for candidate in group:
                probabilities = []
                for seed, (x_fit, x_val) in zip(seeds, members, strict=True):
                    try:
                        transform, classifier = fit_downstream_classifier(
                            x_fit, labels(fit), candidate, 1e-6,
                            stable_seed("anchor_downstream_classifier", args.outer_fold,
                                        inner["fold"], dim, k, seed))
                    except RuntimeError as exc:
                        if "Downstream classifier reached max_iter" not in str(exc):
                            raise
                        failures.append({"inner_fold": int(inner["fold"]),
                                         "candidate_id": candidate.candidate_id,
                                         "reason": str(exc)})
                        break
                    probabilities.append(downstream_probabilities(transform, classifier, x_val))
                if len(probabilities) == len(seeds):
                    cv[candidate.candidate_id].append({"inner_fold": int(inner["fold"]),
                        **score(labels(val), np.mean(probabilities, axis=0))})
        print(f"[INNER] depth={args.depth} outer={args.outer_fold} fold={inner['fold']}", flush=True)
    summaries = [{"candidate_id": c.candidate_id, **c.__dict__,
                  "mean_macro_f1": float(np.mean([r["macro_f1"] for r in cv[c.candidate_id]])),
                  "mean_log_loss": float(np.mean([r["log_loss"] for r in cv[c.candidate_id]]))}
                 for c in candidates_all if len(cv[c.candidate_id]) == 5]
    if not summaries:
        raise RuntimeError("No GMM candidate converged across all five inner folds")
    selected_row = min(summaries, key=selection_key)
    selected = next(c for c in candidates_all if c.candidate_id == selected_row["candidate_id"])
    fit_rows = [row_map[r["biosample_accession"]] for r in outer_train]
    test_rows = [row_map[r["biosample_accession"]] for r in outer_test]
    if args.depth == 2000:
        transformed, cache_rows = load_pca_cache_by_hash(
            cache_directory(historical_cache_root, args.outer_fold, "outer_refit"))
        if {r["biosample_accession"] for r in cache_rows} != {r["biosample_accession"] for r in outer_train + outer_test}:
            raise RuntimeError("Full-depth outer PCA cache sample panel mismatch")
    else:
        _, transformed = fit_pca_bags(work_matrix, fit_rows, test_rows, 256, 50000,
                                      stable_seed("anchor_outer_pca", args.outer_fold))
    seed_probs = {}
    for seed_index, seed in enumerate(seeds, 1):
        model = fit_gmm(transformed, fit_rows, selected.pca_dim, selected.n_anchors, 100000, 500,
                        stable_seed("outer_gmm", args.outer_fold, selected.pca_dim, selected.n_anchors, seed))
        fit_x = stable_memberships(transformed, fit_rows, selected.pca_dim, model)
        transform, classifier = fit_downstream_classifier(
            fit_x, labels(outer_train), selected, 1e-6,
            stable_seed("outer_anchor_downstream_classifier", args.outer_fold,
                        selected.pca_dim, selected.n_anchors, seed))
        for rep in range(1, 11):
            if args.depth == 2000:
                test_x = stable_memberships(transformed, test_rows, selected.pca_dim, model)
            else:
                test_x = np.vstack([
                    stable_read_membership(transformed[int(row_map[r["biosample_accession"]]["sample_index"])][
                        [i for i, read_id in enumerate(selected_ids[r["biosample_accession"]])
                         if read_id in subsets[(rep, r["biosample_accession"])]], :selected.pca_dim], model)
                    for r in outer_test])
            seed_probs[(seed_index, rep)] = downstream_probabilities(transform, classifier, test_x)
    predictions = []
    metrics = []
    for rep in range(1, 11):
        prob = np.mean([seed_probs[(i, rep)] for i in range(1, 4)], axis=0)
        metrics.append({"outer_fold": args.outer_fold, "depth": args.depth, "replicate": rep,
                        **score(labels(outer_test), prob)})
        for index, row in enumerate(outer_test):
            predictions.append({"outer_fold": args.outer_fold, "depth": args.depth,
                                "replicate": rep, "sample_id": row["biosample_accession"],
                                "true_label": row["environment"],
                                "predicted_label": ENVIRONMENTS[int(prob[index].argmax())],
                                **{f"prob_{env}": float(prob[index, j])
                                   for j, env in enumerate(ENVIRONMENTS)}})
    output.mkdir(parents=True, exist_ok=True)
    write_json_immutable(output / "selected_candidate.json", selected_row)
    write_json_immutable(output / "inner_scores.json", {"candidate_folds": cv,
                                                       "failures": failures,
                                                       "eligible_candidates": len(summaries)})
    write_tsv_immutable(output / "outer_predictions.tsv", predictions)
    write_tsv_immutable(output / "replicate_metrics.tsv", metrics)
    complete(output, identity, ["selected_candidate.json", "inner_scores.json",
                                "outer_predictions.tsv", "replicate_metrics.tsv"])
    print(output)


if __name__ == "__main__":
    main()
