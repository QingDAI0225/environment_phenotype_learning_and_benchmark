#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ENVIRONMENTS = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def responsibilities(values: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    means = model["means"].astype(np.float64, copy=False)
    covariance = model["covariances"].astype(np.float64, copy=False)
    weights = model["weights"].astype(np.float64, copy=False)
    values = values.astype(np.float64, copy=False)
    precision = 1.0 / covariance
    quadratic = (
        (values * values) @ precision.T
        - 2.0 * values @ (means * precision).T
        + np.sum((means * means) * precision, axis=1)[None, :]
    )
    normalizer = values.shape[1] * np.log(2.0 * np.pi) + np.log(covariance).sum(axis=1)
    return softmax(-0.5 * (quadratic + normalizer[None, :]) + np.log(weights)[None, :])


def model_probabilities(memberships: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    name = str(model["composition_transform"].item())
    values = memberships.astype(np.float64, copy=False)
    values = values / values.sum(axis=1, keepdims=True)
    if name == "clr_standard":
        logged = np.log(values + float(model["clr_pseudocount"].item()))
        values = logged - logged.mean(axis=1, keepdims=True)
    elif name not in {"none", "standard"}:
        raise RuntimeError(f"Unknown composition transform: {name}")
    if name in {"standard", "clr_standard"}:
        values = (values - model["scaler_mean"]) / model["scaler_scale"]
    logits = values @ model["classifier_coef"].T + model["classifier_intercept"]
    probabilities = softmax(logits)
    classes = model["classes"].astype(int)
    if not np.array_equal(classes, np.arange(len(ENVIRONMENTS))):
        raise RuntimeError(f"Unexpected classifier classes: {classes.tolist()}")
    return probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--pca-cache-root", required=True)
    parser.add_argument("--subset-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--outer-fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_fold = Path(args.model_root).resolve() / f"outer_fold_{args.outer_fold:02d}"
    pca_fold = Path(args.pca_cache_root).resolve() / f"outer_fold_{args.outer_fold:02d}" / "outer_refit"
    subset_dir = Path(args.subset_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"outer_fold_{args.outer_fold:02d}_seed{args.seed}.tsv"
    complete_path = output_path.with_suffix(".COMPLETE.json")
    model_path = model_fold / f"gmm_seed{args.seed}.npz"
    baseline_path = model_fold / "outer_seed_predictions.tsv"
    selected_path = model_fold / "selected_hyperparameters.json"
    pca_complete_path = pca_fold / "COMPLETE.json"
    subset_complete_path = subset_dir / "COMPLETE.json"
    identity = {
        "schema_version": 1,
        "outer_fold": args.outer_fold,
        "seed": args.seed,
        "model_sha256": sha256_file(model_path),
        "baseline_sha256": sha256_file(baseline_path),
        "selected_sha256": sha256_file(selected_path),
        "pca_complete_sha256": sha256_file(pca_complete_path),
        "subset_complete_sha256": sha256_file(subset_complete_path),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text())
        if complete.get("identity") != identity:
            raise RuntimeError(f"Immutable unit identity mismatch: {complete_path}")
        if sha256_file(output_path) != complete["artifact_sha256"]:
            raise RuntimeError(f"Unit artifact hash mismatch: {output_path}")
        print(f"[SKIP] verified {complete_path}")
        return

    selected = json.loads(selected_path.read_text())
    pca_dim = int(selected["pca_dim"])
    with np.load(model_path, allow_pickle=False) as handle:
        model = {name: handle[name] for name in handle.files}
    if model["means"].shape != (int(selected["n_anchors"]), pca_dim):
        raise RuntimeError("Selected hyperparameters do not match saved GMM")

    transformed = np.load(pca_fold / "transformed.npy", mmap_mode="r")
    cache_rows = read_tsv(pca_fold / "samples.tsv")
    cache_index = {row["biosample_accession"]: int(row["cache_index"]) for row in cache_rows}
    with np.load(subset_dir / "subset_indices.npz", allow_pickle=False) as handle:
        subset_samples = handle["sample_ids"].astype(str).tolist()
        chunk_counts = handle["chunk_counts"].astype(int)
        replicate_ids = handle["replicate_ids"].astype(int)
        counts = handle["counts"].astype(int)
        subset_indices = handle["indices"]
    subset_sample_index = {sample_id: index for index, sample_id in enumerate(subset_samples)}

    baseline_rows = [
        row for row in read_tsv(baseline_path) if int(row["seed"]) == args.seed
    ]
    if len(baseline_rows) != 25:
        raise RuntimeError(f"Expected 25 baseline predictions, saw {len(baseline_rows)}")
    output_rows: list[dict[str, object]] = []
    max_probability_error = 0.0
    for row in baseline_rows:
        sample_id = row["sample_id"]
        values = np.asarray(transformed[cache_index[sample_id], :, :pca_dim], dtype=np.float64)
        read_responsibilities = responsibilities(values, model)
        full_probability = model_probabilities(read_responsibilities.mean(axis=0, keepdims=True), model)[0]
        expected_probability = np.asarray(
            [float(row[f"prob_{environment}"]) for environment in ENVIRONMENTS]
        )
        max_probability_error = max(
            max_probability_error, float(np.max(np.abs(full_probability - expected_probability)))
        )
        metadata = {
            "outer_fold": args.outer_fold,
            "seed": args.seed,
            "sample_id": sample_id,
            "true_label": row["true_label"],
            "benchmark_project_id": row["benchmark_project_id"],
            "source_bioproject_accession": row["source_bioproject_accession"],
        }
        sidx = subset_sample_index[sample_id]
        for condition_index, (k, replicate) in enumerate(zip(chunk_counts, replicate_ids, strict=True)):
            count = counts[condition_index, sidx]
            if count != k:
                raise RuntimeError(f"Subset count mismatch for {sample_id}: {count} != {k}")
            read_indices = subset_indices[condition_index, sidx, :count].astype(int)
            probability = model_probabilities(
                read_responsibilities[read_indices].mean(axis=0, keepdims=True), model
            )[0]
            output_rows.append({
                **metadata,
                "chunk_count": int(k),
                "replicate_id": int(replicate),
                **{f"prob_{environment}": float(probability[index]) for index, environment in enumerate(ENVIRONMENTS)},
            })
        output_rows.append({
            **metadata,
            "chunk_count": 2000,
            "replicate_id": 1,
            **{f"prob_{environment}": float(full_probability[index]) for index, environment in enumerate(ENVIRONMENTS)},
        })

    # Saved GMM means and covariances use float32. Scikit-learn scores
    # the fitted model before serialization. Allow 1e-4 in the predicted probabilities.
    if max_probability_error > 1e-4:
        raise RuntimeError(
            f"Saved GMM predictions differ from the fitted model: max probability error={max_probability_error:.3g}"
        )
    write_tsv(output_path, output_rows)
    complete = {
        "identity": identity,
        "artifact": str(output_path),
        "artifact_sha256": sha256_file(output_path),
        "n_rows": len(output_rows),
        "max_full_depth_probability_error": max_probability_error,
    }
    temporary = complete_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(complete, indent=2, sort_keys=True) + "\n")
    temporary.replace(complete_path)
    print(json.dumps(complete, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
