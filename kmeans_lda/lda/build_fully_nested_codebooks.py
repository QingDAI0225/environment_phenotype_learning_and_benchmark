#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from method_benchmark_common import (
    make_folds,
    read_tsv,
    write_tsv,
)


ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--outer-fold", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sampling-seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8192)
    return parser.parse_args()


def stable_seed(*parts: object) -> int:
    payload = "\0".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_artifacts(directory: Path, payload: dict[str, object]) -> None:
    for name, expected in payload["artifacts"].items():
        path = directory / name
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"Completed codebook artifact mismatch: {path}")


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def inner_folds(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    projects: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        projects[row["environment"]].add(row["benchmark_project_id"])
    ordered = {environment: sorted(values) for environment, values in projects.items()}
    if set(ordered) != set(ENV_ORDER) or any(len(values) != 5 for values in ordered.values()):
        raise RuntimeError(f"Expected five projects per environment: {ordered}")
    return [
        {
            "fold": fold + 1,
            "heldout": {environment: ordered[environment][fold] for environment in ENV_ORDER},
        }
        for fold in range(5)
    ]


def split_rows(
    rows: list[dict[str, str]], heldout: dict[str, str]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    train = [row for row in rows if row["benchmark_project_id"] != heldout[row["environment"]]]
    evaluation = [row for row in rows if row["benchmark_project_id"] == heldout[row["environment"]]]
    if {row["benchmark_project_id"] for row in train} & {
        row["benchmark_project_id"] for row in evaluation
    }:
        raise RuntimeError("Project leakage in codebook split")
    source_overlap = {
        row["source_bioproject_accession"] for row in train
    } & {
        row["source_bioproject_accession"] for row in evaluation
    }
    if source_overlap:
        raise RuntimeError(
            f"Source BioProject leakage in codebook split: {sorted(source_overlap)}"
        )
    return train, evaluation


def abundance_rows(
    labels: np.ndarray,
    rows: list[dict[str, str]],
    k: int,
    fold: int,
    split: str,
) -> list[dict[str, object]]:
    output = []
    cursor = 0
    for row in rows:
        count = int(row["row_stop"]) - int(row["row_start"])
        sample_labels = labels[cursor:cursor + count]
        if len(sample_labels) != count:
            raise RuntimeError("Codebook label/sample boundary mismatch")
        abundance = np.bincount(sample_labels, minlength=k).astype(np.float64) / count
        output.append({
            "fold": fold,
            "split": split,
            "environment": row["environment"],
            "benchmark_project_id": row["benchmark_project_id"],
            "source_bioproject_accession": row["source_bioproject_accession"],
            "biosample_accession": row["biosample_accession"],
            "run_accession": row["run_accession"],
            **{f"cluster_{index}": f"{abundance[index]:.8f}" for index in range(k)},
        })
        cursor += count
    if cursor != len(labels):
        raise RuntimeError("Unused codebook labels after sample aggregation")
    return output


def chunk_indices(rows: list[dict[str, str]]) -> np.ndarray:
    return np.concatenate([
        np.arange(int(row["row_start"]), int(row["row_stop"]), dtype=np.int64)
        for row in rows
    ])


def fit_codebook_split(
    matrix: np.ndarray,
    train_rows: list[dict[str, str]],
    eval_rows: list[dict[str, str]],
    output_dir: Path,
    k: int,
    seed: int,
    batch_size: int,
    fold: int,
    eval_name: str,
    protocol_hash: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_ids = {row["biosample_accession"] for row in train_rows}
    eval_ids = {row["biosample_accession"] for row in eval_rows}
    if train_ids & eval_ids:
        raise RuntimeError("Sample leakage in codebook split")
    source_overlap = {
        row["source_bioproject_accession"] for row in train_rows
    } & {
        row["source_bioproject_accession"] for row in eval_rows
    }
    if source_overlap:
        raise RuntimeError(
            f"Source BioProject leakage in codebook fit: {sorted(source_overlap)}"
        )
    expected_identity = {
        "schema_version": 1,
        "k": k,
        "seed": seed,
        "fold": fold,
        "eval_name": eval_name,
        "protocol_hash": protocol_hash,
        "train_sample_ids": sorted(train_ids),
        "eval_sample_ids": sorted(eval_ids),
    }
    complete_path = output_dir / "COMPLETE.json"
    if complete_path.is_file():
        payload = json.loads(complete_path.read_text())
        if payload.get("identity") != expected_identity:
            raise RuntimeError(f"Immutable codebook split mismatch: {output_dir}")
        verify_artifacts(output_dir, payload)
        print(f"[SKIP] verified {output_dir}")
        return
    train_indices = chunk_indices(train_rows)
    eval_indices = chunk_indices(eval_rows)
    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=batch_size,
        n_init=10,
        max_iter=300,
        reassignment_ratio=0.01,
    )
    train_labels = model.fit_predict(matrix[train_indices])
    eval_labels = model.predict(matrix[eval_indices])
    np.save(output_dir / "kmeans_centers.npy", model.cluster_centers_)
    fields = [
        "fold", "split", "environment", "benchmark_project_id",
        "source_bioproject_accession", "biosample_accession", "run_accession",
    ] + [f"cluster_{index}" for index in range(k)]
    write_tsv(
        output_dir / "train_biosample_cluster_abundance.tsv",
        abundance_rows(train_labels, train_rows, k, fold, "train"),
        fields,
    )
    write_tsv(
        output_dir / f"{eval_name}_biosample_cluster_abundance.tsv",
        abundance_rows(eval_labels, eval_rows, k, fold, eval_name),
        fields,
    )
    artifacts = {
        name: sha256_file(output_dir / name)
        for name in (
            "kmeans_centers.npy", "train_biosample_cluster_abundance.tsv",
            f"{eval_name}_biosample_cluster_abundance.tsv",
        )
    }
    atomic_json(complete_path, {"identity": expected_identity, "artifacts": artifacts})


def main() -> None:
    args = parse_args()
    if args.outer_fold not in range(1, 7):
        raise RuntimeError("outer-fold must be in 1..6")
    output_dir = Path(args.out_dir)
    packed_dir = Path(args.packed_dir)
    packed_complete_sha256 = sha256_file(packed_dir / "COMPLETE.json")
    implementation_sha256 = sha256_file(Path(__file__))
    common_path = Path(__file__).resolve().parents[1] / "shared" / "method_benchmark_common.py"
    common_implementation_sha256 = sha256_file(common_path)
    protocol_hash = hashlib.sha256(
        (
            f"{packed_complete_sha256}\0{implementation_sha256}\0"
            f"{common_implementation_sha256}"
        ).encode()
    ).hexdigest()
    expected_outer_identity = {
        "schema_version": 1, "outer_fold": args.outer_fold, "k": args.k,
        "seed": args.seed, "sampling_seed": args.sampling_seed,
        "protocol_hash": protocol_hash,
    }
    if (output_dir / "COMPLETE.json").is_file():
        payload = json.loads((output_dir / "COMPLETE.json").read_text())
        if payload["identity"] != expected_outer_identity:
            raise RuntimeError(f"Immutable fully nested codebook mismatch: {output_dir}")
        verify_artifacts(output_dir, payload)
        print(f"[SKIP] completed {output_dir}")
        return
    packed_complete = json.loads((packed_dir / "COMPLETE.json").read_text())
    matrix = np.load(packed_dir / "embeddings.npy", mmap_mode="r")
    sample_rows = read_tsv(packed_dir / "samples.tsv")
    if matrix.shape != (300000, 4096) or matrix.dtype != np.float32 or len(sample_rows) != 150:
        raise RuntimeError(f"Unexpected packed matrix: shape={matrix.shape} samples={len(sample_rows)}")
    if packed_complete.get("normalization") != "per_read_l2" or packed_complete.get("reads_per_sample") != 2000:
        raise RuntimeError("LDA codebooks require fixed 2,000-read per-read-L2 packed assets")
    outer = make_folds(sample_rows)[args.outer_fold - 1]
    outer_train, outer_test = split_rows(sample_rows, outer["heldout"])
    if (len(outer_train), len(outer_test)) != (125, 25):
        raise RuntimeError("Unexpected outer split sizes")
    for inner in inner_folds(outer_train):
        train, evaluation = split_rows(outer_train, inner["heldout"])
        if (len(train), len(evaluation)) != (100, 25):
            raise RuntimeError("Unexpected inner split sizes")
        fit_codebook_split(
            matrix, train, evaluation,
            output_dir / f"inner_fold_{int(inner['fold'])}", args.k,
            stable_seed(args.seed, "inner", args.outer_fold, inner["fold"], args.k),
            args.batch_size, int(inner["fold"]), "eval", protocol_hash,
        )
    fit_codebook_split(
        matrix, outer_train, outer_test, output_dir / "outer_refit",
        args.k, stable_seed(args.seed, "outer_refit", args.outer_fold, args.k),
        args.batch_size, args.outer_fold, "test", protocol_hash,
    )
    manifest = {
        "schema_version": 1,
        "outer_fold": args.outer_fold,
        "k": args.k,
        "seed": args.seed,
        "sampling_seed": args.sampling_seed,
        "embedding_mode": "shift0",
        "layer_label": "L20",
        "fragment_label": "4kb",
        "normalization": "per_read_l2",
        "reads_per_sample": 2000,
        "reads_per_biosample": 2000,
        "inner_codebook_fit_samples": 100,
        "outer_refit_codebook_fit_samples": 125,
        "packed_complete_sha256": packed_complete_sha256,
        "implementation_sha256": implementation_sha256,
        "common_implementation_sha256": common_implementation_sha256,
    }
    write_tsv(output_dir / "cache_manifest.tsv", [manifest], list(manifest))
    provenance = output_dir / "input_and_implementation.sha256"
    provenance.write_text(
        f"{manifest['packed_complete_sha256']}  {(packed_dir / 'COMPLETE.json').resolve()}\n"
        f"{manifest['implementation_sha256']}  {Path(__file__).resolve()}\n"
        f"{manifest['common_implementation_sha256']}  {common_path}\n"
    )
    artifacts = {
        "cache_manifest.tsv": sha256_file(output_dir / "cache_manifest.tsv"),
        "input_and_implementation.sha256": sha256_file(provenance),
        **{
            f"inner_fold_{fold}/COMPLETE.json": sha256_file(
                output_dir / f"inner_fold_{fold}" / "COMPLETE.json"
            )
            for fold in range(1, 6)
        },
        "outer_refit/COMPLETE.json": sha256_file(output_dir / "outer_refit" / "COMPLETE.json"),
    }
    atomic_json(
        output_dir / "COMPLETE.json",
        {"identity": expected_outer_identity, "artifacts": artifacts},
    )
    print(f"[OK] fully nested codebooks: {output_dir}")


if __name__ == "__main__":
    main()
