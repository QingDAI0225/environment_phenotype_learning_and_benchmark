#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "reference_source" / "environment_attention_optuna"), str(ROOT / "reference_source" / "attention_mil"), str(ROOT / "reference_source" / "shared")]

from io_utils import read_tsv, sha256_file, write_json_immutable, write_tsv_immutable  # noqa: E402
from method_benchmark_common import load_core_rows, load_matrix_and_metadata  # noqa: E402
from run_nested_racing_trial import make_model  # noqa: E402
from run_read_level_inference import ENV_ORDER, apply_read_space, evaluate_bags  # noqa: E402


DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


def one_task(path: Path, task_id: int) -> dict[str, str]:
    rows = [row for row in read_tsv(path) if int(row["task_id"]) == task_id]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one task {task_id}, observed {len(rows)}")
    return rows[0]


def checkpoint_paths(task: dict[str, str]) -> list[Path]:
    if task.get("checkpoint_manifest"):
        seed_indices = tuple(int(value) for value in task["seed_indices"].split(";"))
        manifest_rows = {
            int(row["seed_index"]): row
            for row in read_tsv(Path(task["checkpoint_manifest"]))
        }
        if set(manifest_rows) != set(seed_indices):
            raise RuntimeError("Checkpoint manifest seed panel mismatch")
        paths = [Path(manifest_rows[seed]["output_dir"]) / "model.pt" for seed in seed_indices]
    else:
        seed_indices = tuple(range(1, 11))
        source = Path(task["source_run_dir"])
        paths = [source / "final_refit" / f"seed_{seed}" / "model.pt" for seed in range(1, 4)]
        extension = {
            int(row["seed_index"]): Path(row["output_dir"])
            for row in read_tsv(Path(task["extension_manifest"]))
        }
        paths.extend(extension[seed] / "model.pt" for seed in range(4, 11))
    for path in paths:
        complete = path.parent / "COMPLETE.json"
        if not path.is_file() or not complete.is_file():
            raise RuntimeError(f"Incomplete checkpoint: {path}")
        payload = json.loads(complete.read_text())
        if payload["artifacts"].get("model.pt") != sha256_file(path):
            raise RuntimeError(f"Checkpoint identity mismatch: {path}")
    return paths


def transform_fingerprint(meta: dict[str, object]) -> str:
    digest = hashlib.sha256()
    digest.update(str(bool(meta.get("standardize_input"))).encode())
    digest.update(str(int(meta["effective_dim"])).encode())
    for obj_name, fields in (("scaler", ("mean_", "scale_")), ("pca", ("mean_", "components_"))):
        obj = meta.get(obj_name)
        digest.update(obj_name.encode())
        digest.update(str(obj is not None).encode())
        if obj is not None:
            for field in fields:
                value = np.asarray(getattr(obj, field))
                digest.update(str(value.dtype).encode())
                digest.update(str(value.shape).encode())
                digest.update(value.tobytes())
    return digest.hexdigest()


def asset_identities(path: Path, allowed_samples: set[str]) -> dict[str, dict[str, object]]:
    output = {}
    for row in read_tsv(path):
        if row["biosample_accession"] in allowed_samples:
            output[str(Path(row["embedding_path"]).resolve())] = {
                "size": int(row["size"]), "sha256": row["sha256"]
            }
    return output


def frozen_subsets(paths: list[Path], allowed_samples: set[str]) -> dict[tuple[int, int, str], set[str]]:
    output: dict[tuple[int, int, str], set[str]] = {}
    for path in paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                sample = row["biosample_accession"]
                if sample not in allowed_samples:
                    continue
                key = (int(row["chunk_count"]), int(row["replicate_id"]), sample)
                output.setdefault(key, set()).add(row["read_id"])
    for depth in DEPTHS[:-1]:
        for replicate in range(1, 11):
            for sample in allowed_samples:
                observed = len(output.get((depth, replicate, sample), set()))
                if observed != depth:
                    raise RuntimeError(
                        f"Frozen subset size mismatch: depth={depth} replicate={replicate} "
                        f"sample={sample} observed={observed}"
                    )
    return output


def main() -> None:
    args = parse_args()
    task = one_task(args.task_manifest.resolve(), args.task_id)
    output_dir = Path(task["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    complete_path = output_dir / "COMPLETE.json"
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text())
        if complete["task_manifest_sha256"] != sha256_file(args.task_manifest):
            raise RuntimeError("Completed saturation task manifest mismatch")
        if complete["predictions_sha256"] != sha256_file(output_dir / "predictions.tsv"):
            raise RuntimeError("Completed saturation predictions mismatch")
        print(f"[SKIP] {output_dir}")
        return

    source_dir = Path(task["source_run_dir"])
    run = json.loads((source_dir / "run_manifest.json").read_text())
    split_rows = read_tsv(Path(run["split_manifest"]))
    test_ids = {
        row["biosample_accession"]
        for row in split_rows
        if int(row["outer_fold"]) == int(task["outer_fold"])
        and int(row["inner_fold_within_outer"]) == 0
        and row["split_role"] == "outer_test"
    }
    if len(test_ids) != 25:
        raise RuntimeError(f"Expected 25 outer-test samples, observed {len(test_ids)}")
    core_rows = [
        row for row in load_core_rows(Path(run["embedding"]["run_index"]))
        if row["biosample_accession"] in test_ids
    ]
    identities = asset_identities(Path(run["embedding"]["asset_manifest"]), test_ids)
    matrix, meta_rows, sample_rows = load_matrix_and_metadata(
        core_rows,
        path_column="embedding_path_l20_frag4000",
        layer_label="L20",
        reads_per_biosample=2000,
        seed=int(run["primary_seed"]),
        embedding_mode="shift0",
        embedding_asset_identities=identities,
    )
    if len(sample_rows) != 25 or matrix.shape[0] != 25 * 2000:
        raise RuntimeError(f"Unexpected outer-test matrix shape: {matrix.shape}")

    checkpoints = [torch.load(path, map_location="cpu", weights_only=False) for path in checkpoint_paths(task)]
    fingerprints = [transform_fingerprint(checkpoint["transform_meta"]) for checkpoint in checkpoints]
    if len(set(fingerprints)) != 1:
        raise RuntimeError("Scaler/PCA differs across final-refit seeds within an outer fold")
    transformed = apply_read_space(matrix, checkpoints[0]["transform_meta"])
    by_sample: dict[str, list[int]] = {}
    sample_meta: dict[str, dict[str, str]] = {}
    for index, row in enumerate(meta_rows):
        by_sample.setdefault(row["biosample_accession"], []).append(index)
        sample_meta.setdefault(row["biosample_accession"], row)
    sample_ids = sorted(by_sample)
    label_to_index = {label: index for index, label in enumerate(ENV_ORDER)}
    labels = np.asarray([label_to_index[sample_meta[sample]["environment"]] for sample in sample_ids])
    subset_paths = [Path(path) for path in task["frozen_subset_manifests"].split(";")]
    expected_subset_hashes = task["frozen_subset_manifest_sha256s"].split(";")
    observed_subset_hashes = [sha256_file(path) for path in subset_paths]
    if observed_subset_hashes != expected_subset_hashes:
        raise RuntimeError("Frozen saturation subset manifest identity mismatch")
    subsets = frozen_subsets(subset_paths, test_ids)

    device = torch.device(args.device)
    prediction_rows = []
    for seed_index, checkpoint in enumerate(checkpoints, start=1):
        model_args = argparse.Namespace(**checkpoint["args"])
        model = make_model(model_args, int(checkpoint["transform_meta"]["effective_dim"]))
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        for depth in DEPTHS:
            replicates = (1,) if depth == 2000 else range(1, 11)
            for replicate in replicates:
                bags = []
                for sample in sample_ids:
                    if depth == 2000:
                        global_indices = np.asarray(by_sample[sample], dtype=np.int64)
                    else:
                        keep = subsets[(depth, replicate, sample)]
                        global_indices = np.asarray([
                            index for index in by_sample[sample] if meta_rows[index]["read_id"] in keep
                        ], dtype=np.int64)
                        if len(global_indices) != depth:
                            raise RuntimeError(
                                f"Embedding/subset read-ID mismatch: depth={depth} replicate={replicate} "
                                f"sample={sample} observed={len(global_indices)}"
                            )
                    bags.append(torch.from_numpy(transformed[global_indices]))
                result = evaluate_bags(model, bags, None, labels, 8, device)
                for sample_index, sample in enumerate(sample_ids):
                    probability = result["probs"][sample_index]
                    prediction_rows.append({
                        "outer_fold": int(task["outer_fold"]),
                        "seed_index": seed_index,
                        "depth": depth,
                        "replicate": replicate,
                        "sample_id": sample,
                        "true_label": sample_meta[sample]["environment"],
                        **{f"prob_{label}": float(probability[index]) for index, label in enumerate(ENV_ORDER)},
                    })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_tsv_immutable(output_dir / "predictions.tsv", prediction_rows)
    write_json_immutable(complete_path, {
        "schema_version": 1,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": importlib.metadata.version("scikit-learn"),
            "torch": torch.__version__,
        },
        "implementation": {
            path.name: sha256_file(path)
            for path in (
                Path(__file__).resolve(),
                ROOT / "reference_source" / "attention_mil" / "flexible_encoder_model.py",
                ROOT / "reference_source" / "attention_mil" / "run_nested_racing_trial.py",
                ROOT / "reference_source" / "attention_mil" / "run_read_level_inference.py",
                ROOT / "reference_source" / "shared" / "method_benchmark_common.py",
            )
        },
        "task_manifest_sha256": sha256_file(args.task_manifest),
        "checkpoint_manifest_sha256": (
            sha256_file(Path(task["checkpoint_manifest"]))
            if task.get("checkpoint_manifest") else None
        ),
        "source_run_manifest_sha256": sha256_file(source_dir / "run_manifest.json"),
        "frozen_subset_manifest_sha256s": observed_subset_hashes,
        "transform_fingerprint": fingerprints[0],
        "predictions_sha256": sha256_file(output_dir / "predictions.tsv"),
    })
    print(output_dir / "predictions.tsv")


if __name__ == "__main__":
    main()
