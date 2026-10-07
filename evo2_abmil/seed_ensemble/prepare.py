#!/usr/bin/env python3
from __future__ import annotations

import os

import argparse
import json
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "reference_source" / "environment_attention_optuna"))

from io_utils import read_tsv, sha256_file, stable_seed, write_json_immutable, write_tsv_immutable  # noqa: E402


ANALYSES = Path(os.environ["PROJECT_ROOT"]) / 'embedding_results/method_benchmark_data_20260503/analyses'
FROZEN_SUBSET_MANIFESTS = (
    ANALYSES / "legacy_completed_20260701/kraken2_frag4000_shift0_saturation_fixedmodel_ext5_10_20_50_20260520/sampled_read_id_manifest.tsv",
    ANALYSES / "legacy_completed_20260701/kraken2_frag4000_shift0_saturation_fixedmodel_ext100_300_20260519/sampled_read_id_manifest.tsv",
    ANALYSES / "legacy_completed_20260701/kraken2_frag4000_shift0_saturation_robust_20260518/sampled_read_id_manifest.tsv",
    ANALYSES / "current_method_saturation_replicate10_20260708/sampled_read_id_manifest.tsv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_root = args.embedding_run_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(not path.is_file() for path in FROZEN_SUBSET_MANIFESTS):
        raise RuntimeError("One or more frozen taxonomy saturation subset manifests are missing")
    frozen_manifests = ";".join(str(path.resolve()) for path in FROZEN_SUBSET_MANIFESTS)
    frozen_hashes = ";".join(sha256_file(path) for path in FROZEN_SUBSET_MANIFESTS)
    saturation_tasks = []
    refit_tasks = []
    source_runs = []
    for outer_fold in range(1, 7):
        fold_dir = run_root / f"outer_fold_{outer_fold:02d}"
        run = json.loads((fold_dir / "run_manifest.json").read_text())
        if run["modality"] != "embedding" or int(run["outer_fold"]) != outer_fold:
            raise RuntimeError(f"Unexpected source run: {fold_dir}")
        original = read_tsv(fold_dir / "final_refit_manifest.tsv")
        if [int(row["seed_index"]) for row in original] != [1, 2, 3]:
            raise RuntimeError(f"Expected completed seeds 1-3 in {fold_dir}")
        template = original[0]
        tasks = []
        for task_id, seed_index in enumerate(range(4, 11), start=1):
            tasks.append({
                "task_id": task_id,
                "stage": "final",
                "trial_number": template["trial_number"],
                "seed_index": seed_index,
                "seed": stable_seed(int(run["primary_seed"]), "model_seed", seed_index),
                "selected_refit_epoch": template["selected_refit_epoch"],
                "candidate_json": template["candidate_json"],
                "output_dir": str(
                    (out_dir / "additional_refits" / f"outer_fold_{outer_fold:02d}" / f"seed_{seed_index}").resolve()
                ),
            })
        manifest = out_dir / "manifests" / f"outer_fold_{outer_fold:02d}_seeds4_10.tsv"
        write_tsv_immutable(manifest, tasks)
        for task in tasks:
            refit_tasks.append({
                "task_id": len(refit_tasks) + 1,
                "outer_fold": outer_fold,
                "source_run_dir": str(fold_dir.resolve()),
                "fold_task_manifest": str(manifest.resolve()),
                "fold_task_id": task["task_id"],
                "seed_index": task["seed_index"],
            })
        saturation_tasks.append({
            "task_id": outer_fold,
            "outer_fold": outer_fold,
            "source_run_dir": str(fold_dir.resolve()),
            "extension_manifest": str(manifest.resolve()),
            "frozen_subset_manifests": frozen_manifests,
            "frozen_subset_manifest_sha256s": frozen_hashes,
            "output_dir": str((out_dir / "saturation_units" / f"outer_fold_{outer_fold:02d}").resolve()),
        })
        source_runs.append(str(fold_dir.resolve()))
    write_tsv_immutable(out_dir / "refit_tasks.tsv", refit_tasks)
    write_tsv_immutable(out_dir / "saturation_tasks.tsv", saturation_tasks)
    write_json_immutable(out_dir / "plan.json", {
        "schema_version": 1,
        "seed_indices": list(range(1, 11)),
        "model_seed_rule": "stable_seed(primary_seed, 'model_seed', seed_index)",
        "subset_rule": "reuse frozen taxonomy saturation read-ID subsets; no runtime RNG",
        "frozen_subset_manifests": [str(path.resolve()) for path in FROZEN_SUBSET_MANIFESTS],
        "frozen_subset_manifest_sha256s": [sha256_file(path) for path in FROZEN_SUBSET_MANIFESTS],
        "depths": [5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000],
        "reduced_depth_replicates": 10,
        "source_runs": source_runs,
    })
    print(out_dir / "saturation_tasks.tsv")


if __name__ == "__main__":
    main()
