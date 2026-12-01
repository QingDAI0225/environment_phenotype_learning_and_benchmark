#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "reference_source" / "environment_attention_optuna"))

from io_utils import read_tsv, sha256_file, stable_seed, write_json_immutable, write_tsv_immutable  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-run-root", type=Path, required=True)
    parser.add_argument("--subset-manifest", type=Path, required=True, help="Read IDs for all nine reduced depths")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mean-pooling", action="store_true", help="Fit three mean-pooling controls with the selected fold parameters and seeds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_root = args.embedding_run_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    subset = args.subset_manifest.resolve()
    subset_hash = sha256_file(subset)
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
        if args.mean_pooling:
            tasks = []
            for row in original:
                candidate = json.loads(row["candidate_json"])
                candidate["pooling_type"] = "mean"
                tasks.append({**row, "candidate_json": json.dumps(candidate, sort_keys=True, separators=(",", ":")),
                              "output_dir": str(out_dir / "refits" / f"outer_fold_{outer_fold:02d}" / f"seed_{row['seed_index']}")})
            manifest = out_dir / "manifests" / f"outer_fold_{outer_fold:02d}.tsv"
            checkpoints = {"checkpoint_manifest": str(manifest), "seed_indices": "1;2;3"}
        else:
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
            checkpoints = {"extension_manifest": str(manifest)}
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
            **checkpoints,
            "frozen_subset_manifests": str(subset),
            "frozen_subset_manifest_sha256s": subset_hash,
            "output_dir": str((out_dir / "saturation_units" / f"outer_fold_{outer_fold:02d}").resolve()),
        })
        source_runs.append(str(fold_dir.resolve()))
    write_tsv_immutable(out_dir / "refit_tasks.tsv", refit_tasks)
    write_tsv_immutable(out_dir / "saturation_tasks.tsv", saturation_tasks)
    write_json_immutable(out_dir / "plan.json", {
        "schema_version": 1,
        "seed_indices": list(range(1, 4 if args.mean_pooling else 11)),
        "model_seed_rule": ("Use the three final-refit seeds of each fold" if args.mean_pooling else
                            "stable_seed(primary_seed, 'model_seed', seed_index)"),
        "subset_rule": "Use the same read IDs for all methods at each test depth",
        "frozen_subset_manifests": [str(subset)],
        "frozen_subset_manifest_sha256s": [subset_hash],
        "depths": [5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000],
        "reduced_depth_replicates": 10,
        "source_runs": source_runs,
    })
    print(out_dir / "saturation_tasks.tsv")


if __name__ == "__main__":
    main()
