#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np

from common import ENVIRONMENTS, ENV_TO_INDEX, prediction_rows, read_tsv, score, write_json, write_tsv


MEMBER_PATTERN = re.compile(r"^member_fold(?P<fold>[0-9]{2})_seed(?P<seed>[0-9]{2})$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--panel-metadata", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--glob", default="members/member_*/predictions.tsv")
    parser.add_argument("--expected-configs", type=int, default=6)
    parser.add_argument("--seeds-per-config", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def metric_summary(prefix: str, values: list[float]) -> dict[str, float]:
    observed = np.asarray(values, dtype=np.float64)
    sd = float(observed.std(ddof=1)) if len(observed) > 1 else 0.0
    return {
        f"{prefix}_mean": float(observed.mean()),
        f"{prefix}_sd": sd,
        f"{prefix}_se": sd / math.sqrt(len(observed)),
        f"{prefix}_min": float(observed.min()),
        f"{prefix}_max": float(observed.max()),
    }


def main() -> None:
    args = parse_args()
    panel = [
        {
            **row,
            "source_bioproject_accession": row.get(
                "source_bioproject_accession", row.get("bioproject_accession", "")
            ),
        }
        for row in read_tsv(args.panel_metadata)
    ]
    panel.sort(key=lambda row: (row["environment"], row["benchmark_project_id"], row["biosample_accession"]))
    expected_ids = [row["biosample_accession"] for row in panel]
    labels = np.asarray([ENV_TO_INDEX[row["environment"]] for row in panel])

    paths = sorted(args.prediction_root.glob(args.glob))
    expected_members = args.expected_configs * args.seeds_per_config
    if len(paths) != expected_members:
        raise RuntimeError(f"Expected {expected_members} members, observed {len(paths)} under {args.prediction_root}")

    grouped: dict[int, list[tuple[int, Path, np.ndarray]]] = {}
    member_rows = []
    for path in paths:
        match = MEMBER_PATTERN.match(path.parent.name)
        if match is None:
            raise RuntimeError(f"Member directory does not encode fold and seed: {path.parent.name}")
        fold = int(match.group("fold"))
        seed_index = int(match.group("seed"))
        rows = read_tsv(path)
        required = {"biosample_accession", *(f"prob_{label}" for label in ENVIRONMENTS)}
        missing = required - set(rows[0]) if rows else required
        if missing:
            raise RuntimeError(f"Missing required prediction columns in {path}: {sorted(missing)}")
        by_id = {row["biosample_accession"]: row for row in rows}
        if sorted(by_id) != sorted(expected_ids) or len(rows) != len(expected_ids):
            raise RuntimeError(f"Panel mismatch in {path}")
        probabilities = np.asarray([
            [float(by_id[sample][f"prob_{label}"]) for label in ENVIRONMENTS]
            for sample in expected_ids
        ])
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        grouped.setdefault(fold, []).append((seed_index, path, probabilities))
        member_rows.append({
            "source_outer_fold": fold,
            "seed_index": seed_index,
            "member": path.parent.name,
            **score(labels, probabilities),
        })

    if sorted(grouped) != list(range(1, args.expected_configs + 1)):
        raise RuntimeError(f"Expected configuration folds 1..{args.expected_configs}, observed {sorted(grouped)}")

    config_probabilities = []
    config_metric_rows = []
    config_prediction_rows = []
    for fold in sorted(grouped):
        members = sorted(grouped[fold])
        if [seed for seed, _, _ in members] != list(range(1, args.seeds_per_config + 1)):
            raise RuntimeError(f"Fold {fold} does not contain exactly seeds 1..{args.seeds_per_config}")
        stack = np.stack([probabilities for _, _, probabilities in members])
        config_mean = stack.mean(axis=0)
        config_probabilities.append(config_mean)
        seed_scores = [score(labels, probabilities) for _, _, probabilities in members]
        config_metric_rows.append({
            "source_outer_fold": fold,
            "n_seeds": len(members),
            **score(labels, config_mean),
            "seed_macro_f1_sd": float(np.std([row["macro_f1"] for row in seed_scores], ddof=1)),
            "seed_accuracy_sd": float(np.std([row["accuracy"] for row in seed_scores], ddof=1)),
            "seed_probability_rmsd": float(np.sqrt(np.mean(np.square(stack - config_mean[None, :, :])))),
        })
        for row in prediction_rows(panel, config_mean):
            config_prediction_rows.append({"source_outer_fold": fold, **row})

    ensemble = np.mean(config_probabilities, axis=0)
    result = {
        "method": args.method,
        "estimator": f"mean_of_six_fullcore_configurations_each_averaged_over_{args.seeds_per_config}_seeds",
        "n_core_training_samples_per_member": 150,
        "n_panel_samples": len(panel),
        "n_configurations": args.expected_configs,
        "seeds_per_configuration": args.seeds_per_config,
        "n_members": expected_members,
        **score(labels, ensemble),
        **metric_summary("configuration_macro_f1", [row["macro_f1"] for row in config_metric_rows]),
        **metric_summary("configuration_accuracy", [row["accuracy"] for row in config_metric_rows]),
        "mean_within_configuration_seed_macro_f1_sd": float(np.mean([
            row["seed_macro_f1_sd"] for row in config_metric_rows
        ])),
        "mean_within_configuration_seed_probability_rmsd": float(np.mean([
            row["seed_probability_rmsd"] for row in config_metric_rows
        ])),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out_dir / "member_metrics.tsv", member_rows)
    write_tsv(args.out_dir / "configuration_metrics.tsv", config_metric_rows)
    write_tsv(args.out_dir / "configuration_predictions.tsv", config_prediction_rows)
    write_tsv(args.out_dir / "predictions.tsv", prediction_rows(panel, ensemble))
    write_json(args.out_dir / "metrics.json", result)


if __name__ == "__main__":
    main()
