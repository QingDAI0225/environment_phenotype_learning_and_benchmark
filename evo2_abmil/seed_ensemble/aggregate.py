#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "reference_source" / "taxonomy_attention_mil"))

from run_nested_cv import ENVIRONMENTS, ENV_TO_INDEX  # noqa: E402


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def summarize(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    sd = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return float(array.mean()), sd, sd / math.sqrt(len(array)) if len(array) > 1 else 0.0


def macro_f1(labels: np.ndarray, probabilities: np.ndarray) -> float:
    predictions = probabilities.argmax(axis=1)
    class_scores = []
    for class_index in range(len(ENVIRONMENTS)):
        true_positive = int(np.sum((labels == class_index) & (predictions == class_index)))
        false_positive = int(np.sum((labels != class_index) & (predictions == class_index)))
        false_negative = int(np.sum((labels == class_index) & (predictions != class_index)))
        denominator = 2 * true_positive + false_positive + false_negative
        class_scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(class_scores))


def score(rows: list[dict[str, str]], seeds: tuple[int, ...]) -> float:
    selected_rows = [row for row in rows if int(row["seed_index"]) in seeds]
    by_sample: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in selected_rows:
        by_sample[row["sample_id"]].append(row)
    expected_samples = len(selected_rows) // len(seeds)
    if expected_samples not in {25, 150} or len(by_sample) != expected_samples or any(
        len(group) != len(seeds) for group in by_sample.values()
    ):
        raise RuntimeError(f"Prediction alignment failure for seeds={seeds}")
    labels = []
    probabilities = []
    for sample_id in sorted(by_sample):
        group = by_sample[sample_id]
        if len({row["true_label"] for row in group}) != 1:
            raise RuntimeError(f"Label mismatch for {sample_id}")
        labels.append(ENV_TO_INDEX[group[0]["true_label"]])
        probabilities.append(np.mean([
            [float(row[f"prob_{environment}"]) for environment in ENVIRONMENTS]
            for row in group
        ], axis=0))
    return macro_f1(np.asarray(labels), np.asarray(probabilities))


def mean_fold_score(rows: list[dict[str, str]], seeds: tuple[int, ...]) -> float:
    fold_scores = []
    for outer_fold in range(1, 7):
        fold_rows = [row for row in rows if int(row["outer_fold"]) == outer_fold]
        fold_scores.append(score(fold_rows, seeds))
    return float(np.mean(fold_scores))


def load_predictions(out_dir: Path) -> list[dict[str, str]]:
    rows = []
    for fold in range(1, 7):
        unit = out_dir / "saturation_units" / f"outer_fold_{fold:02d}"
        complete = json.loads((unit / "COMPLETE.json").read_text())
        path = unit / "predictions.tsv"
        import hashlib
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != complete["predictions_sha256"]:
            raise RuntimeError(f"Prediction identity mismatch: {path}")
        rows.extend(read_tsv(path))
    return rows


def seed_count_curve(full_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    output = []
    all_seeds = tuple(range(1, 11))
    for count in range(1, 11):
        combinations = list(itertools.combinations(all_seeds, count))
        fold_mean_values = [mean_fold_score(full_rows, combo) for combo in combinations]
        pooled_values = [score(full_rows, combo) for combo in combinations]
        mean, sd, se = summarize(fold_mean_values)
        pooled_mean, pooled_sd, pooled_se = summarize(pooled_values)
        output.append({
            "seed_count": count,
            "mean_outer_fold_macro_f1": mean,
            "sd_outer_fold_macro_f1_across_seed_subsets": sd,
            "se_outer_fold_macro_f1_across_seed_subsets": se,
            "mean_pooled_macro_f1": pooled_mean,
            "sd_pooled_macro_f1_across_seed_subsets": pooled_sd,
            "se_pooled_macro_f1_across_seed_subsets": pooled_se,
            "n_seed_subsets": len(combinations),
        })
    return output


def saturation_curve(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    output = []
    conditions = sorted({(int(row["depth"]), int(row["replicate"])) for row in rows})
    by_condition = {
        condition: [row for row in rows if (int(row["depth"]), int(row["replicate"])) == condition]
        for condition in conditions
    }
    for depth in sorted({condition[0] for condition in conditions}):
        single = []
        ensemble = []
        for condition, condition_rows in by_condition.items():
            if condition[0] != depth:
                continue
            # One observation per frozen read subset for every method. Averaging
            # the ten single-model scores within a subset keeps the plotted SE
            # restricted to test-read subsampling variability.
            single.append(float(np.mean([
                score(condition_rows, (seed,)) for seed in range(1, 11)
            ])))
            ensemble.append(score(condition_rows, tuple(range(1, 11))))
        for method, values in (("Embedding ABMIL, single-model mean", single), ("Embedding ABMIL, 10-seed ensemble", ensemble)):
            mean, sd, se = summarize(values)
            output.append({
                "method": method, "depth": depth, "mean_macro_f1": mean,
                "sd_macro_f1": sd, "se_macro_f1": se, "n": len(values),
            })
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = load_predictions(args.out_dir)
    full = [row for row in rows if int(row["depth"]) == 2000]
    seed_rows = seed_count_curve(full)
    full_single_rows = [{
        "seed_index": seed,
        "macro_f1": score(full, (seed,)),
    } for seed in range(1, 11)]
    saturation_rows = saturation_curve(rows)
    write_tsv(args.out_dir / "seed_count_curve.tsv", seed_rows)
    write_tsv(args.out_dir / "full_depth_single_seed_metrics.tsv", full_single_rows)
    write_tsv(args.out_dir / "saturation_curve.tsv", saturation_rows)
    output_artifacts = ("seed_count_curve.tsv", "full_depth_single_seed_metrics.tsv", "saturation_curve.tsv")
    completion = {
        "schema_version": 1,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": importlib.metadata.version("scikit-learn"),
        },
        "implementation": {
            "aggregate.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "saturation_unit_complete_sha256": {
            f"outer_fold_{fold:02d}": hashlib.sha256(
                (args.out_dir / "saturation_units" / f"outer_fold_{fold:02d}" / "COMPLETE.json").read_bytes()
            ).hexdigest()
            for fold in range(1, 7)
        },
        "artifacts": {
            name: hashlib.sha256((args.out_dir / name).read_bytes()).hexdigest()
            for name in output_artifacts
        },
    }
    complete_path = args.out_dir / "AGGREGATE_COMPLETE.json"
    encoded = json.dumps(completion, indent=2, sort_keys=True) + "\n"
    if complete_path.exists() and complete_path.read_text() != encoded:
        raise RuntimeError(f"Aggregate completion identity mismatch: {complete_path}")
    complete_path.write_text(encoded)
    print(args.out_dir / "seed_count_curve.tsv")
    print(args.out_dir / "saturation_curve.tsv")


if __name__ == "__main__":
    main()
