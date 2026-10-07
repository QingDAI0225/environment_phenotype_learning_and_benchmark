#!/usr/bin/env python3
from __future__ import annotations

import os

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


def plot_seed_curve(rows: list[dict[str, object]], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    x = [int(row["seed_count"]) for row in rows]
    y = [float(row["mean_outer_fold_macro_f1"]) for row in rows]
    plt.figure(figsize=(6.4, 4.4))
    plt.plot(x, y, color="#176B87", marker="o", linewidth=2)
    plt.xticks(x)
    plt.xlabel("Number of final-refit seeds in probability ensemble")
    plt.ylabel("Outer-fold macro-F1")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "seed_count_curve.png", dpi=240)
    plt.savefig(out_dir / "seed_count_curve.pdf")
    plt.close()


def legacy_curves() -> list[dict[str, object]]:
    analyses = Path(os.environ["PROJECT_ROOT"]) / 'embedding_results/method_benchmark_data_20260503/analyses'
    old = read_tsv(analyses / "method_benchmark" / "current_method_saturation_replicate10_se_20260709.tsv")
    anchor = read_tsv(analyses / "anchor_allocation_saturation_20260903" / "saturation_curve.tsv")
    output = []
    mappings = {
        "Taxonomy + XGBoost": "taxonomy_plus_xgb",
        "Taxonomy + elastic net": "taxonomy_plus_elastic_net",
    }
    for row in old:
        for method, prefix in mappings.items():
            output.append({
                "method": method, "depth": int(row["k"]),
                "mean_macro_f1": float(row[f"{prefix}_mean_macro_f1"]),
                "sd_macro_f1": float(row[f"{prefix}_sd_macro_f1"]),
                "se_macro_f1": float(row[f"{prefix}_se_macro_f1"]),
                "n": int(row[f"{prefix}_n"]),
            })
    for row in anchor:
        output.append({
            "method": "Unsupervised anchor allocation", "depth": int(row["chunk_count"]),
            "mean_macro_f1": float(row["mean_macro_f1"]),
            "sd_macro_f1": float(row["sd_macro_f1"]),
            "se_macro_f1": float(row["se_macro_f1"]),
            "n": int(row["n_replicates"]),
        })
    return output


def plot_saturation(rows: list[dict[str, object]], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    styles = {
        "Taxonomy + XGBoost": ("#25855A", "^"),
        "Taxonomy + elastic net": ("#C03D3E", "D"),
        "Unsupervised anchor allocation": ("#E18C2E", "P"),
        "Embedding ABMIL, single-model mean": ("#278EA5", "o"),
        "Embedding ABMIL, 10-seed ensemble": ("#123B5D", "s"),
    }
    plt.figure(figsize=(8.8, 5.5))
    for method in styles:
        selected = sorted((row for row in rows if row["method"] == method), key=lambda row: int(row["depth"]))
        if not selected:
            raise RuntimeError(f"Missing saturation series: {method}")
        color, marker = styles[method]
        errors = [
            float(row["se_macro_f1"]) if int(row["n"]) == 10 else np.nan
            for row in selected
        ]
        plt.errorbar(
            [int(row["depth"]) for row in selected],
            [float(row["mean_macro_f1"]) for row in selected],
            yerr=errors,
            label=method, color=color, marker=marker, linewidth=2, capsize=3,
        )
    depths = sorted({int(row["depth"]) for row in rows})
    plt.xscale("log")
    plt.xticks(depths, [str(depth) for depth in depths], rotation=45, ha="right")
    plt.xlabel("4-kb fragments per sample (log scale)")
    plt.ylabel("Macro-F1")
    plt.grid(axis="y", alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "saturation_curve.png", dpi=240)
    plt.savefig(out_dir / "saturation_curve.pdf")
    plt.close()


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
    combined = legacy_curves() + saturation_rows
    write_tsv(args.out_dir / "seed_count_curve.tsv", seed_rows)
    write_tsv(args.out_dir / "full_depth_single_seed_metrics.tsv", full_single_rows)
    write_tsv(args.out_dir / "new_embedding_attention_saturation.tsv", saturation_rows)
    write_tsv(args.out_dir / "saturation_curve.tsv", combined)
    plot_seed_curve(seed_rows, args.out_dir)
    plot_saturation(combined, args.out_dir)
    output_artifacts = (
        "seed_count_curve.tsv", "full_depth_single_seed_metrics.tsv",
        "new_embedding_attention_saturation.tsv", "saturation_curve.tsv",
        "seed_count_curve.png", "seed_count_curve.pdf",
        "saturation_curve.png", "saturation_curve.pdf",
    )
    completion = {
        "schema_version": 1,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": importlib.metadata.version("scikit-learn"),
            "matplotlib": importlib.metadata.version("matplotlib"),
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
