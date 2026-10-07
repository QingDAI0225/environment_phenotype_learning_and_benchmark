#!/usr/bin/env python3
"""Score ten-seed matched-depth ensembles after the seed extension completes."""
from __future__ import annotations

import os

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t
from sklearn.metrics import f1_score

PROJECT = Path(os.environ["PROJECT_ROOT"])
ANALYSES = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
ROOT = ANALYSES / "abmil_reconstructed_index_parity_v1"
ORIGINAL = ROOT / "matched_10_train"
EXTENSION = ROOT / "matched_10seed_extension"
OUT = ROOT / "matched_10seed_aggregate"
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path):
    with path.open(newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def write(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(values)


def main():
    scores = []
    source_hashes = {}
    reference = None
    for depth in DEPTHS:
        for train_rep in range(1, 11):
            by_test = defaultdict(lambda: defaultdict(dict))
            for fold in range(1, 7):
                unit = Path(f"depth_{depth:04d}/train_rep_{train_rep:02d}/outer_fold_{fold:02d}")
                original = ORIGINAL / unit
                extension = EXTENSION / unit
                old_done = json.loads((original / "COMPLETE.json").read_text())
                if sha(original / "run_manifest.json") != old_done["run_manifest_sha256"]:
                    raise ValueError(f"Original unit changed: {unit}")
                for seed in range(1, 11):
                    if seed <= 3:
                        path = original / f"seed_{seed}_predictions.tsv"
                        marker = original / f"seed_{seed}_COMPLETE.json"
                        expected = json.loads(marker.read_text())["predictions_sha256"]
                    else:
                        path = extension / f"seed_{seed}/predictions.tsv"
                        marker = extension / f"seed_{seed}/COMPLETE.json"
                        done = json.loads(marker.read_text())
                        if done["run_manifest_sha256"] != sha(extension / "run_manifest.json"):
                            raise ValueError(f"Extension run identity changed: {unit}, seed {seed}")
                        expected = done["predictions_sha256"]
                    observed = sha(path)
                    if observed != expected:
                        raise ValueError(f"Prediction hash changed: {path}")
                    source_hashes[str(path)] = observed
                    count = 0
                    for row in rows(path):
                        count += 1
                        rep = int(row["replicate"])
                        sample = row["sample_id"]
                        if (int(row["outer_fold"]) != fold or int(row["depth"]) != depth or
                                int(row["seed_index"]) != seed or not 1 <= rep <= 10):
                            raise ValueError(f"Prediction identity changed: {path}")
                        probability = np.array([float(row[f"prob_{label}"]) for label in CLASSES])
                        if not np.isfinite(probability).all() or not np.isclose(probability.sum(), 1, atol=1e-4):
                            raise ValueError(f"Invalid probability: {path}")
                        key = (sample, row["true_label"], fold)
                        if seed in by_test[rep][key]:
                            raise ValueError(f"Duplicate seed prediction: {path}")
                        by_test[rep][key][seed] = probability
                    if count != 250:
                        raise ValueError(f"Expected 250 rows: {path}")
            for rep in range(1, 11):
                panel = by_test[rep]
                if len(panel) != 150 or any(set(seeds) != set(range(1, 11)) for seeds in panel.values()):
                    raise ValueError(f"Incomplete ten-seed panel: {depth}/{train_rep}/{rep}")
                identity = {(s, label, fold) for s, label, fold in panel}
                if reference is None:
                    reference = identity
                elif identity != reference:
                    raise ValueError(f"Changed OOF samples or folds: {depth}/{train_rep}/{rep}")
                ordered = sorted(panel)
                y = np.array([CLASSES.index(label) for _, label, _ in ordered])
                probabilities = np.stack([np.mean([panel[key][seed] for seed in range(1, 11)], axis=0)
                                          for key in ordered])
                value = float(f1_score(y, probabilities.argmax(axis=1), labels=range(5),
                                       average="macro", zero_division=0))
                scores.append(dict(method="evo2_abmil_10seed", depth=depth,
                                   train_replicate=train_rep, test_replicate=rep,
                                   macro_f1=value, n_samples=150))
    ten = sorted((ANALYSES / "environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/saturation_units").glob(
        "outer_fold_*/predictions.tsv"))
    if len(ten) != 6:
        raise ValueError("Missing full-depth ten-seed predictions")
    from sys import path as syspath
    syspath.insert(0, str(PROJECT / "git_export/metagenomic_environment_benchmark_release/manuscript_evaluation"))
    from build_manuscript_results import load_ten_seed
    full = load_ten_seed(ten)
    if len(full) != 150:
        raise ValueError("Incomplete full-depth OOF panel")
    for file in ten:
        source_hashes[str(file)] = sha(file)
    y = np.array([CLASSES.index(full[s][1]) for s in sorted(full)])
    p = np.stack([full[s][2] for s in sorted(full)])
    endpoint = float(f1_score(y, p.argmax(axis=1), labels=range(5), average="macro", zero_division=0))
    if abs(endpoint - 0.9669398398211957) > 1e-10:
        raise ValueError("Full-depth ten-seed endpoint changed")
    scores.append(dict(method="evo2_abmil_10seed", depth=2000, train_replicate=1,
                       test_replicate=1, macro_f1=endpoint, n_samples=150))
    summary = []
    for depth in (*DEPTHS, 2000):
        cells = [row for row in scores if row["depth"] == depth]
        if depth == 2000:
            summary.append(dict(method="evo2_abmil_10seed", depth=depth,
                                mean_macro_f1=endpoint, model_mean_sd=None,
                                ci95_low=None, ci95_high=None,
                                model_mean_t_ci95_low=None, model_mean_t_ci95_high=None,
                                n_train_models=1, n_test_subsets_per_model=1,
                                bootstrap_draws=0))
            continue
        grid = np.full((10, 10), np.nan)
        for row in cells:
            grid[row["train_replicate"] - 1, row["test_replicate"] - 1] = row["macro_f1"]
        if len(cells) != 100 or not np.isfinite(grid).all():
            raise ValueError(f"Incomplete score grid: {depth}")
        means = grid.mean(axis=1)
        mean = float(means.mean())
        sd = float(means.std(ddof=1))
        half = float(t.ppf(.975, 9) * sd / math.sqrt(10))
        seed = int.from_bytes(hashlib.sha256(f"evo2_abmil_10seed:{depth}:two_way_bootstrap".encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        train_draw = rng.integers(0, 10, size=(20000, 10))
        test_draw = rng.integers(0, 10, size=(20000, 10))
        bootstrap = grid[train_draw[:, :, None], test_draw[:, None, :]].mean(axis=(1, 2))
        low, high = (float(v) for v in np.quantile(bootstrap, [.025, .975]))
        summary.append(dict(method="evo2_abmil_10seed", depth=depth,
                            mean_macro_f1=mean, model_mean_sd=sd,
                            ci95_low=low, ci95_high=high,
                            model_mean_t_ci95_low=mean - half, model_mean_t_ci95_high=mean + half,
                            n_train_models=10, n_test_subsets_per_model=10,
                            bootstrap_draws=20000))
    write(OUT / "all_scores.tsv", scores)
    write(OUT / "summary.tsv", summary)
    complete = dict(method="evo2_abmil_10seed", protocol="Ten seed ensemble, 10 trained models x 10 test subsets below 2000",
                    source_prediction_sha256=source_hashes,
                    scores_sha256=sha(OUT / "all_scores.tsv"),
                    summary_sha256=sha(OUT / "summary.tsv"),
                    script_sha256=sha(Path(__file__)))
    (OUT / "COMPLETE.json").write_text(json.dumps(complete, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"depths": len(summary), "score_cells": len(scores), "endpoint": endpoint}))


if __name__ == "__main__":
    main()
