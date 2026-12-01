#!/usr/bin/env python3
"""Reproduce PacBio saturation tables from saved predictions."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "pacbio_validation/external_test"
METRICS = ("accuracy", "balanced_accuracy", "macro_f1_all5", "macro_f1_observed")
PANELS = ("all", "canonical", "challenging")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Reuse the established scoring function.
sys.path.insert(0, str(BASE / "test_time_saturation"))
# Canonical panels omit Freshwater; predictions may still include that class.
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true", category=UserWarning)
SCORING = load_module("pacbio_fixed_scoring", BASE / "test_time_saturation/aggregate.py")


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aggregate(config, name, groups, prediction_path=None):
    settings = config["analyses"][name]
    cache = ROOT / settings["cache"]
    prediction_path = prediction_path or cache / "predictions.tsv.gz"
    before = sha(prediction_path)
    matched = name == "matched_depth"
    repeat_keys = ("training_replicate", "test_replicate") if matched else ("replicate", "model_replication")
    condition_keys = ("method", "depth", *repeat_keys)
    metrics, seen_conditions = [], set()
    sample_ids = list(groups)
    positions = {sample: i for i, sample in enumerate(sample_ids)}
    bootstrap_predictions = {}
    labels = {label: i for i, label in enumerate(SCORING.CLASSES)}
    opener = gzip.open if prediction_path.suffix == ".gz" else open
    with opener(prediction_path, "rt", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for key, iterator in itertools.groupby(reader, key=lambda row: tuple(row[k] for k in condition_keys)):
            if key in seen_conditions:
                raise ValueError(f"Prediction cache must have contiguous unique conditions: {key}")
            seen_conditions.add(key)
            rows = list(iterator)
            ids = [row["biosample_accession"] for row in rows]
            if len(set(ids)) != len(ids) or set(ids) != set(groups):
                raise ValueError(f"Incomplete or duplicate sample coverage: {key}")
            truth = [row["true_label"] for row in rows]
            panel_column = "evaluation_panel" if matched else "panel"
            probabilities = np.asarray([[float(row[f"prob_{cl}"]) for cl in SCORING.CLASSES] for row in rows])
            if not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
                raise ValueError(f"Invalid probabilities: {key}")
            for row, sample, label, probability in zip(rows, ids, truth, probabilities, strict=True):
                if label != groups[sample]["environment"].capitalize() or row[panel_column] != groups[sample]["evaluation_panel"]:
                    raise ValueError(f"Metadata mismatch: {sample}")
                if row["predicted_label"] != SCORING.CLASSES[int(probability.argmax())]:
                    raise ValueError(f"Predicted label mismatch: {sample}")
            condition = dict(zip(condition_keys, key, strict=True))
            for column in condition_keys[1:]:
                condition[column] = int(condition[column])
            if matched:
                training_rep, test_rep = (condition[k] for k in repeat_keys)
                repeats = 1 if condition["depth"] == 2000 else config["low_depth_repeats"]
                if not 1 <= training_rep <= repeats or not 1 <= test_rep <= repeats:
                    raise ValueError(f"Unexpected replicate: {key}")
                group_key = (condition["method"], condition["depth"])
                if group_key not in bootstrap_predictions:
                    bootstrap_predictions[group_key] = np.empty((repeats**2, len(sample_ids)), dtype=np.int8)
                target = bootstrap_predictions[group_key][(training_rep - 1) * repeats + test_rep - 1]
                target[[positions[s] for s in ids]] = probabilities.argmax(axis=1)
            for panel in PANELS:
                selection = [panel if groups[s]["evaluation_panel"] in ("canonical", "challenging")
                             and (panel == "all" or groups[s]["evaluation_panel"] == panel) else "none" for s in ids]
                metrics.append({"method": condition["method"], "panel": panel,
                                **{k: condition[k] for k in condition_keys[1:]},
                                **SCORING.score(truth, probabilities, selection)})
    expected_conditions = set()
    repeats = config["low_depth_repeats"]
    for method in settings["seeds"]:
        for depth in config["depths"]:
            n = 1 if depth == 2000 else repeats
            for first in range(1, n + 1):
                for second in range(1, (n if matched else 1) + 1):
                    expected_conditions.add(tuple(map(str, (method, depth, first, second))))
    if seen_conditions != expected_conditions:
        raise ValueError("Prediction cache condition coverage differs from configured protocol")

    training, summary = [], []
    for method, seeds in settings["seeds"].items():
        for depth in config["depths"]:
            n = 1 if depth == 2000 else repeats
            for panel in PANELS:
                subset = [row for row in metrics if row["method"] == method and row["depth"] == depth and row["panel"] == panel]
                if matched:
                    values = []
                    for trainrep in range(1, n + 1):
                        test_rows = [row for row in subset if row["training_replicate"] == trainrep]
                        record = {"method": method, "panel": panel, "depth": depth,
                                  "training_replicate": trainrep, "n_test_replicates": n,
                                  "n_samples": subset[0]["n_samples"],
                                  **{metric: float(np.mean([row[metric] for row in test_rows])) for metric in METRICS}}
                        training.append(record)
                        values.append(record)
                    record = {"method": method, "panel": panel, "depth": depth,
                              "n_train_replicates": n, "n_test_replicates": n,
                              "n_evaluations": n*n, "n_models_per_train_replicate": config["folds"]*seeds,
                              "n_samples": subset[0]["n_samples"]}
                else:
                    values = subset
                    record = {"method": method, "panel": panel, "depth": depth,
                              "n_replicates": n, "n_model_replications": 1,
                              "n_fixed_model_members": config["folds"]*seeds, "n_samples": subset[0]["n_samples"]}
                for metric in METRICS:
                    vector = np.asarray([row[metric] for row in values])
                    record[metric + "_mean"] = float(vector.mean())
                    record[metric + "_se"] = float(vector.std(ddof=1)/np.sqrt(n)) if n > 1 else 0.0
                summary.append(record)
    if matched:
        bootstrap = load_module("pacbio_cluster_bootstrap", BASE / "train_depth_matched_saturation/confidence_intervals.py")
        samples = [{"environment": groups[s]["environment"].capitalize(),
                    "source_bioproject_accession": groups[s]["bioproject"]} for s in sample_ids]
        truth = np.asarray([labels[r["environment"]] for r in samples])
        panels = {s: row["evaluation_panel"] for s, row in groups.items()}
        bootstrap.add_intervals(summary, samples, panels, sample_ids, truth, bootstrap_predictions)
    if sha(prediction_path) != before:
        raise ValueError("Prediction cache changed during reproduction")
    return cache, metrics, training, summary, before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--analysis", choices=("all", "matched_depth", "test_time"), default="all")
    parser.add_argument("--output-root", type=Path, help="Write each analysis under this directory")
    parser.add_argument("--predictions", type=Path, help="Score a new predictions.tsv or predictions.tsv.gz for one analysis")
    args = parser.parse_args()
    if args.predictions and args.analysis == "all":
        parser.error("Select one --analysis when supplying --predictions")
    config = json.loads(args.config.read_text())
    group_path = ROOT / config["evaluation_groups"]
    group_rows = read(group_path)
    groups = {row["biosample"]: row for row in group_rows}
    if len(groups) != len(group_rows):
        raise ValueError("Duplicate BioSamples in evaluation manifest")
    for name in config["analyses"]:
        if args.analysis not in ("all", name):
            continue
        print(f"[VERIFY] {name}", flush=True)
        cache, metrics, training, summary, prediction_hash = aggregate(config, name, groups, args.predictions)
        out = args.output_root / name if args.output_root else ROOT / config["analyses"][name]["output"]
        if out.resolve() == cache.resolve():
            raise ValueError("Report output must differ from the frozen prediction cache")
        out.mkdir(parents=True, exist_ok=True)
        write(out / "metrics.tsv", metrics)
        write(out / "summary.tsv", summary)
        if training:
            write(out / "training_repeat_metrics.tsv", training)
        scoring = BASE / "test_time_saturation/aggregate.py"
        payload = {"status": "complete", "analysis": name,
                   "prediction_cache": str(args.predictions or cache / "predictions.tsv.gz"), "prediction_cache_sha256": prediction_hash,
                   "evaluation_groups_sha256": sha(group_path), "config_sha256": sha(args.config),
                   "entrypoint_sha256": sha(Path(__file__)),
                   "dependency_sha256": {str(scoring.relative_to(ROOT)): sha(scoring)},
                   "model_fits": 0, "embedding_computations": 0,
                   "outputs": {p.name: sha(p) for p in sorted(out.glob("*.tsv"))}}
        (out / "COMPLETE.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[COMPLETE] {name}: {out}", flush=True)


if __name__ == "__main__":
    main()
