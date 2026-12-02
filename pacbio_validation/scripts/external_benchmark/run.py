#!/usr/bin/env python3
"""Reproduce PacBio saturation tables from saved predictions."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "pacbio_validation/external_test"
sys.path.insert(0, str(BASE))
from method_reports import checked_evaluation_panels, check_probabilities, report_directory, stage_report
METRICS = ("accuracy", "balanced_accuracy", "macro_f1_all5", "macro_f1_observed")
PANELS = ("all", "typical", "challenging")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Reuse the established scoring function.
sys.path.insert(0, str(BASE / "test_time_saturation"))
# Typical panels omit Freshwater; predictions may still include that class.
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


def prediction_batches(path, groups, expected, repeat_keys, panel_column, methods, packaged):
    sample_ids = list(groups)
    positions = {sample: i for i, sample in enumerate(sample_ids)}
    evaluated = np.array([groups[s]["evaluation_panel"] != "excluded" for s in sample_ids])
    labels = {label: i for i, label in enumerate(SCORING.CLASSES)}
    batches = {}
    present_methods = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            method = row["method"]
            if methods is not None and method not in methods:
                continue
            key = (method, int(row["depth"]), int(row[repeat_keys[0]]), int(row[repeat_keys[1]]))
            if key not in expected:
                raise ValueError(f"Unexpected method, depth or replicate: {key}")
            sample = row["biosample_accession"]
            if sample not in positions:
                raise ValueError(f"Unknown BioSample: {sample}")
            group = groups[sample]
            if (row["true_label"] != group["environment"].capitalize()
                    or row[panel_column] != group["evaluation_panel"]):
                raise ValueError(f"Metadata mismatch: {sample}")
            if key not in batches:
                present_methods.add(method)
                batches[key] = (np.empty((len(groups), len(labels))), np.full(len(groups), -1, dtype=np.int8))
            probabilities, predicted = batches[key]
            i = positions[sample]
            if predicted[i] != -1:
                raise ValueError(f"Duplicate prediction for {sample}: {key}")
            if row["predicted_label"] not in labels:
                raise ValueError(f"Unknown predicted label for {sample}: {row['predicted_label']}")
            predicted[i] = labels[row["predicted_label"]]
            probabilities[i] = [float(row[f"prob_{label}"]) for label in labels]

    if not batches:
        raise ValueError("No predictions for the selected methods")
    for key in expected:
        if not packaged and methods is None and key[0] not in present_methods:
            continue
        if key not in batches:
            raise ValueError(f"Missing depth/replicate coverage: {key}")
        probabilities, predicted = batches.pop(key)
        present = predicted >= 0
        missing = ~present if packaged else evaluated & ~present
        if missing.any():
            sample = sample_ids[np.flatnonzero(missing)[0]]
            raise ValueError(f"Missing prediction for {sample}: {key}")
        supplied = probabilities[present]
        check_probabilities(supplied, key)
        if not np.array_equal(supplied.argmax(axis=1), predicted[present]):
            raise ValueError(f"Predicted label mismatch: {key}")
        yield key, probabilities[evaluated]


def aggregate(config, name, groups, prediction_path=None, methods=None):
    settings = config["analyses"][name]
    cache = ROOT / settings["cache"]
    using_packaged_predictions = prediction_path is None
    prediction_path = prediction_path or cache / "predictions.tsv.gz"
    before = sha(prediction_path)
    matched = name == "matched_depth"
    repeat_keys = ("training_replicate", "test_replicate") if matched else ("replicate", "model_replication")
    sample_ids = [s for s, row in groups.items() if row["evaluation_panel"] != "excluded"]
    truth = [groups[s]["environment"].capitalize() for s in sample_ids]
    selections = {panel: [panel if panel == "all" or groups[s]["evaluation_panel"] == panel else "none"
                          for s in sample_ids] for panel in PANELS}
    metrics = []
    bootstrap_predictions = {}
    labels = {label: i for i, label in enumerate(SCORING.CLASSES)}
    expected_conditions = {}
    repeats = config["low_depth_repeats"]
    for method in settings["seeds"]:
        if methods is not None and method not in methods:
            continue
        for depth in config["depths"]:
            n = 1 if depth == 2000 else repeats
            for first in range(1, n + 1):
                for second in range(1, (n if matched else 1) + 1):
                    expected_conditions[(method, depth, first, second)] = n
    batches = prediction_batches(prediction_path, groups, expected_conditions, repeat_keys,
                                 "evaluation_panel" if matched else "panel", methods, using_packaged_predictions)
    selected = set()
    for key, probabilities in batches:
        method, depth, first, second = key
        selected.add(method)
        if matched:
            n = expected_conditions[key]
            if (method, depth) not in bootstrap_predictions:
                bootstrap_predictions[method, depth] = np.empty((n**2, len(sample_ids)), dtype=np.int8)
            bootstrap_predictions[method, depth][(first - 1) * n + second - 1] = probabilities.argmax(axis=1)
        for panel, selection in selections.items():
            metrics.append({"method": method, "panel": panel, "depth": depth,
                            repeat_keys[0]: first, repeat_keys[1]: second,
                            **SCORING.score(truth, probabilities, selection)})

    training, summary = [], []
    for method, seeds in settings["seeds"].items():
        if method not in selected:
            continue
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
    parser.add_argument("--methods", nargs="+", help="Score only these methods (for example, xgb_family)")
    args = parser.parse_args()
    if args.predictions and args.analysis == "all":
        parser.error("Select one --analysis when supplying --predictions")
    config = json.loads(args.config.read_text())
    analyses = config["analyses"] if args.analysis == "all" else [args.analysis]
    for name in analyses:
        available = config["analyses"][name]["seeds"]
        if args.methods and set(args.methods) - available.keys():
            parser.error(f"Choose {name} methods from {', '.join(available)}")
    group_path = ROOT / config["evaluation_groups"]
    sample_path = ROOT / config.get("sample_manifest", BASE / "metadata/samples.tsv")
    group_rows = read(group_path)
    checked_evaluation_panels(read(sample_path), group_rows)
    groups = {row["biosample"]: row for row in group_rows}
    for name in analyses:
        print(f"[VERIFY] {name}", flush=True)
        cache, metrics, training, summary, prediction_hash = aggregate(config, name, groups, args.predictions, args.methods)
        methods = list(dict.fromkeys(row["method"] for row in summary))
        root = args.output_root / name if args.output_root else ROOT / config["analyses"][name]["output"]
        out = report_directory(root, methods, config["analyses"][name]["seeds"])
        if out.resolve().is_relative_to(cache.resolve()):
            raise ValueError("Report output must differ from the frozen prediction cache")
        scoring = BASE / "test_time_saturation/aggregate.py"
        with stage_report(out, "COMPLETE.json") as stage:
            write(stage / "metrics.tsv", metrics)
            write(stage / "summary.tsv", summary)
            if training:
                write(stage / "training_repeat_metrics.tsv", training)
            payload = {"status": "complete", "analysis": name, "methods": methods,
                       "prediction_cache": str(args.predictions or cache / "predictions.tsv.gz"), "prediction_cache_sha256": prediction_hash,
                       "evaluation_groups_sha256": sha(group_path), "sample_manifest_sha256": sha(sample_path),
                       "config_sha256": sha(args.config),
                       "entrypoint_sha256": sha(Path(__file__)),
                       "dependency_sha256": {str(scoring.relative_to(ROOT)): sha(scoring)},
                       "model_fits": 0, "embedding_computations": 0,
                       "outputs": {p.name: sha(p) for p in sorted(stage.glob("*.tsv"))}}
            (stage / "COMPLETE.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[COMPLETE] {name}: {out}", flush=True)


if __name__ == "__main__":
    main()
