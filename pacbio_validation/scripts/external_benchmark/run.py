#!/usr/bin/env python3
"""Reproduce PacBio saturation tables and figures from frozen prediction caches."""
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


# Reuse the established scoring function and both established plotting routines.
sys.path.insert(0, str(BASE / "test_time_saturation"))
# Canonical panels omit Freshwater; predictions may still include that class.
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true", category=UserWarning)
SCORING = load_module("pacbio_fixed_scoring", BASE / "test_time_saturation/aggregate.py")
FIXED_PLOT = load_module("pacbio_fixed_plot", BASE / "test_time_saturation/plot_panels.py")
MATCHED_PLOT = load_module("pacbio_matched_plot", Path(__file__).with_name("plot_matched.py"))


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


def validate_equal(actual, reference, keys):
    expected = {tuple(row[k] for k in keys): row for row in read(reference)}
    seen = set()
    maximum = 0.0
    for row in actual:
        key = tuple(str(row[k]) for k in keys)
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected or duplicate result key: {key}")
        seen.add(key)
        for column, value in row.items():
            if column in keys:
                continue
            error = abs(float(value) - float(expected[key][column]))
            if not np.isfinite(error) or error > 1e-12:
                raise ValueError(f"Result differs at {key}/{column}: {error}")
            maximum = max(maximum, error)
    if seen != set(expected):
        raise ValueError(f"Incomplete result: {reference}")
    return maximum


def aggregate(config, name, groups):
    settings = config["analyses"][name]
    cache = ROOT / settings["cache"]
    prediction_path = cache / "predictions.tsv.gz"
    before = sha(prediction_path)
    matched = name == "matched_depth"
    repeat_keys = ("training_replicate", "test_replicate") if matched else ("replicate", "model_replication")
    condition_keys = ("method", "depth", *repeat_keys)
    metrics, seen_conditions = [], set()
    with gzip.open(prediction_path, "rt", newline="") as handle:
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
    errors = {
        "metrics": validate_equal(metrics, cache / "metrics.tsv", ("method", "panel", "depth", *repeat_keys)),
        "summary": validate_equal(summary, cache / "summary.tsv", ("method", "panel", "depth"))}
    if matched:
        errors["training_repeat_metrics"] = validate_equal(training, cache / "training_repeat_metrics.tsv",
                                                            ("method", "panel", "depth", "training_replicate"))
        # Retain the existing cluster-bootstrap intervals, without recomputing or displaying them.
        intervals = {tuple(row[k] for k in ("method", "panel", "depth")): row for row in read(cache / "summary.tsv")}
        for row in summary:
            reference = intervals[(row["method"], row["panel"], str(row["depth"]))]
            row.update({k: float(v) for k, v in reference.items() if "ci95" in k})
    if sha(prediction_path) != before:
        raise ValueError("Prediction cache changed during reproduction")
    return cache, metrics, training, summary, errors, before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--analysis", choices=("all", "matched_depth", "test_time"), default="all")
    parser.add_argument("--output-root", type=Path, help="Write each analysis under this directory")
    args = parser.parse_args()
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
        cache, metrics, training, summary, errors, prediction_hash = aggregate(config, name, groups)
        out = args.output_root / name if args.output_root else ROOT / config["analyses"][name]["output"]
        if out.resolve() == cache.resolve():
            raise ValueError("Report output must differ from the frozen prediction cache")
        out.mkdir(parents=True, exist_ok=True)
        write(out / "metrics.tsv", metrics)
        write(out / "summary.tsv", summary)
        if training:
            write(out / "training_repeat_metrics.tsv", training)
            MATCHED_PLOT.plot_panels(summary, out)
        else:
            # Original fixed plotting routine obtains the group manifest from its parent.
            manifest = out.parent / "evaluation_groups.tsv"
            if manifest.exists() and manifest.read_bytes() != group_path.read_bytes():
                raise ValueError(f"Conflicting plotting manifest: {manifest}")
            if not manifest.exists():
                manifest.write_bytes(group_path.read_bytes())
            FIXED_PLOT.plot_panels(summary, out)
        payload = {"status": "complete", "analysis": name,
                   "prediction_cache": str(cache.relative_to(ROOT)), "prediction_cache_sha256": prediction_hash,
                   "evaluation_groups_sha256": sha(group_path), "config_sha256": sha(args.config),
                   "entrypoint_sha256": sha(Path(__file__)),
                   "dependency_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (
                       BASE / "test_time_saturation/aggregate.py",
                       BASE / "test_time_saturation/plot_panels.py",
                       Path(__file__).with_name("plot_matched.py"))}, "reference_max_abs_errors": errors,
                   "model_fits": 0, "embedding_computations": 0,
                   "outputs": {p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".tsv", ".png", ".pdf")}}
        # Keep links to the real cache provenance rather than erasing its history.
        payload["resolved_prediction_cache"] = str(cache.resolve())
        (out / "COMPLETE.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[COMPLETE] {name}: max difference {max(errors.values()):.3g}; {out}", flush=True)


if __name__ == "__main__":
    main()
