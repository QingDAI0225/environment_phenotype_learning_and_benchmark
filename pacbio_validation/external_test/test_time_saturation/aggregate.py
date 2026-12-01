#!/usr/bin/env python3
"""Aggregate PacBio fixed-model test-time saturation by panel and method."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
PANEL = ROOT / "pacbio_validation/external_test"
OUT = ROOT / "pacbio_validation/external_test/test_time_saturation"
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500)
METHODS = (
    "xgb_family", "enet_species", "taxonomy_abmil_species", "taxonomy_abmil_genus",
    "evo2_abmil_3seed", "evo2_abmil_10seed", "gmm_soft_assignment", "kmeans_xgb", "kmeans_lda",
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)


def members(method):
    count = 9 if method == "kmeans_lda" else 10 if method == "evo2_abmil_10seed" else 3
    folder = "evo2_abmil_10seed" if method == "evo2_abmil_3seed" else method
    return [OUT / folder / "members" / f"member_fold{fold:02d}_seed{seed:02d}"
            for fold in range(1, 7) for seed in range(1, count + 1)]


def score(truth, probs, panel):
    take = np.asarray([index for index, label in enumerate(panel) if label != "none"])
    observed = [label for label in CLASSES if label in {truth[index] for index in take}]
    prediction = [CLASSES[index] for index in probs[take].argmax(axis=1)]
    actual = [truth[index] for index in take]
    return {"n_samples": len(take), "accuracy": float(accuracy_score(actual, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, prediction)),
            "macro_f1_all5": float(f1_score(actual, prediction, labels=CLASSES, average="macro", zero_division=0)),
            "macro_f1_observed": float(f1_score(actual, prediction, labels=observed, average="macro", zero_division=0))}


def write_run_summary(output, methods, panel, groups_path):
    record = {
        "analysis": "fixed full-core ONT models; test-time read-depth saturation",
        "methods": list(methods),
        "typical_samples": panel.count("typical"),
        "challenging_samples": panel.count("challenging"),
        "test_subsets_per_low_depth": 10,
        "full_depth_subsets": 1,
        "predictions_sha256": sha(output / "predictions.tsv"),
        "summary_sha256": sha(output / "summary.tsv"),
        "evaluation_groups_sha256": sha(groups_path),
    }
    (output / "FIXED_SATURATION_COMPLETE.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS[:-2])
    methods = parser.parse_args().methods
    prepared = json.loads((OUT / "PREPARED.json").read_text())
    if prepared["identity"]["base_seed"] != 1729 or list(prepared["identity"]["depths"]) != list(DEPTHS):
        raise RuntimeError("Unexpected frozen PacBio subset protocol")
    metadata = sorted(read(PANEL / "fragment_manifest.tsv"),
                      key=lambda row: (row["environment"], row["benchmark_project_id"], row["biosample_accession"]))
    samples = [row["biosample_accession"] for row in metadata]
    index = {sample: i for i, sample in enumerate(samples)}
    truth = [row["environment"] for row in metadata]
    source_panel = [row["source_panel"] for row in metadata]
    groups_path = PANEL / "evaluation_groups.tsv"
    if not groups_path.is_file():
        groups_path = Path(__file__).resolve().parents[1] / "metadata/evaluation_groups.tsv"
    evaluation_groups = {row["biosample"]: row for row in read(groups_path)}
    if set(evaluation_groups) != set(samples) or any(
        evaluation_groups[row["biosample_accession"]]["source_panel"] != row["source_panel"]
        or evaluation_groups[row["biosample_accession"]]["environment"].capitalize() != row["environment"]
        or evaluation_groups[row["biosample_accession"]]["bioproject"] != row["source_bioproject_accession"]
        for row in metadata
    ):
        raise RuntimeError("Evaluation groups disagree with frozen source manifest")
    panel = [evaluation_groups[sample]["evaluation_panel"] for sample in samples]
    if not samples or len(index) != len(samples):
        raise RuntimeError("Unexpected PacBio panel")
    conditions = [(depth, rep) for depth in DEPTHS for rep in range(1, 11)] + [(2000, 1)]
    condition_index = {condition: i for i, condition in enumerate(conditions)}
    prediction_rows = []
    metric_rows = []
    summary_rows = []
    prepared_sha256 = sha(OUT / "PREPARED.json")
    indices_sha256 = sha(OUT / "subset_indices.npz")
    for method in methods:
        paths = members(method)
        lda_replications = method == "kmeans_lda"
        summed = np.zeros((9, len(conditions), len(samples), 5) if lda_replications else (len(conditions), len(samples), 5), dtype=np.float64)
        for member in paths:
            marker = json.loads((member / "COMPLETE.json").read_text())
            if marker.get("prepared_sha256", prepared_sha256) != prepared_sha256:
                raise RuntimeError(f"Subset preparation differs: {member}")
            if marker.get("subset_indices_sha256", indices_sha256) != indices_sha256:
                raise RuntimeError(f"Read subset indices differ: {member}")
            if marker["predictions_sha256"] != sha(member / "predictions.tsv"):
                raise RuntimeError(f"Changed member predictions: {member}")
            model_replication = int(member.name.rsplit("seed", 1)[1]) - 1 if lda_replications else 0
            seen = np.zeros((len(conditions), len(samples)), dtype=np.uint8)
            with (member / "predictions.tsv").open(newline="") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    condition = condition_index[(int(row["depth"]), int(row["replicate"]))]
                    sample = index[row["biosample_accession"]]
                    if seen[condition, sample] or row["true_label"] != truth[sample] or row["source_panel"] != source_panel[sample]:
                        raise RuntimeError(f"Invalid member row: {member} {condition} {sample}")
                    seen[condition, sample] = 1
                    if lda_replications:
                        summed[model_replication, condition, sample] += [float(row[f"prob_{label}"]) for label in CLASSES]
                    else:
                        summed[condition, sample] += [float(row[f"prob_{label}"]) for label in CLASSES]
            if not np.all(seen == 1):
                raise RuntimeError(f"Incomplete member: {member}")
        probabilities = summed / (6 if lda_replications else len(paths))
        for condition, (depth, rep) in enumerate(conditions):
            model_values = probabilities[:, condition] if lda_replications else [probabilities[condition]]
            for model_replication, values in enumerate(model_values, start=1):
                if not np.allclose(values.sum(axis=1), 1.0, atol=1e-5):
                    raise RuntimeError(f"Invalid probabilities: {method} {depth} {rep} {model_replication}")
                for sample, truth_label, panel_label, source_label, value in zip(samples, truth, panel, source_panel, values, strict=True):
                    prediction_rows.append({"method": method, "depth": depth, "replicate": rep,
                        "model_replication": model_replication, "biosample_accession": sample,
                        "panel": panel_label, "source_panel": source_label, "true_label": truth_label,
                        "predicted_label": CLASSES[int(value.argmax())],
                        **{f"prob_{label}": float(prob) for label, prob in zip(CLASSES, value, strict=True)}})
                for group in ("all", "typical", "challenging"):
                    selected = [group if label in ("typical", "challenging")
                                and (group == "all" or label == group) else "none" for label in panel]
                    metric_rows.append({"method": method, "panel": group, "depth": depth, "replicate": rep,
                                        "model_replication": model_replication, **score(truth, values, selected)})
        for group in ("all", "typical", "challenging"):
            for depth in (*DEPTHS, 2000):
                subset = [row for row in metric_rows if row["method"] == method and row["panel"] == group and row["depth"] == depth]
                by_test_replicate = sorted({row["replicate"] for row in subset})
                n = len(by_test_replicate)
                summary = {"method": method, "panel": group, "depth": depth, "n_replicates": n,
                           "n_model_replications": 9 if lda_replications else 1,
                           "n_samples": subset[0]["n_samples"]}
                for key in ("accuracy", "balanced_accuracy", "macro_f1_all5", "macro_f1_observed"):
                    vals = np.asarray([np.mean([row[key] for row in subset if row["replicate"] == rep])
                                       for rep in by_test_replicate])
                    summary[f"{key}_mean"] = float(vals.mean())
                    summary[f"{key}_se"] = float(vals.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                summary_rows.append(summary)
    write(OUT / "predictions.tsv", prediction_rows)
    write(OUT / "metrics.tsv", metric_rows)
    write(OUT / "summary.tsv", summary_rows)
    write_run_summary(OUT, methods, panel, groups_path)
    print("[COMPLETE]", OUT / "summary.tsv")


if __name__ == "__main__":
    main()
