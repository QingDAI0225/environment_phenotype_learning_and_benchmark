#!/usr/bin/env python3
"""Aggregate paired PacBio predictions from depth-matched ONT core checkpoints."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from predict import CLASSES, DEPTHS, OUT, PANEL, digest, read_tsv

METHODS = ("xgb_family", "enet_species", "taxonomy_abmil_genus", "evo2_abmil", "gmm_anchor")
SEEDS = {"xgb_family": 1, "enet_species": 1, "taxonomy_abmil_genus": 3,
         "evo2_abmil": 3, "gmm_anchor": 3}


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No output rows: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def score(truth: list[str], prob: np.ndarray, selected: np.ndarray) -> dict:
    y = [truth[i] for i in selected]
    yhat = [CLASSES[i] for i in prob[selected].argmax(axis=1)]
    present = [label for label in CLASSES if label in set(y)]
    return {"n_samples": len(selected), "accuracy": accuracy_score(y, yhat),
            "balanced_accuracy": balanced_accuracy_score(y, yhat),
            "macro_f1_all5": f1_score(y, yhat, labels=CLASSES, average="macro", zero_division=0),
            "macro_f1_observed": f1_score(y, yhat, labels=present, average="macro", zero_division=0)}


def main() -> None:
    samples = read_tsv(PANEL / "packed_panel/samples.tsv")
    ids = [row["biosample_accession"] for row in samples]
    truth = [row["environment"] for row in samples]
    groups = {row["biosample"]: row["evaluation_panel"]
              for row in read_tsv(PANEL / "evaluation_groups.tsv")}
    if len(samples) != 148 or set(groups) != set(ids):
        raise RuntimeError("PacBio evaluation panel changed")
    predictions = []
    metrics = []
    summaries = []
    for method in METHODS:
        for depth in DEPTHS:
            fold_arrays = []
            for fold in range(1, 7):
                folder = OUT / method / f"depth_{depth:04d}" / f"outer_fold_{fold:02d}"
                path = folder / "probabilities.npz"
                marker = json.loads((folder / "COMPLETE.json").read_text())
                if marker["probabilities_sha256"] != digest(path):
                    raise RuntimeError(f"Changed predictions: {path}")
                with np.load(path, allow_pickle=False) as handle:
                    if handle["sample_ids"].astype(str).tolist() != ids:
                        raise RuntimeError(f"Sample order differs: {path}")
                    values = handle["probabilities"]
                if values.shape != (SEEDS[method], 1 if depth == 2000 else 10, 148, 5):
                    raise RuntimeError(f"Unexpected predictions shape: {path}")
                fold_arrays.append(values)
            mean = np.mean(np.stack(fold_arrays), axis=(0, 1))
            for rep in range(mean.shape[0]):
                prob = mean[rep]
                for i, row in enumerate(samples):
                    predictions.append({"method": method, "depth": depth, "replicate": rep + 1,
                        "biosample_accession": ids[i], "evaluation_panel": groups[ids[i]],
                        "true_label": truth[i], "predicted_label": CLASSES[int(prob[i].argmax())],
                        **{f"prob_{label}": float(value) for label, value in zip(CLASSES, prob[i], strict=True)}})
                for panel in ("all", "canonical", "challenging"):
                    selected = np.asarray([i for i, sample in enumerate(ids)
                                           if groups[sample] in (("canonical", "challenging") if panel == "all" else (panel,))])
                    metrics.append({"method": method, "panel": panel, "depth": depth,
                                    "replicate": rep + 1, **score(truth, prob, selected)})
            for panel in ("all", "canonical", "challenging"):
                subset = [row for row in metrics if row["method"] == method and row["panel"] == panel
                          and row["depth"] == depth]
                summary = {"method": method, "panel": panel, "depth": depth,
                           "n_replicates": len(subset), "n_models": 6 * SEEDS[method],
                           "n_samples": subset[0]["n_samples"]}
                for key in ("accuracy", "balanced_accuracy", "macro_f1_all5", "macro_f1_observed"):
                    values = np.asarray([row[key] for row in subset])
                    summary[f"{key}_mean"] = float(values.mean())
                    summary[f"{key}_se"] = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
                summaries.append(summary)
    write_tsv(OUT / "predictions.tsv", predictions)
    write_tsv(OUT / "metrics.tsv", metrics)
    write_tsv(OUT / "summary.tsv", summaries)
    print(f"[COMPLETE] {OUT / 'summary.tsv'}")


if __name__ == "__main__":
    main()
