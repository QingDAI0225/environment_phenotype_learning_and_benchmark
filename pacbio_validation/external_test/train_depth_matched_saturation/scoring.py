#!/usr/bin/env python3
"""Aggregate paired PacBio predictions from depth-matched ONT core checkpoints."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from evo2_inference import CLASSES, DEPTHS, OUT, PANEL, digest, read_tsv

METHODS = ("xgb_family", "enet_species", "taxonomy_abmil_genus", "evo2_abmil", "gmm_soft_assignment")
SEEDS = {"xgb_family": 1, "enet_species": 1, "taxonomy_abmil_genus": 3,
         "evo2_abmil": 3, "gmm_soft_assignment": 3}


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
