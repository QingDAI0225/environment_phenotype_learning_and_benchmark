from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np


ENVIRONMENTS = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
ENV_TO_INDEX = {name: index for index, name in enumerate(ENVIRONMENTS)}
FIXED_SEEDS = (1729, 2718, 3141, 5772, 8119, 104729, 130363, 155921, 196613, 262147)


def fullcore_root(workspace: Path) -> Path:
    return Path(os.environ.get("BENCHMARK_FULLCORE", workspace / "fullcore_models"))


def stable_seed(*parts: object) -> int:
    raw = "\0".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") & 0x7FFFFFFF


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    if any(list(row) != fields for row in rows):
        raise RuntimeError(f"Inconsistent fields for {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def verify_panel(core_rows: list[dict[str, str]], panel_rows: list[dict[str, str]]) -> None:
    for label, rows, expected in (("core", core_rows, 150), ("panel", panel_rows, 50)):
        ids = {row["biosample_accession"] for row in rows}
        if len(rows) != expected or len(ids) != expected:
            raise RuntimeError(f"Expected {expected} unique {label} samples, observed {len(rows)}/{len(ids)}")
        counts = {environment: 0 for environment in ENVIRONMENTS}
        for row in rows:
            counts[row["environment"]] += 1
        target = 30 if label == "core" else 10
        if set(counts.values()) != {target}:
            raise RuntimeError(f"Unexpected {label} environment counts: {counts}")
    overlap = {row["biosample_accession"] for row in core_rows} & {
        row["biosample_accession"] for row in panel_rows
    }
    if overlap:
        raise RuntimeError(f"Core/panel BioSample overlap: {sorted(overlap)}")
    core_projects = {row["source_bioproject_accession"] for row in core_rows}
    panel_projects = {row["source_bioproject_accession"] for row in panel_rows}
    if core_projects & panel_projects:
        raise RuntimeError(f"Core/panel source BioProject overlap: {sorted(core_projects & panel_projects)}")


def score(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "macro_auroc": float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")),
        "log_loss": float(log_loss(labels, probabilities, labels=np.arange(len(ENVIRONMENTS)))),
    }


def prediction_rows(
    samples: Iterable[dict[str, str]], probabilities: np.ndarray
) -> list[dict[str, object]]:
    rows = list(samples)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    if probabilities.shape != (len(rows), len(ENVIRONMENTS)):
        raise RuntimeError(f"Unexpected probability shape: {probabilities.shape}")
    output = []
    for row, values in zip(rows, probabilities, strict=True):
        prediction = ENVIRONMENTS[int(values.argmax())]
        output.append({
            "biosample_accession": row["biosample_accession"],
            "run_accession": row["run_accession"],
            "benchmark_project_id": row["benchmark_project_id"],
            "source_bioproject_accession": row["source_bioproject_accession"],
            "true_label": row["environment"],
            "predicted_label": prediction,
            "correct": int(prediction == row["environment"]),
            **{f"prob_{name}": float(values[index]) for index, name in enumerate(ENVIRONMENTS)},
        })
    return output
