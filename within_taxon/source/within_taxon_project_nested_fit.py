#!/usr/bin/env python3
"""Nested project-held-out Evo2/TNF probes for one frozen taxon task."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "embedding_results/method_benchmark_data_20260503/analyses"
OUT = BASE / "within_kraken_taxon_project_nested_v1"
SOURCES = {"panel": BASE / "within_kraken_taxon_panel_v2", "broad": BASE / "within_kraken_genus_broad_v1"}
ENV_ORDER = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
C_GRID = (0.01, 0.1, 1.0, 10.0)
N_NULL = 99


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Empty output table: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def verify_disjoint(left: list[dict[str, str]], right: list[dict[str, str]], label: str) -> None:
    for field in ("source_bioproject_accession", "biosample_accession"):
        if {row[field] for row in left} & {row[field] for row in right}:
            raise RuntimeError(f"{label}: {field} leakage")


def balance(rows: list[dict[str, str]], tag: str) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["environment"]].append(row)
    if len(grouped) < 3:
        raise RuntimeError(f"{tag}: fewer than three environments")
    size = min(map(len, grouped.values()))
    if size < 3:
        raise RuntimeError(f"{tag}: fewer than three reads per environment")
    chosen = []
    for env in sorted(grouped, key=ENV_ORDER.index):
        ordered = sorted(grouped[env], key=lambda row: hashlib.sha256(
            f"1729|{tag}|{row['biosample_accession']}|{row['read_id']}".encode()).digest())
        chosen.extend(ordered[:size])
    return chosen


def fit_predict(matrix: np.ndarray, train: list[dict[str, str]], test: list[dict[str, str]], c: float,
                labels: list[str], permuted_training_labels: np.ndarray | None = None,
                shuffle_embedding: bool = False, seed: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    xtr = np.asarray(matrix[[int(row["feature_row"]) for row in train]])
    xte = np.asarray(matrix[[int(row["feature_row"]) for row in test]])
    scaler = StandardScaler()
    xtr = scaler.fit_transform(xtr)
    xte = scaler.transform(xte)
    if shuffle_embedding:
        rng = np.random.default_rng(seed)
        xtr = xtr[rng.permutation(len(xtr))]
        xte = xte[rng.permutation(len(xte))]
    ytr = np.asarray([row["environment"] for row in train]) if permuted_training_labels is None else permuted_training_labels
    if set(ytr) != set(labels):
        raise RuntimeError("Training labels lost an environment")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=2000,
                                   class_weight="balanced", random_state=1729).fit(xtr, ytr)
    convergence = sum(issubclass(warning.category, ConvergenceWarning) for warning in caught)
    probs = model.predict_proba(xte)
    aligned = np.zeros((len(test), len(labels)))
    for index, label in enumerate(labels):
        aligned[:, index] = probs[:, list(model.classes_).index(label)]
    return model.predict(xte), aligned, convergence


def score(test: list[dict[str, str]], predicted: np.ndarray, labels: list[str]) -> tuple[float, float]:
    truth = [row["environment"] for row in test]
    return (float(balanced_accuracy_score(truth, predicted)),
            float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)))


def tune(matrix: np.ndarray, inner: dict[int, dict[str, list[dict[str, str]]]], labels: list[str],
         tag: str) -> tuple[float, list[dict[str, object]], int]:
    trials = []
    warnings_total = 0
    for c in C_GRID:
        values = []
        for inner_index, roles in sorted(inner.items()):
            train = balance(roles["train"], f"{tag}|{inner_index}|train")
            valid = balance(roles["validation"], f"{tag}|{inner_index}|validation")
            verify_disjoint(train, valid, f"{tag}|inner{inner_index}")
            prediction, _, convergence = fit_predict(matrix, train, valid, c, labels)
            warnings_total += convergence
            values.append(score(valid, prediction, labels)[0])
        trials.append({"C": c, "mean_inner_balanced_accuracy": float(np.mean(values)),
                       "inner_scores": json.dumps(values, separators=(",", ":"))})
    selected = min(trials, key=lambda row: (-row["mean_inner_balanced_accuracy"], row["C"]))
    return float(selected["C"]), trials, warnings_total


def project_label_null(train: list[dict[str, str]], labels: list[str], seed: int) -> np.ndarray:
    project_env = {}
    for row in train:
        project = row["source_bioproject_accession"]
        if project in project_env and project_env[project] != row["environment"]:
            raise RuntimeError("One source project has multiple environments")
        project_env[project] = row["environment"]
    projects = sorted(project_env)
    original = np.asarray([project_env[project] for project in projects])
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        permuted = rng.permutation(original)
        if np.array_equal(permuted, original) or set(permuted) != set(labels):
            continue
        mapped = dict(zip(projects, permuted))
        return np.asarray([mapped[row["source_bioproject_accession"]] for row in train])
    raise RuntimeError("Could not construct project-label permutation")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    depths = read(OUT / "depth_plan.tsv")
    if not 1 <= args.task_id <= len(depths):
        raise RuntimeError("Task ID outside frozen depth plan")
    task = depths[args.task_id - 1]
    cohort, taxid = task["cohort"], task["taxid"]
    unit = OUT / "units" / cohort / f"taxid_{taxid}"
    unit.mkdir(parents=True, exist_ok=True)
    if (unit / "COMPLETE.json").exists():
        complete = json.loads((unit / "COMPLETE.json").read_text())
        if all(sha(unit / name) == digest for name, digest in complete["outputs"].items()):
            print(f"[SKIP] {unit}")
            return
        raise RuntimeError("Completed unit has changed artifacts")
    prepared = json.loads((OUT / "PREPARE_COMPLETE.json").read_text())
    for name in ("outer_plan.tsv", "inner_plan.tsv", "depth_plan.tsv"):
        if sha(OUT / name) != prepared["outputs"][name]:
            raise RuntimeError(f"Frozen plan changed: {name}")
    outer = [row for row in read(OUT / "outer_plan.tsv") if row["cohort"] == cohort and row["taxid"] == taxid]
    inner_rows = [row for row in read(OUT / "inner_plan.tsv") if row["cohort"] == cohort and row["taxid"] == taxid]
    outer_by_split: dict[int, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    inner_by_split: dict[int, dict[int, dict[str, list[dict[str, str]]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in outer:
        outer_by_split[int(row["split"])][row["role"]].append(row)
    for row in inner_rows:
        inner_by_split[int(row["split"])][int(row["inner_split"])][row["role"]].append(row)
    if len(outer_by_split) != int(task["n_outer_splits"]):
        raise RuntimeError("Outer split count changed")
    source = SOURCES[cohort]
    for name in ("evo2_l2.npy", "tnf_canonical_4mer.npy"):
        if sha(source / name) != prepared["source_feature_hashes"][cohort][name]:
            raise RuntimeError(f"Source feature changed: {source / name}")
    matrices = {"evo2": np.load(source / "evo2_l2.npy", mmap_mode="r"),
                "tnf": np.load(source / "tnf_canonical_4mer.npy", mmap_mode="r")}
    metric_rows = []
    prediction_rows = []
    null_rows = []
    tuning_rows = []
    convergence_total = 0
    for split, roles in sorted(outer_by_split.items()):
        train, test = roles["train"], roles["test"]
        verify_disjoint(train, test, f"{cohort}/{taxid}/outer{split}")
        labels = sorted({row["environment"] for row in train + test}, key=ENV_ORDER.index)
        if len(labels) != int(task["n_environments"]):
            raise RuntimeError("Outer environment count changed")
        selected_c = {}
        for representation, matrix in matrices.items():
            c, trials, warnings_inner = tune(matrix, inner_by_split[split], labels,
                                             f"{cohort}|{taxid}|{split}|{representation}")
            convergence_total += warnings_inner
            selected_c[representation] = c
            for trial in trials:
                tuning_rows.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                                    "representation": representation, **trial, "selected": trial["C"] == c})
            predicted, probs, warnings_outer = fit_predict(matrix, train, test, c, labels)
            convergence_total += warnings_outer
            ba, f1 = score(test, predicted, labels)
            metric_rows.append({"cohort": cohort, "taxid": taxid, "taxon_name": task["taxon_name"],
                                "outer_split": split, "representation": representation,
                                "n_environments": len(labels), "n_train": len(train), "n_test": len(test),
                                "n_train_projects": len({row["source_bioproject_accession"] for row in train}),
                                "n_test_projects": len({row["source_bioproject_accession"] for row in test}),
                                "selected_C": c, "balanced_accuracy": ba, "macro_f1": f1})
            for row, label, probability in zip(test, predicted, probs):
                prediction_rows.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                                        "representation": representation, "environment": row["environment"],
                                        "predicted_environment": label,
                                        "source_bioproject_accession": row["source_bioproject_accession"],
                                        "biosample_accession": row["biosample_accession"], "read_id": row["read_id"],
                                        **{f"prob_{env}": float(probability[labels.index(env)]) if env in labels else ""
                                           for env in ENV_ORDER}})
        for replicate in range(1, N_NULL + 1):
            seed = 10_000_000 + int(taxid) * 10000 + split * 100 + replicate
            for kind in ("permuted_embedding", "permuted_project_labels"):
                labels_null = (project_label_null(train, labels, seed) if kind == "permuted_project_labels" else None)
                predicted, _, convergence = fit_predict(matrices["evo2"], train, test,
                                                          selected_c["evo2"], labels,
                                                          permuted_training_labels=labels_null,
                                                          shuffle_embedding=(kind == "permuted_embedding"),
                                                          seed=seed)
                convergence_total += convergence
                ba, f1 = score(test, predicted, labels)
                null_rows.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                                  "null_type": kind, "replicate": replicate,
                                  "balanced_accuracy": ba, "macro_f1": f1})
        print(json.dumps({"cohort": cohort, "taxid": taxid, "outer_split": split,
                          "n_train": len(train), "n_test": len(test)}), flush=True)
    outputs = {"per_split_metrics.tsv": metric_rows, "predictions.tsv": prediction_rows,
               "null_metrics.tsv": null_rows, "inner_tuning.tsv": tuning_rows}
    for name, rows in outputs.items():
        write(unit / name, rows)
    complete = {"complete": True, "cohort": cohort, "taxid": taxid,
                "n_outer_splits": len(outer_by_split), "n_null_replicates": N_NULL,
                "convergence_warnings": convergence_total,
                "input_plan_sha256": {name: sha(OUT / name) for name in ("outer_plan.tsv", "inner_plan.tsv", "depth_plan.tsv")},
                "source_feature_sha256": prepared["source_feature_hashes"][cohort],
                "script_sha256": sha(Path(__file__)),
                "outputs": {name: sha(unit / name) for name in outputs}}
    (unit / "COMPLETE.json").write_text(json.dumps(complete, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
