#!/usr/bin/env python3
"""Replace the three historical XGB rows with full-PlusPFP 64-trial results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score


LABELS = ("Gut", "Soil", "Marine", "Freshwater", "Wastewater")
RANKS = ("family", "genus", "species")
SUBSET_SHA = "41f842db968239899614fb39712fc207d5eead36f4e03f29a6f4d3332e7ae949"
SPLIT_SHA = "bd3656cf5516d90d0cea20937e8dda08ab6b41fa784451b03e617ab0cc774121"
SOURCE_SHA = "00ba1afc0ed5b7b5a39a09e77f025889eb78ab93bdb169a8497932b767800ec5"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite accepted table: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def fit_rows(result_root: Path, rank: str) -> tuple[list[dict[str, str]], list[str]]:
    selected = []
    source_files = []
    for fold in range(1, 7):
        directory = result_root / "xgb" / rank / "depth_2000" / "train_rep_01" / f"outer_fold_{fold:02d}"
        complete = directory / "COMPLETE.json"
        identity = json.loads(complete.read_text())["identity"]
        expected = ("xgb", rank, 2000, fold, 1, 64, True)
        observed = tuple(identity[key] for key in ("method", "rank", "depth", "outer_fold", "training_replicate", "xgb_random_trials", "align_main"))
        if observed != expected:
            raise RuntimeError(f"Wrong protocol in {complete}: {observed}")
        inputs = identity["inputs"]
        for filename, value in (("subsets_2000.tsv", SUBSET_SHA), ("core_project_nested_splits.tsv", SPLIT_SHA)):
            hashes = {sha for name, sha in inputs.items() if Path(name).name == filename}
            if hashes != {value}:
                raise RuntimeError(f"Wrong {filename} in {complete}")
        implementation = {sha for name, sha in identity["implementation"].items()
                          if Path(name).name == "classical.py"}
        if implementation != {SOURCE_SHA}:
            raise RuntimeError(f"Wrong XGB runner in {complete}")
        trials = json.loads((directory / "inner_results.json").read_text())
        if len(trials) != 66:
            raise RuntimeError(f"Wrong trial count in {directory}")
        predictions = directory / "outer_predictions.tsv"
        all_rows = read_tsv(predictions)
        by_rep: dict[int, dict[str, dict[str, str]]] = {}
        for row in all_rows:
            by_rep.setdefault(int(row["replicate"]), {})[row["sample_id"]] = row
        if set(by_rep) != set(range(1, 11)) or any(len(value) != 25 for value in by_rep.values()):
            raise RuntimeError(f"Wrong 2,000-depth test replicates in {predictions}")
        first = by_rep[1]
        for rep in range(2, 11):
            for sample, row in first.items():
                other = by_rep[rep][sample]
                if (row["true_label"], row["predicted_label"]) != (other["true_label"], other["predicted_label"]):
                    raise RuntimeError(f"Different full-depth test labels in {predictions}")
                if any(abs(float(row[f"prob_{label}"]) - float(other[f"prob_{label}"])) > 1e-12 for label in LABELS):
                    raise RuntimeError(f"Different full-depth probabilities in {predictions}")
        selected.extend(first.values())
        source_files.extend((str(complete), str(predictions)))
    if len(selected) != 150 or len({row["sample_id"] for row in selected}) != 150:
        raise RuntimeError(f"Expected 150 unique held-out BioSamples for {rank}")
    return sorted(selected, key=lambda row: row["sample_id"]), source_files


def metrics(rows: list[dict[str, str]]) -> dict[str, float]:
    y = np.asarray([LABELS.index(row["true_label"]) for row in rows])
    pred = np.asarray([LABELS.index(row["predicted_label"]) for row in rows])
    prob = np.asarray([[float(row[f"prob_{label}"]) for label in LABELS] for row in rows])
    binarized = np.eye(len(LABELS), dtype=int)[y]
    folds = sorted({int(row["outer_fold"]) for row in rows})
    fold_f1 = [f1_score(y[[i for i, row in enumerate(rows) if int(row["outer_fold"]) == fold]],
                        pred[[i for i, row in enumerate(rows) if int(row["outer_fold"]) == fold]],
                        labels=np.arange(5), average="macro", zero_division=0)
               for fold in folds]
    return {
        "macro_f1": float(f1_score(y, pred, labels=np.arange(5), average="macro", zero_division=0)),
        "fold_macro_f1_mean": float(np.mean(fold_f1)),
        "fold_macro_f1_sd": float(np.std(fold_f1, ddof=1)),
        "macro_precision": float(precision_score(y, pred, labels=np.arange(5), average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_auroc": float(roc_auc_score(binarized, prob, average="macro")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-table", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--check-family", action="store_true")
    args = parser.parse_args()
    rows = read_tsv(args.historical_table)
    if len(rows) != 9:
        raise RuntimeError("Historical taxonomy main table must contain nine rows")
    result: dict[str, tuple[list[dict[str, str]], list[str], dict[str, float]]] = {}
    for rank in (("family",) if args.check_family else RANKS):
        predictions, sources = fit_rows(args.result_root, rank)
        values = metrics(predictions)
        result[rank] = predictions, sources, values
        print(f"{rank}: pooled macro F1 {values['macro_f1']:.10f}")
    if args.check_family:
        if abs(result["family"][2]["macro_f1"] - 0.9122897530658459) > 1e-10:
            raise RuntimeError("Accepted family 64-trial endpoint changed")
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = []
    for row in rows:
        if row["method"] == "xgb":
            rank = row["rank"]
            values = result[rank][2]
            row.update({name: f"{value:.6f}" for name, value in values.items()})
            row["status"] = "complete_64_trial_full_pluspfp"
            if row["old_manuscript_macro_f1"]:
                row["delta_macro_f1"] = f"{values['macro_f1'] - float(row['old_manuscript_macro_f1']):+.6f}"
        table.append(row)
    output = args.out_dir / "main_table_taxonomy_fullpluspfp_xgb64.tsv"
    write_tsv(output, table, list(rows[0]))
    artifacts = {str(output): digest(output)}
    for rank in RANKS:
        path = args.out_dir / f"xgb64_{rank}_oof_predictions.tsv"
        predictions = result[rank][0]
        write_tsv(path, predictions, list(predictions[0]))
        artifacts[str(path)] = digest(path)
    receipt = {
        "protocol": "full PlusPFP, 2 reference plus 64 random XGB trials, common six BioProject-held-out folds and 2,000 reads",
        "historical_table_sha256": digest(args.historical_table),
        "source_sha256": digest(Path(__file__)),
        "unit_files_sha256": {name: digest(Path(name)) for rank in RANKS for name in result[rank][1]},
        "artifacts": artifacts,
    }
    (args.out_dir / "COMPLETE.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(output)


if __name__ == "__main__":
    main()
