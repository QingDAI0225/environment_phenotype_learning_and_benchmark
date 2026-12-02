#!/usr/bin/env python3
"""Pool predictions from the 2,000-read depth-matched XGBoost fits at all three ranks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from staged_output import stage_report

LABELS = ("Gut", "Soil", "Marine", "Freshwater", "Wastewater")
RANKS = ("family", "genus", "species")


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
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def fit_rows(result_root: Path, rank: str, saved: Path | None = None) -> tuple[list[dict[str, str]], list[str]]:
    selected = []
    source_files = []
    parent = result_root / "xgb" / rank / "depth_2000" / "train_rep_01"
    folds = {fold: parent / f"outer_fold_{fold:02d}" for fold in range(1, 7)}
    missing = [fold for fold, directory in folds.items() if not directory.is_dir()]
    if len(missing) == 6 and saved is not None and saved.is_file():
        selected = [row for row in read_tsv(saved) if row["depth"] == "2000" and row["replicate"] == "1"]
        source_files.append(str(saved))
        folds = {}
    elif missing:
        raise ValueError(f"XGBoost {rank}: missing outer folds {missing} in {parent}")
    for fold, directory in folds.items():
        complete = directory / "COMPLETE.json"
        marker = json.loads(complete.read_text())
        identity = marker["identity"]
        expected = ("xgb", rank, 2000, fold, 1, 64, True)
        observed = tuple(identity[key] for key in ("method", "rank", "depth", "outer_fold", "training_replicate", "xgb_random_trials", "align_main"))
        if observed != expected:
            raise RuntimeError(f"Wrong protocol in {complete}: {observed}")
        for name in ("inner_results.json", "outer_predictions.tsv"):
            if digest(directory / name) != marker["artifacts"][name]:
                raise ValueError(f"Changed XGBoost output: {directory / name}")
        trials = json.loads((directory / "inner_results.json").read_text())
        if len(trials) != 66:
            raise RuntimeError(f"Wrong trial count in {directory}")
        predictions = directory / "outer_predictions.tsv"
        all_rows = read_tsv(predictions)
        by_rep: dict[int, dict[str, dict[str, str]]] = {}
        for row in all_rows:
            group = by_rep.setdefault(int(row["replicate"]), {})
            if row["sample_id"] in group or int(row["outer_fold"]) != fold or int(row["depth"]) != 2000:
                raise ValueError(f"Duplicate or misplaced XGBoost prediction: {row['sample_id']} in {predictions}")
            group[row["sample_id"]] = row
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
    if (len(selected) != 150 or len({row["sample_id"] for row in selected}) != 150
            or any(sum(int(row["outer_fold"]) == fold for row in selected) != 25 for fold in range(1, 7))):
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
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--check-family", action="store_true")
    args = parser.parse_args()
    result: dict[str, tuple[list[dict[str, str]], list[str], dict[str, float]]] = {}
    for rank in (("family",) if args.check_family else RANKS):
        predictions, sources = fit_rows(args.result_root, rank)
        values = metrics(predictions)
        result[rank] = predictions, sources, values
        print(f"{rank}: pooled macro F1 {values['macro_f1']:.10f}")
    if args.check_family:
        return
    table = []
    for rank in RANKS:
        row = {"method": "xgb", "rank": rank}
        row.update({name: f"{value:.6f}" for name, value in result[rank][2].items()})
        table.append(row)
    output = args.out_dir / "main_table_taxonomy_fullpluspfp_xgb64.tsv"
    with stage_report(args.out_dir, "COMPLETE.json") as stage:
        write_tsv(stage / output.name, table, list(table[0]))
        artifacts = {str(output): digest(stage / output.name)}
        for rank in RANKS:
            path = args.out_dir / f"xgb64_{rank}_oof_predictions.tsv"
            predictions = result[rank][0]
            write_tsv(stage / path.name, predictions, list(predictions[0]))
            artifacts[str(path)] = digest(stage / path.name)
        receipt = {
            "protocol": "full PlusPFP, 2 reference plus 64 random XGB trials, common six BioProject-held-out folds and 2,000 reads",
            "source_sha256": digest(Path(__file__)),
            "unit_files_sha256": {name: digest(Path(name)) for rank in RANKS for name in result[rank][1]},
            "artifacts": artifacts,
        }
        (stage / "COMPLETE.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(output)


if __name__ == "__main__":
    main()
