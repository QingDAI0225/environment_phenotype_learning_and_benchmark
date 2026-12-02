#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kmeans_xgb.shared.method_benchmark_common import read_tsv, write_tsv
from shared.staged_output import stage_report


ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=np.arange(len(ENV_ORDER)), average="macro", zero_division=0))


def heldout_samples():
    folds = defaultdict(dict)
    for row in read_tsv(ROOT / "metadata/core_project_nested_splits.tsv"):
        if row["split_role"] == "outer_test":
            folds[int(row["outer_fold"])][row["biosample_accession"]] = row["environment"]
    return dict(folds)


def read_fold(out_root, fold, expected):
    directory = out_root / f"outer_fold_{fold:02d}"
    summary = read_tsv(directory / f"fold_{fold}_selected_summary.tsv")
    predictions = read_tsv(directory / "predictions.tsv")
    if (len(summary) != 1 or summary[0].get("fold") != str(fold)
            or any(value in ("", None) for value in summary[0].values())):
        raise ValueError(f"Invalid selection summary for fold {fold}")
    validate_fold_predictions(predictions, fold, expected)
    return summary[0], predictions


def validate_fold_predictions(predictions, fold, expected):
    samples = {row.get("biosample_accession") for row in predictions}
    if samples != expected.keys() or len(predictions) != len(expected):
        raise ValueError(f"Fold {fold} requires one prediction for each of its {len(expected)} held-out BioSamples")
    for row in predictions:
        sample = row["biosample_accession"]
        if (row.get("outer_fold") != str(fold) or row.get("true_label") != expected[sample]
                or row.get("predicted_label") not in ENV_ORDER
                or not all(row.get(f"prob_{label}") for label in ENV_ORDER)):
            raise ValueError(f"Invalid prediction in fold {fold} for {sample}")
        probabilities = np.array([float(row[f"prob_{label}"]) for label in ENV_ORDER])
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any() or not np.isclose(probabilities.sum(), 1, rtol=0, atol=1e-6)
                or row["predicted_label"] != ENV_ORDER[probabilities.argmax()]):
            raise ValueError(f"Inconsistent probabilities in fold {fold} for {sample}")


def candidate_search(path, fold):
    rows = read_tsv(path)
    if not rows:
        raise ValueError(f"Empty candidate search in {path}")
    grid = {}
    for row in rows:
        key = (row["candidate_family"], int(row["k"]), row["trial_id"])
        if int(row["outer_fold"]) != fold or key in grid:
            raise ValueError(f"Misplaced or duplicate candidate trial in {path}: {key}")
        grid[key] = (row["tag"], int(row["feature_dim"]), int(row["inner_cv_folds"]),
                     int(row["n_estimators"]), int(row["max_depth"]),
                     *(float(row[name]) for name in ("learning_rate", "subsample", "colsample_bytree",
                                                     "min_child_weight", "reg_lambda", "reg_alpha", "gamma")),
                     row.get("seed"))
    return grid


def read_all_folds(out_root, expected):
    fold_summary_rows = []
    prediction_rows = []
    searches = []
    sources = []
    with ExitStack() as locks:
        for fold, samples in sorted(expected.items()):
            directory = out_root / f"outer_fold_{fold:02d}"
            # Fold writers publish their files under an exclusive directory lock.
            fd = os.open(directory, os.O_RDONLY)
            locks.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_SH)
            summary, predictions = read_fold(out_root, fold, samples)
            receipt = directory / "search_inputs.json"
            if receipt.is_file():
                search = json.loads(receipt.read_text())["search"]
                if not isinstance(search, dict) or not search:
                    raise ValueError(f"Missing search settings in {receipt}")
                searches.append(("settings", search))
            else:
                receipt = directory / "candidate_fullcv.tsv"
                if not receipt.is_file():
                    raise ValueError(f"Cannot verify the six folds: missing candidate search in {directory}")
                searches.append(("candidate trials", candidate_search(receipt, fold)))
            fold_summary_rows.append(summary)
            prediction_rows.extend(predictions)
            sources.extend([directory / "predictions.tsv", directory / f"fold_{fold}_selected_summary.tsv"])
            sources.append(receipt)
    for fold, search in zip(sorted(expected), searches):
        if search != searches[0]:
            raise ValueError(f"The six folds must use the same candidate search. "
                             f"Recorded search evidence differs between folds {min(expected)} and {fold}.")
    return fold_summary_rows, prediction_rows, sources


def read_oof_predictions(out_root):
    expected = heldout_samples()
    directories = {p.name for p in out_root.glob("outer_fold_[0-9][0-9]")}
    if directories:
        required = {f"outer_fold_{fold:02d}" for fold in expected}
        if directories != required:
            raise ValueError(f"Incomplete K-means + XGBoost fold set in {out_root}: "
                             f"missing {sorted(required - directories)}, unexpected {sorted(directories - required)}")
        _, predictions, sources = read_all_folds(out_root, expected)
        return predictions, sources

    path = out_root / "predictions.tsv"
    predictions = read_tsv(path)
    by_fold = defaultdict(list)
    for row in predictions:
        by_fold[int(row["outer_fold"])].append(row)
    if by_fold.keys() != expected.keys():
        raise ValueError(f"Expected the six held-out folds in {path}")
    for fold, samples in expected.items():
        validate_fold_predictions(by_fold[fold], fold, samples)
    return predictions, [path]


def aggregate(out_root):
    fold_summary_rows, prediction_rows, _ = read_all_folds(out_root, heldout_samples())
    with stage_report(out_root, "environment_prediction_summary.tsv") as stage:
        write_summary(stage, fold_summary_rows, prediction_rows)


def write_summary(out_root, fold_summary_rows, prediction_rows):
    label_to_idx = {label: idx for idx, label in enumerate(ENV_ORDER)}
    write_tsv(
        out_root / "fold_summary.tsv",
        fold_summary_rows,
        [
            "fold",
            "model",
            "selection_protocol",
            "candidate_family",
            "k",
            "feature_dim",
            "selected_trial_id",
            "selected_tag",
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "reg_lambda",
            "reg_alpha",
            "gamma",
            "validation_macro_f1_mean",
            "validation_macro_f1_sd",
            "validation_logloss_mean",
            "test_accuracy",
            "test_macro_f1",
            "heldout_projects",
        ],
    )
    write_tsv(
        out_root / "predictions.tsv",
        prediction_rows,
        [
            "outer_fold",
            "candidate_family",
            "k",
            "trial_id",
            "tag",
            "environment",
            "benchmark_project_id",
            "biosample_accession",
            "run_accession",
            "true_label",
            "predicted_label",
            "correct",
        ] + [f"prob_{label}" for label in ENV_ORDER],
    )

    y_true = np.array([label_to_idx[row["true_label"]] for row in prediction_rows], dtype=np.int64)
    y_pred = np.array([label_to_idx[row["predicted_label"]] for row in prediction_rows], dtype=np.int64)
    fold_macros = [float(row["test_macro_f1"]) for row in fold_summary_rows]
    selected_counter = Counter((row["candidate_family"], int(row["k"])) for row in fold_summary_rows)
    summary_row = {
        "model": "kmeans_centroid_xgb_nested_inner_cv",
        "selection_protocol": "per_outer_fold_nested_inner_cv",
        "n_outer_folds": len(fold_summary_rows),
        "accuracy": f"{float(accuracy_score(y_true, y_pred)):.6f}",
        "macro_f1": f"{macro_f1(y_true, y_pred):.6f}",
        "fold_macro_f1_mean": f"{float(np.mean(fold_macros)):.6f}",
        "fold_macro_f1_sd": f"{float(np.std(fold_macros, ddof=1)) if len(fold_macros) > 1 else 0.0:.6f}",
        "selected_candidate_counts": json.dumps(
            {f"{family}_k{k}": count for (family, k), count in sorted(selected_counter.items())},
            sort_keys=True,
            separators=(",", ":"),
        ),
    }
    write_tsv(
        out_root / "environment_prediction_summary.tsv",
        [summary_row],
        [
            "model",
            "selection_protocol",
            "n_outer_folds",
            "accuracy",
            "macro_f1",
            "fold_macro_f1_mean",
            "fold_macro_f1_sd",
            "selected_candidate_counts",
        ],
    )


def main():
    aggregate(Path(parse_args().out_dir))


if __name__ == "__main__":
    main()
