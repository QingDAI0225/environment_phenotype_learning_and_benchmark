#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from method_benchmark_common import read_tsv, write_tsv


ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=np.arange(len(ENV_ORDER)), average="macro", zero_division=0))


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    label_to_idx = {label: idx for idx, label in enumerate(ENV_ORDER)}

    fold_summary_rows = []
    prediction_rows = []
    for fold_dir in sorted(out_root.glob("outer_fold_*")):
        selected_paths = sorted(fold_dir.glob("fold_*_selected_summary.tsv"))
        if len(selected_paths) != 1:
            raise RuntimeError(f"Expected one selected summary in {fold_dir}, saw {len(selected_paths)}")
        fold_summary_rows.extend(read_tsv(selected_paths[0]))
        pred_path = fold_dir / "predictions.tsv"
        if not pred_path.exists():
            raise RuntimeError(f"Missing predictions: {pred_path}")
        prediction_rows.extend(read_tsv(pred_path))

    if not fold_summary_rows:
        raise RuntimeError(f"No fold summaries found under {out_root}")

    fold_summary_rows = sorted(fold_summary_rows, key=lambda row: int(row["fold"]))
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


if __name__ == "__main__":
    main()
