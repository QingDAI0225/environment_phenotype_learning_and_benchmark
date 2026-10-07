#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from method_benchmark_common import read_tsv, write_tsv


ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]
RANK_LEVELS = ["family", "genus", "species"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--transform", choices=["raw", "log1p", "clr"], default="clr")
    p.add_argument("--prevalence-min-samples", type=int, default=3)
    return p.parse_args()


def metric_rows(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, list[dict[str, object]], list[dict[str, object]]]:
    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, labels=np.arange(len(ENV_ORDER)), average="macro", zero_division=0))
    per_class = []
    for idx, label in enumerate(ENV_ORDER):
        f1 = f1_score(y_true == idx, y_pred == idx, zero_division=0)
        per_class.append({"class_label": label, "f1": f"{f1:.6f}", "support": int(np.sum(y_true == idx))})
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(ENV_ORDER)))
    confusion = []
    for i, label in enumerate(ENV_ORDER):
        row: dict[str, object] = {"true_label": label}
        for j, pred_label in enumerate(ENV_ORDER):
            row[f"pred_{pred_label}"] = int(cm[i, j])
        confusion.append(row)
    return acc, macro, per_class, confusion


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)

    all_summary_rows: list[dict[str, object]] = []
    all_per_class_rows: list[dict[str, object]] = []
    label_to_idx = {label: idx for idx, label in enumerate(ENV_ORDER)}

    for rank_level in RANK_LEVELS:
        config_dir = out_root / f"{rank_level}_level" / "environment_prediction" / "multinomial_elastic_net_nested_outerfold"
        if not config_dir.exists():
            continue

        trial_rows = []
        selected_rows = []
        prediction_rows = []
        probability_rows = []
        for path in sorted(config_dir.glob("fold_[0-9]*_trial_summary.tsv")):
            trial_rows.extend(read_tsv(path))
        for path in sorted(config_dir.glob("fold_[0-9]*_selected_summary.tsv")):
            selected_rows.extend(read_tsv(path))
        for path in sorted(config_dir.glob("fold_[0-9]*_selected_predictions.tsv")):
            prediction_rows.extend(read_tsv(path))
        for path in sorted(config_dir.glob("fold_[0-9]*_selected_prediction_probabilities.tsv")):
            probability_rows.extend(read_tsv(path))
        if not selected_rows:
            continue

        selected_rows = sorted(selected_rows, key=lambda r: int(r["fold"]))
        prediction_rows = sorted(prediction_rows, key=lambda r: (int(r["fold"]), r["biosample_accession"]))
        probability_rows = sorted(probability_rows, key=lambda r: (int(r["fold"]), r["biosample_accession"]))

        y_true = np.array([label_to_idx[row["true_label"]] for row in prediction_rows], dtype=np.int64)
        y_pred = np.array([label_to_idx[row["predicted_label"]] for row in prediction_rows], dtype=np.int64)
        pooled_acc, pooled_macro, per_class, confusion = metric_rows(y_true, y_pred)
        fold_values = [float(r["test_macro_f1"]) for r in selected_rows]
        validation_values = [float(r["validation_macro_f1_mean"]) for r in selected_rows]
        validation_losses = [float(r["validation_log_loss_mean"]) for r in selected_rows]

        summary_row = {
            "rank_level": rank_level,
            "model": "multinomial_elastic_net_nested_inner_cv",
            "selection_protocol": "per_outer_fold_nested_full_inner_cv",
            "transform": args.transform,
            "prevalence_min_samples": args.prevalence_min_samples,
            "n_folds": len(selected_rows),
            "accuracy": f"{pooled_acc:.6f}",
            "macro_f1": f"{pooled_macro:.6f}",
            "fold_macro_f1_mean": f"{float(np.mean(fold_values)):.6f}",
            "fold_macro_f1_sd": f"{float(np.std(fold_values, ddof=1)):.6f}" if len(fold_values) > 1 else "0.000000",
            "validation_macro_f1_mean": f"{float(np.mean(validation_values)):.6f}",
            "validation_macro_f1_sd": f"{float(np.std(validation_values, ddof=1)):.6f}" if len(validation_values) > 1 else "0.000000",
            "validation_log_loss_mean": f"{float(np.mean(validation_losses)):.8f}",
        }

        write_tsv(config_dir / "trial_summary_all_folds.tsv", trial_rows, list(trial_rows[0].keys()))
        write_tsv(config_dir / "fold_summary.tsv", selected_rows, list(selected_rows[0].keys()))
        write_tsv(config_dir / "selected_predictions.tsv", prediction_rows, list(prediction_rows[0].keys()))
        write_tsv(config_dir / "selected_prediction_probabilities.tsv", probability_rows, list(probability_rows[0].keys()))
        write_tsv(config_dir / "per_class_f1.tsv", per_class, ["class_label", "f1", "support"])
        write_tsv(config_dir / "confusion_matrix.tsv", confusion, ["true_label"] + [f"pred_{label}" for label in ENV_ORDER])
        write_tsv(config_dir / "environment_prediction_summary.tsv", [summary_row], list(summary_row.keys()))

        all_summary_rows.append(summary_row)
        for row in per_class:
            all_per_class_rows.append({"rank_level": rank_level, **row})

    if not all_summary_rows:
        raise RuntimeError(f"No completed nested rank-level outputs found under {out_root}")

    write_tsv(out_root / "environment_prediction_summary.tsv", all_summary_rows, list(all_summary_rows[0].keys()))
    write_tsv(out_root / "per_class_f1.tsv", all_per_class_rows, ["rank_level", "class_label", "f1", "support"])


if __name__ == "__main__":
    main()
