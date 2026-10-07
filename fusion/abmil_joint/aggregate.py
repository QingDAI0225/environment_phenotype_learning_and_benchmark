#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from common import ENVIRONMENTS, ENV_TO_INDEX, atomic_json, read_tsv, sha256_file, verify_completion, write_completion, write_tsv


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--result-root", type=Path, required=True); args = parser.parse_args()
    rows = []; fold_rows = []
    for fold in range(1, 7):
        directory = args.result_root / f"outer_fold_{fold:02d}"
        verify_completion(directory)
        rows.extend(read_tsv(directory / "outer_predictions.tsv"))
        metrics_payload = json.loads((directory / "outer_metrics.json").read_text())
        metrics = metrics_payload["selected_ensemble"]
        selected = json.loads((directory / "selected_hyperparameters.json").read_text())
        fold_rows.append({
            "outer_fold": fold, **metrics,
            "selected_estimator_family": selected["estimator_family"],
            "selected_candidate": selected["candidate_id"],
        })
    if len(rows) != 150 or len({row["sample_id"] for row in rows}) != 150:
        raise RuntimeError("Expected exactly one outer-test prediction for each of 150 samples")
    labels = np.asarray([ENV_TO_INDEX[row["true_label"]] for row in rows])
    probabilities = np.asarray([[float(row[f"prob_{env}"]) for env in ENVIRONMENTS] for row in rows])
    probabilities /= probabilities.sum(1, keepdims=True); predicted = probabilities.argmax(1)
    seed_names = sorted({key.split("_prob_")[0] for key in rows[0] if key.startswith("seed_")})
    cumulative = []
    seed_probability_arrays = [
        np.asarray([[float(row[f"{seed_name}_prob_{env}"]) for env in ENVIRONMENTS] for row in rows])
        for seed_name in seed_names
    ]
    for count in range(1, len(seed_probability_arrays) + 1):
        current = np.mean(seed_probability_arrays[:count], axis=0); current /= current.sum(1, keepdims=True)
        current_prediction = current.argmax(1)
        cumulative.append({"n_seeds": count,
                           "accuracy": float(accuracy_score(labels, current_prediction)),
                           "macro_f1": float(f1_score(labels, current_prediction, average="macro", zero_division=0)),
                           "macro_auroc": float(roc_auc_score(labels, current, multi_class="ovr", average="macro")),
                           "log_loss": float(log_loss(labels, current, labels=np.arange(5)))})
    overall = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "macro_auroc": float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")),
        "log_loss": float(log_loss(labels, probabilities, labels=np.arange(5))),
        "cumulative_seed_ensembles": cumulative,
        "selected_estimator_family_by_outer_fold": {
            str(row["outer_fold"]): row["selected_estimator_family"] for row in fold_rows
        },
    }
    output = args.result_root / "aggregate"; output.mkdir(parents=True, exist_ok=True)
    identity = {"run_manifest_sha256": sha256_file(args.result_root / "run_manifest.json"),
                "outer_complete_sha256": {f"outer_fold_{fold:02d}": sha256_file(args.result_root / f"outer_fold_{fold:02d}" / "COMPLETE.json") for fold in range(1, 7)}}
    if (output / "COMPLETE.json").exists():
        verify_completion(output, identity)
        print(f"[SKIP] verified aggregate: {output}")
        return
    write_tsv(output / "outer_predictions.tsv", rows); write_tsv(output / "outer_fold_metrics.tsv", fold_rows)
    atomic_json(output / "overall_metrics.json", overall)
    write_completion(output, identity, [output / "outer_predictions.tsv", output / "outer_fold_metrics.tsv", output / "overall_metrics.json"])
    print(json.dumps(overall, sort_keys=True))


if __name__ == "__main__": main()
