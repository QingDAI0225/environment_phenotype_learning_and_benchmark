#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "taxonomy_attention_mil"))

from io_utils import read_tsv, sha256_file, stable_seed, write_json_immutable, write_tsv_immutable  # noqa: E402
from workflow import load_run  # noqa: E402
from splits import (  # noqa: E402
    outer_train_ids,
    rows_for_ids,
    split_sample_ids,
    validate_sample_mapping,
)
from run_nested_cv import (  # noqa: E402
    Candidate,
    ENVIRONMENTS,
    build_vocabulary,
    load_samples,
    make_bags,
    metrics,
    predict,
    train_candidate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def selected_task(path: Path, task_id: int) -> dict[str, str]:
    rows = read_tsv(path)
    matches = [row for row in rows if int(row["task_id"]) == task_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one task_id={task_id}, observed {len(matches)}")
    return matches[0]


def taxonomy_args(device: str) -> SimpleNamespace:
    return SimpleNamespace(
        batch_size=16,
        early_stopping_patience=20,
        min_epochs_before_selection=15,
        min_epochs_before_stop=25,
        selection_smoothing_window=5,
        device=device,
    )


def taxonomy_candidate(payload: dict[str, object]) -> Candidate:
    return Candidate(
        candidate_id="optuna_candidate",
        prevalence_min_samples=int(payload["prevalence_min_samples"]),
        embedding_dim=int(payload["embedding_dim"]),
        attention_hidden_dim=int(payload["attention_hidden_dim"]),
        attention_type=str(payload["attention_type"]),
        classifier_head_type=str(payload["classifier_head_type"]),
        classifier_hidden_dim=int(payload["classifier_hidden_dim"]),
        dropout=float(payload["dropout"]),
        learning_rate=float(payload["learning_rate"]),
        weight_decay=float(payload["weight_decay"]),
        training_epochs=int(payload["training_epochs"]),
    )


def taxonomy_validation(
    run: dict[str, object], task: dict[str, str], output_dir: Path, device: torch.device
) -> dict[str, object]:
    samples = load_samples(
        Path(str(run["metadata"])),
        Path(str(run["taxonomy"]["reports_dir"])),
    )
    split_manifest = read_tsv(Path(str(run["split_manifest"])))
    validate_sample_mapping(samples, split_manifest)
    candidate = taxonomy_candidate(json.loads(task["candidate_json"]))
    seed = int(task["seed"])
    rows: list[dict[str, object]] = []
    for inner_fold in range(1, 6):
        train_rows = rows_for_ids(
            samples,
            split_sample_ids(split_manifest, int(run["outer_fold"]), inner_fold, "inner_train"),
        )
        eval_rows = rows_for_ids(
            samples,
            split_sample_ids(
                split_manifest, int(run["outer_fold"]), inner_fold, "inner_validation"
            ),
        )
        vocabulary, _ = build_vocabulary(train_rows, 1)
        train_bags = make_bags(train_rows, vocabulary)
        eval_bags = make_bags(eval_rows, vocabulary)
        resolved_seed = stable_seed(
            "environment_taxonomy_optuna_inner",
            run["outer_fold"],
            inner_fold,
            seed,
        )
        _, probabilities, train_info = train_candidate(
            train_bags,
            eval_bags,
            candidate,
            resolved_seed,
            taxonomy_args(str(device)),
            device,
        )
        labels = np.asarray([bag["label"] for bag in eval_bags])
        rows.append({
            "inner_fold": inner_fold,
            "seed_index": task["seed_index"],
            "resolved_seed": resolved_seed,
            "best_epoch": train_info["best_epoch"],
            "vocabulary_size": len(vocabulary),
            **metrics(labels, probabilities),
        })
    write_tsv_immutable(output_dir / "inner_fold_metrics.tsv", rows)
    return {
        "stage": task["stage"],
        "trial_number": int(task["trial_number"]),
        "seed_index": int(task["seed_index"]),
        "mean_macro_f1": float(np.mean([float(row["macro_f1"]) for row in rows])),
        "mean_log_loss": float(np.mean([float(row["log_loss"]) for row in rows])),
        "mean_best_epoch": float(np.mean([int(row["best_epoch"]) for row in rows])),
    }


def taxonomy_final(
    run: dict[str, object], task: dict[str, str], output_dir: Path, device: torch.device
) -> dict[str, object]:
    samples = load_samples(
        Path(str(run["metadata"])),
        Path(str(run["taxonomy"]["reports_dir"])),
    )
    split_manifest = read_tsv(Path(str(run["split_manifest"])))
    validate_sample_mapping(samples, split_manifest)
    outer_train = rows_for_ids(
        samples, outer_train_ids(split_manifest, int(run["outer_fold"]))
    )
    outer_test = rows_for_ids(
        samples,
        split_sample_ids(split_manifest, int(run["outer_fold"]), 0, "outer_test"),
    )
    candidate = taxonomy_candidate(json.loads(task["candidate_json"]))
    vocabulary, names = build_vocabulary(outer_train, 1)
    train_bags = make_bags(outer_train, vocabulary)
    test_bags = make_bags(outer_test, vocabulary)
    all_bags = make_bags(outer_train + outer_test, vocabulary)
    resolved_seed = stable_seed(
        "environment_taxonomy_optuna_outer_refit",
        run["outer_fold"],
        int(task["seed"]),
    )
    model, probabilities, _ = train_candidate(
        train_bags,
        test_bags,
        candidate,
        resolved_seed,
        taxonomy_args(str(device)),
        device,
        select_checkpoint=False,
        fixed_epochs=int(task["selected_refit_epoch"]),
    )
    model_path = output_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "candidate": json.loads(task["candidate_json"]),
            "vocabulary": vocabulary,
            "taxon_names": names,
            "seed": resolved_seed,
            "refit_epoch": int(task["selected_refit_epoch"]),
        },
        model_path,
    )
    prediction_rows = []
    for bag, probability in zip(test_bags, probabilities, strict=True):
        row = bag["row"]
        prediction_rows.append({
            "sample_id": row["biosample_accession"],
            "true_label": row["environment"],
            "predicted_label": ENVIRONMENTS[int(probability.argmax())],
            **{
                f"prob_{environment}": float(probability[index])
                for index, environment in enumerate(ENVIRONMENTS)
            },
        })
    write_tsv_immutable(output_dir / "outer_predictions.tsv", prediction_rows)

    _, attentions = predict(model, all_bags, device)
    test_ids = {str(row["biosample_accession"]) for row in outer_test}
    diagnostic_rows = []
    high_rows = []
    for bag, weights in zip(all_bags, attentions, strict=True):
        row = bag["row"]
        weights = np.asarray(weights, dtype=np.float64)
        order = np.argsort(-weights)
        entropy = float(-(weights * np.log(np.clip(weights, 1e-300, 1.0))).sum())
        diagnostic_rows.append({
            "sample_id": row["biosample_accession"],
            "environment": row["environment"],
            "split_role": "outer_test" if row["biosample_accession"] in test_ids else "outer_train",
            "n_instances": len(weights),
            "attention_entropy": entropy,
            "attention_perplexity": float(np.exp(entropy)),
            "n_eff_inverse_simpson": float(1.0 / np.square(weights).sum()),
            "top1_attention_mass": float(weights[order[:1]].sum()),
            "top5_attention_mass": float(weights[order[:5]].sum()),
        })
        for rank, index in enumerate(order[:20], start=1):
            token = bag["tokens"][int(index)]
            high_rows.append({
                "sample_id": row["biosample_accession"],
                "environment": row["environment"],
                "split_role": "outer_test" if row["biosample_accession"] in test_ids else "outer_train",
                "attention_rank": rank,
                "taxid": token,
                "taxon_name": names[token],
                "read_count": int(bag["counts"][int(index)]),
                "attention": float(weights[int(index)]),
            })
    write_tsv_immutable(output_dir / "attention_diagnostics.tsv", diagnostic_rows)
    write_tsv_immutable(output_dir / "high_attention_taxa.tsv", high_rows)
    result = metrics(
        np.asarray([bag["label"] for bag in test_bags]), probabilities
    )
    return {
        "stage": "final",
        "trial_number": int(task["trial_number"]),
        "seed_index": int(task["seed_index"]),
        "resolved_seed": resolved_seed,
        "model_sha256": sha256_file(model_path),
        **result,
    }


def embedding_command(
    run: dict[str, object], task: dict[str, str], output_dir: Path, device: str
) -> list[str]:
    candidate = json.loads(task["candidate_json"])
    run_index = str(run["embedding"]["run_index"])
    stage = "final" if task["stage"] == "final" else "full"
    command = [
        sys.executable,
        str(ROOT / "attention_mil" / "run_nested_racing_trial.py"),
        "--stage", stage,
        "--run-index", run_index,
        "--split-manifest", str(run["split_manifest"]),
        "--embedding-asset-manifest", str(run["embedding"]["asset_manifest"]),
        "--out-dir", str(output_dir),
        "--task-id", f"optuna_{task['trial_number']}_seed{task['seed_index']}",
        "--trial-id", f"optuna_{task['trial_number']}",
        "--source-trial-id", f"optuna_{task['trial_number']}",
        "--candidate-rank", "1",
        "--optuna-number", task["trial_number"],
        "--round-id", "direct_inner5_optuna",
        "--outer-fold-id", str(run["outer_fold"]),
        "--dataset-name", "benchmark5env",
        "--input-manifest-path", run_index,
        "--split-file-path", str(run["split_manifest"]),
        "--embedding-path", "manifest_paths",
        "--embedding-tag", "frag4000_reads2000_benchmark5env",
        "--seed", task["seed"],
        "--data-seed", str(run["primary_seed"]),
        "--path-column", "embedding_path_l20_frag4000",
        "--layer-label", "L20",
        "--reads-per-biosample", "2000",
        "--embedding-mode", "shift0",
        "--pca-dim", str(candidate["pca_dim"]),
        "--standardize-input",
        "--pooling-type", str(candidate["pooling_type"]),
        "--encoder-hidden-dim", str(candidate["encoder_hidden_dim"]),
        "--encoder-num-layers", str(candidate["encoder_num_layers"]),
        "--encoder-residual-mode", str(candidate["encoder_residual_mode"]),
        "--encoder-layer-norm", str(candidate["encoder_layer_norm"]).lower(),
        "--attention-hidden-dim", str(candidate["attention_hidden_dim"]),
        "--classifier-hidden-dim", str(candidate["classifier_hidden_dim"]),
        "--classifier-head-type", str(candidate["classifier_head_type"]),
        "--context-conditioning", "none",
        "--context-hidden-dim", "128",
        "--dropout", str(candidate["dropout"]),
        "--epochs", str(candidate["training_epochs"]),
        "--early-stopping-patience", "20",
        "--min-epochs-before-selection", "15",
        "--min-epochs-before-stop", "25",
        "--selection-smoothing-window", "5",
        "--lr", str(candidate["learning_rate"]),
        "--weight-decay", str(candidate["weight_decay"]),
        "--batch-size-bags", "8",
        "--device", device,
    ]
    if stage == "final":
        command.extend(["--selected-refit-epoch", task["selected_refit_epoch"]])
    return command


def embedding_unit(
    run: dict[str, object], task: dict[str, str], output_dir: Path, device: str
) -> dict[str, object]:
    env = os.environ.copy()
    python_paths = [str(ROOT), str(ROOT / "shared")]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(python_paths)
    subprocess.run(embedding_command(run, task, output_dir, device), check=True, env=env)
    if task["stage"] == "final":
        source = read_tsv(output_dir / "prediction_probabilities.tsv")
        rows = [
            {
                "sample_id": row["biosample_accession"],
                "true_label": row["true_label"],
                "predicted_label": row["predicted_label"],
                **{key: value for key, value in row.items() if key.startswith("prob_")},
            }
            for row in source
        ]
        write_tsv_immutable(output_dir / "outer_predictions.tsv", rows)
        outer_metric = metrics(
            np.asarray([ENVIRONMENTS.index(row["true_label"]) for row in rows]),
            np.asarray(
                [
                    [float(row[f"prob_{environment}"]) for environment in ENVIRONMENTS]
                    for row in rows
                ]
            ),
        )
        return {
            "stage": "final",
            "trial_number": int(task["trial_number"]),
            "seed_index": int(task["seed_index"]),
            "model_sha256": sha256_file(output_dir / "model.pt"),
            **outer_metric,
        }
    source = read_tsv(output_dir / "inner_fold_summary.tsv")
    rows = [
        {
            "inner_fold": row["inner_fold_id"],
            "seed_index": task["seed_index"],
            "resolved_seed": row["fold_seed"],
            "best_epoch": row["best_epoch"],
            "macro_f1": row["validation_macro_f1"],
            "log_loss": row["validation_log_loss"],
        }
        for row in source
    ]
    write_tsv_immutable(output_dir / "inner_fold_metrics.tsv", rows)
    return {
        "stage": task["stage"],
        "trial_number": int(task["trial_number"]),
        "seed_index": int(task["seed_index"]),
        "mean_macro_f1": float(np.mean([float(row["macro_f1"]) for row in rows])),
        "mean_log_loss": float(np.mean([float(row["log_loss"]) for row in rows])),
        "mean_best_epoch": float(np.mean([int(row["best_epoch"]) for row in rows])),
    }


def main() -> None:
    args = parse_args()
    run = load_run(args.run_dir)
    task = selected_task(args.task_manifest, args.task_id)
    output_dir = Path(task["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    complete_path = output_dir / "COMPLETE.json"
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text())
        if complete["task_manifest_sha256"] != sha256_file(args.task_manifest):
            raise RuntimeError(f"Completed unit task identity mismatch: {output_dir}")
        if complete["summary_sha256"] != sha256_file(output_dir / "summary.json"):
            raise RuntimeError(f"Completed unit summary mismatch: {output_dir}")
        for name, expected in complete["artifacts"].items():
            artifact = output_dir / name
            if not artifact.is_file() or sha256_file(artifact) != expected:
                raise RuntimeError(f"Completed unit artifact mismatch: {artifact}")
        print(f"[SKIP] {output_dir}")
        return
    requested = args.device
    device_name = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if device_name == "auto":
        device_name = "cpu"
    if run["modality"] == "taxonomy":
        device = torch.device(device_name)
        summary = (
            taxonomy_final(run, task, output_dir, device)
            if task["stage"] == "final"
            else taxonomy_validation(run, task, output_dir, device)
        )
    else:
        summary = embedding_unit(run, task, output_dir, device_name)
    summary.update(
        {
            "candidate": json.loads(task["candidate_json"]),
            "task_manifest_sha256": sha256_file(args.task_manifest),
            "run_manifest_sha256": sha256_file(args.run_dir / "run_manifest.json"),
        }
    )
    write_json_immutable(output_dir / "summary.json", summary)
    artifacts = {
        path.name: sha256_file(path)
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name not in {"COMPLETE.json"}
    }
    write_json_immutable(
        complete_path,
        {
            "schema_version": 1,
            "task_manifest_sha256": sha256_file(args.task_manifest),
            "summary_sha256": sha256_file(output_dir / "summary.json"),
            "artifacts": artifacts,
        },
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
