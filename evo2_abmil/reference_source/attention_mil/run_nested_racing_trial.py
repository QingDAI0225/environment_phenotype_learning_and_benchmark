#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from flexible_encoder_model import FlexibleEncoderAttentionMIL  # noqa: E402
from method_benchmark_common import (  # noqa: E402
    load_core_rows,
    load_matrix_and_metadata,
    make_folds,
    read_tsv,
    write_tsv,
)
from run_read_level_inference import (  # noqa: E402
    ENV_ORDER,
    apply_read_space,
    build_bag_inputs,
    choose_device,
    choose_validation_projects,
    evaluate_bags,
    fit_read_space,
    metric_rows,
    score_bags,
    seed_everything,
    train_fixed_epochs,
    train_fold_model,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["screen", "full", "final"])
    parser.add_argument("--run-index", required=True)
    parser.add_argument("--split-manifest", default="")
    parser.add_argument("--embedding-asset-manifest", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--source-trial-id", required=True)
    parser.add_argument("--candidate-rank", type=int, required=True)
    parser.add_argument("--optuna-number", type=int, required=True)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--outer-fold-id", type=int, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--input-manifest-path", required=True)
    parser.add_argument("--split-file-path", required=True)
    parser.add_argument("--embedding-path", required=True)
    parser.add_argument("--embedding-tag", required=True)
    parser.add_argument("--pca-tag", default="")
    parser.add_argument("--pca-model-path", default="")
    parser.add_argument("--code-git-commit", default="")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help="Optional fixed read-selection seed, independent of the training seed.",
    )
    parser.add_argument("--path-column", default="embedding_path_l20_frag4000")
    parser.add_argument("--layer-label", default="L20")
    parser.add_argument("--reads-per-biosample", type=int, default=2000)
    parser.add_argument("--embedding-mode", default="shift0", choices=["shift0", "shift0_rc", "shift0_rc_minmax", "rc_only"])
    parser.add_argument("--pca-dim", type=int, default=256)
    parser.add_argument("--standardize-input", action="store_true")
    parser.add_argument("--pooling-type", choices=["attention", "attention_gated", "mean", "max"], default="attention")
    parser.add_argument("--encoder-hidden-dim", type=int, required=True)
    parser.add_argument("--encoder-num-layers", type=int, required=True)
    parser.add_argument("--encoder-residual-mode", choices=["none", "residual"], default="none")
    parser.add_argument("--encoder-layer-norm", choices=["false", "true"], default="false")
    parser.add_argument("--attention-hidden-dim", type=int, required=True)
    parser.add_argument("--classifier-hidden-dim", type=int, required=True)
    parser.add_argument("--classifier-head-type", choices=["linear", "mlp", "residual"], required=True)
    parser.add_argument("--context-conditioning", choices=["none", "film"], default="none")
    parser.add_argument("--context-hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--early-stopping-patience", type=int, required=True)
    parser.add_argument("--min-epochs-before-selection", type=int, required=True)
    parser.add_argument("--min-epochs-before-stop", type=int, required=True)
    parser.add_argument("--selection-smoothing-window", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--batch-size-bags", type=int, required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--export-top-k-reads", type=int, default=20)
    parser.add_argument("--selected-refit-epoch", type=int, default=0)
    return parser.parse_args()


def make_model(args: argparse.Namespace, input_dim: int) -> FlexibleEncoderAttentionMIL:
    return FlexibleEncoderAttentionMIL(
        input_dim=input_dim,
        pooling_type=args.pooling_type,
        encoder_hidden_dim=args.encoder_hidden_dim,
        encoder_num_layers=args.encoder_num_layers,
        encoder_residual_mode=args.encoder_residual_mode,
        encoder_layer_norm=args.encoder_layer_norm,
        attention_hidden_dim=args.attention_hidden_dim,
        classifier_hidden_dim=args.classifier_hidden_dim,
        classifier_head_type=args.classifier_head_type,
        context_conditioning=args.context_conditioning,
        context_hidden_dim=args.context_hidden_dim,
        n_classes=len(ENV_ORDER),
        dropout=args.dropout,
        score_feat_dim=0,
    )


def build_model_name(args: argparse.Namespace, effective_input_dim: int) -> str:
    head_tag = args.classifier_head_type
    if head_tag in {"mlp", "residual"}:
        head_tag = f"{head_tag}{args.classifier_hidden_dim}"
    return (
        f"{args.pooling_type}_mil"
        f"_enc{args.encoder_hidden_dim}x{args.encoder_num_layers}"
        f"_{args.encoder_residual_mode}"
        f"_ln{args.encoder_layer_norm}"
        f"_attn{args.attention_hidden_dim}"
        f"_clf{head_tag}"
        f"_ctx{args.context_conditioning}"
        f"_pca{effective_input_dim}"
    )


def top2_from_probs(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-probs, axis=1)
    return order[:, 0].astype(np.int64), order[:, 1].astype(np.int64)


def json_dumps_sorted(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def make_project_heldout_folds(sample_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    projects_by_env: dict[str, list[str]] = defaultdict(list)
    for row in sample_rows:
        projects_by_env[row["environment"]].append(row["benchmark_project_id"])
    project_lists = {env: sorted(set(projects)) for env, projects in projects_by_env.items()}
    counts = {env: len(projects) for env, projects in project_lists.items()}
    unique_counts = sorted(set(counts.values()))
    if len(unique_counts) != 1:
        raise RuntimeError(f"inconsistent project counts across environments: {counts}")
    n_folds = unique_counts[0]
    return [{"fold": i + 1, "heldout": {env: project_lists[env][i] for env in sorted(project_lists)}} for i in range(n_folds)]


def select_indices(meta_rows: list[dict[str, str]], biosamples: set[str]) -> np.ndarray:
    return np.array([idx for idx, row in enumerate(meta_rows) if row["biosample_accession"] in biosamples], dtype=np.int64)


def resolve_outer_fold(biosample_rows: list[dict[str, str]], outer_fold_id: int) -> tuple[dict[str, object], list[dict[str, str]], list[dict[str, str]]]:
    selected = [fold for fold in make_folds(biosample_rows) if int(fold["fold"]) == int(outer_fold_id)]
    if len(selected) != 1:
        raise RuntimeError(f"outer fold {outer_fold_id} not found")
    outer_fold = selected[0]
    heldout = outer_fold["heldout"]
    outer_train_samples = [row for row in biosample_rows if row["benchmark_project_id"] != heldout[row["environment"]]]
    outer_test_samples = [row for row in biosample_rows if row["benchmark_project_id"] == heldout[row["environment"]]]
    return outer_fold, outer_train_samples, outer_test_samples


def load_canonical_partitions(
    args: argparse.Namespace, biosample_rows: list[dict[str, str]]
) -> tuple[dict[str, object], list[dict[str, str]], list[dict[str, str]], list[tuple[int, list[dict[str, str]], list[dict[str, str]], dict[str, str]]]]:
    if not args.split_manifest:
        outer_fold, outer_train, outer_test = resolve_outer_fold(biosample_rows, args.outer_fold_id)
        folds = []
        for fold in make_project_heldout_folds(outer_train):
            heldout = fold["heldout"]
            train = [row for row in outer_train if row["benchmark_project_id"] != heldout[row["environment"]]]
            validation = [row for row in outer_train if row["benchmark_project_id"] == heldout[row["environment"]]]
            folds.append((int(fold["fold"]), train, validation, heldout))
        return outer_fold, outer_train, outer_test, folds
    from environment_attention_optuna.splits import (  # noqa: PLC0415
        outer_train_ids,
        rows_for_ids,
        split_sample_ids,
        validate_sample_mapping,
    )
    split_rows = read_tsv(Path(args.split_manifest))
    validate_sample_mapping(biosample_rows, split_rows)
    outer_test = rows_for_ids(
        biosample_rows, split_sample_ids(split_rows, args.outer_fold_id, 0, "outer_test")
    )
    outer_train = rows_for_ids(biosample_rows, outer_train_ids(split_rows, args.outer_fold_id))
    heldout = {row["environment"]: row["benchmark_project_id"] for row in outer_test}
    folds = []
    for inner_fold in range(1, 6):
        train = rows_for_ids(
            biosample_rows,
            split_sample_ids(split_rows, args.outer_fold_id, inner_fold, "inner_train"),
        )
        validation = rows_for_ids(
            biosample_rows,
            split_sample_ids(split_rows, args.outer_fold_id, inner_fold, "inner_validation"),
        )
        inner_heldout = {row["environment"]: row["benchmark_project_id"] for row in validation}
        folds.append((inner_fold, train, validation, inner_heldout))
    return {"fold": args.outer_fold_id, "heldout": heldout}, outer_train, outer_test, folds


def write_common_summary(args: argparse.Namespace, out_root: Path, summary_row: dict[str, object]) -> None:
    write_tsv(out_root / "environment_prediction_summary.tsv", [summary_row], list(summary_row.keys()))


def run_screen(args: argparse.Namespace, matrix: np.ndarray, meta_rows: list[dict[str, str]], biosample_rows: list[dict[str, str]], out_root: Path, label_to_idx: dict[str, int], device: str) -> None:
    if args.split_manifest:
        outer_fold, outer_train_samples, _, inner_folds = load_canonical_partitions(
            args, biosample_rows
        )
        _, train_samples, val_samples, val_projects = inner_folds[0]
    else:
        outer_fold, outer_train_samples, _ = resolve_outer_fold(biosample_rows, args.outer_fold_id)
        val_projects = choose_validation_projects(outer_train_samples, args.seed + args.outer_fold_id)
        train_samples = [row for row in outer_train_samples if row["benchmark_project_id"] != val_projects[row["environment"]]]
        val_samples = [row for row in outer_train_samples if row["benchmark_project_id"] == val_projects[row["environment"]]]
    heldout = outer_fold["heldout"]
    train_bios = {row["biosample_accession"] for row in train_samples}
    val_bios = {row["biosample_accession"] for row in val_samples}
    train_idx = select_indices(meta_rows, train_bios)
    val_idx = select_indices(meta_rows, val_bios)
    train_x_raw = matrix[train_idx]
    val_x_raw = matrix[val_idx]
    train_meta = [meta_rows[int(i)] for i in train_idx.tolist()]
    val_meta = [meta_rows[int(i)] for i in val_idx.tolist()]
    train_x, transform_meta = fit_read_space(train_x_raw, args.pca_dim, args.standardize_input)
    val_x = apply_read_space(val_x_raw, transform_meta)
    _, train_bags, _, train_sample_meta, _ = build_bag_inputs(train_x, train_meta)
    _, val_bags, _, val_sample_meta, _ = build_bag_inputs(val_x, val_meta)
    train_y = np.array([label_to_idx[row["environment"]] for row in train_sample_meta], dtype=np.int64)
    val_y = np.array([label_to_idx[row["environment"]] for row in val_sample_meta], dtype=np.int64)
    fold_seed = args.seed + args.outer_fold_id
    seed_everything(fold_seed)
    model = make_model(args, int(train_x.shape[1]))
    train_info = train_fold_model(
        model=model,
        train_bags=train_bags,
        train_score_feats=None,
        train_labels=train_y,
        val_bags=val_bags,
        val_score_feats=None,
        val_labels=val_y,
        epochs=args.epochs,
        batch_size=args.batch_size_bags,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.early_stopping_patience,
        min_epochs_before_selection=args.min_epochs_before_selection,
        min_epochs_before_stop=args.min_epochs_before_stop,
        selection_smoothing_window=args.selection_smoothing_window,
        device=device,
        seed=fold_seed,
    )
    write_tsv(out_root / "training_history.tsv", train_info["history_rows"], ["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "selection_val_loss", "selection_val_macro_f1"])
    summary_row = {
        "trial_id": args.trial_id,
        "source_trial_id": args.source_trial_id,
        "candidate_rank": args.candidate_rank,
        "optuna_number": args.optuna_number,
        "round_id": args.round_id,
        "outer_fold_id": args.outer_fold_id,
        "dataset_name": args.dataset_name,
        "task_id": args.task_id,
        "status": "COMPLETE",
        "stage": "screen",
        "input_manifest_path": args.input_manifest_path,
        "input_manifest_sha256": sha256_file(Path(args.input_manifest_path)),
        "reference_split_file_path": args.split_file_path,
        "reference_split_file_sha256": sha256_file(Path(args.split_file_path)),
        "split_source": "outer_train_single_validation_split",
        "outer_heldout_projects_json": json_dumps_sorted(heldout),
        "validation_projects_json": json_dumps_sorted(val_projects),
        "embedding_path": args.embedding_path,
        "embedding_tag": args.embedding_tag,
        "pca_dim": args.pca_dim,
        "pca_model_path": args.pca_model_path,
        "pca_tag": args.pca_tag,
        "pooling_type": args.pooling_type,
        "encoder_hidden_dim": args.encoder_hidden_dim,
        "encoder_num_layers": args.encoder_num_layers,
        "encoder_residual_mode": args.encoder_residual_mode,
        "encoder_layer_norm": args.encoder_layer_norm,
        "attention_hidden_dim": args.attention_hidden_dim,
        "classifier_head_type": args.classifier_head_type,
        "classifier_hidden_dim": args.classifier_hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "code_git_commit": args.code_git_commit,
        "command_line": " ".join(sys.argv),
        "created_at": utc_now_iso(),
        "model_name": build_model_name(args, int(train_x.shape[1])),
        "n_train_samples": len(train_sample_meta),
        "n_val_samples": len(val_sample_meta),
        "best_epoch": int(train_info["best_epoch"]),
        "validation_macro_f1_mean": f"{float(train_info['best_val_macro_f1']):.6f}",
        "validation_macro_f1_sd": "0.000000",
        "validation_log_loss_mean": f"{float(train_info['best_val_loss']):.8f}",
    }
    write_common_summary(args, out_root, summary_row)


def run_full(args: argparse.Namespace, matrix: np.ndarray, meta_rows: list[dict[str, str]], biosample_rows: list[dict[str, str]], out_root: Path, label_to_idx: dict[str, int], device: str) -> None:
    outer_fold, outer_train_samples, _, canonical_inner_folds = load_canonical_partitions(
        args, biosample_rows
    )
    heldout = outer_fold["heldout"]
    if len(canonical_inner_folds) != 5:
        raise RuntimeError(f"expected 5 inner folds, saw {len(canonical_inner_folds)}")
    inner_fold_rows: list[dict[str, object]] = []
    validation_macro_values: list[float] = []
    validation_loss_values: list[float] = []
    best_epochs: list[int] = []
    effective_input_dim = int(args.pca_dim) if args.pca_dim > 0 else int(matrix.shape[1])
    for inner_fold_id, train_samples, val_samples, inner_heldout in canonical_inner_folds:
        inner_dir = out_root / f"inner_fold_{inner_fold_id}"
        inner_dir.mkdir(parents=True, exist_ok=True)
        train_bios = {row["biosample_accession"] for row in train_samples}
        val_bios = {row["biosample_accession"] for row in val_samples}
        train_idx = select_indices(meta_rows, train_bios)
        val_idx = select_indices(meta_rows, val_bios)
        train_x_raw = matrix[train_idx]
        val_x_raw = matrix[val_idx]
        train_meta = [meta_rows[int(i)] for i in train_idx.tolist()]
        val_meta = [meta_rows[int(i)] for i in val_idx.tolist()]
        train_x, transform_meta = fit_read_space(train_x_raw, args.pca_dim, args.standardize_input)
        val_x = apply_read_space(val_x_raw, transform_meta)
        _, train_bags, _, train_sample_meta, _ = build_bag_inputs(train_x, train_meta)
        _, val_bags, _, val_sample_meta, _ = build_bag_inputs(val_x, val_meta)
        train_y = np.array([label_to_idx[row["environment"]] for row in train_sample_meta], dtype=np.int64)
        val_y = np.array([label_to_idx[row["environment"]] for row in val_sample_meta], dtype=np.int64)
        fold_seed = args.seed + args.outer_fold_id * 100 + inner_fold_id
        seed_everything(fold_seed)
        model = make_model(args, int(train_x.shape[1]))
        train_info = train_fold_model(
            model=model,
            train_bags=train_bags,
            train_score_feats=None,
            train_labels=train_y,
            val_bags=val_bags,
            val_score_feats=None,
            val_labels=val_y,
            epochs=args.epochs,
            batch_size=args.batch_size_bags,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.early_stopping_patience,
            min_epochs_before_selection=args.min_epochs_before_selection,
            min_epochs_before_stop=args.min_epochs_before_stop,
            selection_smoothing_window=args.selection_smoothing_window,
            device=device,
            seed=fold_seed,
        )
        selected_checkpoint_metrics = evaluate_bags(
            model,
            val_bags,
            None,
            val_y,
            args.batch_size_bags,
            device,
        )
        write_tsv(inner_dir / "training_history.tsv", train_info["history_rows"], ["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "selection_val_loss", "selection_val_macro_f1"])
        best_epoch = max(int(train_info["best_epoch"]), 1)
        validation_macro = float(selected_checkpoint_metrics["macro_f1"])
        validation_loss = float(selected_checkpoint_metrics["loss_mean"])
        best_epochs.append(best_epoch)
        validation_macro_values.append(validation_macro)
        validation_loss_values.append(validation_loss)
        inner_fold_rows.append({
            "trial_id": args.trial_id,
            "source_trial_id": args.source_trial_id,
            "candidate_rank": args.candidate_rank,
            "optuna_number": args.optuna_number,
            "round_id": args.round_id,
            "outer_fold_id": args.outer_fold_id,
            "inner_fold_id": inner_fold_id,
            "dataset_name": args.dataset_name,
            "outer_heldout_projects_json": json_dumps_sorted(heldout),
            "inner_heldout_projects_json": json_dumps_sorted(inner_heldout),
            "pooling_type": args.pooling_type,
            "encoder_hidden_dim": args.encoder_hidden_dim,
            "encoder_num_layers": args.encoder_num_layers,
            "encoder_residual_mode": args.encoder_residual_mode,
            "encoder_layer_norm": args.encoder_layer_norm,
            "attention_hidden_dim": args.attention_hidden_dim,
            "classifier_head_type": args.classifier_head_type,
            "classifier_hidden_dim": args.classifier_hidden_dim,
            "dropout": f"{args.dropout:.6f}",
            "lr": f"{args.lr:.8f}",
            "weight_decay": f"{args.weight_decay:.8f}",
            "pca_dim": args.pca_dim,
            "effective_input_dim": int(train_x.shape[1]),
            "n_train_samples": len(train_sample_meta),
            "n_val_samples": len(val_sample_meta),
            "fold_seed": fold_seed,
            "best_epoch": best_epoch,
            "validation_macro_f1": f"{validation_macro:.6f}",
            "validation_log_loss": f"{validation_loss:.8f}",
            "checkpoint_selection_macro_f1": f"{float(train_info['best_val_macro_f1']):.6f}",
            "checkpoint_selection_log_loss": f"{float(train_info['best_val_loss']):.8f}",
        })
    refit_epoch = max(int(np.rint(float(np.median(best_epochs)))), 1)
    fold_row = {
        "trial_id": args.trial_id,
        "source_trial_id": args.source_trial_id,
        "candidate_rank": args.candidate_rank,
        "optuna_number": args.optuna_number,
        "round_id": args.round_id,
        "outer_fold_id": args.outer_fold_id,
        "dataset_name": args.dataset_name,
        "heldout_projects_json": json_dumps_sorted(heldout),
        "pooling_type": args.pooling_type,
        "encoder_hidden_dim": args.encoder_hidden_dim,
        "encoder_num_layers": args.encoder_num_layers,
        "encoder_residual_mode": args.encoder_residual_mode,
        "encoder_layer_norm": args.encoder_layer_norm,
        "attention_hidden_dim": args.attention_hidden_dim,
        "classifier_head_type": args.classifier_head_type,
        "classifier_hidden_dim": args.classifier_hidden_dim,
        "dropout": f"{args.dropout:.6f}",
        "lr": f"{args.lr:.8f}",
        "weight_decay": f"{args.weight_decay:.8f}",
        "pca_dim": args.pca_dim,
        "effective_input_dim": effective_input_dim,
        "n_inner_folds": len(canonical_inner_folds),
        "n_outer_train_samples": len(outer_train_samples),
        "refit_epoch_policy": "median_inner_best_epoch",
        "selected_refit_epoch": refit_epoch,
        "inner_best_epoch_mean": f"{float(np.mean(best_epochs)):.6f}",
        "inner_best_epoch_median": f"{float(np.median(best_epochs)):.6f}",
        "validation_macro_f1_mean": f"{float(np.mean(validation_macro_values)):.6f}",
        "validation_macro_f1_sd": f"{float(np.std(validation_macro_values, ddof=1)):.6f}" if len(validation_macro_values) > 1 else "0.000000",
        "validation_log_loss_mean": f"{float(np.mean(validation_loss_values)):.8f}",
    }
    write_tsv(out_root / "inner_fold_summary.tsv", inner_fold_rows, list(inner_fold_rows[0].keys()))
    write_tsv(out_root / "fold_summary.tsv", [fold_row], list(fold_row.keys()))
    summary_row = {
        "trial_id": args.trial_id,
        "source_trial_id": args.source_trial_id,
        "candidate_rank": args.candidate_rank,
        "optuna_number": args.optuna_number,
        "round_id": args.round_id,
        "dataset_name": args.dataset_name,
        "task_id": args.task_id,
        "status": "COMPLETE",
        "stage": "full",
        "input_manifest_path": args.input_manifest_path,
        "input_manifest_sha256": sha256_file(Path(args.input_manifest_path)),
        "reference_split_file_path": args.split_file_path,
        "reference_split_file_sha256": sha256_file(Path(args.split_file_path)),
        "split_source": "outer_train_inner5_project_heldout_cv",
        "embedding_path": args.embedding_path,
        "embedding_tag": args.embedding_tag,
        "pca_dim": args.pca_dim,
        "pca_model_path": args.pca_model_path,
        "pca_tag": args.pca_tag,
        "pooling_type": args.pooling_type,
        "encoder_hidden_dim": args.encoder_hidden_dim,
        "encoder_num_layers": args.encoder_num_layers,
        "encoder_residual_mode": args.encoder_residual_mode,
        "encoder_layer_norm": args.encoder_layer_norm,
        "attention_hidden_dim": args.attention_hidden_dim,
        "classifier_head_type": args.classifier_head_type,
        "classifier_hidden_dim": args.classifier_hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "code_git_commit": args.code_git_commit,
        "command_line": " ".join(sys.argv),
        "created_at": utc_now_iso(),
        "model_name": build_model_name(args, effective_input_dim),
        "outer_fold_id": args.outer_fold_id,
        "n_inner_folds": len(canonical_inner_folds),
        "refit_epoch_policy": "median_inner_best_epoch",
        "selected_refit_epoch": refit_epoch,
        "validation_macro_f1_mean": fold_row["validation_macro_f1_mean"],
        "validation_macro_f1_sd": fold_row["validation_macro_f1_sd"],
        "validation_log_loss_mean": fold_row["validation_log_loss_mean"],
    }
    write_common_summary(args, out_root, summary_row)


def run_final(args: argparse.Namespace, matrix: np.ndarray, meta_rows: list[dict[str, str]], biosample_rows: list[dict[str, str]], out_root: Path, label_to_idx: dict[str, int], device: str) -> None:
    if args.selected_refit_epoch <= 0:
        raise RuntimeError("final stage requires --selected-refit-epoch > 0")
    outer_fold, outer_train_samples, outer_test_samples, _ = load_canonical_partitions(
        args, biosample_rows
    )
    heldout = outer_fold["heldout"]
    outer_train_bios = {row["biosample_accession"] for row in outer_train_samples}
    test_bios = {row["biosample_accession"] for row in outer_test_samples}
    outer_train_idx = select_indices(meta_rows, outer_train_bios)
    test_idx = select_indices(meta_rows, test_bios)
    outer_train_x_raw = matrix[outer_train_idx]
    test_x_raw = matrix[test_idx]
    outer_train_meta = [meta_rows[int(i)] for i in outer_train_idx.tolist()]
    test_meta = [meta_rows[int(i)] for i in test_idx.tolist()]
    outer_train_x, transform_meta = fit_read_space(outer_train_x_raw, args.pca_dim, args.standardize_input)
    test_x = apply_read_space(test_x_raw, transform_meta)
    train_bag_ids, outer_train_bags, _, outer_train_sample_meta, train_read_meta = build_bag_inputs(
        outer_train_x, outer_train_meta
    )
    test_bag_ids, test_bags, _, test_sample_meta, test_read_meta = build_bag_inputs(test_x, test_meta)
    outer_train_y = np.array([label_to_idx[row["environment"]] for row in outer_train_sample_meta], dtype=np.int64)
    test_y = np.array([label_to_idx[row["environment"]] for row in test_sample_meta], dtype=np.int64)
    final_model = make_model(args, int(outer_train_x.shape[1]))
    train_fixed_epochs(
        model=final_model,
        train_bags=outer_train_bags,
        train_score_feats=None,
        train_labels=outer_train_y,
        epochs=args.selected_refit_epoch,
        batch_size=args.batch_size_bags,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        seed=args.seed + args.outer_fold_id + 10000,
    )
    torch.save(
        {
            "state_dict": final_model.state_dict(),
            "args": vars(args),
            "transform_meta": transform_meta,
            "best_epoch": int(args.selected_refit_epoch),
            "best_val_macro_f1": float("nan"),
            "best_val_loss": float("nan"),
            "heldout_projects": heldout,
            "validation_projects": {},
            "training_protocol": "selected_best_refit_outer_test_once",
        },
        out_root / "model.pt",
    )
    _, _, _train_read_rows, train_top_read_rows, train_sample_rows, _train_pooled_rows = score_bags(
        model=final_model,
        bags=outer_train_bags,
        bag_score_feats=None,
        ordered_biosamples=train_bag_ids,
        sample_meta=outer_train_sample_meta,
        read_meta_by_bag=train_read_meta,
        labels=outer_train_y,
        device=device,
        label_names=ENV_ORDER,
        top_k=args.export_top_k_reads,
        fold_id=args.outer_fold_id,
        split_name="outer_train",
        batch_size=args.batch_size_bags,
        random_seed=args.seed,
    )
    _, test_probs, _read_rows, test_top_read_rows, test_sample_rows, _pooled_rows = score_bags(
        model=final_model,
        bags=test_bags,
        bag_score_feats=None,
        ordered_biosamples=test_bag_ids,
        sample_meta=test_sample_meta,
        read_meta_by_bag=test_read_meta,
        labels=test_y,
        device=device,
        label_names=ENV_ORDER,
        top_k=args.export_top_k_reads,
        fold_id=args.outer_fold_id,
        split_name="outer_test",
        batch_size=args.batch_size_bags,
        random_seed=args.seed,
    )
    pred = np.argmax(test_probs, axis=1).astype(np.int64)
    test_acc, test_macro, _weighted, _balanced, _per_class, _conf = metric_rows(test_y, pred, ENV_ORDER)
    top1_idx, top2_idx = top2_from_probs(test_probs)
    prediction_rows: list[dict[str, object]] = []
    probability_rows: list[dict[str, object]] = []
    for idx, row in enumerate(test_sample_rows):
        probability_rows.append({
            "trial_id": args.trial_id,
            "source_trial_id": args.source_trial_id,
            "candidate_rank": args.candidate_rank,
            "optuna_number": args.optuna_number,
            "round_id": args.round_id,
            "outer_fold_id": args.outer_fold_id,
            "biosample_accession": row["biosample_accession"],
            "benchmark_project_id": row["benchmark_project_id"],
            "run_accession": row["run_accession"],
            "true_label": row["true_label"],
            "predicted_label": row["predicted_label"],
            "top1_label": ENV_ORDER[int(top1_idx[idx])],
            "top1_probability": f"{float(test_probs[idx, int(top1_idx[idx])]):.8f}",
            "top2_label": ENV_ORDER[int(top2_idx[idx])],
            "top2_probability": f"{float(test_probs[idx, int(top2_idx[idx])]):.8f}",
            **{f"prob_{ENV_ORDER[j]}": f"{float(test_probs[idx, j]):.8f}" for j in range(len(ENV_ORDER))},
        })
        prediction_rows.append({
            "trial_id": args.trial_id,
            "source_trial_id": args.source_trial_id,
            "candidate_rank": args.candidate_rank,
            "optuna_number": args.optuna_number,
            "round_id": args.round_id,
            "outer_fold_id": args.outer_fold_id,
            "biosample_accession": row["biosample_accession"],
            "benchmark_project_id": row["benchmark_project_id"],
            "run_accession": row["run_accession"],
            "true_label": row["true_label"],
            "predicted_label": row["predicted_label"],
        })
    fold_row = {
        "trial_id": args.trial_id,
        "source_trial_id": args.source_trial_id,
        "candidate_rank": args.candidate_rank,
        "optuna_number": args.optuna_number,
        "round_id": args.round_id,
        "outer_fold_id": args.outer_fold_id,
        "dataset_name": args.dataset_name,
        "heldout_projects_json": json_dumps_sorted(heldout),
        "pooling_type": args.pooling_type,
        "encoder_hidden_dim": args.encoder_hidden_dim,
        "encoder_num_layers": args.encoder_num_layers,
        "encoder_residual_mode": args.encoder_residual_mode,
        "encoder_layer_norm": args.encoder_layer_norm,
        "attention_hidden_dim": args.attention_hidden_dim,
        "classifier_head_type": args.classifier_head_type,
        "classifier_hidden_dim": args.classifier_hidden_dim,
        "dropout": f"{args.dropout:.6f}",
        "lr": f"{args.lr:.8f}",
        "weight_decay": f"{args.weight_decay:.8f}",
        "pca_dim": args.pca_dim,
        "effective_input_dim": int(outer_train_x.shape[1]),
        "n_outer_train_samples": len(outer_train_sample_meta),
        "n_outer_test_samples": len(test_sample_meta),
        "selected_refit_epoch": args.selected_refit_epoch,
        "test_accuracy": f"{float(test_acc):.6f}",
        "test_macro_f1": f"{float(test_macro):.6f}",
    }
    write_tsv(out_root / "fold_summary.tsv", [fold_row], list(fold_row.keys()))
    write_tsv(out_root / "predictions.tsv", prediction_rows, list(prediction_rows[0].keys()))
    write_tsv(out_root / "prediction_probabilities.tsv", probability_rows, list(probability_rows[0].keys()))
    write_tsv(
        out_root / "attention_diagnostics.tsv",
        train_sample_rows + test_sample_rows,
        list(test_sample_rows[0].keys()),
    )
    write_tsv(
        out_root / "high_attention_reads.tsv",
        train_top_read_rows + test_top_read_rows,
        list(test_top_read_rows[0].keys()),
    )
    summary_row = {
        "trial_id": args.trial_id,
        "source_trial_id": args.source_trial_id,
        "candidate_rank": args.candidate_rank,
        "optuna_number": args.optuna_number,
        "round_id": args.round_id,
        "dataset_name": args.dataset_name,
        "task_id": args.task_id,
        "status": "COMPLETE",
        "stage": "final",
        "input_manifest_path": args.input_manifest_path,
        "input_manifest_sha256": sha256_file(Path(args.input_manifest_path)),
        "reference_split_file_path": args.split_file_path,
        "reference_split_file_sha256": sha256_file(Path(args.split_file_path)),
        "split_source": "selected_best_refit_outer_test_once",
        "embedding_path": args.embedding_path,
        "embedding_tag": args.embedding_tag,
        "pca_dim": args.pca_dim,
        "pca_model_path": args.pca_model_path,
        "pca_tag": args.pca_tag,
        "pooling_type": args.pooling_type,
        "encoder_hidden_dim": args.encoder_hidden_dim,
        "encoder_num_layers": args.encoder_num_layers,
        "encoder_residual_mode": args.encoder_residual_mode,
        "encoder_layer_norm": args.encoder_layer_norm,
        "attention_hidden_dim": args.attention_hidden_dim,
        "classifier_head_type": args.classifier_head_type,
        "classifier_hidden_dim": args.classifier_hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "code_git_commit": args.code_git_commit,
        "command_line": " ".join(sys.argv),
        "created_at": utc_now_iso(),
        "model_name": build_model_name(args, int(outer_train_x.shape[1])),
        "outer_fold_id": args.outer_fold_id,
        "selected_refit_epoch": args.selected_refit_epoch,
        "test_fold_macro_f1_mean": fold_row["test_macro_f1"],
        "test_fold_macro_f1_sd": "0.000000",
        "test_accuracy_mean": fold_row["test_accuracy"],
    }
    write_common_summary(args, out_root, summary_row)


def main() -> None:
    args = parse_args()
    if args.epochs < args.min_epochs_before_selection and args.stage != "final":
        raise RuntimeError("epochs must be >= min_epochs_before_selection")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = choose_device(args.device)
    core_rows = load_core_rows(Path(args.run_index))
    asset_identities = None
    if args.embedding_asset_manifest:
        asset_rows = read_tsv(Path(args.embedding_asset_manifest))
        asset_identities = {
            str(Path(row["embedding_path"]).resolve()): {
                "size": int(row["size"]),
                "sha256": row["sha256"],
            }
            for row in asset_rows
        }
        if len(asset_identities) != len(asset_rows):
            raise RuntimeError("Embedding asset manifest contains duplicate paths")
    matrix, meta_rows, biosample_rows = load_matrix_and_metadata(
        core_rows,
        args.path_column,
        args.layer_label,
        args.reads_per_biosample,
        args.seed if args.data_seed is None else args.data_seed,
        args.embedding_mode,
        asset_identities,
    )
    label_to_idx = {label: idx for idx, label in enumerate(ENV_ORDER)}
    if args.stage == "screen":
        run_screen(args, matrix, meta_rows, biosample_rows, out_root, label_to_idx, device)
    elif args.stage == "full":
        run_full(args, matrix, meta_rows, biosample_rows, out_root, label_to_idx, device)
    else:
        run_final(args, matrix, meta_rows, biosample_rows, out_root, label_to_idx, device)


if __name__ == "__main__":
    main()
