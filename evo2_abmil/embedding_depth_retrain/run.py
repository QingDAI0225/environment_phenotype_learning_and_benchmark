#!/usr/bin/env python3
"""Nested Optuna ABMIL with matched train/test 4-kb fragment depths."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_ROOT = Path(os.environ.get("ABMIL_REFERENCE_ROOT", ROOT / "reference_source")).resolve()
sys.path[:0] = [str(REFERENCE_ROOT), str(REFERENCE_ROOT / "environment_attention_optuna"),
                str(REFERENCE_ROOT / "attention_mil"), str(REFERENCE_ROOT / "shared"), str(ROOT)]

from dataset import asset_identities, file_map, load_bags, ordered_matrix, read_subsets  # noqa: E402
from io_utils import read_tsv, sha256_file, stable_seed, write_json_immutable, write_tsv_immutable  # noqa: E402
from method_benchmark_common import load_core_rows  # noqa: E402
from run_nested_racing_trial import make_model  # noqa: E402
from run_read_level_inference import (  # noqa: E402
    ENV_ORDER, apply_read_space, evaluate_bags, fit_read_space, seed_everything,
    train_fixed_epochs, train_fold_model,
)
from search_space import PCA_DIMS, complexity_key, suggest_candidate  # noqa: E402
from splits import split_sample_ids, validate_sample_mapping  # noqa: E402
from matched_depth_retrain.main_optuna import run_waves  # noqa: E402

DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)
PROB_FIELDS = [f"prob_{label}" for label in ENV_ORDER]
PRIMARY_TRIALS = 56
REPLICATION_TOP_K = 5


class DepthPcaTrial:
    """Restrict only the PCA categorical choice in the unchanged shared search space."""

    def __init__(self, trial: optuna.Trial, choices: tuple[int, ...]) -> None:
        self.trial = trial
        self.choices = choices

    def suggest_categorical(self, name: str, options: list[object]) -> object:
        return self.trial.suggest_categorical(
            name, list(self.choices) if name == "pca_dim" else options
        )

    def __getattr__(self, name: str) -> object:
        return getattr(self.trial, name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, help="Fold manifests from the upstream embedding analysis")
    parser.add_argument("--run-index", type=Path, help="Core sample and embedding index")
    parser.add_argument("--asset-manifest", type=Path, help="Read embedding paths and content hashes")
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--trials", type=int, default=PRIMARY_TRIALS)
    parser.add_argument("--align-main", action="store_true")
    parser.add_argument("--sample-order", choices=("project", "biosample"), default="project",
                        help="Order of ONT samples in the PCA and ABMIL training matrices with --align-main")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def model_args(candidate: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(
        pooling_type=candidate["pooling_type"],
        encoder_hidden_dim=int(candidate["encoder_hidden_dim"]),
        encoder_num_layers=int(candidate["encoder_num_layers"]),
        encoder_residual_mode=candidate["encoder_residual_mode"],
        encoder_layer_norm=bool(candidate["encoder_layer_norm"]),
        attention_hidden_dim=int(candidate["attention_hidden_dim"]),
        classifier_hidden_dim=int(candidate["classifier_hidden_dim"]),
        classifier_head_type=candidate["classifier_head_type"],
        context_conditioning="none", context_hidden_dim=128,
        dropout=float(candidate["dropout"]),
    )


def performance(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = p.argmax(axis=1)
    try:
        auroc = float(roc_auc_score(y, p, labels=np.arange(5), multi_class="ovr", average="macro"))
    except ValueError:
        auroc = float("nan")
    return {
        "macro_f1": float(f1_score(y, pred, labels=np.arange(5), average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_auroc": auroc,
        "log_loss": float(log_loss(y, p, labels=np.arange(5))),
    }


def effective_pca_dim(requested: int, depth: int) -> int:
    # PCA cannot estimate as many components as there are inner-training fragments.
    return requested if requested < 100 * depth else 0


@dataclass
class FoldSpace:
    train_samples: list[str]
    val_samples: list[str]
    train_labels: np.ndarray
    val_labels: np.ndarray
    train_scaled: np.ndarray
    val_scaled: np.ndarray
    train_pca: np.ndarray | None
    val_pca: np.ndarray | None
    train_slices: dict[str, slice]
    val_slices: dict[str, slice]
    transform: dict[str, object]
    raw_train: np.ndarray | None = None
    raw_val: np.ndarray | None = None
    exact_cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None

    def bags(self, pca_dim: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if pca_dim and self.exact_cache is not None:
            if pca_dim not in self.exact_cache:
                train, transform = fit_read_space(self.raw_train, pca_dim, True)
                val = apply_read_space(self.raw_val, transform)
                self.exact_cache[pca_dim] = train, val
            train, val = self.exact_cache[pca_dim]
        else:
            train = self.train_scaled if pca_dim == 0 else self.train_pca
            val = self.val_scaled if pca_dim == 0 else self.val_pca
        if train is None or val is None:
            raise RuntimeError("Requested an unavailable PCA representation")
        if pca_dim and self.exact_cache is None:
            train, val = train[:, :pca_dim], val[:, :pca_dim]
        return (
            [torch.from_numpy(train[self.train_slices[s]]) for s in self.train_samples],
            [torch.from_numpy(val[self.val_slices[s]]) for s in self.val_samples],
        )


def fit_space(
    raw: dict[str, dict[str, np.ndarray]], train_ids: set[str], val_ids: set[str],
    labels: dict[str, int], max_pca: int, align_main: bool = False,
    sample_key: dict[str, tuple[str, str, str]] | None = None,
    normalize_matrix: bool | None = None,
) -> FoldSpace:
    if normalize_matrix is None:
        normalize_matrix = align_main
    train_samples = sorted(train_ids, key=sample_key.__getitem__) if sample_key else sorted(train_ids)
    val_samples = sorted(val_ids, key=sample_key.__getitem__) if sample_key else sorted(val_ids)
    train_raw, train_slices = ordered_matrix(raw, train_samples, normalize=normalize_matrix)
    val_raw, val_slices = ordered_matrix(raw, val_samples, normalize=normalize_matrix)
    if not align_main and max_pca >= len(train_raw):
        raise RuntimeError("PCA max dimension is not estimable from this training fold")
    train_pca, transform = fit_read_space(train_raw, 0 if align_main else max_pca, True)
    val_pca = apply_read_space(val_raw, transform) if max_pca and not align_main else None
    scaler = transform["scaler"]
    train_scaled = scaler.transform(train_raw).astype(np.float32, copy=False)
    val_scaled = scaler.transform(val_raw).astype(np.float32, copy=False)
    return FoldSpace(
        train_samples, val_samples,
        np.asarray([labels[s] for s in train_samples], dtype=np.int64),
        np.asarray([labels[s] for s in val_samples], dtype=np.int64),
        train_scaled, val_scaled, train_pca if max_pca else None, val_pca,
        train_slices, val_slices, transform,
        train_raw if align_main else None, val_raw if align_main else None,
        {} if align_main else None,
    )


def train_inner(
    candidate: dict[str, object], spaces: list[FoldSpace], outer_fold: int,
    depth: int, seed_index: int, device: torch.device, align_main: bool = False,
) -> list[dict[str, object]]:
    pca_dim = (effective_pca_dim(int(candidate["pca_dim"]), depth)
               if align_main else int(candidate["pca_dim"]))
    rows = []
    for inner_fold, space in enumerate(spaces, start=1):
        train_bags, val_bags = space.bags(pca_dim)
        fold_seed = (stable_seed(1729, "model_seed", seed_index) + outer_fold * 100 + inner_fold
                     if align_main else
                     stable_seed(1729, "depth_optuna", outer_fold, depth, inner_fold, seed_index))
        seed_everything(fold_seed)
        model = make_model(model_args(candidate), 4096 if pca_dim == 0 else pca_dim)
        result = train_fold_model(
            model, train_bags, None, space.train_labels, val_bags, None, space.val_labels,
            epochs=int(candidate["training_epochs"]), batch_size=8,
            lr=float(candidate["learning_rate"]), weight_decay=float(candidate["weight_decay"]),
            patience=20, min_epochs_before_selection=15, min_epochs_before_stop=25,
            selection_smoothing_window=5, device=device, seed=fold_seed,
        )
        selected_metrics = evaluate_bags(model, val_bags, None, space.val_labels, 8, device)
        rows.append({
            "inner_fold": inner_fold, "seed_index": seed_index, "seed": fold_seed,
            "macro_f1": float(selected_metrics["macro_f1"]),
            "log_loss": float(selected_metrics["loss_mean"]),
            "best_epoch": int(result["best_epoch"]),
            "checkpoint_selection_macro_f1": float(result["best_val_macro_f1"]),
            "checkpoint_selection_log_loss": float(result["best_val_loss"]),
        })
        del model
    return rows


def candidate_key(row: dict[str, object]) -> tuple[object, ...]:
    return (
        -float(row["mean_macro_f1"]), float(row["mean_log_loss"]),
        complexity_key("embedding", row["candidate"]), int(row["trial_number"]),
    )


def load_bound_inputs(args: argparse.Namespace):
    split_manifest = ROOT.parent / "metadata/core_project_nested_splits.tsv"
    if getattr(args, "asset_manifest", None) is not None:
        run_index = args.run_index or ROOT.parent / "metadata/core_run_index_subset.tsv"
        asset_manifest = args.asset_manifest
        source_run = {"embedding": {"run_index": str(run_index), "asset_manifest": str(asset_manifest)},
                      "split_manifest": str(split_manifest)}
        source_files = []
    else:
        if args.source_root is None or getattr(args, "run_index", None) is not None:
            raise ValueError("Provide --asset-manifest with the run index, or --source-root")
        run_manifest = args.source_root / f"outer_fold_{args.outer_fold:02d}" / "run_manifest.json"
        source_run = json.loads(run_manifest.read_text())
        run_index = Path(source_run["embedding"]["run_index"])
        asset_manifest = Path(source_run["embedding"]["asset_manifest"])
        if not args.align_main:
            split_manifest = Path(source_run["split_manifest"])
        source_files = [run_manifest]
    core_rows = load_core_rows(run_index)
    split_rows = read_tsv(split_manifest)
    validate_sample_mapping(core_rows, split_rows)
    core = {row["biosample_accession"]: row for row in core_rows}
    outer_train = set().union(*(
        split_sample_ids(split_rows, args.outer_fold, inner, "inner_train")
        for inner in range(1, 6)
    ))
    outer_test = split_sample_ids(split_rows, args.outer_fold, 0, "outer_test")
    if len(outer_train) != 125 or len(outer_test) != 25 or outer_train & outer_test:
        raise RuntimeError("Canonical outer-fold sample count mismatch")
    if {core[s]["source_bioproject_accession"] for s in outer_train} & {
        core[s]["source_bioproject_accession"] for s in outer_test
    }:
        raise RuntimeError("Source BioProject leakage across outer split")
    subsets = read_subsets(args.subset_manifest, args.depth, set(core))
    choices = tuple(PCA_DIMS) if args.align_main else tuple(
        dim for dim in PCA_DIMS if dim == 0 or dim < 100 * args.depth)
    identity = {
        "protocol": "depth_specific_nested_optuna_train_and_test",
        "align_main": args.align_main,
        "depth": args.depth, "outer_fold": args.outer_fold, "primary_trials": args.trials,
        "pca_choices": list(choices), "training_replicate": 1,
        "test_replicates": list(range(1, 11)),
        "sample_order": ("environment_project_biosample" if args.align_main and args.sample_order == "project" else "biosample"),
        "infeasible_pca": ("no_pca" if args.align_main else "excluded_from_search"),
        "selection": "top5_primary_then_3seed_15_inner_models_mean_F1_logloss_complexity",
        "pca": ("training_fold_standard_scaler_plus_candidate_specific_PCA"
                if args.align_main else
                "training_fold_standard_scaler_plus_max_rank_PCA_then_prefix_truncation"),
        "software": {
            "numpy": np.__version__, "torch": torch.__version__,
            "scikit_learn": importlib.metadata.version("scikit-learn"),
            "optuna": optuna.__version__,
        },
        "inputs": {str(path.resolve()): sha256_file(path) for path in (
            *source_files, run_index, asset_manifest, split_manifest, args.subset_manifest,
        )},
        "implementation": {str(path.resolve()): sha256_file(path) for path in (
            Path(__file__), Path(__file__).with_name("dataset.py"),
            REFERENCE_ROOT / "environment_attention_optuna" / "search_space.py",
            REFERENCE_ROOT / "environment_attention_optuna" / "splits.py",
            REFERENCE_ROOT / "environment_attention_optuna" / "io_utils.py",
            REFERENCE_ROOT / "attention_mil" / "run_nested_racing_trial.py",
            REFERENCE_ROOT / "attention_mil" / "run_read_level_inference.py",
            REFERENCE_ROOT / "attention_mil" / "flexible_encoder_model.py",
            REFERENCE_ROOT / "shared" / "method_benchmark_common.py",
            ROOT / "matched_depth_retrain" / "main_optuna.py",
        )},
    }
    return source_run, core, split_rows, outer_train, outer_test, subsets, choices, identity


def main() -> None:
    args = parse_args()
    normalize_matrix = args.align_main and args.sample_order == "project"
    if args.trials < REPLICATION_TOP_K:
        raise RuntimeError("Need at least five primary Optuna trials")
    if args.device == "cuda" and not torch.cuda.is_available() and not args.validate_only:
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    output = args.out_dir / f"depth_{args.depth:04d}" / f"outer_fold_{args.outer_fold:02d}"
    source_run, core, splits, outer_train, outer_test, subsets, choices, identity = load_bound_inputs(args)
    if args.validate_only:
        print(json.dumps({"outer_fold": args.outer_fold, "depth": args.depth,
                          "pca_choices": choices, "train_samples": len(outer_train),
                          "test_samples": len(outer_test)}, sort_keys=True))
        return
    output.mkdir(parents=True, exist_ok=True)
    write_json_immutable(output / "run_manifest.json", identity)
    if (output / "COMPLETE.json").is_file():
        complete = json.loads((output / "COMPLETE.json").read_text())
        if complete["run_manifest_sha256"] != sha256_file(output / "run_manifest.json"):
            raise RuntimeError("Completed run identity changed")
        for filename, key in (
            ("ensemble_predictions.tsv", "ensemble_predictions_sha256"),
            ("seed_predictions.tsv", "seed_predictions_sha256"),
            ("selected_candidate.json", "selected_candidate_sha256"),
        ):
            if complete[key] != sha256_file(output / filename):
                raise RuntimeError(f"Completed artifact changed: {filename}")
        for index in (1, 2, 3):
            if complete["model_sha256"][str(index)] != sha256_file(output / f"model_seed_{index}.pt"):
                raise RuntimeError(f"Completed model changed: seed {index}")
        print(f"[SKIP] {output}")
        return
    labels = {sample: ENV_ORDER.index(row["environment"]) for sample, row in core.items()}
    train_required = {sample: subsets[(1, sample)] for sample in outer_train}
    train_paths = file_map(core, train_required)
    train_identities = asset_identities(
        Path(source_run["embedding"]["asset_manifest"]),
        {path for paths in train_paths.values() for path in paths.values()},
    )
    train_raw = load_bags(train_paths, train_identities, normalize=not normalize_matrix)
    sample_key = {sample: (row["environment"], row["benchmark_project_id"], sample)
                  for sample, row in core.items()} if normalize_matrix else None
    max_pca = max(choices)
    spaces = []
    for inner in range(1, 6):
        inner_train = split_sample_ids(splits, args.outer_fold, inner, "inner_train")
        inner_val = split_sample_ids(splits, args.outer_fold, inner, "inner_validation")
        if len(inner_train) != 100 or len(inner_val) != 25 or inner_train | inner_val != outer_train:
            raise RuntimeError(f"Inner split {inner} is inconsistent")
        if {core[s]["source_bioproject_accession"] for s in inner_train} & {
            core[s]["source_bioproject_accession"] for s in inner_val
        }:
            raise RuntimeError(f"Source BioProject leakage in inner fold {inner}")
        spaces.append(fit_space(train_raw, inner_train, inner_val, labels, max_pca,
                                args.align_main, sample_key, normalize_matrix))
    study_path = output / "study.sqlite3"
    manifest_sha = sha256_file(output / "run_manifest.json")
    if args.align_main:
        if args.trials != 56:
            raise RuntimeError("Main-table-aligned Evo2 search requires 56 trials")
        study = None
    else:
        study = optuna.create_study(
            study_name=f"evo2_depth{args.depth}_outer{args.outer_fold}",
            storage=f"sqlite:///{study_path.resolve()}", direction="maximize", load_if_exists=True,
            sampler=optuna.samplers.TPESampler(
                seed=stable_seed(271828, "depth_optuna", args.depth, args.outer_fold),
                n_startup_trials=8, multivariate=True, group=True,
            ),
        )
        recorded_sha = study.user_attrs.get("run_manifest_sha256")
        if recorded_sha is None:
            study.set_user_attr("run_manifest_sha256", manifest_sha)
        elif recorded_sha != manifest_sha:
            raise RuntimeError("Optuna study identity differs from this run")

    def objective(trial: optuna.Trial) -> float:
        candidate = suggest_candidate(DepthPcaTrial(trial, choices), "embedding")
        rows = train_inner(candidate, spaces, args.outer_fold, args.depth, 1, device,
                           args.align_main)
        trial.set_user_attr("candidate", candidate)
        trial.set_user_attr("fold_rows", rows)
        trial.set_user_attr("mean_log_loss", float(np.mean([r["log_loss"] for r in rows])))
        return float(np.mean([r["macro_f1"] for r in rows]))

    if args.align_main:
        def evaluate_trial(number, candidate):
            rows = train_inner(candidate, spaces, args.outer_fold, args.depth, 1, device, True)
            return float(np.mean([r["macro_f1"] for r in rows])), {
                "fold_rows": rows,
                "mean_log_loss": float(np.mean([r["log_loss"] for r in rows])),
            }

        study = run_waves(
            study_path, f"evo2_depth{args.depth}_outer{args.outer_fold}",
            "run_manifest_sha256", manifest_sha, (8,) + (4,) * 12, 271828,
            lambda trial: suggest_candidate(DepthPcaTrial(trial, choices), "embedding"),
            evaluate_trial,
        )
    else:
        completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
        if len(completed) > args.trials:
            raise RuntimeError("Optuna study has more completed trials than requested")
        if len(completed) < args.trials:
            study.optimize(objective, n_trials=args.trials - len(completed), gc_after_trial=True)
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if len(completed) != args.trials:
        raise RuntimeError("Primary Optuna search incomplete")
    primary = [
        {"trial_number": trial.number, "candidate": trial.user_attrs["candidate"],
         "fold_rows": trial.user_attrs["fold_rows"], "mean_macro_f1": trial.value,
         "mean_log_loss": trial.user_attrs["mean_log_loss"]}
        for trial in completed
    ]
    primary.sort(key=candidate_key)
    write_json_immutable(output / "primary_results.json", primary)
    replicated_path = output / "replicated_results.json"
    if replicated_path.is_file():
        replicated = json.loads(replicated_path.read_text())
    else:
        replicated = []
        replication_dir = output / "replication_units"
        replication_dir.mkdir(exist_ok=True)
        for rank, row in enumerate(primary[:REPLICATION_TOP_K], start=1):
            unit_path = replication_dir / f"trial_{row['trial_number']}.json"
            if unit_path.is_file():
                unit = json.loads(unit_path.read_text())
                if (unit["trial_number"] != row["trial_number"] or
                        unit["candidate"] != row["candidate"] or
                        unit["run_manifest_sha256"] != manifest_sha):
                    raise RuntimeError(f"Replication unit identity changed: {unit_path}")
                fold_rows = unit["fold_rows"]
                if (len(fold_rows) != 15 or
                        {int(r["seed_index"]) for r in fold_rows} != {1, 2, 3} or
                        not np.isclose(unit["mean_macro_f1"], np.mean([r["macro_f1"] for r in fold_rows])) or
                        not np.isclose(unit["mean_log_loss"], np.mean([r["log_loss"] for r in fold_rows]))):
                    raise RuntimeError(f"Replication unit metrics are inconsistent: {unit_path}")
            else:
                fold_rows = list(row["fold_rows"])
                for seed_index in (2, 3):
                    fold_rows.extend(train_inner(row["candidate"], spaces, args.outer_fold, args.depth,
                                                 seed_index, device, args.align_main))
                unit = {
                    "replicated_rank": rank, "trial_number": row["trial_number"],
                    "candidate": row["candidate"], "fold_rows": fold_rows,
                    "mean_macro_f1": float(np.mean([r["macro_f1"] for r in fold_rows])),
                    "mean_log_loss": float(np.mean([r["log_loss"] for r in fold_rows])),
                    "selected_refit_epoch": int(np.rint(np.median([r["best_epoch"] for r in fold_rows]))),
                    "run_manifest_sha256": manifest_sha,
                }
                write_json_immutable(unit_path, unit)
            replicated.append(unit)
        replicated.sort(key=candidate_key)
        write_json_immutable(replicated_path, replicated)
    selected = replicated[0]
    write_json_immutable(output / "selected_candidate.json", selected)
    del spaces

    # The final refit has no validation set; fit its scaler/PCA only on 125 training bags.
    train_order = (sorted(outer_train, key=sample_key.__getitem__) if sample_key
                   else sorted(outer_train))
    train_matrix, train_slices = ordered_matrix(train_raw, train_order,
                                                normalize=normalize_matrix)
    chosen_dim = (effective_pca_dim(int(selected["candidate"]["pca_dim"]), args.depth)
                  if args.align_main else int(selected["candidate"]["pca_dim"]))
    pca_matrix, transform = fit_read_space(
        train_matrix, chosen_dim if args.align_main else max_pca, True)
    if chosen_dim:
        final_matrix = pca_matrix[:, :chosen_dim]
    else:
        final_matrix = transform["scaler"].transform(train_matrix).astype(np.float32, copy=False)
    final_bags = [torch.from_numpy(final_matrix[train_slices[s]]) for s in train_order]
    final_y = np.asarray([labels[s] for s in train_order], dtype=np.int64)
    del train_matrix, train_raw, pca_matrix

    test_required = {sample: set().union(*(subsets[(rep, sample)] for rep in range(1, 11)))
                     for sample in outer_test}
    test_paths = file_map(core, test_required)
    test_identities = asset_identities(
        Path(source_run["embedding"]["asset_manifest"]),
        {path for paths in test_paths.values() for path in paths.values()},
    )
    test_raw = load_bags(test_paths, test_identities, normalize=not normalize_matrix)
    test_order = (sorted(outer_test, key=sample_key.__getitem__) if sample_key
                  else sorted(outer_test))
    test_matrix, test_slices = ordered_matrix(test_raw, test_order,
                                              normalize=normalize_matrix)
    if chosen_dim:
        transformed = apply_read_space(test_matrix, transform)[:, :chosen_dim]
    else:
        transformed = transform["scaler"].transform(test_matrix).astype(np.float32, copy=False)
    positions = {sample: {read_id: test_slices[sample].start + i
                          for i, read_id in enumerate(sorted(test_raw[sample]))}
                 for sample in test_order}
    test_bags = {
        rep: [torch.from_numpy(transformed[[positions[s][read_id] for read_id in sorted(subsets[(rep, s)])]])
              for s in test_order]
        for rep in range(1, 11)
    }
    test_y = np.asarray([labels[s] for s in test_order], dtype=np.int64)
    seed_predictions = []
    for seed_index in (1, 2, 3):
        unit_path = output / f"seed_{seed_index}_COMPLETE.json"
        prediction_path = output / f"seed_{seed_index}_predictions.tsv"
        checkpoint = output / f"model_seed_{seed_index}.pt"
        if unit_path.is_file():
            unit = json.loads(unit_path.read_text())
            if (unit["run_manifest_sha256"] != manifest_sha or
                    unit["selected_candidate_sha256"] != sha256_file(output / "selected_candidate.json") or
                    unit["model_sha256"] != sha256_file(checkpoint) or
                    unit["predictions_sha256"] != sha256_file(prediction_path)):
                raise RuntimeError(f"Final seed unit identity changed: {seed_index}")
            seed_predictions.extend(read_tsv(prediction_path))
            continue
        seed = stable_seed(1729, "model_seed", seed_index)
        seed_everything(seed)
        model = make_model(model_args(selected["candidate"]), 4096 if chosen_dim == 0 else chosen_dim)
        train_fixed_epochs(
            model, final_bags, None, final_y, int(selected["selected_refit_epoch"]), 8,
            float(selected["candidate"]["learning_rate"]),
            float(selected["candidate"]["weight_decay"]), device,
            seed + args.outer_fold + 10000,
        )
        temporary = checkpoint.with_name(f".{checkpoint.name}.{os.getpid()}.tmp")
        torch.save({"state_dict": model.cpu().state_dict(), "candidate": selected["candidate"],
                    "transform": transform, "seed": seed,
                    "refit_epoch": int(selected["selected_refit_epoch"]),
                    "depth": args.depth, "outer_fold": args.outer_fold}, temporary)
        os.replace(temporary, checkpoint)
        model.to(device)
        unit_predictions = []
        for rep in range(1, 11):
            p = evaluate_bags(model, test_bags[rep], None, test_y, 8, device)["probs"]
            for i, sample in enumerate(test_order):
                unit_predictions.append({
                    "outer_fold": args.outer_fold, "depth": args.depth, "replicate": rep,
                    "seed_index": seed_index, "sample_id": sample,
                    "true_label": core[sample]["environment"],
                    **{field: float(p[i, j]) for j, field in enumerate(PROB_FIELDS)},
                })
        write_tsv_immutable(prediction_path, unit_predictions)
        write_json_immutable(unit_path, {
            "run_manifest_sha256": manifest_sha,
            "selected_candidate_sha256": sha256_file(output / "selected_candidate.json"),
            "model_sha256": sha256_file(checkpoint),
            "predictions_sha256": sha256_file(prediction_path),
        })
        seed_predictions.extend(unit_predictions)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    ensemble = []
    fold_metrics = []
    for rep in range(1, 11):
        probabilities = []
        for sample in test_order:
            matched = [row for row in seed_predictions if int(row["replicate"]) == rep and row["sample_id"] == sample]
            if len(matched) != 3:
                raise RuntimeError("Incomplete three-seed test prediction")
            p = np.mean([[float(row[field]) for field in PROB_FIELDS] for row in matched], axis=0)
            probabilities.append(p)
            ensemble.append({
                "outer_fold": args.outer_fold, "depth": args.depth, "replicate": rep,
                "sample_id": sample, "true_label": core[sample]["environment"],
                "predicted_label": ENV_ORDER[int(p.argmax())],
                **{field: float(p[j]) for j, field in enumerate(PROB_FIELDS)},
            })
        fold_metrics.append({"outer_fold": args.outer_fold, "depth": args.depth,
                             "replicate": rep, **performance(test_y, np.asarray(probabilities))})
    write_tsv_immutable(output / "seed_predictions.tsv", seed_predictions)
    write_tsv_immutable(output / "ensemble_predictions.tsv", ensemble)
    write_tsv_immutable(output / "replicate_metrics.tsv", fold_metrics)
    write_json_immutable(output / "COMPLETE.json", {
        "run_manifest_sha256": manifest_sha,
        "selected_candidate_sha256": sha256_file(output / "selected_candidate.json"),
        "ensemble_predictions_sha256": sha256_file(output / "ensemble_predictions.tsv"),
        "seed_predictions_sha256": sha256_file(output / "seed_predictions.tsv"),
        "model_sha256": {str(i): sha256_file(output / f"model_seed_{i}.pt") for i in (1, 2, 3)},
    })
    print(output)


if __name__ == "__main__":
    main()
