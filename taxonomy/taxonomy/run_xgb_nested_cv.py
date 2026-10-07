#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss
from xgboost import XGBClassifier

from method_benchmark_common import load_core_rows, make_folds, read_tsv, write_tsv


ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]
RANK_LEVELS = ["family", "genus", "species"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-index", required=True)
    parser.add_argument("--summary-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rank-level", required=True, choices=RANK_LEVELS)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--n-random-trials", type=int, default=16)
    parser.add_argument("--xgb-n-jobs", type=int, default=8)
    parser.add_argument("--chunk-label", default="frag4000_shift0")
    parser.add_argument("--outer-fold", type=int, default=None)
    return parser.parse_args()


def json_dumps_sorted(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def loguniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def reference_trials(rank_level: str) -> list[dict[str, object]]:
    base = {
        "tag": "xgb_base_ref",
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1.0,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    }
    sparse = {
        "tag": "xgb_tax_sparse_ref",
        "n_estimators": 500,
        "max_depth": 2,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.35,
        "min_child_weight": 3.0,
        "reg_lambda": 8.0,
        "reg_alpha": 1.0,
        "gamma": 0.2,
    }
    if rank_level == "species":
        sparse["colsample_bytree"] = 0.2
        sparse["reg_lambda"] = 12.0
    elif rank_level == "genus":
        sparse["colsample_bytree"] = 0.28
        sparse["reg_lambda"] = 10.0
    return [base, sparse]


def sample_random_trial(rng: np.random.Generator, idx: int) -> dict[str, object]:
    return {
        "tag": f"random_{idx:02d}",
        "n_estimators": int(rng.integers(200, 1001)),
        "max_depth": int(rng.integers(2, 6)),
        "learning_rate": loguniform(rng, 0.02, 0.10),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "colsample_bytree": float(rng.uniform(0.3, 1.0)),
        "min_child_weight": loguniform(rng, 1.0, 12.0),
        "reg_lambda": loguniform(rng, 1.0, 25.0),
        "reg_alpha": float(rng.uniform(0.0, 2.5)),
        "gamma": float(rng.uniform(0.0, 0.5)),
    }


def choose_validation_projects(train_samples: list[dict[str, str]], seed: int) -> dict[str, str]:
    projects_by_env: dict[str, list[str]] = defaultdict(list)
    for row in train_samples:
        projects_by_env[row["environment"]].append(row["benchmark_project_id"])
    rng = np.random.default_rng(seed)
    heldout: dict[str, str] = {}
    for env in sorted(projects_by_env):
        projects = sorted(set(projects_by_env[env]))
        if len(projects) < 2:
            raise RuntimeError(f"{env} has fewer than 2 training-side projects; cannot create validation split.")
        heldout[env] = projects[int(rng.integers(len(projects)))]
    return heldout


def make_project_heldout_folds(sample_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    projects_by_env: dict[str, list[str]] = defaultdict(list)
    for row in sample_rows:
        projects_by_env[row["environment"]].append(row["benchmark_project_id"])
    project_lists = {env: sorted(set(projects)) for env, projects in projects_by_env.items()}
    lengths = {env: len(projects) for env, projects in project_lists.items()}
    unique_lengths = sorted(set(lengths.values()))
    if len(unique_lengths) != 1:
        raise RuntimeError(f"Per-environment project counts are inconsistent: {lengths}")
    n_folds = unique_lengths[0]
    folds: list[dict[str, object]] = []
    for fold_idx in range(n_folds):
        heldout = {env: project_lists[env][fold_idx] for env in sorted(project_lists)}
        train_idx = []
        test_idx = []
        for i, row in enumerate(sample_rows):
            if row["benchmark_project_id"] == heldout[row["environment"]]:
                test_idx.append(i)
            else:
                train_idx.append(i)
        folds.append(
            {
                "fold": fold_idx + 1,
                "heldout": heldout,
                "train_idx": np.array(train_idx, dtype=np.int64),
                "test_idx": np.array(test_idx, dtype=np.int64),
            }
        )
    return folds


def load_biosample_metadata(summary_root: Path) -> dict[str, dict[str, str]]:
    rows = read_tsv(summary_root / "biosample_kraken2_rank_summary.tsv")
    return {row["biosample_accession"]: row for row in rows}


def load_rank_counts(summary_root: Path, rank_level: str) -> dict[str, dict[str, int]]:
    rows = read_tsv(summary_root / f"{rank_level}_level_long.tsv")
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        counts.setdefault(row["biosample_accession"], {})[row["taxon_name"]] = int(row["read_count"])
    return counts


def build_relative_abundance_matrix(
    sample_rows: list[dict[str, str]],
    counts_by_biosample: dict[str, dict[str, int]],
    train_taxa: list[str],
) -> np.ndarray:
    known_taxa = set(train_taxa)
    taxon_to_col = {taxon: idx for idx, taxon in enumerate(train_taxa)}
    x = np.zeros((len(sample_rows), len(train_taxa)), dtype=np.float64)
    for row_idx, row in enumerate(sample_rows):
        taxon_counts = counts_by_biosample[row["biosample_accession"]]
        denom = sum(float(count) for count in taxon_counts.values())
        denom = denom if denom > 0.0 else 1.0
        for taxon, count in taxon_counts.items():
            if taxon in known_taxa:
                x[row_idx, taxon_to_col[taxon]] = float(count) / denom
    return x


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=np.arange(len(ENV_ORDER)), average="macro", zero_division=0))


def fit_xgb(
    train_x: np.ndarray,
    train_y: np.ndarray,
    trial: dict[str, object],
    seed: int,
    n_jobs: int,
) -> XGBClassifier:
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(ENV_ORDER),
        n_estimators=int(trial["n_estimators"]),
        max_depth=int(trial["max_depth"]),
        learning_rate=float(trial["learning_rate"]),
        subsample=float(trial["subsample"]),
        colsample_bytree=float(trial["colsample_bytree"]),
        min_child_weight=float(trial["min_child_weight"]),
        reg_lambda=float(trial["reg_lambda"]),
        reg_alpha=float(trial["reg_alpha"]),
        gamma=float(trial["gamma"]),
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=n_jobs,
        tree_method="hist",
    )
    model.fit(train_x, train_y)
    return model


def trial_fieldnames() -> list[str]:
    return [
        "fold",
        "tag",
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "reg_lambda",
        "reg_alpha",
        "gamma",
        "chunk_label",
        "feature_mode",
        "rank_level",
        "model",
        "selection_protocol",
        "inner_cv_folds",
        "n_outer_train",
        "n_test",
        "validation_accuracy_mean",
        "validation_accuracy_sd",
        "validation_macro_f1_mean",
        "validation_macro_f1_sd",
        "validation_log_loss_mean",
        "validation_log_loss_sd",
        "mean_inner_train_samples",
        "mean_inner_val_samples",
        "mean_n_features_validation",
        "heldout_projects",
    ]


def prediction_fieldnames() -> list[str]:
    return [
        "fold",
        "trial_id",
        "environment",
        "benchmark_project_id",
        "biosample_accession",
        "run_accession",
        "true_label",
        "predicted_label",
        "correct",
    ]


def probability_fieldnames() -> list[str]:
    return [
        "fold",
        "trial_id",
        "environment",
        "benchmark_project_id",
        "biosample_accession",
        "run_accession",
        "true_label",
        "top1_label",
        "top1_probability",
        "top2_label",
        "top2_probability",
        *[f"prob_{label}" for label in ENV_ORDER],
    ]


def selected_summary_fields() -> list[str]:
    return [
        "fold",
        "chunk_label",
        "feature_mode",
        "rank_level",
        "model",
        "selection_protocol",
        "inner_cv_folds",
        "selected_trial_id",
        "validation_accuracy_mean",
        "validation_accuracy_sd",
        "validation_macro_f1_mean",
        "validation_macro_f1_sd",
        "validation_log_loss_mean",
        "validation_log_loss_sd",
        "test_accuracy",
        "test_macro_f1",
        "test_log_loss",
        "n_outer_train",
        "n_test",
        "n_features_train",
        "heldout_projects",
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "reg_lambda",
        "reg_alpha",
        "gamma",
    ]


def run_fold(
    *,
    fold: dict[str, object],
    trials: list[dict[str, object]],
    core_rows: list[dict[str, str]],
    metadata: dict[str, dict[str, str]],
    counts: dict[str, dict[str, int]],
    config_dir: Path,
    args: argparse.Namespace,
) -> None:
    fold_id = int(fold["fold"])
    train_rows = [metadata[core_rows[int(i)]["biosample_accession"]] for i in fold["train_idx"].tolist()]
    test_rows = [metadata[core_rows[int(i)]["biosample_accession"]] for i in fold["test_idx"].tolist()]
    inner_folds = make_project_heldout_folds(train_rows)

    label_to_idx = {label: idx for idx, label in enumerate(ENV_ORDER)}
    full_train_y = np.array([label_to_idx[row["environment"]] for row in train_rows], dtype=np.int64)
    test_y = np.array([label_to_idx[row["environment"]] for row in test_rows], dtype=np.int64)

    train_taxa_test = sorted({taxon for row in train_rows for taxon in counts[row["biosample_accession"]].keys()})
    full_train_x = build_relative_abundance_matrix(train_rows, counts, train_taxa_test)
    test_x = build_relative_abundance_matrix(test_rows, counts, train_taxa_test)

    trial_rows: list[dict[str, object]] = []
    best_trial_row: dict[str, object] | None = None
    best_sort_key: tuple[float, float] | None = None

    for trial in trials:
        inner_accs = []
        inner_macros = []
        inner_losses = []
        inner_train_sizes = []
        inner_val_sizes = []
        inner_feature_counts = []
        inner_layouts = []
        for inner_fold in inner_folds:
            inner_train_rows = [train_rows[int(i)] for i in inner_fold["train_idx"].tolist()]
            val_rows = [train_rows[int(i)] for i in inner_fold["test_idx"].tolist()]
            train_taxa_val = sorted(
                {taxon for row in inner_train_rows for taxon in counts[row["biosample_accession"]].keys()}
            )
            inner_train_x = build_relative_abundance_matrix(inner_train_rows, counts, train_taxa_val)
            val_x = build_relative_abundance_matrix(val_rows, counts, train_taxa_val)
            inner_train_y = np.array([label_to_idx[row["environment"]] for row in inner_train_rows], dtype=np.int64)
            val_y = np.array([label_to_idx[row["environment"]] for row in val_rows], dtype=np.int64)
            val_model = fit_xgb(
                inner_train_x,
                inner_train_y,
                trial,
                args.seed + fold_id * 100 + int(inner_fold["fold"]),
                args.xgb_n_jobs,
            )
            val_prob = np.asarray(val_model.predict_proba(val_x), dtype=np.float64)
            val_prob /= val_prob.sum(axis=1, keepdims=True)
            val_pred = np.argmax(val_prob, axis=1).astype(np.int64)
            inner_accs.append(float(accuracy_score(val_y, val_pred)))
            inner_macros.append(macro_f1(val_y, val_pred))
            inner_losses.append(float(log_loss(val_y, val_prob, labels=np.arange(len(ENV_ORDER)))))
            inner_train_sizes.append(len(inner_train_rows))
            inner_val_sizes.append(len(val_rows))
            inner_feature_counts.append(len(train_taxa_val))
            inner_layouts.append({env: inner_fold["heldout"][env] for env in ENV_ORDER})

        val_acc = float(np.mean(inner_accs))
        val_macro = float(np.mean(inner_macros))
        val_loss = float(np.mean(inner_losses))

        row = {
            **trial,
            "fold": fold_id,
            "chunk_label": args.chunk_label,
            "feature_mode": "classified_relative_abundance",
            "rank_level": args.rank_level,
            "model": "xgboost_nested_inner_cv",
            "selection_protocol": "per_outer_fold_nested_full_inner_cv",
            "inner_cv_folds": len(inner_folds),
            "n_outer_train": len(train_rows),
            "n_test": len(test_rows),
            "validation_accuracy_mean": f"{val_acc:.6f}",
            "validation_accuracy_sd": f"{float(np.std(inner_accs, ddof=1)):.6f}" if len(inner_accs) > 1 else "0.000000",
            "validation_macro_f1_mean": f"{val_macro:.6f}",
            "validation_macro_f1_sd": f"{float(np.std(inner_macros, ddof=1)):.6f}" if len(inner_macros) > 1 else "0.000000",
            "validation_log_loss_mean": f"{val_loss:.8f}",
            "validation_log_loss_sd": f"{float(np.std(inner_losses, ddof=1)):.8f}" if len(inner_losses) > 1 else "0.00000000",
            "mean_inner_train_samples": f"{float(np.mean(inner_train_sizes)):.2f}",
            "mean_inner_val_samples": f"{float(np.mean(inner_val_sizes)):.2f}",
            "mean_n_features_validation": f"{float(np.mean(inner_feature_counts)):.2f}",
            "heldout_projects": ";".join(f"{env}:{fold['heldout'][env]}" for env in ENV_ORDER),
        }
        trial_rows.append(row)
        sort_key = (val_macro, -val_loss)
        if best_sort_key is None or sort_key > best_sort_key:
            best_sort_key = sort_key
            best_trial_row = row

    if best_trial_row is None:
        raise RuntimeError(f"Fold {fold_id} produced no trial rows")

    selected_trial = next(trial for trial in trials if str(trial["tag"]) == str(best_trial_row["tag"]))
    test_model = fit_xgb(full_train_x, full_train_y, selected_trial, args.seed + fold_id, args.xgb_n_jobs)
    test_prob = np.asarray(test_model.predict_proba(test_x), dtype=np.float64)
    test_prob /= test_prob.sum(axis=1, keepdims=True)
    test_pred = np.argmax(test_prob, axis=1).astype(np.int64)
    test_acc = float(accuracy_score(test_y, test_pred))
    test_macro = macro_f1(test_y, test_pred)
    test_loss = float(log_loss(test_y, test_prob, labels=np.arange(len(ENV_ORDER))))

    prediction_rows: list[dict[str, object]] = []
    probability_rows: list[dict[str, object]] = []
    for row_idx, bios in enumerate(test_rows):
        pred_idx = int(test_pred[row_idx])
        prob_row = test_prob[row_idx]
        top2_idx = np.argsort(prob_row)[-2:][::-1]
        prediction_rows.append(
            {
                "fold": fold_id,
                "trial_id": selected_trial["tag"],
                "environment": bios["environment"],
                "benchmark_project_id": bios["benchmark_project_id"],
                "biosample_accession": bios["biosample_accession"],
                "run_accession": bios["run_accession"],
                "true_label": bios["environment"],
                "predicted_label": ENV_ORDER[pred_idx],
                "correct": str(bios["environment"] == ENV_ORDER[pred_idx]),
            }
        )
        probability_rows.append(
            {
                "fold": fold_id,
                "trial_id": selected_trial["tag"],
                "environment": bios["environment"],
                "benchmark_project_id": bios["benchmark_project_id"],
                "biosample_accession": bios["biosample_accession"],
                "run_accession": bios["run_accession"],
                "true_label": bios["environment"],
                "top1_label": ENV_ORDER[int(top2_idx[0])],
                "top1_probability": f"{float(prob_row[int(top2_idx[0])]):.8f}",
                "top2_label": ENV_ORDER[int(top2_idx[1])],
                "top2_probability": f"{float(prob_row[int(top2_idx[1])]):.8f}",
                **{f"prob_{label}": f"{float(prob_row[label_to_idx[label]]):.8f}" for label in ENV_ORDER},
            }
        )

    selected_summary = {
        "fold": fold_id,
        "chunk_label": args.chunk_label,
        "feature_mode": "classified_relative_abundance",
        "rank_level": args.rank_level,
        "model": "xgboost_nested_inner_cv",
        "selection_protocol": "per_outer_fold_nested_full_inner_cv",
        "inner_cv_folds": len(inner_folds),
        "selected_trial_id": selected_trial["tag"],
        "validation_accuracy_mean": best_trial_row["validation_accuracy_mean"],
        "validation_accuracy_sd": best_trial_row["validation_accuracy_sd"],
        "validation_macro_f1_mean": best_trial_row["validation_macro_f1_mean"],
        "validation_macro_f1_sd": best_trial_row["validation_macro_f1_sd"],
        "validation_log_loss_mean": best_trial_row["validation_log_loss_mean"],
        "validation_log_loss_sd": best_trial_row["validation_log_loss_sd"],
        "test_accuracy": f"{test_acc:.6f}",
        "test_macro_f1": f"{test_macro:.6f}",
        "test_log_loss": f"{test_loss:.8f}",
        "n_outer_train": len(train_rows),
        "n_test": len(test_rows),
        "n_features_train": len(train_taxa_test),
        "heldout_projects": ";".join(f"{env}:{fold['heldout'][env]}" for env in ENV_ORDER),
        "n_estimators": selected_trial["n_estimators"],
        "max_depth": selected_trial["max_depth"],
        "learning_rate": selected_trial["learning_rate"],
        "subsample": selected_trial["subsample"],
        "colsample_bytree": selected_trial["colsample_bytree"],
        "min_child_weight": selected_trial["min_child_weight"],
        "reg_lambda": selected_trial["reg_lambda"],
        "reg_alpha": selected_trial["reg_alpha"],
        "gamma": selected_trial["gamma"],
    }

    write_tsv(config_dir / f"fold_{fold_id}_trial_summary.tsv", trial_rows, trial_fieldnames())
    write_tsv(config_dir / f"fold_{fold_id}_selected_summary.tsv", [selected_summary], selected_summary_fields())
    write_tsv(config_dir / f"fold_{fold_id}_selected_predictions.tsv", prediction_rows, prediction_fieldnames())
    write_tsv(
        config_dir / f"fold_{fold_id}_selected_prediction_probabilities.tsv",
        probability_rows,
        probability_fieldnames(),
    )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    config_dir = out_root / f"{args.rank_level}_level" / "environment_prediction" / "xgboost_nested_outerfold"
    config_dir.mkdir(parents=True, exist_ok=True)

    core_rows = load_core_rows(Path(args.run_index))
    folds = make_folds(core_rows)
    if args.outer_fold is not None:
        folds = [fold for fold in folds if int(fold["fold"]) == int(args.outer_fold)]
        if not folds:
            raise RuntimeError(f"Requested outer fold {args.outer_fold} not found")

    summary_root = Path(args.summary_root)
    metadata = load_biosample_metadata(summary_root)
    counts = load_rank_counts(summary_root, args.rank_level)
    trials = reference_trials(args.rank_level) + [
        sample_random_trial(rng, i) for i in range(1, args.n_random_trials + 1)
    ]
    candidate_panel_rows = [
        {
            "trial_id": trial["tag"],
            "n_estimators": trial["n_estimators"],
            "max_depth": trial["max_depth"],
            "learning_rate": f"{float(trial['learning_rate']):.8g}",
            "subsample": f"{float(trial['subsample']):.8g}",
            "colsample_bytree": f"{float(trial['colsample_bytree']):.8g}",
            "min_child_weight": f"{float(trial['min_child_weight']):.8g}",
            "reg_lambda": f"{float(trial['reg_lambda']):.8g}",
            "reg_alpha": f"{float(trial['reg_alpha']):.8g}",
            "gamma": f"{float(trial['gamma']):.8g}",
            "seed": args.seed,
        }
        for trial in trials
    ]
    write_tsv(
        config_dir / "xgb_candidate_panel.tsv",
        candidate_panel_rows,
        [
            "trial_id",
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "reg_lambda",
            "reg_alpha",
            "gamma",
            "seed",
        ],
    )
    if args.outer_fold is None or int(args.outer_fold) == 1:
        write_tsv(
            config_dir / "trial_manifest.tsv",
            trials,
            [
                "tag",
                "n_estimators",
                "max_depth",
                "learning_rate",
                "subsample",
                "colsample_bytree",
                "min_child_weight",
                "reg_lambda",
                "reg_alpha",
                "gamma",
            ],
        )

    for fold in folds:
        run_fold(
            fold=fold,
            trials=trials,
            core_rows=core_rows,
            metadata=metadata,
            counts=counts,
            config_dir=config_dir,
            args=args,
        )


if __name__ == "__main__":
    main()
