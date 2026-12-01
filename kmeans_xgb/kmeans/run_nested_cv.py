#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from method_benchmark_common import write_tsv


ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--candidate-dir", action="append", required=True, help="Direct feature-cache config dir.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=20260629)
    p.add_argument("--n-random-trials", type=int, default=22)
    p.add_argument("--xgb-n-jobs", type=int, default=8)
    p.add_argument("--outer-fold", type=int, default=None)
    p.add_argument("--skip-root-aggregate", action="store_true")
    return p.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = []
        for raw_row in reader:
            row = {}
            for key, value in raw_row.items():
                clean_key = key.rstrip("\r") if key is not None else key
                clean_value = value.rstrip("\r") if isinstance(value, str) else value
                row[clean_key] = clean_value
            rows.append(row)
        return rows


def json_dumps_sorted(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def loguniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def reference_trials() -> list[dict[str, object]]:
    return [
        {
            "trial_id": "trial00",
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
            "seed": 20260629,
        },
        {
            "trial_id": "trial01",
            "tag": "xgb_sparse_ref",
            "n_estimators": 500,
            "max_depth": 2,
            "learning_rate": 0.04,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "min_child_weight": 3.0,
            "reg_lambda": 5.0,
            "reg_alpha": 0.5,
            "gamma": 0.1,
            "seed": 20260630,
        },
    ]


def sample_random_trials(seed: int, n_random_trials: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    rows = []
    for idx in range(n_random_trials):
        rows.append(
            {
                "trial_id": f"trial{idx + 2:02d}",
                "tag": f"random_{idx + 1:02d}",
                "n_estimators": int(rng.integers(200, 1001)),
                "max_depth": int(rng.integers(2, 6)),
                "learning_rate": loguniform(rng, 0.02, 0.10),
                "subsample": float(rng.uniform(0.6, 1.0)),
                "colsample_bytree": float(rng.uniform(0.3, 1.0)),
                "min_child_weight": loguniform(rng, 1.0, 12.0),
                "reg_lambda": loguniform(rng, 1.0, 25.0),
                "reg_alpha": float(rng.uniform(0.0, 2.5)),
                "gamma": float(rng.uniform(0.0, 0.5)),
                "seed": int(seed + 100 + idx),
            }
        )
    return rows


def build_candidate_panel(seed: int, n_random_trials: int) -> list[dict[str, object]]:
    return reference_trials() + sample_random_trials(seed, n_random_trials)


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std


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


def load_candidate_dir(candidate_dir: Path) -> dict[str, object]:
    centroid_manifest = candidate_dir / "centroid_feature_manifest.tsv"
    abundance_manifest = candidate_dir / "cache_manifest.tsv"
    if centroid_manifest.exists():
        manifest_rows = read_tsv(centroid_manifest)
        if len(manifest_rows) != 1:
            raise RuntimeError(f"Expected one row in {centroid_manifest}")
        manifest = manifest_rows[0]
        family = "centroiddiag"
        train_name = "train_biosample_centroid_features.tsv"
        test_name = "test_biosample_centroid_features.tsv"
        feature_prefixes = ("abundance_", "mean_dist_", "sd_dist_", "high_dist_frac_")
        feature_dim = int(manifest["feature_dim"])
    elif abundance_manifest.exists():
        manifest_rows = read_tsv(abundance_manifest)
        if len(manifest_rows) != 1:
            raise RuntimeError(f"Expected one row in {abundance_manifest}")
        manifest = manifest_rows[0]
        family = "abundance"
        train_name = "train_biosample_cluster_abundance.tsv"
        test_name = "test_biosample_cluster_abundance.tsv"
        feature_prefixes = ("cluster_",)
        feature_dim = int(manifest["k"])
    else:
        raise RuntimeError(f"No recognized manifest in {candidate_dir}")

    k_value = int(manifest["k"])
    fold_data: dict[int, dict[str, object]] = {}
    fold_dirs = sorted(candidate_dir.glob("fold_*"))
    if not fold_dirs:
        raise RuntimeError(f"No fold dirs in {candidate_dir}")
    for fold_dir in fold_dirs:
        fold_id = int(fold_dir.name.split("_")[1])
        train_rows = read_tsv(fold_dir / train_name)
        test_rows = read_tsv(fold_dir / test_name)
        feature_cols = [
            key for key in train_rows[0].keys()
            if any(key.startswith(prefix) for prefix in feature_prefixes)
        ]
        train_rows = sorted(train_rows, key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]))
        test_rows = sorted(test_rows, key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]))
        train_x = np.array([[float(row[col]) for col in feature_cols] for row in train_rows], dtype=np.float64)
        test_x = np.array([[float(row[col]) for col in feature_cols] for row in test_rows], dtype=np.float64)
        heldout_path = fold_dir / "heldout_projects.tsv"
        if heldout_path.exists():
            heldout_rows = read_tsv(heldout_path)
            heldout = {row["environment"]: row["heldout_benchmark_project_id"] for row in heldout_rows}
        else:
            heldout_projects_by_env: dict[str, set[str]] = defaultdict(set)
            for row in test_rows:
                heldout_projects_by_env[row["environment"]].add(row["benchmark_project_id"])
            heldout = {}
            for env, projects in heldout_projects_by_env.items():
                if len(projects) != 1:
                    raise RuntimeError(
                        f"Cannot infer heldout project for {candidate_dir} fold {fold_id} env {env}: {sorted(projects)}"
                    )
                heldout[env] = next(iter(projects))
        fold_data[fold_id] = {
            "train_rows": train_rows,
            "test_rows": test_rows,
            "train_x": train_x,
            "test_x": test_x,
            "heldout": heldout,
            "feature_cols": feature_cols,
        }

    return {
        "candidate_dir": str(candidate_dir),
        "family": family,
        "k": k_value,
        "feature_dim": feature_dim,
        "manifest": manifest,
        "fold_data": fold_data,
    }


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    candidate_panel = build_candidate_panel(args.seed, args.n_random_trials)
    write_tsv(
        out_root / "xgb_candidate_panel.tsv",
        candidate_panel,
        [
            "trial_id",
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
            "seed",
        ],
    )

    candidates = [load_candidate_dir(Path(path)) for path in args.candidate_dir]
    outer_folds = sorted(set(candidates[0]["fold_data"].keys()))
    for candidate in candidates[1:]:
        if sorted(set(candidate["fold_data"].keys())) != outer_folds:
            raise RuntimeError("Candidate outer folds do not match")
    if args.outer_fold is not None:
        outer_folds = [fold for fold in outer_folds if fold == args.outer_fold]
        if not outer_folds:
            raise RuntimeError(f"Outer fold {args.outer_fold} not present")

    label_to_idx = {label: idx for idx, label in enumerate(ENV_ORDER)}
    fold_summary_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    for outer_fold_id in outer_folds:
        fold_out_dir = out_root / f"outer_fold_{outer_fold_id:02d}"
        fold_out_dir.mkdir(parents=True, exist_ok=True)

        selected_path = fold_out_dir / f"fold_{outer_fold_id}_selected_summary.tsv"
        if selected_path.exists():
            selected_rows = read_tsv(selected_path)
            if len(selected_rows) == 1:
                fold_summary_rows.append(selected_rows[0])
                pred_path = fold_out_dir / "predictions.tsv"
                if pred_path.exists():
                    prediction_rows.extend(read_tsv(pred_path))
                continue

        all_trial_rows: list[dict[str, object]] = []
        best_per_candidate: list[dict[str, object]] = []

        for candidate in candidates:
            fold_blob = candidate["fold_data"][outer_fold_id]
            train_rows = fold_blob["train_rows"]
            train_x_full = fold_blob["train_x"]
            inner_folds = make_project_heldout_folds(train_rows)
            train_y_full = np.array([label_to_idx[row["environment"]] for row in train_rows], dtype=np.int64)

            best_trial_row: dict[str, object] | None = None
            for trial in candidate_panel:
                inner_scores: list[float] = []
                inner_losses: list[float] = []
                for inner_fold in inner_folds:
                    inner_train_idx = inner_fold["train_idx"]
                    inner_val_idx = inner_fold["test_idx"]
                    inner_train_x_raw = train_x_full[inner_train_idx]
                    inner_val_x_raw = train_x_full[inner_val_idx]
                    inner_train_y = train_y_full[inner_train_idx]
                    inner_val_y = train_y_full[inner_val_idx]
                    inner_train_x, inner_val_x = standardize(inner_train_x_raw, inner_val_x_raw)
                    model = fit_xgb(
                        inner_train_x,
                        inner_train_y,
                        trial,
                        int(trial["seed"]) + outer_fold_id * 100 + int(inner_fold["fold"]),
                        args.xgb_n_jobs,
                    )
                    val_pred = model.predict(inner_val_x).astype(np.int64)
                    val_prob = model.predict_proba(inner_val_x)
                    inner_scores.append(macro_f1(inner_val_y, val_pred))
                    inner_losses.append(
                        float(log_loss(inner_val_y, val_prob, labels=np.arange(len(ENV_ORDER))))
                    )

                trial_row = {
                    "outer_fold": outer_fold_id,
                    "candidate_family": candidate["family"],
                    "k": int(candidate["k"]),
                    "feature_dim": int(candidate["feature_dim"]),
                    "candidate_dir": candidate["candidate_dir"],
                    "trial_id": trial["trial_id"],
                    "tag": trial["tag"],
                    "n_estimators": int(trial["n_estimators"]),
                    "max_depth": int(trial["max_depth"]),
                    "learning_rate": float(trial["learning_rate"]),
                    "subsample": float(trial["subsample"]),
                    "colsample_bytree": float(trial["colsample_bytree"]),
                    "min_child_weight": float(trial["min_child_weight"]),
                    "reg_lambda": float(trial["reg_lambda"]),
                    "reg_alpha": float(trial["reg_alpha"]),
                    "gamma": float(trial["gamma"]),
                    "inner_cv_folds": len(inner_folds),
                    "validation_macro_f1_mean": float(np.mean(inner_scores)),
                    "validation_macro_f1_sd": float(np.std(inner_scores, ddof=1)) if len(inner_scores) > 1 else 0.0,
                    "validation_logloss_mean": float(np.mean(inner_losses)),
                    "heldout_projects": json_dumps_sorted(fold_blob["heldout"]),
                }
                all_trial_rows.append(trial_row)
                if best_trial_row is None:
                    best_trial_row = trial_row
                else:
                    current = (float(trial_row["validation_macro_f1_mean"]), -float(trial_row["validation_logloss_mean"]))
                    best = (float(best_trial_row["validation_macro_f1_mean"]), -float(best_trial_row["validation_logloss_mean"]))
                    if current > best:
                        best_trial_row = trial_row

            assert best_trial_row is not None
            best_per_candidate.append(best_trial_row)

        write_tsv(
            fold_out_dir / "candidate_fullcv.tsv",
            all_trial_rows,
            [
                "outer_fold",
                "candidate_family",
                "k",
                "feature_dim",
                "candidate_dir",
                "trial_id",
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
                "inner_cv_folds",
                "validation_macro_f1_mean",
                "validation_macro_f1_sd",
                "validation_logloss_mean",
                "heldout_projects",
            ],
        )
        write_tsv(
            fold_out_dir / "candidate_best_trials.tsv",
            best_per_candidate,
            [
                "outer_fold",
                "candidate_family",
                "k",
                "feature_dim",
                "candidate_dir",
                "trial_id",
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
                "inner_cv_folds",
                "validation_macro_f1_mean",
                "validation_macro_f1_sd",
                "validation_logloss_mean",
                "heldout_projects",
            ],
        )

        selected = sorted(
            best_per_candidate,
            key=lambda row: (float(row["validation_macro_f1_mean"]), -float(row["validation_logloss_mean"])),
            reverse=True,
        )[0]
        selected_candidate = next(
            candidate for candidate in candidates
            if candidate["family"] == selected["candidate_family"]
            and int(candidate["k"]) == int(selected["k"])
            and candidate["candidate_dir"] == selected["candidate_dir"]
        )
        selected_fold = selected_candidate["fold_data"][outer_fold_id]
        outer_train_rows = selected_fold["train_rows"]
        outer_test_rows = selected_fold["test_rows"]
        outer_train_x_raw = selected_fold["train_x"]
        outer_test_x_raw = selected_fold["test_x"]
        outer_train_y = np.array([label_to_idx[row["environment"]] for row in outer_train_rows], dtype=np.int64)
        outer_test_y = np.array([label_to_idx[row["environment"]] for row in outer_test_rows], dtype=np.int64)
        outer_train_x, outer_test_x = standardize(outer_train_x_raw, outer_test_x_raw)
        model = fit_xgb(
            outer_train_x,
            outer_train_y,
            selected,
            args.seed + 1000 + outer_fold_id,
            args.xgb_n_jobs,
        )
        outer_pred = model.predict(outer_test_x).astype(np.int64)
        outer_prob = model.predict_proba(outer_test_x)
        fold_acc = float(accuracy_score(outer_test_y, outer_pred))
        fold_macro = macro_f1(outer_test_y, outer_pred)

        per_fold_prediction_rows: list[dict[str, object]] = []
        for row, pred_idx, prob_row in zip(outer_test_rows, outer_pred.tolist(), outer_prob.tolist(), strict=True):
            out_row = {
                "outer_fold": outer_fold_id,
                "candidate_family": selected["candidate_family"],
                "k": int(selected["k"]),
                "trial_id": selected["trial_id"],
                "tag": selected["tag"],
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "biosample_accession": row["biosample_accession"],
                "run_accession": row["run_accession"],
                "true_label": row["environment"],
                "predicted_label": ENV_ORDER[pred_idx],
                "correct": str(row["environment"] == ENV_ORDER[pred_idx]),
            }
            for label in ENV_ORDER:
                out_row[f"prob_{label}"] = f"{float(prob_row[label_to_idx[label]]):.8f}"
            per_fold_prediction_rows.append(out_row)
            prediction_rows.append(out_row)
        write_tsv(
            fold_out_dir / "predictions.tsv",
            per_fold_prediction_rows,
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

        selected_row = {
            "fold": outer_fold_id,
            "model": "kmeans_centroid_xgb_nested_inner_cv",
            "selection_protocol": "per_outer_fold_nested_inner_cv",
            "candidate_family": selected["candidate_family"],
            "k": int(selected["k"]),
            "feature_dim": int(selected["feature_dim"]),
            "selected_trial_id": selected["trial_id"],
            "selected_tag": selected["tag"],
            "n_estimators": int(selected["n_estimators"]),
            "max_depth": int(selected["max_depth"]),
            "learning_rate": float(selected["learning_rate"]),
            "subsample": float(selected["subsample"]),
            "colsample_bytree": float(selected["colsample_bytree"]),
            "min_child_weight": float(selected["min_child_weight"]),
            "reg_lambda": float(selected["reg_lambda"]),
            "reg_alpha": float(selected["reg_alpha"]),
            "gamma": float(selected["gamma"]),
            "validation_macro_f1_mean": float(selected["validation_macro_f1_mean"]),
            "validation_macro_f1_sd": float(selected["validation_macro_f1_sd"]),
            "validation_logloss_mean": float(selected["validation_logloss_mean"]),
            "test_accuracy": fold_acc,
            "test_macro_f1": fold_macro,
            "heldout_projects": selected["heldout_projects"],
        }
        write_tsv(
            selected_path,
            [selected_row],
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
        fold_summary_rows.append(selected_row)

    if not fold_summary_rows:
        raise RuntimeError("No outer folds were processed")

    if args.skip_root_aggregate or args.outer_fold is not None:
        return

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
        "selected_candidate_counts": json_dumps_sorted(
            {f"{family}_k{k}": count for (family, k), count in sorted(selected_counter.items())}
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
