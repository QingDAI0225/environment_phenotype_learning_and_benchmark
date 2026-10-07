#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss

from method_benchmark_common import load_core_rows, read_tsv, write_tsv


ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]
RANK_LEVELS = ["family", "genus", "species"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-index", required=True)
    parser.add_argument("--kraken-summary-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--max-iter", type=int, default=4000)
    parser.add_argument("--prevalence-min-samples", type=int, default=3)
    parser.add_argument("--pseudo-count", type=float, default=1e-3)
    parser.add_argument("--transform", choices=["raw", "log1p", "clr"], default="clr")
    parser.add_argument("--outer-fold", type=int, default=None, help="Optional 1-based outer fold to run.")
    parser.add_argument(
        "--rank-level",
        action="append",
        choices=RANK_LEVELS,
        default=[],
        help="Optional rank levels to run. Default: all.",
    )
    parser.add_argument("--c-grid", default="0.01,0.03,0.1,0.3,1,3,10")
    parser.add_argument("--l1-ratio-grid", default="0.1,0.3,0.5,0.7,0.9")
    return parser.parse_args()


def parse_float_grid(text: str) -> list[float]:
    values = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(float(item))
    if not values:
        raise RuntimeError("Parsed empty hyperparameter grid")
    return values


def json_dumps_sorted(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def load_biosample_metadata(summary_root: Path, rank_level: str) -> dict[str, dict[str, str]]:
    rows = read_tsv(summary_root / "biosample_kraken2_rank_summary.tsv")
    metadata: dict[str, dict[str, str]] = {}
    for row in rows:
        metadata[row["biosample_accession"]] = {
            "biosample_accession": row["biosample_accession"],
            "environment": row["environment"],
            "benchmark_project_id": row["benchmark_project_id"],
            "run_accession": row["run_accession"],
            "unclassified_reads": row["unclassified_reads"],
            f"{rank_level}_other_assigned_reads": row[f"{rank_level}_other_assigned_reads"],
        }
    return metadata


def load_rank_counts(summary_root: Path, rank_level: str) -> dict[str, dict[str, int]]:
    rows = read_tsv(summary_root / f"{rank_level}_level_long.tsv")
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    for row in rows:
        counts[row["biosample_accession"]][row["taxon_name"]] = int(row["read_count"])
    return counts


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


def build_count_matrix(
    sample_rows: list[dict[str, str]],
    counts_by_biosample: dict[str, dict[str, int]],
    taxa: list[str],
) -> np.ndarray:
    taxon_to_col = {taxon: idx for idx, taxon in enumerate(taxa)}
    x = np.zeros((len(sample_rows), len(taxa)), dtype=np.float64)
    for row_idx, row in enumerate(sample_rows):
        taxon_counts = counts_by_biosample[row["biosample_accession"]]
        for taxon, count in taxon_counts.items():
            col_idx = taxon_to_col.get(taxon)
            if col_idx is not None:
                x[row_idx, col_idx] = float(count)
    return x


def select_train_taxa(
    train_rows: list[dict[str, str]],
    counts_by_biosample: dict[str, dict[str, int]],
    min_samples: int,
) -> list[str]:
    prevalence: dict[str, int] = defaultdict(int)
    for row in train_rows:
        for taxon, count in counts_by_biosample[row["biosample_accession"]].items():
            if count > 0:
                prevalence[taxon] += 1
    return sorted([taxon for taxon, n in prevalence.items() if n >= min_samples])


def closure(x_counts: np.ndarray, pseudo_count: float) -> np.ndarray:
    x = x_counts + pseudo_count
    row_sums = x.sum(axis=1, keepdims=True)
    row_sums[row_sums <= 0.0] = 1.0
    return x / row_sums


def clr_transform(x_counts: np.ndarray, pseudo_count: float) -> np.ndarray:
    rel = closure(x_counts, pseudo_count)
    log_rel = np.log(rel)
    return log_rel - log_rel.mean(axis=1, keepdims=True)


def apply_transform(x_counts: np.ndarray, transform: str, pseudo_count: float) -> np.ndarray:
    if x_counts.shape[1] == 0:
        return x_counts.astype(np.float64, copy=False)
    if transform == "raw":
        return closure(x_counts, pseudo_count)
    if transform == "log1p":
        return np.log1p(closure(x_counts, pseudo_count))
    if transform == "clr":
        return clr_transform(x_counts, pseudo_count)
    raise RuntimeError(f"Unsupported transform: {transform}")


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if train_x.shape[1] == 0:
        return train_x, test_x
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std


def fit_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    c_value: float,
    l1_ratio: float,
    seed: int,
    max_iter: int,
) -> tuple[LogisticRegression, bool]:
    model = LogisticRegression(
        solver="saga",
        penalty="elasticnet",
        C=c_value,
        l1_ratio=l1_ratio,
        max_iter=max_iter,
        random_state=seed,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train_x, train_y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, converged


def predict_metrics(
    model: LogisticRegression,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    pred = model.predict(x).astype(np.int64)
    prob = np.asarray(model.predict_proba(x), dtype=np.float64)
    prob /= prob.sum(axis=1, keepdims=True)
    accuracy = float(accuracy_score(y, pred))
    macro = float(f1_score(y, pred, labels=np.arange(len(ENV_ORDER)), average="macro", zero_division=0))
    loss = float(log_loss(y, prob, labels=np.arange(len(ENV_ORDER))))
    return pred, prob, accuracy, macro, loss


def trial_fieldnames() -> list[str]:
    return [
        "fold",
        "trial_id",
        "c_value",
        "l1_ratio",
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
        "mean_validation_n_nonzero_coefficients",
        "mean_validation_max_n_iter",
        "all_validation_folds_converged",
        "selection_eligible",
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
        "c_value",
        "l1_ratio",
        "transform",
        "prevalence_min_samples",
        "pseudo_count",
        "test_n_nonzero_coefficients",
        "test_max_n_iter",
        "test_converged",
    ]


def run_fold_for_rank(
    *,
    fold_spec: dict[str, object],
    sample_rows: list[dict[str, str]],
    counts_by_biosample: dict[str, dict[str, int]],
    trials: list[dict[str, object]],
    label_to_idx: dict[str, int],
    args: argparse.Namespace,
    config_dir: Path,
    rank_level: str,
) -> None:
    fold_id = int(fold_spec["fold"])
    train_rows = [sample_rows[i] for i in fold_spec["train_idx"].tolist()]
    test_rows = [sample_rows[i] for i in fold_spec["test_idx"].tolist()]
    inner_folds = make_project_heldout_folds(train_rows)

    full_train_y = np.array([label_to_idx[row["environment"]] for row in train_rows], dtype=np.int64)
    test_y = np.array([label_to_idx[row["environment"]] for row in test_rows], dtype=np.int64)

    trial_rows: list[dict[str, object]] = []
    best_trial_row: dict[str, object] | None = None
    best_sort_key: tuple[float, float] | None = None

    for trial in trials:
        inner_accs = []
        inner_macros = []
        inner_losses = []
        inner_nonzero = []
        inner_max_iter = []
        inner_converged = []
        inner_train_sizes = []
        inner_val_sizes = []
        inner_feature_counts = []

        for inner_fold in inner_folds:
            inner_train_rows = [train_rows[int(i)] for i in inner_fold["train_idx"].tolist()]
            val_rows = [train_rows[int(i)] for i in inner_fold["test_idx"].tolist()]
            inner_train_y = np.array([label_to_idx[row["environment"]] for row in inner_train_rows], dtype=np.int64)
            val_y = np.array([label_to_idx[row["environment"]] for row in val_rows], dtype=np.int64)

            taxa_for_val = select_train_taxa(inner_train_rows, counts_by_biosample, args.prevalence_min_samples)
            train_counts_val = build_count_matrix(inner_train_rows, counts_by_biosample, taxa_for_val)
            val_counts = build_count_matrix(val_rows, counts_by_biosample, taxa_for_val)
            train_x_val = apply_transform(train_counts_val, args.transform, args.pseudo_count)
            val_x = apply_transform(val_counts, args.transform, args.pseudo_count)
            train_x_val, val_x = standardize(train_x_val, val_x)

            model_val, converged_val = fit_model(
                train_x_val,
                inner_train_y,
                float(trial["c_value"]),
                float(trial["l1_ratio"]),
                args.seed + fold_id * 100 + int(inner_fold["fold"]),
                args.max_iter,
            )
            _, _, val_acc_i, val_macro_i, val_loss_i = predict_metrics(model_val, val_x, val_y)
            inner_accs.append(val_acc_i)
            inner_macros.append(val_macro_i)
            inner_losses.append(val_loss_i)
            inner_nonzero.append(int(np.sum(np.abs(model_val.coef_) > 1e-8)))
            inner_max_iter.append(int(np.max(np.atleast_1d(model_val.n_iter_))))
            inner_converged.append(bool(converged_val))
            inner_train_sizes.append(len(inner_train_rows))
            inner_val_sizes.append(len(val_rows))
            inner_feature_counts.append(len(taxa_for_val))

        val_acc = float(np.mean(inner_accs))
        val_macro = float(np.mean(inner_macros))
        val_loss = float(np.mean(inner_losses))

        row = {
            "fold": fold_id,
            "trial_id": trial["trial_id"],
            "c_value": f"{float(trial['c_value']):.8g}",
            "l1_ratio": f"{float(trial['l1_ratio']):.8g}",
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
            "mean_validation_n_nonzero_coefficients": f"{float(np.mean(inner_nonzero)):.6f}",
            "mean_validation_max_n_iter": f"{float(np.mean(inner_max_iter)):.6f}",
            "all_validation_folds_converged": str(all(inner_converged)),
            "selection_eligible": str(all(inner_converged)),
            "mean_inner_train_samples": f"{float(np.mean(inner_train_sizes)):.2f}",
            "mean_inner_val_samples": f"{float(np.mean(inner_val_sizes)):.2f}",
            "mean_n_features_validation": f"{float(np.mean(inner_feature_counts)):.2f}",
            "heldout_projects": ";".join(f"{env}:{fold_spec['heldout'][env]}" for env in ENV_ORDER),
        }
        trial_rows.append(row)
        if all(inner_converged):
            sort_key = (val_macro, -val_loss)
            if best_sort_key is None or sort_key > best_sort_key:
                best_sort_key = sort_key
                best_trial_row = row

    if best_trial_row is None:
        raise RuntimeError(
            f"Fold {fold_id} produced no candidate with all inner fits converged"
        )

    selected_trial = next(trial for trial in trials if str(trial["trial_id"]) == str(best_trial_row["trial_id"]))
    taxa_for_test = select_train_taxa(train_rows, counts_by_biosample, args.prevalence_min_samples)
    train_counts_test = build_count_matrix(train_rows, counts_by_biosample, taxa_for_test)
    test_counts = build_count_matrix(test_rows, counts_by_biosample, taxa_for_test)
    train_x_test = apply_transform(train_counts_test, args.transform, args.pseudo_count)
    test_x = apply_transform(test_counts, args.transform, args.pseudo_count)
    train_x_test, test_x = standardize(train_x_test, test_x)

    model_test, converged_test = fit_model(
        train_x_test,
        full_train_y,
        float(selected_trial["c_value"]),
        float(selected_trial["l1_ratio"]),
        args.seed + fold_id,
        args.max_iter,
    )
    test_pred, test_prob, test_acc, test_macro, test_loss = predict_metrics(model_test, test_x, test_y)
    test_nonzero = int(np.sum(np.abs(model_test.coef_) > 1e-8))
    test_max_n_iter = int(np.max(np.atleast_1d(model_test.n_iter_)))

    prediction_rows: list[dict[str, object]] = []
    probability_rows: list[dict[str, object]] = []
    for row_idx, row in enumerate(test_rows):
        pred_idx = int(test_pred[row_idx])
        prob_row = test_prob[row_idx]
        top2_idx = np.argsort(prob_row)[-2:][::-1]
        prediction_rows.append(
            {
                "fold": fold_id,
                "trial_id": selected_trial["trial_id"],
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "biosample_accession": row["biosample_accession"],
                "run_accession": row["run_accession"],
                "true_label": row["environment"],
                "predicted_label": ENV_ORDER[pred_idx],
                "correct": str(row["environment"] == ENV_ORDER[pred_idx]),
            }
        )
        probability_rows.append(
            {
                "fold": fold_id,
                "trial_id": selected_trial["trial_id"],
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "biosample_accession": row["biosample_accession"],
                "run_accession": row["run_accession"],
                "true_label": row["environment"],
                "top1_label": ENV_ORDER[int(top2_idx[0])],
                "top1_probability": f"{float(prob_row[int(top2_idx[0])]):.8f}",
                "top2_label": ENV_ORDER[int(top2_idx[1])],
                "top2_probability": f"{float(prob_row[int(top2_idx[1])]):.8f}",
                **{f"prob_{label}": f"{float(prob_row[label_to_idx[label]]):.8f}" for label in ENV_ORDER},
            }
        )

    selected_summary = {
        "fold": fold_id,
        "rank_level": rank_level,
        "model": "multinomial_elastic_net_nested_inner_cv",
        "selection_protocol": "per_outer_fold_nested_full_inner_cv",
        "inner_cv_folds": len(inner_folds),
        "selected_trial_id": selected_trial["trial_id"],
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
        "n_features_train": len(taxa_for_test),
        "heldout_projects": ";".join(f"{env}:{fold_spec['heldout'][env]}" for env in ENV_ORDER),
        "c_value": f"{float(selected_trial['c_value']):.8g}",
        "l1_ratio": f"{float(selected_trial['l1_ratio']):.8g}",
        "transform": args.transform,
        "prevalence_min_samples": args.prevalence_min_samples,
        "pseudo_count": args.pseudo_count,
        "test_n_nonzero_coefficients": test_nonzero,
        "test_max_n_iter": test_max_n_iter,
        "test_converged": str(converged_test),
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
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    c_grid = parse_float_grid(args.c_grid)
    l1_ratio_grid = parse_float_grid(args.l1_ratio_grid)
    trials = [
        {"trial_id": f"elastic_{idx:03d}", "c_value": c_value, "l1_ratio": l1_ratio}
        for idx, (c_value, l1_ratio) in enumerate(itertools.product(c_grid, l1_ratio_grid), start=1)
    ]
    candidate_panel_rows = [
        {
            "trial_id": trial["trial_id"],
            "c_value": f"{float(trial['c_value']):.8g}",
            "l1_ratio": f"{float(trial['l1_ratio']):.8g}",
            "seed": args.seed,
        }
        for trial in trials
    ]
    if args.outer_fold is None or int(args.outer_fold) == 1:
        write_tsv(
            out_root / "elastic_net_candidate_panel.tsv",
            candidate_panel_rows,
            ["trial_id", "c_value", "l1_ratio", "seed"],
        )
        write_tsv(out_root / "elastic_net_trial_manifest.tsv", trials, ["trial_id", "c_value", "l1_ratio"])

    core_rows = load_core_rows(Path(args.run_index))
    core_biosamples = {row["biosample_accession"] for row in core_rows}
    label_to_idx = {label: idx for idx, label in enumerate(ENV_ORDER)}
    rank_levels = args.rank_level if args.rank_level else list(RANK_LEVELS)
    summary_root = Path(args.kraken_summary_root)

    for rank_level in rank_levels:
        metadata_by_biosample = load_biosample_metadata(summary_root, rank_level)
        counts_by_biosample = load_rank_counts(summary_root, rank_level)
        sample_rows = sorted(
            [metadata_by_biosample[b] for b in core_biosamples],
            key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]),
        )
        outer_folds = make_project_heldout_folds(sample_rows)
        config_dir = out_root / f"{rank_level}_level" / "environment_prediction" / "multinomial_elastic_net_nested_outerfold"
        config_dir.mkdir(parents=True, exist_ok=True)

        selected_folds = outer_folds
        if args.outer_fold is not None:
            selected_folds = [fold for fold in outer_folds if int(fold["fold"]) == int(args.outer_fold)]
            if not selected_folds:
                raise RuntimeError(f"Requested outer fold {args.outer_fold} not found for rank {rank_level}")

        for fold_spec in selected_folds:
            run_fold_for_rank(
                fold_spec=fold_spec,
                sample_rows=sample_rows,
                counts_by_biosample=counts_by_biosample,
                trials=trials,
                label_to_idx=label_to_idx,
                args=args,
                config_dir=config_dir,
                rank_level=rank_level,
            )


if __name__ == "__main__":
    main()
