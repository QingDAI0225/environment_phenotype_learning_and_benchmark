#!/usr/bin/env python3
"""Depth-specific nested XGBoost or elastic-net taxonomy classification."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss

from common import (DEPTHS, checked_complete, complete, kraken_counts, manifest,
                    normalized_probabilities, panel, read_ids, sha256,
                    write_json_immutable, write_tsv_immutable)
from run_xgb_nested_cv import (ENV_ORDER, build_relative_abundance_matrix, fit_xgb,
                               reference_trials, sample_random_trial)
from run_elastic_net_nested_cv import (apply_transform, build_count_matrix, fit_model,
                                       select_train_taxa)
from io_utils import stable_seed
from splits import split_sample_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("xgb", "elastic_net"), required=True)
    parser.add_argument("--rank", choices=("family", "genus", "species"), required=True)
    parser.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    parser.add_argument("--outer-fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--train-replicate", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--selected-depth-root", type=Path)
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--xgb-random-trials", type=int, default=16)
    parser.add_argument("--align-main", action="store_true")
    parser.add_argument("--xgb-jobs", type=int, default=4)
    parser.add_argument("--enet-max-iter", type=int, default=4000)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def metric(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(y, p.argmax(axis=1), labels=np.arange(5), average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, p.argmax(axis=1))),
        "log_loss": float(log_loss(y, p, labels=np.arange(5))),
    }


def candidates(method: str, rank: str, depth: int,
               align_main: bool = False) -> tuple[list[dict], np.random.Generator] | list[dict]:
    if method == "xgb":
        rng = np.random.default_rng(20260601 if align_main else
                                    stable_seed(1729, "depth_xgb_grid", rank, depth))
        return reference_trials(rank), rng
    return [
        {"tag": f"enet_c{c:g}_l1{l1:g}", "c_value": c, "l1_ratio": l1}
        for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
        for l1 in (0.1, 0.3, 0.5, 0.7, 0.9)
    ]


def fit_predict(method: str, config: dict, train_ids: list[str], eval_ids: list[str],
                train_counts: dict[str, dict[str, int]], eval_counts: dict[str, dict[str, int]],
                labels: dict[str, int], seed: int, args: argparse.Namespace,
                fitted: tuple | None = None) -> tuple[np.ndarray, int, bool, tuple]:
    train_rows = [{"biosample_accession": sample} for sample in train_ids]
    eval_rows = [{"biosample_accession": sample} for sample in eval_ids]
    if fitted is not None:
        model, taxa, center, scale, converged = fitted
    else:
        taxa = (sorted({taxon for sample in train_ids for taxon in train_counts[sample]})
                if method == "xgb" else select_train_taxa(train_rows, train_counts, 3))
        center = scale = None
        converged = True
    if method == "xgb":
        build = build_relative_abundance_matrix
        eval_x = build(eval_rows, eval_counts, taxa)
        if fitted is None:
            train_x = build(train_rows, train_counts, taxa)
    else:
        eval_x = apply_transform(build_count_matrix(eval_rows, eval_counts, taxa), "clr", 1e-3)
        if fitted is None:
            train_x = apply_transform(build_count_matrix(train_rows, train_counts, taxa), "clr", 1e-3)
            center = train_x.mean(axis=0)
            scale = train_x.std(axis=0)
            scale[scale < 1e-8] = 1.0
        if taxa:
            eval_x = (eval_x - center) / scale
            if fitted is None:
                train_x = (train_x - center) / scale
    if fitted is None:
        y_train = np.asarray([labels[s] for s in train_ids], dtype=np.int64)
        if not taxa:
            model = DummyClassifier(strategy="prior").fit(np.zeros((len(train_ids), 1)), y_train)
        elif method == "xgb":
            model = fit_xgb(train_x, y_train, config, seed, args.xgb_jobs)
        else:
            model, converged = fit_model(train_x, y_train, config["c_value"], config["l1_ratio"],
                                         seed, args.enet_max_iter)
    probabilities = normalized_probabilities(model.predict_proba(
        eval_x if taxa else np.zeros((len(eval_ids), 1))))
    if list(model.classes_) != list(range(5)):
        raise RuntimeError("Classifier class order differs from ENV_ORDER")
    return probabilities, len(taxa), converged, (model, taxa, center, scale, converged)


def main() -> None:
    args = parse_args()
    source, core, splits, outer_train, outer_test = panel(
        args.source_root, args.selected_depth_root, args.subset_manifest, args.depth, args.outer_fold)
    sample_order = {sample: index for index, sample in enumerate(core)}
    frozen = read_ids(args.subset_manifest, args.depth, set(core))
    report_manifest = args.report_root / "sampled_read_id_manifest.tsv"
    if report_manifest.is_file() and sha256(report_manifest) != sha256(args.subset_manifest):
        raise RuntimeError("Kraken2 reports and model training refer to different frozen read subsets")
    train_counts_raw, train_hashes = kraken_counts(args.report_root, args.depth, outer_train, args.rank,
                                                  range(args.train_replicate, args.train_replicate + 1))
    test_counts_raw, test_hashes = kraken_counts(args.report_root, args.depth, outer_test, args.rank, range(1, 11))
    if any(len(frozen[(rep, sample)]) != args.depth for rep in range(1, 11) for sample in outer_test):
        raise RuntimeError("Incomplete frozen test read IDs")
    train_counts = {sample: train_counts_raw[(args.train_replicate, sample)] for sample in outer_train}
    labels = {sample: ENV_ORDER.index(row["environment"]) for sample, row in core.items()}
    output = (args.out_dir / args.method / args.rank / f"depth_{args.depth:04d}" /
              f"train_rep_{args.train_replicate:02d}" / f"outer_fold_{args.outer_fold:02d}")
    inputs = [
        args.source_root / f"outer_fold_{args.outer_fold:02d}" / "run_manifest.json",
        args.source_root / f"outer_fold_{args.outer_fold:02d}" / "outer_ensemble_predictions.tsv",
        Path(source["split_manifest"]), Path(source["embedding"]["run_index"]),
        args.subset_manifest,
    ]
    if args.selected_depth_root is not None:
        inputs.append(args.selected_depth_root / f"depth_{args.depth:04d}" /
                      f"outer_fold_{args.outer_fold:02d}" / "run_manifest.json")
    identity = manifest(inputs, [Path(__file__), Path(__file__).with_name("common.py"),
        Path(__file__).resolve().parents[1] / "taxonomy" / "run_xgb_nested_cv.py",
        Path(__file__).resolve().parents[1] / "taxonomy" / "run_elastic_net_nested_cv.py"],
        method=args.method, rank=args.rank, depth=args.depth, outer_fold=args.outer_fold,
        seed=20260601 if args.align_main and args.method == "xgb" else 1729,
        align_main=args.align_main, xgb_random_trials=args.xgb_random_trials,
        enet_max_iter=args.enet_max_iter, training_replicate=args.train_replicate,
        test_replicates=list(range(1, 11)),
        report_sha256={**train_hashes, **test_hashes})
    if args.validate_only:
        print(f"[OK] {args.method}/{args.rank} depth={args.depth} fold={args.outer_fold}: 125 train, 25 test")
        return
    output.mkdir(parents=True, exist_ok=True)
    if checked_complete(output, identity):
        print(f"[SKIP] {output}")
        return
    if args.align_main and args.method == "xgb" and args.xgb_random_trials != 64:
        raise RuntimeError("Matched-depth XGBoost requires 64 random trials")
    if args.align_main and args.method == "elastic_net" and args.enet_max_iter != 20000:
        raise RuntimeError("Main-table-aligned elastic net requires max_iter=20000")
    trial_set = candidates(args.method, args.rank, args.depth, args.align_main)
    if args.method == "xgb":
        reference, rng = trial_set
        trial_set = reference + [sample_random_trial(rng, i) for i in range(1, args.xgb_random_trials + 1)]
    inner_cache = []
    for inner in range(1, 6):
        train = sorted(split_sample_ids(splits, args.outer_fold, inner, "inner_train"), key=sample_order.__getitem__)
        validation = sorted(split_sample_ids(splits, args.outer_fold, inner, "inner_validation"), key=sample_order.__getitem__)
        inner_cache.append((train, validation, np.asarray([labels[s] for s in validation])))
    scores = []
    for config in trial_set:
        folds = []
        for inner, (train, validation, y_val) in enumerate(inner_cache, 1):
            seed = ((20260601 if args.method == "xgb" else 1729) +
                    args.outer_fold * 100 + inner + (args.train_replicate - 1) * 100000 if args.align_main else
                    stable_seed(1729, args.method, args.depth, args.outer_fold, inner))
            p, n_features, converged, _ = fit_predict(args.method, config, train, validation,
                                                       train_counts, train_counts, labels, seed, args)
            folds.append({"inner_fold": inner, "n_features": n_features,
                          "converged": converged, **metric(y_val, p)})
        scores.append({"config": config, "folds": folds,
                       "mean_macro_f1": float(np.mean([row["macro_f1"] for row in folds])),
                       "mean_log_loss": float(np.mean([row["log_loss"] for row in folds])),
                       "all_converged": all(row["converged"] for row in folds)})
    valid = [row for row in scores if row["all_converged"]]
    if not valid:
        raise RuntimeError("No converged candidate; increase --enet-max-iter")
    if args.align_main and args.method == "xgb":
        order = {config["tag"]: index for index, config in enumerate(trial_set)}
        selected = min(valid, key=lambda row: (-round(row["mean_macro_f1"], 6),
                                               round(row["mean_log_loss"], 8),
                                               order[row["config"]["tag"]]))
    elif args.align_main and args.method == "elastic_net":
        order = {config["tag"]: index for index, config in enumerate(trial_set)}
        selected = min(valid, key=lambda row: (-row["mean_macro_f1"],
                                               row["mean_log_loss"],
                                               order[row["config"]["tag"]]))
    else:
        selected = min(valid, key=lambda row: (-row["mean_macro_f1"], row["mean_log_loss"],
                                               row["config"]["tag"]))
    train_order = sorted(outer_train, key=sample_order.__getitem__)
    test_order = sorted(outer_test, key=sample_order.__getitem__)
    y_test = np.asarray([labels[s] for s in test_order])
    predictions = []
    replicate_metrics = []
    fitted = None
    for rep in range(1, 11):
        test_counts = {sample: test_counts_raw[(rep, sample)] for sample in test_order}
        p, n_features, converged, fitted = fit_predict(
            args.method, selected["config"], train_order, test_order, train_counts,
            test_counts, labels,
            ((20260601 if args.method == "xgb" else 1729) + args.outer_fold
             + (args.train_replicate - 1) * 100000 if args.align_main else
             stable_seed(1729, args.method, args.depth, args.outer_fold, "outer")),
            args, fitted)
        if not converged:
            raise RuntimeError("Selected elastic-net configuration did not converge on outer refit")
        for i, sample in enumerate(test_order):
            predictions.append({"outer_fold": args.outer_fold, "depth": args.depth, "replicate": rep,
                                "sample_id": sample, "true_label": core[sample]["environment"],
                                "predicted_label": ENV_ORDER[int(p[i].argmax())],
                                **{f"prob_{label}": float(p[i, j]) for j, label in enumerate(ENV_ORDER)}})
        replicate_metrics.append({"outer_fold": args.outer_fold, "depth": args.depth,
                                  "replicate": rep, "n_features": n_features, **metric(y_test, p)})
    write_json_immutable(output / "inner_results.json", scores)
    write_json_immutable(output / "selected_candidate.json", selected)
    write_tsv_immutable(output / "outer_predictions.tsv", predictions)
    write_tsv_immutable(output / "replicate_metrics.tsv", replicate_metrics)
    complete(output, identity, ["inner_results.json", "selected_candidate.json",
                                "outer_predictions.tsv", "replicate_metrics.tsv"])
    print(output)


if __name__ == "__main__":
    main()
