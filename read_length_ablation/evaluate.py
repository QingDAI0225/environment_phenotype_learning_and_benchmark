#!/usr/bin/env python3
"""Paired six-fold BioProject holdout with one fixed classifier and project bootstrap."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common import ENV_ORDER, LENGTHS, SPLITS, WORK, core, feature_path, rows, sha

SEED = 1729
LABELS = np.arange(5)


def write_tsv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)


def metric(y, p):
    return float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0))


def percentile_ci(values):
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--method", choices=("all", "tnf", "evo2"), default="all")
    parser.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS,
                        default=LENGTHS, help="Lengths to evaluate; default is all four")
    parser.add_argument("--out-dir", type=Path, default=WORK / "evaluation")
    args = parser.parse_args()
    lengths = tuple(dict.fromkeys(args.lengths))
    methods = ("evo2", "tnf") if args.method == "all" else (args.method,)
    metadata = core()
    sample_ids = [r["biosample_accession"] for r in metadata]
    y = np.asarray([ENV_ORDER.index(r["environment"]) for r in metadata])
    projects = [r["benchmark_project_id"] for r in metadata]
    source_projects = [r["source_bioproject_accession"] for r in metadata]
    outer_rows = [r for r in rows(SPLITS) if r["split_role"] == "outer_test"]
    fold_by_sample = {r["biosample_accession"]: int(r["outer_fold"]) for r in outer_rows}
    if len(outer_rows) != 150 or set(fold_by_sample) != set(sample_ids):
        raise RuntimeError("Frozen outer-test split has changed")
    folds = np.asarray([fold_by_sample[s] for s in sample_ids])
    if set(folds) != set(range(1, 7)):
        raise RuntimeError("Expected six outer folds")
    for fold in range(1, 7):
        train = folds != fold
        test = ~train
        if (sum(test) != 25 or set(np.asarray(projects)[train]) & set(np.asarray(projects)[test])
                or set(np.asarray(source_projects)[train]) & set(np.asarray(source_projects)[test])):
            raise RuntimeError(f"BioProject overlap or wrong fold size: {fold}")
        if set(y[train]) != set(LABELS):
            raise RuntimeError(f"Missing train class in fold {fold}")
    feature_hashes = {}
    predictions = {}
    prediction_rows, fold_rows, result_rows = [], [], []
    for method in methods:
        for length in lengths:
            features = []
            for sample in sample_ids:
                feature_method = (f"{method}_parent" if method == "tnf" or length < 4000 else method)
                path = feature_path(feature_method, length, sample)
                marker = path.with_suffix(".json")
                done = json.loads(marker.read_text())
                digest = sha(path)
                if (digest != done["feature_sha256"] or done["total_bases"] != 8_000_000
                        or done["n_fragments"] != 8_000_000 // length
                        or (feature_method.endswith("_parent") and
                            (done["n_parents"] != 2000 or done["children_per_parent"] != 4000 // length))):
                    raise RuntimeError(f"Feature identity/budget mismatch: {path}")
                arr = np.load(path, allow_pickle=False)
                if arr.shape != ((4096,) if method == "evo2" else (136,)) or not np.isfinite(arr).all():
                    raise RuntimeError(f"Invalid feature: {path}")
                features.append(arr)
                feature_hashes[str(path)] = digest
            X = np.asarray(features, dtype=np.float32)
            pred = np.full(len(sample_ids), -1, dtype=np.int64)
            prob = np.zeros((len(sample_ids), 5), dtype=np.float64)
            for fold in range(1, 7):
                train, test = folds != fold, folds == fold
                scaler = StandardScaler().fit(X[train])
                model = LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced",
                                           max_iter=10000, random_state=SEED)
                model.fit(scaler.transform(X[train]), y[train])
                prob[test] = model.predict_proba(scaler.transform(X[test]))
                pred[test] = model.predict(scaler.transform(X[test]))
                fold_rows.append({"method": method, "length_bp": length, "outer_fold": fold,
                                  "n_train": int(sum(train)), "n_test": int(sum(test)),
                                  "macro_f1": metric(y[test], pred[test]),
                                  "n_iter": int(np.max(model.n_iter_))})
            if np.any(pred < 0):
                raise RuntimeError("Missing OOF prediction")
            predictions[(method, length)] = pred
            result_rows.append({"method": method, "length_bp": length,
                                "n_segments_per_sample": 8_000_000 // length,
                                "bases_per_sample": 8_000_000,
                                "macro_f1": metric(y, pred)})
            for i, sample in enumerate(sample_ids):
                prediction_rows.append({"method": method, "length_bp": length, "sample": sample,
                                        "benchmark_project_id": projects[i], "outer_fold": int(folds[i]),
                                        "true_environment": ENV_ORDER[y[i]],
                                        "predicted_environment": ENV_ORDER[pred[i]],
                                        **{f"p_{env.lower()}": float(prob[i, j])
                                           for j, env in enumerate(ENV_ORDER)}})
            print(f"{method} {length}: macro-F1={metric(y, pred):.4f}", flush=True)
    # The project is the resampling unit; one draw is reused for every paired contrast.
    project_index = defaultdict(list)
    for index, project in enumerate(projects):
        project_index[project].append(index)
    unique_projects = sorted(project_index)
    rng = np.random.default_rng(SEED)
    boot = {key: np.empty(args.bootstrap, dtype=np.float64) for key in predictions}
    for replicate in range(args.bootstrap):
        drawn = rng.choice(unique_projects, size=len(unique_projects), replace=True)
        indices = np.asarray([index for project in drawn for index in project_index[project]])
        for key, pred in predictions.items():
            boot[key][replicate] = metric(y[indices], pred[indices])
    for row in result_rows:
        row["ci95_low"], row["ci95_high"] = percentile_ci(boot[(row["method"], row["length_bp"])])
    comparisons = []
    for method in methods:
        for length in lengths:
            if length == 4000 or 4000 not in lengths:
                continue
            a, b = (method, length), (method, 4000)
            difference = boot[a] - boot[b]
            low, high = percentile_ci(difference)
            comparisons.append({"contrast": "length_vs_4000", "method": method,
                                "length_bp": length, "reference_method": method,
                                "reference_length_bp": 4000,
                                "delta_macro_f1": metric(y, predictions[a]) - metric(y, predictions[b]),
                                "ci95_low": low, "ci95_high": high})
    if len(methods) == 2:
        for length in lengths:
            a, b = ("evo2", length), ("tnf", length)
            low, high = percentile_ci(boot[a] - boot[b])
            comparisons.append({"contrast": "evo2_vs_tnf", "method": "evo2",
                                "length_bp": length, "reference_method": "tnf",
                                "reference_length_bp": length,
                                "delta_macro_f1": metric(y, predictions[a]) - metric(y, predictions[b]),
                                "ci95_low": low, "ci95_high": high})
    interactions = []
    if len(methods) == 2 and 4000 in lengths:
        for length in lengths:
            if length == 4000:
                continue
            interaction_boot = ((boot[("evo2", 4000)] - boot[("evo2", length)])
                                - (boot[("tnf", 4000)] - boot[("tnf", length)]))
            interaction = ((metric(y, predictions[("evo2", 4000)])
                            - metric(y, predictions[("evo2", length)]))
                           - (metric(y, predictions[("tnf", 4000)])
                              - metric(y, predictions[("tnf", length)])))
            low, high = percentile_ci(interaction_boot)
            # Center the paired bootstrap distribution at the null value zero.
            # The +1 correction keeps the Monte Carlo P value nonzero.
            p_value = ((1 + np.count_nonzero(np.abs(interaction_boot - interaction)
                                               >= abs(interaction))) / (args.bootstrap + 1))
            interactions.append({"short_length_bp": length, "reference_length_bp": 4000,
                                 "interaction_macro_f1": interaction,
                                 "ci95_low": low, "ci95_high": high,
                                 "bootstrap_p_two_sided_centered": float(p_value),
                                 "bootstrap_replicates": args.bootstrap,
                                 "bootstrap_unit": "benchmark_project_id"})
    out = args.out_dir
    write_tsv(out / "oof_predictions.tsv", prediction_rows)
    write_tsv(out / "fold_macro_f1.tsv", fold_rows)
    write_tsv(out / "macro_f1_summary.tsv", result_rows)
    write_tsv(out / "paired_comparisons.tsv", comparisons)
    if interactions:
        write_tsv(out / "interaction_effects.tsv", interactions)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)
    for method, label, color in (("evo2", "Evo2", "#087e8b"),
                                 ("tnf", "TNF", "#8d5a97")):
        if method not in methods:
            continue
        series = sorted((row for row in result_rows if row["method"] == method),
                        key=lambda row: row["length_bp"])
        xs = np.arange(len(series))
        values = np.asarray([row["macro_f1"] for row in series])
        low = np.asarray([row["ci95_low"] for row in series])
        high = np.asarray([row["ci95_high"] for row in series])
        ax.fill_between(xs, low, high, color=color, alpha=0.14)
        ax.plot(xs, values, marker="o", linewidth=1.8, color=color, label=label)
    ax.set_xticks(np.arange(len(lengths)),
                  [f"{length // 1000} kb" if length >= 1000 else f"{length} bp"
                   for length in sorted(lengths)])
    ax.set_xlabel("Fragment length; 8 Mb per BioSample")
    ax.set_ylabel("Out-of-fold macro-F1")
    ax.set_title("Shading: 95% BioProject bootstrap interval", fontsize=10)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(out / "macro_f1_by_length.png", dpi=220)
    fig.savefig(out / "macro_f1_by_length.pdf")
    plt.close(fig)
    (out / "COMPLETE.json").write_text(json.dumps({
        "n_samples": 150, "n_benchmark_projects": len(unique_projects),
        "methods": list(methods),
        "lengths_bp": list(lengths),
        "n_outer_folds": 6, "bootstrap_replicates": args.bootstrap,
        "bootstrap_unit": "benchmark_project_id", "bootstrap_seed": SEED,
        "interaction_p_method": "two-sided centered paired project bootstrap with +1 Monte Carlo correction",
        "classifier": "StandardScaler(training only) + LogisticRegression(C=1, L2, lbfgs, class_weight=balanced)",
        "short_fragment_pooling": "child feature mean within each of 2000 original 4-kb reads, then parent mean per BioSample",
        "no_hyperparameter_selection": True,
        "core_sha256": sha(__import__("common").CORE), "splits_sha256": sha(SPLITS),
        "feature_sha256": feature_hashes,
        "output_sha256": {name: sha(out / name) for name in
                          ("oof_predictions.tsv", "fold_macro_f1.tsv", "macro_f1_summary.tsv",
                           "paired_comparisons.tsv", "macro_f1_by_length.png",
                           "macro_f1_by_length.pdf") +
                          (("interaction_effects.tsv",) if interactions else ())},
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
