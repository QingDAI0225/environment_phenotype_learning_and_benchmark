#!/usr/bin/env python3
"""Build the accepted 2000-fragment main table and matched retraining figure.

This is a reporting script: it reads frozen outer-fold predictions and completed
depth aggregates. It does not select models or refit anything.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[3]
ANALYSES = ROOT / "embedding_results/method_benchmark_data_20260503/analyses"
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_latex(path: Path, rows: list[dict]) -> None:
    """Two-decimal typeset table from the same unrounded rows as the TSV."""
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        (r"\caption{Current 2,000-fragment project-disjoint core benchmark. "
         r"Scores use 150 held-out BioSamples in six outer folds. F1, precision, "
         r"accuracy, and AUROC are pooled outer-fold metrics; fold F1 is the "
         r"six-fold mean $\pm$ standard error. Evo2 K-means--LDA entries average "
         r"nine separately scored protocol models. Evo2 ABMIL (10 seeds) is an "
         r"ensemble-size sensitivity analysis. Fusion policies were selected "
         r"on inner folds and could choose taxonomy alone or Evo2 alone.}" ),
        r"\label{tab:core_current}",
        r"\fontsize{6.5}{7.5}\selectfont",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}",
        r"\toprule",
        r"Method & Macro F1 & Fold F1 $\pm$ SE & Macro precision & Accuracy & Macro AUROC\\",
        r"\midrule",
    ]
    for group in ("Taxonomy", "Evo2", "Fusion"):
        lines.append(r"\multicolumn{6}{@{}l}{\textbf{" + group + r"}}\\[-1pt]")
        for row in rows:
            if row["group"] != group:
                continue
            name = row["method"].replace("XGBoost", "XGBoost").replace("K-means", "K-means")
            se = float(row["fold_sd_macro_f1"]) / np.sqrt(6)
            lines.append(
                f"{name} & {float(row['macro_f1']):.2f} & "
                f"${float(row['fold_mean_macro_f1']):.2f} \\pm {se:.2f}$ & "
                f"{float(row['macro_precision']):.2f} & {float(row['accuracy']):.2f} & "
                f"{float(row['macro_auroc']):.2f}" + r"\\"
            )
        if group != "Fusion":
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_xgb_paths() -> list[Path]:
    root = ANALYSES / "final_test_time_saturation_v1/xgb"
    paths = [root / f"outer_fold_{fold:02d}/predictions.tsv" for fold in range(1, 7)]
    for path in paths:
        marker = path.parent / "COMPLETE.json"
        done = json.loads(marker.read_text())
        if done["predictions_sha256"] != sha256(path):
            raise ValueError(f"Changed XGBoost predictions: {path}")
        model = path.parent / "fitted_model.joblib"
        if done["fitted_model_sha256"] != sha256(model):
            raise ValueError(f"Changed fitted XGBoost model: {model}")
    return paths


def load_predictions(paths: list[Path], *, sample: str = "sample_id",
                     fold: str = "outer_fold", truth: str = "true_label",
                     prefix: str = "prob_", filters: dict[str, str] | None = None) -> dict:
    found = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in read_tsv(path):
            if filters and any(row[key] != value for key, value in filters.items()):
                continue
            key = row[sample]
            if key in found:
                raise ValueError(f"Duplicate BioSample {key}: {path}")
            probabilities = np.array([float(row[f"{prefix}{label}"]) for label in CLASSES])
            if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1, atol=1e-5):
                raise ValueError(f"Invalid probabilities: {path}, {key}")
            found[key] = (int(row[fold]), row[truth], probabilities)
    return found


def load_ten_seed(paths: list[Path]) -> dict:
    grouped = defaultdict(dict)
    identities = {}
    for path in paths:
        for row in read_tsv(path):
            if (row["depth"], row["replicate"]) != ("2000", "1"):
                continue
            sample = row["sample_id"]
            seed = int(row["seed_index"])
            identity = (int(row["outer_fold"]), row["true_label"])
            if sample in identities and identities[sample] != identity:
                raise ValueError(f"Inconsistent ten-seed identity: {sample}")
            if seed in grouped[sample]:
                raise ValueError(f"Duplicate seed {seed}: {sample}")
            identities[sample] = identity
            grouped[sample][seed] = np.array([float(row[f"prob_{c}"]) for c in CLASSES])
    result = {}
    for sample, by_seed in grouped.items():
        if set(by_seed) != set(range(1, 11)):
            raise ValueError(f"Incomplete ten-seed ensemble: {sample}")
        result[sample] = (*identities[sample], np.mean([by_seed[i] for i in range(1, 11)], axis=0))
    return result


def score(predictions: dict, reference: dict, subset: list[str] | None = None) -> dict:
    if set(predictions) != set(reference):
        raise ValueError(f"OOF sample mismatch: {len(predictions)} vs {len(reference)}")
    samples = sorted(reference) if subset is None else subset
    for sample in samples:
        fold, truth, _ = predictions[sample]
        if (fold, truth) != reference[sample]:
            raise ValueError(f"OOF fold/label mismatch: {sample}")
    y = np.array([CLASSES.index(predictions[s][1]) for s in samples])
    probabilities = np.stack([predictions[s][2] for s in samples])
    guessed = np.argmax(probabilities, axis=1)
    return {
        "macro_f1": f1_score(y, guessed, labels=np.arange(5), average="macro", zero_division=0),
        "macro_precision": precision_score(y, guessed, labels=np.arange(5), average="macro", zero_division=0),
        "accuracy": accuracy_score(y, guessed),
        "macro_auroc": roc_auc_score(y, probabilities, labels=np.arange(5), multi_class="ovr", average="macro"),
    }


def build_table(reference: dict) -> tuple[list[dict], dict[str, dict]]:
    a = ANALYSES
    tax = a / "taxonomy_pinned_kraken_reproduction_v1/performance"
    xgb = a / "taxonomy_training_matched_fullpluspfp_v1/performance"
    xgb_current = current_xgb_paths()
    specs = []
    for model in ("XGBoost", "Elastic net", "ABMIL"):
        for rank in ("family", "genus", "species"):
            if model == "XGBoost":
                paths = (xgb_current if rank == "family" else
                         [xgb / f"xgb64_{rank}_oof_predictions.tsv"])
                options = {"filters": {"depth": "2000", "replicate": "1"}}
            else:
                stem = "elastic_net" if model == "Elastic net" else "abmil"
                paths = [tax / f"{stem}_{rank}_oof_predictions.tsv"]
                options = {"sample": "biosample_accession", "fold": "fold"}
            specs.append((f"Taxonomy {rank} + {model}", "Taxonomy", paths, options))
    specs += [
        ("Evo2 ABMIL (3 seeds)", "Evo2", [a / "abmil_reconstructed_index_parity_v1/summary_2000/oof_ensemble_predictions.tsv"], {"filters": {"depth": "2000", "replicate": "1"}}),
        ("Evo2 GMM anchors", "Evo2", [a / "gmm_anchor_deterministic_v1/results/unsupervised/outer_predictions.tsv"], {}),
        ("Evo2 K-means + XGBoost", "Evo2", [a / "kmeans_xgb_reproduction_v1/results/predictions.tsv"], {"sample": "biosample_accession"}),
    ]
    provenance = {}
    loaded = {}
    for label, group, paths, options in specs:
        loaded[label] = (group, [load_predictions(paths, **options)])
        provenance[label] = paths
    ten_paths = sorted((a / "environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/saturation_units").glob("outer_fold_*/predictions.tsv"))
    if len(ten_paths) != 6:
        raise ValueError("Expected six ten-seed outer-fold prediction files")
    loaded["Evo2 ABMIL (10 seeds)"] = ("Evo2", [load_ten_seed(ten_paths)])
    provenance["Evo2 ABMIL (10 seeds)"] = ten_paths
    lda_paths = sorted((a / "kmeans_lda_reproduction_v1/replications").glob("codebook_*_lda_*/outer_predictions.tsv"))
    if len(lda_paths) != 9:
        raise ValueError("Expected nine LDA protocol models")
    loaded["Evo2 K-means + LDA"] = ("Evo2", [load_predictions([p], sample="biosample_accession", truth="environment", prefix="probability_") for p in lda_paths])
    provenance["Evo2 K-means + LDA"] = lda_paths
    fusion_path = a / "final_fusion_2000_v1/genus/outer_predictions_2000.tsv"
    for model in ("xgb", "abmil"):
        for mode in ("feature", "probability"):
            label = f"{model.upper() if model == 'xgb' else 'ABMIL'} {mode} fusion"
            loaded[label] = ("Fusion", [load_predictions([fusion_path], filters={"model": model, "policy": mode})])
            provenance[label] = [fusion_path]
    rows = []
    metric_lookup = {}
    for label, (group, realizations) in loaded.items():
        for prediction in realizations:
            if len(prediction) != 150:
                raise ValueError(f"{label}: expected 150 BioSamples, found {len(prediction)}")
            folds = Counter(v[0] for v in prediction.values())
            if folds != {i: 25 for i in range(1, 7)}:
                raise ValueError(f"{label}: incorrect outer-fold sizes: {folds}")
        model_scores = [score(p, reference) for p in realizations]
        metrics = {key: float(np.mean([s[key] for s in model_scores])) for key in model_scores[0]}
        fold_scores = [np.mean([score(p, reference, [s for s in sorted(reference) if reference[s][0] == fold])["macro_f1"] for p in realizations]) for fold in range(1, 7)]
        metric_lookup[label] = metrics
        rows.append({"method": label, "group": group, "depth": 2000, "n_biosamples": 150,
                     "n_outer_folds": 6, "n_protocol_models": len(realizations),
                     **{key: f"{value:.12f}" for key, value in metrics.items()},
                     "fold_mean_macro_f1": f"{np.mean(fold_scores):.12f}",
                     "fold_sd_macro_f1": f"{np.std(fold_scores, ddof=1):.12f}"})
    expected_tax = {(r["method"], r["rank"]): float(r["macro_f1"]) for r in read_tsv(xgb / "main_table_taxonomy_fullpluspfp_xgb64.tsv")}
    for model, name in (("xgb", "XGBoost"), ("elastic_net", "Elastic net"), ("abmil", "ABMIL")):
        for rank in ("family", "genus", "species"):
            if (model, rank) == ("xgb", "family"):
                continue  # Current fitted models supersede the earlier unsaved refit.
            observed = metric_lookup[f"Taxonomy {rank} + {name}"]["macro_f1"]
            if abs(observed - expected_tax[(model, rank)]) > 5e-7:
                raise ValueError(f"Taxonomy F1 disagreement: {model}, {rank}")
    for item in read_tsv(a / "final_fusion_2000_v1/genus/main_table_fusion_2000.tsv"):
        label = f"{item['model'].upper() if item['model'] == 'xgb' else 'ABMIL'} {item['fusion']} fusion"
        if abs(metric_lookup[label]["macro_f1"] - float(item["macro_f1"])) > 1e-10:
            raise ValueError(f"Fusion F1 disagreement: {label}")
    accepted = {"Evo2 ABMIL (3 seeds)": 0.9269194564879968,
                "Evo2 ABMIL (10 seeds)": 0.9669398398211957,
                "Evo2 GMM anchors": 0.9263650757515686,
                "Evo2 K-means + XGBoost": 0.7372238176481185,
                "Evo2 K-means + LDA": 0.7233450464345516}
    for label, value in accepted.items():
        if abs(metric_lookup[label]["macro_f1"] - value) > 1e-9:
            raise ValueError(f"Accepted Evo2 F1 disagreement: {label}")
    return rows, {label: {str(p.resolve()): sha256(p) for p in paths} for label, paths in provenance.items()}


def load_depth_series(xgb_endpoint_f1: float) -> tuple[list[dict], dict]:
    a = ANALYSES
    main = a / "matched_training_ten_model_v1"
    ablation = a / "abmil_reconstructed_index_parity_v1/ablation_matched_10_train_v1/aggregate"
    definitions = [
        ("Taxonomy family XGBoost", main / "taxonomy_xgb", "#B77900", "Main"),
        ("Taxonomy species elastic net", main / "taxonomy_elastic_net", "#C32F27", "Main"),
        ("Taxonomy genus ABMIL", main / "taxonomy_abmil_genus", "#913F65", "Main"),
        ("Taxonomy species ABMIL", main / "taxonomy_abmil", "#B25891", "Rank sensitivity"),
        ("Evo2 ABMIL (3 seeds)", main / "evo2_abmil", "#175AA1", "Main"),
        ("Evo2 ABMIL (10 seeds)", a / "abmil_reconstructed_index_parity_v1/matched_10seed_aggregate", "#4F86BD", "Seed sensitivity"),
        ("Evo2 anchor allocation", main / "gmm_anchor", "#16805C", "Main"),
        ("Evo2 mean pooling", ablation / "mean_pooling", "#2185B5", "Ablation"),
        ("TNF ABMIL", ablation / "tnf_abmil", "#7399C2", "Ablation"),
    ]
    rows = []
    provenance = {}
    for label, directory, color, panel in definitions:
        marker = directory / "COMPLETE.json"
        summary = directory / "summary.tsv"
        scores = directory / "all_scores.tsv"
        done = json.loads(marker.read_text())
        if done["summary_sha256"] != sha256(summary) or done.get("scores_sha256", done.get("all_scores_sha256")) != sha256(scores):
            raise ValueError(f"Matched-depth aggregate hash mismatch: {directory}")
        values = read_tsv(summary)
        if len(values) != 10 or {int(r["depth"]) for r in values} != set(DEPTHS):
            raise ValueError(f"Incomplete matched-depth series: {label}")
        actual_scores = read_tsv(scores)
        if len(actual_scores) != 901:
            raise ValueError(f"Expected 900 low-depth scores plus one 2000 score: {label}")
        for item in values:
            depth = int(item["depth"])
            n_models = int(item["n_train_models"])
            n_tests = int(item["n_test_subsets_per_model"])
            if (n_models, n_tests) != ((1, 1) if depth == 2000 else (10, 10)):
                raise ValueError(f"Wrong depth replication: {label}, {depth}")
            endpoint = (xgb_endpoint_f1 if label == "Taxonomy family XGBoost" and depth == 2000
                        else float(item["mean_macro_f1"]))
            rows.append({"method": label, "panel": panel, "depth": depth,
                         "mean_macro_f1": endpoint,
                         "sd_across_model_means": float(item["model_mean_sd"] or 0),
                         "n_train_models": n_models, "n_test_subsets_per_model": n_tests,
                         "color": color})
        provenance[label] = {"summary": str(summary.resolve()), "summary_sha256": sha256(summary),
                             "all_scores": str(scores.resolve()), "all_scores_sha256": sha256(scores),
                             "complete": str(marker.resolve()), "complete_sha256": sha256(marker)}
        if label == "Taxonomy family XGBoost":
            provenance[label]["current_2000_model_predictions"] = {
                str(path.resolve()): sha256(path) for path in current_xgb_paths()}
    return rows, provenance


def plot_depth(rows: list[dict], prefix: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 6.5))
    lines = {}
    for label in dict.fromkeys(row["method"] for row in rows if row["panel"] != "Rank sensitivity"):
        series = sorted((row for row in rows if row["method"] == label),
                        key=lambda row: row["depth"])
        x = np.array([row["depth"] for row in series])
        y = np.array([row["mean_macro_f1"] for row in series])
        sd = np.array([row["sd_across_model_means"] for row in series])
        color = series[0]["color"]
        style = {"Evo2 ABMIL (10 seeds)": (":", "s"),
                 "Evo2 anchor allocation": ("-", "D"),
                 "Evo2 mean pooling": ("--", "^"),
                 "TNF ABMIL": ("-.", "v")}.get(label, ("-", "o"))
        line, = ax.plot(x, y, marker=style[1], markersize=3.8, linewidth=1.9,
                        linestyle=style[0], color=color, label=label)
        lines[label] = line
        ax.fill_between(x[:-1], np.maximum(0, y[:-1] - sd[:-1]),
                        np.minimum(1, y[:-1] + sd[:-1]), color=color,
                        alpha=0.08, linewidth=0)
        ax.scatter([2000], [y[-1]], color=color, marker=style[1], s=42,
                   edgecolor="white", linewidth=0.8, zorder=5)
    ax.set_xscale("log")
    ax.set_xticks(DEPTHS, [str(depth) for depth in DEPTHS], rotation=45, ha="right")
    ax.set_xlim(4, 2500)
    ax.set_ylim(0.2, 1.025)
    ax.set_xlabel("4-kb fragments per BioSample (training and test)")
    ax.set_ylabel("Held-out macro F1")
    ax.grid(axis="y", alpha=0.25)
    groups = (
        ("Taxonomy", ("Taxonomy family XGBoost", "Taxonomy species elastic net",
                      "Taxonomy genus ABMIL"), 0.27),
        ("Evo2", ("Evo2 ABMIL (3 seeds)", "Evo2 ABMIL (10 seeds)",
                  "Evo2 anchor allocation"), 0.56),
        ("Ablations", ("Evo2 mean pooling", "TNF ABMIL"), 0.82),
    )
    for title, labels, left in groups:
        legend = ax.legend([lines[label] for label in labels], labels, title=title,
                           frameon=False, fontsize=8.1, title_fontsize=8.6,
                           loc="upper left", bbox_to_anchor=(left, 0.18),
                           handlelength=2.6, labelspacing=0.35, borderaxespad=0)
        ax.add_artist(legend)
    fig.text(0.5, 0.01,
             "Shading: SD across 10 trained-model means below 2,000; "
             "2,000 uses one full-depth out-of-fold evaluation per method.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".png"), dpi=300)
    plt.close(fig)


def plot_main_table(rows: list[dict], prefix: Path) -> None:
    colors = {"Taxonomy": "#9A6040", "Evo2": "#246B9B", "Fusion": "#693F8C"}
    fig, ax = plt.subplots(figsize=(9.4, 8.2))
    ordered = list(reversed(rows))
    y = np.arange(len(ordered))
    values = [float(row["macro_f1"]) for row in ordered]
    ax.barh(y, values, color=[colors[row["group"]] for row in ordered], height=0.73)
    ax.set_yticks(y, [row["method"] for row in ordered], fontsize=8.2)
    ax.set_xlim(0, 1.03)
    ax.set_xlabel("Pooled outer-fold macro F1")
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    for yi, value in zip(y, values):
        ax.text(value + 0.008, yi, f"{value:.2f}", va="center", fontsize=7.4)
    fig.tight_layout()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".png"), dpi=300)
    plt.close(fig)


def main() -> None:
    split = ANALYSES / "abmil_main_reproduction_v1/source/metadata/core_project_nested_splits.tsv"
    reference = {}
    for row in read_tsv(split):
        if row["split_role"] == "outer_test":
            sample = row["biosample_accession"]
            if sample in reference:
                raise ValueError(f"Duplicate outer test: {sample}")
            reference[sample] = (int(row["outer_fold"]), row["environment"])
    if len(reference) != 150 or Counter(v[1] for v in reference.values()) != {c: 30 for c in CLASSES}:
        raise ValueError("Canonical split is not 150 balanced BioSamples")
    table, prediction_inputs = build_table(reference)
    main_f1 = {row["method"]: float(row["macro_f1"]) for row in table}
    depth, depth_inputs = load_depth_series(main_f1["Taxonomy family + XGBoost"])
    endpoints = {row["method"]: row["mean_macro_f1"] for row in depth if row["depth"] == 2000}
    paired = {"Taxonomy family XGBoost": "Taxonomy family + XGBoost",
              "Taxonomy species elastic net": "Taxonomy species + Elastic net",
              "Taxonomy species ABMIL": "Taxonomy species + ABMIL",
              "Taxonomy genus ABMIL": "Taxonomy genus + ABMIL",
              "Evo2 ABMIL (3 seeds)": "Evo2 ABMIL (3 seeds)",
              "Evo2 ABMIL (10 seeds)": "Evo2 ABMIL (10 seeds)",
              "Evo2 anchor allocation": "Evo2 GMM anchors"}
    for depth_label, table_label in paired.items():
        if abs(endpoints[depth_label] - main_f1[table_label]) > 1e-10:
            raise ValueError(f"Depth-2000/main-table disagreement: {depth_label}")
    table_path = ROOT / "manuscript/tables/core_main_table_current.tsv"
    latex_path = ROOT / "manuscript/tables/core_main_table_current.tex"
    bar_prefix = ROOT / "manuscript/figures/core_main_macro_f1_current"
    depth_prefix = ROOT / "manuscript/figures/matched_retraining_fragment_depth_saturation_current"
    write_tsv(table_path, table)
    write_latex(latex_path, table)
    plot_main_table(table, bar_prefix)
    plot_depth(depth, depth_prefix)
    write_tsv(depth_prefix.with_suffix(".tsv"), [{k: v for k, v in row.items() if k != "color"} for row in depth])
    manifest = {"schema_version": 1, "script": str(Path(__file__).resolve()),
                "script_sha256": sha256(Path(__file__)),
                "split_manifest": str(split.resolve()), "split_manifest_sha256": sha256(split),
                "prediction_inputs": prediction_inputs, "depth_inputs": depth_inputs,
                "table": str(table_path.resolve()), "table_sha256": sha256(table_path),
                "latex_table": str(latex_path.resolve()), "latex_table_sha256": sha256(latex_path),
                "depth_data": str(depth_prefix.with_suffix('.tsv').resolve()),
                "depth_data_sha256": sha256(depth_prefix.with_suffix('.tsv')),
                "main_bar_pdf": str(bar_prefix.with_suffix('.pdf').resolve()),
                "main_bar_pdf_sha256": sha256(bar_prefix.with_suffix('.pdf')),
                "depth_pdf": str(depth_prefix.with_suffix('.pdf').resolve()),
                "depth_pdf_sha256": sha256(depth_prefix.with_suffix('.pdf')),
                "n_table_methods": len(table), "n_depth_methods": 9,
                "metric_note": "OOF pooled 150-sample scores. LDA metrics are the mean of nine separately scored models. Depth<2000: ten trained models each on ten test subsets; depth 2000: one accepted model and one test set."
                }
    (ROOT / "manuscript/tables/core_main_table_current.provenance.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {len(table)}-row main table and {len(depth)}-point depth figure")


if __name__ == "__main__":
    main()
