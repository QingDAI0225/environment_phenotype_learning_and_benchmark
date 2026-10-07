#!/usr/bin/env python3
"""Export the selected core table from frozen OOF probabilities and audit the figure."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score

from build_manuscript_results import (ANALYSES, CLASSES, ROOT, build_table,
                                      current_xgb_paths, load_predictions, load_ten_seed, read_tsv)


def genus_abmil_predictions():
    root = ANALYSES / "taxonomy_pinned_kraken_reproduction_v1/abmil/genus"
    paths = sorted(root.glob("outer_fold_*/outer_ensemble_predictions.tsv"))
    if len(paths) != 6:
        raise ValueError("Expected six genus ABMIL outer-fold prediction files")
    found = {}
    for path in paths:
        fold = int(path.parent.name.rsplit("_", 1)[1])
        for row in read_tsv(path):
            sample = row["sample_id"]
            if sample in found:
                raise ValueError(f"Duplicate genus ABMIL BioSample: {sample}")
            probabilities = np.array([float(row[f"prob_{label}"]) for label in CLASSES])
            if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1, atol=1e-5):
                raise ValueError(f"Invalid genus ABMIL probabilities: {sample}")
            found[sample] = (fold, row["true_label"], probabilities)
    return found


def source_models():
    a = ANALYSES
    tax = a / "taxonomy_pinned_kraken_reproduction_v1/performance"
    lda = sorted((a / "kmeans_lda_reproduction_v1/replications").glob(
        "codebook_*_lda_*/outer_predictions.tsv"))
    ten = sorted((a / "environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/saturation_units").glob(
        "outer_fold_*/predictions.tsv"))
    if len(lda) != 9 or len(ten) != 6:
        raise ValueError("Incomplete LDA or ten-seed inputs")
    fusion = a / "final_fusion_2000_v1/genus/outer_predictions_2000.tsv"
    return [
        ("Taxonomy", "Family XGBoost", "Taxonomy family + XGBoost", "Family XGBoost",
         [load_predictions(current_xgb_paths(), filters={"depth": "2000", "replicate": "1"})]),
        ("Taxonomy", "Species elastic net", "Taxonomy species + Elastic net", "Species elastic net",
         [load_predictions([tax / "elastic_net_species_oof_predictions.tsv"], sample="biosample_accession", fold="fold")]),
        ("Taxonomy", "Genus ABMIL (3 seeds)", "Taxonomy genus + ABMIL", "Genus ABMIL (3 seeds)",
         [genus_abmil_predictions()]),
        ("Evo2 Embedding", "ABMIL (3 seeds)", "Evo2 ABMIL (3 seeds)", "Evo2 ABMIL (3 seeds)",
         [load_predictions([a / "abmil_reconstructed_index_parity_v1/summary_2000/oof_ensemble_predictions.tsv"], filters={"depth": "2000", "replicate": "1"})]),
        ("Evo2 Embedding", "ABMIL (10 seeds)", "Evo2 ABMIL (10 seeds)", "Evo2 ABMIL (10 seeds)",
         [load_ten_seed(ten)]),
        ("Evo2 Embedding", "Anchor allocation", "Evo2 GMM anchors", "Evo2 anchor allocation",
         [load_predictions([a / "gmm_anchor_deterministic_v1/results/unsupervised/outer_predictions.tsv"])]),
        ("Evo2 Embedding", "K-means XGBoost", "Evo2 K-means + XGBoost", "Evo2 K-means + XGBoost",
         [load_predictions([a / "kmeans_xgb_reproduction_v1/results/predictions.tsv"], sample="biosample_accession")]),
        ("Evo2 Embedding", "K-means LDA", "Evo2 K-means + LDA", "Evo2 K-means + LDA",
         [load_predictions([path], sample="biosample_accession", truth="environment", prefix="probability_")
          for path in lda]),
        *[("Taxonomy and Embedding Fusion", label, key, figure,
           [load_predictions([fusion], filters={"model": model, "policy": policy})])
          for model, policy, label, key, figure in (
              ("xgb", "feature", "Genus XGBoost feature fusion", "XGB feature fusion", "XGBoost feature fusion"),
              ("xgb", "probability", "Genus XGBoost probability fusion", "XGB probability fusion", "XGBoost probability fusion"),
              ("abmil", "feature", "ABMIL feature fusion", "ABMIL feature fusion", "ABMIL feature fusion"),
              ("abmil", "probability", "ABMIL probability fusion", "ABMIL probability fusion", "ABMIL probability fusion"),
          )],
    ]


def metrics(prediction, samples):
    y = np.array([CLASSES.index(prediction[s][1]) for s in samples])
    p = np.array([prediction[s][2] for s in samples])
    guessed = p.argmax(axis=1)
    return (float(f1_score(y, guessed, labels=range(5), average="macro", zero_division=0)),
            float(precision_score(y, guessed, labels=range(5), average="macro", zero_division=0)),
            float(accuracy_score(y, guessed))), confusion_matrix(y, guessed, labels=range(5))


def number(value):
    return f"{value:.2f}".removeprefix("0")


def main():
    output = Path(__file__).resolve().parents[1] / "manuscript_outputs/tables"
    output.mkdir(parents=True, exist_ok=True)
    split = ANALYSES / "abmil_main_reproduction_v1/source/metadata/core_project_nested_splits.tsv"
    reference = {row["biosample_accession"]: (int(row["outer_fold"]), row["environment"])
                 for row in read_tsv(split) if row["split_role"] == "outer_test"}
    main_rows, _ = build_table(reference)
    main_by_key = {row["method"]: row for row in main_rows}
    figure_path = ROOT / "manuscript/figures/core_oof_confusion_matrices_current.tsv"
    figure = {}
    for row in read_tsv(figure_path):
        key = row["method"]
        figure.setdefault(key, np.zeros((5, 5)))
        figure[key][CLASSES.index(row["true_environment"]), CLASSES.index(row["predicted_environment"])] = float(row["equivalent_biosamples"])
    records = []
    for group, label, key, figure_label, models in source_models():
        matrices = []
        fold_metrics = []
        pooled = []
        for model in models:
            if len(model) != 150:
                raise ValueError(f"Incorrect sample count: {key}")
            all_samples = sorted(model)
            score, matrix = metrics(model, all_samples)
            pooled.append(score[0])
            matrices.append(matrix)
            if not np.array_equal(matrix.sum(axis=1), np.full(5, 30)):
                raise ValueError(f"Incorrect class size: {key}")
            fold_metrics.append([metrics(model, [s for s in all_samples if model[s][0] == fold])[0]
                                 for fold in range(1, 7)])
        average_matrix = np.mean(matrices, axis=0)
        if figure_label not in figure or not np.allclose(average_matrix, figure[figure_label], rtol=0, atol=1e-9):
            raise ValueError(f"Confusion matrix disagrees: {key}")
        overall = float(np.mean(pooled))
        if abs(overall - float(main_by_key[key]["macro_f1"])) > 1e-9:
            raise ValueError(f"Main-table F1 disagrees: {key}")
        fold_array = np.mean(fold_metrics, axis=0)
        means = fold_array.mean(axis=0)
        errors = fold_array.std(axis=0, ddof=1) / np.sqrt(6)
        if abs(means[0] - float(main_by_key[key]["fold_mean_macro_f1"])) > 1e-9:
            raise ValueError(f"Main-table fold F1 disagrees: {key}")
        records.append(dict(group=group, method=label, source_method=key, overall_f1=overall,
                            fold_f1=means[0], fold_f1_se=errors[0],
                            fold_precision=means[1], fold_precision_se=errors[1],
                            fold_accuracy=means[2], fold_accuracy_se=errors[2],
                            n_protocol_models=len(models)))
    tsv_path = output / "core_main_table_overleaf.tsv"
    with tsv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)
    lines = [r"\begin{table*}[htbp]", r"\centering",
             r"\caption{Core project-disjoint out-of-fold performance.",
             r"Fold columns report mean $\pm$ SE across six 25-sample folds.",
             r"Values are rounded to two decimal places for display.",
             r"The K-means LDA scores and confusion matrix average nine protocol models.}",
             r"\label{tab:core}", r"\fontsize{6.6}{7.6}\selectfont",
             r"\setlength{\tabcolsep}{5pt}", r"\renewcommand{\arraystretch}{1.05}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}",
             r"\toprule", r"Method & Overall F1 & Fold F1 & Fold precision & Fold accuracy\\",
             r"\midrule"]
    for group in ("Taxonomy", "Evo2 Embedding", "Taxonomy and Embedding Fusion"):
        if group != "Taxonomy":
            lines.append(r"\addlinespace[2pt]")
        lines.append(r"\multicolumn{5}{@{}l}{\textbf{" + group + r"}}\\[-1pt]")
        for row in records:
            if row["group"] != group:
                continue
            fields = [f"${number(row[f'fold_{name}'])} \\pm {number(row[f'fold_{name}_se'])}$"
                      for name in ("f1", "precision", "accuracy")]
            lines.append(f"{row['method']} & {number(row['overall_f1'])} & " + " & ".join(fields) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table*}"])
    tex_path = output / "core_main_table_overleaf.tex"
    tex_path.write_text("\n".join(lines) + "\n")
    print(tex_path.read_text())


if __name__ == "__main__":
    main()
