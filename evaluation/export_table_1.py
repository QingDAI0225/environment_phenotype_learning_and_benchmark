#!/usr/bin/env python3
"""Export the selected core table and verify pooled OOF confusion counts."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score

from summarize_ont_benchmark import (ANALYSES, CLASSES, ROOT, build_table,
                                      family_xgb_paths, gmm_predictions, load_predictions, load_ten_seed, read_tsv)


def genus_abmil_predictions():
    root = ANALYSES / "ont_taxonomy_full_depth/abmil/genus"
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
    tax = a / "ont_taxonomy_full_depth/performance"
    lda = sorted((a / "ont_kmeans_lda/replications").glob(
        "codebook_*_lda_*/outer_predictions.tsv"))
    ten = sorted((a / "ont_seed_ensemble/saturation_units").glob(
        "outer_fold_*/predictions.tsv"))
    if len(lda) != 9 or len(ten) != 6:
        raise ValueError("Incomplete LDA or ten-seed inputs")
    return [
        ("Taxonomic representations", "Family XGBoost", "Taxonomy family + XGBoost", "Family XGBoost",
         [load_predictions(family_xgb_paths(), filters={"depth": "2000", "replicate": "1"})]),
        ("Taxonomic representations", "Species elastic net", "Taxonomy species + Elastic net", "Species elastic net",
         [load_predictions([tax / "elastic_net_species_oof_predictions.tsv"], sample="biosample_accession", fold="fold")]),
        ("Taxonomic representations", "Genus ABMIL (3 seeds)", "Taxonomy genus + ABMIL", "Genus ABMIL (3 seeds)",
         [genus_abmil_predictions()]),
        ("Read-level representations (Evo2)", "ABMIL (3 seeds)", "Evo2 ABMIL (3 seeds)", "Evo2 ABMIL (3 seeds)",
         [load_predictions([a / f"ont_evo2_depth/units/depth_2000/outer_fold_{fold:02d}/ensemble_predictions.tsv" for fold in range(1, 7)], filters={"depth": "2000", "replicate": "1"})]),
        ("Read-level representations (Evo2)", "ABMIL (10 seeds)", "Evo2 ABMIL (10 seeds)", "Evo2 ABMIL (10 seeds)",
         [load_ten_seed(ten)]),
        ("Read-level representations (Evo2)", "GMM soft assignment", "Evo2 GMM soft assignment", "Evo2 GMM soft assignment",
         [load_predictions(gmm_predictions(a))]),
        ("Read-level representations (Evo2)", "K-means + XGBoost", "Evo2 K-means + XGBoost", "Evo2 K-means + XGBoost",
         [load_predictions([a / "ont_kmeans_xgb/results/predictions.tsv"], sample="biosample_accession")]),
        ("Read-level representations (Evo2)", "K-means + LDA", "Evo2 K-means + LDA", "Evo2 K-means + LDA",
         [load_predictions([path], sample="biosample_accession", truth="environment", prefix="probability_")
          for path in lda]),

    ]


def metrics(prediction, samples):
    y = np.array([CLASSES.index(prediction[s][1]) for s in samples])
    p = np.array([prediction[s][2] for s in samples])
    guessed = p.argmax(axis=1)
    return (float(f1_score(y, guessed, labels=range(5), average="macro", zero_division=0)),
            float(precision_score(y, guessed, labels=range(5), average="macro", zero_division=0)),
            float(accuracy_score(y, guessed))), confusion_matrix(y, guessed, labels=range(5))


def number(value):
    return f"{value:.2f}"


def main():
    output = Path(__file__).resolve().parents[1] / "results/tables"
    output.mkdir(parents=True, exist_ok=True)
    split = Path(__file__).resolve().parents[1] / "metadata/core_project_nested_splits.tsv"
    reference = {row["biosample_accession"]: (int(row["outer_fold"]), row["environment"])
                 for row in read_tsv(split) if row["split_role"] == "outer_test"}
    main_rows, _ = build_table(reference)
    main_by_key = {row["method"]: row for row in main_rows}
    reference_matrices = {}
    for row in read_tsv(output / "core_oof_confusion_matrices.tsv"):
        key = row["method"]
        reference_matrices.setdefault(key, np.zeros((5, 5)))
        reference_matrices[key][CLASSES.index(row["true_environment"]), CLASSES.index(row["predicted_environment"])] = float(row["equivalent_biosamples"])
    records = []
    for group, label, key, confusion_label, models in source_models():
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
        if confusion_label not in reference_matrices or not np.allclose(average_matrix, reference_matrices[confusion_label], rtol=0, atol=1e-9):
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
    tsv_path = output / "table_1.tsv"
    with tsv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)
    write_latex(output, records)


def write_latex(output, records):
    lines = [r"\begin{table*}[htbp]", r"\centering",
             r"\caption{Core prediction performance.",
             r"Fold columns report mean $\pm$ SE across six test folds.",
             r"ABMIL (3 or 10 seeds) averages predictions from models trained with different random seeds.",
             r"For K-means + LDA, pooled macro-F1 and fold summaries average nine protocol replications.}",
             r"\label{tab:core}", r"\fontsize{6.6}{7.6}\selectfont",
             r"\setlength{\tabcolsep}{5pt}", r"\renewcommand{\arraystretch}{1.05}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}",
             r"\toprule", r"Method & Pooled macro-F1 & Fold macro-F1 & Fold macro-precision & Fold accuracy\\",
             r"\midrule"]
    for group in ("Taxonomic representations", "Read-level representations (Evo2)"):
        if group != "Taxonomic representations":
            lines.append(r"\addlinespace[2pt]")
        lines.append(r"\multicolumn{5}{@{}l}{\textbf{" + group + r"}}\\[-1pt]")
        for row in records:
            if row["group"] != group:
                continue
            fields = [f"${number(row[f'fold_{name}'])} \\pm {number(row[f'fold_{name}_se'])}$"
                      for name in ("f1", "precision", "accuracy")]
            lines.append(f"{row['method']} & {number(row['overall_f1'])} & " + " & ".join(fields) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table*}"])
    tex_path = output / "table_1.tex"
    tex_path.write_text("\n".join(lines) + "\n")
    print(tex_path.read_text())


if __name__ == "__main__":
    main()
