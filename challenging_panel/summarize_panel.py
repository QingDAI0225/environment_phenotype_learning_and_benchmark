#!/usr/bin/env python3
"""Make current core-to-external results and paired BioProject bootstrap figure."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from common import ENVIRONMENTS, prediction_rows, read_tsv, sha256_file, write_json, write_tsv

PROJECT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parents[1]
OUT = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1"
TABLES = PROJECT / "manuscript/tables"
FIGURES = PROJECT / "manuscript/figures"
METHODS = (
    ("Taxonomy family + XGBoost", "xgb_family", "Family XGB", "Taxonomy"),
    ("Taxonomy species + Elastic net", "enet_species", "Species elastic net", "Taxonomy"),
    ("Taxonomy species + ABMIL", "taxonomy_abmil_species", "Species ABMIL", "Taxonomy"),
    ("Evo2 ABMIL (3 seeds)", "evo2_abmil_3seed", "Evo2 ABMIL", "Evo2"),
    ("Evo2 GMM anchors", "gmm_anchor", "GMM anchors", "Evo2"),
    ("Evo2 K-means + XGBoost", "kmeans_xgb", "K-means XGB", "Evo2"),
    ("Evo2 K-means + LDA", "kmeans_lda", "K-means LDA", "Evo2"),
    ("Evo2 ABMIL (10 seeds)", "evo2_abmil_10seed", "Evo2 ABMIL 10 seeds", "Sensitivity"),
    ("Taxonomy genus + ABMIL", "taxonomy_abmil_genus", "Genus ABMIL", "Taxonomy"),
)


def score(rows: list[dict[str, str]]) -> float:
    return float(f1_score([r["true_label"] for r in rows],
                          [r["predicted_label"] for r in rows],
                          labels=list(ENVIRONMENTS), average="macro", zero_division=0))


def main() -> None:
    core = {r["method"]: r for r in read_tsv(TABLES / "core_main_table_current.tsv")}
    panel = read_tsv(PACKAGE / "metadata/outer_panel_samples.tsv")
    if len(panel) != 50 or len({r["source_bioproject_accession"] for r in panel}) != 15:
        raise RuntimeError("Unexpected external panel")
    ordered_ids = [r["biosample_accession"] for r in panel]
    if len(set(ordered_ids)) != 50: raise RuntimeError("Duplicate panel BioSample")
    projects_by_label: dict[str, list[str]] = {}
    for label in ENVIRONMENTS:
        projects_by_label[label] = sorted({r["source_bioproject_accession"] for r in panel
                                           if r["environment"] == label})
    rng = np.random.default_rng(1729)
    draws = [[project for label in ENVIRONMENTS
              for project in rng.choice(projects_by_label[label], len(projects_by_label[label]), replace=True)]
             for _ in range(2000)]
    output, predictions, bootstrap = [], {}, {}
    lda_replicate_predictions = None
    identity = {}
    for name, directory, short, group in METHODS:
        if name not in core: raise RuntimeError(f"Missing current core row {name}")
        metrics_path = OUT / directory / "ensemble/metrics.json"
        predictions_path = OUT / directory / "ensemble/predictions.tsv"
        metrics = json.loads(metrics_path.read_text())
        rows = read_tsv(predictions_path)
        by_sample = {r["biosample_accession"]: r for r in rows}
        if len(rows) != 50 or set(by_sample) != set(ordered_ids):
            raise RuntimeError(f"External prediction panel mismatch: {directory}")
        ordered = [by_sample[sample] for sample in ordered_ids]
        for sample, row in zip(panel, ordered, strict=True):
            if row["true_label"] != sample["environment"] or row["source_bioproject_accession"] != sample["source_bioproject_accession"]:
                raise RuntimeError(f"External metadata mismatch: {directory}, {sample['biosample_accession']}")
        point = score(ordered)
        if abs(point - float(metrics["macro_f1"])) > 1e-12:
            raise RuntimeError(f"External F1 does not match ensemble metrics: {directory}")
        accuracy = float(metrics["accuracy"])
        auroc = float(metrics["macro_auroc"])
        grouped = defaultdict(list)
        for row in ordered: grouped[row["source_bioproject_accession"]].append(row)
        if directory == "kmeans_lda":
            # The accepted core-table LDA entry averages nine separately scored
            # codebook/topic replications. Apply that same scoring unit here.
            lda_replicate_predictions = []
            for rep in range(1, 10):
                configs = []
                for fold in range(1, 7):
                    member = OUT / directory / "members" / f"member_fold{fold:02d}_seed{rep:02d}/predictions.tsv"
                    source_rows = read_tsv(member)
                    source = {r["biosample_accession"]: r for r in source_rows}
                    if set(source) != set(ordered_ids): raise RuntimeError(f"LDA member panel mismatch: {member}")
                    configs.append(np.asarray([[float(source[s][f"prob_{label}"]) for label in ENVIRONMENTS]
                                               for s in ordered_ids]))
                lda_replicate_predictions.append(prediction_rows(panel, np.mean(configs, axis=0)))
            point = float(np.mean([score(rep) for rep in lda_replicate_predictions]))
            accuracy = float(np.mean([np.mean([r["correct"] for r in rep])
                                      for rep in lda_replicate_predictions]))
            auroc = float(np.mean([roc_auc_score(
                [ENVIRONMENTS.index(r["true_label"]) for r in rep],
                [[r[f"prob_{label}"] for label in ENVIRONMENTS] for r in rep],
                multi_class="ovr", average="macro") for rep in lda_replicate_predictions]))
            grouped_reps = []
            for rep_rows in lda_replicate_predictions:
                rep_grouped = defaultdict(list)
                for row in rep_rows: rep_grouped[row["source_bioproject_accession"]].append(row)
                grouped_reps.append(rep_grouped)
            values = np.asarray([np.mean([score([row for project in draw for row in rep_grouped[project]])
                                          for rep_grouped in grouped_reps]) for draw in draws])
        else:
            values = np.asarray([score([row for project in draw for row in grouped[project]]) for draw in draws])
        bootstrap[directory] = values
        predictions[directory] = ordered
        lower, upper = np.quantile(values, [0.025, 0.975])
        output.append({"method": name, "display": short, "group": group,
                       "n_core_oof": 150, "n_panel": 50, "n_panel_bioprojects": 15,
                       "n_fullcore_members": int(metrics["n_members"]),
                       "core_macro_f1": float(core[name]["macro_f1"]),
                       "panel_macro_f1": point, "panel_accuracy": accuracy,
                       "panel_ensemble_macro_f1": float(metrics["macro_f1"]),
                       "panel_macro_auroc": auroc,
                       "panel_bootstrap_ci95_lower": float(lower),
                       "panel_bootstrap_ci95_upper": float(upper),
                       "panel_minus_core_f1": point - float(core[name]["macro_f1"])})
        identity[directory] = {"metrics_sha256": sha256_file(metrics_path),
                               "predictions_sha256": sha256_file(predictions_path)}
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    write_tsv(TABLES / "challenging_panel_current.tsv", output)
    assert lda_replicate_predictions is not None
    write_tsv(TABLES / "challenging_panel_lda_replications_current.tsv", [
        {"replication": rep, "macro_f1": score(rows),
         "accuracy": float(np.mean([r["correct"] for r in rows]))}
        for rep, rows in enumerate(lda_replicate_predictions, 1)
    ])
    ci_rows = [{"method": row["method"], "n_bootstrap": 2000,
                "bootstrap_mean": float(bootstrap[directory].mean()),
                "bootstrap_se": float(bootstrap[directory].std(ddof=1)),
                "ci95_lower": row["panel_bootstrap_ci95_lower"],
                "ci95_upper": row["panel_bootstrap_ci95_upper"]}
               for row, (_, directory, _, _) in zip(output, METHODS, strict=True)]
    write_tsv(TABLES / "challenging_panel_project_bootstrap_current.tsv", ci_rows)
    diff = bootstrap["kmeans_xgb"] - bootstrap["evo2_abmil_3seed"]
    lower, upper = np.quantile(diff, [0.025, 0.975])
    write_json(TABLES / "challenging_panel_key_contrast_current.json", {
        "comparison": "Evo2 K-means XGBoost minus Evo2 ABMIL (3 seeds)",
        "point_delta_macro_f1": output[5]["panel_macro_f1"] - output[3]["panel_macro_f1"],
        "paired_bioproject_bootstrap_ci95": [float(lower), float(upper)],
        "fraction_bootstrap_delta_positive": float(np.mean(diff > 0)),
        "n_replicates": 2000, "seed": 1729})
    project_order = [project for label in ENVIRONMENTS for project in projects_by_label[label]]
    def project_accuracy(directory: str, project: str) -> float:
        reps = lda_replicate_predictions if directory == "kmeans_lda" else [predictions[directory]]
        assert reps is not None
        return float(np.mean([np.mean([r["predicted_label"] == r["true_label"]
                                        for r in rep if r["source_bioproject_accession"] == project])
                              for rep in reps]))
    primary_methods = [*METHODS[:3], METHODS[-1], *METHODS[3:7]]
    heat = np.asarray([[project_accuracy(directory, project)
                        for _, directory, _, _ in primary_methods] for project in project_order])
    figure = plt.figure(figsize=(16, 9.5))
    grid = figure.add_gridspec(1, 2, width_ratios=(0.92, 1.75), wspace=0.30)
    shift, axis = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    colors = {"Taxonomy": "#26727A", "Evo2": "#D4673A"}
    primary = [*output[:3], output[-1], *output[3:7]]
    y = np.arange(len(primary))[::-1]
    for position, row in zip(y, primary, strict=True):
        color = colors[row["group"]]
        shift.plot([row["core_macro_f1"], row["panel_macro_f1"]], [position, position], color="#B8B4AB", linewidth=1.7)
        shift.scatter(row["core_macro_f1"], position, s=64, facecolor="white", edgecolor=color, linewidth=1.7)
        shift.scatter(row["panel_macro_f1"], position, s=64, color=color, edgecolor="#2A2A27", linewidth=0.5)
    shift.set_yticks(y, [row["display"] for row in primary])
    shift.set_xlim(0.35, 1.01); shift.set_xlabel("Macro F1")
    shift.grid(axis="x", color="#E2DED5", linewidth=0.8)
    shift.spines[["top", "right", "left"]].set_visible(False)
    shift.tick_params(axis="y", length=0)
    shift.text(-0.14, 1.02, "A", transform=shift.transAxes, fontsize=15, fontweight="bold", va="top")
    shift.text(0.03, -0.08, "open: core OOF   filled: external panel",
               transform=shift.transAxes, fontsize=8, color="#555550")
    image = axis.imshow(heat, aspect="auto", vmin=0, vmax=1, cmap="YlGnBu")
    axis.set_xticks(np.arange(len(primary)), [row["display"] for row in primary], rotation=42, ha="right")
    labels = {r["source_bioproject_accession"]: r["environment"] for r in panel}
    axis.set_yticks(np.arange(15), [f"{project}  ({labels[project]})" for project in project_order])
    axis.tick_params(length=0, labelsize=8.5)
    for i in range(15):
        for j in range(len(primary)):
            axis.text(j, i, f"{heat[i,j]:.1f}", ha="center", va="center", fontsize=7.4,
                      color="white" if heat[i,j] > .55 else "#242421")
    axis.spines[:].set_visible(False)
    axis.text(-0.06, 1.02, "B", transform=axis.transAxes, fontsize=15, fontweight="bold", va="top")
    figure.colorbar(image, ax=axis, fraction=.030, pad=.02, label="Fraction correctly classified")
    for extension in ("png", "pdf"):
        figure.savefig(FIGURES / f"core_challenging_panel_shift_current.{extension}",
                       dpi=300 if extension == "png" else None, bbox_inches="tight")
    plt.close(figure)
    write_json(OUT / "RESULTS_COMPLETE.json", {"n_methods": len(output), "n_panel": 50,
        "n_bioprojects": 15, "bootstrap_replicates": 2000, "bootstrap_seed": 1729,
        "lda_point_estimator": "mean_of_nine_separately_scored_six_configuration_refits",
        "inputs": identity, "implementation_sha256": sha256_file(Path(__file__)),
        "summary_sha256": sha256_file(TABLES / "challenging_panel_current.tsv"),
        "figure_sha256": sha256_file(FIGURES / "core_challenging_panel_shift_current.pdf")})
    print(f"[COMPLETE] current external results for {len(output)} methods")


if __name__ == "__main__": main()
