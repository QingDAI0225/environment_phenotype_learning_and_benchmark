#!/usr/bin/env python3
"""Aggregate PacBio fixed-model test-time saturation by panel and method."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "pacbio_validation/external_test"
OUT = Path(__file__).resolve().parent
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500)
METHODS = ("xgb_family", "enet_species", "taxonomy_abmil_species", "taxonomy_abmil_genus", "evo2_abmil_3seed",
           "evo2_abmil_10seed", "gmm_anchor", "kmeans_xgb", "kmeans_lda")
COLORS = ("#b77900", "#c32f27", "#913f65", "#b25891", "#175aa1", "#4f86bd", "#21865d", "#696969", "#8f8f8f")
DISPLAY = ("Family XGBoost", "Species elastic net", "Species ABMIL", "Genus ABMIL", "Evo2 ABMIL (3 seeds)",
           "Evo2 ABMIL (10 seeds)", "Evo2 anchor allocation", "K-means XGBoost", "K-means LDA")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)


def members(method):
    count = 9 if method == "kmeans_lda" else 10 if method == "evo2_abmil_10seed" else 3
    folder = "evo2_abmil_10seed" if method == "evo2_abmil_3seed" else method
    return [OUT / folder / "members" / f"member_fold{fold:02d}_seed{seed:02d}"
            for fold in range(1, 7) for seed in range(1, count + 1)]


def score(truth, probs, panel):
    take = np.asarray([index for index, label in enumerate(panel) if label != "none"])
    observed = [label for label in CLASSES if label in {truth[index] for index in take}]
    prediction = [CLASSES[index] for index in probs[take].argmax(axis=1)]
    actual = [truth[index] for index in take]
    return {"n_samples": len(take), "accuracy": float(accuracy_score(actual, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, prediction)),
            "macro_f1_all5": float(f1_score(actual, prediction, labels=CLASSES, average="macro", zero_division=0)),
            "macro_f1_observed": float(f1_score(actual, prediction, labels=observed, average="macro", zero_division=0))}


def main():
    prepared = json.loads((OUT / "PREPARED.json").read_text())
    if prepared["identity"]["base_seed"] != 1729 or list(prepared["identity"]["depths"]) != list(DEPTHS):
        raise RuntimeError("Unexpected frozen PacBio subset protocol")
    metadata = sorted(read(PANEL / "taxonomy/kraken2_frag4000_biosample_manifest.tsv"),
                      key=lambda row: (row["environment"], row["benchmark_project_id"], row["biosample_accession"]))
    samples = [row["biosample_accession"] for row in metadata]
    index = {sample: i for i, sample in enumerate(samples)}
    truth = [row["environment"] for row in metadata]
    source_panel = [row["panel"] for row in metadata]
    evaluation_groups = {row["biosample"]: row for row in read(PANEL / "evaluation_groups.tsv")}
    if len(evaluation_groups) != 148 or any(
        evaluation_groups[row["biosample_accession"]]["source_panel"] != row["panel"]
        or evaluation_groups[row["biosample_accession"]]["environment"].capitalize() != row["environment"]
        or evaluation_groups[row["biosample_accession"]]["bioproject"] != row["source_bioproject_accession"]
        for row in metadata
    ):
        raise RuntimeError("Evaluation groups disagree with frozen source manifest")
    panel = [evaluation_groups[sample]["evaluation_panel"] for sample in samples]
    if len(samples) != 148 or len(index) != 148:
        raise RuntimeError("Unexpected PacBio panel")
    conditions = [(depth, rep) for depth in DEPTHS for rep in range(1, 11)]
    condition_index = {condition: i for i, condition in enumerate(conditions)}
    prediction_rows = []
    metric_rows = []
    summary_rows = []
    prepared_sha256 = sha(OUT / "PREPARED.json")
    indices_sha256 = sha(OUT / "subset_indices.npz")
    for method in METHODS:
        paths = members(method)
        lda_replications = method == "kmeans_lda"
        summed = np.zeros((9, 90, 148, 5) if lda_replications else (90, 148, 5), dtype=np.float64)
        for member in paths:
            marker = json.loads((member / "COMPLETE.json").read_text())
            if marker.get("prepared_sha256", prepared_sha256) != prepared_sha256:
                raise RuntimeError(f"Subset preparation differs: {member}")
            if marker.get("subset_indices_sha256", indices_sha256) != indices_sha256:
                raise RuntimeError(f"Read subset indices differ: {member}")
            if marker["predictions_sha256"] != sha(member / "predictions.tsv"):
                raise RuntimeError(f"Changed member predictions: {member}")
            model_replication = int(member.name.rsplit("seed", 1)[1]) - 1 if lda_replications else 0
            seen = np.zeros((90, 148), dtype=np.uint8)
            with (member / "predictions.tsv").open(newline="") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    condition = condition_index[(int(row["depth"]), int(row["replicate"]))]
                    sample = index[row["biosample_accession"]]
                    if seen[condition, sample] or row["true_label"] != truth[sample] or row["panel"] != source_panel[sample]:
                        raise RuntimeError(f"Invalid member row: {member} {condition} {sample}")
                    seen[condition, sample] = 1
                    if lda_replications:
                        summed[model_replication, condition, sample] += [float(row[f"prob_{label}"]) for label in CLASSES]
                    else:
                        summed[condition, sample] += [float(row[f"prob_{label}"]) for label in CLASSES]
            if not np.all(seen == 1):
                raise RuntimeError(f"Incomplete member: {member}")
        probabilities = summed / (6 if lda_replications else len(paths))
        full_path = PANEL / method / "ensemble/predictions.tsv"
        full = {row["biosample_accession"]: row for row in read(full_path)}
        if set(full) != set(samples):
            raise RuntimeError(f"Full-depth endpoint sample mismatch: {method}")
        full_by_model = []
        if lda_replications:
            for model_replication in range(1, 10):
                fold_values = []
                for fold in range(1, 7):
                    path = PANEL / "kmeans_lda/members" / f"member_fold{fold:02d}_seed{model_replication:02d}/predictions.tsv"
                    rows = {row["biosample_accession"]: row for row in read(path)}
                    if set(rows) != set(samples):
                        raise RuntimeError(f"Full-depth LDA member mismatch: {path}")
                    fold_values.append(np.asarray([[float(rows[sample][f"prob_{label}"]) for label in CLASSES]
                                                   for sample in samples]))
                full_by_model.append(np.mean(fold_values, axis=0))
        for condition, (depth, rep) in enumerate(conditions + [(2000, 1)]):
            if lda_replications:
                model_values = probabilities[:, condition] if depth != 2000 else np.asarray(full_by_model)
            else:
                endpoint = np.asarray([[float(full[sample][f"prob_{label}"]) for label in CLASSES] for sample in samples])
                model_values = [probabilities[condition] if depth != 2000 else endpoint]
            for model_replication, values in enumerate(model_values, start=1):
                if not np.allclose(values.sum(axis=1), 1.0, atol=1e-5):
                    raise RuntimeError(f"Invalid probabilities: {method} {depth} {rep} {model_replication}")
                for sample, truth_label, panel_label, source_label, value in zip(samples, truth, panel, source_panel, values, strict=True):
                    prediction_rows.append({"method": method, "depth": depth, "replicate": rep,
                        "model_replication": model_replication, "biosample_accession": sample,
                        "panel": panel_label, "source_panel": source_label, "true_label": truth_label,
                        "predicted_label": CLASSES[int(value.argmax())],
                        **{f"prob_{label}": float(prob) for label, prob in zip(CLASSES, value, strict=True)}})
                for group in ("all", "canonical", "challenging"):
                    selected = [group if label in ("canonical", "challenging")
                                and (group == "all" or label == group) else "none" for label in panel]
                    metric_rows.append({"method": method, "panel": group, "depth": depth, "replicate": rep,
                                        "model_replication": model_replication, **score(truth, values, selected)})
        for group in ("all", "canonical", "challenging"):
            for depth in (*DEPTHS, 2000):
                subset = [row for row in metric_rows if row["method"] == method and row["panel"] == group and row["depth"] == depth]
                by_test_replicate = sorted({row["replicate"] for row in subset})
                n = len(by_test_replicate)
                summary = {"method": method, "panel": group, "depth": depth, "n_replicates": n,
                           "n_model_replications": 9 if lda_replications else 1,
                           "n_samples": subset[0]["n_samples"]}
                for key in ("accuracy", "balanced_accuracy", "macro_f1_all5", "macro_f1_observed"):
                    vals = np.asarray([np.mean([row[key] for row in subset if row["replicate"] == rep])
                                       for rep in by_test_replicate])
                    summary[f"{key}_mean"] = float(vals.mean())
                    summary[f"{key}_se"] = float(vals.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                summary_rows.append(summary)
    write(OUT / "predictions.tsv", prediction_rows)
    write(OUT / "metrics.tsv", metric_rows)
    write(OUT / "summary.tsv", summary_rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, group in zip(axes, ("all", "canonical", "challenging"), strict=True):
        for method, color, label in zip(METHODS, COLORS, DISPLAY, strict=True):
            values = [row for row in summary_rows if row["method"] == method and row["panel"] == group]
            values.sort(key=lambda row: row["depth"])
            ax.plot([row["depth"] for row in values], [row["macro_f1_observed_mean"] for row in values],
                    marker="o", markersize=2.5, linewidth=1.3, color=color, label=label)
        n_classes = len({label for label, assignment in zip(truth, panel, strict=True)
                         if assignment in ("canonical", "challenging")
                         and (group == "all" or assignment == group)})
        ax.set(xscale="log", xlabel="Test fragments per BioSample",
               title=f"{group.capitalize()} (n={values[0]['n_samples']}; {n_classes} classes)")
        ax.set_xticks((*DEPTHS, 2000), [str(depth) for depth in (*DEPTHS, 2000)],
                      rotation=45, ha="right", fontsize=7)
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Macro F1 (classes present in panel)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.13), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "pacbio_test_time_saturation.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(OUT / "pacbio_test_time_saturation.png", dpi=220, bbox_inches="tight")
    print("[COMPLETE]", OUT / "summary.tsv")


if __name__ == "__main__":
    main()
