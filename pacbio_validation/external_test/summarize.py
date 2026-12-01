#!/usr/bin/env python3
"""Score frozen PacBio external predictions by panel and BioProject."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
OUT = ROOT / "pacbio_validation/external_test"
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
METHODS = ("xgb_family", "enet_species", "taxonomy_abmil_species", "taxonomy_abmil_genus", "evo2_abmil_3seed",
           "evo2_abmil_10seed", "gmm_anchor", "kmeans_xgb", "kmeans_lda")


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def to_predictions(rows: list[dict[str, str]], identifiers: list[str]) -> list[str]:
    by_id = {row["biosample_accession"]: row for row in rows}
    if len(by_id) != len(identifiers) or set(by_id) != set(identifiers):
        raise RuntimeError("Prediction panel identity mismatch")
    return [by_id[sample]["predicted_label"] for sample in identifiers]


def lda_replications(identifiers: list[str]) -> list[list[str]]:
    result = []
    for rep in range(1, 10):
        folds = []
        for fold in range(1, 7):
            path = OUT / "kmeans_lda/members" / f"member_fold{fold:02d}_seed{rep:02d}/predictions.tsv"
            rows = {row["biosample_accession"]: row for row in read(path)}
            if set(rows) != set(identifiers):
                raise RuntimeError(f"LDA member sample mismatch: {path}")
            folds.append(np.asarray([[float(rows[sample][f"prob_{label}"]) for label in CLASSES]
                                     for sample in identifiers]))
        mean = np.mean(folds, axis=0)
        result.append([CLASSES[int(i)] for i in mean.argmax(axis=1)])
    return result


def main() -> None:
    manifest = read(OUT / "taxonomy/kraken2_frag4000_biosample_manifest.tsv")
    group_path = OUT / "evaluation_groups.tsv"
    if not group_path.is_file():
        group_path = Path(__file__).with_name("metadata") / "evaluation_groups.tsv"
    grouping = {row["biosample"]: row for row in read(group_path)}
    identifiers = [row["biosample_accession"] for row in manifest]
    if set(identifiers) != set(grouping) or len(set(identifiers)) != len(manifest):
        raise RuntimeError("Sample manifest and PacBio group labels differ")
    truth = [row["environment"] for row in manifest]
    if any(grouping[row["biosample_accession"]]["source_panel"] != row["panel"]
           or grouping[row["biosample_accession"]]["environment"].capitalize() != row["environment"]
           or grouping[row["biosample_accession"]]["bioproject"] != row["source_bioproject_accession"]
           for row in manifest):
        raise RuntimeError("Evaluation grouping disagrees with frozen source manifest")
    panels = [grouping[row["biosample_accession"]]["evaluation_panel"] for row in manifest]
    projects = [row["source_bioproject_accession"] for row in manifest]
    predictions: dict[str, list[list[str]]] = {}
    for method in METHODS:
        rows = read(OUT / method / "ensemble/predictions.tsv")
        by_id = {row["biosample_accession"]: row for row in rows}
        if set(by_id) != set(identifiers) or any(by_id[sample]["true_label"] != truth[i]
                or by_id[sample]["source_bioproject_accession"] != projects[i]
                for i, sample in enumerate(identifiers)):
            raise RuntimeError(f"External label or BioProject mismatch: {method}")
        predictions[method] = lda_replications(identifiers) if method == "kmeans_lda" else [to_predictions(rows, identifiers)]
    scores = []
    for method, reps in predictions.items():
        for panel in ("all", "canonical", "challenging"):
            take = [i for i, value in enumerate(panels)
                    if value in ("canonical", "challenging") and (panel == "all" or value == panel)]
            y = [truth[i] for i in take]
            observed = [label for label in CLASSES if label in y]
            one = []
            for pred in reps:
                p = [pred[i] for i in take]
                one.append((float(accuracy_score(y, p)),
                            float(balanced_accuracy_score(y, p)),
                            float(f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)),
                            float(f1_score(y, p, labels=observed, average="macro", zero_division=0))))
            mean = np.mean(one, axis=0)
            scores.append({"method": method, "panel": panel, "n_samples": len(take),
                           "n_bioprojects": len({projects[i] for i in take}),
                           "n_replications": len(reps), "class_counts": json.dumps(dict(Counter(y)), sort_keys=True),
                           "accuracy": mean[0], "balanced_accuracy_observed_classes": mean[1],
                           "macro_f1_all_five_classes": mean[2], "macro_f1_observed_classes": mean[3]})
    write(OUT / "pacbio_external_performance.tsv", scores)
    project_rows = []
    groups = defaultdict(list)
    for index, row in enumerate(manifest):
        if panels[index] in ("canonical", "challenging"):
            groups[(panels[index], row["source_bioproject_accession"], row["environment"])].append(index)
    for (panel, project, environment), indices in sorted(groups.items()):
        titles = sorted({grouping[identifiers[i]]["sample_title"] for i in indices if grouping[identifiers[i]]["sample_title"]})
        base = {"panel": panel, "environment": environment, "bioproject": project,
                "metadata": " | ".join(titles), "n_samples": len(indices),
                "biosamples": ";".join(identifiers[i] for i in indices)}
        for method, reps in predictions.items():
            correct = np.mean([sum(pred[i] == truth[i] for i in indices) for pred in reps])
            wrong = {label: np.mean([sum(pred[i] == label for i in indices) for pred in reps])
                     for label in CLASSES if label != environment}
            wrong = {label: round(float(count), 6) for label, count in wrong.items() if count > 0}
            project_rows.append({**base, "method": method, "correct_mean": float(correct),
                                 "total": len(indices), "wrong_class_counts": json.dumps(wrong, sort_keys=True),
                                 "n_replications": len(reps)})
    write(OUT / "pacbio_external_by_bioproject.tsv", project_rows)
    print("[COMPLETE]", len(scores), "performance rows and", len(project_rows), "project/method rows")


if __name__ == "__main__":
    main()
