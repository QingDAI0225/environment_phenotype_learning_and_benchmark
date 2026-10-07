#!/usr/bin/env python3
"""Audit nested project holdouts and summarize all 29 within-taxon probes."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1"
N_NULL = 99


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def bh(rows: list[dict[str, object]], field: str, target: str) -> None:
    order = sorted(range(len(rows)), key=lambda index: float(rows[index][field]))
    running = 1.0
    for reverse_rank in range(len(order) - 1, -1, -1):
        index = order[reverse_rank]
        running = min(running, float(rows[index][field]) * len(rows) / (reverse_rank + 1))
        rows[index][target] = running


def bootstrap_projects(rows: list[dict[str, str]], seed: int) -> tuple[float, float, float, int]:
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row in rows:
        grouped[(row["environment"], row["source_bioproject_accession"])].append(
            int(row["environment"] == row["predicted_environment"]))
    by_env: dict[str, list[float]] = defaultdict(list)
    for (environment, _project), hits in grouped.items():
        by_env[environment].append(float(np.mean(hits)))
    envs = sorted(by_env)
    arrays = [np.asarray(by_env[environment]) for environment in envs]
    point = float(np.mean([np.mean(values) for values in arrays]))
    rng = np.random.default_rng(seed)
    samples = np.empty(10000)
    for index in range(len(samples)):
        samples[index] = np.mean([np.mean(rng.choice(values, size=len(values), replace=True))
                                  for values in arrays])
    return point, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)), min(map(len, arrays))


def audit_splits(outer: list[dict[str, str]], inner: list[dict[str, str]]) -> tuple[int, int]:
    outer_groups: dict[tuple[str, str, str], dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    inner_groups: dict[tuple[str, str, str, str], dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in outer:
        outer_groups[(row["cohort"], row["taxid"], row["split"])][row["role"]].append(row)
    for row in inner:
        inner_groups[(row["cohort"], row["taxid"], row["split"], row["inner_split"])][row["role"]].append(row)
    for block, roles in outer_groups.items():
        train, test = roles["train"], roles["test"]
        for field in ("source_bioproject_accession", "biosample_accession"):
            if {row[field] for row in train} & {row[field] for row in test}:
                raise RuntimeError(f"Outer {field} leakage: {block}")
    for block, roles in inner_groups.items():
        train, validation = roles["train"], roles["validation"]
        outer_training_keys = {(row["biosample_accession"], row["read_id"])
                               for row in outer_groups[block[:3]]["train"]}
        for field in ("source_bioproject_accession", "biosample_accession"):
            if {row[field] for row in train} & {row[field] for row in validation}:
                raise RuntimeError(f"Inner {field} leakage: {block}")
        if not {(row["biosample_accession"], row["read_id"]) for row in train + validation} <= outer_training_keys:
            raise RuntimeError(f"Inner fold uses outer-test reads: {block}")
    return len(outer_groups), len(inner_groups)


def main() -> None:
    prep = json.loads((OUT / "PREPARE_COMPLETE.json").read_text())
    for name, expected in prep["outputs"].items():
        if sha(OUT / name) != expected:
            raise RuntimeError(f"Frozen preparation changed: {name}")
    depths = read(OUT / "depth_plan.tsv")
    outer = read(OUT / "outer_plan.tsv")
    inner = read(OUT / "inner_plan.tsv")
    outer_count, inner_count = audit_splits(outer, inner)
    if len(depths) != 29 or outer_count != prep["n_outer_blocks"] or inner_count != prep["n_inner_blocks"]:
        raise RuntimeError("Expected 29 taxa and all frozen project-disjoint blocks")
    summary = []
    unit_hashes = {}
    total_convergence = 0
    for task in depths:
        cohort, taxid = task["cohort"], task["taxid"]
        unit = OUT / "units" / cohort / f"taxid_{taxid}"
        complete_path = unit / "COMPLETE.json"
        complete = json.loads(complete_path.read_text())
        if not complete["complete"] or int(complete["n_outer_splits"]) != int(task["n_outer_splits"]):
            raise RuntimeError(f"Incomplete unit: {unit}")
        for name, expected in complete["outputs"].items():
            if sha(unit / name) != expected:
                raise RuntimeError(f"Changed unit artifact: {unit / name}")
        total_convergence += int(complete["convergence_warnings"])
        unit_hashes[f"{cohort}:{taxid}"] = sha(complete_path)
        metrics = read(unit / "per_split_metrics.tsv")
        predictions = read(unit / "predictions.tsv")
        null_rows = read(unit / "null_metrics.tsv")
        tuning = read(unit / "inner_tuning.tsv")
        if len(metrics) != 2 * int(task["n_outer_splits"]) or len(tuning) != len(metrics) * 4:
            raise RuntimeError(f"Metric or tuning rows missing: {unit}")
        labels = sorted(task["environments"].split(","))
        for representation in ("evo2", "tnf"):
            actual = [row for row in metrics if row["representation"] == representation]
            pred = [row for row in predictions if row["representation"] == representation]
            observed = float(np.mean([float(row["balanced_accuracy"]) for row in actual]))
            point, low, high, min_projects = bootstrap_projects(pred, 1729 + int(taxid) + (representation == "tnf"))
            item: dict[str, object] = {"cohort": cohort, "taxid": taxid, "taxon_name": task["taxon_name"],
                                       "mode": task["mode"], "representation": representation,
                                       "n_environments": len(labels), "environments": task["environments"],
                                       "chance_balanced_accuracy": 1 / len(labels),
                                       "train_reads_per_environment": int(task["train_reads_per_environment"]),
                                       "test_reads_per_environment": int(task["test_reads_per_environment"]),
                                       "n_outer_splits": len(actual), "min_heldout_projects_per_environment": min_projects,
                                       "mean_outer_balanced_accuracy": observed,
                                       "mean_outer_macro_f1": float(np.mean([float(row["macro_f1"]) for row in actual])),
                                       "project_cluster_balanced_accuracy": point,
                                       "project_bootstrap_ci95_low": low, "project_bootstrap_ci95_high": high}
            if representation == "evo2":
                for kind in ("permuted_embedding", "permuted_project_labels"):
                    control = [row for row in null_rows if row["null_type"] == kind]
                    by_rep: dict[int, list[float]] = defaultdict(list)
                    for row in control:
                        by_rep[int(row["replicate"])].append(float(row["balanced_accuracy"]))
                    if set(by_rep) != set(range(1, N_NULL + 1)) or any(len(values) != len(actual) for values in by_rep.values()):
                        raise RuntimeError(f"Null table incomplete: {unit} {kind}")
                    null_scores = np.asarray([np.mean(by_rep[index]) for index in range(1, N_NULL + 1)])
                    item[f"{kind}_mean_balanced_accuracy"] = float(np.mean(null_scores))
                    item[f"{kind}_empirical_p"] = float((1 + np.sum(null_scores >= observed)) / (N_NULL + 1))
            summary.append(item)
    evo_rows = [row for row in summary if row["representation"] == "evo2"]
    for kind in ("permuted_embedding", "permuted_project_labels"):
        bh(evo_rows, f"{kind}_empirical_p", f"{kind}_bh_q")
    write(OUT / "summary.tsv", summary)
    figure, axes = plt.subplots(2, 1, figsize=(14, 13), layout="constrained")
    for axis, cohort in zip(axes, ("panel", "broad")):
        taxa = [row for row in evo_rows if row["cohort"] == cohort]
        taxa.sort(key=lambda row: int(row["taxid"]))
        x = np.arange(len(taxa))
        evo = np.asarray([row["project_cluster_balanced_accuracy"] for row in taxa])
        tnf = np.asarray([next(row["project_cluster_balanced_accuracy"] for row in summary
                               if row["cohort"] == cohort and row["taxid"] == taxon["taxid"] and row["representation"] == "tnf")
                          for taxon in taxa])
        chance = np.asarray([row["chance_balanced_accuracy"] for row in taxa])
        axis.bar(x - .18, evo, width=.36, label="Evo2", color="#3B5BA5")
        axis.bar(x + .18, tnf, width=.36, label="TNF", color="#B27943")
        axis.scatter(x, chance, marker="_", s=220, color="black", label="Chance")
        axis.set_xticks(x, [str(row["taxon_name"]) for row in taxa], rotation=60, ha="right")
        axis.set_ylim(0, 1)
        axis.set_ylabel("Project-cluster balanced accuracy")
        axis.set_title(f"{cohort}: nested BioProject-held-out test")
        axis.legend(loc="upper left")
    figure.savefig(OUT / "within_taxon_project_nested.png", dpi=200)
    figure.savefig(OUT / "within_taxon_project_nested.pdf")
    plt.close(figure)
    report = {"complete": True, "n_taxa": len(depths), "n_outer_blocks": outer_count,
              "n_inner_blocks": inner_count, "n_null_replicates": N_NULL,
              "outer_group": "source BioProject", "inner_group": "source BioProject",
              "biosample_disjoint_at_both_layers": True,
              "convergence_warnings": total_convergence,
              "project_label_null": "permuted training BioProject labels with observed inner-selected C fixed; test labels unchanged",
              "n_project_null_bh_q_below_0_05": sum(float(row["permuted_project_labels_bh_q"]) < 0.05 for row in evo_rows),
              "unit_complete_sha256": unit_hashes,
              "outputs": {name: sha(OUT / name) for name in ("summary.tsv", "within_taxon_project_nested.png",
                                                       "within_taxon_project_nested.pdf")},
              "source_sha256": sha(Path(__file__))}
    (OUT / "FINAL_AUDIT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: report[key] for key in ("n_taxa", "n_outer_blocks", "n_inner_blocks",
                                                    "n_project_null_bh_q_below_0_05", "convergence_warnings")}))


if __name__ == "__main__":
    main()
