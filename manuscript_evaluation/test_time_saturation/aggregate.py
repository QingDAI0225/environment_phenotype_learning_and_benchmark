#!/usr/bin/env python3
"""Aggregate canonical-read fixed-model test-time saturation curves."""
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
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(HERE.parents[3])))
PACKAGE = HERE.parents[1]
ANALYSES = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
RUN = ANALYSES / "final_test_time_saturation_v1"
OUTPUT = PACKAGE / "manuscript_outputs/figures"
MAIN = PACKAGE / "manuscript_outputs/tables/core_main_table_current.tsv"
MATCHED = PACKAGE / "manuscript_outputs/figures/matched_retraining_fragment_depth_saturation_current.tsv"
SUBSETS = ANALYSES / "abmil_reconstructed_index_parity_v1/frozen_inputs/subsets_nine.tsv"
SUBSET_SHA256 = "4d3400958de909a4044c270137d4524aa2d8c9d677a3bc6a8c61429d4b9022a5"
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)
SPECS = (
    ("Taxonomy family XGBoost", "xgb", "#B77900", "-", "o", 1),
    ("Taxonomy species elastic net", "elastic_net", "#C32F27", "-", "s", 1),
    ("Taxonomy genus ABMIL", "abmil_genus", "#913F65", "-", "D", 1),
    ("Evo2 ABMIL (3 seeds)", "evo2_abmil", "#175AA1", "-", "o", 3),
    ("Evo2 ABMIL (10 seeds)", "evo2_abmil", "#4F86BD", "--", "s", 10),
    ("Evo2 anchor allocation", "gmm_anchor_units", "#21865D", "-", "^", 3),
    ("Evo2 mean pooling", "mean_pooling", "#7E9AC3", ":", "P", 3),
    ("TNF ABMIL", "tnf_abmil_accepted", "#7399C2", "-.", "v", 3),
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def files(method: str) -> list[Path]:
    if method == "gmm_anchor_units":
        subset_marker = RUN / "anchor_subsets/COMPLETE.json"
        subset_identity = json.loads(subset_marker.read_text())["identity"]
        if [item["sha256"] for item in subset_identity["manifests"]] != [SUBSET_SHA256]:
            raise RuntimeError("GMM read indices use a different subset manifest")
    if method == "gmm_anchor_units":
        paths = sorted((RUN / method).glob("outer_fold_*_seed*.tsv"))
        expected = 18
    else:
        paths = sorted((RUN / method).glob("outer_fold_*/predictions.tsv"))
        expected = 6
    if len(paths) != expected:
        raise RuntimeError(f"{method}: expected {expected} completed units, found {len(paths)}")
    for path in paths:
        marker = path.with_suffix(".COMPLETE.json") if method == "gmm_anchor_units" else path.parent / "COMPLETE.json"
        if not marker.is_file():
            raise RuntimeError(f"Missing completion marker: {marker}")
        complete = json.loads(marker.read_text())
        digest = complete.get("artifact_sha256", complete.get("predictions_sha256"))
        if digest != sha(path):
            raise RuntimeError(f"Changed prediction file: {path}")
        if method in ("evo2_abmil", "mean_pooling"):
            identities = complete.get("frozen_subset_manifest_sha256s")
            if identities != [SUBSET_SHA256]:
                raise RuntimeError(f"Wrong Evo2 read subset identity: {path}")
        elif method == "gmm_anchor_units":
            if complete["identity"]["subset_complete_sha256"] != sha(RUN / "anchor_subsets/COMPLETE.json"):
                raise RuntimeError(f"Wrong GMM read subset identity: {path}")
        elif complete.get("canonical_low_depth_subsets_sha256", complete.get("canonical_subsets_sha256")) != SUBSET_SHA256:
            raise RuntimeError(f"Wrong read subset identity: {path}")
    return paths


def load(method: str):
    predictions = defaultdict(dict)
    truth = {}
    for path in files(method):
        for row in read(path):
            depth = int(row.get("depth", row.get("chunk_count")))
            rep = int(row.get("replicate", row.get("replicate_id")))
            sample = row["sample_id"]
            seed = int(row.get("seed_index", row.get("seed", 1)))
            key = (depth, rep, sample)
            if seed in predictions[key]:
                raise RuntimeError(f"Duplicate prediction: {method}/{key}/{seed}")
            predictions[key][seed] = np.asarray([float(row[f"prob_{label}"]) for label in CLASSES])
            identity = (int(row["outer_fold"]), row["true_label"])
            if sample in truth and truth[sample] != identity:
                raise RuntimeError(f"Inconsistent fold/label: {sample}")
            truth[sample] = identity
    if len(truth) != 150 or {v[0] for v in truth.values()} != set(range(1, 7)):
        raise RuntimeError(f"{method}: incomplete outer-test sample panel")
    return predictions, truth


def main():
    if sha(SUBSETS) != SUBSET_SHA256:
        raise RuntimeError("Canonical subset SHA changed")
    main = {row["method"]: float(row["macro_f1"]) for row in read(MAIN)}
    matched = {row["method"]: float(row["mean_macro_f1"]) for row in read(MATCHED) if row["depth"] == "2000"}
    targets = {
        "Taxonomy family XGBoost": main["Taxonomy family + XGBoost"],
        "Taxonomy species elastic net": main["Taxonomy species + Elastic net"],
        "Taxonomy genus ABMIL": main["Taxonomy genus + ABMIL"],
        "Evo2 ABMIL (3 seeds)": main["Evo2 ABMIL (3 seeds)"],
        "Evo2 ABMIL (10 seeds)": main["Evo2 ABMIL (10 seeds)"],
        "Evo2 anchor allocation": main["Evo2 GMM anchors"],
        "Evo2 mean pooling": matched["Evo2 mean pooling"],
        "TNF ABMIL": matched["TNF ABMIL"],
    }
    cache = {method: load(method) for method in {spec[1] for spec in SPECS}}
    out_rows = []
    for label, method, color, linestyle, marker, nseed in SPECS:
        prediction, truth = cache[method]
        ids = sorted(truth)
        y = np.asarray([CLASSES.index(truth[s][1]) for s in ids])
        for depth in DEPTHS:
            scores = []
            for rep in ((1,) if depth == 2000 else range(1, 11)):
                probabilities = []
                for sample in ids:
                    by_seed = prediction[(depth, rep, sample)]
                    if method == "gmm_anchor_units":
                        selected = (20260819, 20260820, 20260821)
                    else:
                        selected = tuple(range(1, nseed + 1))
                    if not set(selected).issubset(by_seed):
                        raise RuntimeError(f"Missing seeds for {label}/{depth}/{rep}/{sample}")
                    probabilities.append(np.mean([by_seed[seed] for seed in selected], axis=0))
                guessed = np.argmax(np.asarray(probabilities), axis=1)
                scores.append(float(f1_score(y, guessed, labels=np.arange(5), average="macro", zero_division=0)))
            mean = float(np.mean(scores))
            if depth == 2000 and abs(mean - targets[label]) > 1e-9:
                raise RuntimeError(f"{label} full-depth endpoint {mean} differs from accepted {targets[label]}")
            out_rows.append({"method": label, "depth": depth, "mean_macro_f1": mean,
                             "sd_macro_f1": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                             "n_test_subsets": len(scores), "model_seed_count": nseed,
                             "canonical_read_subset_sha256": SUBSET_SHA256})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "test_time_fragment_depth_saturation_current.tsv"
    with target.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(out_rows)
    fig, ax = plt.subplots(figsize=(9.1, 5.7))
    for label, method, color, linestyle, marker, _ in SPECS:
        series = [row for row in out_rows if row["method"] == label]
        ax.plot([row["depth"] for row in series], [row["mean_macro_f1"] for row in series],
                label=label, color=color, linestyle=linestyle, marker=marker, linewidth=2, markersize=5)
    ax.set_xscale("log")
    ax.set_xticks(DEPTHS, [str(depth) for depth in DEPTHS])
    ax.set_xlabel("Test fragments per BioSample")
    ax.set_ylabel("Out-of-fold macro F1")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", framealpha=0.9, fontsize=8, ncol=2)
    fig.tight_layout()
    prefix = OUTPUT / "test_time_fragment_depth_saturation_current"
    fig.savefig(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".png"), dpi=250)
    print(target)


if __name__ == "__main__":
    main()
