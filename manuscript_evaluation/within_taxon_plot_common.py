#!/usr/bin/env python3
"""Shared inputs and joint BioProject null plot helpers for within-taxon figures."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parents[1]
ANALYSIS = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1"
OBSERVED = ANALYSIS / "c_grid_decade_11pt_v1/outer_fold_performance.tsv"
METADATA = ANALYSIS / "summary.tsv"
NULL = PACKAGE / "manuscript_outputs/within_taxon/permutation_5000_global_null.tsv"
TEST = PACKAGE / "manuscript_outputs/within_taxon/permutation_5000_global_test.tsv"
TAXONOMY = PROJECT / "reference/kraken2/k2_pluspfp_full_20260226/ktaxonomy.tsv"
TNF_ROOT = ANALYSIS / "c_grid_decade_11pt_v1/joint_project_permutation/tnf_joint_null_5000"
MARKERS = {("genus_ancestor", "G"): "o", ("family_ancestor", "F"): "D",
           ("exact_taxid", "G"): "s", ("exact_taxid", "S"): "^"}
COLORS = {"evo2": "#215C9A", "tnf": "#D17832"}


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_tnf_null(data):
    audit_path = TNF_ROOT / "FINAL_AUDIT.json"
    if not audit_path.is_file():
        return None
    audit = json.loads(audit_path.read_text())
    null_path = TNF_ROOT / "global_null.tsv"
    test_path = TNF_ROOT / "global_test.tsv"
    if (not audit["complete"] or audit["representation"] != "tnf" or
            audit["n_permutations"] != 5000 or
            sha(null_path) != audit["outputs"]["global_null.tsv"] or
            sha(test_path) != audit["outputs"]["global_test.tsv"]):
        raise ValueError("TNF joint null failed final artifact audit")
    records = read(null_path)
    if len(records) != 5000 or [int(row["permutation"]) for row in records] != list(range(1, 5001)):
        raise ValueError("Incomplete or unordered TNF joint null")
    values = np.asarray([float(row["mean_ba_improvement"]) for row in records])
    tests = {row["statistic"]: row for row in read(test_path)}
    primary = tests["mean_ba_improvement"]
    directional = tests["fraction_taxa_above_chance"]
    observed = float(np.mean([row["tnf_above_chance"] for row in data]))
    positive = sum(row["tnf_above_chance"] > 0 for row in data)
    exceed = int(np.count_nonzero(values >= observed))
    p = (exceed + 1) / 5001
    q95 = float(np.quantile(values, .95))
    if (positive != 27 or abs(observed - float(primary["observed"])) > 1e-12 or
            exceed != int(primary["n_null_ge_observed"]) or
            abs(p - float(primary["empirical_one_sided_p"])) > 1e-12 or
            abs(q95 - float(primary["null_q95"])) > 1e-12 or
            abs(positive / 29 - float(directional["observed"])) > 1e-12):
        raise ValueError("TNF plot statistics disagree with accepted global test")
    return {"values": values, "observed": observed, "positive": positive,
            "exceed": exceed, "p": p, "q95": q95,
            "direction_p": float(directional["empirical_one_sided_p"]),
            "input_sha256": {str(path): sha(path) for path in (audit_path, null_path, test_path)}}


def plot_null(axis, values, observed, q95, color, title, p, positive, direction_p, xlim=None):
    bins = np.linspace(min(values.min(), -.12), max(values.max(), .18), 42)
    axis.hist(values, bins=bins, color="#C3CDD7" if color == COLORS["evo2"] else "#E4CAB4",
              edgecolor="white", linewidth=.5)
    axis.axvline(observed, color=color, lw=2.35, label=f"Observed = {observed:.3f}")
    axis.axvline(q95, color="#626A73", lw=1.4, ls="--", label=f"Null 95th = {q95:.3f}")
    axis.axvline(0, color="#58616B", lw=.85, ls=":")
    if xlim is not None:
        axis.set_xlim(xlim)
    axis.set_title(title, loc="left", fontsize=11.3, fontweight="bold", pad=10)
    axis.set_ylabel("Permutations", fontsize=9)
    axis.legend(loc="upper left", frameon=False, fontsize=8.3)
    axis.text(0, -.29,
              f"One-sided p = {p:.3g}    Above-chance p = {direction_p:.3g} ({positive}/29)",
              transform=axis.transAxes, ha="left", va="top", fontsize=8.2,
              color="#4F5963", clip_on=False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#EDF0F2", linewidth=.7)
    axis.set_axisbelow(True)
