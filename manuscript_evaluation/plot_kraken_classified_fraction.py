#!/usr/bin/env python3
"""Plot nested family/genus/species coverage from full PlusPFP Kraken2 reports."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
ANALYSIS = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses/taxonomy_pinned_kraken_reproduction_v1/classified_fraction/nested_coverage"
SOURCE = ANALYSIS / "new_corrected/kraken2_rank_classified_fraction_by_environment.tsv"
AUDIT = ANALYSIS / "NESTED_COVERAGE_AUDIT.json"
OUTPUT = PROJECT / "manuscript/figures/kraken2_rank_classified_fraction_by_environment"
ENVIRONMENTS = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
RANKS = ("family", "genus", "species")
COLORS = {"family": "#4D7F9C", "genus": "#B58A55", "species": "#78956E"}


def main() -> None:
    audit = json.loads(AUDIT.read_text())
    wide = ANALYSIS / "nested_rank_coverage_new_wide.tsv"
    if hashlib.sha256(wide.read_bytes()).hexdigest() != audit["new_wide_sha256"]:
        raise ValueError("Full PlusPFP coverage table SHA256 differs from its report audit")
    with wide.open(newline="") as handle:
        wide_rows = {row["environment"]: row for row in csv.DictReader(handle, delimiter="\t")}
    with SOURCE.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    lookup = {(row["environment"], row["taxonomic_rank"]): row for row in rows}
    if len(rows) != 15 or set(lookup) != {(e, r) for e in ENVIRONMENTS for r in RANKS}:
        raise ValueError("Expected five environments and three ranks")
    for environment in ENVIRONMENTS:
        for rank in RANKS:
            expected = int(wide_rows[environment][f"{rank}_classified_reads"]) / int(wide_rows[environment]["n_reads"])
            actual = float(lookup[(environment, rank)]["mean_classified_fraction"])
            if abs(expected - actual) > 1e-12:
                raise ValueError(f"Environment summary differs from audited read counts: {environment}, {rank}")
        means = [float(lookup[(environment, rank)]["mean_classified_fraction"]) for rank in RANKS]
        if means != sorted(means, reverse=True):
            raise ValueError(f"Non-nested rank means: {environment}")
        if any(int(lookup[(environment, rank)]["n_samples"]) != 30 for rank in RANKS):
            raise ValueError(f"Expected 30 samples per environment: {environment}")

    x = np.arange(len(ENVIRONMENTS))
    width = 0.24
    fig, axis = plt.subplots(figsize=(10.5, 6.2))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.95, bottom=0.17)
    for rank_index, rank in enumerate(RANKS):
        series = [lookup[(environment, rank)] for environment in ENVIRONMENTS]
        means = np.array([float(row["mean_classified_fraction"]) for row in series])
        low = means - np.array([float(row["ci95_lower"]) for row in series])
        high = np.array([float(row["ci95_upper"]) for row in series]) - means
        axis.bar(x + (rank_index - 1) * width, means, width,
                 yerr=np.vstack([low, high]), capsize=3, color=COLORS[rank],
                 edgecolor="none", error_kw={"elinewidth": 1.2, "ecolor": "#20272B"},
                 label=rank.title())
    axis.set_xticks(x, ENVIRONMENTS)
    axis.set_ylim(0, 1)
    ticks = np.linspace(0, 1, 6)
    axis.set_yticks(ticks, [f"{v:.0%}" for v in ticks])
    axis.set_ylabel("Reads classified to at least this rank")
    axis.grid(axis="y", color="#D2D5D2", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=3, loc="upper right")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300)
    plt.close(fig)
    svg = ANALYSIS / "new_corrected/kraken2_rank_classified_fraction_by_environment.svg"
    OUTPUT.with_suffix(".svg").write_bytes(svg.read_bytes())
    OUTPUT.with_suffix(".tsv").write_bytes(SOURCE.read_bytes())
    print(f"Rendered full PlusPFP nested coverage from {SOURCE}")


if __name__ == "__main__":
    main()
