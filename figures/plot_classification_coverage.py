#!/usr/bin/env python3
"""Plot nested family/genus/species coverage from full PlusPFP Kraken2 reports."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from output import figure_directory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/tables/kraken2_rank_classified_fraction_by_environment.tsv"
ENVIRONMENTS = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
RANKS = ("family", "genus", "species")
COLORS = {"family": "#4D7F9C", "genus": "#B58A55", "species": "#78956E"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=SOURCE)
    table = parser.parse_args().table
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    lookup = {(row["environment"], row["taxonomic_rank"]): row for row in rows}
    if len(rows) != 15 or set(lookup) != {(e, r) for e in ENVIRONMENTS for r in RANKS}:
        raise ValueError("Expected five environments and three ranks")
    for environment in ENVIRONMENTS:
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
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "rank-coverage"})
    output = figure_directory() / "kraken2_rank_classified_fraction_by_environment"
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(output.with_suffix(".png"), dpi=300)
    fig.savefig(output.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)
    print(f"Rendered full PlusPFP nested coverage from {table}")


if __name__ == "__main__":
    main()
