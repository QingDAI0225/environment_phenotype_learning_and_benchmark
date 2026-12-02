#!/usr/bin/env python3
"""Plot held-out balanced accuracy and the joint permutation results by exact taxid."""

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import within_taxon_style as style
from output import figure_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from within_taxon.paths import report_directory


def read(name):
    with (report_directory() / name).open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main():
    style.GROUPS = tuple(("exact_taxid", code, label)
                         for code, label in zip("FGS", ("Family", "Genus", "Species"), strict=True))
    rows = read("per_taxon_results.tsv")
    null = read("global_null.tsv")
    tests = {row["representation"]: row for row in read("global_test.tsv")}
    assert len(rows) == 9
    for row in rows:
        for rep in ("evo2", "tnf"):
            key = f"{rep}_null_mean_ba_minus_chance"
            if key not in row:
                row[key] = row.pop(f"{rep}_null_accuracy")
        for key in row:
            if key == "chance" or key.startswith(("evo2_", "tnf_")):
                row[key] = float(row[key])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "exact-taxid"})
    fig = plt.figure(figsize=(12.4, 7.4), facecolor="white")
    grid = fig.add_gridspec(2, 2, left=.197, right=.97, top=.905, bottom=.185,
                           width_ratios=(1.10, 1), hspace=.40, wspace=.30)
    ax_a = fig.add_subplot(grid[:, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 1], sharex=ax_b)

    style.panel_a(ax_a, rows, "accuracy")
    ax_a.set_title("", loc="left")
    ax_a.get_legend().remove()
    effects = [row[f"{rep}_accuracy"] - row["chance"] for row in rows for rep in ("evo2", "tnf")]
    ax_a.set_xlim(min(-.20, *effects), max(.43, max(effects) + .04))
    ax_a.set_xlabel("Balanced accuracy − 1/K", fontsize=14, labelpad=9)
    ax_a.tick_params(axis="x", labelsize=12)
    ax_a.tick_params(axis="y", labelsize=13, pad=7)
    for heading in ax_a.texts:
        heading.set_fontsize(13)
    for points in ax_a.collections:
        points.set_sizes(points.get_sizes() * 1.25)
    point_symbols = [
        Line2D([], [], marker="o", ls="", markersize=7.5, color=color, label=label)
        for label, color in (
            ("Evo2", style.COLORS["evo2"]), ("Evo2 null mean", "#737D87"),
            ("TNF", style.COLORS["tnf"]), ("TNF null mean", "#AEB7C0"),
        )
    ]
    ax_a.legend(handles=point_symbols, loc="upper center", bbox_to_anchor=(.50, -.13),
                ncol=2, frameon=False, fontsize=11.5, columnspacing=1.2, handletextpad=.4)

    for axis, rep in ((ax_b, "evo2"), (ax_c, "tnf")):
        test = tests[rep]
        values = np.array([float(row["mean_ba_improvement"]) for row in null
                           if row["representation"] == rep])
        assert len(values) == int(test["n_permutations"]) == 5_000
        style.plot_null(axis, values, float(test["observed"]), float(test["null_q95"]),
                        style.COLORS[rep], "", float(test["one_sided_p"]),
                        int(test["positive"]), float(test["above_chance_p"]))
        axis.get_legend().remove()
        for annotation in list(axis.texts):
            annotation.remove()
        axis.text(.04, .94, f"$P$ = {float(test['one_sided_p']):.2g}",
                  transform=axis.transAxes, ha="left", va="top", fontsize=13,
                  color=style.COLORS[rep])
        axis.set_ylabel("Permutations", fontsize=13, labelpad=7)
        axis.tick_params(labelsize=12)
        axis.set_xlim(-.13, .21)
        axis.set_xticks((-.1, 0, .1, .2))
    ax_b.tick_params(axis="x", labelbottom=False)
    ax_c.set_xlabel("Mean (balanced accuracy − 1/K)", fontsize=14, labelpad=9)
    ax_c.legend(handles=(
        Line2D([], [], color="#374657", lw=2.2, label="Observed"),
        Line2D([], [], color="#626A73", lw=1.4, ls="--", label="Null 95th percentile"),
    ), loc="upper center", bbox_to_anchor=(.5, -.32),
        ncol=2, frameon=False, fontsize=11.5, columnspacing=1.2, handletextpad=.5)

    for axis, title in (
        (ax_a, "A   Balanced accuracy by taxon"),
        (ax_b, "B   Evo2: joint BioProject-label null"),
        (ax_c, "C   TNF: joint BioProject-label null"),
    ):
        bounds = axis.get_position()
        fig.text(bounds.x0, bounds.y1 + .018, title, fontsize=15,
                 fontweight="bold", va="baseline", color="#18303A")

    metadata = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}
    destination = figure_directory()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(destination / f"within_taxon_accuracy_ABC.{ext}", dpi=300, metadata=metadata.get(ext))
    plt.close(fig)


if __name__ == "__main__":
    main()
