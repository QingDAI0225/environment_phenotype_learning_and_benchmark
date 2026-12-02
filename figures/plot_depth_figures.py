#!/usr/bin/env python3
"""Plot ONT and PacBio read-depth results."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from output import figure_directory

ROOT = Path(__file__).resolve().parents[1]
ONT = ROOT / "results" / "ont_depth"
sys.path.insert(0, str(ROOT))
from evaluation.test_time_saturation.aggregate import DEPTHS, SPECS, read
PACBIO = ROOT / "pacbio_validation" / "external_test" / "results"
PACBIO_SUMMARIES = tuple(PACBIO / name / "summary.tsv" for name in ("matched_depth", "test_time"))
FORMATS = ("png", "pdf", "svg")
ONT_STEM = "ont_depth_saturation_AB"
PACBIO_STEM = "pacbio_depth_saturation_ABCD"
ONT_LABELS = {
    "Taxonomy family XGBoost": "Family XGBoost",
    "Taxonomy species elastic net": "Species elastic net",
    "Taxonomy genus ABMIL": "Genus ABMIL",
}
PACBIO_METHODS = (
    ("xgb_family", "Family XGBoost", "#b77900", "o"),
    ("enet_species", "Species elastic net", "#c32f27", "s"),
    ("taxonomy_abmil_genus", "Genus ABMIL", "#913f65", "D"),
    ("evo2_abmil", "Evo2 ABMIL", "#175aa1", "o"),
    ("gmm_soft_assignment", "Evo2 GMM soft assignment", "#21865d", "^"),
)


def depth_rows(rows, method, panel=None):
    selected = sorted(
        (row for row in rows if row["method"] == method and (panel is None or row["panel"] == panel)),
        key=lambda row: int(row["depth"]),
    )
    if tuple(int(row["depth"]) for row in selected) != DEPTHS:
        raise ValueError(f"Incomplete depth series for {method} ({panel})")
    return selected


def plot_series(ax, values, label, color, marker, **style):
    ax.plot(DEPTHS, values, label=label, color=color, marker=marker,
            linewidth=1.9, markersize=5.5, markeredgecolor="white",
            markeredgewidth=.35, **style)


def style_axis(ax, x_min, y_max, y_ticks, grid_color, grid_width):
    ax.set_xscale("log")
    ax.set_xlim(x_min, 2400)
    ax.set_ylim(0, y_max)
    ax.set_xticks(DEPTHS, [f"{depth:,}" for depth in DEPTHS], rotation=40, ha="right")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(y_ticks)
    ax.grid(axis="y", color=grid_color, linewidth=grid_width)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, stem):
    destination = figure_directory()
    metadata = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}
    for extension in FORMATS:
        fig.savefig(destination / f"{stem}.{extension}", dpi=300, metadata=metadata.get(extension))
    plt.close(fig)


def draw_ont():
    protocols = (
        ("A   Matched training and test depth", "depth_matched.tsv"),
        ("B   Reduced test depth (fixed models)", "reduced_test_depth.tsv"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=True, facecolor="white")
    for i, (ax, (title, table)) in enumerate(zip(axes, protocols, strict=True)):
        rows = read(ONT / table)
        for method, _, color, linestyle, marker, _ in SPECS:
            selected = depth_rows(rows, method)
            f1 = np.array([float(row["mean_macro_f1"]) for row in selected])
            plot_series(ax, f1, ONT_LABELS.get(method, method), color, marker,
                        linestyle=linestyle, zorder=3)
            if i == 0:
                sd = np.array([float(row["sd_across_model_means"]) for row in selected[:-1]])
                ax.fill_between(DEPTHS[:-1], np.maximum(0, f1[:-1] - sd),
                                np.minimum(1, f1[:-1] + sd), color=color,
                                alpha=.09, linewidth=0, zorder=2)
                ax.scatter(DEPTHS[-1], f1[-1], color=color, marker=marker, s=38,
                           edgecolor="white", linewidth=.6, zorder=4)
        ax.set_title(title, fontsize=15, loc="left", fontweight="bold", pad=12)
        style_axis(ax, 4.2, 1.025, np.arange(0, 1.01, .2), "#E2E7EB", .8)

    axes[0].set_ylabel("Macro-F1", fontsize=14)
    fig.subplots_adjust(left=.078, right=.979, bottom=.31, top=.91, wspace=.10)
    fig.text(.529, .16, "4-kb fragments per BioSample", ha="center", fontsize=14)
    handles, _ = axes[0].get_legend_handles_labels()
    order = (0, 1, 2, 7, 3, 4, 5, 6)
    fig.legend(handles=[handles[i] for i in order], loc="lower center",
               bbox_to_anchor=(.529, .025), fontsize=11.5, ncol=4, frameon=False,
               columnspacing=1.6, handlelength=2.4)
    save(fig, ONT_STEM)


def draw_pacbio(summaries=PACBIO_SUMMARIES):
    protocols = (
        ("Depth-matched testing with the {dataset} dataset", "matched_depth", "evo2_abmil"),
        ("Reduced test depth with the {dataset} dataset", "test_time", "evo2_abmil_3seed"),
    )
    panels = (("typical", 48), ("challenging", 85))
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.1), sharex=True, sharey=True, facecolor="white")
    fig.subplots_adjust(left=.082, right=.979, bottom=.213, top=.91, hspace=.28, wspace=.115)
    for (template, directory, evo2_key), table, row_axes, letters in zip(protocols, summaries, axes, ("AB", "CD"), strict=True):
        rows = read(table)
        for (panel, n_samples), ax, letter in zip(panels, row_axes, letters, strict=True):
            for method, label, color, marker in PACBIO_METHODS:
                key = evo2_key if method == "evo2_abmil" else method
                selected = depth_rows(rows, key, panel)
                if {int(row["n_samples"]) for row in selected} != {n_samples}:
                    raise ValueError(f"Wrong sample count for {directory}/{panel}/{key}")
                values = [float(row["macro_f1_observed_mean"]) for row in selected]
                plot_series(ax, values, label, color, marker)
            style_axis(ax, 4.3, 1.02, (0, .2, .4, .6, .8, 1), "#dddddd", .7)
            bounds = ax.get_position()
            title_y = bounds.y1 + .025
            fig.text(bounds.x0, title_y, letter, fontsize=13, fontweight="bold", va="baseline")
            fig.text(bounds.x0 + .024, title_y, template.format(dataset=panel),
                     fontsize=13, fontweight="bold", va="baseline")

    fig.text(.027, .5615, "Macro-F1", rotation=90, ha="center", va="center", fontsize=14)
    fig.text(.5305, .098, "4-kb fragments per BioSample", ha="center", fontsize=14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5305, .028),
               ncol=len(PACBIO_METHODS), fontsize=11.5, frameon=False,
               columnspacing=1.6, handlelength=2.4)
    save(fig, PACBIO_STEM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pacbio-summaries", type=Path, nargs=2, metavar=("MATCHED_TSV", "TEST_TIME_TSV"),
                        default=PACBIO_SUMMARIES)
    args = parser.parse_args()
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "benchmark-depth-figures"}):
        draw_ont()
        draw_pacbio(args.pacbio_summaries)


if __name__ == "__main__":
    main()
