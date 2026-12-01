#!/usr/bin/env python3
"""Publication-ready three-panel figure for the ONT core length ablation."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from output import figure_directory

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("READ_LENGTH_WORK", str(ROOT / "read_length_ablation/results")))
EVALUATION = WORK / "evaluation"
LENGTHS = (250, 1000, 2000, 4000)
LABELS = ("250 bp", "1 kb", "2 kb", "4 kb")
EVO2 = "#087E8B"
TNF = "#925B94"
INK = "#18303A"
MUTED = "#52636B"
PALE = "#E8EFF1"


def tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_data():
    manifest = json.loads((EVALUATION / "COMPLETE.json").read_text())
    if (manifest["n_samples"] != 150 or manifest["n_benchmark_projects"] != 30
            or manifest["n_outer_folds"] != 6 or manifest["bootstrap_replicates"] != 2000
            or manifest["bootstrap_unit"] != "benchmark_project_id"):
        raise RuntimeError("Evaluation protocol differs from the main figure")
    summary = {(row["method"], int(row["length_bp"])): row
               for row in tsv(EVALUATION / "macro_f1_summary.tsv")}
    interactions = {int(row["short_length_bp"]): row
                    for row in tsv(EVALUATION / "interaction_effects.tsv")}
    if set(summary) != {(method, length) for method in ("evo2", "tnf") for length in LENGTHS}:
        raise RuntimeError("Expected two methods and four fragment lengths")
    if set(interactions) != {250, 1000, 2000}:
        raise RuntimeError("Expected all three interaction contrasts")
    for (method, length), row in summary.items():
        if int(row["bases_per_sample"]) != 8_000_000 or int(row["n_segments_per_sample"]) != 8_000_000 // length:
            raise RuntimeError(f"Invalid base budget: {method}/{length}")
    return summary, interactions


def panel_a(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.055, 0.465), 0.27, 0.16,
                                boxstyle="round,pad=0.008,rounding_size=0.014",
                                facecolor=INK, edgecolor="none"))
    ax.text(0.19, 0.545, "4-kb parent", color="white", fontsize=12,
            fontweight="bold", ha="center", va="center")
    ax.annotate("", xy=(0.405, 0.545), xytext=(0.345, 0.545),
                arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.3})

    row_y = [0.745, 0.545, 0.345, 0.145]
    child_counts = [16, 4, 2, 1]
    for length_label, child_count, y in zip(LABELS, child_counts, row_y, strict=True):
        ax.text(0.43, y + 0.048, length_label, ha="left", va="center",
                fontsize=11, color=INK)
        left, width, height = 0.515, 0.32, 0.095
        gap = 0.003 if child_count > 4 else 0.006
        segment_width = (width - (child_count - 1) * gap) / child_count
        for index in range(child_count):
            ax.add_patch(Rectangle((left + index * (segment_width + gap), y),
                                   segment_width, height,
                                   facecolor="#4B8890" if child_count > 1 else INK,
                                   edgecolor="none"))
        ax.text(0.86, y + 0.048, f"× {child_count}", ha="left", va="center",
                fontsize=11, color=MUTED)


def panel_b(ax, summary):
    for method, label, color, offset, marker in [
        ("evo2", "Evo2", EVO2, -0.055, "o"),
        ("tnf", "TNF", TNF, 0.055, "s"),
    ]:
        rows = [summary[(method, length)] for length in LENGTHS]
        x = np.arange(4, dtype=float) + offset
        y = np.array([float(row["macro_f1"]) for row in rows])
        ax.plot(x, y, color=color, marker=marker, markersize=8,
                linewidth=2.3, markeredgecolor="white", markeredgewidth=1,
                label=label, zorder=3)
    ax.set_xlim(-0.35, 3.35)
    ax.set_xticks(range(4), LABELS)
    ax.set_ylim(0.71, 0.81)
    ax.set_yticks(np.arange(0.72, 0.801, 0.02))
    ax.set_ylabel("Macro-F1", fontsize=12)
    ax.set_xlabel("Segment length", fontsize=12)
    ax.grid(axis="y", color=PALE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#B8C5C9")
    ax.tick_params(colors=MUTED, labelsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.99), ncol=2,
              frameon=False, handlelength=1.8, columnspacing=1.8, fontsize=11)


def panel_c(ax, interactions):
    ax.axvline(0, color="#68777C", linestyle=(0, (3, 3)), linewidth=1.1, zorder=1)
    for y, length in zip((2, 1, 0), (250, 1000, 2000), strict=True):
        row = interactions[length]
        point = float(row["interaction_macro_f1"])
        low, high = float(row["ci95_low"]), float(row["ci95_high"])
        ax.errorbar(point, y, xerr=np.array([[point - low], [high - point]]),
                    fmt="o", color=EVO2, markersize=7, markeredgecolor="white",
                    markeredgewidth=0.8, ecolor=EVO2, elinewidth=1.55,
                    capsize=3, capthick=1.25, zorder=3)
    ax.set_yticks((2, 1, 0), ("250 bp vs 4 kb", "1 kb vs 4 kb", "2 kb vs 4 kb"))
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlim(-0.04, 0.17)
    ax.set_xticks((-0.04, 0, 0.04, 0.08, 0.12, 0.16))
    ax.set_xlabel("Evo2 drop − TNF drop (macro-F1)", fontsize=12)
    ax.grid(axis="x", color=PALE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#B8C5C9")
    ax.tick_params(axis="y", length=0, pad=6, colors=INK, labelsize=11)
    ax.tick_params(axis="x", colors=MUTED, labelsize=11)


def main():
    summary, interactions = load_data()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.linewidth": 0.8,
                         "svg.hashsalt": "read-length"})
    fig = plt.figure(figsize=(11.7, 6.6), facecolor="white")
    panel_a(fig.add_axes((0.053, 0.68, 0.897, 0.22)))
    ax_b = fig.add_axes((0.10, 0.19, 0.43, 0.36))
    ax_c = fig.add_axes((0.66, 0.19, 0.29, 0.36))
    panel_b(ax_b, summary)
    panel_c(ax_c, interactions)
    for ax in (ax_b, ax_c):
        ax.xaxis.set_label_coords(0.5, -0.19)
        ax.xaxis.label.set_verticalalignment("baseline")
    headings = (
        ("A", "Splitting a 4-kb parent sequence into segments", 0.10, 0.93),
        ("B", "Macro-F1 by segment length", 0.10, 0.597),
        ("C", "Evo2 vs. TNF drop relative to 4 kb", 0.66, 0.597),
    )
    for letter, title, left, baseline in headings:
        for text, x in ((letter, left - 0.047), (title, left)):
            fig.text(x, baseline, text, fontsize=14, fontweight="bold",
                     va="baseline", color=INK)
    output = figure_directory() / "ont_core_read_length_main_ABC"
    metadata = {".pdf": {"CreationDate": None}, ".svg": {"Date": None}}
    for suffix in (".pdf", ".svg", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=300, facecolor="white", metadata=metadata.get(suffix))
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
