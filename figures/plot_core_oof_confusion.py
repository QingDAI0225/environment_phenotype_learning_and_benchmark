#!/usr/bin/env python3
"""Plot the pooled ONT core confusion matrices from the published TSV."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.summarize_core_oof_confusion import CLASSES, tsv

OUTPUTS = ROOT / "results"
STEM = "core_oof_confusion_matrices_current"
TABLE = OUTPUTS / "tables" / f"{STEM}.tsv"
LABELS = {"Evo2 anchor allocation": "Evo2 GMM soft assignment"}


def plot(table, prefix):
    methods = {}
    for row in tsv(table):
        cells = methods.setdefault(row["method"], {})
        cell = (row["true_environment"], row["predicted_environment"])
        if cell in cells:
            raise ValueError(f"Duplicate confusion count for {row['method']}: {cell}")
        cells[cell] = row

    n_cols = 4
    n_rows = (len(methods) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4.05 * n_rows),
                             squeeze=False, layout="constrained")
    short_labels = [name[0] for name in CLASSES]
    for ax, (method, cells) in zip(axes.flat, methods.items()):
        matrix = np.array([[float(cells[truth, predicted]["equivalent_biosamples"])
                            for predicted in CLASSES] for truth in CLASSES])
        totals = matrix.sum(axis=1, keepdims=True)
        if not np.allclose(totals, 30):
            raise ValueError(f"Expected 30 held-out BioSamples per environment for {method}")
        counts = matrix / totals
        ax.imshow(counts, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        row = next(iter(cells.values()))
        matrix_f1 = float(row["f1_from_matrix"])
        mean_f1 = float(row["main_table_f1"])
        score = (f"mean F1 {mean_f1:.4f} · matrix F1 {matrix_f1:.4f}"
                 if method == "Evo2 K-means + LDA" else f"macro F1 = {matrix_f1:.4f}")
        ax.set_title(f"{LABELS.get(method, method)}\n{score}", fontsize=11, pad=8)
        ax.set_xticks(range(len(CLASSES)), short_labels, fontsize=9)
        ax.set_yticks(range(len(CLASSES)), short_labels, fontsize=9)
        ax.set_xlabel("Predicted environment", fontsize=9)
        ax.set_ylabel("True environment", fontsize=9)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, f"{count:.2f}".rstrip("0").rstrip("."), ha="center", va="center",
                    fontsize=10, color="white" if counts[i, j] >= 17 / 30 else "#243449")
        boundaries = np.arange(-0.5, len(CLASSES), 1)
        ax.set_xticks(boundaries, minor=True)
        ax.set_yticks(boundaries, minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="both", length=0)
    for ax in axes.flat[len(methods):]:
        ax.set_axis_off()

    fig.suptitle("ONT core held-out confusion matrices (2,000 reads per BioSample)", fontsize=14)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(prefix.with_suffix(suffix), dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TABLE)
    parser.add_argument("--output-prefix", type=Path, required=True,
                        help="Destination path without an extension")
    args = parser.parse_args()
    plot(args.input, args.output_prefix)


if __name__ == "__main__":
    main()
