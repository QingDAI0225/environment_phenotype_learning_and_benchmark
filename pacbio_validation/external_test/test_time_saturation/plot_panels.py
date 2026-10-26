#!/usr/bin/env python3
"""Draw one A/B PacBio saturation figure: Canonical and Challenging."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parent
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500)
METHODS = (
    "xgb_family", "enet_species", "taxonomy_abmil_species", "taxonomy_abmil_genus",
    "evo2_abmil_3seed", "evo2_abmil_10seed", "gmm_anchor", "kmeans_xgb", "kmeans_lda",
)
COLORS = ("#b77900", "#c32f27", "#913f65", "#b25891", "#175aa1", "#4f86bd", "#21865d", "#696969", "#8f8f8f")
DISPLAY = (
    "Family XGBoost", "Species elastic net", "Species ABMIL", "Genus ABMIL",
    "Evo2 ABMIL (3 seeds)", "Evo2 ABMIL (10 seeds)", "Evo2 anchor allocation",
    "K-means XGBoost", "K-means LDA",
)
PLOT_STYLES = tuple(
    (method, color, label)
    for method, color, label in zip(METHODS, COLORS, DISPLAY, strict=True)
    if method not in {"kmeans_xgb", "kmeans_lda", "taxonomy_abmil_species"}
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def plot_panels(summary_rows: list[dict], out: Path = OUT) -> list[Path]:
    groups = read_tsv(out.resolve().parent / "evaluation_groups.tsv")
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), sharey=True)
    for letter, group, ax in zip(("A", "B"), ("canonical", "challenging"), axes, strict=True):
        n_classes = len({row["environment"] for row in groups if row["evaluation_panel"] == group})
        if n_classes == 0:
            raise RuntimeError(f"No evaluation classes found for {group}")
        sample_counts = set()
        for method, color, label in PLOT_STYLES:
            values = [row for row in summary_rows if row["method"] == method and row["panel"] == group]
            values.sort(key=lambda row: int(row["depth"]))
            if [int(row["depth"]) for row in values] != [*DEPTHS, 2000]:
                raise RuntimeError(f"Missing or duplicate saturation depths for {group}/{method}")
            sample_counts.update(int(row["n_samples"]) for row in values)
            ax.plot(
                [int(row["depth"]) for row in values],
                [float(row["macro_f1_observed_mean"]) for row in values],
                marker="o", markersize=3.5, linewidth=1.7, color=color, label=label,
            )
        if len(sample_counts) != 1:
            raise RuntimeError(f"Inconsistent sample counts for {group}: {sample_counts}")
        ax.set(xscale="log", xlim=(4.5, 2400), ylim=(0, 1.03),
               xlabel="Test fragments per BioSample",
               title=f"{group.capitalize()} (n={sample_counts.pop()}; {n_classes} classes)")
        ax.set_xticks((*DEPTHS, 2000), [str(depth) for depth in (*DEPTHS, 2000)],
                      rotation=45, ha="right", fontsize=7)
        ax.grid(alpha=.18)
        ax.text(-.09, 1.06, letter, transform=ax.transAxes, fontsize=16,
                fontweight="bold", ha="left", va="bottom")
    axes[0].set_ylabel("Macro F1 (classes present in panel)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .015), ncol=3,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .15, 1, .98))
    stem = out / "pacbio_test_time_saturation_AB"
    pdf = stem.with_suffix(".pdf")
    png = stem.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [pdf, png]


def main() -> None:
    outputs = plot_panels(read_tsv(OUT / "summary.tsv"))
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
