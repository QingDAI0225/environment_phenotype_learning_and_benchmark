#!/usr/bin/env python3
"""Plot PacBio saturation under same-depth ONT training and testing."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent

DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)
STYLES = (("xgb_family", "Family XGBoost", "#b77900"),
          ("enet_species", "Species elastic net", "#c32f27"),
          ("taxonomy_abmil_genus", "Genus ABMIL", "#913f65"),
          ("evo2_abmil", "Evo2 ABMIL", "#175aa1"),
          ("gmm_anchor", "Evo2 anchor allocation", "#21865d"))


def plot_panels(summary: list[dict], out: Path = OUT) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), sharey=True)
    for letter, panel, ax in zip(("A", "B"), ("canonical", "challenging"), axes, strict=True):
        for method, label, color in STYLES:
            rows = sorted((r for r in summary if r["panel"] == panel and r["method"] == method),
                          key=lambda r: int(r["depth"]))
            if [int(r["depth"]) for r in rows] != list(DEPTHS):
                raise RuntimeError(f"Incomplete {method} {panel} curve")
            ax.plot(DEPTHS, [float(r["macro_f1_observed_mean"]) for r in rows],
                    linestyle="-", marker="o", markersize=4.2, linewidth=1.8,
                    color=color, label=label)
        n = next(int(r["n_samples"]) for r in summary if r["panel"] == panel)
        ax.set(xscale="log", xlim=(4.5, 2400), ylim=(0, 1.03),
               xlabel="PacBio reads per BioSample", title=f"{panel.capitalize()} (n={n})")
        ax.set_xticks(DEPTHS, [str(x) for x in DEPTHS], rotation=45, ha="right", fontsize=7)
        ax.grid(alpha=.17)
        ax.text(-.08, 1.04, letter, transform=ax.transAxes, fontsize=15, fontweight="bold")
    axes[0].set_ylabel("Macro F1 (classes present in panel)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.015),
               ncol=5, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, .13, 1, 1))
    for suffix in ("pdf", "png"):
        path = out / f"pacbio_train_depth_matched_saturation_AB.{suffix}"
        kwargs = {"dpi": 220} if suffix == "png" else {"metadata": {"CreationDate": None}}
        fig.savefig(path, bbox_inches="tight", **kwargs)
        print(path)
    plt.close(fig)


def main() -> None:
    import csv
    with (OUT / "summary.tsv").open(newline="") as handle:
        summary = list(csv.DictReader(handle, delimiter="\t"))
    plot_panels(summary, OUT)


if __name__ == "__main__":
    main()
