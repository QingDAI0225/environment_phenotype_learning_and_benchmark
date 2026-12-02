"""Within-taxon balanced-accuracy manuscript figure helpers."""
import numpy as np
from matplotlib.lines import Line2D
COLORS={"evo2":"#215C9A","tnf":"#D17832"}
MARKERS={("exact_taxid",rank):"o" for rank in ("F","G","S")}
GROUPS=(("exact_taxid","F","Exact family taxid"),("exact_taxid","G","Exact genus taxid"),("exact_taxid","S","Exact species taxid"))

def ordered(records, measure):
    rows, headings = [], []
    y = 0.0
    for group_index, (mode, rank, title) in enumerate(GROUPS):
        members = [r for r in records if (r["conditioning"], r["rank"]) == (mode, rank)]
        members.sort(key=lambda r: (r[f"evo2_{measure}"] - r["chance"], r["taxon_name"]),
                     reverse=True)
        y += 1.0 if group_index == 2 else (0.35 if group_index else 0.0)
        headings.append((title, y - 0.55, group_index))
        for row in members:
            rows.append((y, row))
            y += 1
    return rows, headings

def panel_a(ax, records, measure):
    rows, headings = ordered(records, measure)
    for y, row in rows:
        x_evo2 = row[f"evo2_{measure}"] - row["chance"]
        x_tnf = row[f"tnf_{measure}"] - row["chance"]
        marker = MARKERS[(row["conditioning"], row["rank"])]
        if measure == "accuracy":
            for model, x, shift, face in (("evo2", x_evo2, -.13, "#737D87"),
                                          ("tnf", x_tnf, .13, "#AEB7C0")):
                y_model = y + shift
                null_x = row[f"{model}_null_mean_ba_minus_chance"]
                ax.plot((null_x, x), (y_model, y_model), color="#B8C0C8",
                        lw=1.1, zorder=1)
                ax.scatter(null_x, y_model, marker=marker, s=42, facecolor=face,
                           edgecolor="white", linewidth=.6, zorder=3)
                ax.scatter(x, y_model, marker=marker, s=52, facecolor=COLORS[model],
                           edgecolor="white", linewidth=.6, zorder=4)
        else:
            ax.plot((x_evo2, x_tnf), (y, y), color="#B8C0C8", lw=1.1, zorder=1)
            for model, x in (("evo2", x_evo2), ("tnf", x_tnf)):
                ax.scatter(x, y, marker=marker, s=52, facecolor=COLORS[model],
                           edgecolor="white", linewidth=.6, zorder=3)
    for title, y, index in headings:
        ax.text(-.195, y, title, fontsize=9.5, fontweight="bold",
                color="#34475C" if index < 2 else "#744B36", va="center")
    ax.axvline(0, color="#626C76", lw=1, ls=(0, (3, 3)))
    ax.set_yticks([y for y, _ in rows], [r["taxon_name"] for _, r in rows], fontsize=8.1)
    ax.set_ylim(-1.15, rows[-1][0] + .7)
    ax.invert_yaxis()
    ax.set_xlim(-.20, .43)
    ax.set_xticks(np.arange(-.2, .41, .1))
    ax.grid(axis="x", color="#E8EBEF", linewidth=.7)
    ax.set_axisbelow(True)
    label = "Accuracy" if measure == "accuracy" else "Macro F1"
    ax.set_xlabel(f"Mean {label} improvement over 1/K", fontsize=10)
    ax.set_title(f"A   Held-out BioProject {label} by taxon group", loc="left",
                 fontsize=12, fontweight="bold", pad=15)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    handles = [Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=COLORS[m], markeredgecolor="white", label=name)
               for m, name in (("evo2", "Evo2 embedding"), ("tnf", "TNF"))]
    if measure == "accuracy":
        handles.extend(Line2D([], [], marker="o", linestyle="None", markersize=6,
                              markerfacecolor=face, markeredgecolor="white", label=label)
                       for face, label in (("#737D87", "Evo2 permutation null"),
                                           ("#AEB7C0", "TNF permutation null")))
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=.96,
              facecolor="white", edgecolor="#D8DDE2", fontsize=8)
    return [r for _, r in rows]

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
              f"One-sided p = {p:.3g}    Above-chance p = {direction_p:.3g} ({positive}/9)",
              transform=axis.transAxes, ha="left", va="top", fontsize=8.2,
              color="#4F5963", clip_on=False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#EDF0F2", linewidth=.7)
    axis.set_axisbelow(True)
