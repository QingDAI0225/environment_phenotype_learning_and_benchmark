#!/usr/bin/env python3
"""Plot grouped within-taxon accuracy and macro-F1 with joint project nulls."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from within_taxon_plot_common import (ANALYSIS, COLORS, METADATA, NULL, OBSERVED,
                                       TAXONOMY, TEST, TNF_ROOT, MARKERS, load_tnf_null,
                                       plot_null, read, sha)

PROJECT = Path(__file__).resolve().parents[3]
OUT = PROJECT / "manuscript/figures"
COMMON_SCRIPT = Path(__file__).with_name("within_taxon_plot_common.py")
F1_ROOT = ANALYSIS / "c_grid_decade_11pt_v1/joint_project_permutation/macro_f1_joint_null_5000"
BA_TABLE = PROJECT / "manuscript/tables/within_taxon_null_per_taxon_current.tsv"
BA_AUDIT = PROJECT / "manuscript/tables/within_taxon_null_performance_current.json"
GROUPS = (("family_ancestor", "F", "Family ancestor"),
          ("genus_ancestor", "G", "Genus ancestor"),
          ("exact_taxid", "G", "Exact genus taxid"),
          ("exact_taxid", "S", "Exact species taxid"))


def data():
    metadata = {}
    for row in read(METADATA):
        key = row["cohort"], row["taxid"]
        if key in metadata:
            for field in ("taxon_name", "mode", "n_environments", "chance_balanced_accuracy"):
                if row[field] != metadata[key][field]:
                    raise ValueError(f"Metadata changed: {key}/{field}")
        else:
            metadata[key] = row
    folds = defaultdict(dict)
    for row in read(OBSERVED):
        key = row["cohort"], row["taxid"], row["representation"]
        fold = int(row["outer_split"])
        if fold in folds[key]:
            raise ValueError(f"Duplicate outer fold: {key}/{fold}")
        folds[key][fold] = row
    if len(metadata) != 29 or len(folds) != 58:
        raise ValueError("Expected 29 paired taxon groups")
    selected = {int(taxid) for _, taxid in metadata}
    ranks = {}
    with TAXONOMY.open() as handle:
        for line in handle:
            fields = [field.strip() for field in line.split("|")]
            taxid = int(fields[0])
            if taxid in selected:
                ranks[taxid] = fields[2]
    if set(ranks) != selected:
        raise ValueError("Taxonomic rank missing")
    records = []
    for key, meta in metadata.items():
        chance = float(meta["chance_balanced_accuracy"])
        record = {"cohort": key[0], "taxid": key[1], "taxon_name": meta["taxon_name"],
                  "conditioning": meta["mode"], "rank": ranks[int(key[1])],
                  "n_environments": int(meta["n_environments"]), "chance": chance}
        if (record["conditioning"], record["rank"]) not in {(a, b) for a, b, _ in GROUPS}:
            raise ValueError(f"Unexpected conditioning: {key}")
        for model in ("evo2", "tnf"):
            rows = folds[(*key, model)]
            if set(rows) != set(range(1, int(meta["n_outer_splits"]) + 1)):
                raise ValueError(f"Missing folds: {key}/{model}")
            for measure, field in (("accuracy", "new_balanced_accuracy"),
                                   ("macro_f1", "new_macro_f1")):
                record[f"{model}_{measure}"] = float(np.mean([float(row[field]) for row in rows.values()]))
        records.append(record)
    counts = [sum((r["conditioning"], r["rank"]) == (mode, rank) for r in records)
              for mode, rank, _ in GROUPS]
    if counts != [2, 24, 2, 1]:
        raise ValueError(f"Unexpected group counts: {counts}")
    return records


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
                null_x = row[f"{model}_null_accuracy"]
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


def load_f1_null(records):
    audit_path = F1_ROOT / "FINAL_AUDIT.json"
    if not audit_path.is_file():
        return None
    audit = json.loads(audit_path.read_text())
    null_path, test_path = F1_ROOT / "global_null.tsv", F1_ROOT / "global_test.tsv"
    if (not audit["complete"] or audit["n_permutations"] != 5000 or
            sha(null_path) != audit["outputs"][null_path.name] or
            sha(test_path) != audit["outputs"][test_path.name]):
        raise ValueError("Macro-F1 null failed artifact audit")
    null_rows = read(null_path)
    if len(null_rows) != 5000 or [int(r["permutation"]) for r in null_rows] != list(range(1, 5001)):
        raise ValueError("Incomplete macro-F1 null")
    tests = {r["representation"]: r for r in read(test_path)}
    result = {}
    for method in ("evo2", "tnf"):
        observed = float(np.mean([r[f"{method}_macro_f1"] - r["chance"] for r in records]))
        values = np.asarray([float(r[f"{method}_mean_f1_improvement"]) for r in null_rows])
        test = tests[method]
        count = int(np.count_nonzero(values >= observed))
        p = (1 + count) / 5001
        if (abs(observed - float(test["observed"])) > 1e-12 or
                count != int(test["n_null_ge_observed"]) or
                abs(p - float(test["one_sided_p"])) > 1e-12 or
                abs(float(np.quantile(values, .95)) - float(test["null_q95"])) > 1e-12):
            raise ValueError(f"Macro-F1 null/observed mismatch: {method}")
        result[method] = {"values": values, "observed": observed, "p": p,
                          "q95": float(test["null_q95"])}
    per_taxon = defaultdict(lambda: {"evo2": [], "tnf": []})
    expected = {(r["cohort"], r["taxid"]) for r in records}
    for number in range(1, 5001):
        unit = F1_ROOT / "units" / f"perm_{number:04d}"
        marker = unit / "COMPLETE.json"
        if sha(marker) != audit["unit_complete_sha256"][str(number)]:
            raise ValueError(f"Macro-F1 null marker changed: {number}")
        done = json.loads(marker.read_text())
        score_path = unit / "taxon_scores.tsv"
        if sha(score_path) != done["outputs"]["taxon_scores.tsv"]:
            raise ValueError(f"Macro-F1 null taxon scores changed: {number}")
        unit_rows = read(score_path)
        if len(unit_rows) != 58:
            raise ValueError(f"Incomplete macro-F1 taxon null: {number}")
        seen = set()
        by_method = defaultdict(list)
        for row in unit_rows:
            method = row["representation"]
            key = row["cohort"], row["taxid"]
            if method not in ("evo2", "tnf") or key not in expected or (method, *key) in seen:
                raise ValueError(f"Unexpected macro-F1 taxon null: {number}/{method}/{key}")
            seen.add((method, *key))
            improvement = float(row["macro_f1_improvement"])
            if abs(improvement - (float(row["macro_f1"]) - float(row["reference_1_over_k"]))) > 1e-12:
                raise ValueError(f"Macro-F1 improvement changed: {number}/{method}/{key}")
            per_taxon[key][method].append(improvement)
            by_method[method].append(improvement)
        for method in ("evo2", "tnf"):
            if len(by_method[method]) != 29 or abs(np.mean(by_method[method]) - result[method]["values"][number - 1]) > 1e-12:
                raise ValueError(f"Per-taxon null disagrees with global null: {number}/{method}")
    if set(per_taxon) != expected:
        raise ValueError("Macro-F1 null taxon set changed")
    result["per_taxon"] = {key: {method: float(np.mean(values)) for method, values in methods.items()}
                           for key, methods in per_taxon.items()}
    for method in ("evo2", "tnf"):
        if abs(np.mean([value[method] for value in result["per_taxon"].values()]) -
               float(tests[method]["null_mean"])) > 1e-12:
            raise ValueError(f"Per-taxon null means disagree with global null: {method}")
    result["input_sha256"] = {str(path): sha(path) for path in (audit_path, null_path, test_path)}
    return result


def load_accuracy_null(records):
    audit = json.loads(BA_AUDIT.read_text())
    if audit["n_methods"] != 2 or audit["n_permutations"] != 5000 or sha(BA_TABLE) != audit["outputs"][str(BA_TABLE)]:
        raise ValueError("Per-taxon BA null table failed audit")
    expected = {(r["cohort"], r["taxid"]): r for r in records}
    per_taxon = defaultdict(dict)
    for row in read(BA_TABLE):
        model = {"Evo2 embedding": "evo2", "TNF": "tnf"}[row["representation"]]
        key = row["cohort"], row["taxid"]
        if key not in expected or model in per_taxon[key]:
            raise ValueError(f"Unexpected per-taxon BA null: {model}/{key}")
        original = expected[key]
        if (abs(float(row["observed_ba"]) - original[f"{model}_accuracy"]) > 1e-12 or
                abs(float(row["observed_chance"]) - original["chance"]) > 1e-12):
            raise ValueError(f"Observed BA changed: {model}/{key}")
        per_taxon[key][model] = float(row["null_mean_delta_ba"])
    if set(per_taxon) != set(expected) or any(set(value) != {"evo2", "tnf"} for value in per_taxon.values()):
        raise ValueError("Incomplete paired per-taxon BA null")
    result = {"per_taxon": dict(per_taxon)}
    paths = [BA_AUDIT, BA_TABLE, NULL, TEST]
    for model in ("evo2", "tnf"):
        if model == "evo2":
            null_rows = read(NULL)
            test = {row["statistic"]: row for row in read(TEST)}["mean_ba_improvement"]
            values = np.asarray([float(row["mean_ba_improvement"]) for row in null_rows])
            observed = float(test["observed"])
            p = float(test["empirical_one_sided_p"])
            q95 = float(test["null_q95"])
        else:
            tnf_rows = load_tnf_null([{"tnf_above_chance": row["tnf_accuracy"] - row["chance"]}
                                      for row in records])
            values, observed, p, q95 = (tnf_rows[key] for key in ("values", "observed", "p", "q95"))
            paths.extend((TNF_ROOT / "FINAL_AUDIT.json", TNF_ROOT / "global_null.tsv",
                          TNF_ROOT / "global_test.tsv"))
        if (len(values) != 5000 or
                abs(observed - np.mean([row[f"{model}_accuracy"] - row["chance"] for row in records])) > 1e-12 or
                abs(p - (1 + np.count_nonzero(values >= observed)) / 5001) > 1e-12 or
                abs(np.mean([value[model] for value in per_taxon.values()]) - np.mean(values)) > 1e-12):
            raise ValueError(f"Per-taxon and global BA null disagree: {model}")
        result[model] = {"values": values, "observed": observed, "p": p, "q95": q95}
    result["input_sha256"] = {str(path): sha(path) for path in paths}
    return result


def plot_metric_null(ax, data, color, title, xlim):
    values, observed, q95, p = (data[k] for k in ("values", "observed", "q95", "p"))
    bins = np.linspace(min(values.min(), -.12), max(values.max(), .18), 42)
    ax.hist(values, bins=bins, color="#C3CDD7" if color == COLORS["evo2"] else "#E4CAB4",
            edgecolor="white", linewidth=.5)
    ax.axvline(observed, color=color, lw=2.35,
               label=f"Observed = {observed:.3f} (one-sided p = {p:.3g})")
    ax.axvline(q95, color="#626A73", lw=1.4, ls="--", label=f"Null 95th = {q95:.3f}")
    ax.axvline(0, color="#58616B", lw=.85, ls=":")
    ax.set_xlim(xlim)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_ylabel("Permutations", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EDF0F2", linewidth=.7)
    ax.set_axisbelow(True)


def save_figure(fig, prefix):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf", ".svg"):
        fig.savefig(prefix.with_suffix(ext), dpi=240, facecolor="white")
    plt.close(fig)
    print(prefix.with_suffix(".png"))


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def plot_pair(records, null, model, measure):
    name = "Evo2 embedding" if model == "evo2" else "TNF"
    color = COLORS[model]
    fig = plt.figure(figsize=(15.2, 9.7), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], left=.185, right=.985,
                           top=.90, bottom=.14, wspace=.20)
    ax_a, ax_b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ordered_rows, headings = ordered(records, measure)
    exported = []
    for y, row in ordered_rows:
        observed = row[f"{model}_{measure}"] - row["chance"]
        permutation = null["per_taxon"][row["cohort"], row["taxid"]][model]
        ax_a.plot((permutation, observed), (y, y), color="#B8C0C8", lw=1.1, zorder=1)
        marker = MARKERS[(row["conditioning"], row["rank"])]
        ax_a.scatter(permutation, y, marker=marker, s=48, facecolor="#858D96",
                     edgecolor="white", linewidth=.6, zorder=3)
        ax_a.scatter(observed, y, marker=marker, s=55, facecolor=color,
                     edgecolor="white", linewidth=.6, zorder=4)
        exported.append({k: row[k] for k in ("cohort", "taxid", "taxon_name", "conditioning",
                                               "rank", "n_environments", "chance")}
                        | {f"observed_{measure}": row[f"{model}_{measure}"],
                           "observed_improvement": observed,
                           "null_mean_improvement": permutation})
    for title, y, index in headings:
        ax_a.text(-.195, y, title, fontsize=9.5, fontweight="bold",
                  color="#34475C" if index < 2 else "#744B36", va="center")
    ax_a.axvline(0, color="#626C76", lw=1, ls=(0, (3, 3)))
    ax_a.set_yticks([y for y, _ in ordered_rows], [r["taxon_name"] for _, r in ordered_rows], fontsize=8.1)
    ax_a.set_ylim(-1.15, ordered_rows[-1][0] + .7)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-.20, .43)
    ax_a.set_xticks(np.arange(-.2, .41, .1))
    ax_a.grid(axis="x", color="#E8EBEF", linewidth=.7)
    ax_a.set_axisbelow(True)
    display = "macro F1" if measure == "macro_f1" else "accuracy"
    reference = "uniform-prediction reference" if measure == "macro_f1" else "chance"
    ax_a.set_xlabel(f"Mean {display} − 1/K ({reference})", fontsize=9.5)
    ax_a.set_title(f"A   Held-out BioProject {display} by taxon group", loc="left",
                   fontsize=11.2, fontweight="bold", pad=15)
    ax_a.spines[["top", "right", "left"]].set_visible(False)
    ax_a.tick_params(axis="y", length=0, pad=4)
    handles = [Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=face, markeredgecolor="white", label=label)
               for face, label in ((color, name), ("#858D96", "Permutation null mean"))]
    ax_a.legend(handles=handles, loc="lower right", frameon=True, framealpha=.96,
                facecolor="white", edgecolor="#D8DDE2", fontsize=8)

    values = null[model]
    xlim = (min(-.12, float(values["values"].min())) - .01,
            max(.18, float(values["values"].max()), values["observed"]) + .01)
    plot_metric_null(ax_b, values, color, f"B   {name} {display} null (5,000 permutations)", xlim)
    ax_b.set_xlabel(f"Mean {display} − 1/K across 29 taxa", fontsize=9.5)
    null_handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(null_handles, labels, loc="lower center", bbox_to_anchor=(.79, .055),
               frameon=False, fontsize=8.3, ncol=1)
    fig.suptitle(f"{name}: within-taxon {display}", x=.185, ha="left", y=.984,
                 fontsize=14, fontweight="bold")
    note = ("1/K assumes uniform predictions; each permutation uses its own K.\n"
            "BA is the prespecified primary statistic." if measure == "macro_f1" else
            "Read-balanced test sets make accuracy equal to BA; 1/K is chance.\n"
            "Each permutation uses its own K.")
    fig.text(.185, .032,
             "Gray points: mean of 5,000 joint BioProject permutations. " + note,
             fontsize=8.4, color="#4F5963", ha="left", va="center")

    prefix = OUT / f"within_taxon_{model}_{measure}_ab_current"
    save_figure(fig, prefix)
    write_rows(prefix.with_suffix(".tsv"), exported)
    prefix.with_suffix(".json").write_text(json.dumps({
        "metric": measure, "representation": model, "n_taxa": 29,
        "n_permutations": 5000, "observed_global_improvement": values["observed"],
        "null_global_mean_improvement": float(np.mean(values["values"])),
        "null_global_q95": values["q95"], "one_sided_p": values["p"],
        "null_point": f"Representation-specific per-taxon mean {measure} minus permutation-specific 1/K",
        "group_order": [g[2] for g in GROUPS],
        "order_within_group": f"descending Evo2 observed {measure} minus observed 1/K",
        "input_sha256": {str(path): sha(path) for path in (OBSERVED, METADATA, TAXONOMY)}
                        | null["input_sha256"],
        "script_sha256": sha(Path(__file__)),
        "common_script_sha256": sha(COMMON_SCRIPT)}, indent=2, sort_keys=True) + "\n")



def main():
    records = data()
    null = np.asarray([float(r["mean_ba_improvement"]) for r in read(NULL)])
    tests = {r["statistic"]: r for r in read(TEST)}
    if len(null) != 5000:
        raise ValueError("Frozen accuracy null is incomplete")
    test = tests["mean_ba_improvement"]
    observed = float(np.mean([r["evo2_accuracy"] - r["chance"] for r in records]))
    p = (1 + int(np.count_nonzero(null >= observed))) / (len(null) + 1)
    if abs(observed - float(test["observed"])) > 1e-12 or abs(p - float(test["empirical_one_sided_p"])) > 1e-12:
        raise ValueError("Observed accuracy no longer matches frozen BA test")
    tnf = load_tnf_null([{"tnf_above_chance": r["tnf_accuracy"] - r["chance"]} for r in records])
    accuracy_null = load_accuracy_null(records)
    for row in records:
        values = accuracy_null["per_taxon"][row["cohort"], row["taxid"]]
        row["evo2_null_accuracy"] = values["evo2"]
        row["tnf_null_accuracy"] = values["tnf"]
    fig = plt.figure(figsize=(15.2, 9.7), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.32, 1], left=.175, right=.985,
                           top=.91, bottom=.15, wspace=.20)
    ax_a = fig.add_subplot(grid[0, 0])
    ordered_rows = panel_a(ax_a, records, "accuracy")
    if tnf is None:
        ax_b = fig.add_subplot(grid[0, 1])
        plot_null(ax_b, null, observed, float(np.quantile(null, .95)), COLORS["evo2"],
                  "B   Evo2 embedding accuracy null (5,000 permutations)", p,
                  sum(r["evo2_accuracy"] > r["chance"] for r in records),
                  float(tests["fraction_taxa_above_chance"]["empirical_one_sided_p"]))
        ax_b.set_xlabel("Mean accuracy improvement across 29 groups", fontsize=10)
    else:
        bgrid = grid[0, 1].subgridspec(2, 1, hspace=.60)
        ax_b1, ax_b2 = fig.add_subplot(bgrid[0]), fig.add_subplot(bgrid[1])
        xlim = (min(-.12, float(null.min()), float(tnf["values"].min())) - .01,
                max(.18, float(null.max()), float(tnf["values"].max()), observed, tnf["observed"]) + .01)
        plot_null(ax_b1, null, observed, float(np.quantile(null, .95)), COLORS["evo2"],
                  "B   Evo2 embedding accuracy null (5,000 permutations)", p,
                  sum(r["evo2_accuracy"] > r["chance"] for r in records),
                  float(tests["fraction_taxa_above_chance"]["empirical_one_sided_p"]), xlim)
        plot_null(ax_b2, tnf["values"], tnf["observed"], tnf["q95"], COLORS["tnf"],
                  "C   TNF accuracy null (5,000 permutations)", tnf["p"], tnf["positive"],
                  tnf["direction_p"], xlim)
        ax_b2.set_xlabel("Mean accuracy improvement across 29 groups", fontsize=10)
    fig.suptitle("Environmental information within fixed Kraken2 taxon groups — accuracy",
                 x=.175, ha="left", y=.984, fontsize=14, fontweight="bold")
    fig.text(.175, .035,
             "Groups: Family ancestor → Genus ancestor → Exact genus taxid → Exact species taxid.\n"
             "Gray points: each model's own permutation mean; each horizontal line joins matched points. "
             "Read-balanced tests make accuracy equal BA.",
             fontsize=8.5, color="#4F5963", ha="left", va="center")
    prefix = OUT / "within_taxon_accuracy_abc_current"
    save_figure(fig, prefix)
    write_rows(prefix.with_suffix(".tsv"), [
        {k: row[k] for k in ("cohort", "taxid", "taxon_name", "conditioning", "rank",
                              "n_environments", "chance", "evo2_accuracy", "tnf_accuracy",
                              "evo2_null_accuracy", "tnf_null_accuracy")}
        for row in ordered_rows])
    prefix.with_suffix(".json").write_text(json.dumps({
        "metric": "accuracy", "n_taxa": len(records), "group_order": [g[2] for g in GROUPS],
        "order_within_group": "descending Evo2 metric minus 1/K",
        "accuracy_equals_balanced_accuracy": True,
        "null_point": "Separate Evo2 and TNF per-taxon mean BA minus permutation-specific 1/K",
        "input_sha256": {str(path): sha(path) for path in (OBSERVED, METADATA, TAXONOMY, NULL, TEST)}
                        | accuracy_null["input_sha256"],
        "script_sha256": sha(Path(__file__)),
        "common_script_sha256": sha(COMMON_SCRIPT)}, indent=2, sort_keys=True) + "\n")

    f1_null = load_f1_null(records)
    if f1_null is None:
        raise ValueError("The paired macro-F1 figures require the completed 5,000-map null")
    for model in ("evo2", "tnf"):
        plot_pair(records, f1_null, model, "macro_f1")


if __name__ == "__main__":
    main()
