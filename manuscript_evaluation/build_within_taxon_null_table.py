#!/usr/bin/env python3
"""Supplementary observed-versus-permutation BA table for within-taxon probes."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
ANALYSIS = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1"
ELEVEN = ANALYSIS / "c_grid_decade_11pt_v1"
PERM = ELEVEN / "joint_project_permutation"
EXT = PERM / "extension_to_5000"
TNF = PERM / "tnf_joint_null_5000"
OUT = PROJECT / "manuscript/tables"
N_PERM = 5000


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def observed():
    plan_path = ANALYSIS / "depth_plan.tsv"
    plan = {(row["cohort"], row["taxid"]): row for row in read(plan_path)}
    if len(plan) != 29:
        raise ValueError("Expected 29 frozen taxon groups")
    folds = defaultdict(list)
    path = ELEVEN / "outer_fold_performance.tsv"
    for row in read(path):
        folds[(row["representation"], row["cohort"], row["taxid"])].append(
            (int(row["outer_split"]), float(row["new_balanced_accuracy"])))
    result = {}
    for method in ("evo2", "tnf"):
        details = {}
        for key, meta in plan.items():
            records = folds[(method, *key)]
            if (len(records) != int(meta["n_outer_splits"]) or
                    len({split for split, _ in records}) != len(records)):
                raise ValueError(f"Observed fold count mismatch: {method}/{key}")
            ba = float(np.mean([value for _, value in records]))
            chance = 1 / int(meta["n_environments"])
            details[key] = {"taxon_name": meta["taxon_name"], "conditioning": meta["mode"],
                            "n_environments": int(meta["n_environments"]),
                            "observed_ba": ba, "observed_chance": chance,
                            "observed_delta": ba - chance}
        result[method] = details
    return result, {str(path): sha(path), str(plan_path): sha(plan_path)}


def sources(method):
    if method == "evo2":
        first = json.loads((PERM / "FINAL_AUDIT.json").read_text())
        added = json.loads((EXT / "EXTENSION_FINAL_AUDIT.json").read_text())
        if not first["complete"] or not added["complete"] or added["n_total"] != N_PERM:
            raise ValueError("Evo2 permutation audits incomplete")
        first_hashes = first["unit_complete_sha256"]
        added_hashes = added["additional_complete_sha256"]
        null_path = EXT / "global_null_5000.tsv"
        test_path = EXT / "global_test_5000.tsv"
        if (sha(null_path) != added["outputs"][null_path.name] or
                sha(test_path) != added["outputs"][test_path.name]):
            raise ValueError("Evo2 global permutation artifact changed")
        def unit(number):
            return ((PERM / "units" / f"perm_{number:04d}", first_hashes[str(number)])
                    if number <= 1000 else
                    (EXT / "units" / f"perm_{number:04d}", added_hashes[str(number)]))
        audit_paths = [PERM / "FINAL_AUDIT.json", EXT / "EXTENSION_FINAL_AUDIT.json"]
    else:
        done = json.loads((TNF / "FINAL_AUDIT.json").read_text())
        if not done["complete"] or done["representation"] != "tnf" or done["n_permutations"] != N_PERM:
            raise ValueError("TNF permutation audit incomplete")
        null_path = TNF / "global_null.tsv"
        test_path = TNF / "global_test.tsv"
        if (sha(null_path) != done["outputs"][null_path.name] or
                sha(test_path) != done["outputs"][test_path.name]):
            raise ValueError("TNF global permutation artifact changed")
        def unit(number):
            return TNF / "units" / f"perm_{number:04d}", done["unit_complete_sha256"][str(number)]
        audit_paths = [TNF / "FINAL_AUDIT.json"]
    return unit, null_path, test_path, audit_paths


def null_summary(method, observed_details):
    unit, null_path, test_path, audit_paths = sources(method)
    global_rows = read(null_path)
    if len(global_rows) != N_PERM or [int(row["permutation"]) for row in global_rows] != list(range(1, N_PERM + 1)):
        raise ValueError(f"Incomplete {method} global null")
    global_test = {row["statistic"]: row for row in read(test_path)}["mean_ba_improvement"]
    by_taxon = defaultdict(lambda: {"ba": [], "chance": [], "delta": []})
    per_map_ba, per_map_chance, per_map_delta = [], [], []
    for number in range(1, N_PERM + 1):
        directory, expected = unit(number)
        marker = directory / "COMPLETE.json"
        if sha(marker) != expected:
            raise ValueError(f"{method} permutation completion changed: {number}")
        done = json.loads(marker.read_text())
        scores = directory / "taxon_scores.tsv"
        if sha(scores) != done["outputs"][scores.name]:
            raise ValueError(f"{method} taxon scores changed: {number}")
        records = read(scores)
        if len(records) != 29 or {(row["cohort"], row["taxid"]) for row in records} != set(observed_details):
            raise ValueError(f"{method} taxon set changed: {number}")
        ba_values, chance_values, delta_values = [], [], []
        for row in records:
            key = row["cohort"], row["taxid"]
            ba = float(row["balanced_accuracy"])
            chance = float(row["chance"])
            delta = float(row["improvement"])
            if (not 3 <= int(row["n_environments"]) <= 5 or
                    abs(chance - 1 / int(row["n_environments"])) > 1e-12 or
                    abs(delta - (ba - chance)) > 1e-12):
                raise ValueError(f"{method} chance arithmetic changed: {number}/{key}")
            ba_values.append(ba)
            chance_values.append(chance)
            delta_values.append(delta)
            by_taxon[key]["ba"].append(ba)
            by_taxon[key]["chance"].append(chance)
            by_taxon[key]["delta"].append(delta)
        per_map_ba.append(float(np.mean(ba_values)))
        per_map_chance.append(float(np.mean(chance_values)))
        per_map_delta.append(float(np.mean(delta_values)))
        if abs(per_map_delta[-1] - float(global_rows[number - 1]["mean_ba_improvement"])) > 1e-12:
            raise ValueError(f"{method} global statistic changed: {number}")
    observed_ba = float(np.mean([row["observed_ba"] for row in observed_details.values()]))
    observed_chance = float(np.mean([row["observed_chance"] for row in observed_details.values()]))
    observed_delta = observed_ba - observed_chance
    exceed = int(np.count_nonzero(np.asarray(per_map_delta) >= observed_delta))
    p = (1 + exceed) / (N_PERM + 1)
    if (abs(observed_delta - float(global_test["observed"])) > 1e-12 or
            exceed != int(global_test["n_null_ge_observed"]) or
            abs(p - float(global_test["empirical_one_sided_p"])) > 1e-12):
        raise ValueError(f"{method} observed statistic or p changed")
    result = {"representation": "Evo2 embedding" if method == "evo2" else "TNF",
              "analysis_role": "prespecified primary" if method == "evo2" else "post hoc control",
              "n_taxon_groups": 29, "n_permutations": N_PERM,
              "observed_mean_ba": observed_ba, "observed_mean_chance": observed_chance,
              "observed_mean_delta_ba": observed_delta,
              "null_mean_ba": float(np.mean(per_map_ba)),
              "null_ba_q025": float(np.quantile(per_map_ba, .025)),
              "null_ba_q975": float(np.quantile(per_map_ba, .975)),
              "null_mean_chance": float(np.mean(per_map_chance)),
              "null_mean_delta_ba": float(np.mean(per_map_delta)),
              "null_delta_ba_q025": float(np.quantile(per_map_delta, .025)),
              "null_delta_ba_q975": float(np.quantile(per_map_delta, .975)),
              "null_delta_ba_q95": float(np.quantile(per_map_delta, .95)),
              "n_null_ge_observed": exceed, "one_sided_p": p}
    details = []
    for key in sorted(observed_details):
        observed_row = observed_details[key]
        values = by_taxon[key]
        details.append({"representation": result["representation"], "cohort": key[0],
                        "taxid": key[1], **observed_row,
                        "null_mean_ba": float(np.mean(values["ba"])),
                        "null_ba_q025": float(np.quantile(values["ba"], .025)),
                        "null_ba_q975": float(np.quantile(values["ba"], .975)),
                        "null_mean_chance": float(np.mean(values["chance"])),
                        "null_mean_delta_ba": float(np.mean(values["delta"]))})
    hashes = {str(path): sha(path) for path in (null_path, test_path, *audit_paths)}
    hashes["unit_complete_manifest"] = sha(audit_paths[-1])
    return result, details, hashes


def fmt(value):
    if abs(value) < 0.0005:
        value = 0.0
    return f"{value:.3f}"


def main():
    observed_by_method, inputs = observed()
    methods = ["evo2"] + (["tnf"] if (TNF / "FINAL_AUDIT.json").is_file() else [])
    summary, per_taxon = [], []
    for method in methods:
        row, details, hashes = null_summary(method, observed_by_method[method])
        summary.append(row)
        per_taxon.extend(details)
        inputs.update(hashes)
    if len(summary) not in (1, 2) or len(per_taxon) != 29 * len(summary):
        raise ValueError("Incomplete supplementary null table")
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = OUT / "within_taxon_null_performance_current"
    write(prefix.with_suffix(".tsv"), summary)
    write(OUT / "within_taxon_null_per_taxon_current.tsv", per_taxon)
    lines = [r"\begin{table*}[htbp]", r"\centering",
             r"\caption{Observed and joint-permutation null performance of the within-taxon sequence probes. "
             r"Each value weights the 29 taxon groups equally. Null intervals are the central 95\% of "
             r"5,000 complete-pipeline BioProject-label permutations, not confidence intervals. "
             r"Held-out reads are balanced across environments within each fold, so accuracy equals BA here. "
             r"The number of eligible environments and hence the chance rate can change under permutation. "
             r"Evo2 was the prespecified primary test; TNF is a post hoc sequence control.}",
             r"\label{tab:within_taxon_null}", r"\fontsize{7}{8}\selectfont",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}",
             r"\toprule",
             r"Representation & Observed BA & Observed chance & Observed $\Delta$BA & "
             r"Null BA, mean [95\%] & Null $\Delta$BA, mean [95\%] & One-sided $p$\\",
             r"\midrule"]
    for row in summary:
        name = "Evo2 embedding" if row["representation"] == "Evo2 embedding" else "TNF (post hoc)"
        null_ba = (f"{fmt(row['null_mean_ba'])} "
                   f"[{fmt(row['null_ba_q025'])}, {fmt(row['null_ba_q975'])}]")
        null_delta = (f"{fmt(row['null_mean_delta_ba'])} "
                      f"[{fmt(row['null_delta_ba_q025'])}, {fmt(row['null_delta_ba_q975'])}]")
        lines.append(f"{name} & {fmt(row['observed_mean_ba'])} & "
                     f"{fmt(row['observed_mean_chance'])} & {fmt(row['observed_mean_delta_ba'])} & "
                     f"{null_ba} & {null_delta} & {fmt(row['one_sided_p'])}" + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table*}"])
    prefix.with_suffix(".tex").write_text("\n".join(lines) + "\n")
    audit = {"n_methods": len(summary), "n_permutations": N_PERM,
             "input_sha256": inputs, "script_sha256": sha(Path(__file__)),
             "outputs": {str(path): sha(path) for path in
                         (prefix.with_suffix(".tsv"), prefix.with_suffix(".tex"),
                          OUT / "within_taxon_null_per_taxon_current.tsv")}}
    prefix.with_suffix(".json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(prefix.with_suffix(".tex").read_text())


if __name__ == "__main__":
    main()
