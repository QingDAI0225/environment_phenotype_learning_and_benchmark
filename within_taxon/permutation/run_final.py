#!/usr/bin/env python3
"""Frozen 11-C joint BioProject permutation across 29 taxa."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(os.environ["PROJECT_ROOT"])
PARENT = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1"
ELEVEN = PARENT / "c_grid_decade_11pt_v1"
OUT = ELEVEN / "joint_project_permutation"
OLD = PARENT / "joint_project_permutation"
PROTOCOL_SHA256 = "0f214b7784628d298686c3df1f4a8c7b888bc6412a75cddf16c35dcc071929dc"
sys.path.insert(0, str(PROJECT / "scripts"))
import within_taxon_joint_project_permutation as old  # noqa: E402
import within_taxon_project_nested_fit as fit_code  # noqa: E402


def sha(path: Path) -> str:
    return fit_code.sha(path)


def read(path: Path) -> list[dict[str, str]]:
    return fit_code.read(path)


def write(path: Path, rows: list[dict]) -> None:
    old.write(path, rows)


def cpu_model() -> str:
    return next((line.split(":", 1)[1].strip() for line in
                 Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name")), "unknown")


def statistic(values: list[tuple[float, float]]) -> dict[str, float]:
    gains = np.asarray([row[0] for row in values], dtype=float)
    norm = np.asarray([row[1] for row in values], dtype=float)
    if len(gains) != 29:
        raise RuntimeError("Global statistic must contain exactly 29 taxa")
    return {"mean_ba_improvement": float(np.mean(gains)),
            "fraction_taxa_above_chance": float(np.mean(gains > 0)),
            "mean_normalized_improvement": float(np.mean(norm)),
            "median_normalized_improvement": float(np.median(norm))}


def verify_protocol() -> dict:
    path = OUT / "FROZEN_PROTOCOL.json"
    if sha(path) != PROTOCOL_SHA256:
        raise RuntimeError("Prespecified statistical protocol changed")
    protocol = json.loads(path.read_text())
    if protocol["n_permutations"] != 1000 or protocol["n_taxa"] != 29:
        raise RuntimeError("Unexpected permutation or taxon count")
    if protocol["primary_statistic"] != "mean_ba_improvement":
        raise RuntimeError("Primary statistic changed")
    if protocol["sensitivity_statistics"] != ["fraction_taxa_above_chance",
                                                "mean_normalized_improvement",
                                                "median_normalized_improvement"]:
        raise RuntimeError("Sensitivity statistics changed")
    hashes = protocol["input_sha256"]
    paths = {"eleven_c_final_audit": ELEVEN / "FINAL_AUDIT.json",
             "eleven_c_outer_fold_performance": ELEVEN / "outer_fold_performance.tsv",
             "depth_plan": PARENT / "depth_plan.tsv",
             "base_prepare_audit": PARENT / "PREPARE_COMPLETE.json",
             "old_maps_complete": OLD / "MAPS_COMPLETE.json",
             "project_label_maps": OLD / "project_label_maps.tsv",
             "original_joint_plan_source": PROJECT / "scripts/within_taxon_joint_project_permutation.py",
             "original_plan_source": PROJECT / "scripts/within_taxon_project_nested.py",
             "original_fit_source": PROJECT / "scripts/within_taxon_project_nested_fit.py"}
    for name, path in paths.items():
        if sha(path) != hashes[name]:
            raise RuntimeError(f"Frozen input changed: {name}")
    final = json.loads(paths["eleven_c_final_audit"].read_text())
    if not final["complete"] or final["cpu_models"] != ["Intel(R) Xeon(R) Platinum 8462Y+"]:
        raise RuntimeError("Frozen 11-C observed fit is incomplete or on a different CPU")
    fit_code.C_GRID = tuple(protocol["logistic_c_grid"])
    if fit_code.C_GRID != (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000):
        raise RuntimeError("11-C search grid changed")
    return protocol


def observed_statistics(depths: list[dict[str, str]]) -> dict[str, float]:
    outer = read(ELEVEN / "outer_fold_performance.tsv")
    grouped = defaultdict(list)
    for row in outer:
        if row["representation"] == "evo2":
            grouped[(row["cohort"], row["taxid"])].append(float(row["new_balanced_accuracy"]))
    if set(grouped) != {(row["cohort"], row["taxid"]) for row in depths}:
        raise RuntimeError("Observed taxa differ from frozen plan")
    values = []
    for row in depths:
        key = row["cohort"], row["taxid"]
        if len(grouped[key]) != int(row["n_outer_splits"]):
            raise RuntimeError(f"Observed fold count changed: {key}")
        chance = 1 / int(row["n_environments"])
        gain = float(np.mean(grouped[key])) - chance
        values.append((gain, gain / (1 - chance)))
    return statistic(values)


def ready() -> tuple[dict, list[dict[str, str]], list[dict[str, str]], dict[str, str]]:
    protocol = verify_protocol()
    pool, depths, project_env = old.inputs()
    maps = json.loads((OLD / "MAPS_COMPLETE.json").read_text())
    if not maps["complete"] or maps["n_permutations"] != 1000 or not maps["observed_plan_reconstruction_exact"]:
        raise RuntimeError("Original shared project maps have no accepted manifest")
    if sha(OLD / "project_label_maps.tsv") != maps["project_label_maps_sha256"]:
        raise RuntimeError("Original project maps changed")
    observed = observed_statistics(depths)
    for name, value in observed.items():
        if not math.isclose(value, protocol["observed_statistics"][name], rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"Prespecified observed statistic changed: {name}")
    if int(round(observed["fraction_taxa_above_chance"] * 29)) != protocol["observed_statistics"]["n_taxa_above_chance"]:
        raise RuntimeError("Prespecified count of above-chance taxa changed")
    return protocol, pool, depths, project_env


def prepare() -> None:
    protocol, pool, depths, project_env = ready()
    keys = [(row["cohort"], row["taxid"]) for row in depths]
    observed = old.make_plan(pool, project_env, keys, require_all=False)
    old.check_observed_reconstruction(observed, depths)
    maps = read(OLD / "project_label_maps.tsv")
    if len(maps) != 1000 * 40 or {int(row["permutation"]) for row in maps} != set(range(1, 1001)):
        raise RuntimeError("Joint map table lacks 1000 complete mappings")
    marker = {"complete": True, "n_permutations": 1000, "n_projects": 40,
              "n_taxa": 29, "observed_plan_reconstruction_exact": True,
              "protocol_sha256": PROTOCOL_SHA256,
              "project_label_maps_sha256": sha(OLD / "project_label_maps.tsv"),
              "source_sha256": sha(Path(__file__)),
              "fit_slurm_sha256": sha(OUT / "fit.slurm"),
              "observed_statistics": protocol["observed_statistics"]}
    (OUT / "READY.json").write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"ready": True, "observed": protocol["observed_statistics"]}, sort_keys=True))


def fit(permutation: int) -> None:
    protocol, pool, depths, project_env = ready()
    marker = json.loads((OUT / "READY.json").read_text())
    if not marker["complete"] or marker["protocol_sha256"] != PROTOCOL_SHA256:
        raise RuntimeError("Final permutation study was not prepared")
    if marker["source_sha256"] != sha(Path(__file__)) or marker["fit_slurm_sha256"] != sha(OUT / "fit.slurm"):
        raise RuntimeError("Fit source or Slurm script changed after preparation")
    if not 1 <= permutation <= protocol["n_permutations"]:
        raise RuntimeError("Permutation outside prespecified range")
    dest = OUT / "units" / f"perm_{permutation:04d}"
    done_path = dest / "COMPLETE.json"
    if done_path.exists():
        done = json.loads(done_path.read_text())
        if done["script_sha256"] == sha(Path(__file__)) and all(
            sha(dest / name) == digest for name, digest in done["outputs"].items()
        ):
            print(f"[SKIP] {dest}")
            return
        raise RuntimeError(f"Completed permutation unit changed: {permutation}")
    rows = read(OLD / "project_label_maps.tsv")
    mapping = {row["source_bioproject_accession"]: row["permuted_environment"]
               for row in rows if int(row["permutation"]) == permutation}
    if len(mapping) != 40 or set(mapping) != set(project_env) or Counter(mapping.values()) != Counter(project_env.values()):
        raise RuntimeError(f"Invalid shared mapping: {permutation}")
    keys = [(row["cohort"], row["taxid"]) for row in depths]
    plan = old.make_plan(pool, mapping, keys)
    if plan is None or len(plan) != 29:
        raise RuntimeError("Accepted mapping lost its 29-taxon nested plan")
    prepared = json.loads((PARENT / "PREPARE_COMPLETE.json").read_text())
    matrices = {}
    for cohort in ("panel", "broad"):
        path = fit_code.SOURCES[cohort] / "evo2_l2.npy"
        if sha(path) != prepared["source_feature_hashes"][cohort]["evo2_l2.npy"]:
            raise RuntimeError(f"Evo2 feature matrix changed: {cohort}")
        matrices[cohort] = np.load(path, mmap_mode="r")
    result, selections = [], []
    warnings_total = 0
    for task in depths:
        cohort, taxid = task["cohort"], task["taxid"]
        unit = plan[(cohort, taxid)]
        scores = []
        for split, (outer, inner) in enumerate(unit["splits"], 1):
            c, trials, warnings_inner = fit_code.tune(matrices[cohort], inner, unit["labels"],
                f"{cohort}|{taxid}|{split}|evo2")
            selected = next(row for row in trials if row["C"] == c)
            predicted, _, warnings_outer = fit_code.fit_predict(
                matrices[cohort], outer["train"], outer["test"], c, unit["labels"]
            )
            warnings_total += warnings_inner + warnings_outer
            scores.append(fit_code.score(outer["test"], predicted, unit["labels"])[0])
            selections.append({"permutation": permutation, "cohort": cohort, "taxid": taxid,
                               "outer_split": split, "selected_C": c,
                               "selected_inner_BA": selected["mean_inner_balanced_accuracy"],
                               "n_inner_splits": len(inner)})
        ba = float(np.mean(scores))
        chance = 1 / len(unit["labels"])
        result.append({"permutation": permutation, "cohort": cohort, "taxid": taxid,
                       "n_environments": len(unit["labels"]), "n_outer_splits": len(unit["splits"]),
                       "train_reads_per_environment": unit["train_n"],
                       "test_reads_per_environment": unit["test_n"],
                       "balanced_accuracy": ba, "chance": chance,
                       "improvement": ba - chance,
                       "normalized_improvement": (ba - chance) / (1 - chance)})
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "taxon_scores.tsv", result)
    write(dest / "selected_c.tsv", selections)
    complete = {"complete": True, "permutation": permutation, "n_taxa": 29,
                "n_outer_fits": len(selections), "grid": fit_code.C_GRID,
                "convergence_warnings": warnings_total, "cpu_model": cpu_model(),
                "node": platform.node(), "protocol_sha256": PROTOCOL_SHA256,
                "ready_sha256": sha(OUT / "READY.json"),
                "project_label_maps_sha256": sha(OLD / "project_label_maps.tsv"),
                "fit_slurm_sha256": sha(OUT / "fit.slurm"),
                "script_sha256": sha(Path(__file__)),
                "outputs": {name: sha(dest / name) for name in ("taxon_scores.tsv", "selected_c.tsv")}}
    done_path.write_text(json.dumps(complete, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"permutation": permutation, "warnings": warnings_total,
                      "n_outer_fits": len(selections)}), flush=True)


def aggregate() -> None:
    protocol, _pool, depths, _project_env = ready()
    ready_marker = json.loads((OUT / "READY.json").read_text())
    if ready_marker["protocol_sha256"] != PROTOCOL_SHA256 or ready_marker["source_sha256"] != sha(Path(__file__)):
        raise RuntimeError("Prepared source changed")
    names = [protocol["primary_statistic"], *protocol["sensitivity_statistics"]]
    if names != ["mean_ba_improvement", "fraction_taxa_above_chance",
                  "mean_normalized_improvement", "median_normalized_improvement"]:
        raise RuntimeError("Prespecified global statistic order changed")
    expected_taxa = {(row["cohort"], row["taxid"]) for row in depths}
    null_rows, unit_hashes = [], {}
    warnings_total = 0
    cpu_models = set()
    for permutation in range(1, protocol["n_permutations"] + 1):
        dest = OUT / "units" / f"perm_{permutation:04d}"
        done_path = dest / "COMPLETE.json"
        done = json.loads(done_path.read_text())
        if (not done["complete"] or done["permutation"] != permutation or done["n_taxa"] != 29
            or done["protocol_sha256"] != PROTOCOL_SHA256 or done["script_sha256"] != sha(Path(__file__))
            or done["ready_sha256"] != sha(OUT / "READY.json")
            or done["fit_slurm_sha256"] != sha(OUT / "fit.slurm")
            or tuple(done["grid"]) != tuple(protocol["logistic_c_grid"])):
            raise RuntimeError(f"Permutation marker failed audit: {permutation}")
        cpu_models.add(done["cpu_model"])
        for name, digest in done["outputs"].items():
            if sha(dest / name) != digest:
                raise RuntimeError(f"Permutation output changed: {permutation}/{name}")
        rows = read(dest / "taxon_scores.tsv")
        chosen = read(dest / "selected_c.tsv")
        if len(rows) != 29 or {(r["cohort"], r["taxid"]) for r in rows} != expected_taxa:
            raise RuntimeError(f"Taxon mismatch: {permutation}")
        if len(chosen) != sum(int(r["n_outer_splits"]) for r in rows):
            raise RuntimeError(f"Missing inner tuning selections: {permutation}")
        if any(float(r["selected_C"]) not in fit_code.C_GRID for r in chosen):
            raise RuntimeError(f"Selected C outside frozen grid: {permutation}")
        vals = [(float(r["improvement"]), float(r["normalized_improvement"])) for r in rows]
        null_rows.append({"permutation": permutation, **statistic(vals)})
        unit_hashes[str(permutation)] = sha(done_path)
        warnings_total += done["convergence_warnings"]
    if cpu_models != {"Intel(R) Xeon(R) Platinum 8462Y+"}:
        raise RuntimeError(f"Permutation CPU models differ from observed: {sorted(cpu_models)}")
    write(OUT / "global_null.tsv", null_rows)
    test = []
    observed = protocol["observed_statistics"]
    for name in names:
        value = float(observed[name])
        null = np.asarray([float(row[name]) for row in null_rows])
        n_ge = int(np.sum(null >= value))
        p = (1 + n_ge) / (protocol["n_permutations"] + 1)
        test.append({"role": "primary" if name == protocol["primary_statistic"] else "sensitivity",
                     "statistic": name, "observed": value, "null_mean": float(np.mean(null)),
                     "null_q95": float(np.quantile(null, .95)),
                     "null_q99": float(np.quantile(null, .99)),
                     "null_max": float(np.max(null)),
                     "n_null_ge_observed": n_ge,
                     "empirical_one_sided_p": p})
    write(OUT / "global_test.tsv", test)
    outputs = ("global_null.tsv", "global_test.tsv")
    report = {"complete": True, "n_permutations": 1000, "n_taxa": 29,
              "primary_statistic": protocol["primary_statistic"],
              "primary_alpha_one_sided": protocol["primary_alpha_one_sided"],
              "primary_p": test[0]["empirical_one_sided_p"],
              "primary_reject_at_alpha": test[0]["empirical_one_sided_p"] < protocol["primary_alpha_one_sided"],
              "sensitivity_statistics": protocol["sensitivity_statistics"],
              "joint_project_mapping": True,
              "full_nested_plan_and_11c_model_retuned_per_permutation": True,
              "cpu_models": sorted(cpu_models), "convergence_warnings": warnings_total,
              "protocol_sha256": PROTOCOL_SHA256, "ready_sha256": sha(OUT / "READY.json"),
              "fit_slurm_sha256": sha(OUT / "fit.slurm"),
              "source_sha256": sha(Path(__file__)),
              "old_maps_sha256": sha(OLD / "project_label_maps.tsv"),
              "unit_complete_sha256": unit_hashes,
              "outputs": {name: sha(OUT / name) for name in outputs}}
    (OUT / "FINAL_AUDIT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(test, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "fit", "aggregate"))
    parser.add_argument("--permutation", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "fit":
        if args.permutation is None:
            raise RuntimeError("fit requires --permutation")
        fit(args.permutation)
    else:
        aggregate()
