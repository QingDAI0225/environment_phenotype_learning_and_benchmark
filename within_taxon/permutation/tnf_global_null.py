#!/usr/bin/env python3
"""Matched TNF control on the frozen 5,000 joint BioProject permutations."""
from __future__ import annotations

import os

import argparse
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(os.environ["PROJECT_ROOT"])
PARENT = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1"
BASE = PARENT / "c_grid_decade_11pt_v1/joint_project_permutation"
EXTENSION = BASE / "extension_to_5000"
OUT = BASE / "tnf_joint_null_5000"
sys.path.insert(0, str(PROJECT / "git_export/metagenomic_environment_benchmark_release/within_taxon/permutation"))
import run_final as prior  # noqa: E402

N_PERMUTATIONS = 5000
EXPECTED_CPU = "Intel(R) Xeon(R) Platinum 8462Y+"


def sha(path: Path) -> str:
    return prior.sha(path)


def read(path: Path) -> list[dict[str, str]]:
    return prior.read(path)


def write(path: Path, records: list[dict]) -> None:
    prior.write(path, records)


def observed_statistics(depths: list[dict[str, str]]) -> dict[str, float]:
    folds = defaultdict(list)
    for row in read(PARENT / "c_grid_decade_11pt_v1/outer_fold_performance.tsv"):
        if row["representation"] == "tnf":
            folds[(row["cohort"], row["taxid"])].append(float(row["new_balanced_accuracy"]))
    if set(folds) != {(row["cohort"], row["taxid"]) for row in depths}:
        raise RuntimeError("Observed TNF taxon set changed")
    values = []
    for row in depths:
        scores = folds[(row["cohort"], row["taxid"])]
        if len(scores) != int(row["n_outer_splits"]):
            raise RuntimeError("Observed TNF fold count changed")
        chance = 1 / int(row["n_environments"])
        gain = float(np.mean(scores)) - chance
        values.append((gain, gain / (1 - chance)))
    return prior.statistic(values)


def expected_inputs() -> dict[str, str]:
    prepared = json.loads((PARENT / "PREPARE_COMPLETE.json").read_text())
    paths = {
        "depth_plan": PARENT / "depth_plan.tsv",
        "candidate_read_pool": PARENT / "candidate_read_pool.tsv",
        "observed_outer_performance": PARENT / "c_grid_decade_11pt_v1/outer_fold_performance.tsv",
        "evo2_1000_audit": BASE / "FINAL_AUDIT.json",
        "evo2_5000_audit": EXTENSION / "EXTENSION_FINAL_AUDIT.json",
        "original_1000_maps": prior.OLD / "project_label_maps.tsv",
        "additional_4000_maps": EXTENSION / "additional_project_label_maps.tsv",
        "original_fitter": PROJECT / "scripts/within_taxon_project_nested_fit.py",
        "original_planner": PROJECT / "scripts/within_taxon_joint_project_permutation.py",
    }
    for cohort in ("panel", "broad"):
        path = prior.fit_code.SOURCES[cohort] / "tnf_canonical_4mer.npy"
        digest = sha(path)
        if digest != prepared["source_feature_hashes"][cohort][path.name]:
            raise RuntimeError(f"TNF feature matrix changed: {cohort}")
        paths[f"tnf_{cohort}"] = path
    return {name: sha(path) for name, path in paths.items()}


def prepare() -> None:
    _protocol, _pool, depths, project_env = prior.ready()
    if len(project_env) != 40 or len(depths) != 29:
        raise RuntimeError("Frozen project or taxon count changed")
    extension_done = json.loads((EXTENSION / "EXTENSION_FINAL_AUDIT.json").read_text())
    if not extension_done["complete"] or extension_done["n_total"] != N_PERMUTATIONS:
        raise RuntimeError("Evo2 5,000-map extension is incomplete")
    marker = {"complete": True, "representation": "tnf", "n_permutations": N_PERMUTATIONS,
              "n_taxa": len(depths), "n_projects": len(project_env),
              "C_grid": list(prior.fit_code.C_GRID),
              "primary_statistic": "mean_ba_improvement",
              "analysis_role": "post hoc matched sequence-control sensitivity",
              "permutation_scheme": "same 5,000 globally shared BioProject label maps and complete nested plans as Evo2",
              "observed_statistics": observed_statistics(depths),
              "input_sha256": expected_inputs(), "script_sha256": sha(Path(__file__)),
              "fit_slurm_sha256": sha(Path(__file__).with_name("tnf_global_null_fit.slurm")),
              "expected_cpu": EXPECTED_CPU}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "READY.json"
    if path.exists():
        if json.loads(path.read_text()) != marker:
            raise RuntimeError("TNF ready manifest changed")
    else:
        path.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"prepared": True, "n_permutations": N_PERMUTATIONS,
                      "observed": marker["observed_statistics"]}, sort_keys=True))


def ready() -> tuple[dict, list[dict], list[dict], dict[str, str]]:
    _protocol, pool, depths, project_env = prior.ready()
    marker = json.loads((OUT / "READY.json").read_text())
    if (not marker["complete"] or marker["script_sha256"] != sha(Path(__file__)) or
            marker["fit_slurm_sha256"] != sha(Path(__file__).with_name("tnf_global_null_fit.slurm")) or
            marker["input_sha256"] != expected_inputs() or
            marker["observed_statistics"] != observed_statistics(depths)):
        raise RuntimeError("TNF ready manifest or source inputs changed")
    return marker, pool, depths, project_env


def project_map(number: int, project_env: dict[str, str]) -> dict[str, str]:
    path = (prior.OLD / "project_label_maps.tsv" if number <= 1000 else
            EXTENSION / "additional_project_label_maps.tsv")
    mapping = {row["source_bioproject_accession"]: row["permuted_environment"]
               for row in read(path) if int(row["permutation"]) == number}
    if (len(mapping) != len(project_env) or set(mapping) != set(project_env) or
            Counter(mapping.values()) != Counter(project_env.values())):
        raise RuntimeError(f"Invalid joint BioProject map {number}")
    return mapping


def fit(number: int) -> None:
    if not 1 <= number <= N_PERMUTATIONS:
        raise RuntimeError("Permutation outside 1–5000")
    if prior.cpu_model() != EXPECTED_CPU:
        raise RuntimeError("TNF null must use the observed Sapphire Rapids CPU model")
    marker, pool, depths, project_env = ready()
    destination = OUT / "units" / f"perm_{number:04d}"
    complete_path = destination / "COMPLETE.json"
    if complete_path.exists():
        complete = json.loads(complete_path.read_text())
        if complete["ready_sha256"] == sha(OUT / "READY.json") and all(
                sha(destination / name) == digest for name, digest in complete["outputs"].items()):
            print(f"[SKIP] {destination}")
            return
        raise RuntimeError(f"Completed TNF permutation changed: {number}")
    mapping = project_map(number, project_env)
    keys = [(row["cohort"], row["taxid"]) for row in depths]
    plan = prior.old.make_plan(pool, mapping, keys)
    if plan is None or len(plan) != len(depths):
        raise RuntimeError(f"Accepted mapping lost nested plan: {number}")
    matrices = {cohort: np.load(prior.fit_code.SOURCES[cohort] / "tnf_canonical_4mer.npy", mmap_mode="r")
                for cohort in ("panel", "broad")}
    results, selections = [], []
    warnings_total = 0
    for task in depths:
        cohort, taxid = task["cohort"], task["taxid"]
        unit = plan[(cohort, taxid)]
        scores = []
        for split, (outer, inner) in enumerate(unit["splits"], 1):
            c, trials, inner_warnings = prior.fit_code.tune(
                matrices[cohort], inner, unit["labels"], f"{cohort}|{taxid}|{split}|tnf")
            selected = next(row for row in trials if row["C"] == c)
            prediction, _, outer_warnings = prior.fit_code.fit_predict(
                matrices[cohort], outer["train"], outer["test"], c, unit["labels"])
            warnings_total += inner_warnings + outer_warnings
            scores.append(prior.fit_code.score(outer["test"], prediction, unit["labels"])[0])
            selections.append({"permutation": number, "cohort": cohort, "taxid": taxid,
                               "outer_split": split, "selected_C": c,
                               "selected_inner_BA": selected["mean_inner_balanced_accuracy"],
                               "n_inner_splits": len(inner)})
        ba = float(np.mean(scores))
        chance = 1 / len(unit["labels"])
        results.append({"permutation": number, "cohort": cohort, "taxid": taxid,
                        "n_environments": len(unit["labels"]), "n_outer_splits": len(unit["splits"]),
                        "train_reads_per_environment": unit["train_n"],
                        "test_reads_per_environment": unit["test_n"], "balanced_accuracy": ba,
                        "chance": chance, "improvement": ba - chance,
                        "normalized_improvement": (ba - chance) / (1 - chance)})
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "taxon_scores.tsv", results)
    write(destination / "selected_c.tsv", selections)
    done = {"complete": True, "representation": "tnf", "permutation": number,
            "n_taxa": len(results), "n_outer_fits": len(selections),
            "grid": list(prior.fit_code.C_GRID), "convergence_warnings": warnings_total,
            "cpu_model": prior.cpu_model(), "node": platform.node(),
            "ready_sha256": sha(OUT / "READY.json"), "script_sha256": sha(Path(__file__)),
            "input_sha256": marker["input_sha256"],
            "outputs": {name: sha(destination / name) for name in ("taxon_scores.tsv", "selected_c.tsv")}}
    complete_path.write_text(json.dumps(done, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"permutation": number, "n_outer_fits": len(selections),
                      "warnings": warnings_total}), flush=True)


def aggregate() -> None:
    marker, _pool, depths, _project_env = ready()
    expected_taxa = {(row["cohort"], row["taxid"]) for row in depths}
    null, unit_hashes = [], {}
    cpu_models = set()
    warnings_total = 0
    for number in range(1, N_PERMUTATIONS + 1):
        directory = OUT / "units" / f"perm_{number:04d}"
        complete_path = directory / "COMPLETE.json"
        done = json.loads(complete_path.read_text())
        if (not done["complete"] or done["permutation"] != number or done["n_taxa"] != 29 or
                done["representation"] != "tnf" or done["script_sha256"] != sha(Path(__file__)) or
                done["ready_sha256"] != sha(OUT / "READY.json") or
                tuple(done["grid"]) != tuple(marker["C_grid"])):
            raise RuntimeError(f"TNF permutation completion mismatch: {number}")
        for name, digest in done["outputs"].items():
            if sha(directory / name) != digest:
                raise RuntimeError(f"TNF permutation output changed: {number}/{name}")
        taxon_rows = read(directory / "taxon_scores.tsv")
        selected = read(directory / "selected_c.tsv")
        if (len(taxon_rows) != 29 or {(row["cohort"], row["taxid"]) for row in taxon_rows} != expected_taxa or
                len(selected) != sum(int(row["n_outer_splits"]) for row in taxon_rows) or
                any(float(row["selected_C"]) not in marker["C_grid"] for row in selected)):
            raise RuntimeError(f"TNF taxon/selection mismatch: {number}")
        values = [(float(row["improvement"]), float(row["normalized_improvement"])) for row in taxon_rows]
        null.append({"permutation": number, **prior.statistic(values)})
        unit_hashes[str(number)] = sha(complete_path)
        cpu_models.add(done["cpu_model"])
        warnings_total += done["convergence_warnings"]
    if cpu_models != {EXPECTED_CPU}:
        raise RuntimeError(f"TNF CPU model mismatch: {sorted(cpu_models)}")
    write(OUT / "global_null.tsv", null)
    test = []
    for name in ("mean_ba_improvement", "fraction_taxa_above_chance",
                 "mean_normalized_improvement", "median_normalized_improvement"):
        observed = float(marker["observed_statistics"][name])
        values = np.asarray([float(row[name]) for row in null])
        count = int(np.count_nonzero(values >= observed))
        test.append({"role": "post_hoc_primary_analogue" if name == "mean_ba_improvement" else "post_hoc_sensitivity",
                     "statistic": name, "observed": observed, "null_mean": float(np.mean(values)),
                     "null_q95": float(np.quantile(values, .95)),
                     "null_q99": float(np.quantile(values, .99)),
                     "null_max": float(np.max(values)),
                     "n_null_ge_observed": count,
                     "empirical_one_sided_p": (1 + count) / (N_PERMUTATIONS + 1)})
    write(OUT / "global_test.tsv", test)
    final = {"complete": True, "representation": "tnf", "analysis_role": marker["analysis_role"],
             "n_permutations": N_PERMUTATIONS, "n_taxa": 29,
             "ready_sha256": sha(OUT / "READY.json"),
             "script_sha256": sha(Path(__file__)), "cpu_models": sorted(cpu_models),
             "convergence_warnings": warnings_total, "unit_complete_sha256": unit_hashes,
             "outputs": {name: sha(OUT / name) for name in ("global_null.tsv", "global_test.tsv")}}
    (OUT / "FINAL_AUDIT.json").write_text(json.dumps(final, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"tnf_p": test[0]["empirical_one_sided_p"],
                      "observed": test[0]["observed"], "permutations": N_PERMUTATIONS}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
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
