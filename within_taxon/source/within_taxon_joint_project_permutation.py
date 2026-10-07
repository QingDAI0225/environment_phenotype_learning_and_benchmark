#!/usr/bin/env python3
"""Joint BioProject-label null for the frozen 29-taxon nested Evo2 probe."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import within_taxon_project_nested as plan_code
import within_taxon_project_nested_fit as fit_code

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1"
JOINT = OUT / "joint_project_permutation"
N_PERM = 1000
SEED = 1729_2901
SOURCE = Path(__file__)


def digest(path: Path) -> str:
    return fit_code.sha(path)


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def inputs() -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, str]]:
    prepared = json.loads((OUT / "PREPARE_COMPLETE.json").read_text())
    final = json.loads((OUT / "FINAL_AUDIT.json").read_text())
    if not prepared["complete"] or not final["complete"]:
        raise RuntimeError("Base 29-taxon analysis is incomplete")
    for name, expected in prepared["outputs"].items():
        if digest(OUT / name) != expected:
            raise RuntimeError(f"Frozen input changed: {name}")
    if digest(OUT / "summary.tsv") != final["outputs"]["summary.tsv"]:
        raise RuntimeError("Observed result changed")
    pool = fit_code.read(OUT / "candidate_read_pool.tsv")
    depths = fit_code.read(OUT / "depth_plan.tsv")
    project_env = {}
    for row in pool:
        project, env = row["source_bioproject_accession"], row["environment"]
        if project in project_env and project_env[project] != env:
            raise RuntimeError(f"BioProject has two environment labels: {project}")
        project_env[project] = env
    if len(project_env) != 40 or len(depths) != 29:
        raise RuntimeError("Unexpected frozen project or taxon count")
    return pool, depths, project_env


def make_plan(pool: list[dict[str, str]], mapping: dict[str, str],
              keys: list[tuple[str, str]], require_all: bool = True) -> dict | None:
    taxa = defaultdict(list)
    for row in pool:
        taxa[(row["cohort"], row["taxid"])].append({**row, "environment": mapping[row["source_bioproject_accession"]]})
    result = {}
    for key in keys:
        cohort, taxid = key
        by_env = defaultdict(list)
        for row in taxa[key]:
            by_env[row["environment"]].append(row)
        selected = None
        for train_n, test_n in plan_code.DEPTH_GRID:
            options = {env: plan_code.candidate_options(rows, train_n, test_n,
                       f"{cohort}|{taxid}|{env}|{train_n}|{test_n}") for env, rows in by_env.items()}
            eligible = {env: choices for env, choices in options.items() if len(choices) >= 3}
            if len(eligible) >= 3:
                selected = train_n, test_n, eligible
                break
        if selected is None:
            if require_all:
                return None
            raise RuntimeError(f"Observed taxon has no plan: {key}")
        train_n, test_n, options = selected
        n_outer = min(10, *(len(choices) for choices in options.values()))
        splits = []
        for split in range(1, n_outer + 1):
            outer = {"train": [], "test": []}
            inner = defaultdict(lambda: {"train": [], "validation": []})
            for env, choices in sorted(options.items(), key=lambda item: plan_code.ENV_ORDER.index(item[0])):
                choice = choices[split - 1]
                for role in outer:
                    outer[role].extend(choice[role])
                for inner_index, (train, valid) in enumerate(choice["inner"], 1):
                    inner[inner_index]["train"].extend(train)
                    inner[inner_index]["validation"].extend(valid)
            fit_code.verify_disjoint(outer["train"], outer["test"], f"{key}/outer{split}")
            for index, roles in inner.items():
                fit_code.verify_disjoint(roles["train"], roles["validation"], f"{key}/inner{split}/{index}")
            splits.append((outer, dict(inner)))
        result[key] = {"train_n": train_n, "test_n": test_n,
                       "labels": sorted(options, key=plan_code.ENV_ORDER.index), "splits": splits}
    return result


def signature(rows: list[dict], cohort: str, taxid: str, split: int,
              role: str, inner_index: int | None = None) -> Counter:
    def item(row):
        return (cohort, taxid, str(split), "" if inner_index is None else str(inner_index), role,
                row["environment"], row["source_bioproject_accession"], row["biosample_accession"],
                row["read_id"], row["feature_row"])
    return Counter(map(item, rows))


def check_observed_reconstruction(plan: dict, depths: list[dict]) -> None:
    orig_outer = fit_code.read(OUT / "outer_plan.tsv")
    orig_inner = fit_code.read(OUT / "inner_plan.tsv")
    actual_outer = Counter((r["cohort"], r["taxid"], r["split"], "", r["role"], r["environment"],
                            r["source_bioproject_accession"], r["biosample_accession"], r["read_id"], r["feature_row"])
                           for r in orig_outer)
    actual_inner = Counter((r["cohort"], r["taxid"], r["split"], r["inner_split"], r["role"], r["environment"],
                            r["source_bioproject_accession"], r["biosample_accession"], r["read_id"], r["feature_row"])
                           for r in orig_inner)
    generated_outer, generated_inner = Counter(), Counter()
    for task in depths:
        cohort, taxid = task["cohort"], task["taxid"]
        unit = plan[(cohort, taxid)]
        if (unit["train_n"], unit["test_n"], len(unit["splits"]), ",".join(unit["labels"])) != (
            int(task["train_reads_per_environment"]), int(task["test_reads_per_environment"]),
            int(task["n_outer_splits"]), task["environments"]):
            raise RuntimeError(f"Observed plan parameters differ: {cohort}/{taxid}")
        for split, (outer, inner) in enumerate(unit["splits"], 1):
            for role, rows in outer.items():
                generated_outer.update(signature(rows, cohort, taxid, split, role))
            for index, roles in inner.items():
                for role, rows in roles.items():
                    generated_inner.update(signature(rows, cohort, taxid, split, role, index))
    if generated_outer != actual_outer or generated_inner != actual_inner:
        raise RuntimeError("Regenerated observed outer/inner plan differs from frozen plan")


def prepare() -> None:
    JOINT.mkdir(exist_ok=True)
    pool, depths, project_env = inputs()
    keys = [(row["cohort"], row["taxid"]) for row in depths]
    observed = make_plan(pool, project_env, keys, require_all=False)
    check_observed_reconstruction(observed, depths)
    projects = sorted(project_env)
    labels = np.array([project_env[project] for project in projects])
    rng = np.random.default_rng(SEED)
    mappings = []
    rejected = 0
    seen = {tuple(labels)}
    while len(mappings) // len(projects) < N_PERM:
        shuffled = tuple(rng.permutation(labels))
        if shuffled in seen:
            continue
        seen.add(shuffled)
        mapping = dict(zip(projects, shuffled))
        if make_plan(pool, mapping, keys) is None:
            rejected += 1
            continue
        permutation = len(mappings) // len(projects) + 1
        mappings.extend({"permutation": permutation, "source_bioproject_accession": project,
                         "original_environment": project_env[project], "permuted_environment": mapping[project]}
                        for project in projects)
        if permutation % 25 == 0:
            print(json.dumps({"accepted": permutation, "rejected": rejected}), flush=True)
    if len(mappings) != N_PERM * len(projects) or {row["permutation"] for row in mappings} != set(range(1, N_PERM + 1)):
        raise RuntimeError("Joint mapping count or IDs are incomplete")
    write(JOINT / "project_label_maps.tsv", mappings)
    manifest = {"complete": True, "n_permutations": N_PERM, "n_projects": len(projects),
                "n_taxa": len(depths), "n_rejected_for_infeasible_nested_plan": rejected,
                "base_seed": SEED, "permutation_scheme": "one project-level environment mapping shared across all 29 taxa; global label counts preserved; condition on all 29 taxa retaining feasible nested project holdouts",
                "observed_plan_reconstruction_exact": True,
                "input_sha256": {name: digest(OUT / name) for name in ("candidate_read_pool.tsv", "depth_plan.tsv",
                   "outer_plan.tsv", "inner_plan.tsv", "summary.tsv", "PREPARE_COMPLETE.json", "FINAL_AUDIT.json")},
                "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (SOURCE,
                    ROOT / "scripts/within_taxon_project_nested.py",
                    ROOT / "scripts/within_taxon_project_nested_fit.py")},
                "project_label_maps_sha256": digest(JOINT / "project_label_maps.tsv")}
    (JOINT / "MAPS_COMPLETE.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def fit(permutation: int) -> None:
    pool, depths, project_env = inputs()
    manifest = json.loads((JOINT / "MAPS_COMPLETE.json").read_text())
    if not manifest["complete"] or digest(JOINT / "project_label_maps.tsv") != manifest["project_label_maps_sha256"]:
        raise RuntimeError("Joint permutation mappings changed")
    if digest(SOURCE) != manifest["source_sha256"][str(SOURCE.relative_to(ROOT))]:
        raise RuntimeError("Joint script changed after map generation")
    if not 1 <= permutation <= N_PERM:
        raise RuntimeError("Permutation outside manifest")
    dest = JOINT / "units" / f"perm_{permutation:04d}"
    if (dest / "COMPLETE.json").exists():
        done = json.loads((dest / "COMPLETE.json").read_text())
        if all(digest(dest / name) == expected for name, expected in done["outputs"].items()):
            print(f"[SKIP] {dest}")
            return
        raise RuntimeError("Completed permutation unit changed")
    rows = fit_code.read(JOINT / "project_label_maps.tsv")
    if len(rows) != N_PERM * len(project_env):
        raise RuntimeError("Global mapping table does not contain 1000 complete permutations")
    mapping = {row["source_bioproject_accession"]: row["permuted_environment"]
               for row in rows if int(row["permutation"]) == permutation}
    if len(mapping) != len(project_env) or Counter(mapping.values()) != Counter(project_env.values()):
        raise RuntimeError("Invalid global BioProject label permutation")
    keys = [(row["cohort"], row["taxid"]) for row in depths]
    plan = make_plan(pool, mapping, keys)
    if plan is None:
        raise RuntimeError("Previously accepted global permutation lost feasible plan")
    matrices = {}
    prepared = json.loads((OUT / "PREPARE_COMPLETE.json").read_text())
    for cohort in ("panel", "broad"):
        path = fit_code.SOURCES[cohort] / "evo2_l2.npy"
        if digest(path) != prepared["source_feature_hashes"][cohort]["evo2_l2.npy"]:
            raise RuntimeError(f"Evo2 matrix changed: {cohort}")
        matrices[cohort] = np.load(path, mmap_mode="r")
    result = []
    warning_total = 0
    for task in depths:
        cohort, taxid = task["cohort"], task["taxid"]
        unit = plan[(cohort, taxid)]
        outer_scores = []
        for split, (outer, inner) in enumerate(unit["splits"], 1):
            c, _trials, warnings_inner = fit_code.tune(matrices[cohort], inner, unit["labels"],
                f"{cohort}|{taxid}|{split}|evo2")
            predicted, _probs, warnings_outer = fit_code.fit_predict(matrices[cohort],
                outer["train"], outer["test"], c, unit["labels"])
            warning_total += warnings_inner + warnings_outer
            outer_scores.append(fit_code.score(outer["test"], predicted, unit["labels"])[0])
        ba = float(np.mean(outer_scores))
        chance = 1 / len(unit["labels"])
        result.append({"permutation": permutation, "cohort": cohort, "taxid": taxid,
                       "n_environments": len(unit["labels"]), "train_reads_per_environment": unit["train_n"],
                       "test_reads_per_environment": unit["test_n"], "n_outer_splits": len(unit["splits"]),
                       "balanced_accuracy": ba, "chance": chance,
                       "improvement": ba - chance, "normalized_improvement": (ba - chance) / (1 - chance)})
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "taxon_scores.tsv", result)
    complete = {"complete": True, "permutation": permutation, "n_taxa": len(result),
                "convergence_warnings": warning_total, "project_label_maps_sha256": manifest["project_label_maps_sha256"],
                "script_sha256": digest(SOURCE), "outputs": {"taxon_scores.tsv": digest(dest / "taxon_scores.tsv")}}
    (dest / "COMPLETE.json").write_text(json.dumps(complete, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"permutation": permutation, "warnings": warning_total}), flush=True)


def aggregate() -> None:
    _pool, depths, _project_env = inputs()
    manifest = json.loads((JOINT / "MAPS_COMPLETE.json").read_text())
    if not manifest["complete"] or digest(JOINT / "project_label_maps.tsv") != manifest["project_label_maps_sha256"]:
        raise RuntimeError("Joint label maps incomplete")
    observed_rows = [row for row in fit_code.read(OUT / "summary.tsv") if row["representation"] == "evo2"]
    if {(row["cohort"], row["taxid"]) for row in observed_rows} != {(row["cohort"], row["taxid"]) for row in depths}:
        raise RuntimeError("Observed 29 taxa do not match null taxa")
    observed = []
    for row in observed_rows:
        ba = float(row["mean_outer_balanced_accuracy"])
        chance = float(row["chance_balanced_accuracy"])
        observed.append((ba - chance, (ba - chance) / (1 - chance)))
    def statistics(values):
        gains = np.asarray([row[0] for row in values])
        norm = np.asarray([row[1] for row in values])
        return (int(np.sum(gains > 0)), float(np.mean(gains)), float(np.mean(norm)), float(np.median(norm)))
    actual = statistics(observed)
    null_rows, unit_hashes = [], {}
    warning_total = 0
    for permutation in range(1, N_PERM + 1):
        dest = JOINT / "units" / f"perm_{permutation:04d}"
        done_path = dest / "COMPLETE.json"
        done = json.loads(done_path.read_text())
        if not done["complete"] or done["permutation"] != permutation or done["n_taxa"] != 29:
            raise RuntimeError(f"Incomplete permutation {permutation}")
        if done["project_label_maps_sha256"] != manifest["project_label_maps_sha256"] or done["script_sha256"] != digest(SOURCE):
            raise RuntimeError(f"Source/label map mismatch for permutation {permutation}")
        if digest(dest / "taxon_scores.tsv") != done["outputs"]["taxon_scores.tsv"]:
            raise RuntimeError(f"Changed scores for permutation {permutation}")
        rows = fit_code.read(dest / "taxon_scores.tsv")
        if {(r["cohort"], r["taxid"]) for r in rows} != {(r["cohort"], r["taxid"]) for r in depths}:
            raise RuntimeError(f"Taxon set mismatch for permutation {permutation}")
        vals = [(float(r["improvement"]), float(r["normalized_improvement"])) for r in rows]
        null_rows.append(dict(zip(("direction", "mean_improvement", "mean_normalized_improvement",
                                    "median_normalized_improvement"), statistics(vals)), permutation=permutation))
        unit_hashes[str(permutation)] = digest(done_path)
        warning_total += done["convergence_warnings"]
    write(JOINT / "global_null.tsv", null_rows)
    names = ("direction", "mean_improvement", "mean_normalized_improvement", "median_normalized_improvement")
    result = []
    for name, value in zip(names, actual):
        null = np.asarray([float(row[name]) for row in null_rows])
        result.append({"statistic": name, "observed": value, "null_mean": float(np.mean(null)),
                       "null_q95": float(np.quantile(null, .95)), "null_q99": float(np.quantile(null, .99)),
                       "null_max": float(np.max(null)), "n_null_ge_observed": int(np.sum(null >= value)),
                       "empirical_one_sided_p": float((1 + np.sum(null >= value)) / (N_PERM + 1))})
    write(JOINT / "global_test.tsv", result)
    report = {"complete": True, "n_permutations": N_PERM, "n_taxa": len(depths),
              "n_outer_and_inner_replans": N_PERM, "observed_direction": actual[0],
              "joint_project_mapping": True, "full_plan_and_model_retuned_per_permutation": True,
              "n_rejected_for_infeasible_nested_plan": manifest["n_rejected_for_infeasible_nested_plan"],
              "convergence_warnings": warning_total,
              "source_sha256": digest(SOURCE), "maps_complete_sha256": digest(JOINT / "MAPS_COMPLETE.json"),
              "unit_complete_sha256": unit_hashes,
              "outputs": {name: digest(JOINT / name) for name in ("global_null.tsv", "global_test.tsv")}}
    (JOINT / "FINAL_AUDIT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)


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
