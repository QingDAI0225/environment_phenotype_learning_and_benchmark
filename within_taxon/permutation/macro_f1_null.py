#!/usr/bin/env python3
"""Derive joint-project macro-F1 null from frozen nested-C selections and outer refits."""
from __future__ import annotations

import os

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(os.environ["PROJECT_ROOT"])
PACKAGE = PROJECT / "git_export/metagenomic_environment_benchmark_release/within_taxon/permutation"
sys.path.insert(0, str(PACKAGE))
import run_final as original  # noqa: E402

BASE = original.OUT
EXT = BASE / "extension_to_5000"
TNF = BASE / "tnf_joint_null_5000"
OUT = BASE / "macro_f1_joint_null_5000"
CPU = "Intel(R) Xeon(R) Platinum 8462Y+"
N = 5000


def read(path):
    return original.read(path)


def write(path, rows):
    original.write(path, rows)


def sha(path):
    return original.sha(path)


def old_unit(number, method):
    if method == "evo2":
        directory = (BASE if number <= 1000 else EXT) / "units" / f"perm_{number:04d}"
    else:
        directory = TNF / "units" / f"perm_{number:04d}"
    done = json.loads((directory / "COMPLETE.json").read_text())
    for name in ("selected_c.tsv", "taxon_scores.tsv"):
        if sha(directory / name) != done["outputs"][name]:
            raise ValueError(f"Frozen {method} unit changed: {number}/{name}")
    return directory


def map_offsets(path):
    result = {}
    counts = Counter()
    with path.open("rb") as handle:
        header = handle.readline().strip().split(b"\t")
        column = header.index(b"permutation")
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            number = int(line.split(b"\t")[column])
            result.setdefault(number, offset)
            counts[number] += 1
    if any(count != 40 for count in counts.values()):
        raise ValueError(f"Expected 40 projects per map: {path}")
    return result


def observed(depths, method):
    folds = defaultdict(list)
    for row in read(original.ELEVEN / "outer_fold_performance.tsv"):
        if row["representation"] == method:
            folds[(row["cohort"], row["taxid"])].append(float(row["new_macro_f1"]))
    values = []
    for row in depths:
        key = row["cohort"], row["taxid"]
        if len(folds[key]) != int(row["n_outer_splits"]):
            raise ValueError(f"Observed macro F1 fold count changed: {method}/{key}")
        values.append(float(np.mean(folds[key])) - 1 / int(row["n_environments"]))
    return float(np.mean(values))


def prepare():
    _protocol, _pool, depths, project_env = original.ready()
    if len(depths) != 29 or len(project_env) != 40:
        raise ValueError("Frozen project/taxon plan changed")
    audits = {"evo2_first": BASE / "FINAL_AUDIT.json",
              "evo2_extension": EXT / "EXTENSION_FINAL_AUDIT.json",
              "tnf": TNF / "FINAL_AUDIT.json"}
    audit_data = {name: json.loads(path.read_text()) for name, path in audits.items()}
    if not all(a["complete"] for a in audit_data.values()) or audit_data["tnf"]["n_permutations"] != N:
        raise ValueError("Frozen 5,000-map BA audits incomplete")
    paths = {"observed": original.ELEVEN / "outer_fold_performance.tsv",
             "depths": original.PARENT / "depth_plan.tsv",
             "original_maps": original.OLD / "project_label_maps.tsv",
             "extension_maps": EXT / "additional_project_label_maps.tsv",
             "original_fit": PROJECT / "scripts/within_taxon_project_nested_fit.py",
             "original_plan": PROJECT / "scripts/within_taxon_joint_project_permutation.py"}
    paths.update(audits)
    offsets = {}
    for name in ("original_maps", "extension_maps"):
        entries = map_offsets(paths[name])
        if set(entries) != (set(range(1, 1001)) if name == "original_maps" else set(range(1001, N + 1))):
            raise ValueError(f"Incomplete project-label maps: {name}")
        offsets.update({number: {"source": name, "byte_offset": offset}
                        for number, offset in entries.items()})
    prepared = json.loads((original.PARENT / "PREPARE_COMPLETE.json").read_text())
    for cohort in ("panel", "broad"):
        for method, filename in (("evo2", "evo2_l2.npy"), ("tnf", "tnf_canonical_4mer.npy")):
            path = original.fit_code.SOURCES[cohort] / filename
            digest = sha(path)
            if digest != prepared["source_feature_hashes"][cohort][filename]:
                raise ValueError(f"Frozen {method} matrix changed: {cohort}")
            paths[f"{method}_{cohort}"] = path
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "map_offsets.tsv", [{"permutation": n, **offsets[n]} for n in range(1, N + 1)])
    manifest = {"complete": True, "n_permutations": N, "n_taxa": 29,
                "analysis_role": "post hoc macro-F1 visualization; original nested C selections reused",
                "outer_fit": "same scaler, logistic classifier, selected C, project-held-out test reads, and CPU as frozen BA pipeline",
                "observed_mean_f1_improvement": {m: observed(depths, m) for m in ("evo2", "tnf")},
                "input_sha256": {name: sha(path) for name, path in paths.items()},
                "map_offsets_sha256": sha(OUT / "map_offsets.tsv"),
                "script_sha256": sha(Path(__file__)),
                "fit_slurm_sha256": sha(PACKAGE / "macro_f1_null_fit.slurm"),
                "expected_cpu": CPU}
    ready = OUT / "READY.json"
    if ready.exists() and json.loads(ready.read_text()) != manifest:
        raise ValueError("Prepared macro-F1 manifest changed")
    ready.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"ready": True, "observed": manifest["observed_mean_f1_improvement"]}))


def mapping(number, offsets, paths, project_env):
    row = offsets[number]
    path = paths[row["source"]]
    with path.open("rb") as handle:
        header = handle.readline().decode().strip().split("\t")
        handle.seek(int(row["byte_offset"]))
        records = [dict(zip(header, handle.readline().decode().strip().split("\t"))) for _ in range(40)]
    result = {r["source_bioproject_accession"]: r["permuted_environment"] for r in records}
    if (len(result) != 40 or set(result) != set(project_env) or
            Counter(result.values()) != Counter(project_env.values()) or
            any(int(r["permutation"]) != number for r in records)):
        raise ValueError(f"Invalid project map: {number}")
    return result


def fit(number):
    if not 1 <= number <= N or original.cpu_model() != CPU:
        raise ValueError("Wrong permutation or CPU")
    manifest = json.loads((OUT / "READY.json").read_text())
    if manifest["script_sha256"] != sha(Path(__file__)) or manifest["fit_slurm_sha256"] != sha(PACKAGE / "macro_f1_null_fit.slurm"):
        raise ValueError("Macro-F1 source changed after preparation")
    destination = OUT / "units" / f"perm_{number:04d}"
    marker = destination / "COMPLETE.json"
    if marker.exists():
        done = json.loads(marker.read_text())
        if (done["ready_sha256"] == sha(OUT / "READY.json") and
                all(sha(destination / name) == digest for name, digest in done["outputs"].items())):
            print(f"[SKIP] {number}")
            return
        raise ValueError(f"Existing macro-F1 unit changed: {number}")
    _protocol, pool, depths, project_env = original.ready()
    offsets = {int(r["permutation"]): r for r in read(OUT / "map_offsets.tsv")}
    paths = {"original_maps": original.OLD / "project_label_maps.tsv",
             "extension_maps": EXT / "additional_project_label_maps.tsv"}
    plan = original.old.make_plan(pool, mapping(number, offsets, paths, project_env),
                                  [(r["cohort"], r["taxid"]) for r in depths])
    if plan is None or len(plan) != 29:
        raise ValueError(f"Frozen nested plan cannot be reconstructed: {number}")
    matrices = {(method, cohort): np.load(original.fit_code.SOURCES[cohort] / filename, mmap_mode="r")
                for cohort in ("panel", "broad")
                for method, filename in (("evo2", "evo2_l2.npy"), ("tnf", "tnf_canonical_4mer.npy"))}
    rows = []
    for method in ("evo2", "tnf"):
        directory = old_unit(number, method)
        selected = {(r["cohort"], r["taxid"], int(r["outer_split"])): float(r["selected_C"])
                    for r in read(directory / "selected_c.tsv")}
        frozen_ba = {(r["cohort"], r["taxid"]): float(r["balanced_accuracy"])
                     for r in read(directory / "taxon_scores.tsv")}
        if len(selected) != sum(len(plan[r["cohort"], r["taxid"]]["splits"]) for r in depths):
            raise ValueError(f"Frozen C selection count changed: {method}/{number}")
        for task in depths:
            cohort, taxid = task["cohort"], task["taxid"]
            unit = plan[cohort, taxid]
            bas, f1s = [], []
            for split, (outer, _inner) in enumerate(unit["splits"], 1):
                c = selected[cohort, taxid, split]
                prediction, _, _warnings = original.fit_code.fit_predict(
                    matrices[method, cohort], outer["train"], outer["test"], c, unit["labels"])
                ba, f1 = original.fit_code.score(outer["test"], prediction, unit["labels"])
                bas.append(ba)
                f1s.append(f1)
            ba, f1 = float(np.mean(bas)), float(np.mean(f1s))
            if not math.isclose(ba, frozen_ba[cohort, taxid], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Outer BA reconstruction mismatch: {number}/{method}/{cohort}/{taxid}")
            chance = 1 / len(unit["labels"])
            rows.append({"permutation": number, "representation": method,
                         "cohort": cohort, "taxid": taxid, "n_environments": len(unit["labels"]),
                         "n_outer_splits": len(unit["splits"]), "balanced_accuracy": ba,
                         "macro_f1": f1, "reference_1_over_k": chance,
                         "macro_f1_improvement": f1 - chance})
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "taxon_scores.tsv", rows)
    done = {"complete": True, "permutation": number, "n_taxa": 29,
            "representations": ["evo2", "tnf"], "n_outer_fits": sum(int(r["n_outer_splits"]) for r in rows),
            "frozen_ba_reconstruction_exact": True, "cpu_model": original.cpu_model(),
            "ready_sha256": sha(OUT / "READY.json"), "script_sha256": sha(Path(__file__)),
            "outputs": {"taxon_scores.tsv": sha(destination / "taxon_scores.tsv")}}
    marker.write_text(json.dumps(done, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"permutation": number, "n_outer_fits": done["n_outer_fits"]}))


def aggregate():
    ready = json.loads((OUT / "READY.json").read_text())
    if ready["script_sha256"] != sha(Path(__file__)):
        raise ValueError("Macro-F1 script changed")
    values = defaultdict(list)
    unit_hashes = {}
    for number in range(1, N + 1):
        directory = OUT / "units" / f"perm_{number:04d}"
        marker = directory / "COMPLETE.json"
        done = json.loads(marker.read_text())
        if (not done["complete"] or done["permutation"] != number or
                done["ready_sha256"] != sha(OUT / "READY.json") or
                done["cpu_model"] != CPU or not done["frozen_ba_reconstruction_exact"] or
                sha(directory / "taxon_scores.tsv") != done["outputs"]["taxon_scores.tsv"]):
            raise ValueError(f"Macro-F1 unit audit failed: {number}")
        rows = read(directory / "taxon_scores.tsv")
        for method in ("evo2", "tnf"):
            group = [r for r in rows if r["representation"] == method]
            if len(group) != 29:
                raise ValueError(f"Missing taxon macro F1: {number}/{method}")
            values[method].append(float(np.mean([float(r["macro_f1_improvement"]) for r in group])))
        unit_hashes[str(number)] = sha(marker)
    null_rows = [{"permutation": i, "evo2_mean_f1_improvement": values["evo2"][i-1],
                  "tnf_mean_f1_improvement": values["tnf"][i-1]} for i in range(1, N+1)]
    write(OUT / "global_null.tsv", null_rows)
    tests = []
    for method in ("evo2", "tnf"):
        observed_value = ready["observed_mean_f1_improvement"][method]
        null = np.asarray(values[method])
        exceed = int(np.count_nonzero(null >= observed_value))
        tests.append({"representation": method, "analysis_role": "post_hoc_macro_f1_visualization",
                      "observed": observed_value, "null_mean": float(np.mean(null)),
                      "null_q95": float(np.quantile(null, .95)),
                      "null_q99": float(np.quantile(null, .99)),
                      "n_null_ge_observed": exceed, "one_sided_p": (1 + exceed)/(N+1)})
    write(OUT / "global_test.tsv", tests)
    audit = {"complete": True, "n_permutations": N, "n_taxa": 29,
             "metric": "taxon-equal mean outer-fold macro F1 minus 1/K",
             "analysis_role": "post hoc visual sensitivity; BA remains primary",
             "ready_sha256": sha(OUT / "READY.json"), "script_sha256": sha(Path(__file__)),
             "unit_complete_sha256": unit_hashes,
             "outputs": {name: sha(OUT / name) for name in ("global_null.tsv", "global_test.tsv")}}
    (OUT / "FINAL_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({r["representation"]: r["one_sided_p"] for r in tests}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "fit", "aggregate"))
    parser.add_argument("--permutation", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "fit":
        if args.permutation is None:
            raise ValueError("--permutation required")
        fit(args.permutation)
    else:
        aggregate()
