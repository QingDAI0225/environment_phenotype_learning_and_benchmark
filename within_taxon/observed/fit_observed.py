#!/usr/bin/env python3
"""Observed-label nested CV with the original probe and an frozen eleven-C decade grid."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(os.environ["PROJECT_ROOT"])
PARENT = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1"
OUT = PARENT / "c_grid_decade_11pt_v1"
EIGHT = PARENT / "c_grid_final_8pt_v1"
ORIGINAL = PROJECT / "scripts/within_taxon_project_nested_fit.py"
ARCHIVED = PARENT / "source_snapshot/within_taxon_project_nested_fit.py"
sys.path.insert(0, str(PROJECT / "scripts"))
import within_taxon_project_nested_fit as original  # noqa: E402

GRID = (0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
EIGHT_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    if original.sha(ORIGINAL) != original.sha(ARCHIVED):
        raise RuntimeError("Accepted fitter differs from frozen source snapshot")
    eight_audit = json.loads((EIGHT / "FINAL_AUDIT.json").read_text())
    if not eight_audit["complete"] or tuple(eight_audit["grid"]) != EIGHT_GRID:
        raise RuntimeError("Eight-C reference audit is incomplete or has a changed grid")
    original.C_GRID = GRID
    prepared = json.loads((PARENT / "PREPARE_COMPLETE.json").read_text())
    for name in ("outer_plan.tsv", "inner_plan.tsv", "depth_plan.tsv"):
        if original.sha(PARENT / name) != prepared["outputs"][name]:
            raise RuntimeError(f"Frozen plan changed: {name}")
    depths = original.read(PARENT / "depth_plan.tsv")
    if not 1 <= args.task_id <= len(depths):
        raise RuntimeError("Task ID outside frozen depth plan")
    task = depths[args.task_id - 1]
    cohort, taxid = task["cohort"], task["taxid"]
    unit = OUT / "units" / cohort / f"taxid_{taxid}"
    unit.mkdir(parents=True, exist_ok=True)
    marker = unit / "COMPLETE.json"
    if marker.exists():
        record = json.loads(marker.read_text())
        if (record["script_sha256"] == original.sha(Path(__file__))
            and record["fit_slurm_sha256"] == original.sha(OUT / "fit.slurm")
            and record["eight_c_reference_audit_sha256"] == original.sha(EIGHT / "FINAL_AUDIT.json")
            and all(
            original.sha(unit / name) == digest for name, digest in record["outputs"].items()
        )):
            print(f"[SKIP] {unit}", flush=True)
            return
        raise RuntimeError("Completed unit no longer matches source or outputs")
    outer = [r for r in original.read(PARENT / "outer_plan.tsv") if r["cohort"] == cohort and r["taxid"] == taxid]
    inner = [r for r in original.read(PARENT / "inner_plan.tsv") if r["cohort"] == cohort and r["taxid"] == taxid]
    outer_by_split = defaultdict(lambda: defaultdict(list))
    inner_by_split = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in outer:
        outer_by_split[int(row["split"])][row["role"]].append(row)
    for row in inner:
        inner_by_split[int(row["split"])][int(row["inner_split"])][row["role"]].append(row)
    if len(outer_by_split) != int(task["n_outer_splits"]):
        raise RuntimeError("Outer split count changed")
    source = original.SOURCES[cohort]
    for name in ("evo2_l2.npy", "tnf_canonical_4mer.npy"):
        if original.sha(source / name) != prepared["source_feature_hashes"][cohort][name]:
            raise RuntimeError(f"Source feature changed: {name}")
    matrices = {"evo2": np.load(source / "evo2_l2.npy", mmap_mode="r"),
                "tnf": np.load(source / "tnf_canonical_4mer.npy", mmap_mode="r")}
    old_dir = EIGHT / "units" / cohort / f"taxid_{taxid}"
    old_trials = {(int(r["outer_split"]), r["representation"], float(r["C"])): r
                  for r in original.read(old_dir / "inner_tuning.tsv")}
    metric_rows, tuning_rows, parity_rows = [], [], []
    convergence_total = 0
    for split, roles in sorted(outer_by_split.items()):
        train, test = roles["train"], roles["test"]
        original.verify_disjoint(train, test, f"{cohort}/{taxid}/outer{split}")
        labels = sorted({r["environment"] for r in train + test}, key=original.ENV_ORDER.index)
        if len(labels) != int(task["n_environments"]):
            raise RuntimeError("Outer environment count changed")
        for representation, matrix in matrices.items():
            c, trials, inner_warnings = original.tune(
                matrix, inner_by_split[split], labels, f"{cohort}|{taxid}|{split}|{representation}"
            )
            convergence_total += inner_warnings
            for trial in trials:
                trial_c = float(trial["C"])
                if trial_c in EIGHT_GRID:
                    old = old_trials[(split, representation, trial_c)]
                    old_ba = float(old["mean_inner_balanced_accuracy"])
                    new_ba = float(trial["mean_inner_balanced_accuracy"])
                    parity_rows.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                                        "representation": representation, "C": trial_c,
                                        "eight_c_inner_BA": old_ba, "eleven_c_inner_BA": new_ba,
                                        "delta": new_ba - old_ba,
                                        "exact_match_within_1e_12": math.isclose(old_ba, new_ba,
                                                                               rel_tol=0, abs_tol=1e-12)})
                tuning_rows.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                                    "representation": representation, **trial, "selected": trial_c == c})
            predicted, _, outer_warnings = original.fit_predict(matrix, train, test, c, labels)
            convergence_total += outer_warnings
            ba, f1 = original.score(test, predicted, labels)
            metric_rows.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                                "representation": representation, "selected_C": c,
                                "balanced_accuracy": ba, "macro_f1": f1})
        print(json.dumps({"cohort": cohort, "taxid": taxid, "outer_split": split}), flush=True)
    outputs = {"inner_tuning.tsv": tuning_rows, "per_split_metrics.tsv": metric_rows,
               "shared_c_parity.tsv": parity_rows}
    for name, rows in outputs.items():
        original.write(unit / name, rows)
    marker.write_text(json.dumps({"complete": True, "cohort": cohort, "taxid": taxid,
                                  "n_outer_splits": len(outer_by_split), "grid": GRID,
                                  "convergence_warnings": convergence_total,
                                  "accepted_fitter_sha256": original.sha(ARCHIVED),
                                  "eight_c_reference_audit_sha256": original.sha(EIGHT / "FINAL_AUDIT.json"),
                                  "script_sha256": original.sha(Path(__file__)),
                                  "fit_slurm_sha256": original.sha(OUT / "fit.slurm"),
                                  "cpu_model": next((line.split(":", 1)[1].strip() for line in
                                                     Path("/proc/cpuinfo").read_text().splitlines()
                                                     if line.startswith("model name")), "unknown"),
                                  "node": platform.node(),
                                  "slurm_constraint": os.environ.get("SLURM_JOB_CONSTRAINTS", ""),
                                  "input_plan_sha256": {name: prepared["outputs"][name]
                                                        for name in ("outer_plan.tsv", "inner_plan.tsv", "depth_plan.tsv")},
                                  "source_feature_sha256": prepared["source_feature_hashes"][cohort],
                                  "outputs": {name: original.sha(unit / name) for name in outputs}},
                                 indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
