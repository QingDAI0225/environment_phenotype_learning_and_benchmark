#!/usr/bin/env python3
"""Audit all 29 observed-label eleven-C nested-CV units and summarize choices."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from fit_observed import ARCHIVED, GRID, OUT, PARENT, EIGHT, original

TOLERANCE = 1e-12


def main() -> None:
    depths = original.read(PARENT / "depth_plan.tsv")
    if len(depths) != 29:
        raise RuntimeError("Expected 29 frozen taxa")
    fits = []
    choices = []
    parity = []
    warnings_total = 0
    cpu_models = set()
    if "#SBATCH --constraint=sapphirerapids" not in (OUT / "fit.slurm").read_text():
        raise RuntimeError("Final fit script lacks the pinned Sapphire Rapids constraint")
    for task in depths:
        cohort, taxid = task["cohort"], task["taxid"]
        unit = OUT / "units" / cohort / f"taxid_{taxid}"
        marker = json.loads((unit / "COMPLETE.json").read_text())
        if not marker["complete"] or tuple(marker["grid"]) != GRID:
            raise RuntimeError(f"Incomplete/wrong-grid unit: {unit}")
        if marker["accepted_fitter_sha256"] != original.sha(ARCHIVED):
            raise RuntimeError(f"Fitter changed: {unit}")
        if marker["script_sha256"] != original.sha(OUT / "fit_observed.py"):
            raise RuntimeError(f"Eleven-C fit script changed: {unit}")
        if marker["eight_c_reference_audit_sha256"] != original.sha(EIGHT / "FINAL_AUDIT.json"):
            raise RuntimeError(f"Eight-C reference audit changed: {unit}")
        if marker["fit_slurm_sha256"] != original.sha(OUT / "fit.slurm"):
            raise RuntimeError(f"Pinned Slurm script changed: {unit}")
        cpu_models.add(marker["cpu_model"])
        for name, digest in marker["outputs"].items():
            if original.sha(unit / name) != digest:
                raise RuntimeError(f"Output changed: {unit}/{name}")
        warnings_total += marker["convergence_warnings"]
        metrics = original.read(unit / "per_split_metrics.tsv")
        trials = original.read(unit / "inner_tuning.tsv")
        parity.extend(original.read(unit / "shared_c_parity.tsv"))
        by_key = defaultdict(list)
        for row in trials:
            by_key[(int(row["outer_split"]), row["representation"])].append(row)
        old_metrics = {(int(r["outer_split"]), r["representation"]): r
                       for r in original.read(EIGHT / "units" / cohort / f"taxid_{taxid}" / "per_split_metrics.tsv")}
        for row in metrics:
            split, rep = int(row["outer_split"]), row["representation"]
            candidates = by_key[(split, rep)]
            if len(candidates) != 11 or {float(r["C"]) for r in candidates} != set(GRID):
                raise RuntimeError(f"Missing C trial: {unit}/{split}/{rep}")
            winner = [float(r["C"]) for r in candidates if r["selected"] == "True"]
            if winner != [float(row["selected_C"])]:
                raise RuntimeError(f"Selected C mismatch: {unit}/{split}/{rep}")
            maximum = max(float(r["mean_inner_balanced_accuracy"]) for r in candidates)
            best = tuple(c for c in GRID if any(float(r["C"]) == c and math.isclose(
                float(r["mean_inner_balanced_accuracy"]), maximum, rel_tol=0, abs_tol=TOLERANCE
            ) for r in candidates))
            selected = float(row["selected_C"])
            if selected not in best:
                raise RuntimeError(f"Selected C outside tied optimum: {unit}/{split}/{rep}")
            old = old_metrics[(split, rep)]
            choices.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                            "representation": rep, "selected_C": selected,
                            "best_C_set": ",".join(f"{c:g}" for c in best),
                            "unique_best": len(best) == 1,
                            "selected_is_unique_best": len(best) == 1 and selected == best[0],
                            "best_inner_balanced_accuracy": maximum})
            fits.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                         "representation": rep, "old_selected_C": float(old["selected_C"]),
                         "new_selected_C": selected,
                         "old_balanced_accuracy": float(old["balanced_accuracy"]),
                         "new_balanced_accuracy": float(row["balanced_accuracy"]),
                         "old_macro_f1": float(old["macro_f1"]),
                         "new_macro_f1": float(row["macro_f1"])})
    if len(choices) != 210 or Counter(r["representation"] for r in choices) != {"evo2": 105, "tnf": 105}:
        raise RuntimeError("Expected 105 outer folds for each representation")
    if len(parity) != 210 * 8:
        raise RuntimeError(f"Expected 1680 shared-C comparisons, got {len(parity)}")
    if len(cpu_models) != 1:
        raise RuntimeError(f"More than one CPU model in final run: {sorted(cpu_models)}")
    original.write(OUT / "outer_fold_c_choices.tsv", choices)
    original.write(OUT / "outer_fold_performance.tsv", fits)
    original.write(OUT / "shared_c_parity.tsv", parity)
    summary = []
    for rep in ("evo2", "tnf"):
        subset = [r for r in choices if r["representation"] == rep]
        for c in GRID:
            selected = [r for r in subset if r["selected_C"] == c]
            summary.append({"representation": rep, "C": c, "n_outer_folds": len(subset),
                            "n_selected": len(selected),
                            "n_selected_unique_best": sum(r["selected_is_unique_best"] for r in selected),
                            "n_selected_tied_best": sum(not r["unique_best"] for r in selected)})
    original.write(OUT / "c_selection_summary.tsv", summary)
    sets = []
    for rep in ("evo2", "tnf"):
        counts = Counter(r["best_C_set"] for r in choices if r["representation"] == rep)
        for best, count in sorted(counts.items()):
            sets.append({"representation": rep, "best_C_set": best, "n_outer_folds": count})
    original.write(OUT / "best_c_sets.tsv", sets)
    outputs = ("outer_fold_c_choices.tsv", "outer_fold_performance.tsv", "c_selection_summary.tsv",
               "best_c_sets.tsv", "shared_c_parity.tsv")
    shared_mismatches = [r for r in parity if r["exact_match_within_1e_12"] != "True"]
    unchanged_c_ba_mismatches = sum(
        r["old_selected_C"] == r["new_selected_C"] and not math.isclose(
            r["old_balanced_accuracy"], r["new_balanced_accuracy"], rel_tol=0, abs_tol=TOLERANCE
        ) for r in fits
    )
    audit = {"complete": True, "n_taxa": 29, "n_outer_folds_per_representation": 105,
             "grid": GRID, "observed_labels_only": True, "null_recomputed": False,
             "convergence_warnings": warnings_total,
             "cpu_constraint": "sapphirerapids", "cpu_models": sorted(cpu_models),
             "n_shared_c_score_mismatches": len(shared_mismatches),
             "max_shared_c_abs_difference": max(abs(float(r["delta"])) for r in parity),
             "n_unchanged_c_outer_ba_mismatches": unchanged_c_ba_mismatches,
             "fit_source_sha256": original.sha(OUT / "fit_observed.py"),
             "aggregate_source_sha256": original.sha(Path(__file__)),
             "accepted_fitter_sha256": original.sha(ARCHIVED),
             "fit_slurm_sha256": original.sha(OUT / "fit.slurm"),
             "eight_c_reference_audit_sha256": original.sha(EIGHT / "FINAL_AUDIT.json"),
             "outputs": {name: original.sha(OUT / name) for name in outputs}}
    (OUT / "FINAL_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"complete": True, "summary": summary, "warnings": warnings_total}, indent=2))


if __name__ == "__main__":
    main()
