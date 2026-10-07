#!/usr/bin/env python3
"""Locate the two convergence warnings in the accepted eleven-C run."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fit_observed import GRID, OUT, PARENT, original


def main() -> None:
    final = json.loads((OUT / "FINAL_AUDIT.json").read_text())
    if not final["complete"] or final["convergence_warnings"] != 2:
        raise RuntimeError("Expected accepted 11-C run with two warnings")
    depths = [r for r in original.read(PARENT / "depth_plan.tsv")
              if r["cohort"] == "broad" and r["taxid"] in ("1873", "265")]
    choices = {(r["cohort"], r["taxid"], int(r["outer_split"]), r["representation"]): float(r["selected_C"])
               for r in original.read(OUT / "outer_fold_c_choices.tsv")}
    found = []
    for task in depths:
        cohort, taxid = task["cohort"], task["taxid"]
        outer = [r for r in original.read(PARENT / "outer_plan.tsv")
                 if r["cohort"] == cohort and r["taxid"] == taxid]
        inner = [r for r in original.read(PARENT / "inner_plan.tsv")
                 if r["cohort"] == cohort and r["taxid"] == taxid]
        outer_by_split = defaultdict(lambda: defaultdict(list))
        inner_by_split = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for row in outer:
            outer_by_split[int(row["split"])][row["role"]].append(row)
        for row in inner:
            inner_by_split[int(row["split"])][int(row["inner_split"])][row["role"]].append(row)
        source = original.SOURCES[cohort]
        matrices = {"evo2": np.load(source / "evo2_l2.npy", mmap_mode="r"),
                    "tnf": np.load(source / "tnf_canonical_4mer.npy", mmap_mode="r")}
        for split, roles in sorted(outer_by_split.items()):
            labels = sorted({r["environment"] for r in roles["train"] + roles["test"]},
                            key=original.ENV_ORDER.index)
            for representation, matrix in matrices.items():
                selected = choices[(cohort, taxid, split, representation)]
                for c in GRID:
                    for inner_index, subset in sorted(inner_by_split[split].items()):
                        tag = f"{cohort}|{taxid}|{split}|{representation}|{inner_index}"
                        train = original.balance(subset["train"], f"{tag}|train")
                        valid = original.balance(subset["validation"], f"{tag}|validation")
                        _, _, n_warnings = original.fit_predict(matrix, train, valid, c, labels)
                        if n_warnings:
                            found.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                                          "representation": representation, "stage": "inner",
                                          "inner_split": inner_index, "C": c,
                                          "selected_C": selected, "selected_model": c == selected,
                                          "n_warnings": n_warnings})
                _, _, n_warnings = original.fit_predict(matrix, roles["train"], roles["test"],
                                                          selected, labels)
                if n_warnings:
                    found.append({"cohort": cohort, "taxid": taxid, "outer_split": split,
                                  "representation": representation, "stage": "outer",
                                  "inner_split": "", "C": selected, "selected_C": selected,
                                  "selected_model": True, "n_warnings": n_warnings})
    if sum(r["n_warnings"] for r in found) != 2:
        raise RuntimeError(f"Warning count not reproduced: {found}")
    with (OUT / "convergence_warning_details.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(found[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(found)
    print(json.dumps(found, indent=2), flush=True)


if __name__ == "__main__":
    main()
