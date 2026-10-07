#!/usr/bin/env python3
"""Select the requested PacBio panel quotas with project-diverse seeded ties."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from build_balanced_subset import BASE, ENVIRONMENTS, choose_project_diverse, read_tsv, write_tsv


REGISTER = BASE / "data/screen_20261005/final_confirmed_samples.tsv"
PROCESSING = BASE / "sampled_fragments/processing_status.tsv"
QUOTAS = {
    "canonical": {"freshwater": 0, "gut": 20, "marine": 20, "soil": 4, "wastewater": 20},
    "challenging": {"freshwater": 5, "gut": 20, "marine": 20, "soil": 20, "wastewater": 19},
}
SELECTED_FIELDS = [
    "panel", "environment", "bioproject", "biosample", "run", "source_title",
    "sample_title", "isolation_source", "fasta_path", "selection_seed",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, default=REGISTER)
    parser.add_argument("--processing-status", type=Path, default=PROCESSING)
    parser.add_argument("--out-dir", type=Path, default=BASE / "data/panel_20_per_environment")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    register = read_tsv(args.register)
    processing = read_tsv(args.processing_status)
    statuses = {row["run"]: row for row in processing}
    if len(statuses) != len(processing) or len(register) != len(processing):
        raise RuntimeError("register and processing status differ or contain duplicate runs")
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in register:
        run = row["run"]
        status = statuses.get(run)
        if status is None or any(status[k] != row[k] for k in
                                 ("panel", "environment", "bioproject", "biosample")):
            raise RuntimeError(f"processing-status mismatch for {run}")
        if status["status"] == "ready":
            groups[row["panel"], row["environment"]].append(row)

    selected_source: list[dict[str, str]] = []
    for panel, per_environment in QUOTAS.items():
        for environment in ENVIRONMENTS:
            quota = per_environment[environment]
            candidates = groups[panel, environment]
            if len(candidates) < quota:
                raise RuntimeError(f"{panel}/{environment}: only {len(candidates)} ready for quota {quota}")
            if quota:
                selected_source.extend(choose_project_diverse(candidates, quota, args.seed, panel, environment))
    selected_runs = {row["run"] for row in selected_source}
    selected_biosamples = {row["biosample"] for row in selected_source}
    if len(selected_runs) != len(selected_source) or len(selected_biosamples) != len(selected_source):
        raise RuntimeError("duplicate run or BioSample selected")

    selected = []
    for row in selected_source:
        run = row["run"]
        fasta = (BASE / "sampled_fragments" / f"{run}.fragments.fasta").resolve()
        summary = BASE / "sampled_fragments" / f"{run}.summary.json"
        if not fasta.is_file() or not summary.is_file():
            raise FileNotFoundError(f"missing sampled output for {run}")
        if json.loads(summary.read_text()).get("reads_selected") != 2000:
            raise RuntimeError(f"unexpected read count for {run}")
        selected.append({
            "panel": row["panel"], "environment": row["environment"],
            "bioproject": row["bioproject"], "biosample": row["biosample"], "run": run,
            "source_title": row["source_title"], "sample_title": row["sample_title"],
            "isolation_source": row["isolation_source"], "fasta_path": str(fasta),
            "selection_seed": args.seed,
        })
    selected.sort(key=lambda row: (
        row["panel"], ENVIRONMENTS.index(row["environment"]), row["bioproject"], row["biosample"]
    ))

    summary_rows = []
    for environment in (*ENVIRONMENTS, "TOTAL"):
        item: dict[str, object] = {"environment": environment}
        for panel in QUOTAS:
            available = [row for env in ENVIRONMENTS for row in groups[panel, env]
                         if environment == "TOTAL" or env == environment]
            picked = [row for row in selected_source if row["panel"] == panel and
                      (environment == "TOTAL" or row["environment"] == environment)]
            item[f"{panel}_available_biosamples"] = len(available)
            item[f"{panel}_available_bioprojects"] = len({row["bioproject"] for row in available})
            item[f"{panel}_selected_biosamples"] = len(picked)
            item[f"{panel}_selected_bioprojects"] = len({row["bioproject"] for row in picked})
        summary_rows.append(item)

    allocation = []
    for row in register:
        status = statuses[row["run"]]
        if row["run"] in selected_runs:
            decision, reason = "selected", "quota_selection"
        elif status["status"] == "ready":
            decision, reason = "eligible_unselected", "environment_panel_quota_reached"
        else:
            decision, reason = "excluded_unavailable", status["reason"]
        allocation.append({
            "panel": row["panel"], "environment": row["environment"],
            "bioproject": row["bioproject"], "biosample": row["biosample"],
            "run": row["run"], "decision": decision, "reason": reason,
        })

    out_dir = args.out_dir
    write_tsv(out_dir / "selected_biosamples.tsv", selected, SELECTED_FIELDS)
    write_tsv(out_dir / "summary.tsv", summary_rows,
              ["environment"] + [f"{panel}_{metric}" for panel in QUOTAS
                                 for metric in ("available_biosamples", "available_bioprojects",
                                                "selected_biosamples", "selected_bioprojects")])
    write_tsv(out_dir / "allocation.tsv", allocation,
              ["panel", "environment", "bioproject", "biosample", "run", "decision", "reason"])
    config = {
        "seed": args.seed,
        "quotas": QUOTAS,
        "algorithm": "SHA256-seeded project order; one BioSample per BioProject before repeats; SHA256-seeded sample order within project",
        "register_path": str(args.register.resolve()),
        "register_sha256": sha256(args.register),
        "processing_status_path": str(args.processing_status.resolve()),
        "processing_status_sha256": sha256(args.processing_status),
        "selected_biosamples": len(selected),
    }
    (out_dir / "selection_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (out_dir / "README.md").write_text(
        "# PacBio quota panel\n\n"
        "This is the requested main BioSample selection, with 20 per available cell "
        "except canonical soil (4), challenging freshwater (5), challenging wastewater "
        "(19), and canonical freshwater (0, no confirmed sample).\n\n"
        "Selection is deterministic with fixed non-date seed `42`. Within each "
        "panel/environment, the algorithm samples across different BioProjects "
        "before taking a second BioSample from a project; ties are ranked by SHA-256 "
        "of the seed and accession IDs. No outcome or model score is used.\n\n"
        "`selected_biosamples.tsv` contains the chosen BioSamples and FASTA paths. "
        "`summary.tsv` reports available and chosen counts; `allocation.tsv` records "
        "the disposition of all 305 register rows; `selection_config.json` freezes "
        "the seed, quotas, algorithm and source hashes. Rebuild with "
        "`python3 pacbio_validation/scripts/build_quota_panel.py`.\n"
    )
    print(f"Selected {len(selected)} BioSamples with seed {args.seed} under {out_dir}")


if __name__ == "__main__":
    main()
