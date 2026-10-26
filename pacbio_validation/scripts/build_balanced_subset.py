#!/usr/bin/env python3
"""Build a deterministic, BioProject-diverse balanced PacBio subset."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
REGISTER = BASE / "data/screen_20261005/final_confirmed_samples.tsv"
PROCESSING = BASE / "sampled_fragments/processing_status.tsv"
ENVIRONMENTS = ("freshwater", "gut", "marine", "soil", "wastewater")
PANEL_ENVIRONMENTS = {
    "canonical": ("gut", "marine", "soil", "wastewater"),
    "challenging": ENVIRONMENTS,
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def rank_key(seed: int, *parts: str) -> str:
    return hashlib.sha256("|".join((str(seed), *parts)).encode()).hexdigest()


def choose_project_diverse(rows: list[dict[str, str]], limit: int, seed: int,
                           panel: str, environment: str) -> list[dict[str, str]]:
    projects: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        projects[row["bioproject"]].append(row)
    order = sorted(projects, key=lambda project: (rank_key(seed, panel, environment, "project", project), project))
    for project in order:
        projects[project].sort(key=lambda row: (
            rank_key(seed, panel, environment, "sample", row["biosample"], row["run"]), row["biosample"],
        ))
    selected: list[dict[str, str]] = []
    depth = 0
    while len(selected) < limit:
        added = False
        for project in order:
            if depth < len(projects[project]):
                selected.append(projects[project][depth])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            raise RuntimeError(f"only {len(selected)} rows available for requested {limit}")
        depth += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, default=REGISTER)
    parser.add_argument("--processing-status", type=Path, default=PROCESSING)
    parser.add_argument("--out-dir", type=Path, default=BASE / "data/balanced_20261007")
    parser.add_argument("--seed", type=int, default=20261007)
    args = parser.parse_args()

    register = read_tsv(args.register)
    processing = read_tsv(args.processing_status)
    if len(register) != len(processing):
        raise RuntimeError("register and processing-status row counts differ")
    statuses = {row["run"]: row for row in processing}
    if len(statuses) != len(processing):
        raise RuntimeError("duplicate run in processing status")
    for row in register:
        status = statuses.get(row["run"])
        if status is None or any(status[k] != row[k] for k in ("panel", "environment", "bioproject", "biosample")):
            raise RuntimeError(f"processing-status mismatch for {row['run']}")

    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in register:
        if statuses[row["run"]]["status"] == "ready":
            groups[row["panel"], row["environment"]].append(row)
    targets = {}
    for panel, environments in PANEL_ENVIRONMENTS.items():
        if any(not groups[panel, environment] for environment in environments):
            raise RuntimeError(f"missing ready samples for planned {panel} environments")
        targets[panel] = min(len(groups[panel, environment]) for environment in environments)

    chosen_rows: list[dict[str, str]] = []
    selected_ids: set[str] = set()
    for panel, environments in PANEL_ENVIRONMENTS.items():
        for environment in environments:
            picked = choose_project_diverse(groups[panel, environment], targets[panel], args.seed, panel, environment)
            for row in picked:
                if row["biosample"] in selected_ids:
                    raise RuntimeError(f"BioSample selected twice: {row['biosample']}")
                selected_ids.add(row["biosample"])
                chosen_rows.append(row)

    selected = []
    for row in chosen_rows:
        run = row["run"]
        fasta = (BASE / "sampled_fragments" / f"{run}.fragments.fasta").resolve()
        if not fasta.is_file():
            raise FileNotFoundError(fasta)
        selected.append({
            "panel": row["panel"], "environment": row["environment"],
            "bioproject": row["bioproject"], "biosample": row["biosample"], "run": run,
            "source_title": row["source_title"], "sample_title": row["sample_title"],
            "isolation_source": row["isolation_source"], "fasta_path": str(fasta),
            "selection_seed": args.seed,
        })
    selected.sort(key=lambda row: (row["panel"], ENVIRONMENTS.index(row["environment"]), row["bioproject"], row["biosample"]))

    summary = []
    for environment in ENVIRONMENTS:
        item: dict[str, object] = {"environment": environment}
        for panel in PANEL_ENVIRONMENTS:
            available = groups[panel, environment]
            picked = [row for row in chosen_rows if row["panel"] == panel and row["environment"] == environment]
            item[f"{panel}_available_biosamples"] = len(available)
            item[f"{panel}_available_bioprojects"] = len({row["bioproject"] for row in available})
            item[f"{panel}_selected_biosamples"] = len(picked)
            item[f"{panel}_selected_bioprojects"] = len({row["bioproject"] for row in picked})
        summary.append(item)
    total: dict[str, object] = {"environment": "TOTAL"}
    for panel in PANEL_ENVIRONMENTS:
        available = [row for environment in ENVIRONMENTS for row in groups[panel, environment]]
        picked = [row for row in chosen_rows if row["panel"] == panel]
        total[f"{panel}_available_biosamples"] = len(available)
        total[f"{panel}_available_bioprojects"] = len({row["bioproject"] for row in available})
        total[f"{panel}_selected_biosamples"] = len(picked)
        total[f"{panel}_selected_bioprojects"] = len({row["bioproject"] for row in picked})
    summary.append(total)

    allocation = []
    full_ready = []
    for row in register:
        run = row["run"]
        status = statuses[run]["status"]
        if status == "ready":
            fasta = (BASE / "sampled_fragments" / f"{run}.fragments.fasta").resolve()
            if not fasta.is_file():
                raise FileNotFoundError(fasta)
            full_ready.append({
                "panel": row["panel"], "environment": row["environment"],
                "bioproject": row["bioproject"], "biosample": row["biosample"], "run": run,
                "source_title": row["source_title"], "sample_title": row["sample_title"],
                "isolation_source": row["isolation_source"], "fasta_path": str(fasta),
            })
        allocation.append({
            "panel": row["panel"], "environment": row["environment"],
            "bioproject": row["bioproject"], "biosample": row["biosample"], "run": run,
            "decision": "selected" if row["biosample"] in selected_ids else (
                "eligible_unselected" if status == "ready" else "excluded_unavailable"
            ),
            "reason": "" if status == "ready" else statuses[run]["reason"],
        })

    out_dir = args.out_dir
    full_ready.sort(key=lambda row: (row["panel"], ENVIRONMENTS.index(row["environment"]), row["bioproject"], row["biosample"]))
    write_tsv(out_dir / "full_ready_biosamples.tsv", full_ready,
              ["panel", "environment", "bioproject", "biosample", "run", "source_title",
               "sample_title", "isolation_source", "fasta_path"])
    full_summary = []
    for environment in (*ENVIRONMENTS, "TOTAL"):
        item: dict[str, object] = {"environment": environment}
        for panel in PANEL_ENVIRONMENTS:
            cell = [row for row in full_ready if row["panel"] == panel and
                    (environment == "TOTAL" or row["environment"] == environment)]
            item[f"{panel}_biosamples"] = len(cell)
            item[f"{panel}_bioprojects"] = len({row["bioproject"] for row in cell})
        full_summary.append(item)
    write_tsv(out_dir / "full_ready_summary.tsv", full_summary,
              ["environment", "canonical_biosamples", "canonical_bioprojects",
               "challenging_biosamples", "challenging_bioprojects"])
    write_tsv(out_dir / "selected_biosamples.tsv", selected,
              ["panel", "environment", "bioproject", "biosample", "run", "source_title",
               "sample_title", "isolation_source", "fasta_path", "selection_seed"])
    write_tsv(out_dir / "summary.tsv", summary,
              ["environment"] + [f"{panel}_{metric}" for panel in PANEL_ENVIRONMENTS
                                 for metric in ("available_biosamples", "available_bioprojects",
                                                "selected_biosamples", "selected_bioprojects")])
    write_tsv(out_dir / "allocation.tsv", allocation,
              ["panel", "environment", "bioproject", "biosample", "run", "decision", "reason"])
    methods = (
        "# Balanced PacBio BioSample subset\n\n"
        f"Seed: `{args.seed}`. Eligible input: `processing_status.tsv` rows marked `ready`.\n\n"
        "Balance is within each panel across its supported environments: canonical gut, marine, "
        "soil and wastewater have 4 BioSamples each; challenging freshwater, gut, marine, "
        "soil and wastewater have 5 each. Canonical freshwater is unavailable.\n\n"
        "Within each panel/environment, rank BioProjects by SHA-256 of the seed, panel, "
        "environment and project ID. Rank BioSamples similarly, take one per project before "
        "taking a second from any project, and continue round-robin until the target is met. "
        "This maximizes distinct BioProjects within each cell and makes ties reproducible. "
        "No external labels or model performance were used to choose samples.\n\n"
        "The unrestricted alternative is `full_ready_biosamples.tsv` (all 304 usable BioSamples); "
        "`full_ready_summary.tsv` gives its counts. Compare the four environments shared by "
        "both panels with environment-level macro averages, and report challenging freshwater "
        "separately. Do not treat the 41-sample strict subset as the only usable data.\n\n"
        "The current requested quota panel is in `../panel_20_per_environment/`. "
        "`selected_biosamples.tsv` here is the 41-sample strict equal-environment sensitivity "
        "subset; `summary.tsv` gives its counts; `allocation.tsv` records all 305 source rows.\n"
    )
    (out_dir / "README.md").write_text(methods)
    print(f"Wrote {len(selected)} selected BioSamples: canonical={targets['canonical']} per supported environment, "
          f"challenging={targets['challenging']} per environment, under {out_dir}")


if __name__ == "__main__":
    main()
