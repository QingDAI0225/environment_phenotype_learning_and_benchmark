#!/usr/bin/env python3
"""Sample BioProjects and BioSamples in seeded order."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ("freshwater", "gut", "marine", "soil", "wastewater")
QUOTAS = {
    "typical": {"freshwater": 0, "gut": 20, "marine": 20, "soil": 4, "wastewater": 20},
    "challenging": {"freshwater": 5, "gut": 20, "marine": 20, "soil": 20, "wastewater": 19},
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
    namespace = {"typical": "canonical", "challenging": "challenging"}[panel]
    order = sorted(projects, key=lambda project: (rank_key(seed, namespace, environment, "project", project), project))
    for project in order:
        projects[project].sort(key=lambda row: (
            rank_key(seed, namespace, environment, "sample", row["biosample"], row["run"]), row["biosample"],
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
