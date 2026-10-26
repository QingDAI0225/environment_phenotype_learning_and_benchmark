"""Deterministic read-balanced nested BioProject planner."""
from __future__ import annotations
import hashlib
from collections import Counter, defaultdict
ENV_ORDER = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
DEPTH_GRID = ((70,30),(35,15),(20,10),(10,5))
SAMPLE_CAP=15
PROJECT_CAP=45
SEED=1729

def ranked(items: list[dict[str, str]], tag: str) -> list[dict[str, str]]:
    return sorted(items, key=lambda row: hashlib.sha256(
        f"{SEED}|{tag}|{row['biosample_accession']}|{row['read_id']}".encode()
    ).digest())

def capped_round_robin(items: list[dict[str, str]], n: int, tag: str) -> list[dict[str, str]] | None:
    by_project: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in items:
        by_project[row["source_bioproject_accession"]].append(row)
    project_order = sorted(by_project, key=lambda value: hashlib.sha256(f"{SEED}|{tag}|{value}".encode()).digest())
    buckets = {project: ranked(by_project[project], tag) for project in project_order}
    cursor = {project: 0 for project in project_order}
    project_counts: Counter[str] = Counter()
    sample_counts: Counter[str] = Counter()
    chosen = []
    while len(chosen) < n:
        progress = False
        for project in project_order:
            if project_counts[project] >= PROJECT_CAP:
                continue
            bucket = buckets[project]
            while cursor[project] < len(bucket):
                row = bucket[cursor[project]]
                cursor[project] += 1
                if sample_counts[row["biosample_accession"]] >= SAMPLE_CAP:
                    continue
                chosen.append(row)
                project_counts[project] += 1
                sample_counts[row["biosample_accession"]] += 1
                progress = True
                break
            if len(chosen) == n:
                return chosen
        if not progress:
            return None
    return chosen

def inner_options(train: list[dict[str, str]], tag: str) -> list[tuple[list[dict[str, str]], list[dict[str, str]]]] | None:
    counts = Counter(row["source_bioproject_accession"] for row in train)
    projects = sorted((project for project, count in counts.items() if count >= 3),
                      key=lambda project: (-counts[project], project))
    if len(projects) < 2:
        return None
    choices = []
    for index in range(2):
        validation_project = projects[index % len(projects)]
        validation_pool = [row for row in train if row["source_bioproject_accession"] == validation_project]
        training_pool = [row for row in train if row["source_bioproject_accession"] != validation_project]
        validation = capped_round_robin(validation_pool, max(3, min(5, len(validation_pool))), f"{tag}|inner{index}|val")
        training = capped_round_robin(training_pool, max(3, min(10, len(training_pool))), f"{tag}|inner{index}|train")
        if validation is None or training is None:
            return None
        choices.append((training, validation))
    return choices

def candidate_options(panel: list[dict[str, str]], train_n: int, test_n: int, tag: str) -> list[dict[str, object]]:
    projects = sorted({row["source_bioproject_accession"] for row in panel})
    result = []
    for test_project in projects:
        test_pool = [row for row in panel if row["source_bioproject_accession"] == test_project]
        train_pool = [row for row in panel if row["source_bioproject_accession"] != test_project]
        counts = Counter(row["source_bioproject_accession"] for row in train_pool)
        ranked_projects = sorted(counts, key=lambda project: (-counts[project], project))
        selected_projects = set(ranked_projects[:4 if train_n >= 70 else 3])
        train_pool = [row for row in train_pool if row["source_bioproject_accession"] in selected_projects]
        test = capped_round_robin(test_pool, test_n, f"{tag}|{test_project}|test")
        train = capped_round_robin(train_pool, train_n, f"{tag}|{test_project}|train")
        if test is None or train is None:
            continue
        inner = inner_options(train, f"{tag}|{test_project}")
        if inner is None:
            continue
        result.append({"test_project": test_project, "train": train, "test": test, "inner": inner})
    return sorted(result, key=lambda value: hashlib.sha256(f"{SEED}|{tag}|{value['test_project']}".encode()).digest())
