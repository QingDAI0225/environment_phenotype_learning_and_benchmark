#!/usr/bin/env python3
"""Freeze project-disjoint outer/inner splits for the within-taxon probes."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "embedding_results/method_benchmark_data_20260503/analyses"
OUT = BASE / "within_kraken_taxon_project_nested_v1"
SOURCES = {
    "panel": BASE / "within_kraken_taxon_panel_v2",
    "broad": BASE / "within_kraken_genus_broad_v1",
}
ENV_ORDER = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
DEPTH_GRID = ((70, 30), (35, 15), (20, 10), (10, 5))
SAMPLE_CAP = 15
PROJECT_CAP = 45
SEED = 1729


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def key(row: dict[str, str]) -> tuple[str, str]:
    return row["biosample_accession"], row["read_id"]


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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pool_rows: list[dict[str, str]] = []
    input_hashes = {}
    for cohort, source in SOURCES.items():
        plan_path = source / "split_plan.tsv"
        index_path = source / "feature_index.tsv"
        evo_path = source / "evo2_l2.npy"
        tnf_path = source / "tnf_canonical_4mer.npy"
        input_hashes[cohort] = {path.name: sha(path) for path in (plan_path, index_path, evo_path, tnf_path)}
        feature_index = {key(row): int(row["feature_row"]) for row in read(index_path)}
        unique: dict[tuple[str, str, str], dict[str, str]] = {}
        for row in read(plan_path):
            unique.setdefault((row["taxid"], *key(row)), row)
        for row in unique.values():
            if key(row) not in feature_index:
                raise RuntimeError(f"Missing source feature: {cohort} {key(row)}")
            pool_rows.append({"cohort": cohort, "taxid": row["taxid"], "taxon_name": row["taxon_name"],
                              "mode": row["mode"], "environment": row["environment"],
                              "source_bioproject_accession": row["source_bioproject_accession"],
                              "biosample_accession": row["biosample_accession"], "read_id": row["read_id"],
                              "feature_row": str(feature_index[key(row)])})
    sample_projects: dict[str, set[str]] = defaultdict(set)
    taxon_pools: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in pool_rows:
        sample_projects[row["biosample_accession"]].add(row["source_bioproject_accession"])
        taxon_pools[(row["cohort"], row["taxid"])].append(row)
    if any(len(projects) != 1 for projects in sample_projects.values()):
        raise RuntimeError("A BioSample maps to multiple projects; cannot guarantee both holdouts")

    outer_rows: list[dict[str, object]] = []
    inner_rows: list[dict[str, object]] = []
    depth_rows: list[dict[str, object]] = []
    for (cohort, taxid), pool in sorted(taxon_pools.items()):
        by_env: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in pool:
            by_env[row["environment"]].append(row)
        selected = None
        for train_n, test_n in DEPTH_GRID:
            options = {env: candidate_options(rows, train_n, test_n, f"{cohort}|{taxid}|{env}|{train_n}|{test_n}")
                       for env, rows in by_env.items()}
            eligible = {env: choices for env, choices in options.items() if len(choices) >= 3}
            if len(eligible) >= 3:
                selected = train_n, test_n, eligible
                break
        if selected is None:
            raise RuntimeError(f"No nested project-held-out design with >=3 environments: {cohort}/{taxid}")
        train_n, test_n, options = selected
        n_outer = min(10, *(len(choices) for choices in options.values()))
        name = pool[0]["taxon_name"]
        depth_rows.append({"cohort": cohort, "taxid": taxid, "taxon_name": name, "mode": pool[0]["mode"],
                           "n_environments": len(options), "environments": ",".join(sorted(options, key=ENV_ORDER.index)),
                           "train_reads_per_environment": train_n, "test_reads_per_environment": test_n,
                           "n_outer_splits": n_outer, "n_inner_splits": 2})
        for split in range(1, n_outer + 1):
            for env, choices in sorted(options.items(), key=lambda value: ENV_ORDER.index(value[0])):
                choice = choices[split - 1]
                for role in ("train", "test"):
                    for row in choice[role]:
                        outer_rows.append({"cohort": cohort, "taxid": taxid, "taxon_name": name,
                                           "mode": row["mode"], "split": split, "role": role,
                                           "environment": env, "source_bioproject_accession": row["source_bioproject_accession"],
                                           "biosample_accession": row["biosample_accession"], "read_id": row["read_id"],
                                           "feature_row": row["feature_row"]})
                for inner_index, (inner_train, inner_valid) in enumerate(choice["inner"], 1):
                    for role, records in (("train", inner_train), ("validation", inner_valid)):
                        for row in records:
                            inner_rows.append({"cohort": cohort, "taxid": taxid, "split": split,
                                               "inner_split": inner_index, "role": role,
                                               "environment": env, "source_bioproject_accession": row["source_bioproject_accession"],
                                               "biosample_accession": row["biosample_accession"], "read_id": row["read_id"],
                                               "feature_row": row["feature_row"]})

    write(OUT / "candidate_read_pool.tsv", pool_rows)
    write(OUT / "outer_plan.tsv", outer_rows)
    write(OUT / "inner_plan.tsv", inner_rows)
    write(OUT / "depth_plan.tsv", depth_rows)
    # Fail closed on any project, sample, or read overlap in both nested layers.
    for table, fields, role_a, role_b in ((outer_rows, ("cohort", "taxid", "split"), "train", "test"),
                                         (inner_rows, ("cohort", "taxid", "split", "inner_split"), "train", "validation")):
        groups = defaultdict(lambda: {role_a: [], role_b: []})
        for row in table:
            groups[tuple(row[field] for field in fields)][row["role"]].append(row)
        for group, roles in groups.items():
            for field in ("source_bioproject_accession", "biosample_accession"):
                if {row[field] for row in roles[role_a]} & {row[field] for row in roles[role_b]}:
                    raise RuntimeError(f"{field} leakage in {group}")
    report = {"complete": True, "seed": SEED, "n_taxa": len(depth_rows), "n_outer_blocks": len({(row["cohort"], row["taxid"], row["split"]) for row in outer_rows}),
              "n_inner_blocks": len({(row["cohort"], row["taxid"], row["split"], row["inner_split"]) for row in inner_rows}),
              "candidate_pool_is_outcome_blind": True, "source_feature_hashes": input_hashes,
              "outputs": {name: sha(OUT / name) for name in ("candidate_read_pool.tsv", "outer_plan.tsv", "inner_plan.tsv", "depth_plan.tsv")}}
    (OUT / "PREPARE_COMPLETE.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"n_taxa": report["n_taxa"], "n_outer_blocks": report["n_outer_blocks"],
                      "n_inner_blocks": report["n_inner_blocks"]}))


if __name__ == "__main__":
    main()
