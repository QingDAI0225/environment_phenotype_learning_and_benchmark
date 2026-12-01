#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import io
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


PROJECTS_PER_ENV = 6
BIOSAMPLES_PER_PROJECT = 5
COMBOS = [
    ("blocks20_mlp_l3", "frag2000_reads5000", "embedding_path_l20_frag2000", "L20", "2kb", 5000),
    ("blocks20_mlp_l3", "frag4000_reads2000", "embedding_path_l20_frag4000", "L20", "4kb", 2000),
    ("blocks27_mlp_l3", "frag2000_reads5000", "embedding_path_l27_frag2000", "L27", "2kb", 5000),
    ("blocks27_mlp_l3", "frag4000_reads2000", "embedding_path_l27_frag4000", "L27", "4kb", 2000),
    ("blocks20_27_concat_mlp_l3", "frag2000_reads5000", "", "L20+L27", "2kb", 5000),
    ("blocks20_27_concat_mlp_l3", "frag4000_reads2000", "", "L20+L27", "4kb", 2000),
]
COMBO_BY_KEY = {
    (layer_dir, frag_dir): (layer_dir, frag_dir, path_column, layer_label, fragment_label, reads_per_biosample)
    for layer_dir, frag_dir, path_column, layer_label, fragment_label, reads_per_biosample in COMBOS
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = []
        for raw_row in reader:
            row = {}
            for key, value in raw_row.items():
                clean_key = key.rstrip("\r") if key is not None else key
                clean_value = value.rstrip("\r") if isinstance(value, str) else value
                row[clean_key] = clean_value
            rows.append(row)
        return rows


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def shift0_files(run_dir: Path, layer_label: str) -> list[Path]:
    run_dir = Path(os.environ.get("BENCHMARK_WORKSPACE", ".")) / run_dir
    layer_num = "20" if layer_label == "L20" else "27"
    suffix = f"_shift0_blocks.{layer_num}.mlp.l3.npy"
    return sorted(run_dir.glob(f"*{suffix}"))


def shift0_rc_files(run_dir: Path, layer_label: str) -> list[Path]:
    layer_num = "20" if layer_label == "L20" else "27"
    shift0_suffix = f"_shift0_blocks.{layer_num}.mlp.l3.npy"
    rc_suffix = f"_shift0_rc_blocks.{layer_num}.mlp.l3.npy"
    return sorted(list(run_dir.glob(f"*{shift0_suffix}")) + list(run_dir.glob(f"*{rc_suffix}")))


def rc_only_files(run_dir: Path, layer_label: str) -> list[Path]:
    layer_num = "20" if layer_label == "L20" else "27"
    rc_suffix = f"_shift0_rc_blocks.{layer_num}.mlp.l3.npy"
    return sorted(run_dir.glob(f"*{rc_suffix}"))


def parse_read_id(path: Path) -> str:
    match = re.search(r"_(read\d+)_orig_len_", path.name)
    return match.group(1) if match else path.stem


def normalize_embedding(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False).ravel()
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def selected_combos(combo_filters: list[str]) -> list[tuple[str, str, str, str, str, int]]:
    if not combo_filters:
        return COMBOS
    selected = []
    for combo_filter in combo_filters:
        try:
            layer_dir, frag_dir = combo_filter.split(":", 1)
        except ValueError as exc:
            raise RuntimeError(f"Invalid --combo value {combo_filter!r}; expected layer_dir:frag_dir") from exc
        key = (layer_dir, frag_dir)
        if key not in COMBO_BY_KEY:
            available = [f"{a}:{b}" for a, b in COMBO_BY_KEY]
            raise RuntimeError(f"Unknown combo {combo_filter!r}; available: {available}")
        selected.append(COMBO_BY_KEY[key])
    return selected


def load_core_rows(run_index: Path) -> list[dict[str, str]]:
    rows = [row for row in read_tsv(run_index) if row["dataset"] == "core" and row["run_accession"]]
    by_env: dict[str, set[str]] = defaultdict(set)
    by_project: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        env = row["environment"]
        project = row["benchmark_project_id"]
        by_env[env].add(project)
        by_project[(env, project)] += 1
    bad_envs = {env: sorted(projects) for env, projects in by_env.items() if len(projects) != PROJECTS_PER_ENV}
    if bad_envs:
        raise RuntimeError(f"Expected {PROJECTS_PER_ENV} core benchmark projects per environment, got {bad_envs}")
    bad_projects = {
        f"{env}:{project}": count
        for (env, project), count in sorted(by_project.items())
        if count != BIOSAMPLES_PER_PROJECT
    }
    if bad_projects:
        raise RuntimeError(
            f"Expected {BIOSAMPLES_PER_PROJECT} biosamples per core benchmark project, got {bad_projects}"
        )
    return rows


def load_outer_layout_rows(outer_layout: Path) -> list[dict[str, str]]:
    rows = read_tsv(outer_layout)
    norm_rows: list[dict[str, str]] = []
    for row in rows:
        norm_row = dict(row)
        if "bioproject_accession" in norm_row and "source_bioproject_accession" not in norm_row:
            norm_row["source_bioproject_accession"] = norm_row["bioproject_accession"]
        norm_rows.append(norm_row)
    return norm_rows


def load_matrix_and_metadata(
    rows: list[dict[str, str]],
    path_column: str,
    layer_label: str,
    reads_per_biosample: int,
    seed: int,
    embedding_mode: str,
    embedding_asset_identities: dict[str, dict[str, object]] | None = None,
) -> tuple[np.ndarray, list[dict[str, str]], list[dict[str, str]]]:
    rng = np.random.default_rng(seed)
    arrays: list[np.ndarray] = []
    meta_rows: list[dict[str, str]] = []
    biosample_rows: list[dict[str, str]] = []
    for row in sorted(rows, key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"])):
        run_dir = Path(row[path_column])
        if embedding_mode == "shift0":
            files = shift0_files(run_dir, layer_label)
        elif embedding_mode == "rc_only":
            files = rc_only_files(run_dir, layer_label)
        else:
            files = shift0_rc_files(run_dir, layer_label)
        if len(files) < reads_per_biosample:
            raise RuntimeError(
                f"{row['run_accession']} has {len(files)} {embedding_mode} files in {run_dir}, expected {reads_per_biosample}"
            )
        biosample_rows.append(
            {
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "source_bioproject_accession": row["source_bioproject_accession"],
                "biosample_accession": row["biosample_accession"],
                "run_accession": row["run_accession"],
            }
        )
        chosen_idx = rng.choice(len(files), size=reads_per_biosample, replace=False)
        for idx in sorted(int(i) for i in chosen_idx):
            path = files[idx]
            if embedding_asset_identities is None:
                arr = np.load(path)
            else:
                identity = embedding_asset_identities.get(str(path.resolve()))
                if identity is None:
                    raise RuntimeError(f"Embedding is absent from the bound asset manifest: {path}")
                payload = path.read_bytes()
                observed_sha = hashlib.sha256(payload).hexdigest()
                if len(payload) != int(identity["size"]) or observed_sha != identity["sha256"]:
                    raise RuntimeError(f"Embedding asset identity mismatch: {path}")
                arr = np.load(io.BytesIO(payload), allow_pickle=False)
            arr = arr.astype(np.float32, copy=False).ravel()
            arrays.append(arr)
            meta_rows.append(
                {
                    "environment": row["environment"],
                    "benchmark_project_id": row["benchmark_project_id"],
                    "source_bioproject_accession": row["source_bioproject_accession"],
                    "biosample_accession": row["biosample_accession"],
                    "run_accession": row["run_accession"],
                    "read_id": parse_read_id(path),
                    "embedding_path": str(path),
                }
            )
    matrix = np.vstack(arrays).astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    matrix /= norms
    return matrix, meta_rows, biosample_rows


def load_minmax_matrix_and_metadata(
    rows: list[dict[str, str]],
    path_column: str,
    layer_label: str,
    reads_per_biosample: int,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, str]], list[dict[str, str]]]:
    rng = np.random.default_rng(seed)
    arrays: list[np.ndarray] = []
    meta_rows: list[dict[str, str]] = []
    biosample_rows: list[dict[str, str]] = []
    for row in sorted(rows, key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"])):
        run_dir = Path(row[path_column])
        shift0 = {parse_read_id(path): path for path in shift0_files(run_dir, layer_label)}
        shift0_rc = {
            parse_read_id(path): path
            for path in shift0_rc_files(run_dir, layer_label)
            if "_shift0_rc_" in path.name
        }
        paired_ids = sorted(set(shift0) & set(shift0_rc))
        if len(paired_ids) < reads_per_biosample:
            raise RuntimeError(
                f"{row['run_accession']} has only {len(paired_ids)} paired shift0/rc reads in {run_dir}, "
                f"expected {reads_per_biosample}"
            )
        biosample_rows.append(
            {
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "source_bioproject_accession": row["source_bioproject_accession"],
                "biosample_accession": row["biosample_accession"],
                "run_accession": row["run_accession"],
            }
        )
        chosen_idx = rng.choice(len(paired_ids), size=reads_per_biosample, replace=False)
        for idx in sorted(int(i) for i in chosen_idx):
            read_id = paired_ids[idx]
            forward = normalize_embedding(np.load(shift0[read_id]))
            rc = normalize_embedding(np.load(shift0_rc[read_id]))
            merged = np.concatenate([np.minimum(forward, rc), np.maximum(forward, rc)]).astype(np.float32, copy=False)
            arrays.append(merged)
            meta_rows.append(
                {
                    "environment": row["environment"],
                    "benchmark_project_id": row["benchmark_project_id"],
                    "source_bioproject_accession": row["source_bioproject_accession"],
                    "biosample_accession": row["biosample_accession"],
                    "run_accession": row["run_accession"],
                    "read_id": read_id,
                    "embedding_path": f"{shift0[read_id]}|{shift0_rc[read_id]}",
                }
            )
    matrix = np.vstack(arrays).astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    matrix /= norms
    return matrix, meta_rows, biosample_rows


def abundance_by_biosample(labels: np.ndarray, meta_rows: list[dict[str, str]], k: int) -> tuple[np.ndarray, list[dict[str, str]]]:
    sample_meta: dict[str, dict[str, str]] = {}
    counts: dict[str, Counter[int]] = defaultdict(Counter)
    for label, row in zip(labels.tolist(), meta_rows, strict=True):
        biosample = row["biosample_accession"]
        sample_meta.setdefault(
            biosample,
            {
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "source_bioproject_accession": row["source_bioproject_accession"],
                "biosample_accession": biosample,
                "run_accession": row["run_accession"],
            },
        )
        counts[biosample][int(label)] += 1
    sample_rows = sorted(
        sample_meta.values(),
        key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]),
    )
    x = np.zeros((len(sample_rows), k), dtype=np.float64)
    for i, row in enumerate(sample_rows):
        total = sum(counts[row["biosample_accession"]].values())
        for cluster, count in counts[row["biosample_accession"]].items():
            x[i, cluster] = count / total
    return x, sample_rows


def make_folds(sample_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    projects_by_env: dict[str, list[str]] = defaultdict(list)
    for row in sample_rows:
        projects_by_env[row["environment"]].append(row["benchmark_project_id"])
    project_lists = {env: sorted(set(projects)) for env, projects in projects_by_env.items()}
    for env, projects in project_lists.items():
        if len(projects) != PROJECTS_PER_ENV:
            raise RuntimeError(f"{env} has {len(projects)} projects, expected {PROJECTS_PER_ENV}: {projects}")
    folds: list[dict[str, object]] = []
    for fold_idx in range(PROJECTS_PER_ENV):
        heldout = {env: project_lists[env][fold_idx] for env in sorted(project_lists)}
        train_idx = []
        test_idx = []
        for i, row in enumerate(sample_rows):
            if row["benchmark_project_id"] == heldout[row["environment"]]:
                test_idx.append(i)
            else:
                train_idx.append(i)
        folds.append(
            {
                "fold": fold_idx + 1,
                "heldout": heldout,
                "train_idx": np.array(train_idx),
                "test_idx": np.array(test_idx),
            }
        )
    return folds


def chunk_indices_by_biosamples(meta_rows: list[dict[str, str]], biosamples: set[str]) -> np.ndarray:
    return np.array(
        [idx for idx, row in enumerate(meta_rows) if row["biosample_accession"] in biosamples],
        dtype=np.int64,
    )


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std
