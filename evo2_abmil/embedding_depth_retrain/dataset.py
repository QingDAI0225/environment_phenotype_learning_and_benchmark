"""Frozen read-ID and embedding loading for depth-specific Evo2 ABMIL."""
from __future__ import annotations

import csv
import os
import hashlib
import io
from pathlib import Path

import numpy as np

from method_benchmark_common import parse_read_id, shift0_files


def read_subsets(path: Path, depth: int, samples: set[str]) -> dict[tuple[int, str], set[str]]:
    subsets: dict[tuple[int, str], set[str]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["chunk_count"]) != depth or row["biosample_accession"] not in samples:
                continue
            key = (int(row["replicate_id"]), row["biosample_accession"])
            subsets.setdefault(key, set()).add(row["read_id"])
    for sample in samples:
        for replicate in range(1, 11):
            if len(subsets.get((replicate, sample), ())) != depth:
                raise RuntimeError(f"Incomplete read subset: {sample}, depth={depth}, replicate={replicate}")
    return subsets


def file_map(core_rows: dict[str, dict[str, str]], required: dict[str, set[str]]) -> dict[str, dict[str, Path]]:
    output = {}
    for sample, read_ids in required.items():
        run_dir = (Path(os.environ.get("BENCHMARK_WORKSPACE", ".")) / core_rows[sample]["embedding_path_l20_frag4000"]).resolve()
        files = shift0_files(run_dir, "L20")
        if len(files) != 2000:
            raise RuntimeError(f"Expected 2000 embeddings for {sample}, observed {len(files)}")
        indexed = {parse_read_id(path): path for path in files}
        if len(indexed) != 2000 or not read_ids <= indexed.keys():
            raise RuntimeError(f"Frozen read IDs do not match the Evo2 corpus for {sample}")
        output[sample] = {read_id: indexed[read_id] for read_id in read_ids}
    return output


def asset_identities(path: Path, required: set[Path]) -> dict[Path, tuple[int, str]]:
    output = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            candidate = Path(row["embedding_path"])
            if candidate in required:
                output[candidate] = (int(row["size"]), row["sha256"])
    if set(output) != required:
        raise RuntimeError(f"Missing {len(required - set(output))} bound embedding assets")
    return output


def load_bags(paths: dict[str, dict[str, Path]], identities: dict[Path, tuple[int, str]],
              normalize: bool = True) -> dict[str, dict[str, np.ndarray]]:
    bags = {}
    for sample, read_paths in sorted(paths.items()):
        bag = {}
        for read_id, path in sorted(read_paths.items()):
            payload = path.read_bytes()
            size, digest = identities[path]
            if len(payload) != size or hashlib.sha256(payload).hexdigest() != digest:
                raise RuntimeError(f"Changed embedding asset: {path}")
            vector = np.load(io.BytesIO(payload), allow_pickle=False).astype(np.float32).ravel()
            if vector.shape != (4096,) or not np.isfinite(vector).all():
                raise RuntimeError(f"Invalid Evo2 vector: {path}")
            if normalize:
                norm = float(np.linalg.norm(vector))
                vector = vector / norm if norm > 0 else vector
            bag[read_id] = vector
        bags[sample] = bag
    return bags


def ordered_matrix(bags: dict[str, dict[str, np.ndarray]], sample_ids: list[str],
                   normalize: bool = False) -> tuple[np.ndarray, dict[str, slice]]:
    pieces = []
    locations = {}
    start = 0
    for sample in sample_ids:
        ids = sorted(bags[sample])
        block = np.stack([bags[sample][read_id] for read_id in ids])
        pieces.append(block)
        locations[sample] = slice(start, start + len(ids))
        start += len(ids)
    matrix = np.concatenate(pieces, axis=0).astype(np.float32, copy=False)
    if normalize:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        matrix /= norms
    return matrix, locations
