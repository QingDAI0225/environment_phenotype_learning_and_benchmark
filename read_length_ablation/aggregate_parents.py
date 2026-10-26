#!/usr/bin/env python3
"""Explicitly average child fragments within each 4-kb parent, then parents."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from common import LENGTHS, PACKAGE, WORK, core, fasta_path, feature_path, sha

sys.path.insert(0, str(PACKAGE / "read_length_ablation/dependencies"))
from precompute_sample import canonical_lookup, fasta_records, tnf  # noqa: E402

READ = re.compile(r"(?:^|\|)(read\d+)(?:\||$)")


def parent_ids(sample: str) -> list[str]:
    result = []
    for header, sequence in fasta_records(fasta_path(sample, 4000)):
        match = READ.search(header)
        if match is None or len(sequence) != 4000:
            raise RuntimeError(f"Invalid parent read: {sample}/{header}")
        result.append(match.group(1))
    if len(result) != 2000 or len(set(result)) != 2000:
        raise RuntimeError(f"Parent read set changed: {sample}")
    return result


def validate_child(record_id: str, parent: str, index: int, length: int) -> None:
    match = READ.search(record_id)
    if match is None or match.group(1) != parent:
        raise RuntimeError(f"Child-parent mismatch: {record_id}/{parent}")
    if length < 4000:
        tags = dict(part.split("=", 1) for part in record_id.split("|") if "=" in part)
        if (int(tags.get("segment", -1)) != index or int(tags.get("start", -1)) != index * length
                or int(tags.get("length", -1)) != length):
            raise RuntimeError(f"Child interval mismatch: {record_id}")


def save(method: str, sample: str, length: int, parent_matrix: np.ndarray,
         source_identity: dict) -> None:
    if parent_matrix.shape != (2000, 4096 if method == "evo2" else 136):
        raise RuntimeError("Wrong parent feature shape")
    vector = parent_matrix.mean(axis=0, dtype=np.float64).astype(np.float32)
    original = np.load(feature_path(method, length, sample), allow_pickle=False)
    difference = float(np.max(np.abs(vector - original)))
    if difference > 2e-6:
        raise RuntimeError(f"Hierarchical/flat mean mismatch: {sample}/{method}/{length}: {difference}")
    output = feature_path(f"{method}_parent", length, sample)
    matrix_path = WORK / "parent_means" / method / str(length) / f"{sample}.npy"
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(matrix_path.with_suffix(".tmp.npy"), parent_matrix)
    matrix_path.with_suffix(".tmp.npy").replace(matrix_path)
    np.save(output.with_suffix(".tmp.npy"), vector)
    output.with_suffix(".tmp.npy").replace(output)
    output.with_suffix(".json").write_text(json.dumps({
        "method": method, "length": length, "sample": sample,
        "n_parents": 2000, "children_per_parent": 4000 // length,
        "n_fragments": 8_000_000 // length, "total_bases": 8_000_000,
        "pooling": "child feature mean within parent; arithmetic mean across parents",
        "max_abs_difference_from_flat_mean": difference,
        "source_identity": source_identity,
        "parent_matrix": str(matrix_path), "parent_matrix_sha256": sha(matrix_path),
        "feature_sha256": sha(output),
    }, indent=2, sort_keys=True) + "\n")


def tnf_one(sample: str, length: int, ids: list[str], canonical: np.ndarray) -> None:
    source = fasta_path(sample, length)
    iterator = iter(fasta_records(source))
    children = 4000 // length
    parents = np.empty((2000, 136), dtype=np.float32)
    for parent_index, parent in enumerate(ids):
        total = np.zeros(136, dtype=np.float64)
        for child_index in range(children):
            header, sequence = next(iterator)
            validate_child(header, parent, child_index, length)
            if len(sequence) != length:
                raise RuntimeError(f"Wrong TNF child length: {header}")
            total += tnf(sequence, canonical)
        parents[parent_index] = (total / children).astype(np.float32)
    if next(iterator, None) is not None:
        raise RuntimeError(f"Extra TNF child records: {sample}/{length}")
    save("tnf", sample, length, parents, {"fasta_sha256": sha(source)})


def evo2_one(sample: str, length: int, ids: list[str]) -> None:
    packed = WORK / "packed_evo2" / str(length) / sample / "packed_sample_matrix"
    matrix_path = packed / "embeddings.npy"
    rows_path = packed / "rows.jsonl"
    complete_path = packed / "complete.json"
    matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    children = 4000 // length
    if matrix.shape != (2000 * children, 4096):
        raise RuntimeError(f"Wrong packed Evo2 matrix shape: {sample}/{length}")
    parents = np.empty((2000, 4096), dtype=np.float32)
    with rows_path.open() as rows_handle:
        for parent_index, parent in enumerate(ids):
            start = parent_index * children
            for child_index in range(children):
                row = json.loads(next(rows_handle))
                if int(row["row_idx"]) != start + child_index:
                    raise RuntimeError(f"Packed row index mismatch: {sample}/{length}")
                validate_child(row["record_id"], parent, child_index, length)
            block = np.asarray(matrix[start:start + children], dtype=np.float32)
            if not np.isfinite(block).all():
                raise RuntimeError(f"Non-finite packed vector: {sample}/{length}")
            norms = np.linalg.norm(block, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            parents[parent_index] = (block / norms).mean(axis=0, dtype=np.float64)
        if rows_handle.readline():
            raise RuntimeError(f"Extra packed row manifest: {sample}/{length}")
    save("evo2", sample, length, parents,
         {"packed_complete_sha256": sha(complete_path),
          "flat_feature_sha256": sha(feature_path("evo2", length, sample))})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("evo2", "tnf"), required=True)
    parser.add_argument("--sample", help="One BioSample; omit for all 150")
    parser.add_argument("--length", type=int, choices=LENGTHS,
                        help="One length; omit for all available lengths")
    args = parser.parse_args()
    if args.method == "evo2" and args.length == 4000:
        parser.error("4-kb Evo2 vectors are already parent-level; no aggregation needed")
    samples = [args.sample] if args.sample else [r["biosample_accession"] for r in core()]
    lengths = (args.length,) if args.length else ((250, 1000, 2000) if args.method == "evo2" else LENGTHS)
    canonical = canonical_lookup()[0] if args.method == "tnf" else None
    for i, sample in enumerate(samples, 1):
        ids = parent_ids(sample)
        for length in lengths:
            if args.method == "tnf":
                tnf_one(sample, length, ids, canonical)
            else:
                evo2_one(sample, length, ids)
        print(f"[{i}/{len(samples)}] {args.method} parent pooled {sample}", flush=True)


if __name__ == "__main__":
    main()
