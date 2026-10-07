#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


K_VALUES = (5, 10, 20, 50, 100, 300, 500, 1000, 1500)
REPLICATES = tuple(range(1, 11))
READ_RE = re.compile(r"^read(\d+)$")
FILE_READ_RE = re.compile(r"_(read\d+)_orig_len_")
EMPTY = np.iinfo(np.uint16).max


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-samples", required=True)
    parser.add_argument("--run-index", required=True)
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    packed_samples = Path(args.packed_samples).resolve()
    run_index = Path(args.run_index).resolve()
    manifests = [Path(path).resolve() for path in args.manifest]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "subset_indices.npz"
    complete_path = out_dir / "COMPLETE.json"
    identity = {
        "schema_version": 1,
        "packed_samples": {"path": str(packed_samples), "sha256": sha256_file(packed_samples)},
        "run_index": {"path": str(run_index), "sha256": sha256_file(run_index)},
        "manifests": [
            {"path": str(path), "sha256": sha256_file(path)} for path in manifests
        ],
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
        "k_values": list(K_VALUES),
        "replicates": list(REPLICATES),
    }
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text())
        if complete.get("identity") != identity:
            raise RuntimeError(f"Immutable subset identity mismatch: {complete_path}")
        if sha256_file(output_path) != complete["artifact_sha256"]:
            raise RuntimeError(f"Subset artifact hash mismatch: {output_path}")
        print(f"[SKIP] verified {complete_path}")
        return

    sample_rows = read_tsv(packed_samples)
    sample_ids = [row["biosample_accession"] for row in sample_rows]
    if len(sample_ids) != 150 or len(set(sample_ids)) != 150:
        raise RuntimeError("Expected 150 unique packed samples")
    if any(int(row["source_read_count"]) != 2000 for row in sample_rows):
        raise RuntimeError("Exact readNNN mapping requires 2,000 source reads per sample")
    sample_index = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    source_rows = {
        row["biosample_accession"]: row
        for row in read_tsv(run_index)
        if row.get("dataset") == "core" and row.get("biosample_accession") in sample_index
    }
    if set(source_rows) != set(sample_ids):
        raise RuntimeError("Run index and packed sample panel differ")
    read_offsets: dict[str, dict[str, int]] = {}
    for packed_row in sample_rows:
        sample_id = packed_row["biosample_accession"]
        embedding_dir = Path(source_rows[sample_id]["embedding_path_l20_frag4000"])
        files = sorted(embedding_dir.glob("*_shift0_blocks.20.mlp.l3.npy"))
        if len(files) != 2000:
            raise RuntimeError(f"Expected 2,000 source embeddings for {sample_id}, saw {len(files)}")
        observed_hash = hashlib.sha256("\n".join(path.name for path in files).encode()).hexdigest()
        if observed_hash != packed_row["selected_read_files_sha256"]:
            raise RuntimeError(f"Packed row-order hash mismatch for {sample_id}")
        mapping: dict[str, int] = {}
        for offset, path in enumerate(files):
            match = FILE_READ_RE.search(path.name)
            if match is None or match.group(1) in mapping:
                raise RuntimeError(f"Cannot uniquely map packed embedding filename: {path}")
            mapping[match.group(1)] = offset
        read_offsets[sample_id] = mapping
    conditions = [(k, replicate) for k in K_VALUES for replicate in REPLICATES]
    condition_index = {value: index for index, value in enumerate(conditions)}
    indices = np.full(
        (len(conditions), len(sample_ids), max(K_VALUES)), EMPTY, dtype=np.uint16
    )
    counts = np.zeros((len(conditions), len(sample_ids)), dtype=np.uint16)

    for manifest in manifests:
        with manifest.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                condition = (int(row["chunk_count"]), int(row["replicate_id"]))
                if condition not in condition_index:
                    continue
                if row["biosample_accession"] not in sample_index:
                    raise RuntimeError(f"Unknown sample in {manifest}: {row['biosample_accession']}")
                match = READ_RE.fullmatch(row["read_id"])
                if match is None:
                    raise RuntimeError(f"Invalid read ID in {manifest}: {row['read_id']}")
                try:
                    read_index = read_offsets[row["biosample_accession"]][row["read_id"]]
                except KeyError as exc:
                    raise RuntimeError(
                        f"Read ID absent from packed universe: {row['biosample_accession']} {row['read_id']}"
                    ) from exc
                cidx = condition_index[condition]
                sidx = sample_index[row["biosample_accession"]]
                position = int(counts[cidx, sidx])
                if position >= condition[0]:
                    raise RuntimeError(f"Too many reads for {condition} {row['biosample_accession']}")
                indices[cidx, sidx, position] = read_index
                counts[cidx, sidx] += 1

    for cidx, (k, replicate) in enumerate(conditions):
        bad = np.flatnonzero(counts[cidx] != k)
        if len(bad):
            raise RuntimeError(
                f"Incomplete frozen subset k={k} replicate={replicate}: "
                f"{[sample_ids[index] for index in bad[:10]]}"
            )
        for sidx in range(len(sample_ids)):
            values = indices[cidx, sidx, :k]
            if len(np.unique(values)) != k:
                raise RuntimeError(
                    f"Duplicate reads in k={k} replicate={replicate} sample={sample_ids[sidx]}"
                )

    temporary = output_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            sample_ids=np.asarray(sample_ids),
            chunk_counts=np.asarray([value[0] for value in conditions], dtype=np.int16),
            replicate_ids=np.asarray([value[1] for value in conditions], dtype=np.int8),
            counts=counts,
            indices=indices,
        )
    temporary.replace(output_path)
    complete = {
        "identity": identity,
        "artifact": str(output_path),
        "artifact_sha256": sha256_file(output_path),
        "n_samples": len(sample_ids),
        "n_conditions": len(conditions),
    }
    temporary_complete = complete_path.with_suffix(".json.tmp")
    temporary_complete.write_text(json.dumps(complete, indent=2, sort_keys=True) + "\n")
    temporary_complete.replace(complete_path)
    print(json.dumps(complete, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
