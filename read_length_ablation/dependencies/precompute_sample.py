#!/usr/bin/env python3
"""Build strand-invariant tetranucleotide frequencies for one core sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from itertools import product
from pathlib import Path

import numpy as np


DNA = "ACGT"
READ_RE = re.compile(r"(?:^|\|)(read\d+)(?:\||$)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_lookup() -> tuple[np.ndarray, tuple[str, ...]]:
    kmers = ["".join(value) for value in product(DNA, repeat=4)]
    complement = str.maketrans("ACGT", "TGCA")
    canonical = sorted({min(kmer, kmer.translate(complement)[::-1]) for kmer in kmers})
    index = {kmer: position for position, kmer in enumerate(canonical)}
    lookup = np.empty(256, dtype=np.int16)
    for code, kmer in enumerate(kmers):
        reverse = kmer.translate(complement)[::-1]
        lookup[code] = index[min(kmer, reverse)]
    if len(canonical) != 136:
        raise RuntimeError(f"Expected 136 canonical tetranucleotides, observed {len(canonical)}")
    return lookup, tuple(canonical)


def fasta_records(path: Path):
    header = None
    sequence: list[str] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(sequence)
                header = line[1:]
                sequence = []
            elif line:
                sequence.append(line.upper())
    if header is not None:
        yield header, "".join(sequence)


def tnf(sequence: str, canonical: np.ndarray) -> np.ndarray:
    byte_lookup = np.full(256, 255, dtype=np.uint16)
    for index, base in enumerate(b"ACGT"):
        byte_lookup[base] = index
    values = byte_lookup[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]
    if len(values) < 4:
        return np.zeros(136, dtype=np.float32)
    valid = (
        (values[:-3] < 4) & (values[1:-2] < 4)
        & (values[2:-1] < 4) & (values[3:] < 4)
    )
    codes = (
        values[:-3] * 64 + values[1:-2] * 16
        + values[2:-1] * 4 + values[3:]
    )
    counts = np.bincount(canonical[codes[valid]], minlength=136).astype(np.float32)
    total = float(counts.sum())
    if total:
        counts /= total
    norm = float(np.linalg.norm(counts))
    if norm:
        counts /= norm
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--fasta-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    import csv
    with args.metadata.open(newline="") as handle:
        rows = sorted(csv.DictReader(handle, delimiter="\t"), key=lambda row: row["biosample_accession"])
    if len(rows) != 150 or not 1 <= args.task_id <= 150:
        raise RuntimeError("Expected task 1-150 for the 150-sample core panel")
    row = rows[args.task_id - 1]
    sample = row["biosample_accession"]
    fasta = args.fasta_dir / f"{sample}.fasta"
    output = args.out_dir / "samples" / f"{sample}.npz"
    complete = args.out_dir / "complete" / f"{sample}.json"
    if complete.is_file():
        payload = json.loads(complete.read_text())
        current_identity = {
            "metadata_sha256": sha256(args.metadata),
            "fasta_sha256": sha256(fasta),
            "implementation_sha256": sha256(Path(__file__)),
        }
        if any(payload.get(key) != value for key, value in current_identity.items()):
            raise RuntimeError(f"Completed TNF input or implementation identity changed for {sample}")
        if output.is_file() and sha256(output) == payload["output_sha256"]:
            print(f"[SKIP] {sample}")
            return
        raise RuntimeError(f"Stale completion marker for {sample}")
    canonical, names = canonical_lookup()
    read_ids: list[str] = []
    features: list[np.ndarray] = []
    for header, sequence in fasta_records(fasta):
        match = READ_RE.search(header)
        if match is None:
            raise RuntimeError(f"Cannot parse read ID from {header!r}")
        if len(sequence) != 4000:
            raise RuntimeError(f"Expected 4,000 nt for {sample}:{match.group(1)}, observed {len(sequence)}")
        read_ids.append(match.group(1))
        features.append(tnf(sequence, canonical))
    if len(read_ids) != 2000 or len(set(read_ids)) != 2000:
        raise RuntimeError(f"Expected 2,000 unique fragments for {sample}, observed {len(read_ids)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    complete.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            features=np.vstack(features).astype(np.float32),
            read_ids=np.asarray(read_ids, dtype="U16"),
            feature_names=np.asarray(names, dtype="U4"),
        )
    temporary.replace(output)
    complete.write_text(json.dumps({
        "schema_version": 1,
        "biosample_accession": sample,
        "fasta": str(fasta.resolve()),
        "fasta_sha256": sha256(fasta),
        "metadata": str(args.metadata.resolve()),
        "metadata_sha256": sha256(args.metadata),
        "output": str(output.resolve()),
        "output_sha256": sha256(output),
        "n_fragments": 2000,
        "feature_definition": "L2-normalized reverse-complement-collapsed tetranucleotide frequencies",
        "n_features": 136,
        "implementation_sha256": sha256(Path(__file__)),
    }, indent=2, sort_keys=True) + "\n")
    print(output)


if __name__ == "__main__":
    main()
