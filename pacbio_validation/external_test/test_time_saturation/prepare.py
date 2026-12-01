#!/usr/bin/env python3
"""Select PacBio reads from fragment FASTAs and optionally tabulate Kraken2 counts."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
PANEL = ROOT / "pacbio_validation/external_test"
OUT = ROOT / "pacbio_validation/external_test/test_time_saturation"
MANIFEST = PANEL / "fragment_manifest.tsv"
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500)
REPLICATES = tuple(range(1, 11))
BASE_SEED = 1729


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fasta_ids(path: Path) -> list[str]:
    with path.open() as handle:
        return [line[1:].split()[0] for line in handle if line.startswith(">")]


def classification(path: Path) -> dict[str, str]:
    with gzip.open(path, "rt") as handle:
        rows = [line.rstrip("\n").split("\t", 3) for line in handle]
    if len(rows) != 2000 or any(len(row) != 4 or row[0] not in ("C", "U") for row in rows):
        raise RuntimeError(f"Invalid per-read Kraken classification: {path}")
    result = {row[1]: row[2] for row in rows}
    if len(result) != 2000:
        raise RuntimeError(f"Duplicate read IDs: {path}")
    return result


def report_tree(path: Path):
    nodes = []
    stack = []
    ancestor = {}
    rank_name = {}
    with path.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6:
                raise RuntimeError(f"Malformed Kraken report: {path}")
            rank, taxid, name = fields[3], fields[4], fields[5]
            depth = (len(name) - len(name.lstrip(" "))) // 2
            while len(stack) > depth:
                stack.pop()
            if rank == "U":
                continue
            if len(stack) != depth:
                raise RuntimeError(f"Invalid report hierarchy: {path}")
            inherited = stack[-1][1] if stack else {}
            current = dict(inherited)
            if rank in ("F", "G", "S"):
                current[rank] = taxid
                rank_name[taxid] = name.strip()
            ancestor[taxid] = current
            stack.append((taxid, current))
            nodes.append((taxid, rank, name.strip(), int(fields[1])))
    return ancestor, rank_name, nodes


def select_reads(rows, conditions):
    indices = np.full((len(conditions), len(rows), 2000), 65535, dtype=np.uint16)
    read_ids = []
    for sample_index, row in enumerate(rows):
        sample = row["biosample_accession"]
        fasta = Path(row["input_fasta"])
        if sha(fasta) != row["input_fasta_sha256"]:
            raise RuntimeError(f"Changed source FASTA: {fasta}")
        ids = fasta_ids(fasta)
        if len(ids) != 2000 or len(set(ids)) != 2000:
            raise ValueError(f"Expected 2,000 distinct fragment IDs: {sample}")
        read_ids.append(ids)
        for condition_index, (depth, rep) in enumerate(conditions):
            seed = int(hashlib.sha256(f"{BASE_SEED}\t{sample}\t{depth}\t{rep}".encode()).hexdigest()[:16], 16) % (2**32)
            selected = sorted(random.Random(seed).sample(range(2000), depth))
            indices[condition_index, sample_index, :depth] = selected
    return indices, read_ids


def write_counts(rows, conditions, indices, read_ids):
    counts_path = OUT / "taxonomy_counts.jsonl.gz"
    with NamedTemporaryFile(dir=OUT, delete=False) as raw:
        temporary = Path(raw.name)
        try:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed, io.TextIOWrapper(compressed) as output:
                for sample_index, row in enumerate(rows):
                    sample = row["biosample_accession"]
                    ids = read_ids[sample_index]
                    assignments = classification(Path(row["classification_path"]))
                    if len(ids) != 2000 or len(set(ids)) != 2000 or set(ids) != set(assignments):
                        raise RuntimeError(f"FASTA/Kraken read mismatch: {sample}")
                    ancestry, names, nodes = report_tree(Path(row["report_path"]))
                    with Path(row["report_path"]).open() as report_handle:
                        unclassified = next((int(fields[1]) for fields in (line.split("\t") for line in report_handle)
                                             if fields[3] == "U"), 0)
                    if sum(assignments[read_id] == "0" for read_id in ids) != unclassified:
                        raise RuntimeError(f"Unclassified count mismatch: {sample}")
                    for condition_index, (depth, rep) in enumerate(conditions):
                        selected = indices[condition_index, sample_index, :depth]
                        direct = Counter(assignments[ids[position]] for position in selected)
                        rank_counts = {rank: Counter() for rank in ("F", "G", "S")}
                        for taxid, count in direct.items():
                            if taxid == "0":
                                continue
                            if taxid not in ancestry:
                                raise RuntimeError(f"Assigned taxid absent from report: {sample} {taxid}")
                            for rank, ancestor_taxid in ancestry[taxid].items():
                                rank_counts[rank][ancestor_taxid] += count
                        record = {"biosample_accession": sample, "depth": depth, "replicate": rep,
                                  "unclassified": direct.get("0", 0),
                                  "counts": {rank: {taxid: {"name": names[taxid], "count": value}
                                                    for taxid, value in counts.items()} for rank, counts in rank_counts.items()}}
                        output.write(json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n")
            raw.flush()
            temporary.replace(counts_path)
        finally:
            temporary.unlink(missing_ok=True)
    return sha(counts_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-only", action="store_true",
                        help="Prepare the shared read indices without Kraken2 classifications")
    args = parser.parse_args()
    with MANIFEST.open(newline="") as handle:
        rows = sorted(csv.DictReader(handle, delimiter="\t"),
                      key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]))
    samples = [row["biosample_accession"] for row in rows]
    if not rows or len(set(samples)) != len(rows):
        raise ValueError("Expected distinct PacBio samples")
    OUT.mkdir(parents=True, exist_ok=True)
    conditions = [(depth, rep) for depth in DEPTHS for rep in REPLICATES] + [(2000, 1)]
    indices, read_ids = select_reads(rows, conditions)
    indices_path = OUT / "subset_indices.npz"
    with NamedTemporaryFile(dir=OUT, delete=False) as handle:
        temp = Path(handle.name)
        try:
            np.savez_compressed(handle, sample_ids=np.asarray(samples),
                                depths=np.asarray([d for d, _ in conditions], dtype=np.int16),
                                replicates=np.asarray([r for _, r in conditions], dtype=np.int8), indices=indices)
            handle.flush()
            temp.replace(indices_path)
        finally:
            temp.unlink(missing_ok=True)
    identity = {"manifest_sha256": sha(MANIFEST), "base_seed": BASE_SEED, "depths": DEPTHS,
                "replicates": REPLICATES, "script_sha256": sha(Path(__file__))}
    marker = {"identity": identity, "subset_indices_sha256": sha(indices_path),
              "n_samples": len(samples), "n_conditions": len(conditions)}
    def save(name, data):
        with NamedTemporaryFile(mode="w", dir=OUT, delete=False) as handle:
            temp = Path(handle.name)
            try:
                json.dump(data, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                temp.replace(OUT / name)
            finally:
                temp.unlink(missing_ok=True)
    save("PREPARED.json", marker)
    if not args.sequence_only:
        save("TAXONOMY_PREPARED.json", {"taxonomy_counts_sha256": write_counts(rows, conditions, indices, read_ids),
                                        "subset_indices_sha256": marker["subset_indices_sha256"]})


if __name__ == "__main__":
    main()
