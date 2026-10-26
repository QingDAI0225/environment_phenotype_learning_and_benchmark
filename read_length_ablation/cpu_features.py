#!/usr/bin/env python3
"""Reuse the frozen 4-kb Evo2 vectors and canonical TNF implementation."""
from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np

from common import LAYER, LENGTHS, PACKAGE, WORK, core, fasta_path, feature_path, sample_row, sha

sys.path.insert(0, str(PACKAGE / "shared"))
from method_benchmark_common import parse_read_id, shift0_files  # noqa: E402
sys.path.insert(0, str(PACKAGE / "read_length_ablation/dependencies"))
from precompute_sample import canonical_lookup, fasta_records, tnf  # noqa: E402

READ = re.compile(r"(?:^|\|)(read\d+)(?:\||$)")


def save(method: str, length: int, sample: str, vector: np.ndarray, n: int,
         inputs: dict[str, str]) -> None:
    path = feature_path(method, length, sample)
    marker = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, np.asarray(vector, dtype=np.float32))
    temp.replace(path)
    marker.write_text(json.dumps({"method": method, "length": length, "sample": sample,
                                  "n_fragments": n, "total_bases": n * length,
                                  "feature_dimension": len(vector), "inputs": inputs,
                                  "feature_sha256": sha(path)}, indent=2, sort_keys=True) + "\n")


def do_tnf(sample: str, length: int) -> None:
    source = fasta_path(sample, length)
    expected = 8_000_000 // length
    canonical, _ = canonical_lookup()
    total = np.zeros(136, dtype=np.float64)
    n = 0
    for header, sequence in fasta_records(source):
        if len(sequence) != length or READ.search(header) is None:
            raise RuntimeError(f"Invalid fragment: {sample}/{length}/{header}")
        total += tnf(sequence, canonical)
        n += 1
    if n != expected:
        raise RuntimeError(f"TNF {sample}/{length}: expected {expected}, got {n}")
    save("tnf", length, sample, total / n, n, {"fasta_sha256": sha(source)})


def do_cached_evo2(sample: str) -> None:
    source = fasta_path(sample, 4000)
    row = sample_row(sample)
    run_dir = __import__("pathlib").Path(row["embedding_path_l20_frag4000"])
    paths = shift0_files(run_dir, "L20")
    expected = {READ.search(header).group(1) for header, sequence in fasta_records(source)
                if READ.search(header) and len(sequence) == 4000}
    if len(expected) != 2000 or len(paths) != 2000:
        raise RuntimeError(f"Incomplete 4-kb source or Evo2 cache for {sample}")
    indexed = {parse_read_id(path): path for path in paths}
    if set(indexed) != expected:
        raise RuntimeError(f"4-kb Evo2/cache read IDs differ for {sample}")
    total = np.zeros(4096, dtype=np.float64)
    for read_id in sorted(expected):
        vector = np.load(indexed[read_id], allow_pickle=False).astype(np.float32).ravel()
        if vector.shape != (4096,) or not np.isfinite(vector).all():
            raise RuntimeError(f"Invalid Evo2 vector: {indexed[read_id]}")
        norm = float(np.linalg.norm(vector))
        total += vector / norm if norm else vector
    save("evo2", 4000, sample, total / 2000, 2000,
         {"fasta_sha256": sha(source), "embedding_run_dir": str(run_dir), "layer": LAYER,
          "read_id_match": "exact"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("tnf", "evo2_cached"), required=True)
    parser.add_argument("--sample", help="One BioSample; omit for all core samples")
    parser.add_argument("--length", type=int, choices=LENGTHS, help="TNF length; omit for all four")
    args = parser.parse_args()
    if args.method == "evo2_cached" and args.length not in (None, 4000):
        parser.error("Cached Evo2 is available only at 4 kb")
    samples = [args.sample] if args.sample else [row["biosample_accession"] for row in core()]
    for index, sample in enumerate(samples, 1):
        if args.method == "tnf":
            for length in (args.length,) if args.length else LENGTHS:
                do_tnf(sample, length)
        else:
            do_cached_evo2(sample)
        print(f"[{index}/{len(samples)}] {args.method} {sample}", flush=True)


if __name__ == "__main__":
    main()
