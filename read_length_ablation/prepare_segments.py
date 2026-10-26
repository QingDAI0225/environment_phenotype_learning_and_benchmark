#!/usr/bin/env python3
"""Partition the exact core 4-kb fragments into nonoverlapping shorter windows."""
from __future__ import annotations

import argparse
import json
import re
import sys

from common import BASES_PER_SAMPLE, PARENT_READS, WORK, core, fasta_path, sha

sys.path.insert(0, str(__import__("common").PACKAGE / "read_length_ablation/dependencies"))
from precompute_sample import fasta_records  # noqa: E402

READ = re.compile(r"(?:^|\|)(read\d+)(?:\||$)")


def prepare(sample: str) -> dict:
    source = fasta_path(sample, 4000)
    if not source.is_file():
        raise FileNotFoundError(source)
    destinations = {length: fasta_path(sample, length) for length in (250, 1000, 2000)}
    marker = WORK / "segments/complete" / f"{sample}.json"
    source_sha = sha(source)
    if marker.exists():
        old = json.loads(marker.read_text())
        if (old.get("source_sha256") == source_sha
                and all(path.is_file() and sha(path) == old["output_sha256"][str(length)]
                        for length, path in destinations.items())):
            return old
        raise RuntimeError(f"Stale segmentation marker for {sample}")
    for path in destinations.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise RuntimeError(f"Untracked existing output: {path}")
    handles = {length: path.with_suffix(".fasta.tmp").open("w") for length, path in destinations.items()}
    seen = set()
    count = 0
    try:
        for header, sequence in fasta_records(source):
            match = READ.search(header)
            if match is None or match.group(1) in seen or len(sequence) != 4000:
                raise RuntimeError(f"Invalid parent read in {sample}: {header}")
            seen.add(match.group(1))
            count += 1
            for length, handle in handles.items():
                for index, start in enumerate(range(0, 4000, length)):
                    chunk = sequence[start:start + length]
                    if len(chunk) != length:
                        raise RuntimeError("Non-exact partition")
                    handle.write(f">{header}|segment={index:02d}|start={start}|length={length}\n{chunk}\n")
        if count != PARENT_READS:
            raise RuntimeError(f"Expected {PARENT_READS} parents for {sample}, got {count}")
    except BaseException:
        for handle in handles.values():
            handle.close()
        for path in destinations.values():
            path.with_suffix(".fasta.tmp").unlink(missing_ok=True)
        raise
    for handle in handles.values():
        handle.close()
    for length, path in destinations.items():
        path.with_suffix(".fasta.tmp").replace(path)
    payload = {"sample": sample, "parent_reads": count, "bases_per_length": BASES_PER_SAMPLE,
               "n_segments": {str(length): count * 4000 // length for length in destinations},
               "source_fasta": str(source), "source_sha256": source_sha,
               "output_sha256": {str(length): sha(path) for length, path in destinations.items()}}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", help="One BioSample; omit to process all 150")
    args = parser.parse_args()
    samples = [args.sample] if args.sample else [r["biosample_accession"] for r in core()]
    for index, sample in enumerate(samples, 1):
        payload = prepare(sample)
        print(f"[{index}/{len(samples)}] {sample} {payload['n_segments']}", flush=True)


if __name__ == "__main__":
    main()
