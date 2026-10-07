#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def count_records(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(line.startswith(">") for line in handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-manifest", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--destination-dir", required=True)
    parser.add_argument("--expected-records", type=int, default=4000)
    args = parser.parse_args()

    with Path(args.sample_manifest).open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {"biosample_accession", "run_accession"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError(
            f"Sample manifest must contain {sorted(required)} and at least one row"
        )

    source_dir = Path(args.source_dir)
    destination_dir = Path(args.destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    seen_biosamples: set[str] = set()

    for row in rows:
        biosample = row["biosample_accession"]
        run = row["run_accession"]
        if biosample in seen_biosamples:
            raise RuntimeError(
                f"Multiple runs map to BioSample {biosample}; the archived benchmark "
                "assumed one run per BioSample"
            )
        seen_biosamples.add(biosample)
        source_path = source_dir / f"{run}.fragments.fasta"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        records = count_records(source_path)
        if records != args.expected_records:
            raise RuntimeError(
                f"{source_path}: observed {records} records; "
                f"expected {args.expected_records}"
            )
        shutil.copyfile(source_path, destination_dir / f"{biosample}.fasta")

    print(f"Wrote {len(seen_biosamples)} BioSample FASTA files to {destination_dir}")


if __name__ == "__main__":
    main()
