#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-fasta", required=True)
    parser.add_argument("--output-fasta", required=True)
    parser.add_argument("--n-records", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def read_fasta_records(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    seq_parts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_parts)))
                header = line
                seq_parts = []
            else:
                seq_parts.append(line)
    if header is not None:
        records.append((header, "".join(seq_parts)))
    return records


def main() -> None:
    args = parse_args()
    records = read_fasta_records(Path(args.input_fasta))
    if args.n_records > len(records):
        raise ValueError(f"Requested {args.n_records} records but only found {len(records)} in {args.input_fasta}")
    rng = random.Random(args.seed)
    picked = sorted(rng.sample(range(len(records)), args.n_records))
    out_path = Path(args.output_fasta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for idx in picked:
            header, seq = records[idx]
            handle.write(header + "\n")
            handle.write(seq + "\n")


if __name__ == "__main__":
    main()
