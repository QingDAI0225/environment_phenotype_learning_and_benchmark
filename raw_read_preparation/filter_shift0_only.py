#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def filter_one(src_path: Path, dest_path: Path) -> int:
    kept = 0
    with src_path.open(encoding="utf-8") as src, dest_path.open(
        "w", encoding="utf-8"
    ) as dest:
        keep_record = False
        for line in src:
            if line.startswith(">"):
                keep_record = line.rstrip("\n").endswith("|shift0")
                if keep_record:
                    kept += 1
                    dest.write(line)
            elif keep_record:
                dest.write(line)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--destination-dir", required=True)
    parser.add_argument("--expected-records", type=int, default=2000)
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    destination_dir = Path(args.destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, int]] = []
    for source_path in sorted(source_dir.glob("*.fasta")):
        destination_path = destination_dir / source_path.name
        kept = filter_one(source_path, destination_path)
        if kept != args.expected_records:
            raise RuntimeError(
                f"{source_path}: retained {kept} shift0 records; "
                f"expected {args.expected_records}"
            )
        rows.append((source_path.stem, kept))

    if not rows:
        raise RuntimeError(f"No FASTA files found under {source_dir}")

    summary_path = destination_dir.parent / "frag4000_shift0_only_summary.tsv"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("sample_or_run_id\tshift0_records\n")
        for sample_id, kept in rows:
            handle.write(f"{sample_id}\t{kept}\n")
    print(f"Wrote {len(rows)} shift0-only FASTA files under {destination_dir}")


if __name__ == "__main__":
    main()
