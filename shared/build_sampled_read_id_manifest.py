#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

from method_benchmark_common import write_tsv


READ_RE = re.compile(r"(read\d+)")
FILE_RE = re.compile(r"^(?P<biosample>.+)\.k(?P<chunk>\d+)\.r(?P<rep>\d+)\.fasta$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsampled-fasta-dir", required=True)
    parser.add_argument("--out-path", required=True)
    parser.add_argument("--single-task-manifest-out")
    parser.add_argument("--seed10-task-manifest-out")
    parser.add_argument(
        "--seed-list",
        default="20260516,20260517,20260518,20260519,20260520,137,911,2048,4099,77777",
        help="Comma-separated seeds used for the 10-seed MIL saturation ensemble.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, object]] = []
    combos: set[tuple[int, int]] = set()
    fasta_dir = Path(args.subsampled_fasta_dir)
    for fasta_path in sorted(fasta_dir.glob("*.fasta")):
        m = FILE_RE.match(fasta_path.name)
        if m is None:
            continue
        biosample = m.group("biosample")
        chunk_count = int(m.group("chunk"))
        replicate_id = int(m.group("rep"))
        combos.add((chunk_count, replicate_id))
        with fasta_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.startswith(">"):
                    continue
                match = READ_RE.search(line)
                if match is None:
                    continue
                rows.append(
                    {
                        "biosample_accession": biosample,
                        "chunk_count": chunk_count,
                        "replicate_id": replicate_id,
                        "read_id": match.group(1),
                    }
                )
    write_tsv(
        Path(args.out_path),
        rows,
        ["biosample_accession", "chunk_count", "replicate_id", "read_id"],
    )
    print(f"Wrote {len(rows)} rows to {args.out_path}")

    ordered_combos = sorted(combos)
    if args.single_task_manifest_out:
        single_rows = []
        for task_id, (chunk_count, replicate_id) in enumerate(ordered_combos, start=1):
            single_rows.append(
                {
                    "task_id": task_id,
                    "chunk_count": chunk_count,
                    "replicate_id": replicate_id,
                }
            )
        write_tsv(
            Path(args.single_task_manifest_out),
            single_rows,
            ["task_id", "chunk_count", "replicate_id"],
        )
        print(
            f"Wrote {len(single_rows)} rows to {args.single_task_manifest_out}"
        )

    if args.seed10_task_manifest_out:
        seeds = [int(token.strip()) for token in args.seed_list.split(",") if token.strip()]
        seed_rows = []
        task_id = 1
        for chunk_count, replicate_id in ordered_combos:
            for seed in seeds:
                seed_rows.append(
                    {
                        "task_id": task_id,
                        "chunk_count": chunk_count,
                        "replicate_id": replicate_id,
                        "seed": seed,
                    }
                )
                task_id += 1
        write_tsv(
            Path(args.seed10_task_manifest_out),
            seed_rows,
            ["task_id", "chunk_count", "replicate_id", "seed"],
        )
        print(
            f"Wrote {len(seed_rows)} rows to {args.seed10_task_manifest_out}"
        )


if __name__ == "__main__":
    main()
