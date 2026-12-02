#!/usr/bin/env python3
"""Convert full PlusPFP rank reports to the pinned taxonomy ABMIL parser format."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import read_tsv, sha256_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-reports", type=Path, required=True)
    parser.add_argument("--panel-metadata", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    samples = sorted(r["biosample_accession"] for r in read_tsv(args.panel_metadata))
    if not samples or len(set(samples)) != len(samples):
        raise RuntimeError("Expected distinct external samples")
    entries = {}
    for label, rank_code in (("family", "F"), ("genus", "G"), ("species", "S")):
        out = args.out_dir / label
        out.mkdir(parents=True, exist_ok=True)
        records = []
        for sample in samples:
            source = args.source_reports / f"{sample}.report.tsv"
            selected, taxids = [], set()
            u = root = None
            lines = source.read_text().splitlines(keepends=True)
            for raw in lines:
                fields = raw.rstrip("\n").split("\t")
                if len(fields) != 6:
                    raise RuntimeError(f"Malformed Kraken report: {source}")
                if fields[3] == "U":
                    u = int(fields[1]); selected.append(raw)
                elif fields[3] == "R" and fields[4] == "1":
                    root = int(fields[1]); selected.append(raw)
                elif fields[3] == rank_code:
                    if fields[4] in taxids:
                        raise RuntimeError(f"Duplicate taxid: {sample} {fields[4]}")
                    taxids.add(fields[4]); fields[3] = "S"
                    selected.append("\t".join(fields) + "\n")
            if u is None:
                u = 0; selected.insert(0, "  0.00\t0\t0\tU\t0\tunclassified\n")
            if root is None and u == 2000 and len(lines) == 1:
                root = 0
                selected[-1] = selected[-1].rstrip("\n") + "\n"
                selected.append("  0.00\t0\t0\tR\t1\troot\n")
            if root is None or u + root != 2000:
                raise RuntimeError(f"Invalid 2,000-read accounting: {source}")
            rank_total = sum(int(line.split("\t")[1]) for line in selected if line.split("\t")[3] == "S")
            if rank_total > root:
                raise RuntimeError(f"Rank clade counts exceed assigned reads: {source}")
            target = out / source.name
            target.write_text("".join(selected))
            records.append({"sample": sample, "source_sha256": sha256_file(source),
                            "derived_sha256": sha256_file(target), "n_taxa": len(taxids),
                            "rank_clade_reads": rank_total, "unclassified_reads": u})
        entries[label] = records
    write_json(args.out_dir / "CONVERSION_MANIFEST.json", {
        "conversion": "retain U/root rows; rank F/G/S clade rows relabeled S; preserve taxid, name and count",
        "n_samples": len(samples), "entries": entries, "implementation_sha256": sha256_file(Path(__file__))})
    print(json.dumps({rank: len(rows) for rank, rows in entries.items()}))


if __name__ == "__main__":
    main()
