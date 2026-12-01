#!/usr/bin/env python3
"""Rebuild a core-only run index from the frozen, model-bound sample manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path


METADATA = Path(__file__).resolve().parents[1] / "metadata"
sys.path.insert(0, str(METADATA.parent / "taxonomy/environment_attention_optuna"))
from splits import canonical_sample_rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader.fieldnames or []), list(reader)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-samples", type=Path, default=METADATA / "core_samples.tsv")
    parser.add_argument("--workspace", type=Path, default=Path(os.environ.get("BENCHMARK_WORKSPACE", ".")),
                        help="Base directory for relative embedding paths")
    parser.add_argument("--packed-samples", type=Path)
    parser.add_argument("--asset-manifest", type=Path)
    parser.add_argument("--embedding-root", type=Path, help="Directory of per-run Evo2 outputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fields, rows = read_tsv(args.core_samples)
    fields = [name for name in fields if name != "dataset"]
    _, published = read_tsv(METADATA / "core_samples.tsv")
    if len(rows) != 150 or canonical_sample_rows(rows) != canonical_sample_rows(published):
        raise ValueError("Sample, project, run or environment differs from the published core panel")
    if args.packed_samples:
        _, packed = read_tsv(args.packed_samples)
        if len(packed) != 150 or canonical_sample_rows(packed) != canonical_sample_rows(published):
            raise ValueError("Packed samples differ from the core panel")
    if Counter(row["environment"] for row in rows) != {
        environment: 30 for environment in ("Gut", "Soil", "Wastewater", "Marine", "Freshwater")
    }:
        raise RuntimeError("Core environment counts differ from the approved benchmark")
    group_by_sample = {row["biosample_accession"]: row["benchmark_project_id"] for row in published}
    for row in rows:
        row["benchmark_project_id"] = group_by_sample[row["biosample_accession"]]
        row.pop("dataset", None)
        embedding_dir = (args.embedding_root / row["run_accession"] if args.embedding_root
                         else args.workspace / row["embedding_path_l20_frag4000"])
        row["embedding_path_l20_frag4000"] = str(embedding_dir.resolve())
        if not Path(row["embedding_path_l20_frag4000"]).is_dir():
            raise RuntimeError(f"Missing embedding directory for {row['biosample_accession']}")

    asset_counts: Counter[str] = Counter()
    by_sample = {row["biosample_accession"]: row for row in rows}
    if args.asset_manifest:
        with args.asset_manifest.open(newline="") as handle:
            for asset in csv.DictReader(handle, delimiter="\t"):
                sample = asset["biosample_accession"]
                row = by_sample.get(sample)
                if row is None or asset["run_accession"] != row["run_accession"]:
                    raise RuntimeError(f"Unexpected embedding asset sample/run: {sample}")
                if (args.workspace / asset["embedding_path"]).resolve().parent != Path(row["embedding_path_l20_frag4000"]):
                    raise RuntimeError(f"Embedding asset directory mismatch: {sample}")
                if not (args.workspace / asset["embedding_path"]).resolve().is_file():
                    raise RuntimeError(f"Missing bound embedding asset: {asset['embedding_path']}")
                asset_counts[sample] += 1
        if len(asset_counts) != 150 or set(asset_counts.values()) != {2000}:
            raise RuntimeError("Expected exactly 2,000 bound embeddings per core sample")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", *fields], delimiter="\t")
        writer.writeheader()
        writer.writerows({"dataset": "core", **row} for row in rows)
    if args.output.exists():
        if sha256(temporary) != sha256(args.output):
            temporary.unlink()
            raise RuntimeError(f"Existing index differs from validated reconstruction: {args.output}")
        temporary.unlink()
    else:
        temporary.replace(args.output)
    provenance = {
        "core_run_index_sha256": sha256(args.output),
        "core_samples_sha256": sha256(args.core_samples),
        "validated_samples": len(rows),
        "validated_embedding_assets": sum(asset_counts.values()),
    }
    args.output.with_suffix(args.output.suffix + ".reconstruction.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(provenance, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
