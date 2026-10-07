#!/usr/bin/env python3
"""Rebuild a core-only run index from the frozen, model-bound sample manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


FROZEN_CORE_SHA256 = "46b4e22a2f942e70291ef24bd0589acdd27f4ded9c775f761121525821d26527"
ORIGINAL_INDEX_SHA256 = "59cc4287bd552ac20d76902b4939b07021e1373a417c87b565cbf0b54e96aaa4"
MAPPING_FIELDS = (
    "environment",
    "benchmark_project_id",
    "source_bioproject_accession",
    "biosample_accession",
    "run_accession",
)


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


def mapping(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[field] for field in MAPPING_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-samples", type=Path, required=True)
    parser.add_argument("--packed-samples", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if sha256(args.core_samples) != FROZEN_CORE_SHA256:
        raise RuntimeError("Frozen core sample manifest hash mismatch")
    fields, rows = read_tsv(args.core_samples)
    _, packed = read_tsv(args.packed_samples)
    if len(rows) != 150 or len(packed) != 150:
        raise RuntimeError("Expected 150 frozen and packed core samples")
    if len({row["biosample_accession"] for row in rows}) != 150:
        raise RuntimeError("Duplicate frozen BioSample")
    if {mapping(row) for row in rows} != {mapping(row) for row in packed}:
        raise RuntimeError("Frozen core and historical packed sample mappings differ")
    if Counter(row["environment"] for row in rows) != {
        environment: 30 for environment in ("Gut", "Soil", "Wastewater", "Marine", "Freshwater")
    }:
        raise RuntimeError("Core environment counts differ from the approved benchmark")
    for row in rows:
        if not Path(row["embedding_path_l20_frag4000"]).is_dir():
            raise RuntimeError(f"Missing embedding directory for {row['biosample_accession']}")

    asset_counts: Counter[str] = Counter()
    by_sample = {row["biosample_accession"]: row for row in rows}
    with args.asset_manifest.open(newline="") as handle:
        for asset in csv.DictReader(handle, delimiter="\t"):
            sample = asset["biosample_accession"]
            row = by_sample.get(sample)
            if row is None or asset["run_accession"] != row["run_accession"]:
                raise RuntimeError(f"Unexpected embedding asset sample/run: {sample}")
            if Path(asset["embedding_path"]).parent != Path(row["embedding_path_l20_frag4000"]):
                raise RuntimeError(f"Embedding asset directory mismatch: {sample}")
            if not Path(asset["embedding_path"]).is_file():
                raise RuntimeError(f"Missing bound embedding asset: {asset['embedding_path']}")
            asset_counts[sample] += 1
    if len(asset_counts) != 150 or set(asset_counts.values()) != {2000}:
        raise RuntimeError("Expected exactly 2,000 bound embeddings per core sample")

    predicted: dict[str, str] = {}
    for fold in range(1, 7):
        path = args.replay_root / f"outer_fold_{fold:02d}" / "ensemble_predictions.tsv"
        _, all_fold_rows = read_tsv(path)
        fold_rows = [row for row in all_fold_rows if row["replicate"] == "1"]
        if len(all_fold_rows) != 250 or len(fold_rows) != 25:
            raise RuntimeError(f"Expected 10 x 25 saved 2000-fragment predictions in fold {fold}")
        for row in fold_rows:
            sample = row["sample_id"]
            if sample in predicted:
                raise RuntimeError(f"Duplicate saved prediction for {sample}")
            predicted[sample] = row["true_label"]
    if predicted != {row["biosample_accession"]: row["environment"] for row in rows}:
        raise RuntimeError("Rebuilt sample labels differ from approved 2000-fragment replay")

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
        "status": "reconstructed_core_only_not_byte_identical_to_original",
        "original_index_sha256": ORIGINAL_INDEX_SHA256,
        "reconstructed_index_sha256": sha256(args.output),
        "frozen_core_samples": str(args.core_samples.resolve()),
        "frozen_core_samples_sha256": FROZEN_CORE_SHA256,
        "historical_packed_samples": str(args.packed_samples.resolve()),
        "historical_packed_samples_sha256": sha256(args.packed_samples),
        "embedding_asset_manifest": str(args.asset_manifest.resolve()),
        "embedding_asset_manifest_sha256": sha256(args.asset_manifest),
        "validated_embedding_assets": sum(asset_counts.values()),
        "approved_2000_replay_root": str(args.replay_root.resolve()),
        "validated_samples": 150,
        "validated_outer_folds": 6,
    }
    args.output.with_suffix(args.output.suffix + ".reconstruction.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(provenance, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
