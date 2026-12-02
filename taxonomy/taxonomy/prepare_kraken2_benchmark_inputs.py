#!/usr/bin/env python3

from __future__ import annotations

import csv
import os
from pathlib import Path


WORKSPACE = Path(os.environ.get("PROJECT_ROOT") or os.environ.get("BENCHMARK_WORKSPACE") or ".")
INPUT_DIR = Path(os.environ.get("KRAKEN2_INPUT_DIR") or os.environ.get("SOURCE_FASTAS") or WORKSPACE / "ont_fastas")
OUTPUT_DIR = Path(os.environ.get("KRAKEN2_ANALYSIS_ROOT") or os.environ.get("ONT_KRAKEN_ROOT")
                  or WORKSPACE / "data/method_benchmark/analyses/ont_kraken2")
RUN_INDEX = Path(os.environ.get("KRAKEN2_RUN_INDEX") or os.environ.get("RUN_INDEX") or WORKSPACE / "core_run_index.tsv")
MANIFEST = OUTPUT_DIR / "kraken2_frag4000_biosample_manifest.tsv"


def load_biosample_metadata() -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    with RUN_INDEX.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            biosample = row["biosample_accession"]
            if biosample in metadata:
                continue
            metadata[biosample] = {
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "run_accession": row["run_accession"],
                "source_batch": row["source_batch"],
            }
    return metadata


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "reports").mkdir(exist_ok=True)
    (OUTPUT_DIR / "classifications").mkdir(exist_ok=True)
    (OUTPUT_DIR / "logs").mkdir(exist_ok=True)

    metadata = load_biosample_metadata()
    fasta_paths = sorted(INPUT_DIR.glob("*.fasta"))
    if not fasta_paths:
        raise SystemExit(f"No FASTA files found under {INPUT_DIR}")

    fieldnames = [
        "task_id",
        "biosample_accession",
        "environment",
        "benchmark_project_id",
        "run_accession",
        "source_batch",
        "input_fasta",
        "report_path",
        "classification_path",
    ]
    with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for task_id, fasta_path in enumerate(fasta_paths, start=1):
            biosample = fasta_path.stem
            meta = metadata.get(biosample)
            if meta is None:
                raise SystemExit(f"Missing metadata for biosample {biosample}")
            compressed = OUTPUT_DIR / "classifications" / f"{biosample}.kraken.tsv.gz"
            plain = compressed.with_suffix("")
            classification = plain if plain.is_file() and not compressed.is_file() else compressed
            writer.writerow(
                {
                    "task_id": task_id,
                    "biosample_accession": biosample,
                    "environment": meta["environment"],
                    "benchmark_project_id": meta["benchmark_project_id"],
                    "run_accession": meta["run_accession"],
                    "source_batch": meta["source_batch"],
                    "input_fasta": str(fasta_path),
                    "report_path": str(OUTPUT_DIR / "reports" / f"{biosample}.report.tsv"),
                    "classification_path": str(classification),
                }
            )

    print(f"Wrote manifest for {len(fasta_paths)} biosamples to {MANIFEST}")


if __name__ == "__main__":
    main()
