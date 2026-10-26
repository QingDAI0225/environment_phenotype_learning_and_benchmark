"""Paths and identities for the paired ONT core read-length experiment."""
from __future__ import annotations

import csv
import os
import hashlib
from pathlib import Path

ROOT = Path(os.environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
PACKAGE = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("READ_LENGTH_WORK", str(ROOT / "embedding_results/method_benchmark_data_20260503/analyses/ont_core_read_length_ablation_v1")))
CORE = PACKAGE / "metadata/core_samples.tsv"
SPLITS = PACKAGE / "metadata/core_project_nested_splits.tsv"
SOURCE_FASTAS = ROOT / "embedding_results/method_benchmark_data_20260503/analyses/core_kraken2_per_read_frag4000_shift0_v1/fastas"
LENGTHS = (250, 1000, 2000, 4000)
PARENT_READS = 2000
BASES_PER_SAMPLE = 8_000_000
LAYER = "blocks.20.mlp.l3"
ENV_ORDER = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def core() -> list[dict[str, str]]:
    result = sorted(rows(CORE), key=lambda row: row["biosample_accession"])
    if len(result) != 150 or len({r["biosample_accession"] for r in result}) != 150:
        raise RuntimeError("Expected 150 unique core BioSamples")
    if {r["environment"] for r in result} != set(ENV_ORDER):
        raise RuntimeError("Core environment labels changed")
    return result


def sample_row(sample: str) -> dict[str, str]:
    return next(row for row in core() if row["biosample_accession"] == sample)


def fasta_path(sample: str, length: int) -> Path:
    if length not in LENGTHS:
        raise ValueError(length)
    return (SOURCE_FASTAS if length == 4000 else WORK / "segments" / str(length)) / f"{sample}.fasta"


def feature_path(method: str, length: int, sample: str) -> Path:
    return WORK / "features" / method / str(length) / f"{sample}.npy"
