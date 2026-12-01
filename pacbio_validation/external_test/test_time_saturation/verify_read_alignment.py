#!/usr/bin/env python3
"""Verify PacBio taxonomy FASTA positions equal packed Evo2 embedding row positions."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
PANEL = ROOT / "pacbio_validation/external_test"
OUT = ROOT / "pacbio_validation/external_test/test_time_saturation"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main():
    panel = read(PANEL / "taxonomy/kraken2_frag4000_biosample_manifest.tsv")
    by_sample = {row["biosample_accession"]: row for row in panel}
    packed = read(PANEL / "packed_panel/samples.tsv")
    with np.load(OUT / "subset_indices.npz", allow_pickle=False) as handle:
        subset_samples = handle["sample_ids"].astype(str).tolist()
    if len(panel) != len(by_sample) or set(by_sample) != set(subset_samples) or subset_samples != [row["biosample_accession"] for row in packed]:
        raise RuntimeError("Packed/subset sample order differs")
    sources = {}
    for row in packed:
        sample = row["biosample_accession"]
        source = by_sample[sample]
        if row["source_fasta_sha256"] != source["input_fasta_sha256"]:
            raise RuntimeError(f"FASTA provenance differs: {sample}")
        fasta = Path(source["input_fasta"])
        if sha(fasta) != source["input_fasta_sha256"]:
            raise RuntimeError(f"FASTA changed: {sample}")
        with fasta.open() as handle:
            ids = [line[1:].split()[0] for line in handle if line.startswith(">")]
        path = PANEL / "embedding/blocks20_mlp_l3/frag4000_pacbio2000/output_batch32" / row["run_accession"] / "packed_sample_matrix/rows.jsonl"
        with path.open() as handle:
            embeddings = [json.loads(line) for line in handle]
        if len(ids) != 2000 or len(embeddings) != 2000 or any(
            item["row_idx"] != index or item["record_id"] != ids[index]
            for index, item in enumerate(embeddings)):
            raise RuntimeError(f"Embedding row order differs from Kraken FASTA: {sample}")
        sources[sample] = {"fasta_sha256": sha(fasta), "embedding_rows_sha256": sha(path)}
    OUT.joinpath("READ_ALIGNMENT.json").write_text(json.dumps({
        "n_samples": len(packed), "reads_per_sample": 2000,
        "packed_complete_sha256": sha(PANEL / "packed_panel/COMPLETE.json"),
        "subset_indices_sha256": sha(OUT / "subset_indices.npz"),
        "sources": sources, "script_sha256": sha(Path(__file__)),
    }, indent=2, sort_keys=True) + "\n")
    print("[COMPLETE] PacBio read alignment", len(packed))


if __name__ == "__main__":
    main()
