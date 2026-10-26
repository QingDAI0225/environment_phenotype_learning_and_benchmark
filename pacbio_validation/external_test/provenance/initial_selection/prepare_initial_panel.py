#!/usr/bin/env python3
"""Freeze the PacBio external panel for the final 2,000-read benchmark."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
PANEL = ROOT / "pacbio_validation/data/panel_20_per_environment"
OUT = ROOT / "pacbio_validation/external_test"
CORE = ROOT / "git_export/metagenomic_environment_benchmark/metadata/core_samples.tsv"
DB = ROOT / "reference/kraken2/k2_pluspfp_full_20260226"
IMAGE = ROOT / "containers/kraken2_2.1.7--pl5321h077b44d_0.sif"
KRAKEN_VERSION = "2.17.1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def count_reads(path: Path) -> int:
    with path.open() as handle:
        return sum(line.startswith(">") for line in handle)


def main() -> None:
    selected = read_tsv(PANEL / "selected_biosamples.tsv")
    core = read_tsv(CORE)
    if len(selected) != 148 or len({r["biosample"] for r in selected}) != len(selected):
        raise ValueError("Expected 148 distinct selected BioSamples")
    if len({r["run"] for r in selected}) != len(selected):
        raise ValueError("Each selected BioSample must have a distinct run")
    if {r["biosample"] for r in selected} & {r["biosample_accession"] for r in core}:
        raise ValueError("PacBio/core BioSample overlap")
    if {r["bioproject"] for r in selected} & {r["source_bioproject_accession"] for r in core}:
        raise ValueError("PacBio/core BioProject overlap")
    reference = json.loads((DB / "REFERENCE_COMPLETE.json").read_text())
    if not reference["database_files_verified"] or reference["archive_sha256"] != "8398e3145266de94f57af29f7e6bc25d95e4bc554dd4b5d0270e6f8f8dabc177":
        raise ValueError("Unexpected full PlusPFP Kraken2 reference")
    if not IMAGE.is_file():
        raise FileNotFoundError(IMAGE)
    observed_version = subprocess.check_output(
        ["apptainer", "exec", "--bind", "/work", str(IMAGE), "kraken2", "--version"], text=True
    ).splitlines()[0]
    if observed_version != f"Kraken version {KRAKEN_VERSION}":
        raise ValueError(f"Unexpected Kraken2 executable: {observed_version}")
    for sub in ("taxonomy/reports", "taxonomy/classifications", "taxonomy/complete", "taxonomy/tmp", "slurm_logs", "embedding"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    records = []
    embedding = []
    for task, row in enumerate(selected, 1):
        fasta = Path(row["fasta_path"]).resolve()
        if not fasta.is_file() or count_reads(fasta) != 2000:
            raise ValueError(f"Expected 2,000 reads: {fasta}")
        digest = sha(fasta)
        records.append({
            "task_id": task, "panel": row["panel"], "environment": row["environment"].capitalize(),
            "biosample_accession": row["biosample"], "benchmark_project_id": row["bioproject"],
            "source_bioproject_accession": row["bioproject"],
            "run_accession": row["run"], "input_fasta": str(fasta), "input_fasta_sha256": digest,
            "report_path": str(OUT / "taxonomy/reports" / f"{row['biosample']}.report.tsv"),
            "classification_path": str(OUT / "taxonomy/classifications" / f"{row['biosample']}.kraken.tsv.gz"),
        })
        embedding.append({"run_accession": row["run"], "biosample_accession": row["biosample"], "fasta_path": str(fasta)})
        fasta.touch()
    manifest = OUT / "taxonomy/kraken2_frag4000_biosample_manifest.tsv"
    write_tsv(manifest, records)
    emb_manifest = OUT / "embedding/selected_runs_input.tsv"
    write_tsv(emb_manifest, embedding)
    inputs = {
        "n_samples": len(records), "n_reads_per_sample": 2000,
        "counts": {f"{a}/{b}": n for (a, b), n in sorted(Counter((r["panel"], r["environment"]) for r in records).items())},
        "kraken2_version": KRAKEN_VERSION, "reference": "k2_pluspfp_20260226 full",
        "evo2_model": "official evo2_7b Light install, no Transformer Engine",
        "evo2_layer": "blocks.20.mlp.l3", "evo2_batch_size": 32,
        "source_sha256": {str(p): sha(p) for p in (PANEL / "selected_biosamples.tsv", PANEL / "summary.tsv", PANEL / "allocation.tsv", PANEL / "selection_config.json", CORE, DB / "REFERENCE_COMPLETE.json", IMAGE)},
        "manifest_sha256": sha(manifest), "embedding_input_sha256": sha(emb_manifest),
        "script_sha256": sha(Path(__file__)),
    }
    (OUT / "INPUTS.json").write_text(json.dumps(inputs, indent=2, sort_keys=True) + "\n")
    print(f"Prepared {len(records)} samples; {len(set(r['source_bioproject_accession'] for r in records))} source BioProjects")


if __name__ == "__main__":
    main()
