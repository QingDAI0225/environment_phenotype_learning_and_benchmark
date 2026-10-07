#!/usr/bin/env python3
"""Freeze the 50 BioProject-disjoint external panel and its Kraken inputs."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parents[1]
DATA = PROJECT / "embedding_results/method_benchmark_data_20260503"
OLD_PANEL = DATA / "analyses/challenging_panel_fullcore_refit_stability_v2"
OUT = DATA / "analyses/challenging_panel_current_v1"
CORE = PACKAGE / "metadata/core_samples.tsv"
PANEL = PACKAGE / "metadata/outer_panel_samples.tsv"
DB = PROJECT / "reference/kraken2/k2_pluspfp_full_20260226"
IMAGE = PROJECT / "containers/kraken2_2.1.7--pl5321h077b44d_0.sif"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main():
    core, panel = read(CORE), read(PANEL)
    if len(core) != 150 or len(panel) != 50:
        raise ValueError("Expected 150 core and 50 external BioSamples")
    for field in ("biosample_accession", "source_bioproject_accession"):
        if {r[field] for r in core} & {r[field] for r in panel}:
            raise ValueError(f"Core/panel overlap: {field}")
    if Counter(r["environment"] for r in panel) != {e: 10 for e in
            ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")}:
        raise ValueError("Panel environments are not 10 each")
    if len({r["source_bioproject_accession"] for r in panel}) != 15:
        raise ValueError("Expected 15 external BioProjects")
    reference = json.loads((DB / "REFERENCE_COMPLETE.json").read_text())
    if (not reference["database_files_verified"] or
            reference["archive_sha256"] != "8398e3145266de94f57af29f7e6bc25d95e4bc554dd4b5d0270e6f8f8dabc177"):
        raise ValueError("Unexpected Kraken2 full PlusPFP reference")
    if not IMAGE.is_file():
        raise FileNotFoundError(IMAGE)
    paths = {"core_metadata": CORE, "panel_metadata": PANEL,
             "kraken_image": IMAGE, "reference_manifest": DB / "REFERENCE_COMPLETE.json"}
    rows = []
    for task_id, row in enumerate(sorted(panel, key=lambda r: (r["environment"], r["source_bioproject_accession"],
                                                          r["biosample_accession"])), 1):
        fasta = OLD_PANEL / "panel_fastas" / f"{row['run_accession']}.fragments.fasta"
        if not fasta.is_file():
            raise FileNotFoundError(fasta)
        with fasta.open() as handle:
            reads = sum(line.startswith(">") for line in handle)
        if reads != 2000:
            raise ValueError(f"Expected 2,000 panel fragments: {fasta} has {reads}")
        rows.append({"task_id": task_id, "biosample_accession": row["biosample_accession"],
                     "environment": row["environment"],
                     "benchmark_project_id": row["benchmark_project_id"],
                     "source_bioproject_accession": row["source_bioproject_accession"],
                     "run_accession": row["run_accession"], "source_batch": "external_ont_panel",
                     "input_fasta": str(fasta), "input_fasta_sha256": sha(fasta),
                     "report_path": str(OUT / "taxonomy/reports" / f"{row['biosample_accession']}.report.tsv"),
                     "classification_path": str(OUT / "taxonomy/classifications" / f"{row['biosample_accession']}.kraken.tsv.gz")})
    tax = OUT / "taxonomy"
    for directory in (tax / "reports", tax / "classifications", tax / "complete", tax / "slurm_logs"):
        directory.mkdir(parents=True, exist_ok=True)
    manifest = tax / "kraken2_frag4000_biosample_manifest.tsv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    audit = {"n_core": len(core), "n_panel": len(panel), "n_panel_projects": 15,
             "n_fragments_per_sample": 2000, "kraken2_version": "2.17.1",
             "reference": "k2_pluspfp_20260226 full database",
             "input_sha256": {name: sha(path) for name, path in paths.items()},
             "fasta_sha256": {r["biosample_accession"]: r["input_fasta_sha256"] for r in rows},
             "manifest_sha256": sha(manifest), "script_sha256": sha(Path(__file__))}
    (tax / "INPUTS.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(f"Prepared {len(rows)} external panel samples in {tax}")


if __name__ == "__main__":
    main()
