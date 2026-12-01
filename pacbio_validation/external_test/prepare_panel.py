#!/usr/bin/env python3
"""Prepare Kraken2 and Evo2 manifests from the PacBio fragment FASTAs."""
import argparse
import csv
import hashlib
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def fasta_digest(path):
    digest = hashlib.sha256()
    identifiers = set()
    size = None
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if line.startswith(b">"):
                if size is not None and size != 4000:
                    raise ValueError(f"Expected 4,000 bases per fragment in {path}")
                identifier = line[1:].split()[0]
                if identifier in identifiers:
                    raise ValueError(f"Duplicate fragment ID in {path}")
                identifiers.add(identifier)
                size = 0
            elif size is not None:
                size += len(line.strip())
            else:
                raise ValueError(f"Missing FASTA header in {path}")
    if size != 4000 or len(identifiers) != 2000:
        raise ValueError(f"Expected 2,000 distinct 4-kb fragments in {path}")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workspace = Path(os.environ.get("BENCHMARK_WORKSPACE", ".")) / "pacbio_validation"
    parser.add_argument("--fragments", type=Path, default=workspace / "sampled_fragments")
    parser.add_argument("--output-dir", type=Path, default=workspace / "external_test")
    args = parser.parse_args()
    groups = read(HERE / "metadata/evaluation_groups.tsv")
    ont = read(HERE.parents[1] / "metadata/core_samples.tsv")
    if ({r["biosample"] for r in groups} & {r["biosample_accession"] for r in ont}
            or {r["bioproject"] for r in groups} & {r["source_bioproject_accession"] for r in ont}):
        raise ValueError("Overlapping PacBio and ONT accessions")
    out = args.output_dir.resolve()
    taxonomy, embeddings = [], []
    for index, row in enumerate(groups, 1):
        sample, run = row["biosample"], row["run"]
        fasta = (args.fragments / f"{run}.fragments.fasta").resolve()
        taxonomy.append({"task_id": index, "panel": row["source_panel"], "environment": row["environment"].capitalize(),
                         "biosample_accession": sample, "benchmark_project_id": row["bioproject"],
                         "source_bioproject_accession": row["bioproject"], "run_accession": run,
                         "input_fasta": str(fasta), "input_fasta_sha256": fasta_digest(fasta),
                         "report_path": str(out / "taxonomy/reports" / f"{sample}.report.tsv"),
                         "classification_path": str(out / "taxonomy/classifications" / f"{sample}.kraken.tsv.gz")})
        embeddings.append({"run_accession": run, "biosample_accession": sample, "fasta_path": str(fasta)})
    write(out / "taxonomy/kraken2_frag4000_biosample_manifest.tsv", taxonomy)
    write(out / "embedding/selected_runs_input.tsv", embeddings)
    print(f"Prepared {len(groups)} PacBio inputs in {out}")


if __name__ == "__main__":
    main()
