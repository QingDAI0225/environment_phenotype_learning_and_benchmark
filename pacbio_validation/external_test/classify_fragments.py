"""Classify one PacBio sample with the benchmark Kraken2 reference."""
import argparse
import csv
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workspace = Path(os.environ.get("BENCHMARK_WORKSPACE", "."))
    parser.add_argument("--manifest", type=Path, default=workspace / "pacbio_validation/external_test/taxonomy/kraken2_frag4000_biosample_manifest.tsv")
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not 1 <= args.task_id <= len(rows) or args.threads < 1:
        parser.error("Invalid task ID or thread count")
    row = rows[args.task_id - 1]
    fasta = Path(row["input_fasta"])
    if hashlib.sha256(fasta.read_bytes()).hexdigest() != row["input_fasta_sha256"]:
        raise ValueError(f"Input FASTA changed: {fasta}")
    with fasta.open() as handle:
        expected = {line[1:].split()[0] for line in handle if line.startswith(">")}
    report, output = Path(row["report_path"]), Path(row["classification_path"])
    report.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder)
        subprocess.run(["kraken2", "--db", str(args.db), "--memory-mapping", "--threads", str(args.threads),
                        "--report", str(tmp / "report"), "--output", str(tmp / "reads"), str(fasta)], check=True)
        with (tmp / "reads").open() as handle:
            ids = [line.split("\t")[1] for line in handle]
        if len(ids) != 2000 or set(ids) != expected or not (tmp / "report").stat().st_size:
            raise ValueError(f"Incomplete Kraken2 output for {fasta}")
        with (tmp / "reads").open("rb") as src, (tmp / "reads.gz").open("wb") as dst:
            with gzip.GzipFile(filename="", fileobj=dst, mode="wb", mtime=0) as archive:
                shutil.copyfileobj(src, archive)
        (tmp / "report").replace(report)
        (tmp / "reads.gz").replace(output)
    print(row["biosample_accession"], report, output)


if __name__ == "__main__":
    main()
