#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_csv_ints(raw: str) -> list[int]:
    return [int(x) for x in raw.split(",") if x.strip()]


def stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("\t".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:16], 16) % (2**32)


def fasta_records(path: Path):
    name: str | None = None
    chunks: list[str] = []
    with open_text(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        yield name, "".join(chunks)


def read_id_manifest(path: Path) -> dict[tuple[str, int, int], list[str]]:
    grouped: dict[tuple[str, int, int], list[str]] = defaultdict(list)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"biosample_accession", "chunk_count", "replicate_id", "read_id"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"read-id manifest missing columns: {sorted(missing)}")
        for row in reader:
            key = (row["biosample_accession"], int(row["chunk_count"]), int(row["replicate_id"]))
            grouped[key].append(row["read_id"])
    return grouped


def pick_fasta_path(row: dict[str, str], column: str) -> Path:
    value = row.get(column, "")
    if not value:
        raise RuntimeError(f"missing FASTA path column {column!r} for {row.get('biosample_accession', '<unknown>')}")
    # Some manifests store semicolon-separated candidate paths. Use the first.
    return Path(value.split(";")[0])


def extract_by_ids(fasta_path: Path, wanted_ids: list[str], out_fasta: Path) -> list[str]:
    wanted = set(wanted_ids)
    seen: dict[str, str] = {}
    for name, seq in fasta_records(fasta_path):
        if name in wanted:
            seen[name] = seq
    missing = [rid for rid in wanted_ids if rid not in seen]
    if missing:
        raise RuntimeError(f"{fasta_path} missing {len(missing)} requested reads; first missing: {missing[:3]}")
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    with out_fasta.open("w") as handle:
        for rid in wanted_ids:
            handle.write(f">{rid}\n{seen[rid]}\n")
    return wanted_ids


def sample_by_seed(fasta_path: Path, k: int, seed: int, out_fasta: Path) -> list[str]:
    records = list(fasta_records(fasta_path))
    if len(records) < k:
        raise RuntimeError(f"{fasta_path} has {len(records)} records, fewer than requested k={k}")
    rng = random.Random(seed)
    selected = sorted(rng.sample(range(len(records)), k))
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    chosen_ids: list[str] = []
    with out_fasta.open("w") as handle:
        for idx in selected:
            name, seq = records[idx]
            chosen_ids.append(name)
            handle.write(f">{name}\n{seq}\n")
    return chosen_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build benchmark saturation FASTA subsets. If --read-id-manifest is supplied, "
            "the output exactly follows those read IDs; otherwise the script generates a new "
            "deterministic sample using --base-seed."
        )
    )
    parser.add_argument("--input-manifest", required=True, help="TSV with biosample/run metadata and FASTA paths.")
    parser.add_argument("--fasta-path-column", default="fragment_fasta_paths")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--k-list", default="5,10,20,50,100,300,500,1000,1500")
    parser.add_argument("--replicate-list", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--read-id-manifest", default="", help="Optional TSV locking exact read IDs.")
    parser.add_argument("--base-seed", type=int, default=20260710)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_manifest = Path(args.input_manifest)
    output_dir = Path(args.output_dir)
    k_values = parse_csv_ints(args.k_list)
    replicate_ids = parse_csv_ints(args.replicate_list)
    rows = read_tsv(input_manifest)
    if not rows:
        raise RuntimeError(f"empty input manifest: {input_manifest}")

    locked_ids = read_id_manifest(Path(args.read_id_manifest)) if args.read_id_manifest else None
    fasta_dir = output_dir / "subsampled_fastas"
    task_rows: list[dict[str, object]] = []
    id_rows: list[dict[str, object]] = []

    for row in rows:
        biosample = row["biosample_accession"]
        fasta_path = pick_fasta_path(row, args.fasta_path_column)
        env = row.get("environment") or row.get("curated_environment") or ""
        project = row.get("benchmark_project_id") or row.get("bioproject_accession") or row.get("source_bioproject_accession") or ""
        run = row.get("run_accession", "")
        for k in k_values:
            for rep in replicate_ids:
                out_fasta = fasta_dir / f"k{k}" / f"rep{rep:02d}" / f"{biosample}.k{k}.rep{rep:02d}.fasta"
                if out_fasta.exists() and not args.force:
                    chosen_ids = [name for name, _seq in fasta_records(out_fasta)]
                elif locked_ids is not None:
                    key = (biosample, k, rep)
                    if key not in locked_ids:
                        raise RuntimeError(f"read-id manifest has no entry for biosample={biosample}, k={k}, rep={rep}")
                    chosen_ids = extract_by_ids(fasta_path, locked_ids[key], out_fasta)
                else:
                    seed = stable_seed(args.base_seed, biosample, k, rep)
                    chosen_ids = sample_by_seed(fasta_path, k, seed, out_fasta)
                task_rows.append(
                    {
                        "chunk_count": k,
                        "replicate_id": rep,
                        "biosample_accession": biosample,
                        "environment": env,
                        "benchmark_project_id": project,
                        "run_accession": run,
                        "fasta_path": str(out_fasta),
                        "sampling_mode": "locked_read_id_manifest" if locked_ids is not None else "deterministic_resample",
                    }
                )
                for read_id in chosen_ids:
                    id_rows.append(
                        {
                            "biosample_accession": biosample,
                            "chunk_count": k,
                            "replicate_id": rep,
                            "read_id": read_id,
                        }
                    )

    write_tsv(
        output_dir / "saturation_subset_manifest.tsv",
        task_rows,
        [
            "chunk_count",
            "replicate_id",
            "biosample_accession",
            "environment",
            "benchmark_project_id",
            "run_accession",
            "fasta_path",
            "sampling_mode",
        ],
    )
    write_tsv(
        output_dir / "sampled_read_id_manifest.tsv",
        id_rows,
        ["biosample_accession", "chunk_count", "replicate_id", "read_id"],
    )


if __name__ == "__main__":
    main()
