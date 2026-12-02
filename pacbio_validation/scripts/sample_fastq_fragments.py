#!/usr/bin/env python3
"""Uniformly sample PacBio reads and one random fixed-length window per read.

The input is streamed once. Reservoir sampling gives every qualifying read the
same inclusion probability without loading the full FASTQ into memory.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
REGISTER = BASE / "data/screen_20261005/final_confirmed_samples.tsv"
DNA = re.compile(r"^[ACGTN]+$")
SELECTION_FIELDS = (
    "run_accession", "biosample", "source_record_number", "source_read_id",
    "read_length", "window_start_0based", "window_end_exclusive", "fasta_id",
)


@dataclass(frozen=True)
class SelectedRead:
    record_number: int
    read_id: str
    read_length: int
    window_start: int
    sequence: str


class DigestingReader:
    """Hash compressed bytes as gzip consumes them, avoiding a second disk pass."""

    def __init__(self, handle):
        self.handle = handle
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        data = self.handle.read(size)
        self.digest.update(data)
        return data


def fastq_records(handle, run: str, malformed: list[dict[str, object]]):
    record_number = 0
    pending_header = ""
    while (header := pending_header or handle.readline()):
        pending_header = ""
        record_number += 1
        sequence = handle.readline()
        plus = handle.readline()
        if not sequence or not plus:
            raise ValueError(f"truncated FASTQ record {record_number}")
        if not header.startswith("@"):
            raise ValueError(f"malformed FASTQ record {record_number}")
        sequence = sequence.rstrip("\r\n").upper()
        read_id = header[1:].strip().split()[0]
        if plus.startswith(f"@{run}."):
            # Some ENA-derived FASTQs contain a sequence immediately followed
            # by the next read header, with no '+' or quality line. Keep the
            # next header and exclude only the incomplete source record.
            malformed.append({"source_record_number": record_number,
                              "source_read_id": read_id,
                              "reason": "missing_plus_and_quality"})
            if len(malformed) > 1000:
                raise ValueError(f"more than 1000 malformed FASTQ records in {run}")
            pending_header = plus
            continue
        if not plus.startswith("+"):
            raise ValueError(f"malformed FASTQ record {record_number}")
        quality = handle.readline()
        if not quality:
            raise ValueError(f"truncated FASTQ record {record_number}")
        if quality.startswith(f"@{run}.") and len(quality.rstrip("\r\n")) != len(sequence):
            malformed.append({"source_record_number": record_number,
                              "source_read_id": read_id,
                              "reason": "missing_quality"})
            if len(malformed) > 1000:
                raise ValueError(f"more than 1000 malformed FASTQ records in {run}")
            pending_header = quality
            continue
        if len(sequence) != len(quality.rstrip("\r\n")):
            raise ValueError(f"sequence/quality length mismatch at FASTQ record {record_number}")
        if not read_id:
            raise ValueError(f"empty read ID at FASTQ record {record_number}")
        yield record_number, read_id, sequence


def seed_for_run(base_seed: int, run: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{base_seed}:{run}".encode()).digest(), "big")


def select_reads(path: Path, run: str, base_seed: int, count: int, length: int):
    rng = random.Random(seed_for_run(base_seed, run))
    reservoir: list[SelectedRead] = []
    scanned = qualifying = invalid_bases = 0
    malformed: list[dict[str, object]] = []
    with path.open("rb") as raw:
        source = DigestingReader(raw)
        with gzip.open(source, "rt", encoding="utf-8", errors="replace", newline="") as handle:
            for record_number, read_id, sequence in fastq_records(handle, run, malformed):
                scanned += 1
                if len(sequence) < length:
                    continue
                if not DNA.fullmatch(sequence):
                    invalid_bases += 1
                    continue
                qualifying += 1
                if len(reservoir) < count:
                    chosen = True
                    slot = len(reservoir)
                else:
                    slot = rng.randrange(qualifying)
                    chosen = slot < count
                if chosen:
                    start = rng.randrange(len(sequence) - length + 1)
                    item = SelectedRead(
                        record_number, read_id, len(sequence), start,
                        sequence[start : start + length],
                    )
                    if slot == len(reservoir):
                        reservoir.append(item)
                    else:
                        reservoir[slot] = item
        compressed_sha256 = source.digest.hexdigest()
    if len(reservoir) != count:
        raise ValueError(f"{run}: only {qualifying} qualifying reads; need {count}")
    reservoir.sort(key=lambda read: read.record_number)
    return reservoir, {
        "reads_scanned": scanned,
        "reads_qualifying": qualifying,
        "reads_rejected_invalid_bases": invalid_bases,
        "reads_malformed_skipped": len(malformed),
        "malformed_records": malformed,
        "input_compressed_sha256": compressed_sha256,
    }


def load_row(manifest: Path, run: str | None, task_id: int | None) -> dict[str, str]:
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if task_id is not None:
        if task_id < 1 or task_id > len(rows):
            raise ValueError(f"task-id {task_id} outside 1..{len(rows)}")
        row = rows[task_id - 1]
    else:
        matches = [row for row in rows if row.get("run") == run]
        if len(matches) != 1:
            raise ValueError(f"expected one manifest row for run {run}; found {len(matches)}")
        row = matches[0]
    required = ("panel", "environment", "bioproject", "biosample", "run")
    if any(not row.get(field) for field in required):
        raise ValueError(f"manifest row lacks one of {required}")
    return row


def write_outputs(out_dir: Path, row: dict[str, str], selected: list[SelectedRead],
                  stats: dict[str, object], input_path: Path, seed: int, length: int,
                  overwrite: bool = False) -> None:
    run = row["run"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = out_dir / f"{run}.fragments.fasta"
    selection_path = out_dir / f"{run}.selection.tsv"
    summary_path = out_dir / f"{run}.summary.json"
    if not overwrite and any(path.exists() for path in (fasta_path, selection_path, summary_path)):
        raise FileExistsError(f"output for {run} already exists in {out_dir}; use --overwrite to replace it")
    fasta_tmp = fasta_path.with_suffix(".fasta.tmp")
    selection_tmp = selection_path.with_suffix(".tsv.tmp")
    summary_tmp = summary_path.with_suffix(".json.tmp")
    label = f"frag{length}_random_window_readlen_ge_{length}"
    try:
        with fasta_tmp.open("w") as fasta, selection_tmp.open("w", newline="") as selection:
            writer = csv.DictWriter(selection, fieldnames=SELECTION_FIELDS, delimiter="\t")
            writer.writeheader()
            for index, read in enumerate(selected, 1):
                fasta_id = (
                    f"{run}|{label}|read{index:06d}|orig_len={read.read_length}"
                    f"|window_start={read.window_start}|shift0"
                )
                fasta.write(f">{fasta_id}\n")
                for offset in range(0, length, 80):
                    fasta.write(read.sequence[offset : offset + 80] + "\n")
                writer.writerow({
                    "run_accession": run, "biosample": row["biosample"],
                    "source_record_number": read.record_number, "source_read_id": read.read_id,
                    "read_length": read.read_length, "window_start_0based": read.window_start,
                    "window_end_exclusive": read.window_start + length, "fasta_id": fasta_id,
                })
        summary = {
            "panel": row["panel"], "environment": row["environment"],
            "bioproject": row["bioproject"], "biosample": row["biosample"],
            "run_accession": run, "input_fastq": str(input_path.resolve()),
            "input_compressed_bytes": input_path.stat().st_size,
            "base_seed": seed, "derived_run_seed_sha256": hashlib.sha256(f"{seed}:{run}".encode()).hexdigest(),
            "selection_method": "uniform_reservoir_over_all_qualifying_reads",
            "window_method": "uniform_start_per_selected_read",
            "fragment_length": length, "reads_selected": len(selected),
            "fasta_records": len(selected), "orientation": "forward_only", **stats,
            "fasta_sha256": hashlib.sha256(fasta_tmp.read_bytes()).hexdigest(),
            "selection_tsv_sha256": hashlib.sha256(selection_tmp.read_bytes()).hexdigest(),
        }
        summary_tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        os.replace(fasta_tmp, fasta_path)
        os.replace(selection_tmp, selection_path)
        os.replace(summary_tmp, summary_path)
    finally:
        for path in (fasta_tmp, selection_tmp, summary_tmp):
            path.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matching_sample(outputs, input_path, row, args) -> bool:
    fasta, selection, receipt = outputs
    expected = {key: row[key] for key in ("panel", "environment", "bioproject", "biosample")}
    expected.update(run_accession=row["run"], base_seed=args.seed, fragment_length=args.fragment_len,
                    reads_selected=args.reads_per_run, fasta_records=args.reads_per_run,
                    input_compressed_bytes=input_path.stat().st_size)
    try:
        summary = json.loads(receipt.read_text())
        return (isinstance(summary, dict) and all(summary.get(k) == v for k, v in expected.items())
                and file_sha256(fasta) == summary.get("fasta_sha256")
                and file_sha256(selection) == summary.get("selection_tsv_sha256")
                and file_sha256(input_path) == summary.get("input_compressed_sha256"))
    except (FileNotFoundError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REGISTER)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run")
    target.add_argument("--task-id", type=int, help="1-based row in the frozen manifest")
    parser.add_argument("--download-root", type=Path, default=BASE / "downloads")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--reads-per-run", type=int, default=2000)
    parser.add_argument("--fragment-len", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261006)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true")
    mode.add_argument("--resume", action="store_true",
                      help="Reuse matching samples and recompute incomplete outputs or changed inputs.")
    args = parser.parse_args()
    if args.reads_per_run < 1 or args.fragment_len < 1:
        parser.error("--reads-per-run and --fragment-len must be positive")
    row = load_row(args.manifest, args.run, args.task_id)
    run = row["run"]
    input_path = args.download_root.joinpath(
        row["panel"], row["environment"], row["bioproject"], row["biosample"],
        f"{run}.fastq.gz",
    )
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    locks = args.out_dir / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{run}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sample_run(args, row, input_path)


def sample_run(args, row, input_path) -> None:
    run = row["run"]
    outputs = [args.out_dir / f"{run}.{suffix}" for suffix in
               ("fragments.fasta", "selection.tsv", "summary.json")]
    if args.resume and matching_sample(outputs, input_path, row, args):
        print(f"[SKIP] {run}: input, sampling settings and outputs match", flush=True)
        return
    if not (args.resume or args.overwrite) and any(path.exists() for path in outputs):
        raise FileExistsError(f"output already exists for {run}; pass --overwrite to recompute")
    selected, stats = select_reads(input_path, run, args.seed, args.reads_per_run, args.fragment_len)
    write_outputs(args.out_dir, row, selected, stats, input_path, args.seed, args.fragment_len,
                  overwrite=args.overwrite or args.resume)
    print(
        f"[OK] {run} biosample={row['biosample']} selected={len(selected)} "
        f"qualifying={stats['reads_qualifying']} scanned={stats['reads_scanned']} "
        f"out={outputs[0]}", flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise
