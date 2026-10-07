#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
from pathlib import Path


READ_ID_RE = re.compile(r"(?:^|\|)(read\d{6})(?:\||$)")


def file_hash(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def core_md5_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle, delimiter="\t")
            if row["relative_path"].startswith("core/frag4000_by_biosample/")
        ]
    if len(rows) != 150:
        raise RuntimeError(f"Expected 150 core FASTA identities, found {len(rows)}")
    return rows


def expected_ids() -> set[str]:
    return {f"read{index:06d}" for index in range(1, 2001)}


def fasta_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    header = ""
    sequence_length = 0

    def finish_record() -> None:
        nonlocal header, sequence_length
        if not header:
            return
        match = READ_ID_RE.search(header)
        if match is None:
            raise RuntimeError(f"Missing stable read ID in {path}: {header}")
        read_id = match.group(1)
        if read_id in ids:
            raise RuntimeError(f"Duplicate read ID in {path}: {read_id}")
        if sequence_length != 4000:
            raise RuntimeError(
                f"Expected a 4,000-nt fragment in {path} for {read_id}, saw {sequence_length}"
            )
        ids.add(read_id)

    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if line.startswith(">"):
                finish_record()
                header = line[1:]
                sequence_length = 0
            else:
                if not header:
                    raise RuntimeError(f"Sequence before first FASTA header in {path}")
                sequence_length += len(line)
    finish_record()
    if ids != expected_ids():
        missing = sorted(expected_ids() - ids)[:10]
        extra = sorted(ids - expected_ids())[:10]
        raise RuntimeError(f"Unexpected FASTA IDs in {path}; missing={missing}, extra={extra}")
    return ids


def classification_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with gzip.open(path, "rt") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            fields = raw_line.rstrip("\n").split("\t")
            if len(fields) != 5 or fields[0] not in {"C", "U"}:
                raise RuntimeError(f"Malformed Kraken2 row {path}:{line_number}")
            match = READ_ID_RE.search(fields[1])
            if match is None:
                raise RuntimeError(f"Missing stable read ID at {path}:{line_number}")
            read_id = match.group(1)
            if read_id in ids:
                raise RuntimeError(f"Duplicate Kraken2 read ID in {path}: {read_id}")
            try:
                int(fields[2])
            except ValueError as exc:
                raise RuntimeError(f"Non-numeric Kraken2 taxid at {path}:{line_number}") from exc
            ids.add(read_id)
    if ids != expected_ids():
        missing = sorted(expected_ids() - ids)[:10]
        extra = sorted(ids - expected_ids())[:10]
        raise RuntimeError(f"Unexpected Kraken2 IDs in {path}; missing={missing}, extra={extra}")
    return ids


def valid_report(path: Path) -> None:
    rows = 0
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if len(line.rstrip("\n").split("\t")) != 6:
                raise RuntimeError(f"Malformed Kraken2 report row {path}:{line_number}")
            rows += 1
    if rows == 0:
        raise RuntimeError(f"Empty Kraken2 report: {path}")


def command_audit_inputs(args: argparse.Namespace) -> None:
    fasta_dir = Path(args.fasta_dir)
    audit_rows = []
    for row in core_md5_rows(Path(args.md5_manifest)):
        relative_path = Path(row["relative_path"])
        fasta = fasta_dir / relative_path.name
        if not fasta.is_file():
            raise FileNotFoundError(str(fasta))
        observed_md5 = file_hash(fasta, "md5")
        if observed_md5 != row["md5"]:
            raise RuntimeError(
                f"FASTA MD5 mismatch for {fasta}: expected={row['md5']} observed={observed_md5}"
            )
        fasta_ids(fasta)
        audit_rows.append(
            {
                "biosample_accession": fasta.stem,
                "bytes": fasta.stat().st_size,
                "md5": observed_md5,
                "n_reads": 2000,
            }
        )
    atomic_json(
        Path(args.output),
        {
            "complete": True,
            "n_samples": len(audit_rows),
            "n_reads": len(audit_rows) * 2000,
            "total_bytes": sum(int(row["bytes"]) for row in audit_rows),
            "samples": audit_rows,
        },
    )
    print("[OK] audited 150 exact core FASTAs x 2,000 4-kb fragments")


def command_check_sample(args: argparse.Namespace) -> None:
    complete = Path(args.complete)
    if not complete.is_file():
        raise RuntimeError("missing completion marker")
    payload = json.loads(complete.read_text())
    expected = {
        "biosample_accession": args.biosample,
        "input_md5": args.input_md5,
        "image_sha256": args.image_sha256,
        "database_path": str(Path(args.database).resolve()),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(f"Completion identity mismatch for {key}")
    classification = Path(args.classification)
    report = Path(args.report)
    classification_ids(classification)
    valid_report(report)
    if payload.get("classification_sha256") != file_hash(classification):
        raise RuntimeError("Classification checksum mismatch")
    if payload.get("report_sha256") != file_hash(report):
        raise RuntimeError("Report checksum mismatch")


def command_finalize_sample(args: argparse.Namespace) -> None:
    classification = Path(args.classification)
    report = Path(args.report)
    classification_ids(classification)
    valid_report(report)
    reference_match = None
    if args.reference_report:
        reference = Path(args.reference_report)
        if not reference.is_file():
            raise FileNotFoundError(str(reference))
        reference_match = file_hash(report) == file_hash(reference)
        if not reference_match:
            raise RuntimeError(f"Generated report differs from reference report: {report}")
    atomic_json(
        Path(args.complete),
        {
            "complete": True,
            "biosample_accession": args.biosample,
            "input_md5": args.input_md5,
            "image_sha256": args.image_sha256,
            "database_path": str(Path(args.database).resolve()),
            "n_reads": 2000,
            "classification_path": str(classification.resolve()),
            "classification_sha256": file_hash(classification),
            "report_path": str(report.resolve()),
            "report_sha256": file_hash(report),
            "reference_report_exact_match": reference_match,
        },
    )


def attention_pairs(path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            pair = (row["biosample_accession"], row["read_id"])
            if pair in pairs:
                raise RuntimeError(f"Duplicate attention key: {pair}")
            pairs.add(pair)
    return pairs


def command_audit_outputs(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    expected_samples = sorted(
        Path(row["relative_path"]).stem for row in core_md5_rows(Path(args.md5_manifest))
    )
    output_pairs: set[tuple[str, str]] = set()
    manifest_rows: list[dict[str, object]] = []
    for biosample in expected_samples:
        classification = out_dir / "classifications" / f"{biosample}.kraken.tsv.gz"
        report = out_dir / "reports" / f"{biosample}.report.tsv"
        complete = out_dir / "complete" / f"{biosample}.json"
        if not complete.is_file():
            raise FileNotFoundError(str(complete))
        ids = classification_ids(classification)
        valid_report(report)
        output_pairs.update((biosample, read_id) for read_id in ids)
        payload = json.loads(complete.read_text())
        if payload.get("classification_sha256") != file_hash(classification):
            raise RuntimeError(f"Classification checksum mismatch: {biosample}")
        if payload.get("report_sha256") != file_hash(report):
            raise RuntimeError(f"Report checksum mismatch: {biosample}")
        reference_match = payload.get("reference_report_exact_match")
        if reference_match is not True:
            raise RuntimeError(f"Reference report mismatch: {biosample}")
        manifest_rows.append(
            {
                "biosample_accession": biosample,
                "n_reads": len(ids),
                "classification_path": str(classification.resolve()),
                "classification_sha256": payload["classification_sha256"],
                "report_path": str(report.resolve()),
                "report_sha256": payload["report_sha256"],
            }
        )

    expected_pairs = attention_pairs(Path(args.attention))
    if output_pairs != expected_pairs:
        missing = sorted(expected_pairs - output_pairs)[:10]
        extra = sorted(output_pairs - expected_pairs)[:10]
        raise RuntimeError(f"Kraken2/attention key mismatch; missing={missing}, extra={extra}")

    manifest = out_dir / "per_read_output_manifest.tsv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(manifest_rows)
    atomic_json(
        out_dir / "COMPLETE.json",
        {
            "complete": True,
            "n_samples": len(expected_samples),
            "n_per_read_classifications": len(output_pairs),
            "n_attention_rows": len(expected_pairs),
            "attention_key_exact_match": True,
            "reference_reports_exact_match": True,
            "manifest_path": str(manifest.resolve()),
            "manifest_sha256": file_hash(manifest),
        },
    )
    print("[OK] 300,000 Kraken2 read classifications exactly match the attention keys")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    inputs = subparsers.add_parser("audit-inputs")
    inputs.add_argument("--md5-manifest", required=True)
    inputs.add_argument("--fasta-dir", required=True)
    inputs.add_argument("--output", required=True)
    inputs.set_defaults(func=command_audit_inputs)

    for name, func in (("check-sample", command_check_sample), ("finalize-sample", command_finalize_sample)):
        sample = subparsers.add_parser(name)
        sample.add_argument("--biosample", required=True)
        sample.add_argument("--input-md5", required=True)
        sample.add_argument("--image-sha256", required=True)
        sample.add_argument("--database", required=True)
        sample.add_argument("--classification", required=True)
        sample.add_argument("--report", required=True)
        sample.add_argument("--complete", required=True)
        if name == "finalize-sample":
            sample.add_argument("--reference-report", default="")
        sample.set_defaults(func=func)

    outputs = subparsers.add_parser("audit-outputs")
    outputs.add_argument("--md5-manifest", required=True)
    outputs.add_argument("--out-dir", required=True)
    outputs.add_argument("--attention", required=True)
    outputs.set_defaults(func=command_audit_outputs)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
