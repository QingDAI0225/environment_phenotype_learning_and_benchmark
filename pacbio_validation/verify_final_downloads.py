#!/usr/bin/env python3
"""Verify byte counts and gzip CRCs for the selected PacBio FASTQs, then refresh their timestamps."""
import argparse
import csv
import gzip
import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from download_final_data import PANEL_ROOT, SOURCE, download_path, read_manifest, remote_sizes, stamp


def expected_sizes(root, rows):
    selected = {r["run"]: r for r in rows}
    sizes = remote_sizes(root / "remote_size_manifest.tsv", selected)
    last = {}
    status = root / "download_status.tsv"
    if status.is_file():
        with status.open(newline="") as handle:
            for record in csv.DictReader(handle, delimiter="\t"):
                run = record["run"]
                if run in selected and record["url"] == selected[run]["public_fastq_url"] and (
                        record["relative_path"] == str(download_path(selected[run]))):
                    last[run] = record
    for run, record in last.items():
        if record["status"] in ("downloaded", "already_complete"):
            size = int(record["expected_bytes"])
            if size <= 0 or int(record["actual_bytes"]) != size or sizes.setdefault(run, size) != size:
                raise ValueError(f"Conflicting download sizes for {run} in {root}")
    return sizes


def check_crc(row):
    try:
        with Path(row["path"]).open("rb") as raw:
            if raw.read(2) != b"\x1f\x8b":
                raise gzip.BadGzipFile("Missing gzip signature")
            raw.seek(0)
            with gzip.GzipFile(fileobj=raw) as stream:
                while stream.read(8 * 1024 * 1024):
                    pass
        row["status"] = "ok"
    except (OSError, EOFError, zlib.error) as exc:
        row.update(status="invalid_gzip", error=str(exc))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=SOURCE)
    parser.add_argument("--download-root", type=Path, default=PANEL_ROOT / "downloads")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or not args.download_root.is_dir():
        parser.error("Provide an existing download directory and at least one worker")
    rows = read_manifest(args.manifest)
    sizes = expected_sizes(args.download_root, rows)
    checked = []
    for row in rows:
        path = args.download_root / download_path(row)
        expected = sizes.get(row["run"])
        actual = path.stat().st_size if path.is_file() else None
        status = "pending_crc"
        if actual is None:
            status = "missing"
        elif expected is None:
            status = "missing_expected_size"
        elif expected != actual:
            status = "wrong_size"
        checked.append({**{k: row[k] for k in ("panel", "environment", "bioproject", "biosample", "run")},
                        "path": str(path), "expected_bytes": expected, "bytes": actual, "status": status, "error": ""})
    if all(row["status"] == "pending_crc" for row in checked):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            checked = list(pool.map(check_crc, checked))
    report = args.download_root / "verification.tsv"
    with report.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(checked[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(checked)
    failures = [f"{r['run']} ({r['status']})" for r in checked if r["status"] not in ("ok", "pending_crc")]
    if failures:
        raise SystemExit(f"Verification failed: {', '.join(failures)}. See {report}")
    for row in checked:
        os.utime(row["path"], None)
    message = f"{stamp()}\tVerified and touched {len(checked)} FASTQ files from {args.manifest.resolve()}"
    (args.download_root / "touch_complete.txt").write_text(message + "\n")
    print(message)


if __name__ == "__main__":
    main()
