#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def parse_vdb_line(line: str) -> tuple[int | None, str | None]:
    line = line.strip()
    if not line or "READ" not in line:
        return None, None
    read_len = None
    seq = None
    if "READ_LEN" in line:
        match = re.search(r"READ_LEN[^0-9]*(\d+)", line)
        if match:
            read_len = int(match.group(1))
    if re.search(r"\bREAD\b", line):
        match = re.search(r"\bREAD\b[^A-Za-z]*([A-Za-z.=]+)", line)
        if match:
            candidate = match.group(1).replace(".", "N").replace("=", "N").upper()
            if re.fullmatch(r"[ACGTN]+", candidate):
                seq = candidate
    if read_len is None or seq is None:
        fields = [field.strip() for field in line.split("\t")]
        for field in fields:
            if read_len is None and field.isdigit():
                value = int(field)
                if value >= 100:
                    read_len = value
            if seq is None:
                candidate = field.replace(".", "N").replace("=", "N").upper()
                if len(candidate) >= 100 and re.fullmatch(r"[ACGTN]+", candidate):
                    seq = candidate
    return read_len, seq


def wrap(seq: str, width: int = 80) -> str:
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def revcomp(seq: str) -> str:
    return seq.translate(RC_TABLE)[::-1].upper()


def load_run(selected_runs: Path, task_id: int) -> dict[str, str]:
    with selected_runs.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return rows[task_id - 1]


def emit_fragments(handle, run: str, label: str, read_no: int, read_len: int, seq: str, fragment_len: int) -> int:
    # The larger follow-up pass emits only shift0 and its reverse complement.
    # The pilot pass showed shift1 and shift2 were nearly identical to shift0
    # by cosine similarity, so keeping them would add storage and GPU cost with
    # little additional signal.
    initial = seq[:fragment_len].upper()
    fragments = [
        ("shift0", initial),
        ("shift0_rc", revcomp(initial)),
    ]
    written = 0
    for tag, frag in fragments:
        if len(frag) != fragment_len:
            raise ValueError(f"Fragment length error for {run} {label} read {read_no} {tag}")
        header = f">{run}|{label}|read{read_no:06d}|orig_len={read_len}|{tag}"
        handle.write(f"{header}\n{wrap(frag)}\n")
        written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-runs", required=True)
    parser.add_argument("--sra-path", type=Path, help="Local SRA file for this run")
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--fragment-len", type=int, required=True)
    parser.add_argument("--reads-per-run", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-scan", type=int, default=0, help="0 means no limit")
    args = parser.parse_args()

    row = load_run(Path(args.selected_runs), args.task_id)
    run = row["run_accession"]
    sra_path = args.sra_path or Path(row["sra_path"])
    if not sra_path.exists():
        raise FileNotFoundError(sra_path)

    label = f"frag{args.fragment_len}_shift0_rc_readlen_ge_{args.fragment_len}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fasta = out_dir / f"{run}.fragments.fasta"
    summary_tsv = out_dir / f"{run}.summary.tsv"

    min_read_len = args.fragment_len
    selected = 0
    scanned = 0
    fragments = 0
    cmd = ["vdb-dump", str(sra_path), "-T", "SEQUENCE", "-C", "READ_LEN,READ"]
    print(f"[INFO] running: {' '.join(cmd)}", file=sys.stderr)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1024 * 1024)
    assert proc.stdout is not None

    pending_len = None
    with out_fasta.open("w") as out:
        for line in proc.stdout:
            read_len, seq = parse_vdb_line(line)
            if read_len is not None:
                pending_len = read_len
            if seq is None:
                continue
            if pending_len is None:
                pending_len = len(seq)
            scanned += 1
            if pending_len >= min_read_len and len(seq) >= min_read_len:
                selected += 1
                fragments += emit_fragments(out, run, label, selected, pending_len, seq, args.fragment_len)
            pending_len = None
            if selected >= args.reads_per_run:
                break
            if args.max_scan and scanned >= args.max_scan:
                break

    proc.stdout.close()
    stderr = proc.stderr.read() if proc.stderr is not None else ""
    proc.terminate()
    rc = proc.wait(timeout=10)
    if rc not in (0, -15) and selected < args.reads_per_run:
        raise RuntimeError(f"vdb-dump failed with exit {rc}\n{stderr}")
    if selected < args.reads_per_run:
        raise RuntimeError(f"{run} selected only {selected}/{args.reads_per_run} reads for {label}")

    with summary_tsv.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "run_accession",
                "environment_primary",
                "fragment_len",
                "min_read_len",
                "reads_selected",
                "fragments_written",
                "tags_written",
                "reads_scanned",
                "sra_path",
            ]
        )
        writer.writerow(
            [
                run,
                (row.get("environment_primary") or row.get("environment", "")),
                args.fragment_len,
                min_read_len,
                selected,
                fragments,
                "shift0,shift0_rc",
                scanned,
                str(sra_path),
            ]
        )
    print(f"[OK] {run} fragment_len={args.fragment_len} reads={selected} fragments={fragments} scanned={scanned}")


if __name__ == "__main__":
    main()
