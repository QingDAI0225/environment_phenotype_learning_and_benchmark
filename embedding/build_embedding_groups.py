#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def safe_sample_id(raw: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in raw)


def sample_id_from_fasta(path: Path, suffix: str) -> str:
    name = path.name
    if suffix and name.endswith(suffix):
        name = name[: -len(suffix)]
    else:
        for ext in (".fasta.gz", ".fa.gz", ".fna.gz", ".fasta", ".fa", ".fna"):
            if name.endswith(ext):
                name = name[: -len(ext)]
                break
    return safe_sample_id(name)


def rows_from_manifest(args: argparse.Namespace) -> list[dict[str, str]]:
    rows = read_tsv(Path(args.input_manifest))
    out: list[dict[str, str]] = []
    for idx, row in enumerate(rows, start=1):
        fasta_value = row.get(args.fasta_path_column, "")
        if not fasta_value:
            raise RuntimeError(f"row {idx} missing FASTA column {args.fasta_path_column!r}")
        fasta_path = Path(fasta_value.split(";")[0])
        sample_id = (
            row.get(args.sample_id_column, "")
            or row.get("biosample_accession", "")
            or row.get("run_accession", "")
            or sample_id_from_fasta(fasta_path, args.fasta_suffix)
        )
        run_accession = row.get("run_accession", "") or sample_id
        out.append(
            {
                "run_accession": safe_sample_id(run_accession),
                "sample_id": safe_sample_id(sample_id),
                "source_fasta": str(fasta_path),
            }
        )
    return out


def rows_from_dir(args: argparse.Namespace) -> list[dict[str, str]]:
    fasta_dir = Path(args.sampled_fasta_dir)
    patterns = [token.strip() for token in args.fasta_glob.split(",") if token.strip()]
    fastas: list[Path] = []
    for pattern in patterns:
        fastas.extend(sorted(fasta_dir.glob(pattern)))
    fastas = sorted(set(fastas))
    if not fastas:
        raise RuntimeError(f"No FASTA files found in {fasta_dir} with patterns {patterns}")
    return [
        {
            "run_accession": sample_id_from_fasta(path, args.fasta_suffix),
            "sample_id": sample_id_from_fasta(path, args.fasta_suffix),
            "source_fasta": str(path),
        }
        for path in fastas
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build selected-runs and group manifests for Evo2 embedding from per-sample FASTA files."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-manifest", help="TSV containing FASTA paths.")
    source.add_argument("--sampled-fasta-dir", help="Directory containing one FASTA per sample.")
    parser.add_argument("--fasta-path-column", default="fasta_path")
    parser.add_argument("--sample-id-column", default="biosample_accession")
    parser.add_argument("--fasta-glob", default="*.fasta,*.fa,*.fna")
    parser.add_argument("--fasta-suffix", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--group-size", type=int, default=12)
    parser.add_argument("--copy-mode", choices=["symlink", "copy"], default="symlink")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = rows_from_manifest(args) if args.input_manifest else rows_from_dir(args)
    if not rows:
        raise RuntimeError("no rows to embed")

    out_dir = Path(args.out_dir)
    input_dir = out_dir / "input_fragments"
    group_dir = out_dir / "group_manifests"
    input_dir.mkdir(parents=True, exist_ok=True)
    group_dir.mkdir(parents=True, exist_ok=True)

    selected_rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for row in rows:
        run_accession = row["run_accession"]
        if run_accession in seen:
            raise RuntimeError(f"duplicate run_accession/sample id after sanitization: {run_accession}")
        seen.add(run_accession)
        source_fasta = Path(row["source_fasta"]).resolve()
        if not source_fasta.exists():
            raise FileNotFoundError(source_fasta)
        link = input_dir / f"{run_accession}.fragments.fasta"
        if link.exists() or link.is_symlink():
            link.unlink()
        if args.copy_mode == "copy":
            link.write_bytes(source_fasta.read_bytes())
        else:
            link.symlink_to(source_fasta)
        selected_rows.append(
            {
                "run_accession": run_accession,
                "sample_id": row["sample_id"],
                "source_fasta": str(source_fasta),
                "input_fasta": str(link),
            }
        )

    write_tsv(
        out_dir / "selected_runs.tsv",
        selected_rows,
        ["run_accession", "sample_id", "source_fasta", "input_fasta"],
    )

    group_rows: list[dict[str, object]] = []
    n_groups = math.ceil(len(selected_rows) / args.group_size)
    for group_idx in range(n_groups):
        group_slice = selected_rows[group_idx * args.group_size : (group_idx + 1) * args.group_size]
        group_path = group_dir / f"group_{group_idx + 1:03d}.tsv"
        write_tsv(group_path, [{"run_accession": row["run_accession"]} for row in group_slice], ["run_accession"])
        group_rows.append(
            {
                "group_id": group_idx + 1,
                "group_manifest": str(group_path),
                "n_samples": len(group_slice),
                "sample_ids": ",".join(str(row["sample_id"]) for row in group_slice),
            }
        )
    write_tsv(out_dir / "group_index.tsv", group_rows, ["group_id", "group_manifest", "n_samples", "sample_ids"])
    print(f"Wrote {len(selected_rows)} samples and {len(group_rows)} embedding groups under {out_dir}")


if __name__ == "__main__":
    main()
