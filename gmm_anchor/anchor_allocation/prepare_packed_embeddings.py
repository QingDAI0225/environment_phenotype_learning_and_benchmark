#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from method_benchmark_common import load_core_rows, shift0_files, write_tsv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-index", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reads-per-sample", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260819)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def packing_implementation_sha256() -> dict[str, str]:
    script = Path(__file__).resolve()
    common = script.parents[1] / "shared" / "method_benchmark_common.py"
    return {
        "prepare_packed_embeddings.py": sha256_file(script),
        "method_benchmark_common.py": sha256_file(common),
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    complete = out_dir / "COMPLETE.json"
    if complete.is_file():
        payload = json.loads(complete.read_text())
        expected_identity = {
            "input": "shift0_L20_4kb_raw_embeddings",
            "normalization": "per_read_l2",
            "sampling_seed": args.seed,
            "reads_per_sample": args.reads_per_sample,
            "run_index_sha256": sha256_file(Path(args.run_index)),
            "implementation_sha256": packing_implementation_sha256(),
        }
        if any(payload.get(key) != value for key, value in expected_identity.items()):
            raise RuntimeError(f"Immutable packed embedding identity mismatch: {complete}")
        for name in ("embeddings.npy", "samples.tsv"):
            path = out_dir / name
            expected = payload["artifacts"][name]
            expected_sha256 = expected if isinstance(expected, str) else expected["sha256"]
            if not path.is_file() or sha256_file(path) != expected_sha256:
                raise RuntimeError(f"Packed embedding completion mismatch: {path}")
        print(f"[SKIP] verified {complete}")
        return

    rows = sorted(
        load_core_rows(Path(args.run_index)),
        key=lambda row: (row["environment"], row["benchmark_project_id"], row["biosample_accession"]),
    )
    if len(rows) != 150:
        raise RuntimeError(f"Expected 150 core samples, saw {len(rows)}")
    matrix_tmp = out_dir / "embeddings.npy.tmp"
    matrix = np.lib.format.open_memmap(
        matrix_tmp,
        mode="w+",
        dtype=np.float32,
        shape=(len(rows) * args.reads_per_sample, 4096),
    )
    sample_rows = []
    for sample_index, row in enumerate(rows):
        files = shift0_files(Path(row["embedding_path_l20_frag4000"]), "L20")
        if len(files) < args.reads_per_sample:
            raise RuntimeError(f"{row['run_accession']} has {len(files)} shift0 embeddings")
        rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(f"{args.seed}\0{row['biosample_accession']}".encode()).digest()[:8],
                "big",
            )
        )
        chosen = sorted(rng.choice(len(files), args.reads_per_sample, replace=False).tolist())
        start = sample_index * args.reads_per_sample
        for offset, file_index in enumerate(chosen):
            embedding = np.load(files[file_index]).astype(np.float32, copy=False).ravel()
            if embedding.shape != (4096,) or not np.isfinite(embedding).all():
                raise RuntimeError(f"Invalid embedding: {files[file_index]}")
            norm = float(np.linalg.norm(embedding))
            matrix[start + offset] = embedding if norm == 0.0 else embedding / norm
        sample_rows.append(
            {
                "sample_index": sample_index,
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "source_bioproject_accession": row["source_bioproject_accession"],
                "biosample_accession": row["biosample_accession"],
                "run_accession": row["run_accession"],
                "source_read_count": len(files),
                "selected_read_files_sha256": hashlib.sha256(
                    "\n".join(files[file_index].name for file_index in chosen).encode()
                ).hexdigest(),
                "row_start": start,
                "row_stop": start + args.reads_per_sample,
            }
        )
    matrix.flush()
    del matrix
    matrix_path = out_dir / "embeddings.npy"
    matrix_tmp.replace(matrix_path)
    write_tsv(out_dir / "samples.tsv", sample_rows, list(sample_rows[0]))
    payload = {
        "schema_version": 1,
        "input": "shift0_L20_4kb_raw_embeddings",
        "normalization": "per_read_l2",
        "sampling_seed": args.seed,
        "reads_per_sample": args.reads_per_sample,
        "shape": [len(rows) * args.reads_per_sample, 4096],
        "run_index_sha256": sha256_file(Path(args.run_index)),
        "artifacts": {
            "embeddings.npy": {
                "sha256": sha256_file(matrix_path),
                "size_bytes": matrix_path.stat().st_size,
            },
            "samples.tsv": {
                "sha256": sha256_file(out_dir / "samples.tsv"),
                "size_bytes": (out_dir / "samples.tsv").stat().st_size,
            },
        },
        "implementation_sha256": packing_implementation_sha256(),
    }
    temporary = complete.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(complete)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
