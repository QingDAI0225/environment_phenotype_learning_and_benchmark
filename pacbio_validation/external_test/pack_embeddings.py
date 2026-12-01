#!/usr/bin/env python3
"""Pack 2,000 Evo2 read embeddings per PacBio sample with the core L2 rule."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
OUT = ROOT / "pacbio_validation/external_test"
MANIFEST = OUT / "taxonomy/kraken2_frag4000_biosample_manifest.tsv"
EMBEDDINGS = OUT / "embedding/blocks20_mlp_l3/frag4000_pacbio2000/output_batch32"
PACKED = OUT / "packed_panel"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    with MANIFEST.open(newline="") as handle:
        rows = sorted(csv.DictReader(handle, delimiter="\t"), key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]))
    if not rows or len({r["biosample_accession"] for r in rows}) != len(rows):
        raise RuntimeError("Expected distinct PacBio BioSamples")
    PACKED.mkdir(parents=True, exist_ok=True)
    sources = []
    for row in rows:
        base = EMBEDDINGS / row["run_accession"] / "packed_sample_matrix"
        matrix, record_rows, complete = base / "embeddings.npy", base / "rows.jsonl", base / "complete.json"
        if not all(path.is_file() for path in (matrix, record_rows, complete)):
            raise FileNotFoundError(base)
        audit = json.loads(complete.read_text())
        if audit["n_rows"] != 2000 or audit["layer"] != "blocks.20.mlp.l3":
            raise RuntimeError(f"Unexpected packed sample: {base}")
        sources.append({"run": row["run_accession"], "matrix_sha256": sha(matrix), "rows_sha256": sha(record_rows), "complete_sha256": sha(complete)})
    identity = {"manifest_sha256": sha(MANIFEST), "sources": sources, "n_samples": len(rows),
                "reads_per_sample": 2000, "embedding_layer": "blocks.20.mlp.l3",
                "normalization": "per_read_l2", "script_sha256": sha(Path(__file__))}
    done = PACKED / "COMPLETE.json"
    if done.is_file():
        previous = json.loads(done.read_text())
        if previous["identity"] != identity:
            raise RuntimeError("Packed panel identity changed")
        for name, digest in previous["artifacts"].items():
            if sha(PACKED / name) != digest["sha256"]:
                raise RuntimeError(f"Packed panel artifact changed: {name}")
        print("[SKIP] verified", done)
        return
    tmp = PACKED / "embeddings.tmp.npy"
    output = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(rows), 2000, 4096))
    meta = []
    for index, row in enumerate(rows):
        source = EMBEDDINGS / row["run_accession"] / "packed_sample_matrix" / "embeddings.npy"
        array = np.load(source, mmap_mode="r")
        if array.shape != (2000, 4096) or not np.isfinite(array).all():
            raise RuntimeError(f"Invalid per-read embeddings: {source}")
        values = np.asarray(array, dtype=np.float32)
        norms = np.linalg.norm(values, axis=1).astype(np.float32)
        output[index] = values / np.where(norms == 0, 1, norms)[:, None]
        meta.append({"sample_index": index, "panel": row["panel"], "environment": row["environment"],
                     "benchmark_project_id": row["benchmark_project_id"],
                     "source_bioproject_accession": row["source_bioproject_accession"],
                     "biosample_accession": row["biosample_accession"], "run_accession": row["run_accession"],
                     "source_read_count": 2000, "source_fasta_sha256": row["input_fasta_sha256"],
                     "source_embedding_sha256": sources[index]["matrix_sha256"]})
    output.flush()
    del output
    tmp.replace(PACKED / "embeddings.npy")
    with (PACKED / "samples.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(meta[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(meta)
    artifacts = {name: {"sha256": sha(PACKED / name), "size_bytes": (PACKED / name).stat().st_size}
                 for name in ("embeddings.npy", "samples.tsv")}
    done.write_text(json.dumps({"identity": identity, "shape": [len(rows), 2000, 4096], "artifacts": artifacts}, indent=2, sort_keys=True) + "\n")
    print("[COMPLETE]", done)


if __name__ == "__main__":
    main()
