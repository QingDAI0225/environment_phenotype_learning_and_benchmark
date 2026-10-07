#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch

from common import (
    TAXONOMY_INPUT_PROTOCOL, atomic_json, load_candidates, load_samples,
    sha256_file, verify_canonical_split_manifest,
)
from taxonomy_only import load_taxonomy_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--packed-dir", type=Path, required=True)
    parser.add_argument("--candidate-panel", type=Path, required=True)
    parser.add_argument("--taxonomy-candidate-panel", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pca-fit-read-cap", type=int, default=50000)
    parser.add_argument("--batch-size-samples", type=int, default=4)
    parser.add_argument("--taxonomy-batch-size-samples", type=int, default=16)
    parser.add_argument("--seeds", default="1729,271828,314159")
    args = parser.parse_args()
    load_candidates(args.candidate_panel)
    load_taxonomy_candidates(args.taxonomy_candidate_panel)
    samples, _ = load_samples(args.metadata, args.reports_dir, args.packed_dir)
    verify_canonical_split_manifest(samples, args.split_manifest)
    packed_complete = json.loads((args.packed_dir / "COMPLETE.json").read_text())
    packed_artifacts = {}
    for name in ("embeddings.npy", "samples.tsv"):
        path = args.packed_dir / name
        observed = sha256_file(path)
        declared = packed_complete["artifacts"][name]
        expected = declared if isinstance(declared, str) else declared["sha256"]
        if observed != expected:
            raise RuntimeError(f"Packed asset content hash mismatch: {path}")
        packed_artifacts[name] = {
            "sha256": observed, "size_bytes": path.stat().st_size,
        }
    code_dir = Path(__file__).resolve().parent
    implementation = {
        name: sha256_file(code_dir / name)
        for name in (
            "prepare.py", "common.py", "model.py", "taxonomy_only.py", "run.py",
            "aggregate.py", "smoke_test.py", "candidate_panel.tsv",
        )
    }
    payload = {
        "schema_version": 5,
        "method": "nested_taxonomy_fallback_or_taxonomy_residual_embedding_attention_fusion_v3",
        "taxonomy_input_protocol": TAXONOMY_INPUT_PROTOCOL,
        "metadata": {"path": str(args.metadata.resolve()), "sha256": sha256_file(args.metadata)},
        "split_manifest": {
            "path": str(args.split_manifest.resolve()),
            "sha256": sha256_file(args.split_manifest),
        },
        "reports_dir": str(args.reports_dir.resolve()),
        "report_sha256": {Path(row["report_path"]).name: sha256_file(Path(row["report_path"])) for row in samples},
        "packed_dir": str(args.packed_dir.resolve()),
        "packed_complete_sha256": sha256_file(args.packed_dir / "COMPLETE.json"),
        "packed_artifacts": packed_artifacts,
        "candidate_panel": {"path": str(args.candidate_panel.resolve()), "sha256": sha256_file(args.candidate_panel)},
        "taxonomy_candidate_panel": {
            "path": str(args.taxonomy_candidate_panel.resolve()),
            "sha256": sha256_file(args.taxonomy_candidate_panel),
        },
        "pca_fit_read_cap": args.pca_fit_read_cap,
        "batch_size_samples": args.batch_size_samples,
        "taxonomy_batch_size_samples": args.taxonomy_batch_size_samples,
        "seeds": [int(value) for value in args.seeds.split(",")],
        "implementation_sha256": implementation,
        "software": {
            "python": platform.python_version(), "numpy": np.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__,
        },
        "input_relationship": "sample_paired_not_read_paired",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "run_manifest.json"
    if path.exists() and json.loads(path.read_text()) != payload:
        raise RuntimeError(f"Immutable run manifest mismatch: {path}")
    atomic_json(path, payload)
    print(f"[READY] validated 150 sample-paired taxonomy and embedding inputs: {path}")


if __name__ == "__main__":
    main()
