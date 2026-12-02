#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from common import read_tsv, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evo2_abmil/reference_source/attention_mil"))
sys.path.insert(0, str(ROOT / "shared"))
from run_read_level_inference import apply_read_space, fit_read_space  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-packed", type=Path, required=True)
    parser.add_argument("--panel-packed", type=Path, required=True)
    parser.add_argument("--pca-dim", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.out_dir / f"pca_{args.pca_dim}"
    complete = out / "COMPLETE.json"
    identity = {
        "schema_version": 1,
        "pca_dim": args.pca_dim,
        "core_complete_sha256": sha256_file(args.core_packed / "COMPLETE.json"),
        "panel_complete_sha256": sha256_file(args.panel_packed / "COMPLETE.json"),
        "implementation_sha256": sha256_file(Path(__file__)),
    }
    if complete.is_file():
        existing = json.loads(complete.read_text())
        if existing.get("identity") != identity:
            raise RuntimeError(f"PCA cache identity mismatch: {out}")
        for name, expected in existing["artifacts"].items():
            if sha256_file(out / name) != expected:
                raise RuntimeError(f"PCA cache artifact mismatch: {out / name}")
        print(f"[SKIP] verified {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    core = np.load(args.core_packed / "embeddings.npy", mmap_mode="r")
    panel = np.load(args.panel_packed / "embeddings.npy", mmap_mode="r")
    core_samples = read_tsv(args.core_packed / "samples.tsv")
    panel_samples = read_tsv(args.panel_packed / "samples.tsv")
    if len(core_samples) != 150 or not panel_samples:
        raise ValueError("Expected 150 ONT samples and at least one PacBio sample")
    reads = 2000
    for name, matrix, samples in (("ONT", core, core_samples), ("PacBio", panel, panel_samples)):
        n = len(samples)
        if matrix.shape[:-1] not in ((n * reads,), (n, reads)):
            raise ValueError(f"{name} embedding shape {matrix.shape} does not match {n} samples × {reads} reads")
    if core.shape[-1] != panel.shape[-1]:
        raise ValueError("ONT and PacBio embeddings have different feature dimensions")
    core_flat = np.asarray(core).reshape(-1, core.shape[-1])
    panel_flat = np.asarray(panel).reshape(-1, panel.shape[-1])
    transformed_core, transform = fit_read_space(core_flat, args.pca_dim, True)
    transformed_panel = apply_read_space(panel_flat, transform)
    dim = transform["effective_dim"]
    np.save(out / "core.npy", transformed_core.reshape(len(core_samples), reads, dim))
    np.save(out / "panel.npy", transformed_panel.reshape(len(panel_samples), reads, dim))
    for source, target in (
        (args.core_packed / "samples.tsv", out / "core_samples.tsv"),
        (args.panel_packed / "samples.tsv", out / "panel_samples.tsv"),
    ):
        target.write_bytes(source.read_bytes())
    with (out / "transform.pkl").open("wb") as handle:
        pickle.dump(transform, handle)
    artifacts = {name: sha256_file(out / name) for name in (
        "core.npy", "panel.npy", "transform.pkl", "core_samples.tsv", "panel_samples.tsv"
    )}
    write_json(complete, {"identity": identity, "artifacts": artifacts})


if __name__ == "__main__":
    main()
