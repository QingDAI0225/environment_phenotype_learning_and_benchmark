#!/usr/bin/env python3
"""Fit a training-only full-core PCA for each frozen GMM configuration."""
from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "gmm_anchor/shared"))
sys.path.insert(0, str(CODE / "gmm_anchor/anchor_allocation"))
from run_nested_cv import fit_pca_bags, stable_seed  # noqa: E402
from common import fullcore_root, read_tsv, sha256_file, write_json  # noqa: E402

DATA = PROJECT / "embedding_results/method_benchmark_data_20260503"
CORE = DATA / "feature_cache/anchor_allocation_shift0_l20_4kb_l2_seed20260819_schema2"
PANEL = PROJECT / "pacbio_validation/external_test/packed_panel"
OUT = fullcore_root(PROJECT) / "gmm_pca_cache"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=range(1, 7))
    parser.add_argument("--core-packed", type=Path, default=CORE)
    parser.add_argument("--panel-packed", type=Path, default=PANEL)
    args = parser.parse_args()
    fold = args.fold
    core_rows = read_tsv(args.core_packed / "samples.tsv")
    panel_rows = read_tsv(args.panel_packed / "samples.tsv")
    out = OUT / f"fold_{fold:02d}"
    identity = {"fold": fold, "seed": stable_seed("anchor_fullcore_pca", fold),
                "fit_read_cap": 50000, "max_dim": 256, "n_core": 150, "n_panel": len(panel_rows),
                "core_complete_sha256": sha256_file(args.core_packed / "COMPLETE.json"),
                "panel_complete_sha256": sha256_file(args.panel_packed / "COMPLETE.json"),
                "pca_source_sha256": sha256_file(CODE / "gmm_anchor/anchor_allocation/run_nested_cv.py"),
                "implementation_sha256": sha256_file(Path(__file__))}
    if (out / "COMPLETE.json").exists():
        previous = json.loads((out / "COMPLETE.json").read_text())
        if previous["identity"] != identity: raise RuntimeError("GMM PCA cache identity changed")
        for name, digest in previous["artifacts"].items():
            if sha256_file(out / name) != digest: raise RuntimeError(f"Cache artifact mismatch: {name}")
        print(f"[SKIP] verified {out}"); return
    out.mkdir(parents=True, exist_ok=True)
    core = np.load(args.core_packed / "embeddings.npy", mmap_mode="r")
    panel = np.load(args.panel_packed / "embeddings.npy", mmap_mode="r")
    if core.shape != (300000, 4096) or panel.shape != (len(panel_rows), 2000, 4096):
        raise RuntimeError("Unexpected packed Evo2 dimensions")
    if len(core_rows) != 150 or not panel_rows: raise RuntimeError("Sample-count mismatch")
    pca, transformed = fit_pca_bags(core, core_rows, [], 256, 50000, identity["seed"])
    core_out = np.lib.format.open_memmap(out / "core.npy", mode="w+", dtype=np.float32, shape=(150, 2000, 256))
    for index in range(150): core_out[index] = transformed[index]
    core_out.flush(); del core_out, transformed
    panel_out = np.lib.format.open_memmap(out / "panel.npy", mode="w+", dtype=np.float32, shape=(len(panel_rows), 2000, 256))
    for index in range(len(panel_rows)): panel_out[index] = pca.transform(panel[index]).astype(np.float32)
    panel_out.flush(); del panel_out
    np.savez(out / "pca.npz", mean=pca.mean_, components=pca.components_,
             explained_variance=pca.explained_variance_, singular_values=pca.singular_values_)
    for name, source in (("core_samples.tsv", args.core_packed / "samples.tsv"),
                         ("panel_samples.tsv", args.panel_packed / "samples.tsv")):
        (out / name).write_bytes(source.read_bytes())
    artifacts = {name: sha256_file(out / name) for name in
                 ("core.npy", "panel.npy", "pca.npz", "core_samples.tsv", "panel_samples.tsv")}
    write_json(out / "COMPLETE.json", {"identity": identity, "artifacts": artifacts})
    print(f"[COMPLETE] {out}")


if __name__ == "__main__": main()
