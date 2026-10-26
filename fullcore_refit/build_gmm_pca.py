#!/usr/bin/env python3
"""Fit a training-only full-core PCA for each frozen GMM configuration."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "gmm_anchor/shared"))
sys.path.insert(0, str(CODE / "gmm_anchor/anchor_allocation"))
from run_nested_cv import fit_pca_bags, stable_seed  # noqa: E402
from common import read_tsv, sha256_file, write_json  # noqa: E402

DATA = PROJECT / "embedding_results/method_benchmark_data_20260503"
CORE = DATA / "feature_cache/anchor_allocation_shift0_l20_4kb_l2_seed20260819_schema2"
PANEL = DATA / "analyses/anchor_allocation_challenging_panel_v1/packed_panel"
OUT = DATA / "analyses/challenging_panel_current_v1/gmm_pca_cache"


def main() -> None:
    fold = int(sys.argv[1])
    if fold not in range(1, 7): raise ValueError(fold)
    out = OUT / f"fold_{fold:02d}"
    identity = {"fold": fold, "seed": stable_seed("anchor_fullcore_pca", fold),
                "fit_read_cap": 50000, "max_dim": 256, "n_core": 150, "n_panel": 50,
                "core_complete_sha256": sha256_file(CORE / "COMPLETE.json"),
                "panel_complete_sha256": sha256_file(PANEL / "COMPLETE.json"),
                "pca_source_sha256": sha256_file(CODE / "gmm_anchor/anchor_allocation/run_nested_cv.py"),
                "implementation_sha256": sha256_file(Path(__file__))}
    if (out / "COMPLETE.json").exists():
        previous = json.loads((out / "COMPLETE.json").read_text())
        if previous["identity"] != identity: raise RuntimeError("GMM PCA cache identity changed")
        for name, digest in previous["artifacts"].items():
            if sha256_file(out / name) != digest: raise RuntimeError(f"Cache artifact mismatch: {name}")
        print(f"[SKIP] verified {out}"); return
    out.mkdir(parents=True, exist_ok=True)
    core = np.load(CORE / "embeddings.npy", mmap_mode="r")
    panel = np.load(PANEL / "embeddings.npy", mmap_mode="r")
    core_rows = read_tsv(CORE / "samples.tsv")
    panel_rows = read_tsv(PANEL / "samples.tsv")
    if core.shape != (300000, 4096) or panel.shape != (50, 2000, 4096):
        raise RuntimeError("Unexpected packed Evo2 dimensions")
    if len(core_rows) != 150 or len(panel_rows) != 50: raise RuntimeError("Sample-count mismatch")
    pca, transformed = fit_pca_bags(core, core_rows, [], 256, 50000, identity["seed"])
    core_out = np.lib.format.open_memmap(out / "core.npy", mode="w+", dtype=np.float32, shape=(150, 2000, 256))
    for index in range(150): core_out[index] = transformed[index]
    core_out.flush(); del core_out, transformed
    panel_out = np.lib.format.open_memmap(out / "panel.npy", mode="w+", dtype=np.float32, shape=(50, 2000, 256))
    for index in range(50): panel_out[index] = pca.transform(panel[index]).astype(np.float32)
    panel_out.flush(); del panel_out
    np.savez(out / "pca.npz", mean=pca.mean_, components=pca.components_,
             explained_variance=pca.explained_variance_, singular_values=pca.singular_values_)
    for name, source in (("core_samples.tsv", CORE / "samples.tsv"),
                         ("panel_samples.tsv", PANEL / "samples.tsv")):
        (out / name).write_bytes(source.read_bytes())
    artifacts = {name: sha256_file(out / name) for name in
                 ("core.npy", "panel.npy", "pca.npz", "core_samples.tsv", "panel_samples.tsv")}
    write_json(out / "COMPLETE.json", {"identity": identity, "artifacts": artifacts})
    print(f"[COMPLETE] {out}")


if __name__ == "__main__": main()
