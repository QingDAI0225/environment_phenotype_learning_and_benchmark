#!/usr/bin/env python3
"""Apply ONT full-core PCA transforms to PacBio embeddings."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fullcore_refit"))
from common import fullcore_root

MODELS = fullcore_root(ROOT)
PANEL = ROOT / "pacbio_validation/external_test/packed_panel"
OUT = ROOT / "pacbio_validation/external_test/pca"
ABMIL_DIMS = (512, 1024, 1536, 2048)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", type=int, required=True)
    args = p.parse_args()
    if not 1 <= args.task_id <= 10:
        raise ValueError(args.task_id)
    if args.task_id <= 4:
        kind, key = "abmil", ABMIL_DIMS[args.task_id - 1]
        source = MODELS / "embedding_pca_cache" / f"pca_{key}"
        transform_file = source / "transform.pkl"
        audit = json.loads((source / "COMPLETE.json").read_text())
        if sha(transform_file) != audit["artifacts"]["transform.pkl"]:
            raise RuntimeError(f"Archived PCA transform changed: {transform_file}")
        with transform_file.open("rb") as handle:
            transform = pickle.load(handle)
    else:
        kind, key = "gmm", args.task_id - 4
        source = MODELS / "gmm_pca_cache" / f"fold_{key:02d}"
        transform_file = source / "pca.npz"
        audit = json.loads((source / "COMPLETE.json").read_text())
        if sha(transform_file) != audit["artifacts"]["pca.npz"]:
            raise RuntimeError(f"Archived GMM PCA changed: {transform_file}")
        transform = np.load(transform_file)
    target = OUT / (f"abmil_{key}" if kind == "abmil" else f"gmm_fold_{key:02d}")
    target.mkdir(parents=True, exist_ok=True)
    packed_sha = sha(PANEL / "COMPLETE.json")
    identity = {"kind": kind, "key": key, "source_transform_sha256": sha(transform_file),
                "pacbio_packed_complete_sha256": packed_sha, "implementation_sha256": sha(Path(__file__))}
    completed = target / "COMPLETE.json"
    if completed.is_file():
        old = json.loads(completed.read_text())
        if old["identity"] != identity or sha(target / "panel.npy") != old["panel_sha256"]:
            raise RuntimeError(f"PCA cache changed: {target}")
        print("[SKIP]", target)
        return
    matrix = np.load(PANEL / "embeddings.npy", mmap_mode="r")
    n_samples = len((PANEL / "samples.tsv").read_text().splitlines()) - 1
    if matrix.shape != (n_samples, 2000, 4096):
        raise RuntimeError("Unexpected PacBio packed shape")
    dim = key if kind == "abmil" else 256
    tmp = target / "panel.tmp.npy"
    output = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n_samples, 2000, dim))
    for i, sample in enumerate(matrix):
        x = np.asarray(sample)
        if kind == "abmil":
            if transform["standardize_input"]:
                x = transform["scaler"].transform(x)
            values = transform["pca"].transform(x)
        else:
            values = (x - transform["mean"]) @ transform["components"].T
        output[i] = values.astype(np.float32)
    output.flush()
    del output
    tmp.replace(target / "panel.npy")
    (target / "panel_samples.tsv").write_bytes((PANEL / "samples.tsv").read_bytes())
    completed.write_text(json.dumps({"identity": identity, "shape": [n_samples, 2000, dim],
        "panel_sha256": sha(target / "panel.npy"), "samples_sha256": sha(target / "panel_samples.tsv")},
        indent=2, sort_keys=True) + "\n")
    print("[COMPLETE]", target)


if __name__ == "__main__":
    main()
