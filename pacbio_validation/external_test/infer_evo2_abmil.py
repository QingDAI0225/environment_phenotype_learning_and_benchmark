#!/usr/bin/env python3
"""Apply final full-core Evo2 ABMIL checkpoints to the PacBio panel."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "fullcore_refit"))
from attention_member import embedding_model  # noqa: E402
from common import fullcore_root, ENV_TO_INDEX, prediction_rows, read_tsv, sha256_file, write_json, write_tsv  # noqa: E402
from run_read_level_inference import evaluate_bags  # noqa: E402

MODELS = fullcore_root(ROOT)
OUT = ROOT / "pacbio_validation/external_test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.task_id <= 60:
        raise ValueError(args.task_id)
    manifest = read_tsv(MODELS / "inputs/evo2_abmil_10seed_members.tsv")
    task = manifest[args.task_id - 1]
    if int(task["task_id"]) != args.task_id:
        raise RuntimeError("Task manifest order mismatch")
    member = f"member_{task['member_id']}"
    archive = MODELS / "evo2_abmil_10seed/members" / member
    model_path = archive / "model.pt"
    expected = json.loads((archive / "COMPLETE.json").read_text())["model_sha256"]
    if sha256_file(model_path) != expected:
        raise RuntimeError(f"Frozen ABMIL checkpoint changed: {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    candidate = json.loads(task["candidate_json"])
    if checkpoint["candidate"] != candidate or checkpoint["refit_epoch"] != int(task["selected_refit_epoch"]):
        raise RuntimeError("Checkpoint does not match final selected configuration")
    pca = OUT / "pca" / f"abmil_{candidate['pca_dim']}"
    output = OUT / "evo2_abmil_10seed/members" / member
    values = np.load(pca / "panel.npy", mmap_mode="r")
    rows = read_tsv(pca / "panel_samples.tsv")
    if values.shape != (len(rows), 2000, int(candidate["pca_dim"])):
        raise RuntimeError("PacBio ABMIL PCA shape mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = embedding_model(candidate, int(candidate["pca_dim"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    bags = [torch.from_numpy(np.asarray(sample)) for sample in values]
    labels = np.asarray([ENV_TO_INDEX[row["environment"]] for row in rows], dtype=np.int64)
    evaluated = evaluate_bags(model, bags, None, labels, 8, device)
    probabilities = np.asarray(evaluated["probs"])
    output.mkdir(parents=True, exist_ok=True)
    write_tsv(output / "predictions.tsv", prediction_rows(rows, probabilities))
    write_json(output / "COMPLETE.json", {"n_panel": len(rows), "source_model": str(model_path),
        "source_model_sha256": expected, "pca_complete_sha256": sha256_file(pca / "COMPLETE.json"),
        "predictions_sha256": sha256_file(output / "predictions.tsv"), "implementation_sha256": sha256_file(Path(__file__)),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None})
    print("[COMPLETE]", output)


if __name__ == "__main__":
    main()
