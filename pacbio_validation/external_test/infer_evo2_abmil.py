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
from common import ENV_TO_INDEX, prediction_rows, read_tsv, sha256_file, write_json, write_tsv  # noqa: E402
from run_read_level_inference import evaluate_bags  # noqa: E402

OLD = ROOT / "embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1"
OUT = ROOT / "pacbio_validation/external_test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--old-panel-check", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.task_id <= 60:
        raise ValueError(args.task_id)
    manifest = read_tsv(OLD / "inputs/evo2_abmil_10seed_members.tsv")
    task = manifest[args.task_id - 1]
    if int(task["task_id"]) != args.task_id:
        raise RuntimeError("Task manifest order mismatch")
    member = f"member_{task['member_id']}"
    archive = OLD / "evo2_abmil_10seed/members" / member
    model_path = archive / "model.pt"
    expected = None
    if model_path.is_file():
        expected = json.loads((archive / "COMPLETE.json").read_text())["model_sha256"]
    else:
        adopted = json.loads((archive / "ADOPTED.json").read_text())
        model_path = Path(adopted["source_model"])
        expected = adopted["source_model_sha256"]
    if sha256_file(model_path) != expected:
        raise RuntimeError(f"Frozen ABMIL checkpoint changed: {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    candidate = json.loads(task["candidate_json"])
    if checkpoint["candidate"] != candidate or checkpoint["refit_epoch"] != int(task["selected_refit_epoch"]):
        raise RuntimeError("Checkpoint does not match final selected configuration")
    if args.old_panel_check:
        pca = ROOT / "embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_fullcore_refit_stability_v2/embedding_pca_cache" / f"pca_{candidate['pca_dim']}"
        output = OUT / "verification/evo2_abmil" / member
    else:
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
