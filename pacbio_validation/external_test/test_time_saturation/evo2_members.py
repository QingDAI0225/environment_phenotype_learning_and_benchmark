#!/usr/bin/env python3
"""Evaluate frozen full-core Evo2 ABMIL members on shared PacBio read subsets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "fullcore_refit"))
from attention_member import embedding_model  # noqa: E402
from common import ENVIRONMENTS, ENV_TO_INDEX, read_tsv, sha256_file, write_json, write_tsv  # noqa: E402
from run_read_level_inference import evaluate_bags  # noqa: E402

PANEL = ROOT / "pacbio_validation/external_test"
OUT = Path(__file__).resolve().parent
OLD = ROOT / "embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.task_id <= 60:
        raise ValueError(args.task_id)
    task = read_tsv(OLD / "inputs/evo2_abmil_10seed_members.tsv")[args.task_id - 1]
    if int(task["task_id"]) != args.task_id:
        raise RuntimeError("Member task manifest mismatch")
    member = f"member_{task['member_id']}"
    archive = OLD / "evo2_abmil_10seed/members" / member
    model_path = archive / "model.pt"
    if model_path.exists():
        expected = json.loads((archive / "COMPLETE.json").read_text())["model_sha256"]
    else:
        adopted = json.loads((archive / "ADOPTED.json").read_text())
        model_path = Path(adopted["source_model"])
        expected = adopted["source_model_sha256"]
    if sha256_file(model_path) != expected:
        raise RuntimeError(f"Frozen Evo2 checkpoint changed: {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    candidate = json.loads(task["candidate_json"])
    if checkpoint["candidate"] != candidate or checkpoint["refit_epoch"] != int(task["selected_refit_epoch"]):
        raise RuntimeError("Selected Evo2 configuration changed")
    pca = PANEL / "pca" / f"abmil_{candidate['pca_dim']}"
    values = np.load(pca / "panel.npy", mmap_mode="r")
    samples = read_tsv(pca / "panel_samples.tsv")
    if values.shape != (148, 2000, int(candidate["pca_dim"])) or len(samples) != 148:
        raise RuntimeError("Unexpected PacBio PCA panel")
    alignment = json.loads((OUT / "READ_ALIGNMENT.json").read_text())
    if alignment["packed_complete_sha256"] != sha256_file(PANEL / "packed_panel/COMPLETE.json") or \
            alignment["subset_indices_sha256"] != sha256_file(OUT / "subset_indices.npz"):
        raise RuntimeError("PacBio read alignment audit changed")
    with np.load(OUT / "subset_indices.npz", allow_pickle=False) as handle:
        subset_samples = handle["sample_ids"].astype(str).tolist()
        depths = handle["depths"].astype(int).tolist()
        replicates = handle["replicates"].astype(int).tolist()
        indices = handle["indices"]
    if subset_samples != [row["biosample_accession"] for row in samples]:
        raise RuntimeError("Shared subset sample order differs from Evo2 packed order")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = embedding_model(candidate, int(candidate["pca_dim"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    labels = np.asarray([ENV_TO_INDEX[row["environment"]] for row in samples], dtype=np.int64)
    output = OUT / "evo2_abmil_10seed/members" / member
    output.mkdir(parents=True, exist_ok=True)
    result = []
    for condition, (depth, replicate) in enumerate(zip(depths, replicates, strict=True)):
        bags = [torch.from_numpy(np.asarray(values[index, indices[condition, index, :depth].astype(int)]))
                for index in range(len(samples))]
        probabilities = np.asarray(evaluate_bags(model, bags, None, labels, 8, device)["probs"])
        for sample, prob in zip(samples, probabilities, strict=True):
            result.append({"method": "evo2_abmil_10seed", "member": member,
                "depth": depth, "replicate": replicate, "biosample_accession": sample["biosample_accession"],
                "panel": sample["panel"], "true_label": sample["environment"],
                **{f"prob_{label}": float(value) for label, value in zip(ENVIRONMENTS, prob, strict=True)}})
        if replicate == 10:
            print(f"[PROGRESS] {member} depth={depth}", flush=True)
    write_tsv(output / "predictions.tsv", result)
    write_json(output / "COMPLETE.json", {"source_model": str(model_path),
        "source_model_sha256": expected, "pca_complete_sha256": sha256_file(pca / "COMPLETE.json"),
        "subset_indices_sha256": sha256_file(OUT / "subset_indices.npz"),
        "script_sha256": sha256_file(Path(__file__)), "predictions_sha256": sha256_file(output / "predictions.tsv"),
        "n_rows": len(result), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None})
    print("[COMPLETE]", output)


if __name__ == "__main__":
    main()
