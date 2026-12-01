#!/usr/bin/env python3
"""Apply each ONT core depth-matched model to the same-depth PacBio subsets."""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
PANEL = ROOT / "pacbio_validation/external_test"
FIXED = PANEL / "test_time_saturation"
OUT = ROOT / "pacbio_validation/external_test/train_depth_matched_saturation"
ANALYSES = ROOT / "embedding_results/method_benchmark_data_20260503/analyses"
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / part) for part in
                ("evo2_abmil/reference_source/attention_mil", "evo2_abmil/reference_source/shared",
                 "taxonomy/taxonomy_attention_mil", "evo2_abmil/embedding_depth_retrain", "taxonomy/taxonomy")]
from run_nested_racing_trial import make_model  # noqa: E402
from run_read_level_inference import apply_read_space, evaluate_bags  # noqa: E402

DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
EMBEDDING_ORDER = ("Gut", "Soil", "Marine", "Freshwater", "Wastewater")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def checked_checkpoints(source: Path, depth: int, fold: int) -> tuple[list[dict], list[str]]:
    marker = json.loads((source / "COMPLETE.json").read_text())
    expected = marker.get("artifacts", marker.get("model_sha256"))
    checkpoints = []
    hashes = []
    for seed in (1, 2, 3):
        path = source / f"model_seed_{seed}.pt"
        actual = digest(path)
        recorded = expected[path.name] if isinstance(expected, dict) and path.name in expected else expected[str(seed)]
        if actual != recorded:
            raise RuntimeError(f"Checkpoint hash mismatch: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if int(checkpoint["depth"]) != depth or int(checkpoint["outer_fold"]) != fold:
            raise RuntimeError(f"Checkpoint depth/fold mismatch: {path}")
        checkpoints.append(checkpoint)
        hashes.append(actual)
    if any(x["candidate"] != checkpoints[0]["candidate"] for x in checkpoints[1:]):
        raise RuntimeError(f"Seed configurations differ: {source}")
    return checkpoints, hashes


def load_subsets(depth: int, samples: list[dict]) -> np.ndarray:
    if depth == 2000:
        return np.broadcast_to(np.arange(2000, dtype=np.int32), (1, len(samples), 2000))
    with np.load(FIXED / "subset_indices.npz", allow_pickle=False) as handle:
        if handle["sample_ids"].astype(str).tolist() != [r["biosample_accession"] for r in samples]:
            raise RuntimeError("PacBio embedding and subset sample order differ")
        positions = [i for i, value in enumerate(handle["depths"]) if int(value) == depth]
        if len(positions) != 10 or handle["replicates"][positions].astype(int).tolist() != list(range(1, 11)):
            raise RuntimeError(f"Incomplete shared subsets at depth {depth}")
        return handle["indices"][positions, :, :depth].astype(np.int32)


def embedding_model(candidate: dict, dim: int) -> torch.nn.Module:
    args = SimpleNamespace(
        pooling_type=candidate["pooling_type"],
        encoder_hidden_dim=int(candidate["encoder_hidden_dim"]),
        encoder_num_layers=int(candidate["encoder_num_layers"]),
        encoder_residual_mode=candidate["encoder_residual_mode"],
        encoder_layer_norm=bool(candidate["encoder_layer_norm"]),
        attention_hidden_dim=int(candidate["attention_hidden_dim"]),
        classifier_hidden_dim=int(candidate["classifier_hidden_dim"]),
        classifier_head_type=candidate["classifier_head_type"],
        context_conditioning="none", context_hidden_dim=128,
        dropout=float(candidate["dropout"]),
    )
    return make_model(args, dim)


def evo2_predictions(checkpoints: list[dict], depth: int, samples: list[dict], indices: np.ndarray,
                     device: torch.device) -> np.ndarray:
    transform = checkpoints[0]["transform"]
    if any(pickle.dumps(checkpoint["transform"]) != pickle.dumps(transform)
           for checkpoint in checkpoints[1:]):
        raise RuntimeError("Seed-specific ONT read transforms differ")
    candidate = checkpoints[0]["candidate"]
    dim = int(transform["effective_dim"])
    # The original ten-repeat trainer falls back to no PCA when the requested
    # dimension is infeasible. Inference follows the saved effective transform.
    if not 0 < dim <= 4096:
        raise RuntimeError("Invalid checkpoint effective dimension")
    matrix = np.load(PANEL / "packed_panel/embeddings.npy", mmap_mode="r")
    if matrix.shape != (len(samples), 2000, 4096):
        raise RuntimeError("Unexpected PacBio packed embedding shape")
    labels = np.asarray([EMBEDDING_ORDER.index(r["environment"]) for r in samples], dtype=np.int64)
    transformed = []
    for i in range(len(samples)):
        transformed.append(apply_read_space(np.asarray(matrix[i]), transform))
        if (i + 1) % 25 == 0:
            print(f"[TRANSFORM] depth={depth} samples={i + 1}/{len(samples)}", flush=True)
    result = np.zeros((len(checkpoints), len(indices), len(samples), len(CLASSES)), dtype=np.float32)
    reorder = [EMBEDDING_ORDER.index(label) for label in CLASSES]
    for seed, checkpoint in enumerate(checkpoints):
        model = embedding_model(candidate, dim)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        with torch.inference_mode():
            for rep in range(len(indices)):
                bags = [torch.from_numpy(np.asarray(transformed[i][indices[rep, i]]))
                        for i in range(len(samples))]
                p = np.asarray(evaluate_bags(model, bags, None, labels, 8, device)["probs"])
                result[seed, rep] = p[:, reorder]
        print(f"[PREDICT] evo2 depth={depth} seed={seed + 1}", flush=True)
    return result
