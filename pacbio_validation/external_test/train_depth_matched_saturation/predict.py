#!/usr/bin/env python3
"""Apply each ONT core depth-matched model to the same-depth PacBio subsets."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import sklearn

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
PANEL = ROOT / "pacbio_validation/external_test"
FIXED = PANEL / "test_time_saturation"
OUT = Path(__file__).resolve().parent
ANALYSES = ROOT / "embedding_results/method_benchmark_data_20260503/analyses"
LOW = ANALYSES / "main_aligned_matched_depth_9depth_v1"
FULL = ANALYSES / "main_aligned_matched_depth_2000_replay_v1"
SNAPSHOT = LOW / "code_snapshot"
sys.path[:0] = [str(SNAPSHOT / part) for part in
                ("attention_mil", "shared", "taxonomy_attention_mil")]
from run_nested_racing_trial import make_model  # noqa: E402
from run_read_level_inference import apply_read_space, evaluate_bags  # noqa: E402
from model import TaxonAttentionMIL  # noqa: E402
from run_nested_cv import predict as taxonomy_predict  # noqa: E402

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


def source_dir(method: str, depth: int, fold: int) -> Path:
    root = FULL if depth == 2000 else LOW
    part = "evo2" if method == "evo2_abmil" else "taxonomy_abmil/species"
    return root / part / f"depth_{depth:04d}" / f"outer_fold_{fold:02d}"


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


def taxonomy_counts(depth: int, samples: list[dict]) -> dict[tuple[int, str], dict[str, int]]:
    wanted = {r["biosample_accession"] for r in samples}
    counts = {}
    if depth == 2000:
        # Full-depth rank counts are derived from the identical 2,000-read Kraken report.
        for row in samples:
            report = PANEL / "taxonomy/reports" / f"{row['biosample_accession']}.report.tsv"
            if not report.is_file():
                raise RuntimeError(f"Missing Kraken report: {report}")
            species = {}
            with report.open() as handle:
                for line in handle:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) == 6 and fields[3] == "S" and int(fields[1]) > 0:
                        species[fields[4]] = int(fields[1])
            counts[(1, row["biosample_accession"])] = species
    else:
        with gzip.open(FIXED / "taxonomy_counts.jsonl.gz", "rt") as handle:
            for line in handle:
                row = json.loads(line)
                if row["depth"] == depth and row["biosample_accession"] in wanted:
                    counts[(int(row["replicate"]), row["biosample_accession"])] = {
                        taxid: int(item["count"]) for taxid, item in row["counts"]["S"].items()}
    if len(counts) != (1 if depth == 2000 else 10) * len(samples):
        raise RuntimeError(f"Incomplete PacBio species counts at depth {depth}")
    return counts


def taxonomy_predictions(checkpoints: list[dict], depth: int, samples: list[dict],
                         device: torch.device) -> np.ndarray:
    counts = taxonomy_counts(depth, samples)
    result = np.zeros((len(checkpoints), 1 if depth == 2000 else 10, len(samples), 5), dtype=np.float32)
    for seed, checkpoint in enumerate(checkpoints):
        candidate = checkpoint["candidate"]
        vocab = checkpoint["vocabulary"]
        model = TaxonAttentionMIL(len(vocab) + 1, int(candidate["embedding_dim"]),
            int(candidate["attention_hidden_dim"]), 5, float(candidate["dropout"]),
            str(candidate["attention_type"]), str(candidate["classifier_head_type"]),
            int(candidate["classifier_hidden_dim"]))
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        for rep in range(result.shape[1]):
            bags = []
            for row in samples:
                species = counts[(rep + 1, row["biosample_accession"])]
                found = sorted(((vocab[taxid], abundance) for taxid, abundance in species.items()
                                if taxid in vocab), key=lambda item: item[0])
                if not found:
                    found = [(0, 0)]
                bags.append({"token_ids": np.asarray([x[0] for x in found], dtype=np.int64),
                             "counts": np.asarray([x[1] for x in found], dtype=np.float32),
                             "label": CLASSES.index(row["environment"])})
            result[seed, rep], _ = taxonomy_predict(model, bags, device)
        print(f"[PREDICT] taxonomy depth={depth} seed={seed + 1}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("evo2_abmil", "taxonomy_abmil_species"), required=True)
    parser.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--require-ont-parity", action="store_true")
    args = parser.parse_args()
    alignment = json.loads((FIXED / "READ_ALIGNMENT.json").read_text())
    if alignment["packed_complete_sha256"] != digest(PANEL / "packed_panel/COMPLETE.json") or \
       alignment["subset_indices_sha256"] != digest(FIXED / "subset_indices.npz"):
        raise RuntimeError("Shared PacBio read alignment changed")
    samples = read_tsv(PANEL / "packed_panel/samples.tsv")
    if len(samples) != 148:
        raise RuntimeError("Unexpected PacBio panel size")
    source = source_dir(args.method, args.depth, args.fold)
    checkpoints, hashes = checked_checkpoints(source, args.depth, args.fold)
    parity_path = OUT / "ont_parity" / args.method / f"depth_{args.depth:04d}" / f"outer_fold_{args.fold:02d}/COMPLETE.json"
    parity_hash = None
    if args.require_ont_parity:
        parity = json.loads(parity_path.read_text())
        if parity["source_model_sha256"] != hashes or max(parity["max_abs_error_by_seed"]) > 5e-5:
            raise RuntimeError(f"ONT checkpoint parity changed: {parity_path}")
        parity_hash = digest(parity_path)
    target = OUT / args.method / f"depth_{args.depth:04d}" / f"outer_fold_{args.fold:02d}"
    target.mkdir(parents=True, exist_ok=True)
    output = target / "probabilities.npz"
    marker = target / "COMPLETE.json"
    identity = {"method": args.method, "depth": args.depth, "fold": args.fold,
                "source": str(source), "source_model_sha256": hashes,
                "packed_complete_sha256": alignment["packed_complete_sha256"],
                "subset_indices_sha256": alignment["subset_indices_sha256"],
                "ont_parity_sha256": parity_hash,
                "script_sha256": digest(Path(__file__))}
    if marker.exists() and not args.force:
        existing = json.loads(marker.read_text())
        if existing["identity"] != identity or existing["probabilities_sha256"] != digest(output):
            raise RuntimeError(f"Existing result differs: {target}")
        print(f"[SKIP] {target}")
        return
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.method == "evo2_abmil":
        indices = load_subsets(args.depth, samples)
        probabilities = evo2_predictions(checkpoints, args.depth, samples, indices, device)
    else:
        probabilities = taxonomy_predictions(checkpoints, args.depth, samples, device)
    if probabilities.shape != (3, 1 if args.depth == 2000 else 10, 148, 5) or \
       not np.isfinite(probabilities).all() or \
       not np.allclose(probabilities.sum(axis=-1), 1.0, atol=1e-5):
        raise RuntimeError("Invalid output probabilities")
    temporary = target / "probabilities.tmp.npz"
    np.savez_compressed(temporary, probabilities=probabilities,
                        sample_ids=np.asarray([r["biosample_accession"] for r in samples]))
    temporary.replace(output)
    marker.write_text(json.dumps({"identity": identity, "probabilities_sha256": digest(output),
                                  "shape": list(probabilities.shape), "device": str(device),
                                  "python": sys.executable, "numpy": np.__version__,
                                  "scikit_learn": sklearn.__version__, "torch": torch.__version__},
                                 indent=2, sort_keys=True) + "\n")
    print(f"[COMPLETE] {target}")


if __name__ == "__main__":
    main()
