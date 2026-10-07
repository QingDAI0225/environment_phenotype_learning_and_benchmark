#!/usr/bin/env python3
"""Apply accepted full-depth TNF ABMIL checkpoints to fixed smaller test bags."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
PROJECT = HERE.parents[3]
sys.path[:0] = [str(PACKAGE / "evo2_abmil/reference_source/attention_mil"),
                str(PACKAGE / "evo2_abmil/reference_source/shared"),
                str(PACKAGE / "evo2_abmil/reference_source/environment_attention_optuna")]
from run_nested_racing_trial import make_model
from run_read_level_inference import ENV_ORDER, apply_read_space, evaluate_bags

DATA = PROJECT / "embedding_results/method_benchmark_data_20260503"
ANALYSES = DATA / "analyses"
TNF = ANALYSES / "tnf_abmil_matched_ablation_v1"
FINAL = ANALYSES / "abmil_reconstructed_index_parity_v1/ablation_matched_10_train_v1/tnf_abmil/depth_2000/train_rep_01"
SUBSETS = ANALYSES / "abmil_reconstructed_index_parity_v1/frozen_inputs/subsets_nine.tsv"
SPLITS = ANALYSES / "abmil_main_reproduction_v1/source/metadata/core_project_nested_splits.tsv"
METADATA = ANALYSES / "abmil_main_reproduction_v1/source/metadata/core_samples.tsv"
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)


def read_tsv(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sha(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    output = args.out_root / "tnf_abmil_accepted" / f"outer_fold_{args.fold:02d}"
    output.mkdir(parents=True, exist_ok=True)
    test_ids = {row["biosample_accession"] for row in read_tsv(SPLITS)
                if int(row["outer_fold"]) == args.fold
                and int(row["inner_fold_within_outer"]) == 0
                and row["split_role"] == "outer_test"}
    if len(test_ids) != 25:
        raise RuntimeError(f"Expected 25 outer-test samples, saw {len(test_ids)}")
    metadata = {row["biosample_accession"]: row for row in read_tsv(METADATA)}
    by_sample = {}
    for sample in sorted(test_ids):
        path = TNF / "samples" / f"{sample}.npz"
        marker = json.loads((TNF / "complete" / f"{sample}.json").read_text())
        if sha(path) != marker["output_sha256"]:
            raise RuntimeError(f"TNF feature identity mismatch: {sample}")
        with np.load(path, allow_pickle=False) as data:
            features = data["features"].astype(np.float32, copy=False)
            read_ids = data["read_ids"].astype(str).tolist()
        if features.shape != (2000, 136) or len(set(read_ids)) != 2000:
            raise RuntimeError(f"Unexpected TNF cache for {sample}")
        by_sample[sample] = (features, read_ids)
    frozen = defaultdict(set)
    with SUBSETS.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["biosample_accession"] in test_ids:
                frozen[(int(row["chunk_count"]), int(row["replicate_id"]), row["biosample_accession"])].add(row["read_id"])
    for depth in DEPTHS[:-1]:
        for rep in range(1, 11):
            for sample in test_ids:
                if len(frozen[(depth, rep, sample)]) != depth:
                    raise RuntimeError(f"Incomplete canonical TNF subset: {depth}/{rep}/{sample}")
    sample_ids = sorted(test_ids)
    labels = np.asarray([ENV_ORDER.index(metadata[sample]["environment"]) for sample in sample_ids])
    device = torch.device("cuda")
    predictions = []
    maximum_difference = 0.0
    baseline = { (int(row["seed_index"]), row["sample_id"]): row
                for row in read_tsv(FINAL / f"outer_fold_{args.fold:02d}/seed_predictions.tsv")
                if row["depth"] == "2000" and row["replicate"] == "1"}
    for seed in range(1, 4):
        checkpoint_path = FINAL / f"outer_fold_{args.fold:02d}" / f"model_seed_{seed}.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        candidate = checkpoint["candidate"]
        model_args = SimpleNamespace(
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
        model = make_model(model_args, int(checkpoint["transform"]["effective_dim"]))
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        transformed = {sample: apply_read_space(by_sample[sample][0], checkpoint["transform"])
                       for sample in sample_ids}
        for depth in DEPTHS:
            for rep in ((1,) if depth == 2000 else range(1, 11)):
                bags = []
                for sample in sample_ids:
                    features, read_ids = by_sample[sample]
                    indices = np.arange(2000) if depth == 2000 else np.asarray(
                        [i for i, read_id in enumerate(read_ids) if read_id in frozen[(depth, rep, sample)]], dtype=int)
                    if len(indices) != depth:
                        raise RuntimeError(f"TNF read-ID mismatch: {depth}/{rep}/{sample}")
                    bags.append(torch.from_numpy(transformed[sample][indices]))
                probability = evaluate_bags(model, bags, None, labels, 8, device)["probs"]
                for i, sample in enumerate(sample_ids):
                    if depth == 2000:
                        expected = np.asarray([float(baseline[(seed, sample)][f"prob_{label}"]) for label in ENV_ORDER])
                        maximum_difference = max(maximum_difference, float(np.max(np.abs(probability[i] - expected))))
                    predictions.append({"outer_fold": args.fold, "seed_index": seed, "depth": depth,
                                        "replicate": rep, "sample_id": sample,
                                        "true_label": metadata[sample]["environment"],
                                        **{f"prob_{label}": float(probability[i, j]) for j, label in enumerate(ENV_ORDER)}})
        del model
        torch.cuda.empty_cache()
    if maximum_difference > 1e-5:
        raise RuntimeError(f"TNF full-depth checkpoint disagrees with accepted prediction: {maximum_difference}")
    from io_utils import write_json_immutable, write_tsv_immutable
    write_tsv_immutable(output / "predictions.tsv", predictions)
    write_json_immutable(output / "COMPLETE.json", {
        "implementation_sha256": sha(Path(__file__)), "canonical_subsets_sha256": sha(SUBSETS),
        "full_depth_reference_max_probability_difference": maximum_difference,
        "checkpoint_sha256s": {str(seed): sha(FINAL / f"outer_fold_{args.fold:02d}" / f"model_seed_{seed}.pt")
                              for seed in range(1, 4)},
        "predictions_sha256": sha(output / "predictions.tsv")})
    print(output)


if __name__ == "__main__":
    main()
