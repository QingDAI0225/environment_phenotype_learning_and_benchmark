#!/usr/bin/env python3
"""Apply the already fitted ONT full-core taxonomy members to PacBio read subsets."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
CODE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(CODE / "fullcore_refit"), str(CODE / "taxonomy/shared"),
                str(CODE / "taxonomy/taxonomy_attention_mil")]
from common import fullcore_root, ENVIRONMENTS, read_tsv, sha256_file, write_json, write_tsv  # noqa: E402
from run_fullcore_final_train import ENV_ORDER, apply_transform  # noqa: E402

PANEL = ROOT / "pacbio_validation/external_test"
OUT = ROOT / "pacbio_validation/external_test/test_time_saturation"
MODELS = fullcore_root(ROOT)
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("xgb_family", "enet_species", "taxonomy_abmil_species", "taxonomy_abmil_genus"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    return parser.parse_args()


def load_counts(samples):
    result = {}
    with gzip.open(OUT / "taxonomy_counts.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row["depth"], row["replicate"], row["biosample_accession"])
            if key in result:
                raise RuntimeError(f"Duplicate subset: {key}")
            result[key] = row
    if len(result) != len(samples) * (len(DEPTHS) * 10 + 1):
        raise RuntimeError("Incomplete PacBio taxonomy subsets")
    return result


def classical(model, method, subset, samples):
    rank = "F" if method == "xgb_family" else "S"
    taxa = model["train_taxa"]
    lookup = {name: index for index, name in enumerate(taxa)}
    matrix = np.zeros((len(samples), len(taxa)), dtype=np.float64)
    for index, sample in enumerate(samples):
        counts = subset[sample["biosample_accession"]]["counts"][rank]
        denominator = sum(item["count"] for item in counts.values()) or 1
        for item in counts.values():
            col = lookup.get(item["name"])
            if col is not None:
                matrix[index, col] += item["count"] / denominator if method == "xgb_family" else item["count"]
    if method == "enet_species":
        matrix = apply_transform(matrix, model["transform"], float(model["pseudo_count"]))
        matrix = (matrix - model["mean"]) / model["std"]
    probabilities = np.asarray(model["model"].predict_proba(matrix), dtype=np.float64)
    probabilities = probabilities[:, [ENV_ORDER.index(label) for label in ENVIRONMENTS]]
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def abmil(model, vocabulary, subset, samples, rank):
    import torch
    from run_nested_cv import make_bags, predict
    rows = []
    retained = set(vocabulary)
    valid_indices = []
    for index, sample in enumerate(samples):
        taxa = {taxid: (item["name"], item["count"]) for taxid, item in subset[sample["biosample_accession"]]["counts"][rank].items()}
        if any(taxid in retained and value[1] > 0 for taxid, value in taxa.items()):
            rows.append({**sample, "species": taxa})
            valid_indices.append(index)
    probabilities = np.full((len(samples), 5), 0.2, dtype=np.float64)
    if rows:
        bags = make_bags(rows, vocabulary)
        inferred, _ = predict(model, bags, torch.device("cpu"))
        probabilities[valid_indices] = inferred
    return probabilities


def main():
    args = arguments()
    if not 1 <= args.task_id <= 18:
        raise ValueError(args.task_id)
    fold, seed = divmod(args.task_id - 1, 3)
    member = f"member_fold{fold + 1:02d}_seed{seed + 1:02d}"
    source = MODELS / args.method / "members" / member
    target = OUT / args.method / "members" / member
    target.mkdir(parents=True, exist_ok=True)
    prepared = json.loads((OUT / "TAXONOMY_PREPARED.json").read_text())
    if prepared["subset_indices_sha256"] != sha256_file(OUT / "subset_indices.npz"):
        raise ValueError("Taxonomy counts differ from the selected read subsets")
    if prepared["taxonomy_counts_sha256"] != sha256_file(OUT / "taxonomy_counts.jsonl.gz"):
        raise RuntimeError("Frozen rank counts changed")
    metadata = sorted(read_tsv(PANEL / "fragment_manifest.tsv"),
                      key=lambda row: (row["environment"], row["benchmark_project_id"], row["biosample_accession"]))
    if not metadata or len({r["biosample_accession"] for r in metadata}) != len(metadata):
        raise RuntimeError("Unexpected PacBio panel size")
    counts = load_counts([row["biosample_accession"] for row in metadata])
    if args.method.startswith("taxonomy_abmil_"):
        import torch
        from run_nested_cv import TaxonAttentionMIL
        source_model = source / "model.pt"
        checkpoint = torch.load(source_model, map_location="cpu", weights_only=False)
        candidate = checkpoint["candidate"]
        vocabulary = checkpoint["vocabulary"]
        fitted = TaxonAttentionMIL(len(vocabulary), int(candidate["embedding_dim"]),
            int(candidate["attention_hidden_dim"]), 5, float(candidate["dropout"]),
            str(candidate["attention_type"]), str(candidate["classifier_head_type"]),
            int(candidate["classifier_hidden_dim"]))
        fitted.load_state_dict(checkpoint["state_dict"])
        fitted.eval()
    else:
        source_model = source / "model/model.pkl"
        with source_model.open("rb") as handle:
            fitted = pickle.load(handle)
    source_marker = json.loads((source / "COMPLETE.json").read_text())
    if sha256_file(source_model) != source_marker["model_sha256"]:
        raise RuntimeError(f"Frozen ONT model changed: {source_model}")
    result = []
    for depth in (*DEPTHS, 2000):
        for rep in range(1, 2 if depth == 2000 else 11):
            subset = {row["biosample_accession"]: counts[(depth, rep, row["biosample_accession"])]
                      for row in metadata}
            if args.method.startswith("taxonomy_abmil_"):
                probabilities = abmil(fitted, vocabulary, subset, metadata,
                                      "G" if args.method.endswith("genus") else "S")
            else:
                probabilities = classical(fitted, args.method, subset, metadata)
            for row, values in zip(metadata, probabilities, strict=True):
                result.append({"method": args.method, "member": member, "depth": depth,
                    "replicate": rep, "biosample_accession": row["biosample_accession"],
                    "source_panel": row["source_panel"], "true_label": row["environment"],
                    **{f"prob_{label}": float(value) for label, value in zip(ENVIRONMENTS, values, strict=True)}})
    write_tsv(target / "predictions.tsv", result)
    write_json(target / "COMPLETE.json", {"source_model": str(source_model),
        "source_model_sha256": sha256_file(source_model), "prepared_sha256": sha256_file(OUT / "PREPARED.json"),
        "script_sha256": sha256_file(Path(__file__)), "predictions_sha256": sha256_file(target / "predictions.tsv"),
        "n_rows": len(result)})
    print("[COMPLETE]", target)


if __name__ == "__main__":
    main()
