#!/usr/bin/env python3
"""Apply frozen full-core taxonomy ABMIL checkpoints to PacBio reports."""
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
from attention_member import normalized_metadata, taxonomy_samples  # noqa: E402
from common import prediction_rows, sha256_file, write_json, write_tsv  # noqa: E402
from run_nested_cv import TaxonAttentionMIL, make_bags, predict  # noqa: E402

OLD = ROOT / "embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1"
OUT = ROOT / "pacbio_validation/external_test"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--rank", choices=("genus", "species"), default="species")
    p.add_argument("--old-panel-check", action="store_true")
    args = p.parse_args()
    if not 1 <= args.task_id <= 18:
        raise ValueError(args.task_id)
    fold, seed = divmod(args.task_id - 1, 3)
    member = f"member_fold{fold + 1:02d}_seed{seed + 1:02d}"
    archive = OLD / f"taxonomy_abmil_{args.rank}/members" / member
    source = archive / "model.pt"
    complete = json.loads((archive / "COMPLETE.json").read_text())
    if sha256_file(source) != complete["model_sha256"]:
        raise RuntimeError(f"Frozen taxonomy ABMIL model changed: {source}")
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    candidate = checkpoint["candidate"]
    vocabulary = checkpoint["vocabulary"]
    model = TaxonAttentionMIL(len(vocabulary), int(candidate["embedding_dim"]),
        int(candidate["attention_hidden_dim"]), 5, float(candidate["dropout"]),
        str(candidate["attention_type"]), str(candidate["classifier_head_type"]),
        int(candidate["classifier_hidden_dim"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    if args.old_panel_check:
        metadata = CODE / "metadata/outer_panel_samples.tsv"
        reports = OLD / "abmil_reports" / args.rank
        target = OUT / "verification" / f"taxonomy_abmil_{args.rank}" / member
    else:
        metadata = OUT / "taxonomy/kraken2_frag4000_biosample_manifest.tsv"
        reports = OUT / "abmil_reports" / args.rank
        target = OUT / f"taxonomy_abmil_{args.rank}/members" / member
    samples = taxonomy_samples(metadata, reports)
    retained = set(vocabulary)
    valid = [sample for sample in samples if any(taxid in retained and count > 0
             for taxid, (_, count) in sample["species"].items())]
    empty = [sample for sample in samples if sample not in valid]
    probabilities = np.full((len(samples), 5), 0.2, dtype=np.float64)
    if valid:
        bags = make_bags(valid, vocabulary)
        inferred, _ = predict(model, bags, torch.device("cpu"))
        index = {sample["biosample_accession"]: i for i, sample in enumerate(samples)}
        for sample, values in zip(valid, inferred, strict=True):
            probabilities[index[sample["biosample_accession"]]] = values
    target.mkdir(parents=True, exist_ok=True)
    write_tsv(target / "predictions.tsv", prediction_rows(normalized_metadata(metadata), probabilities))
    if empty:
        write_tsv(target / "empty_taxonomy_bags.tsv", [{"biosample_accession": row["biosample_accession"],
            "fallback": "uniform_five_class_probability"} for row in empty])
    write_json(target / "COMPLETE.json", {"n_panel": len(samples), "n_empty_bags": len(empty),
        "source_model_sha256": sha256_file(source), "predictions_sha256": sha256_file(target / "predictions.tsv"),
        "implementation_sha256": sha256_file(Path(__file__))})
    print("[COMPLETE]", target, "empty_bags", len(empty))


if __name__ == "__main__":
    main()
