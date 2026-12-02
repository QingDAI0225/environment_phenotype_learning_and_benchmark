#!/usr/bin/env python3
"""Apply frozen full-core taxonomy ABMIL checkpoints to PacBio reports."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "fullcore_refit"))
from attention_member import predict_taxonomy_panel, taxonomy_samples  # noqa: E402
from common import fullcore_root, prediction_rows, sha256_file, write_json, write_tsv  # noqa: E402
from run_nested_cv import TaxonAttentionMIL  # noqa: E402
from staged_output import stage_report  # noqa: E402

MODELS = fullcore_root(ROOT)
OUT = ROOT / "pacbio_validation/external_test"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--rank", choices=("genus", "species"), default="species")
    args = p.parse_args()
    if not 1 <= args.task_id <= 18:
        raise ValueError(args.task_id)
    fold, seed = divmod(args.task_id - 1, 3)
    member = f"member_fold{fold + 1:02d}_seed{seed + 1:02d}"
    archive = MODELS / f"taxonomy_abmil_{args.rank}/members" / member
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
    metadata = OUT / "fragment_manifest.tsv"
    target = OUT / f"taxonomy_abmil_{args.rank}/members" / member
    samples = taxonomy_samples(metadata, OUT / "taxonomy/reports", args.rank,
                               converted_fallback=OUT / "abmil_reports" / args.rank)
    probabilities, attention = predict_taxonomy_panel(model, samples, vocabulary, torch.device("cpu"))
    empty = [s["biosample_accession"] for s in samples if s["biosample_accession"] not in attention]
    with stage_report(target, "COMPLETE.json", optional_files=("empty_taxonomy_bags.tsv",)) as out:
        write_tsv(out / "predictions.tsv", prediction_rows(samples, probabilities))
        if empty:
            write_tsv(out / "empty_taxonomy_bags.tsv", [{"biosample_accession": sample,
                "fallback": "uniform_five_class_probability"} for sample in empty])
        write_json(out / "COMPLETE.json", {"n_panel": len(samples), "n_empty_bags": len(empty),
            "source_model_sha256": complete["model_sha256"], "predictions_sha256": sha256_file(out / "predictions.tsv"),
            "implementation_sha256": sha256_file(Path(__file__))})
    print("[COMPLETE]", target, "empty_bags", len(empty))


if __name__ == "__main__":
    main()
