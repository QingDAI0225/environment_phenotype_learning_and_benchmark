#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "evo2_abmil/reference_source/attention_mil"))
sys.path.insert(0, str(ROOT / "taxonomy/taxonomy_attention_mil"))
sys.path.insert(0, str(ROOT / "shared"))

from common import ENVIRONMENTS, ENV_TO_INDEX, prediction_rows, read_tsv, sha256_file, stable_seed, write_json, write_tsv  # noqa: E402
from flexible_encoder_model import FlexibleEncoderAttentionMIL  # noqa: E402
from run_read_level_inference import evaluate_bags, seed_everything, train_fixed_epochs  # noqa: E402
from run_nested_cv import (  # noqa: E402
    Candidate as TaxonomyCandidate,
    build_vocabulary,
    make_bags,
    predict as predict_taxonomy,
    train_candidate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", choices=("taxonomy", "embedding"), required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--core-metadata", type=Path, required=True)
    parser.add_argument("--panel-metadata", type=Path, required=True)
    parser.add_argument("--core-reports", type=Path)
    parser.add_argument("--panel-reports", type=Path)
    parser.add_argument("--pca-cache", type=Path)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def task_row(path: Path, task_id: int) -> dict[str, str]:
    matches = [row for row in read_tsv(path) if int(row["task_id"]) == task_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one task {task_id}, observed {len(matches)}")
    return matches[0]


def normalized_metadata(path: Path) -> list[dict[str, str]]:
    rows = []
    for row in read_tsv(path):
        rows.append({
            **row,
            "source_bioproject_accession": row.get(
                "source_bioproject_accession", row.get("bioproject_accession", "")
            ),
        })
    return sorted(rows, key=lambda row: (row["environment"], row["benchmark_project_id"], row["biosample_accession"]))


def taxonomy_samples(metadata: Path, reports: Path) -> list[dict[str, object]]:
    samples = []
    for row in normalized_metadata(metadata):
        report = reports / f"{row['biosample_accession']}.report.tsv"
        species: dict[str, tuple[str, int]] = {}
        unclassified = root_count = None
        with report.open() as handle:
            for line_number, line in enumerate(handle, start=1):
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 6:
                    raise RuntimeError(f"Malformed Kraken2 row {report}:{line_number}")
                _, clade, _, rank, taxid, name = fields
                if rank == "U":
                    unclassified = int(clade)
                elif rank == "R" and taxid == "1":
                    root_count = int(clade)
                elif rank == "S":
                    species[taxid] = (name.strip(), int(clade))
        if unclassified is None or root_count is None or unclassified + root_count != 2000:
            raise RuntimeError(f"Invalid 2,000-read accounting: {report}")
        samples.append({**row, "report_path": str(report), "species": species})
    return samples


def taxonomy_candidate(payload: dict[str, object]) -> TaxonomyCandidate:
    return TaxonomyCandidate(
        candidate_id="fullcore_refit",
        prevalence_min_samples=int(payload["prevalence_min_samples"]),
        embedding_dim=int(payload["embedding_dim"]),
        attention_hidden_dim=int(payload["attention_hidden_dim"]),
        attention_type=str(payload["attention_type"]),
        classifier_head_type=str(payload["classifier_head_type"]),
        classifier_hidden_dim=int(payload["classifier_hidden_dim"]),
        dropout=float(payload["dropout"]),
        learning_rate=float(payload["learning_rate"]),
        weight_decay=float(payload["weight_decay"]),
        training_epochs=int(payload["training_epochs"]),
    )


def run_taxonomy(args: argparse.Namespace, task: dict[str, str], out: Path, device: torch.device) -> None:
    if args.core_reports is None or args.panel_reports is None:
        raise RuntimeError("Taxonomy mode requires core and panel reports")
    core = taxonomy_samples(args.core_metadata, args.core_reports)
    panel = taxonomy_samples(args.panel_metadata, args.panel_reports)
    candidate = taxonomy_candidate(json.loads(task["candidate_json"]))
    vocabulary, names = build_vocabulary(core, candidate.prevalence_min_samples)
    train_bags = make_bags(core, vocabulary)
    panel_bags = make_bags(panel, vocabulary)
    seed = stable_seed("fullcore_taxonomy_attention", task["source_outer_fold"], task["seed"])
    model, _, _ = train_candidate(
        train_bags, train_bags, candidate, seed,
        SimpleNamespace(batch_size=16, early_stopping_patience=20,
                        min_epochs_before_selection=15, min_epochs_before_stop=25,
                        selection_smoothing_window=5, device=str(device)),
        device, select_checkpoint=False, fixed_epochs=int(task["selected_refit_epoch"]),
    )
    probabilities, attentions = predict_taxonomy(model, panel_bags, device)
    model_path = out / "model.pt"
    torch.save({
        "state_dict": model.state_dict(), "candidate": json.loads(task["candidate_json"]),
        "vocabulary": vocabulary, "taxon_names": names, "seed": seed,
        "refit_epoch": int(task["selected_refit_epoch"]),
    }, model_path)
    write_tsv(out / "predictions.tsv", prediction_rows(normalized_metadata(args.panel_metadata), probabilities))
    diagnostics = []
    top = []
    for bag, weights in zip(panel_bags, attentions, strict=True):
        weights = np.asarray(weights, dtype=np.float64)
        order = np.argsort(-weights)
        entropy = float(-(weights * np.log(np.clip(weights, 1e-300, 1.0))).sum())
        diagnostics.append({
            "biosample_accession": bag["row"]["biosample_accession"], "n_instances": len(weights),
            "attention_entropy": entropy, "n_eff_inverse_simpson": float(1.0 / np.square(weights).sum()),
            "top1_attention_mass": float(weights[order[:1]].sum()), "top5_attention_mass": float(weights[order[:5]].sum()),
        })
        for rank, index in enumerate(order[:20], start=1):
            taxid = bag["tokens"][int(index)]
            top.append({
                "biosample_accession": bag["row"]["biosample_accession"], "attention_rank": rank,
                "taxid": taxid, "taxon_name": names[taxid], "read_count": int(bag["counts"][int(index)]),
                "attention": float(weights[int(index)]),
            })
    write_tsv(out / "attention_diagnostics.tsv", diagnostics)
    write_tsv(out / "high_attention_taxa.tsv", top)


def embedding_model(candidate: dict[str, object], input_dim: int) -> FlexibleEncoderAttentionMIL:
    return FlexibleEncoderAttentionMIL(
        input_dim=input_dim, pooling_type=str(candidate["pooling_type"]),
        encoder_hidden_dim=int(candidate["encoder_hidden_dim"]),
        encoder_num_layers=int(candidate["encoder_num_layers"]),
        encoder_residual_mode=str(candidate["encoder_residual_mode"]),
        encoder_layer_norm=bool(candidate["encoder_layer_norm"]),
        attention_hidden_dim=int(candidate["attention_hidden_dim"]),
        classifier_hidden_dim=int(candidate["classifier_hidden_dim"]),
        classifier_head_type=str(candidate["classifier_head_type"]),
        context_conditioning="none", context_hidden_dim=128,
        n_classes=len(ENVIRONMENTS), dropout=float(candidate["dropout"]), score_feat_dim=0,
    )


def run_embedding(args: argparse.Namespace, task: dict[str, str], out: Path, device: torch.device) -> None:
    if args.pca_cache is None:
        raise RuntimeError("Embedding mode requires --pca-cache")
    candidate = json.loads(task["candidate_json"])
    cache = args.pca_cache / f"pca_{int(candidate['pca_dim'])}"
    core_x = np.load(cache / "core.npy", mmap_mode="r")
    panel_x = np.load(cache / "panel.npy", mmap_mode="r")
    core_meta = read_tsv(cache / "core_samples.tsv")
    panel_meta = read_tsv(cache / "panel_samples.tsv")
    if core_x.shape[0] != len(core_meta) or panel_x.shape[0] != len(panel_meta):
        raise RuntimeError("Packed sample order/size mismatch")
    train_bags = [torch.from_numpy(np.asarray(values)) for values in core_x]
    panel_bags = [torch.from_numpy(np.asarray(values)) for values in panel_x]
    labels = np.asarray([ENV_TO_INDEX[row["environment"]] for row in core_meta], dtype=np.int64)
    seed = stable_seed("fullcore_embedding_attention", task["source_outer_fold"], task["seed"])
    seed_everything(seed)
    model = embedding_model(candidate, int(core_x.shape[-1]))
    print(
        f"[TRAIN] member={task['member_id']} pca_dim={core_x.shape[-1]} "
        f"epochs={task['selected_refit_epoch']} batch_size=8 device={device}",
        flush=True,
    )
    if device.type == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        print(
            f"[CUDA] free_gib={free_bytes / 2**30:.2f} total_gib={total_bytes / 2**30:.2f}",
            flush=True,
        )
        minimum_gib = float(os.environ.get("MINIMUM_GPU_MEMORY_GIB", "16"))
        if total_bytes < minimum_gib * 2**30:
            raise RuntimeError(
                f"Embedding ABMIL requires a GPU with at least {minimum_gib:g} GiB; "
                f"allocated GPU has {total_bytes / 2**30:.2f} GiB"
            )
    train_fixed_epochs(
        model, train_bags, None, labels, int(task["selected_refit_epoch"]), 8,
        float(candidate["learning_rate"]), float(candidate["weight_decay"]), device, seed,
    )
    print(f"[TRAIN] completed member={task['member_id']}", flush=True)
    panel_labels = np.asarray([ENV_TO_INDEX[row["environment"]] for row in panel_meta])
    evaluated = evaluate_bags(model, panel_bags, None, panel_labels, 8, device)
    probabilities = np.asarray(evaluated["probs"])
    model_path = out / "model.pt"
    torch.save({
        "state_dict": model.state_dict(), "candidate": candidate, "seed": seed,
        "refit_epoch": int(task["selected_refit_epoch"]),
        "pca_cache_complete_sha256": sha256_file(cache / "COMPLETE.json"),
    }, model_path)
    write_tsv(out / "predictions.tsv", prediction_rows(panel_meta, probabilities))
    diagnostics = []
    top = []
    model.eval()
    with torch.inference_mode():
        for sample, bag in zip(panel_meta, panel_bags, strict=True):
            x = bag.unsqueeze(0).to(device)
            mask = torch.ones((1, bag.shape[0]), dtype=torch.bool, device=device)
            _, weights, _ = model(x, mask, None)
            values = weights[0].cpu().numpy().astype(np.float64)
            order = np.argsort(-values)
            entropy = float(-(values * np.log(np.clip(values, 1e-300, 1.0))).sum())
            diagnostics.append({
                "biosample_accession": sample["biosample_accession"], "n_instances": len(values),
                "attention_entropy": entropy, "n_eff_inverse_simpson": float(1.0 / np.square(values).sum()),
                "top1_attention_mass": float(values[order[:1]].sum()), "top5_attention_mass": float(values[order[:5]].sum()),
            })
            for rank, index in enumerate(order[:20], start=1):
                top.append({"biosample_accession": sample["biosample_accession"], "attention_rank": rank,
                            "read_index": int(index), "attention": float(values[int(index)])})
    write_tsv(out / "attention_diagnostics.tsv", diagnostics)
    write_tsv(out / "high_attention_reads.tsv", top)


def main() -> None:
    args = parse_args()
    task = task_row(args.task_manifest, args.task_id)
    if task["modality"] != args.modality:
        raise RuntimeError("Task modality mismatch")
    out = args.out_root / args.method_name / "members" / f"member_{task['member_id']}"
    out.mkdir(parents=True, exist_ok=True)
    resolved_device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    device = torch.device(resolved_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.modality == "taxonomy":
        run_taxonomy(args, task, out, device)
    else:
        run_embedding(args, task, out, device)
    write_json(out / "COMPLETE.json", {
        "schema_version": 1, "task": task, "implementation_sha256": sha256_file(Path(__file__)),
        "model_sha256": sha256_file(out / "model.pt"), "predictions_sha256": sha256_file(out / "predictions.tsv"),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    })


if __name__ == "__main__":
    main()
