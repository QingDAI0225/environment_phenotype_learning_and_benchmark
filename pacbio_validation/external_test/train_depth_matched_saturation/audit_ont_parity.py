#!/usr/bin/env python3
"""Replay saved ONT outer predictions for the ABMIL checkpoints before PacBio use."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

import predict as external

ROOT = external.ROOT
ANALYSES = external.ANALYSES
SOURCE = ANALYSES / "environment_attention_optuna_expanded56_v2/embedding"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("evo2_abmil", "taxonomy_abmil_species"), required=True)
    parser.add_argument("--depth", type=int, choices=external.DEPTHS, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 7), required=True)
    args = parser.parse_args()
    root = external.FULL if args.depth == 2000 else external.LOW
    source = external.source_dir(args.method, args.depth, args.fold)
    checkpoints, hashes = external.checked_checkpoints(source, args.depth, args.fold)
    snapshot = root / "code_snapshot"
    sys.path[:0] = [str(snapshot / x) for x in ("embedding_depth_retrain", "taxonomy", "shared")]
    from dataset import asset_identities, file_map, load_bags, read_subsets  # noqa: E402
    from summarize_kraken2_reports import parse_report  # noqa: E402
    if args.method == "evo2_abmil":
        references = []
        for seed in (1, 2, 3):
            path = source / f"seed_{seed}_predictions.tsv"
            marker = json.loads((source / f"seed_{seed}_COMPLETE.json").read_text())
            if marker["predictions_sha256"] != external.digest(path):
                raise RuntimeError(f"Changed archived ONT predictions: {path}")
            references.append({r["sample_id"]: r for r in rows(path) if int(r["replicate"]) == 1})
    else:
        path = source / "seed_predictions.tsv"
        marker = json.loads((source / "COMPLETE.json").read_text())
        if marker["artifacts"]["seed_predictions.tsv"] != external.digest(path):
            raise RuntimeError(f"Changed archived ONT predictions: {path}")
        references = [{r["sample_id"]: r for r in rows(path)
                       if int(r["replicate"]) == 1 and int(r["seed_index"]) == seed}
                      for seed in (1, 2, 3)]
    sample_ids = sorted(references[0])
    if len(sample_ids) != 25 or any(set(ref) != set(sample_ids) for ref in references):
        raise RuntimeError("Unexpected archived ONT outer test cohort")
    result = []
    if args.method == "evo2_abmil":
        original = json.loads((SOURCE / f"outer_fold_{args.fold:02d}/run_manifest.json").read_text())
        index = {r["biosample_accession"]: r for r in rows(Path(original["embedding"]["run_index"]))}
        subset = read_subsets(root / "frozen_subsets/sampled_read_id_manifest.tsv", args.depth, set(sample_ids))
        required = {sample: subset[(1, sample)] for sample in sample_ids}
        paths = file_map(index, required)
        assets = asset_identities(Path(original["embedding"]["asset_manifest"]),
                                  {path for read_paths in paths.values() for path in read_paths.values()})
        raw = load_bags(paths, assets)
        labels = np.asarray([external.EMBEDDING_ORDER.index(references[0][sample]["true_label"])
                             for sample in sample_ids], dtype=np.int64)
        device = torch.device("cpu")
        for seed, checkpoint in enumerate(checkpoints):
            model = external.embedding_model(checkpoint["candidate"], int(checkpoint["transform"]["effective_dim"]))
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            bags = [torch.from_numpy(external.apply_read_space(
                np.stack([raw[sample][read_id] for read_id in sorted(raw[sample])]),
                checkpoint["transform"])) for sample in sample_ids]
            with torch.inference_mode():
                observed = np.asarray(external.evaluate_bags(model, bags, None, labels, 8, device)["probs"])
            expected = np.asarray([[float(references[seed][sample][f"prob_{label}"])
                                    for label in external.EMBEDDING_ORDER] for sample in sample_ids])
            result.append(float(np.abs(observed - expected).max()))
    else:
        device = torch.device("cpu")
        counts = {}
        for sample in sample_ids:
            path = root / "frozen_subsets/reports" / f"{sample}.k{args.depth}.r1.report.tsv"
            species = {}
            total = 0
            with path.open() as handle:
                for line in handle:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) < 6:
                        continue
                    if fields[3] in ("U", "R"):
                        total += int(fields[1])
                    if fields[3] == "S" and int(fields[1]) > 0:
                        species[fields[4]] = int(fields[1])
            if total != args.depth:
                raise RuntimeError(f"ONT report depth mismatch: {path}")
            counts[sample] = species
        for seed, checkpoint in enumerate(checkpoints):
            config = checkpoint["candidate"]
            vocab = checkpoint["vocabulary"]
            model = external.TaxonAttentionMIL(len(vocab) + 1, int(config["embedding_dim"]),
                int(config["attention_hidden_dim"]), 5, float(config["dropout"]),
                str(config["attention_type"]), str(config["classifier_head_type"]),
                int(config["classifier_hidden_dim"]))
            model.load_state_dict(checkpoint["state_dict"])
            bags = []
            for sample in sample_ids:
                found = sorted(((vocab[taxid], count) for taxid, count in counts[sample].items()
                                if taxid in vocab), key=lambda item: item[0]) or [(0, 0)]
                bags.append({"token_ids": np.asarray([x[0] for x in found], dtype=np.int64),
                             "counts": np.asarray([x[1] for x in found], dtype=np.float32),
                             "label": external.CLASSES.index(references[seed][sample]["true_label"])})
            observed, _ = external.taxonomy_predict(model, bags, device)
            expected = np.asarray([[float(references[seed][sample][f"prob_{label}"])
                                    for label in external.CLASSES] for sample in sample_ids])
            result.append(float(np.abs(observed - expected).max()))
    if max(result) > 5e-5:
        raise RuntimeError(f"ONT ABMIL parity failed: {args.method} {args.depth} {args.fold} {result}")
    target = external.OUT / "ont_parity" / args.method / f"depth_{args.depth:04d}" / f"outer_fold_{args.fold:02d}"
    target.mkdir(parents=True, exist_ok=True)
    (target / "COMPLETE.json").write_text(json.dumps({
        "method": args.method, "depth": args.depth, "fold": args.fold,
        "source_model_sha256": hashes, "max_abs_error_by_seed": result,
        "python": sys.executable, "numpy": np.__version__, "torch": torch.__version__,
        "script_sha256": external.digest(Path(__file__))}, indent=2, sort_keys=True) + "\n")
    print(f"[COMPLETE] ONT parity {args.method} depth={args.depth} fold={args.fold} max={max(result):.3g}", flush=True)


if __name__ == "__main__":
    main()
