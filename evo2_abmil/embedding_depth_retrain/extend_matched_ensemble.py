#!/usr/bin/env python3
"""Add seeds 4–10 to selected matched-depth Evo2 ABMIL fits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import run_matched as base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--run-index", type=Path)
    parser.add_argument("--asset-manifest", type=Path)
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--matched-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--train-replicate", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--depth", type=int, choices=base.DEPTHS[:-1], required=True)
    parser.add_argument("--trials", type=int, default=56)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for field in ("source_root", "subset_manifest", "matched_root", "out_dir"):
        if getattr(args, field) is not None:
            setattr(args, field, getattr(args, field).resolve())
    args.align_main = True
    return args


def sha(path: Path) -> str:
    return base.sha256_file(path)


def main() -> None:
    args = parse_args()
    if args.trials != 56:
        raise ValueError("The matched-depth search uses 56 trials")
    unit = (Path(f"depth_{args.depth:04d}") /
            f"train_rep_{args.train_replicate:02d}" /
            f"outer_fold_{args.outer_fold:02d}")
    source = args.matched_root / unit
    destination = args.out_dir / unit
    complete = json.loads((source / "COMPLETE.json").read_text())
    required = {"run_manifest.json": "run_manifest_sha256",
                "selected_candidate.json": "selected_candidate_sha256",
                "seed_predictions.tsv": "seed_predictions_sha256"}
    for filename, key in required.items():
        if sha(source / filename) != complete[key]:
            raise ValueError(f"Three-seed matched unit changed: {source / filename}")
    for seed_index in (1, 2, 3):
        if sha(source / f"model_seed_{seed_index}.pt") != complete["model_sha256"][str(seed_index)]:
            raise ValueError(f"Three-seed checkpoint changed: {source}, seed {seed_index}")
    source_run, core, splits, outer_train, outer_test, subsets, choices, identity = base.load_bound_inputs(args)
    recorded = json.loads((source / "run_manifest.json").read_text())
    for key in ("depth", "outer_fold", "training_replicate", "align_main",
                "primary_trials", "pca_choices", "selection"):
        if recorded[key] != identity[key]:
            raise ValueError(f"Matched protocol changed at {key}: {source}")
    def input_hashes(inputs):
        return sorted((Path(name).name, digest) for name, digest in inputs.items())
    if input_hashes(recorded["inputs"]) != input_hashes(identity["inputs"]):
        raise ValueError(f"Frozen input content changed: {source}")
    selected = json.loads((source / "selected_candidate.json").read_text())
    checkpoint = torch.load(source / "model_seed_1.pt", map_location="cpu", weights_only=False)
    if (checkpoint["candidate"] != selected["candidate"] or
            checkpoint["refit_epoch"] != selected["selected_refit_epoch"] or
            checkpoint["depth"] != args.depth or checkpoint["outer_fold"] != args.outer_fold):
        raise ValueError(f"Reference refit metadata changed: {source}")
    if args.validate_only:
        print(json.dumps({"unit": str(unit), "train_biosamples": len(outer_train),
                          "test_biosamples": len(outer_test), "additional_seeds": list(range(4, 11))},
                         sort_keys=True))
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device(args.device)
    labels = {sample: base.ENV_ORDER.index(row["environment"]) for sample, row in core.items()}
    sample_key = {sample: (row["environment"], row["benchmark_project_id"], sample)
                  for sample, row in core.items()}
    train_order = sorted(outer_train, key=sample_key.__getitem__)
    test_order = sorted(outer_test, key=sample_key.__getitem__)
    chosen_dim = base.effective_pca_dim(int(selected["candidate"]["pca_dim"]), args.depth)
    transform = checkpoint["transform"]
    if (chosen_dim == 0) != (transform.get("pca") is None):
        raise ValueError(f"Reference transform/PCA mismatch: {source}")

    train_required = {sample: subsets[(args.train_replicate, sample)] for sample in outer_train}
    train_paths = base.file_map(core, train_required)
    asset_manifest = Path(source_run["embedding"]["asset_manifest"])
    train_identities = base.asset_identities(asset_manifest,
        {path for paths in train_paths.values() for path in paths.values()})
    train_raw = base.load_bags(train_paths, train_identities, normalize=False)
    train_matrix, train_slices = base.ordered_matrix(train_raw, train_order, normalize=True)
    fitted_matrix, fitted_transform = base.fit_read_space(train_matrix, chosen_dim, True)
    for field in ("mean_", "scale_"):
        if not np.allclose(getattr(fitted_transform["scaler"], field),
                           getattr(transform["scaler"], field), rtol=1e-6, atol=1e-6):
            raise ValueError(f"Saved training scaler mismatch ({field}): {source}")
    if chosen_dim and not np.allclose(fitted_transform["pca"].components_,
                                      transform["pca"].components_, rtol=1e-5, atol=1e-5):
        raise ValueError(f"Saved training PCA mismatch: {source}")
    final_matrix = (fitted_matrix[:, :chosen_dim] if chosen_dim else
                    fitted_transform["scaler"].transform(train_matrix).astype(np.float32, copy=False))
    train_bags = [torch.from_numpy(final_matrix[train_slices[sample]]) for sample in train_order]
    train_y = np.asarray([labels[sample] for sample in train_order], dtype=np.int64)
    del train_raw, train_matrix, fitted_matrix, final_matrix

    test_required = {sample: set().union(*(subsets[(rep, sample)] for rep in range(1, 11)))
                     for sample in outer_test}
    test_paths = base.file_map(core, test_required)
    test_identities = base.asset_identities(asset_manifest,
        {path for paths in test_paths.values() for path in paths.values()})
    test_raw = base.load_bags(test_paths, test_identities, normalize=False)
    test_matrix, test_slices = base.ordered_matrix(test_raw, test_order, normalize=True)
    test_matrix = base.apply_read_space(test_matrix, transform)
    if chosen_dim:
        test_matrix = test_matrix[:, :chosen_dim]
    positions = {sample: {read_id: test_slices[sample].start + i
                          for i, read_id in enumerate(sorted(test_raw[sample]))}
                 for sample in test_order}
    test_bags = {rep: [torch.from_numpy(test_matrix[
        [positions[sample][read_id] for read_id in sorted(subsets[(rep, sample)])]])
        for sample in test_order] for rep in range(1, 11)}
    test_y = np.asarray([labels[sample] for sample in test_order], dtype=np.int64)
    del test_raw, test_matrix

    # A saved seed must reproduce its first test subset under this exact transform.
    reference = base.make_model(base.model_args(selected["candidate"]),
                                4096 if chosen_dim == 0 else chosen_dim)
    reference.load_state_dict(checkpoint["state_dict"])
    reference.to(device)
    predicted = base.evaluate_bags(reference, test_bags[1], None, test_y, 8, device)["probs"]
    first_rows = [row for row in base.read_tsv(source / "seed_1_predictions.tsv")
                  if int(row["replicate"]) == 1]
    by_sample = {row["sample_id"]: row for row in first_rows}
    expected = np.asarray([[float(by_sample[sample][field]) for field in base.PROB_FIELDS]
                           for sample in test_order])
    if len(by_sample) != 25 or not np.allclose(predicted, expected, rtol=0, atol=5e-6):
        raise ValueError(f"Saved seed-1 predictions do not match loaded bags: {source}; "
                         f"max_abs={float(np.max(np.abs(predicted-expected)))}")
    del reference, checkpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if args.check_only:
        print(json.dumps({"unit": str(unit), "seed_1_prediction_max_abs":
                          float(np.max(np.abs(predicted - expected))),
                          "additional_seeds": list(range(4, 11))}, sort_keys=True))
        return

    destination.mkdir(parents=True, exist_ok=True)
    identity_out = {
        "matched_unit": str(source.resolve()), "matched_complete_sha256": sha(source / "COMPLETE.json"),
        "selected_candidate_sha256": sha(source / "selected_candidate.json"),
        "subset_manifest_sha256": sha(args.subset_manifest), "seed_indices": list(range(4, 11)),
        "implementation_sha256": sha(Path(__file__)),
    }
    base.write_json_immutable(destination / "run_manifest.json", identity_out)
    for seed_index in range(4, 11):
        output = destination / f"seed_{seed_index}"
        output.mkdir(exist_ok=True)
        marker = output / "COMPLETE.json"
        if marker.is_file():
            done = json.loads(marker.read_text())
            if (done["run_manifest_sha256"] != sha(destination / "run_manifest.json") or
                    done["checkpoint_sha256"] != sha(output / "model.pt") or
                    done["predictions_sha256"] != sha(output / "predictions.tsv")):
                raise ValueError(f"Completed seed changed: {output}")
            continue
        seed = base.stable_seed(1729, "model_seed", seed_index)
        base.seed_everything(seed)
        model = base.make_model(base.model_args(selected["candidate"]),
                                4096 if chosen_dim == 0 else chosen_dim)
        base.train_fixed_epochs(
            model, train_bags, None, train_y, int(selected["selected_refit_epoch"]), 8,
            float(selected["candidate"]["learning_rate"]),
            float(selected["candidate"]["weight_decay"]), device,
            seed + args.outer_fold + 10000,
        )
        temporary = output / f".model.{os.getpid()}.tmp"
        torch.save({"state_dict": model.cpu().state_dict(), "candidate": selected["candidate"],
                    "transform": transform, "seed": seed,
                    "refit_epoch": int(selected["selected_refit_epoch"]),
                    "depth": args.depth, "outer_fold": args.outer_fold}, temporary)
        os.replace(temporary, output / "model.pt")
        model.to(device)
        rows = []
        for rep in range(1, 11):
            probabilities = base.evaluate_bags(model, test_bags[rep], None, test_y, 8, device)["probs"]
            for i, sample in enumerate(test_order):
                rows.append({"outer_fold": args.outer_fold, "depth": args.depth,
                             "replicate": rep, "seed_index": seed_index,
                             "sample_id": sample, "true_label": core[sample]["environment"],
                             **{field: float(probabilities[i, j])
                                for j, field in enumerate(base.PROB_FIELDS)}})
        base.write_tsv_immutable(output / "predictions.tsv", rows)
        base.write_json_immutable(marker, {
            "run_manifest_sha256": sha(destination / "run_manifest.json"),
            "checkpoint_sha256": sha(output / "model.pt"),
            "predictions_sha256": sha(output / "predictions.tsv"),
            "seed_index": seed_index,
        })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(destination)


if __name__ == "__main__":
    main()
