#!/usr/bin/env python3
"""Evaluate accepted 2,000-read taxonomy models on fixed smaller test bags."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
PROJECT = Path(os.environ.get("BENCHMARK_WORKSPACE") or os.environ.get("PROJECT_ROOT") or HERE.parents[3]).resolve()
sys.path[:0] = [str(PACKAGE / "taxonomy/matched_depth_retrain"),
                str(PACKAGE / "taxonomy/taxonomy_attention_mil")]

from common import ENVIRONMENTS, kraken_counts, panel, sha256, write_json_immutable, write_tsv_immutable

ANALYSES = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
TAX = ANALYSES / "ont_taxonomy_matched_depth"
ABMIL = ANALYSES / "ont_taxonomy_full_depth"
SUBSETS = ANALYSES / "ont_read_subsets/subsets_nine.tsv"
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def reference(method: str, fold: int, rank: str = "species") -> dict[str, np.ndarray]:
    if method == "abmil":
        path = ABMIL / "abmil" / rank / f"outer_fold_{fold:02d}/outer_ensemble_predictions.tsv"
        names = ("sample_id",)
    else:
        rank = "family" if method == "xgb" else "species"
        path = TAX / "results" / method / rank / "depth_2000/train_rep_01" / f"outer_fold_{fold:02d}/outer_predictions.tsv"
        names = ("sample_id",)
    return {row[names[0]]: np.asarray([float(row[f"prob_{label}"]) for label in ENVIRONMENTS])
            for row in rows(path) if row.get("replicate", "1") == "1"}


def classical_predictions(method: str, fold: int, core: dict, train: set[str], test: set[str],
                          model_path: Path | None = None):
    from argparse import Namespace
    from classical import fit_predict
    rank = "family" if method == "xgb" else "species"
    selected = TAX / "results" / method / rank / "depth_2000/train_rep_01" / f"outer_fold_{fold:02d}/selected_candidate.json"
    config = json.loads(selected.read_text())["config"]
    order = {sample: i for i, sample in enumerate(core)}
    train_ids = sorted(train, key=order.__getitem__)
    test_ids = sorted(test, key=order.__getitem__)
    train_raw, _ = kraken_counts(TAX / "reports_2000", 2000, train, rank, range(1, 2))
    train_counts = {sample: train_raw[(1, sample)] for sample in train_ids}
    labels = {sample: ENVIRONMENTS.index(row["environment"]) for sample, row in core.items()}
    args = Namespace(xgb_jobs=4, enet_max_iter=20000)
    fitted = None
    for depth in (2000, *DEPTHS):
        report_root = TAX / ("reports_2000" if depth == 2000 else "reports_low9")
        reps = range(1, 2) if depth == 2000 else range(1, 11)
        counts, _ = kraken_counts(report_root, depth, test, rank, reps)
        for rep in reps:
            test_counts = {sample: counts[(rep, sample)] for sample in test_ids}
            probabilities, _, converged, fitted = fit_predict(
                method, config, train_ids, test_ids, train_counts, test_counts, labels,
                (20260601 if method == "xgb" else 1729) + fold, args, fitted)
            if not converged:
                raise RuntimeError("Accepted elastic-net outer fit did not converge")
            if depth == 2000 and rep == 1 and model_path is not None:
                import joblib
                joblib.dump(fitted, model_path)
            yield depth, rep, test_ids, probabilities


def abmil_predictions(fold: int, core: dict, train: set[str], test: set[str], rank: str = "species"):
    import torch
    from model import TaxonAttentionMIL
    from run_nested_cv import predict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior = np.bincount([ENVIRONMENTS.index(core[s]["environment"]) for s in train], minlength=5)
    prior = prior / prior.sum()
    test_ids = sorted(test)
    for depth in (2000, *DEPTHS):
        report_root = TAX / ("reports_2000" if depth == 2000 else "reports_low9")
        reps = range(1, 2) if depth == 2000 else range(1, 11)
        counts = {}
        for rep in reps:
            for sample in test_ids:
                path = report_root / "reports" / f"{sample}.k{depth}.r{rep}.report.tsv"
                taxa = {}
                with path.open() as handle:
                    for line in handle:
                        fields = line.rstrip("\n").split("\t")
                        if len(fields) >= 6 and fields[3] == ("G" if rank == "genus" else "S") and int(fields[1]) > 0:
                            taxa[fields[4]] = int(fields[1])
                counts[(rep, sample)] = taxa
        checkpoints = []
        for seed in range(1, 4):
            path = ABMIL / "abmil" / rank / f"outer_fold_{fold:02d}/final_refit/seed_{seed}/model.pt"
            checkpoints.append(torch.load(path, map_location="cpu", weights_only=False))
        for rep in reps:
            seed_probs = []
            for checkpoint in checkpoints:
                vocab = {taxid: i for i, taxid in enumerate(checkpoint["vocabulary"])}
                candidate = checkpoint["candidate"]
                model = TaxonAttentionMIL(
                    len(vocab), candidate["embedding_dim"], candidate["attention_hidden_dim"], 5,
                    candidate["dropout"], candidate["attention_type"],
                    candidate["classifier_head_type"], candidate["classifier_hidden_dim"])
                model.load_state_dict(checkpoint["state_dict"])
                model.to(device)
                nonempty, indices = [], []
                probabilities = np.tile(prior, (len(test_ids), 1)).astype(float)
                for i, sample in enumerate(test_ids):
                    found = sorted(((vocab[taxid], count) for taxid, count in counts[(rep, sample)].items()
                                    if taxid in vocab and count > 0), key=lambda item: item[0])
                    if found:
                        nonempty.append({"token_ids": np.asarray([item[0] for item in found], dtype=np.int64),
                                         "counts": np.asarray([item[1] for item in found], dtype=np.float32),
                                         "label": ENVIRONMENTS.index(core[sample]["environment"])})
                        indices.append(i)
                if nonempty:
                    probabilities[indices] = predict(model, nonempty, device)[0]
                seed_probs.append(probabilities)
            yield depth, rep, test_ids, np.mean(seed_probs, axis=0)


def evaluate_fold(args, output):
    _, core, _, train, test = panel(None, None, SUBSETS, 2000, args.fold)
    expected = reference(args.method, args.fold, args.rank)
    predictor = classical_predictions if args.method != "abmil" else abmil_predictions
    result = []
    maximum_difference = 0.0
    full_depth_same_labels = True
    model_path = output / "fitted_model.joblib" if args.method == "xgb" else None
    reference_label_mismatches = []
    prediction_stream = (predictor(args.method, args.fold, core, train, test, model_path)
                         if args.method != "abmil" else predictor(args.fold, core, train, test, args.rank))
    for depth, rep, sample_ids, probabilities in prediction_stream:
        if depth == 2000:
            maximum_difference = max(np.max(np.abs(probabilities[i] - expected[sample]))
                                     for i, sample in enumerate(sample_ids))
            full_depth_same_labels = all(int(probabilities[i].argmax()) == int(expected[sample].argmax())
                                          for i, sample in enumerate(sample_ids))
            reference_label_mismatches = [sample for i, sample in enumerate(sample_ids)
                                          if int(probabilities[i].argmax()) != int(expected[sample].argmax())]
            if args.method != "xgb" and maximum_difference > 1e-5:
                raise RuntimeError(f"Full-depth endpoint disagrees with accepted model: {maximum_difference}")
        for i, sample in enumerate(sample_ids):
            result.append({"method": args.method, "outer_fold": args.fold, "depth": depth,
                           "replicate": rep, "sample_id": sample, "true_label": core[sample]["environment"],
                           **{f"prob_{label}": float(probabilities[i, j]) for j, label in enumerate(ENVIRONMENTS)}})
    write_tsv_immutable(output / "predictions.tsv", result)
    write_json_immutable(output / "COMPLETE.json", {
        "method": args.method, "rank": args.rank if args.method == "abmil" else None, "outer_fold": args.fold,
        "implementation_sha256": sha256(Path(__file__)),
        "canonical_low_depth_subsets_sha256": sha256(SUBSETS),
        "full_depth_reference_max_probability_difference": maximum_difference,
        "full_depth_same_labels": full_depth_same_labels,
        "reference_label_mismatches": reference_label_mismatches,
        "fitted_model_sha256": sha256(model_path) if model_path is not None else None,
        "predictions_sha256": sha256(output / "predictions.tsv"),
    })


def publish_fold(stage, output):
    marker = "COMPLETE.json"
    receipt = json.loads((stage / marker).read_text())
    artifacts = {"predictions.tsv": receipt["predictions_sha256"]}
    if receipt["fitted_model_sha256"] is not None:
        artifacts["fitted_model.joblib"] = receipt["fitted_model_sha256"]
    directory = os.open(output, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        complete = output / marker
        if complete.exists():
            previous = json.loads(complete.read_text())
            previous.setdefault("rank", receipt["rank"])
            if any(previous.get(k) != v for k, v in receipt.items() if k != "implementation_sha256"):
                raise ValueError(f"Existing fold results differ from this run: {output}")
        for name, expected in artifacts.items():
            path = output / name
            if path.exists() and sha256(path) != expected:
                raise ValueError(f"Existing fold artifact differs from this run: {path}")
        for name in artifacts:
            if not (output / name).exists():
                (stage / name).replace(output / name)
        if not complete.exists():
            (stage / marker).replace(complete)
    finally:
        os.close(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("xgb", "elastic_net", "abmil"), required=True)
    parser.add_argument("--rank", choices=("genus", "species"), default="species")
    parser.add_argument("--fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    method_dir = f"abmil_{args.rank}" if args.method == "abmil" and args.rank != "species" else args.method
    output = args.out_root / method_dir / f"outer_fold_{args.fold:02d}"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        evaluate_fold(args, stage)
        publish_fold(stage, output)
    print(output)


if __name__ == "__main__":
    main()
