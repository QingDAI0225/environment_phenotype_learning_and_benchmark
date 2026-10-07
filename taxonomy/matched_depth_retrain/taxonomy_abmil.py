#!/usr/bin/env python3
"""Depth-specific nested taxonomy ABMIL with a defined empty-bag state."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optuna
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss

from common import (DEPTHS, ENVIRONMENTS, ROOT, checked_complete, complete, manifest,
                    normalized_probabilities, panel, read_ids, sha256,
                    write_json_immutable, write_tsv_immutable)
from io_utils import stable_seed
from splits import split_sample_ids

sys.path.insert(0, str(ROOT / "taxonomy_attention_mil"))
from run_nested_cv import Candidate, predict, train_candidate  # noqa: E402
from search_space import complexity_key, suggest_candidate  # noqa: E402
from main_optuna import run_waves  # noqa: E402

def metric(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"macro_f1": float(f1_score(y, p.argmax(axis=1), labels=np.arange(5), average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y, p.argmax(axis=1))),
            "log_loss": float(log_loss(y, p, labels=np.arange(5)))}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    parser.add_argument("--rank", choices=("genus", "species"), default="species")
    parser.add_argument("--outer-fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--train-replicate", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--selected-depth-root", type=Path)
    parser.add_argument("--subset-manifest", type=Path, required=True)
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=28)
    parser.add_argument("--align-main", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def load_rank(report_root: Path, depth: int, samples: set[str], reps: range, rank: str):
    counts = {}
    hashes = {}
    for rep in reps:
        for sample in sorted(samples):
            path = report_root / "reports" / f"{sample}.k{depth}.r{rep}.report.tsv"
            if not path.is_file():
                raise RuntimeError(f"Missing Kraken2 report: {path}")
            taxa = {}
            total = 0
            with path.open() as handle:
                for line in handle:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) < 6:
                        continue
                    if fields[3] in ("U", "R"):
                        total += int(fields[1])
                    if fields[3] == ("G" if rank == "genus" else "S") and int(fields[1]) > 0:
                        taxa[fields[4]] = int(fields[1])
            if total != depth:
                raise RuntimeError(f"Kraken2 report depth mismatch: {path}")
            counts[(rep, sample)] = taxa
            hashes[str(path.resolve())] = sha256(path)
    return counts, hashes


def vocabulary(counts: dict[str, dict[str, int]], sample_ids: set[str]) -> dict[str, int]:
    taxa = sorted({taxid for sample in sample_ids for taxid in counts[sample]}, key=int)
    return {taxid: index for index, taxid in enumerate(taxa)}


def class_prior(ids: list[str], labels: dict[str, int]) -> np.ndarray:
    counts = np.bincount([labels[sample] for sample in ids], minlength=len(ENVIRONMENTS))
    return counts.astype(np.float64) / counts.sum()


def bags(ids: list[str], rep: int, counts: dict[tuple[int, str], dict[str, int]],
         vocab: dict[str, int], labels: dict[str, int],
         empty_prior: np.ndarray | None = None) -> list[dict]:
    output = []
    for sample in ids:
        found = sorted(((vocab[taxon], count) for taxon, count in counts[(rep, sample)].items()
                        if taxon in vocab), key=lambda item: item[0])
        if not found:
            found = [(len(vocab), 0)]  # Empty-bag token follows all training taxa.
        bag = {"token_ids": np.asarray([item[0] for item in found], dtype=np.int64),
               "counts": np.asarray([item[1] for item in found], dtype=np.float32),
               "label": labels[sample], "sample_id": sample}
        if empty_prior is not None and found == [(len(vocab), 0)]:
            bag["empty_prior"] = empty_prior
        output.append(bag)
    return output


def candidate_object(config: dict, trial_number: int) -> Candidate:
    return Candidate(candidate_id=f"trial_{trial_number:03d}", **config)


def train_args() -> SimpleNamespace:
    return SimpleNamespace(batch_size=16, early_stopping_patience=20,
                           min_epochs_before_selection=15, min_epochs_before_stop=25,
                           selection_smoothing_window=5)


def evaluate(config: dict, trial_number: int, seed_index: int, fold: int, depth: int,
             inner_splits: list[tuple[list[str], list[str]]], counts: dict,
             labels: dict[str, int], device: torch.device,
             align_main: bool = False, train_replicate: int = 1) -> list[dict]:
    candidate = candidate_object(config, trial_number)
    rows = []
    for inner, (train_ids, val_ids) in enumerate(inner_splits, 1):
        vocab = vocabulary({sample: counts[(train_replicate, sample)] for sample in train_ids}, set(train_ids))
        train_bags = bags(train_ids, train_replicate, counts, vocab, labels)
        prior = (None if any(not bag["counts"].any() for bag in train_bags)
                 else class_prior(train_ids, labels))
        val_bags = bags(val_ids, train_replicate, counts, vocab, labels,
                        empty_prior=prior)
        seed = (stable_seed("environment_taxonomy_optuna_inner", fold, inner,
                            stable_seed(1729, "model_seed", seed_index))
                if align_main else stable_seed(1729, "taxonomy_depth", fold, depth,
                                               inner, seed_index))
        seed += (train_replicate - 1) * 100000
        model, probabilities, info = train_candidate(train_bags, val_bags, candidate, seed,
                                                       train_args(), device)
        probabilities = normalized_probabilities(probabilities)
        rows.append({"inner_fold": inner, "seed_index": seed_index,
                     "vocabulary_size": len(vocab), "best_epoch": int(info["best_epoch"]),
                     **metric(np.asarray([labels[s] for s in val_ids]), probabilities)})
        del model
    return rows


def key(row: dict) -> tuple:
    return (-row["mean_macro_f1"], row["mean_log_loss"],
            complexity_key("taxonomy", row["candidate"]), row["trial_number"])


def main() -> None:
    args = arguments()
    if args.trials < 5:
        raise RuntimeError("At least five trials are needed for top-five replication")
    if args.device == "cuda" and not torch.cuda.is_available() and not args.validate_only:
        raise RuntimeError("CUDA requested but not available")
    source, core, splits, outer_train, outer_test = panel(
        args.source_root, args.selected_depth_root, args.subset_manifest, args.depth, args.outer_fold)
    sample_order = {sample: index for index, sample in enumerate(core)}
    read_ids(args.subset_manifest, args.depth, set(core))
    report_manifest = args.report_root / "sampled_read_id_manifest.tsv"
    if report_manifest.is_file() and sha256(report_manifest) != sha256(args.subset_manifest):
        raise RuntimeError("Kraken2 and Evo2 fragment manifests differ")
    train_counts, train_hashes = load_rank(args.report_root, args.depth, outer_train,
                                          range(args.train_replicate, args.train_replicate + 1), args.rank)
    test_counts, test_hashes = load_rank(args.report_root, args.depth, outer_test, range(1, 11), args.rank)
    counts = {**train_counts, **test_counts}
    labels = {sample: ENVIRONMENTS.index(row["environment"]) for sample, row in core.items()}
    output = (args.out_dir / "taxonomy_abmil" / args.rank / f"depth_{args.depth:04d}" /
              f"train_rep_{args.train_replicate:02d}" / f"outer_fold_{args.outer_fold:02d}")
    inputs = [
        args.source_root / f"outer_fold_{args.outer_fold:02d}" / "run_manifest.json",
        args.source_root / f"outer_fold_{args.outer_fold:02d}" / "outer_ensemble_predictions.tsv",
        Path(source["split_manifest"]), Path(source["embedding"]["run_index"]),
        args.subset_manifest,
    ]
    if args.selected_depth_root is not None:
        inputs.append(args.selected_depth_root / f"depth_{args.depth:04d}" /
                      f"outer_fold_{args.outer_fold:02d}" / "run_manifest.json")
    identity = manifest(inputs, [Path(__file__), Path(__file__).with_name("common.py"),
        ROOT / "taxonomy_attention_mil" / "run_nested_cv.py",
        ROOT / "taxonomy_attention_mil" / "model.py",
        ROOT / "environment_attention_optuna" / "search_space.py",
        ROOT / "matched_depth_retrain" / "main_optuna.py"],
        method="taxonomy_abmil", rank=args.rank, depth=args.depth, outer_fold=args.outer_fold,
        primary_trials=args.trials, training_replicate=args.train_replicate,
        test_replicates=list(range(1, 11)),
        empty_bag="learned_zero_count_token_if_seen_in_training; otherwise_validation_and_test_empty_bags_use_training_class_prior", seed_base=1729,
        align_main=args.align_main,
        report_sha256={**train_hashes, **test_hashes})
    if args.validate_only:
        print(f"[OK] taxonomy ABMIL depth={args.depth} fold={args.outer_fold}")
        return
    output.mkdir(parents=True, exist_ok=True)
    if checked_complete(output, identity):
        print(f"[SKIP] {output}")
        return
    inner_splits = [
        (sorted(split_sample_ids(splits, args.outer_fold, inner, "inner_train"), key=sample_order.__getitem__),
         sorted(split_sample_ids(splits, args.outer_fold, inner, "inner_validation"), key=sample_order.__getitem__))
        for inner in range(1, 6)
    ]
    identity_digest = json.dumps(identity, sort_keys=True)
    if args.align_main:
        if args.trials != 28:
            raise RuntimeError("Main-table-aligned taxonomy search requires 28 trials")
        study = None
    else:
        study = optuna.create_study(
            study_name=f"taxonomy_depth{args.depth}_outer{args.outer_fold}",
            storage=f"sqlite:///{(output / 'study.sqlite3').resolve()}",
            direction="maximize", load_if_exists=True,
            sampler=optuna.samplers.TPESampler(
                seed=stable_seed(271828, "taxonomy_depth", args.depth, args.outer_fold),
                n_startup_trials=8, multivariate=True, group=True),
        )
        if study.user_attrs.get("identity") not in (None, identity_digest):
            raise RuntimeError("Optuna study identity mismatch")
        study.set_user_attr("identity", identity_digest)
    device = torch.device(args.device)

    def objective(trial: optuna.Trial) -> float:
        config = suggest_candidate(trial, "taxonomy")
        rows = evaluate(config, trial.number, 1, args.outer_fold, args.depth,
                        inner_splits, counts, labels, device, args.align_main, args.train_replicate)
        trial.set_user_attr("candidate", config)
        trial.set_user_attr("fold_rows", rows)
        trial.set_user_attr("mean_log_loss", float(np.mean([r["log_loss"] for r in rows])))
        return float(np.mean([r["macro_f1"] for r in rows]))

    if args.align_main:
        def evaluate_trial(number, config):
            rows = evaluate(config, number, 1, args.outer_fold, args.depth,
                            inner_splits, counts, labels, device, True, args.train_replicate)
            return float(np.mean([r["macro_f1"] for r in rows])), {
                "fold_rows": rows,
                "mean_log_loss": float(np.mean([r["log_loss"] for r in rows])),
            }

        study = run_waves(
            output / "study.sqlite3", f"taxonomy_depth{args.depth}_outer{args.outer_fold}",
            "identity", identity_digest, (8, 4, 4, 4, 4, 4), 271828 + args.train_replicate - 1,
            lambda trial: suggest_candidate(trial, "taxonomy"), evaluate_trial,
        )
    else:
        completed_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
        if len(completed_trials) > args.trials:
            raise RuntimeError("More completed Optuna trials than requested")
        study.optimize(objective, n_trials=args.trials - len(completed_trials), gc_after_trial=True)
    completed_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if len(completed_trials) != args.trials:
        raise RuntimeError("Primary Optuna search incomplete")
    primary = [{"trial_number": trial.number, "candidate": trial.user_attrs["candidate"],
                "fold_rows": trial.user_attrs["fold_rows"], "mean_macro_f1": trial.value,
                "mean_log_loss": trial.user_attrs["mean_log_loss"]} for trial in completed_trials]
    primary.sort(key=key)
    write_json_immutable(output / "primary_results.json", primary)
    replication = []
    for row in primary[:5]:
        path = output / f"replication_trial_{row['trial_number']:03d}.json"
        if path.is_file():
            unit = json.loads(path.read_text())
            if unit["candidate"] != row["candidate"] or unit["identity"] != identity_digest:
                raise RuntimeError(f"Replication identity mismatch: {path}")
        else:
            fold_rows = list(row["fold_rows"])
            for seed_index in (2, 3):
                fold_rows.extend(evaluate(row["candidate"], row["trial_number"], seed_index,
                                          args.outer_fold, args.depth, inner_splits, counts,
                                          labels, device, args.align_main, args.train_replicate))
            unit = {"trial_number": row["trial_number"], "candidate": row["candidate"],
                    "fold_rows": fold_rows,
                    "mean_macro_f1": float(np.mean([r["macro_f1"] for r in fold_rows])),
                    "mean_log_loss": float(np.mean([r["log_loss"] for r in fold_rows])),
                    "refit_epoch": int(np.rint(np.median([r["best_epoch"] for r in fold_rows]))),
                    "identity": identity_digest}
            write_json_immutable(path, unit)
        replication.append(unit)
    replication.sort(key=key)
    selected = replication[0]
    write_json_immutable(output / "selected_candidate.json", selected)
    train_order = sorted(outer_train, key=sample_order.__getitem__)
    test_order = sorted(outer_test, key=sample_order.__getitem__)
    vocab = vocabulary({sample: counts[(args.train_replicate, sample)] for sample in train_order}, outer_train)
    train_bags = bags(train_order, args.train_replicate, counts, vocab, labels)
    prior = (None if any(not bag["counts"].any() for bag in train_bags)
             else class_prior(train_order, labels))
    seed_predictions = []
    checkpoints = []
    for seed_index in (1, 2, 3):
        candidate = candidate_object(selected["candidate"], selected["trial_number"])
        seed = (stable_seed("environment_taxonomy_optuna_outer_refit", args.outer_fold,
                            stable_seed(1729, "model_seed", seed_index))
                if args.align_main else
                stable_seed(1729, "taxonomy_depth_refit", args.outer_fold, args.depth, seed_index))
        seed += (args.train_replicate - 1) * 100000
        test_rep1 = bags(test_order, 1, counts, vocab, labels, empty_prior=prior)
        model, _, _ = train_candidate(train_bags, test_rep1, candidate, seed, train_args(), device,
                                       select_checkpoint=False, fixed_epochs=selected["refit_epoch"])
        checkpoint = output / f"model_seed_{seed_index}.pt"
        temporary = checkpoint.with_name(f".{checkpoint.name}.{os.getpid()}.tmp")
        torch.save({"state_dict": model.cpu().state_dict(), "candidate": selected["candidate"],
                    "vocabulary": vocab, "seed": seed, "refit_epoch": selected["refit_epoch"],
                    "depth": args.depth, "outer_fold": args.outer_fold}, temporary)
        os.replace(temporary, checkpoint)
        checkpoints.append(checkpoint.name)
        model.to(device)
        for rep in range(1, 11):
            probabilities, _ = predict(model, bags(test_order, rep, counts, vocab, labels,
                                                    empty_prior=prior), device)
            probabilities = normalized_probabilities(probabilities)
            for i, sample in enumerate(test_order):
                seed_predictions.append({"outer_fold": args.outer_fold, "depth": args.depth,
                                         "replicate": rep, "seed_index": seed_index,
                                         "sample_id": sample, "true_label": core[sample]["environment"],
                                         **{f"prob_{label}": float(probabilities[i, j])
                                            for j, label in enumerate(ENVIRONMENTS)}})
        del model
    ensemble = []
    replicate_metrics = []
    y_test = np.asarray([labels[s] for s in test_order])
    for rep in range(1, 11):
        p = np.asarray([[np.mean([float(row[f"prob_{label}"]) for row in seed_predictions
                                  if row["replicate"] == rep and row["sample_id"] == sample])
                         for label in ENVIRONMENTS] for sample in test_order])
        p = normalized_probabilities(p)
        for i, sample in enumerate(test_order):
            ensemble.append({"outer_fold": args.outer_fold, "depth": args.depth, "replicate": rep,
                             "sample_id": sample, "true_label": core[sample]["environment"],
                             "predicted_label": ENVIRONMENTS[int(p[i].argmax())],
                             **{f"prob_{label}": float(p[i, j]) for j, label in enumerate(ENVIRONMENTS)}})
        replicate_metrics.append({"outer_fold": args.outer_fold, "depth": args.depth,
                                  "replicate": rep, "vocabulary_size": len(vocab), **metric(y_test, p)})
    write_tsv_immutable(output / "seed_predictions.tsv", seed_predictions)
    write_tsv_immutable(output / "outer_predictions.tsv", ensemble)
    write_tsv_immutable(output / "replicate_metrics.tsv", replicate_metrics)
    complete(output, identity, checkpoints + ["primary_results.json", "selected_candidate.json",
                                "seed_predictions.tsv", "outer_predictions.tsv", "replicate_metrics.tsv"])
    print(output)


if __name__ == "__main__":
    main()
