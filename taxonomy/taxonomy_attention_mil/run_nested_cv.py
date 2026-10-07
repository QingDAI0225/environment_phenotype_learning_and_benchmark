#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from model import TaxonAttentionMIL


ENVIRONMENTS = ["Freshwater", "Gut", "Marine", "Soil", "Wastewater"]
ENV_TO_INDEX = {name: index for index, name in enumerate(ENVIRONMENTS)}
SPECIAL_TOKENS: tuple[str, ...] = ()
TAXONOMY_INPUT_PROTOCOL = "training_vocabulary_species_only"
CHECKPOINT_PROTOCOL = "smoothed_macro_f1_then_log_loss_inner_validation"


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    prevalence_min_samples: int
    embedding_dim: int
    attention_hidden_dim: int
    attention_type: str
    classifier_head_type: str
    classifier_hidden_dim: int
    dropout: float
    learning_rate: float
    weight_decay: float
    training_epochs: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, required=True, choices=range(1, 7))
    parser.add_argument(
        "--candidate-panel",
        type=Path,
        default=Path(__file__).with_name("candidate_panel.tsv"),
    )
    parser.add_argument("--expected-candidates", type=int, default=30)
    parser.add_argument("--seeds", default="20260827,20260828,20260829")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--min-epochs-before-selection", type=int, default=15)
    parser.add_argument("--min-epochs-before-stop", type=int, default=25)
    parser.add_argument("--selection-smoothing-window", type=int, default=5)
    parser.add_argument("--top-k-attention", type=int, default=20)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def parse_list(text: str, cast: type) -> list:
    return [cast(value) for value in text.split(",") if value]


def load_candidates(path: Path, expected_candidates: int = 30) -> list[Candidate]:
    rows = read_tsv(path)
    required = {field.name for field in Candidate.__dataclass_fields__.values()}
    if not rows or set(rows[0]) != required:
        raise RuntimeError(
            f"Candidate panel fields must be exactly {sorted(required)}; observed {sorted(rows[0] if rows else [])}"
        )
    candidates = [
        Candidate(
            candidate_id=row["candidate_id"],
            prevalence_min_samples=int(row["prevalence_min_samples"]),
            embedding_dim=int(row["embedding_dim"]),
            attention_hidden_dim=int(row["attention_hidden_dim"]),
            attention_type=row["attention_type"],
            classifier_head_type=row["classifier_head_type"],
            classifier_hidden_dim=int(row["classifier_hidden_dim"]),
            dropout=float(row["dropout"]),
            learning_rate=float(row["learning_rate"]),
            weight_decay=float(row["weight_decay"]),
            training_epochs=int(row["training_epochs"]),
        )
        for row in rows
    ]
    if len(candidates) != expected_candidates:
        raise RuntimeError(
            f"Expected {expected_candidates} candidate rows, observed {len(candidates)} in {path}"
        )
    if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
        raise RuntimeError("Candidate IDs must be unique")
    for candidate in candidates:
        if candidate.prevalence_min_samples != 1 or candidate.training_epochs < 1:
            raise RuntimeError(f"Invalid candidate: {candidate}")
        if candidate.attention_type not in {"standard", "gated"}:
            raise RuntimeError(f"Invalid attention type: {candidate}")
        if candidate.classifier_head_type not in {"linear", "mlp"}:
            raise RuntimeError(f"Invalid classifier type: {candidate}")
        if candidate.classifier_head_type == "linear" and candidate.classifier_hidden_dim != 0:
            raise RuntimeError(f"Linear classifier must have hidden dimension 0: {candidate}")
        if candidate.classifier_head_type == "mlp" and candidate.classifier_hidden_dim < 1:
            raise RuntimeError(f"MLP classifier must have a positive hidden dimension: {candidate}")
    signatures = {
        tuple((key, value) for key, value in asdict(candidate).items() if key != "candidate_id")
        for candidate in candidates
    }
    if len(signatures) != len(candidates):
        raise RuntimeError("Candidate panel contains duplicate estimator configurations")
    return candidates


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    value = "\0".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big") & 0x7FFFFFFF


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_samples(metadata_path: Path, reports_dir: Path) -> list[dict[str, object]]:
    metadata = read_tsv(metadata_path)
    required = {
        "environment", "benchmark_project_id", "source_bioproject_accession",
        "biosample_accession", "run_accession",
    }
    if not metadata or not required.issubset(metadata[0]):
        raise RuntimeError(f"Metadata lacks fields: {sorted(required - set(metadata[0] if metadata else []))}")
    samples = []
    for row in metadata:
        sample_id = row["biosample_accession"]
        report = reports_dir / f"{sample_id}.report.tsv"
        species: dict[str, tuple[str, int]] = {}
        unclassified = root_count = None
        with report.open() as handle:
            for line_number, line in enumerate(handle, start=1):
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 6:
                    raise RuntimeError(f"Malformed report row {report}:{line_number}")
                _, clade, _, rank, taxid, name = fields
                if rank == "U":
                    unclassified = int(clade)
                elif rank == "R" and taxid == "1":
                    root_count = int(clade)
                elif rank == "S":
                    if taxid in species:
                        raise RuntimeError(f"Duplicate species taxid {taxid} in {report}")
                    species[taxid] = (name.strip(), int(clade))
        if unclassified is None or root_count is None or unclassified + root_count != 2000:
            raise RuntimeError(f"Invalid 2000-read accounting: {report}")
        species_total = sum(count for _, count in species.values())
        other = 2000 - unclassified - species_total
        if other < 0:
            raise RuntimeError(f"Negative OTHER_ASSIGNED count: {report}")
        samples.append({
            **row, "report_path": str(report), "species": species,
            "unclassified": unclassified, "other_assigned": other,
        })
    if len(samples) != 150 or len({row["biosample_accession"] for row in samples}) != 150:
        raise RuntimeError(f"Expected 150 unique samples, observed {len(samples)}")
    return samples


def project_folds(rows: list[dict[str, object]], expected_projects: int) -> list[dict[str, str]]:
    by_environment: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_environment[str(row["environment"])].add(str(row["benchmark_project_id"]))
    if set(by_environment) != set(ENVIRONMENTS):
        raise RuntimeError(f"Unexpected environments: {sorted(by_environment)}")
    projects = {env: sorted(by_environment[env]) for env in ENVIRONMENTS}
    if any(len(values) != expected_projects for values in projects.values()):
        raise RuntimeError(f"Expected {expected_projects} projects per environment: {projects}")
    return [{env: projects[env][fold] for env in ENVIRONMENTS} for fold in range(expected_projects)]


def split_rows(rows: list[dict[str, object]], heldout: dict[str, str]) -> tuple[list, list]:
    train = [row for row in rows if row["benchmark_project_id"] != heldout[str(row["environment"])]]
    test = [row for row in rows if row["benchmark_project_id"] == heldout[str(row["environment"])]]
    for field in ("biosample_accession", "benchmark_project_id", "source_bioproject_accession"):
        overlap = {str(row[field]) for row in train} & {str(row[field]) for row in test}
        if overlap:
            raise RuntimeError(f"{field} leakage: {sorted(overlap)}")
    return train, test


def build_vocabulary(rows: list[dict[str, object]], prevalence: int) -> tuple[list[str], dict[str, str]]:
    prevalence_counts: dict[str, int] = defaultdict(int)
    names: dict[str, str] = {}
    for row in rows:
        for taxid, (name, count) in row["species"].items():
            if count > 0:
                prevalence_counts[taxid] += 1
                if taxid in names and names[taxid] != name:
                    raise RuntimeError(f"Taxid {taxid} has inconsistent names")
                names[taxid] = name
    retained = sorted(
        (taxid for taxid, count in prevalence_counts.items() if count >= prevalence),
        key=lambda value: int(value),
    )
    return retained, names


def make_bags(rows: list[dict[str, object]], vocabulary: list[str]) -> list[dict[str, object]]:
    token_to_index = {token: index for index, token in enumerate(vocabulary)}
    bags = []
    for row in rows:
        counts = defaultdict(int)
        for taxid, (_, count) in row["species"].items():
            if taxid in token_to_index:
                counts[taxid] += count
        counts = {token: count for token, count in counts.items() if count > 0}
        expected_retained_reads = sum(
            int(value[1]) for taxid, value in row["species"].items() if taxid in token_to_index
        )
        if sum(counts.values()) != expected_retained_reads or expected_retained_reads <= 0:
            raise RuntimeError(f"Retained-species bag mass mismatch: {row['biosample_accession']}")
        tokens = sorted(counts, key=token_to_index.__getitem__)
        bags.append({
            "row": row,
            "token_ids": np.asarray([token_to_index[token] for token in tokens], dtype=np.int64),
            "tokens": tokens,
            "counts": np.asarray([counts[token] for token in tokens], dtype=np.float32),
            "label": ENV_TO_INDEX[str(row["environment"])],
        })
    return bags


def collate(bags: list[dict[str, object]], device: torch.device) -> tuple[torch.Tensor, ...]:
    width = max(len(bag["token_ids"]) for bag in bags)
    ids = torch.zeros((len(bags), width), dtype=torch.long, device=device)
    counts = torch.zeros((len(bags), width), dtype=torch.float32, device=device)
    mask = torch.zeros((len(bags), width), dtype=torch.bool, device=device)
    labels = torch.empty(len(bags), dtype=torch.long, device=device)
    for index, bag in enumerate(bags):
        length = len(bag["token_ids"])
        ids[index, :length] = torch.as_tensor(bag["token_ids"], device=device)
        counts[index, :length] = torch.as_tensor(bag["counts"], device=device)
        mask[index, :length] = True
        labels[index] = int(bag["label"])
    return ids, counts, mask, labels


def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def predict(model: TaxonAttentionMIL, bags: list[dict[str, object]], device: torch.device) -> tuple[np.ndarray, list[np.ndarray]]:
    model.eval(); probabilities = []; attentions = []
    with torch.inference_mode():
        for start in range(0, len(bags), 32):
            batch = bags[start:start + 32]
            fitted = [bag for bag in batch if "empty_prior" not in bag]
            if fitted:
                ids, counts, mask, _ = collate(fitted, device)
                logits, weights, _ = model(ids, counts, mask)
                fitted_probs = iter(torch.softmax(logits, dim=-1).cpu().numpy())
                fitted_attention = iter(weights[index, :len(bag["token_ids"])].cpu().numpy()
                                        for index, bag in enumerate(fitted))
            for bag in batch:
                if "empty_prior" in bag:
                    probabilities.append(np.asarray(bag["empty_prior"], dtype=np.float64))
                    attentions.append(np.zeros(len(bag["token_ids"]), dtype=np.float32))
                else:
                    probabilities.append(next(fitted_probs))
                    attentions.append(next(fitted_attention))
    return np.asarray(probabilities), attentions


def train_candidate(
    train_bags: list[dict[str, object]], eval_bags: list[dict[str, object]],
    candidate: Candidate, seed: int, args: argparse.Namespace,
    device: torch.device, *, select_checkpoint: bool = True,
    fixed_epochs: int | None = None,
) -> tuple[TaxonAttentionMIL, np.ndarray, dict[str, object]]:
    set_seed(seed)
    n_taxa = max(int(ids.max()) for ids in (bag["token_ids"] for bag in train_bags + eval_bags)) + 1
    model = TaxonAttentionMIL(
        n_taxa,
        candidate.embedding_dim,
        candidate.attention_hidden_dim,
        5,
        candidate.dropout,
        candidate.attention_type,
        candidate.classifier_head_type,
        candidate.classifier_hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=candidate.learning_rate, weight_decay=candidate.weight_decay
    )
    epochs = candidate.training_epochs if fixed_epochs is None else int(fixed_epochs)
    if epochs < 1:
        raise RuntimeError(f"Training epochs must be positive, observed {epochs}")
    if select_checkpoint and candidate.training_epochs < args.min_epochs_before_selection:
        raise RuntimeError(
            f"Candidate {candidate.candidate_id} max epochs are below the checkpoint-selection minimum"
        )

    eval_labels = np.asarray([bag["label"] for bag in eval_bags], dtype=np.int64)
    best_state = copy.deepcopy(model.state_dict())
    best_probabilities: np.ndarray | None = None
    best_epoch = 0
    best_macro_f1 = -float("inf")
    best_log_loss = float("inf")
    stale_epochs = 0
    macro_history: list[float] = []
    loss_history: list[float] = []
    history_rows: list[dict[str, object]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng(stable_seed(seed, "epoch", epoch)).permutation(len(train_bags))
        for start in range(0, len(order), args.batch_size):
            batch = [train_bags[int(index)] for index in order[start:start + args.batch_size]]
            ids, counts, mask, labels = collate(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(ids, counts, mask)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss): raise RuntimeError("Non-finite training loss")
            loss.backward(); optimizer.step()

        if not select_checkpoint:
            continue
        probabilities = predict(model, eval_bags, device)[0]
        epoch_metrics = metrics(eval_labels, probabilities)
        macro_history.append(float(epoch_metrics["macro_f1"]))
        loss_history.append(float(epoch_metrics["log_loss"]))
        window_start = max(0, len(macro_history) - args.selection_smoothing_window)
        selection_macro = float(np.mean(macro_history[window_start:]))
        selection_loss = float(np.mean(loss_history[window_start:]))
        history_rows.append({
            "epoch": epoch,
            **epoch_metrics,
            "selection_macro_f1": selection_macro,
            "selection_log_loss": selection_loss,
        })
        if epoch >= args.min_epochs_before_selection:
            improved = (
                selection_macro > best_macro_f1 + 1e-12
                or (
                    abs(selection_macro - best_macro_f1) <= 1e-12
                    and selection_loss < best_log_loss
                )
            )
            if improved:
                best_state = copy.deepcopy(model.state_dict())
                best_probabilities = probabilities.copy()
                best_epoch = epoch
                best_macro_f1 = selection_macro
                best_log_loss = selection_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
        if epoch >= args.min_epochs_before_stop and stale_epochs >= args.early_stopping_patience:
            break

    if select_checkpoint:
        if best_probabilities is None or best_epoch < 1:
            raise RuntimeError(f"No valid checkpoint selected for {candidate.candidate_id}")
        model.load_state_dict(best_state)
        probabilities = best_probabilities
    else:
        probabilities = predict(model, eval_bags, device)[0]
        final_metrics = metrics(eval_labels, probabilities)
        best_epoch = epochs
        best_macro_f1 = float(final_metrics["macro_f1"])
        best_log_loss = float(final_metrics["log_loss"])
    return model, probabilities, {
        "best_epoch": best_epoch,
        "selection_macro_f1": best_macro_f1,
        "selection_log_loss": best_log_loss,
        "epochs_completed": epoch,
        "stopped_early": int(epoch < epochs),
        "history": history_rows,
    }


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "macro_auroc": float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")),
        "log_loss": float(log_loss(labels, probabilities, labels=np.arange(5))),
    }


def selection_key(row: dict[str, object]) -> tuple:
    attention_rank = {"standard": 0, "gated": 1}[str(row["attention_type"])]
    classifier_rank = {"linear": 0, "mlp": 1}[str(row["classifier_head_type"])]
    capacity = (
        int(row["embedding_dim"])
        + int(row["attention_hidden_dim"])
        + int(row["classifier_hidden_dim"])
    )
    return (
        -float(row["mean_macro_f1"]),
        float(row["mean_log_loss"]),
        capacity,
        attention_rank,
        classifier_rank,
        int(row["training_epochs"]),
        -int(row["prevalence_min_samples"]),
        str(row["candidate_id"]),
    )


def main() -> None:
    args = parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.selection_smoothing_window < 1:
        raise RuntimeError("Selection smoothing window must be positive")
    if not (1 <= args.min_epochs_before_selection <= args.min_epochs_before_stop):
        raise RuntimeError("Invalid minimum checkpoint-selection/stopping epochs")
    if args.early_stopping_patience < 1:
        raise RuntimeError("Early-stopping patience must be positive")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    samples = load_samples(args.metadata, args.reports_dir)
    implementation = {name: sha256_file(Path(__file__).with_name(name)) for name in ("run_nested_cv.py", "model.py")}
    serialized_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest = {"schema_version": 3, "outer_fold": args.outer_fold, "args": serialized_args,
        "taxonomy_input_protocol": TAXONOMY_INPUT_PROTOCOL,
        "checkpoint_protocol": CHECKPOINT_PROTOCOL,
        "implementation_sha256": implementation, "metadata_sha256": sha256_file(args.metadata),
        "candidate_panel_sha256": sha256_file(args.candidate_panel),
        "report_sha256": {Path(row["report_path"]).name: sha256_file(Path(row["report_path"])) for row in samples},
        "software": {"python": os.sys.version, "numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__}}
    complete_path = args.out_dir / "COMPLETE.json"
    if complete_path.exists():
        saved_manifest = json.loads((args.out_dir / "run_manifest.json").read_text())
        if saved_manifest != manifest:
            raise RuntimeError(f"Immutable completed run identity mismatch: {args.out_dir}")
        complete = json.loads(complete_path.read_text())
        for name, expected in complete["artifacts"].items():
            if sha256_file(args.out_dir / name) != expected:
                raise RuntimeError(f"Completed artifact mismatch: {args.out_dir / name}")
        for name, expected in complete["models"].items():
            if sha256_file(args.out_dir / "models" / name) != expected:
                raise RuntimeError(f"Completed model mismatch: {args.out_dir / 'models' / name}")
        print(f"[SKIP] verified immutable completed run: {args.out_dir}")
        return
    outer_heldout = project_folds(samples, 6)[args.outer_fold - 1]
    outer_train, outer_test = split_rows(samples, outer_heldout)
    if (len(outer_train), len(outer_test)) != (125, 25): raise RuntimeError("Unexpected outer sizes")
    seeds = parse_list(args.seeds, int)
    candidates = load_candidates(args.candidate_panel, args.expected_candidates)
    inner_rows = []
    inner_seed_rows = []

    for inner_fold, inner_heldout in enumerate(project_folds(outer_train, 5), start=1):
        train_rows, eval_rows = split_rows(outer_train, inner_heldout)
        bag_cache = {}
        for candidate in candidates:
            if candidate.prevalence_min_samples not in bag_cache:
                vocabulary, _ = build_vocabulary(train_rows, candidate.prevalence_min_samples)
                bag_cache[candidate.prevalence_min_samples] = (
                    vocabulary,
                    make_bags(train_rows, vocabulary),
                    make_bags(eval_rows, vocabulary),
                )
            vocabulary, train_bags, eval_bags = bag_cache[candidate.prevalence_min_samples]
            labels_eval = np.asarray([bag["label"] for bag in eval_bags])
            seed_probabilities = []
            for seed in seeds:
                _, probabilities, train_info = train_candidate(
                    train_bags,
                    eval_bags,
                    candidate,
                    stable_seed("inner", args.outer_fold, inner_fold, seed),
                    args,
                    device,
                )
                seed_probabilities.append(probabilities)
                seed_metrics = metrics(labels_eval, probabilities)
                inner_seed_rows.append({
                    "outer_fold": args.outer_fold,
                    "inner_fold": inner_fold,
                    "candidate_id": candidate.candidate_id,
                    "seed": seed,
                    "resolved_training_seed": stable_seed("inner", args.outer_fold, inner_fold, seed),
                    "best_epoch": train_info["best_epoch"],
                    "epochs_completed": train_info["epochs_completed"],
                    "stopped_early": train_info["stopped_early"],
                    **seed_metrics,
                    "selection_macro_f1": train_info["selection_macro_f1"],
                    "selection_log_loss": train_info["selection_log_loss"],
                })
            fold_metrics = metrics(labels_eval, np.mean(seed_probabilities, axis=0))
            inner_rows.append({"outer_fold": args.outer_fold, "inner_fold": inner_fold,
                **asdict(candidate), **fold_metrics, "vocabulary_size": len(vocabulary)})

    write_tsv(args.out_dir / "inner_cv_results.tsv", inner_rows, list(inner_rows[0]))
    write_tsv(args.out_dir / "inner_seed_results.tsv", inner_seed_rows, list(inner_seed_rows[0]))
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in inner_rows: grouped[str(row["candidate_id"])].append(row)
    summaries = []
    for candidate_id, rows in grouped.items():
        candidate = next(item for item in candidates if item.candidate_id == candidate_id)
        candidate_seed_rows = [row for row in inner_seed_rows if row["candidate_id"] == candidate_id]
        best_epochs = [int(row["best_epoch"]) for row in candidate_seed_rows]
        summaries.append({**asdict(candidate),
            "mean_macro_f1": float(np.mean([row["macro_f1"] for row in rows])),
            "mean_log_loss": float(np.mean([row["log_loss"] for row in rows])),
            "mean_macro_auroc": float(np.mean([row["macro_auroc"] for row in rows])),
            "selected_refit_epoch": int(np.median(best_epochs)),
            "mean_best_epoch": float(np.mean(best_epochs)),
            "sd_best_epoch": float(np.std(best_epochs, ddof=1)) if len(best_epochs) > 1 else 0.0})
    summaries.sort(key=selection_key)
    write_tsv(args.out_dir / "candidate_summary.tsv", summaries, list(summaries[0]))
    selected = summaries[0]
    selected_candidate = next(
        candidate for candidate in candidates if candidate.candidate_id == selected["candidate_id"]
    )
    vocabulary, names = build_vocabulary(outer_train, selected_candidate.prevalence_min_samples)
    train_bags = make_bags(outer_train, vocabulary); test_bags = make_bags(outer_test, vocabulary)
    all_bags = make_bags(outer_train + outer_test, vocabulary)
    model_dir = args.out_dir / "models"; model_dir.mkdir(exist_ok=True)
    test_probabilities = []; all_attentions = []
    for seed in seeds:
        model, probabilities, _ = train_candidate(
            train_bags,
            test_bags,
            selected_candidate,
            stable_seed("outer_refit", args.outer_fold, selected_candidate.candidate_id, seed),
            args,
            device,
            select_checkpoint=False,
            fixed_epochs=int(selected["selected_refit_epoch"]),
        )
        test_probabilities.append(probabilities)
        all_attentions.append(predict(model, all_bags, device)[1])
        torch.save({"state_dict": model.state_dict(), "vocabulary": vocabulary,
            "taxon_names": names, "candidate": asdict(selected_candidate),
            "seed": seed, "selected_refit_epoch": int(selected["selected_refit_epoch"])},
            model_dir / f"seed_{seed}.pt")
    ensemble = np.mean(test_probabilities, axis=0); y_test = np.asarray([bag["label"] for bag in test_bags])
    outer_metrics = metrics(y_test, ensemble)
    prediction_rows = []
    for bag, probability in zip(test_bags, ensemble, strict=True):
        row = bag["row"]; prediction_rows.append({"outer_fold": args.outer_fold,
            "sample_id": row["biosample_accession"],
            "true_label": row["environment"], "predicted_label": ENVIRONMENTS[int(probability.argmax())],
            "benchmark_project_id": row["benchmark_project_id"], "source_bioproject_accession": row["source_bioproject_accession"],
            **{f"prob_{env}": probability[index] for index, env in enumerate(ENVIRONMENTS)}})
    write_tsv(args.out_dir / "outer_predictions.tsv", prediction_rows, list(prediction_rows[0]))
    write_json(args.out_dir / "outer_metrics.json", outer_metrics)
    write_json(args.out_dir / "selected_hyperparameters.json", {
        **selected, "outer_heldout": outer_heldout, "vocabulary_size": len(vocabulary)
    })

    attention_rows = []; high_rows = []; diagnostic_rows = []
    test_ids = {row["biosample_accession"] for row in outer_test}
    for sample_index, bag in enumerate(all_bags):
        weights = np.stack([seed_weights[sample_index] for seed_weights in all_attentions])
        mean_weights = weights.mean(axis=0); row = bag["row"]
        entropy = float(-(mean_weights * np.log(np.clip(mean_weights, 1e-300, 1))).sum())
        order = np.argsort(-mean_weights)
        diagnostic_rows.append({"outer_fold": args.outer_fold,
            "sample_id": row["biosample_accession"], "environment": row["environment"],
            "benchmark_project_id": row["benchmark_project_id"], "split_role": "outer_test" if row["biosample_accession"] in test_ids else "outer_train",
            "n_instances": len(mean_weights), "attention_entropy": entropy, "attention_perplexity": float(np.exp(entropy)),
            "n_eff_inverse_simpson": float(1.0 / np.square(mean_weights).sum()), "top1_attention_mass": float(mean_weights[order[:1]].sum()),
            "top5_attention_mass": float(mean_weights[order[:5]].sum())})
        for rank_position, index in enumerate(order, start=1):
            token = bag["tokens"][int(index)]; count = float(bag["counts"][int(index)])
            retained_species_reads = float(np.sum(bag["counts"]))
            abundance = count / retained_species_reads
            audit = {"outer_fold": args.outer_fold,
                "sample_id": row["biosample_accession"], "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"], "source_bioproject_accession": row["source_bioproject_accession"],
                "split_role": "outer_test" if row["biosample_accession"] in test_ids else "outer_train",
                "attention_rank": rank_position, "token": token, "taxid": token if token not in SPECIAL_TOKENS else "",
                "taxon_name": names.get(token, token), "read_count": int(count),
                "retained_species_reads": int(retained_species_reads), "relative_abundance": abundance,
                "attention_mean": float(mean_weights[index]),
                "attention_sd": float(weights[:, index].std(ddof=1)) if len(weights) > 1 else 0.0,
                "attention_enrichment": float(mean_weights[index] / abundance)}
            attention_rows.append(audit)
            if rank_position <= args.top_k_attention: high_rows.append(audit)
    fields = list(attention_rows[0]); write_tsv(args.out_dir / "taxon_attention.tsv", attention_rows, fields)
    write_tsv(args.out_dir / "high_attention_taxa.tsv", high_rows, fields)
    write_tsv(args.out_dir / "attention_diagnostics.tsv", diagnostic_rows, list(diagnostic_rows[0]))

    write_json(args.out_dir / "run_manifest.json", manifest)
    artifacts = ["inner_cv_results.tsv", "inner_seed_results.tsv", "candidate_summary.tsv", "outer_predictions.tsv", "outer_metrics.json",
        "selected_hyperparameters.json", "taxon_attention.tsv", "high_attention_taxa.tsv", "attention_diagnostics.tsv", "run_manifest.json"]
    write_json(args.out_dir / "COMPLETE.json", {"schema_version": 3,
        "artifacts": {name: sha256_file(args.out_dir / name) for name in artifacts},
        "models": {path.name: sha256_file(path) for path in sorted(model_dir.glob("*.pt"))}})
    print(json.dumps({"outer_fold": args.outer_fold, **outer_metrics, "selected": selected}, sort_keys=True))


if __name__ == "__main__": main()
