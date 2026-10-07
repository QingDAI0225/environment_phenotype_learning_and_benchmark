#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from method_benchmark_common import read_tsv, write_tsv
from models import SupervisedAnchorNet


ENV_ORDER = ["Freshwater", "Gut", "Marine", "Soil", "Wastewater"]
ENV_TO_INDEX = {value: index for index, value in enumerate(ENV_ORDER)}


@dataclass(frozen=True)
class Candidate:
    model: str
    pca_dim: int
    n_anchors: int
    c_value: float = 0.0
    composition_transform: str = ""
    classifier_type: str = ""
    l1_ratio: float = 0.0
    temperature: float = 0.0
    diversity_lambda: float = 0.0
    training_epochs: int = 0

    @property
    def candidate_id(self) -> str:
        if self.model == "unsupervised":
            base = (
                f"pca{self.pca_dim}_k{self.n_anchors}"
                f"_{self.composition_transform}_{self.classifier_type}"
            )
            if self.classifier_type == "shrinkage_lda":
                return base
            suffix = f"_c{self.c_value:g}"
            if self.classifier_type == "logistic_elasticnet":
                suffix += f"_l1{self.l1_ratio:g}"
            return base + suffix
        return (
            f"pca{self.pca_dim}_k{self.n_anchors}_tau{self.temperature:g}"
            f"_div{self.diversity_lambda:g}_ep{self.training_epochs}"
        )


@dataclass
class CompositionTransform:
    name: str
    clr_pseudocount: float
    scaler: StandardScaler | None = None

    def transform(self, values: np.ndarray) -> np.ndarray:
        transformed = composition_features(values, self.name, self.clr_pseudocount)
        if self.scaler is not None:
            transformed = self.scaler.transform(transformed)
        return transformed


def parse_numbers(text: str, cast: type) -> list:
    return [cast(value.strip()) for value in text.split(",") if value.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pca-cache-dir")
    parser.add_argument("--model", choices=("unsupervised", "supervised"), required=True)
    parser.add_argument("--outer-fold", type=int, required=True)
    parser.add_argument("--phase", choices=("prewarm", "inner", "refit"), required=True)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--pca-dims", default="64,128,256")
    parser.add_argument("--anchor-counts", default="8,16,32,64")
    parser.add_argument("--unsupervised-pca-dims", default="32,64,128,256")
    parser.add_argument("--unsupervised-anchor-counts", default="32,64,128")
    parser.add_argument("--c-grid", default="0.01,0.1,1,10")
    parser.add_argument(
        "--composition-transforms", default="none,standard,clr_standard"
    )
    parser.add_argument(
        "--unsupervised-classifiers",
        default="logistic_l2,logistic_elasticnet,shrinkage_lda",
    )
    parser.add_argument("--elasticnet-l1-ratios", default="0.1,0.5,0.9")
    parser.add_argument("--clr-pseudocount", type=float, default=1e-6)
    parser.add_argument("--temperatures", default="0.03,0.1,0.5")
    parser.add_argument("--diversity-lambdas", default="0,0.001,0.01")
    parser.add_argument("--seeds", default="20260819,20260820,20260821")
    parser.add_argument("--pca-fit-read-cap", type=int, default=50000)
    parser.add_argument("--gmm-fit-read-cap", type=int, default=100000)
    parser.add_argument("--gmm-max-iter", type=int, default=500)
    parser.add_argument("--epoch-budgets", default="50,100,200")
    parser.add_argument("--batch-size-samples", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--diversity-similarity-margin", type=float, default=0.2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--print-task-count", action="store_true")
    return parser.parse_args()


def project_heldout_folds(rows: list[dict[str, str]], expected_projects: int) -> list[dict[str, object]]:
    projects_by_environment: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        projects_by_environment[row["environment"]].add(row["benchmark_project_id"])
    if set(projects_by_environment) != set(ENV_ORDER):
        raise RuntimeError(f"Unexpected environments: {sorted(projects_by_environment)}")
    projects = {environment: sorted(values) for environment, values in projects_by_environment.items()}
    bad = {environment: values for environment, values in projects.items() if len(values) != expected_projects}
    if bad:
        raise RuntimeError(f"Expected {expected_projects} projects per environment: {bad}")
    return [
        {
            "fold": fold + 1,
            "heldout": {environment: projects[environment][fold] for environment in ENV_ORDER},
        }
        for fold in range(expected_projects)
    ]


def split_by_heldout(
    rows: list[dict[str, str]], heldout: dict[str, str]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    train = [row for row in rows if row["benchmark_project_id"] != heldout[row["environment"]]]
    test = [row for row in rows if row["benchmark_project_id"] == heldout[row["environment"]]]
    train_projects = {row["benchmark_project_id"] for row in train}
    test_projects = {row["benchmark_project_id"] for row in test}
    train_samples = {row["biosample_accession"] for row in train}
    test_samples = {row["biosample_accession"] for row in test}
    if train_projects & test_projects or train_samples & test_samples:
        raise RuntimeError("Project or sample leakage across split")
    train_source_projects = {
        row["source_bioproject_accession"] for row in train
    }
    test_source_projects = {
        row["source_bioproject_accession"] for row in test
    }
    source_overlap = sorted(train_source_projects & test_source_projects)
    if source_overlap:
        raise RuntimeError(
            f"Source BioProject leakage across split: {source_overlap}"
        )
    return train, test


def stable_seed(*parts: object) -> int:
    payload = "\0".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def outer_gmm_seed(outer_fold: int, candidate: Candidate, seed: int) -> int:
    return stable_seed(
        "outer_gmm",
        outer_fold,
        candidate.pca_dim,
        candidate.n_anchors,
        seed,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def implementation_sha256() -> dict[str, str]:
    return {
        "run_nested_cv.py": sha256_file(Path(__file__)),
        "models.py": sha256_file(Path(__file__).with_name("models.py")),
        "method_benchmark_common.py": sha256_file(
            Path(__file__).resolve().parents[1] / "shared" / "method_benchmark_common.py"
        ),
    }


def labels(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([ENV_TO_INDEX[row["environment"]] for row in rows], dtype=np.int64)


def bag(matrix: np.ndarray, row: dict[str, str]) -> np.ndarray:
    return np.asarray(matrix[int(row["row_start"]):int(row["row_stop"])], dtype=np.float32)


def balanced_read_sample(
    matrix: np.ndarray,
    rows: list[dict[str, str]],
    cap: int,
    seed: int,
) -> np.ndarray:
    per_sample = max(1, cap // len(rows))
    pieces = []
    for row in rows:
        values = bag(matrix, row)
        rng = np.random.default_rng(stable_seed(seed, row["biosample_accession"]))
        count = min(per_sample, len(values))
        pieces.append(values[rng.choice(len(values), count, replace=False)])
    output = np.concatenate(pieces)
    if len(output) > cap:
        output = output[np.random.default_rng(seed).choice(len(output), cap, replace=False)]
    return output


def fit_pca_bags(
    matrix: np.ndarray,
    train_rows: list[dict[str, str]],
    other_rows: list[dict[str, str]],
    max_dim: int,
    cap: int,
    seed: int,
) -> tuple[PCA, dict[int, np.ndarray]]:
    fit_rows = balanced_read_sample(matrix, train_rows, cap, seed)
    pca = PCA(n_components=max_dim, svd_solver="randomized", random_state=seed)
    pca.fit(fit_rows)
    transformed = {
        int(row["sample_index"]): pca.transform(bag(matrix, row)).astype(np.float32)
        for row in train_rows + other_rows
    }
    return pca, transformed


def score(y: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probability_sums = probabilities.sum(axis=1, keepdims=True)
    if not np.isfinite(probabilities).all() or np.any(probability_sums <= 0):
        raise RuntimeError("Invalid class probabilities")
    probabilities = probabilities / probability_sums
    prediction = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "macro_auroc": float(roc_auc_score(y, probabilities, multi_class="ovr", average="macro")),
        "log_loss": float(log_loss(y, probabilities, labels=np.arange(5))),
    }


def gmm_memberships(
    transformed: dict[int, np.ndarray],
    rows: list[dict[str, str]],
    pca_dim: int,
    model: GaussianMixture,
) -> np.ndarray:
    output = np.vstack(
        [model.predict_proba(transformed[int(row["sample_index"])][:, :pca_dim]).mean(axis=0) for row in rows]
    )
    if not np.allclose(output.sum(axis=1), 1.0, atol=1e-6):
        raise RuntimeError("GMM sample memberships do not sum to one")
    return output


def fit_gmm(
    transformed: dict[int, np.ndarray],
    train_rows: list[dict[str, str]],
    pca_dim: int,
    n_anchors: int,
    cap: int,
    max_iter: int,
    seed: int,
) -> GaussianMixture:
    pieces = []
    per_sample = max(1, cap // len(train_rows))
    for row in train_rows:
        values = transformed[int(row["sample_index"])][:, :pca_dim]
        rng = np.random.default_rng(stable_seed(seed, row["biosample_accession"]))
        pieces.append(values[rng.choice(len(values), min(per_sample, len(values)), replace=False)])
    fit_matrix = np.concatenate(pieces)
    model = GaussianMixture(
        n_components=n_anchors,
        covariance_type="diag",
        reg_covar=1e-6,
        max_iter=max_iter,
        n_init=1,
        random_state=seed,
    )
    model.fit(fit_matrix)
    if not model.converged_:
        raise RuntimeError(f"GMM did not converge: K={n_anchors} seed={seed}")
    return model


def composition_features(
    values: np.ndarray,
    transform_name: str,
    clr_pseudocount: float,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all() or np.any(values < 0):
        raise RuntimeError("Invalid sample-composition matrix")
    row_sums = values.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise RuntimeError("Sample compositions must have positive row sums")
    proportions = values / row_sums
    if transform_name in {"none", "standard"}:
        return proportions
    if transform_name == "clr_standard":
        logged = np.log(proportions + clr_pseudocount)
        return logged - logged.mean(axis=1, keepdims=True)
    raise RuntimeError(f"Unknown composition transform: {transform_name}")


def fit_composition_transform(
    values: np.ndarray,
    transform_name: str,
    clr_pseudocount: float,
) -> CompositionTransform:
    transformed = composition_features(values, transform_name, clr_pseudocount)
    scaler = None
    if transform_name in {"standard", "clr_standard"}:
        scaler = StandardScaler().fit(transformed)
    return CompositionTransform(transform_name, clr_pseudocount, scaler)


def fit_downstream_classifier(
    x: np.ndarray,
    y: np.ndarray,
    candidate: Candidate,
    clr_pseudocount: float,
    seed: int,
) -> tuple[CompositionTransform, object]:
    transform = fit_composition_transform(
        x, candidate.composition_transform, clr_pseudocount
    )
    features = transform.transform(x)
    if candidate.classifier_type == "logistic_l2":
        model = LogisticRegression(
            C=candidate.c_value,
            solver="lbfgs",
            l1_ratio=0.0,
            max_iter=10000,
        )
    elif candidate.classifier_type == "logistic_elasticnet":
        model = LogisticRegression(
            C=candidate.c_value,
            solver="saga",
            l1_ratio=candidate.l1_ratio,
            max_iter=10000,
            random_state=seed,
        )
    elif candidate.classifier_type == "shrinkage_lda":
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    else:
        raise RuntimeError(
            f"Unknown unsupervised classifier: {candidate.classifier_type}"
        )
    model.fit(features, y)
    if hasattr(model, "n_iter_") and np.max(model.n_iter_) >= model.max_iter:
        raise RuntimeError(
            f"Downstream classifier reached max_iter: {candidate.candidate_id}"
        )
    return transform, model


def downstream_probabilities(
    transform: CompositionTransform,
    model: object,
    values: np.ndarray,
) -> np.ndarray:
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise RuntimeError("Downstream classifier lacks probability inference")
    if not np.array_equal(np.asarray(model.classes_), np.arange(len(ENV_ORDER))):
        raise RuntimeError(f"Unexpected downstream class order: {model.classes_}")
    probabilities = np.asarray(
        model.predict_proba(transform.transform(values)), dtype=np.float64
    )
    sums = probabilities.sum(axis=1, keepdims=True)
    if not np.isfinite(probabilities).all() or np.any(sums <= 0):
        raise RuntimeError("Downstream classifier produced invalid probabilities")
    return probabilities / sums


def set_torch_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def supervised_probabilities(
    model: SupervisedAnchorNet,
    transformed: dict[int, np.ndarray],
    rows: list[dict[str, str]],
    pca_dim: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities, memberships = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            batch_rows = rows[start:start + 16]
            reads = torch.as_tensor(np.stack([
                transformed[int(row["sample_index"])][:, :pca_dim] for row in batch_rows
            ]), device=device)
            logits, membership = model(reads)
            probabilities.extend(torch.softmax(logits, dim=-1).cpu().numpy())
            memberships.extend(membership.cpu().numpy())
    return np.vstack(probabilities), np.vstack(memberships)


def membership_diagnostics(
    memberships: np.ndarray,
    near_zero_threshold: float = 1e-4,
) -> dict[str, object]:
    values = np.asarray(memberships, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise RuntimeError("Invalid sample memberships for anchor-usage diagnostics")
    clipped = np.clip(values, 1e-300, 1.0)
    sample_entropy = -(clipped * np.log(clipped)).sum(axis=1)
    mean_usage = values.mean(axis=0)
    mean_usage_clipped = np.clip(mean_usage, 1e-300, 1.0)
    usage_entropy = float(-(mean_usage_clipped * np.log(mean_usage_clipped)).sum())
    return {
        "n_samples": len(values),
        "n_anchors": values.shape[1],
        "mean_anchor_usage_json": json.dumps(mean_usage.tolist(), separators=(",", ":")),
        "usage_entropy": usage_entropy,
        "effective_anchors": float(np.exp(usage_entropy)),
        "near_zero_usage_threshold": near_zero_threshold,
        "near_zero_anchor_count": int(np.sum(mean_usage < near_zero_threshold)),
        "mean_sample_membership_entropy": float(sample_entropy.mean()),
        "sd_sample_membership_entropy": float(sample_entropy.std(ddof=1)) if len(values) > 1 else 0.0,
        "min_sample_membership_entropy": float(sample_entropy.min()),
        "max_sample_membership_entropy": float(sample_entropy.max()),
    }


def sample_membership_entropy(membership: np.ndarray) -> tuple[float, float]:
    values = np.clip(np.asarray(membership, dtype=np.float64), 1e-300, 1.0)
    entropy = float(-(values * np.log(values)).sum())
    return entropy, float(np.exp(entropy))


def train_supervised(
    transformed: dict[int, np.ndarray],
    train_rows: list[dict[str, str]],
    candidate: Candidate,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    epochs: int,
    checkpoint_epochs: set[int] | None = None,
) -> tuple[SupervisedAnchorNet, dict[int, dict[str, torch.Tensor]], list[dict[str, float]]]:
    set_torch_seed(seed)
    model = SupervisedAnchorNet(candidate.pca_dim, candidate.n_anchors, 5, candidate.temperature).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    y_train = labels(train_rows)
    checkpoints: dict[int, dict[str, torch.Tensor]] = {}
    history: list[dict[str, float]] = []
    checkpoint_epochs = checkpoint_epochs or {epochs}
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng(stable_seed(seed, "epoch", epoch)).permutation(len(train_rows))
        epoch_ce = epoch_diversity = epoch_total = 0.0
        epoch_samples = 0
        for start in range(0, len(order), args.batch_size_samples):
            batch_indices = order[start:start + args.batch_size_samples]
            optimizer.zero_grad(set_to_none=True)
            reads = torch.as_tensor(np.stack([
                transformed[int(train_rows[int(index)]["sample_index"])][:, :candidate.pca_dim]
                for index in batch_indices
            ]), device=device)
            target = torch.as_tensor(y_train[batch_indices], device=device)
            logits, _ = model(reads)
            ce_loss = F.cross_entropy(logits, target)
            diversity_loss = model.diversity_loss(args.diversity_similarity_margin)
            loss = ce_loss + candidate.diversity_lambda * diversity_loss
            loss.backward()
            optimizer.step()
            n_batch = len(batch_indices)
            epoch_ce += float(ce_loss.detach()) * n_batch
            epoch_diversity += float(diversity_loss.detach()) * n_batch
            epoch_total += float(loss.detach()) * n_batch
            epoch_samples += n_batch
        history.append({
            "epoch": epoch,
            "cross_entropy": epoch_ce / epoch_samples,
            "diversity_loss": epoch_diversity / epoch_samples,
            "total_loss": epoch_total / epoch_samples,
        })
        if epoch in checkpoint_epochs:
            checkpoints[epoch] = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
    if set(checkpoint_epochs) != set(checkpoints):
        raise RuntimeError(f"Missing supervised checkpoints: {set(checkpoint_epochs) - set(checkpoints)}")
    return model, checkpoints, history


def candidates(args: argparse.Namespace) -> list[Candidate]:
    if args.model == "unsupervised":
        panel = []
        for dim in parse_numbers(args.unsupervised_pca_dims, int):
            for k in parse_numbers(args.unsupervised_anchor_counts, int):
                for transform_name in parse_numbers(args.composition_transforms, str):
                    for classifier_type in parse_numbers(
                        args.unsupervised_classifiers, str
                    ):
                        if classifier_type == "shrinkage_lda":
                            panel.append(Candidate(
                                "unsupervised", dim, k,
                                composition_transform=transform_name,
                                classifier_type=classifier_type,
                            ))
                            continue
                        l1_ratios = (
                            parse_numbers(args.elasticnet_l1_ratios, float)
                            if classifier_type == "logistic_elasticnet"
                            else [0.0]
                        )
                        for c_value in parse_numbers(args.c_grid, float):
                            for l1_ratio in l1_ratios:
                                panel.append(Candidate(
                                    "unsupervised", dim, k,
                                    c_value=c_value,
                                    composition_transform=transform_name,
                                    classifier_type=classifier_type,
                                    l1_ratio=l1_ratio,
                                ))
        return panel
    pca_dims = parse_numbers(args.pca_dims, int)
    anchors = parse_numbers(args.anchor_counts, int)
    return [
        Candidate(
            "supervised", dim, k, temperature=tau,
            diversity_lambda=diversity, training_epochs=epochs,
        )
        for dim in pca_dims
        for k in anchors
        for tau in parse_numbers(args.temperatures, float)
        for diversity in parse_numbers(args.diversity_lambdas, float)
        for epochs in parse_numbers(args.epoch_budgets, int)
    ]


def selection_key(row: dict[str, object]) -> tuple:
    transform_rank = {"none": 0, "standard": 1, "clr_standard": 2}
    classifier_rank = {
        "logistic_l2": 0,
        "shrinkage_lda": 1,
        "logistic_elasticnet": 2,
        "": 0,
    }
    return (
        -float(row["mean_macro_f1"]),
        float(row["mean_log_loss"]),
        int(row.get("training_epochs", 0)),
        int(row["pca_dim"]),
        int(row["n_anchors"]),
        transform_rank[str(row.get("composition_transform", ""))],
        classifier_rank[str(row.get("classifier_type", ""))],
        float(row.get("c_value", 0.0)),
        float(row.get("l1_ratio", 0.0)),
        str(row["candidate_id"]),
    )


def annotate_outer_refit_epochs(
    summaries: list[dict[str, object]],
    selected_summary: dict[str, object],
    refit_epochs: int,
) -> None:
    for summary in summaries:
        summary["outer_refit_epochs"] = ""
    selected_summary["outer_refit_epochs"] = refit_epochs


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def verify_completion(directory: Path, verify_hashes: bool = True) -> dict[str, object]:
    path = directory / "COMPLETE.json"
    payload = json.loads(path.read_text())
    for name, expected_value in payload["artifacts"].items():
        artifact = directory / name
        if not artifact.is_file():
            raise RuntimeError(f"Missing completed artifact: {artifact}")
        expected = expected_value if isinstance(expected_value, str) else expected_value["sha256"]
        if verify_hashes:
            observed = sha256_file(artifact)
            if observed != expected:
                raise RuntimeError(f"Completion mismatch for {artifact}: {expected} != {observed}")
        elif isinstance(expected_value, dict):
            stat = artifact.stat()
            if stat.st_size != int(expected_value["size_bytes"]):
                raise RuntimeError(f"Completed artifact size mismatch: {artifact}")
            if stat.st_mtime_ns != int(expected_value["mtime_ns"]):
                raise RuntimeError(f"Completed artifact mtime mismatch: {artifact}")
        else:
            raise RuntimeError(
                f"Fast verification metadata is absent for {artifact}; run full prewarm verification"
            )
    return payload


def write_fast_verification_sidecar(
    directory: Path, payload: dict[str, object]
) -> Path:
    sidecar = directory / "FAST_VERIFY.json"
    fast_payload = {
        "schema_version": 1,
        "complete_sha256": sha256_file(directory / "COMPLETE.json"),
        "artifacts": {
        name: {
            "sha256": value if isinstance(value, str) else value["sha256"],
            "size_bytes": (directory / name).stat().st_size,
            "mtime_ns": (directory / name).stat().st_mtime_ns,
        }
        for name, value in payload["artifacts"].items()
        },
    }
    atomic_json(sidecar, fast_payload)
    return sidecar


def verify_fast_verification_sidecar(directory: Path) -> Path:
    sidecar = directory / "FAST_VERIFY.json"
    payload = json.loads(sidecar.read_text())
    if payload.get("complete_sha256") != sha256_file(directory / "COMPLETE.json"):
        raise RuntimeError(f"Fast verification sidecar has stale completion identity: {sidecar}")
    for name, identity in payload["artifacts"].items():
        artifact = directory / name
        stat = artifact.stat()
        if stat.st_size != int(identity["size_bytes"]):
            raise RuntimeError(f"Fast verification size mismatch: {artifact}")
        if stat.st_mtime_ns != int(identity["mtime_ns"]):
            raise RuntimeError(f"Fast verification mtime mismatch: {artifact}")
    return sidecar


def resolve_splits(
    rows: list[dict[str, str]], outer_fold: int
) -> tuple[dict[str, str], list[dict[str, str]], list[dict[str, str]], list[dict[str, object]]]:
    outer = project_heldout_folds(rows, 6)[outer_fold - 1]
    outer_train, outer_test = split_by_heldout(rows, outer["heldout"])
    if len(outer_train) != 125 or len(outer_test) != 25:
        raise RuntimeError(f"Unexpected outer split sizes: {len(outer_train)}, {len(outer_test)}")
    inner = project_heldout_folds(outer_train, 5)
    for fold in inner:
        train, evaluation = split_by_heldout(outer_train, fold["heldout"])
        if len(train) != 100 or len(evaluation) != 25:
            raise RuntimeError(f"Unexpected inner split sizes: {len(train)}, {len(evaluation)}")
    return outer["heldout"], outer_train, outer_test, inner


def cache_directory(cache_root: Path, outer_fold: int, split: str) -> Path:
    return cache_root / f"outer_fold_{outer_fold:02d}" / split


def write_pca_cache(
    directory: Path,
    matrix: np.ndarray,
    fit_rows: list[dict[str, str]],
    transform_rows: list[dict[str, str]],
    max_dim: int,
    cap: int,
    seed: int,
    identity: dict[str, object],
) -> None:
    if (directory / "COMPLETE.json").is_file():
        complete = verify_completion(directory)
        if complete["identity"] != identity:
            raise RuntimeError(f"Immutable PCA cache identity mismatch: {directory}")
        return
    directory.mkdir(parents=True, exist_ok=True)
    fit_matrix = balanced_read_sample(matrix, fit_rows, cap, seed)
    pca = PCA(n_components=max_dim, svd_solver="randomized", random_state=seed)
    pca.fit(fit_matrix)
    reads_per_sample = int(transform_rows and (int(transform_rows[0]["row_stop"]) - int(transform_rows[0]["row_start"])))
    transformed_path = directory / "transformed.npy"
    temporary_path = directory / "transformed.npy.tmp"
    output = np.lib.format.open_memmap(
        temporary_path, mode="w+", dtype=np.float32,
        shape=(len(transform_rows), reads_per_sample, max_dim),
    )
    cache_rows = []
    for cache_index, row in enumerate(transform_rows):
        output[cache_index] = pca.transform(bag(matrix, row)).astype(np.float32)
        cache_rows.append({**row, "cache_index": cache_index})
    output.flush()
    del output
    temporary_path.replace(transformed_path)
    write_tsv(directory / "samples.tsv", cache_rows, list(cache_rows[0]))
    np.savez(
        directory / "pca.npz",
        mean=pca.mean_, components=pca.components_, explained_variance=pca.explained_variance_,
        explained_variance_ratio=pca.explained_variance_ratio_, singular_values=pca.singular_values_,
    )
    artifacts = {
        name: {
            "sha256": sha256_file(directory / name),
            "size_bytes": (directory / name).stat().st_size,
            "mtime_ns": (directory / name).stat().st_mtime_ns,
        }
        for name in ("transformed.npy", "samples.tsv", "pca.npz")
    }
    atomic_json(directory / "COMPLETE.json", {
        "schema_version": 1,
        "identity": identity,
        "fit_sample_ids": [row["biosample_accession"] for row in fit_rows],
        "artifacts": artifacts,
    })


def load_pca_cache(directory: Path) -> tuple[dict[int, np.ndarray], list[dict[str, str]]]:
    verify_completion(directory, verify_hashes=False)
    matrix = np.load(directory / "transformed.npy", mmap_mode="r")
    rows = read_tsv(directory / "samples.tsv")
    if matrix.shape[0] != len(rows):
        raise RuntimeError(f"PCA cache row mismatch: {directory}")
    return {int(row["sample_index"]): matrix[int(row["cache_index"])] for row in rows}, rows


def prewarm(args: argparse.Namespace, raw_matrix: np.ndarray, rows: list[dict[str, str]], cache_root: Path) -> None:
    heldout, outer_train, outer_test, inner_folds = resolve_splits(rows, args.outer_fold)
    max_dim = max(
        parse_numbers(args.pca_dims, int)
        + parse_numbers(args.unsupervised_pca_dims, int)
    )
    for inner in inner_folds:
        train_rows, eval_rows = split_by_heldout(outer_train, inner["heldout"])
        write_pca_cache(
            cache_directory(cache_root, args.outer_fold, f"inner_{int(inner['fold']):02d}"),
            raw_matrix, train_rows, train_rows + eval_rows, max_dim, args.pca_fit_read_cap,
            stable_seed("anchor_pca", args.outer_fold, inner["fold"]),
            {"outer_fold": args.outer_fold, "split": f"inner_{int(inner['fold']):02d}",
             "heldout": inner["heldout"], "max_dim": max_dim, "cap": args.pca_fit_read_cap,
             "packed_complete_sha256": sha256_file(Path(args.packed_dir) / "COMPLETE.json"),
             "packed_fast_verify_sha256": sha256_file(Path(args.packed_dir) / "FAST_VERIFY.json"),
             "implementation_sha256": sha256_file(Path(__file__)),
             "numpy_version": np.__version__,
             "sklearn_version": sklearn.__version__},
        )
    write_pca_cache(
        cache_directory(cache_root, args.outer_fold, "outer_refit"), raw_matrix,
        outer_train, outer_train + outer_test, max_dim, args.pca_fit_read_cap,
        stable_seed("anchor_outer_pca", args.outer_fold),
        {"outer_fold": args.outer_fold, "split": "outer_refit", "heldout": heldout,
         "max_dim": max_dim, "cap": args.pca_fit_read_cap,
         "packed_complete_sha256": sha256_file(Path(args.packed_dir) / "COMPLETE.json"),
         "packed_fast_verify_sha256": sha256_file(Path(args.packed_dir) / "FAST_VERIFY.json"),
         "implementation_sha256": sha256_file(Path(__file__)),
         "numpy_version": np.__version__,
         "sklearn_version": sklearn.__version__},
    )


def unit_panel(args: argparse.Namespace) -> list[tuple]:
    panel = candidates(args)
    if args.model == "unsupervised":
        return sorted({(candidate.pca_dim, candidate.n_anchors) for candidate in panel})
    return sorted({
        (candidate.pca_dim, candidate.n_anchors, candidate.temperature, candidate.diversity_lambda)
        for candidate in panel
    })


def inner_unit_identity(
    args: argparse.Namespace,
    cache_root: Path,
    inner_fold: dict[str, object],
    task_index: int,
    unit: tuple,
    seeds: list[int],
) -> dict[str, object]:
    return {
        "model": args.model,
        "outer_fold": args.outer_fold,
        "inner_fold": inner_fold["fold"],
        "task_index": task_index,
        "unit": list(unit),
        "seeds": seeds,
        "c_grid": parse_numbers(args.c_grid, float),
        "composition_transforms": parse_numbers(
            args.composition_transforms, str
        ),
        "unsupervised_classifiers": parse_numbers(
            args.unsupervised_classifiers, str
        ),
        "elasticnet_l1_ratios": parse_numbers(
            args.elasticnet_l1_ratios, float
        ),
        "clr_pseudocount": args.clr_pseudocount,
        "epoch_budgets": parse_numbers(args.epoch_budgets, int),
        "batch_size_samples": args.batch_size_samples,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "diversity_similarity_margin": args.diversity_similarity_margin,
        "gmm_fit_read_cap": args.gmm_fit_read_cap,
        "gmm_max_iter": args.gmm_max_iter,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "implementation_sha256": implementation_sha256(),
        "pca_cache_complete_sha256": sha256_file(
            cache_directory(
                cache_root, args.outer_fold, f"inner_{int(inner_fold['fold']):02d}"
            ) / "COMPLETE.json"
        ),
    }


def inner_prediction_rows(
    outer_fold: int,
    inner_fold: int,
    seed: int,
    candidate_id: str,
    eval_rows: list[dict[str, str]],
    probabilities: np.ndarray,
) -> list[dict[str, object]]:
    return [
        {
            "outer_fold": outer_fold,
            "inner_fold": inner_fold,
            "seed": seed,
            "candidate_id": candidate_id,
            "sample_id": row["biosample_accession"],
            "project": row["benchmark_project_id"],
            "true_label": int(truth),
            **{
                f"prob_{environment}": values[index]
                for index, environment in enumerate(ENV_ORDER)
            },
        }
        for row, truth, values in zip(eval_rows, labels(eval_rows), probabilities, strict=True)
    ]


def run_inner_unit(
    args: argparse.Namespace,
    rows: list[dict[str, str]],
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    if args.task_index is None:
        raise RuntimeError("--task-index is required for phase=inner")
    _, outer_train, _, inner_folds = resolve_splits(rows, args.outer_fold)
    units = unit_panel(args)
    total_tasks = len(inner_folds) * len(units)
    if not 1 <= args.task_index <= total_tasks:
        raise RuntimeError(f"task-index must be in 1..{total_tasks}")
    inner_index, unit_index = divmod(args.task_index - 1, len(units))
    inner = inner_folds[inner_index]
    train_rows, eval_rows = split_by_heldout(outer_train, inner["heldout"])
    transformed, cache_rows = load_pca_cache(
        cache_directory(cache_root, args.outer_fold, f"inner_{int(inner['fold']):02d}")
    )
    if {row["biosample_accession"] for row in cache_rows} != {
        row["biosample_accession"] for row in outer_train
    }:
        raise RuntimeError("Inner PCA cache sample panel mismatch")
    seeds = parse_numbers(args.seeds, int)
    output_rows = []
    prediction_rows = []
    anchor_usage_rows = []
    unit = units[unit_index]
    unit_dir = out_dir / "inner_units"
    unit_dir.mkdir(parents=True, exist_ok=True)
    result_path = unit_dir / f"task_{args.task_index:04d}.tsv"
    complete_path = unit_dir / f"task_{args.task_index:04d}.COMPLETE.json"
    identity = inner_unit_identity(
        args, cache_root, inner, args.task_index, unit, seeds
    )
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text())
        artifacts = complete.get("artifacts", {})
        if complete.get("identity") != identity or any(
            sha256_file(unit_dir / name) != expected
            for name, expected in artifacts.items()
        ):
            raise RuntimeError(f"Immutable inner-unit mismatch: {complete_path}")
        print(f"[SKIP] verified {complete_path}")
        return
    if args.model == "unsupervised":
        dim, n_anchors = unit
        candidate_group = [
            candidate for candidate in candidates(args)
            if candidate.pca_dim == dim and candidate.n_anchors == n_anchors
        ]
        for seed in seeds:
            model = fit_gmm(
                transformed, train_rows, dim, n_anchors, args.gmm_fit_read_cap,
                args.gmm_max_iter,
                stable_seed("anchor_gmm", args.outer_fold, inner["fold"], dim, n_anchors, seed),
            )
            train_x = gmm_memberships(transformed, train_rows, dim, model)
            eval_x = gmm_memberships(transformed, eval_rows, dim, model)
            classifier_seed = stable_seed(
                "anchor_downstream_classifier",
                args.outer_fold,
                inner["fold"],
                dim,
                n_anchors,
                seed,
            )
            for candidate in candidate_group:
                transform, classifier = fit_downstream_classifier(
                    train_x,
                    labels(train_rows),
                    candidate,
                    args.clr_pseudocount,
                    classifier_seed,
                )
                probability = downstream_probabilities(
                    transform, classifier, eval_x
                )
                output_rows.append({
                    "outer_fold": args.outer_fold, "inner_fold": inner["fold"], "seed": seed,
                    "candidate_id": candidate.candidate_id, **candidate.__dict__,
                    **score(labels(eval_rows), probability), "best_epoch": 0,
                    "gmm_converged": int(model.converged_), "gmm_n_iter": int(model.n_iter_),
                })
                prediction_rows.extend(inner_prediction_rows(
                    args.outer_fold, int(inner["fold"]), seed,
                    candidate.candidate_id, eval_rows, probability,
                ))
    else:
        dim, n_anchors, temperature, diversity_lambda = unit
        candidate_group = [
            candidate for candidate in candidates(args)
            if (
                candidate.pca_dim, candidate.n_anchors,
                candidate.temperature, candidate.diversity_lambda,
            ) == unit
        ]
        checkpoint_epochs = {candidate.training_epochs for candidate in candidate_group}
        history_rows = []
        for seed in seeds:
            training_seed = stable_seed(
                "anchor_supervised", args.outer_fold, inner["fold"],
                dim, n_anchors, temperature, diversity_lambda, seed,
            )
            training_candidate = Candidate(
                "supervised", dim, n_anchors, temperature=temperature,
                diversity_lambda=diversity_lambda,
            )
            model, checkpoints, history = train_supervised(
                transformed, train_rows, training_candidate, training_seed,
                args, device, max(checkpoint_epochs), checkpoint_epochs,
            )
            history_rows.extend({
                "outer_fold": args.outer_fold,
                "inner_fold": inner["fold"],
                "seed": seed,
                "architecture_id": training_candidate.candidate_id,
                **row,
            } for row in history)
            for candidate in candidate_group:
                model.load_state_dict(checkpoints[candidate.training_epochs])
                probability, eval_memberships = supervised_probabilities(
                    model, transformed, eval_rows, candidate.pca_dim, device
                )
                output_rows.append({
                    "outer_fold": args.outer_fold, "inner_fold": inner["fold"], "seed": seed,
                    "candidate_id": candidate.candidate_id, **candidate.__dict__,
                    **score(labels(eval_rows), probability),
                    "best_epoch": candidate.training_epochs,
                    "gmm_converged": "", "gmm_n_iter": "",
                })
                prediction_rows.extend(inner_prediction_rows(
                    args.outer_fold, int(inner["fold"]), seed,
                    candidate.candidate_id, eval_rows, probability,
                ))
                anchor_usage_rows.append({
                    "outer_fold": args.outer_fold,
                    "inner_fold": inner["fold"],
                    "seed": seed,
                    "candidate_id": candidate.candidate_id,
                    "split": "inner_validation",
                    **membership_diagnostics(eval_memberships),
                })
    write_tsv(result_path, output_rows, list(output_rows[0]))
    prediction_path = unit_dir / f"task_{args.task_index:04d}.predictions.tsv"
    write_tsv(prediction_path, prediction_rows, list(prediction_rows[0]))
    extra_artifacts = {}
    if args.model == "supervised":
        history_path = unit_dir / f"task_{args.task_index:04d}.training_history.tsv"
        write_tsv(history_path, history_rows, list(history_rows[0]))
        extra_artifacts[history_path.name] = sha256_file(history_path)
        usage_path = unit_dir / f"task_{args.task_index:04d}.anchor_usage.tsv"
        write_tsv(usage_path, anchor_usage_rows, list(anchor_usage_rows[0]))
        extra_artifacts[usage_path.name] = sha256_file(usage_path)
    atomic_json(complete_path, {
        "schema_version": 2,
        "identity": identity,
        "artifacts": {
            result_path.name: sha256_file(result_path),
            prediction_path.name: sha256_file(prediction_path),
            **extra_artifacts,
        },
    })


def collect_inner_rows(
    args: argparse.Namespace,
    cache_root: Path,
    out_dir: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    _, _, _, inner_folds = resolve_splits(
        read_tsv(Path(args.packed_dir) / "samples.tsv"), args.outer_fold
    )
    units = unit_panel(args)
    task_count = 5 * len(units)
    seeds = parse_numbers(args.seeds, int)
    rows, predictions, anchor_usage = [], [], []
    for task_index in range(1, task_count + 1):
        inner_index, unit_index = divmod(task_index - 1, len(units))
        result_path = out_dir / "inner_units" / f"task_{task_index:04d}.tsv"
        prediction_path = out_dir / "inner_units" / f"task_{task_index:04d}.predictions.tsv"
        complete_path = out_dir / "inner_units" / f"task_{task_index:04d}.COMPLETE.json"
        complete = json.loads(complete_path.read_text())
        expected_identity = inner_unit_identity(
            args, cache_root, inner_folds[inner_index], task_index,
            units[unit_index], seeds,
        )
        if complete.get("identity") != expected_identity:
            raise RuntimeError(f"Inner-unit identity mismatch: {complete_path}")
        expected_artifacts = complete.get("artifacts", {})
        for name, expected in expected_artifacts.items():
            artifact = out_dir / "inner_units" / name
            if sha256_file(artifact) != expected:
                raise RuntimeError(f"Inner-unit completion mismatch: {artifact}")
        rows.extend(read_tsv(result_path))
        predictions.extend(read_tsv(prediction_path))
        if args.model == "supervised":
            anchor_usage.extend(read_tsv(
                out_dir / "inner_units" / f"task_{task_index:04d}.anchor_usage.tsv"
            ))
    return rows, predictions, anchor_usage


def inner_ensemble_summaries(
    panel: list[Candidate],
    seeds: list[int],
    prediction_rows: list[dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    fold_rows, candidate_rows = [], []
    predictions_by_candidate_fold: dict[
        tuple[str, int], list[dict[str, str]]
    ] = defaultdict(list)
    candidate_ids = {candidate.candidate_id for candidate in panel}
    for row in prediction_rows:
        candidate_id = row["candidate_id"]
        inner_fold = int(row["inner_fold"])
        if candidate_id not in candidate_ids or inner_fold not in range(1, 6):
            raise RuntimeError(
                f"Unexpected inner prediction identity: {candidate_id}, fold {inner_fold}"
            )
        predictions_by_candidate_fold[(candidate_id, inner_fold)].append(row)
    for candidate in panel:
        candidate_folds = []
        for inner_fold in range(1, 6):
            selected = predictions_by_candidate_fold[
                (candidate.candidate_id, inner_fold)
            ]
            by_seed: dict[int, dict[str, dict[str, str]]] = defaultdict(dict)
            for row in selected:
                sample_id = row["sample_id"]
                seed = int(row["seed"])
                if sample_id in by_seed[seed]:
                    raise RuntimeError(
                        f"Duplicate inner prediction: {candidate.candidate_id}, "
                        f"fold {inner_fold}, seed {seed}, sample {sample_id}"
                    )
                by_seed[seed][sample_id] = row
            if set(by_seed) != set(seeds):
                raise RuntimeError(
                    f"Incomplete inner ensemble seeds for {candidate.candidate_id} fold {inner_fold}"
                )
            sample_ids = sorted(by_seed[seeds[0]])
            if len(sample_ids) != 25 or any(sorted(by_seed[seed]) != sample_ids for seed in seeds):
                raise RuntimeError(
                    f"Inner ensemble sample mismatch for {candidate.candidate_id} fold {inner_fold}"
                )
            probabilities = np.asarray([
                [
                    np.mean([
                        float(by_seed[seed][sample_id][f"prob_{environment}"])
                        for seed in seeds
                    ])
                    for environment in ENV_ORDER
                ]
                for sample_id in sample_ids
            ])
            truth = np.asarray([
                int(by_seed[seeds[0]][sample_id]["true_label"])
                for sample_id in sample_ids
            ])
            for seed in seeds[1:]:
                if any(
                    int(by_seed[seed][sample_id]["true_label"]) != int(expected)
                    for sample_id, expected in zip(sample_ids, truth, strict=True)
                ):
                    raise RuntimeError(
                        f"Inner ensemble label mismatch for {candidate.candidate_id} fold {inner_fold}"
                    )
            fold_metric = {
                "candidate_id": candidate.candidate_id,
                "inner_fold": inner_fold,
                "n_seeds": len(seeds),
                **score(truth, probabilities),
            }
            fold_rows.append(fold_metric)
            candidate_folds.append(fold_metric)
        candidate_rows.append({
            "candidate_id": candidate.candidate_id,
            **candidate.__dict__,
            "mean_macro_f1": float(np.mean([row["macro_f1"] for row in candidate_folds])),
            "sd_macro_f1": float(np.std([row["macro_f1"] for row in candidate_folds], ddof=1)),
            "mean_log_loss": float(np.mean([row["log_loss"] for row in candidate_folds])),
            "mean_macro_auroc": float(np.mean([row["macro_auroc"] for row in candidate_folds])),
        })
    return fold_rows, candidate_rows


def refit(
    args: argparse.Namespace,
    rows: list[dict[str, str]],
    cache_root: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    heldout, outer_train, outer_test, _ = resolve_splits(rows, args.outer_fold)
    panel, seeds = candidates(args), parse_numbers(args.seeds, int)
    inner_rows, inner_prediction_rows, inner_anchor_usage_rows = collect_inner_rows(
        args, cache_root, out_dir
    )
    ensemble_fold_rows, summaries = inner_ensemble_summaries(
        panel, seeds, inner_prediction_rows
    )
    for candidate, summary in zip(panel, summaries, strict=True):
        selected = [row for row in inner_rows if row["candidate_id"] == candidate.candidate_id]
        if len(selected) != 5 * len(seeds):
            raise RuntimeError(f"Incomplete candidate: {candidate.candidate_id}: {len(selected)} rows")
        summary.update({
            "individual_seed_mean_macro_f1": float(np.mean([
                float(row["macro_f1"]) for row in selected
            ])),
            "individual_seed_sd_macro_f1": float(np.std([
                float(row["macro_f1"]) for row in selected
            ], ddof=1)),
            "individual_seed_mean_log_loss": float(np.mean([
                float(row["log_loss"]) for row in selected
            ])),
            "mean_best_epoch": float(np.mean([float(row["best_epoch"]) for row in selected])),
        })
    selected_summary = sorted(summaries, key=selection_key)[0]
    selected_candidate = next(c for c in panel if c.candidate_id == selected_summary["candidate_id"])
    for summary in summaries:
        summary["epoch_budget_at_upper_boundary"] = ""
        summary["pca_dim_at_upper_boundary"] = ""
        summary["anchor_count_at_upper_boundary"] = ""
        summary["c_value_at_lower_boundary"] = ""
        summary["temperature_at_lower_boundary"] = ""
    selected_summary["epoch_budget_at_upper_boundary"] = int(
        args.model == "supervised"
        and selected_candidate.training_epochs == max(parse_numbers(args.epoch_budgets, int))
    )
    selected_pca_grid = parse_numbers(
        args.unsupervised_pca_dims if args.model == "unsupervised" else args.pca_dims,
        int,
    )
    selected_anchor_grid = parse_numbers(
        args.unsupervised_anchor_counts
        if args.model == "unsupervised"
        else args.anchor_counts,
        int,
    )
    selected_summary["pca_dim_at_upper_boundary"] = int(
        selected_candidate.pca_dim == max(selected_pca_grid)
    )
    selected_summary["anchor_count_at_upper_boundary"] = int(
        selected_candidate.n_anchors == max(selected_anchor_grid)
    )
    selected_summary["c_value_at_lower_boundary"] = int(
        args.model == "unsupervised"
        and selected_candidate.classifier_type != "shrinkage_lda"
        and selected_candidate.c_value == min(parse_numbers(args.c_grid, float))
    )
    selected_summary["temperature_at_lower_boundary"] = int(
        args.model == "supervised"
        and selected_candidate.temperature == min(parse_numbers(args.temperatures, float))
    )
    refit_epochs = selected_candidate.training_epochs if args.model == "supervised" else 0
    annotate_outer_refit_epochs(
        summaries,
        selected_summary,
        0 if args.model == "unsupervised" else refit_epochs,
    )
    transformed, cache_rows = load_pca_cache(cache_directory(cache_root, args.outer_fold, "outer_refit"))
    if {row["biosample_accession"] for row in cache_rows} != {row["biosample_accession"] for row in rows}:
        raise RuntimeError("Outer PCA cache sample panel mismatch")
    replicate_probabilities, membership_rows, replicate_metric_rows, seed_prediction_rows = [], [], [], []
    model_artifacts = []
    outer_training_history_rows = []
    outer_anchor_usage_rows = []
    outer_train_ids = {row["biosample_accession"] for row in outer_train}
    for seed in seeds:
        if args.model == "unsupervised":
            allocation_model = fit_gmm(
                transformed, outer_train, selected_candidate.pca_dim, selected_candidate.n_anchors,
                args.gmm_fit_read_cap, args.gmm_max_iter,
                outer_gmm_seed(args.outer_fold, selected_candidate, seed),
            )
            train_x = gmm_memberships(transformed, outer_train, selected_candidate.pca_dim, allocation_model)
            test_x = gmm_memberships(transformed, outer_test, selected_candidate.pca_dim, allocation_model)
            transform, classifier = fit_downstream_classifier(
                train_x,
                labels(outer_train),
                selected_candidate,
                args.clr_pseudocount,
                stable_seed(
                    "outer_anchor_downstream_classifier",
                    args.outer_fold,
                    selected_candidate.pca_dim,
                    selected_candidate.n_anchors,
                    seed,
                ),
            )
            probability = downstream_probabilities(
                transform, classifier, test_x
            )
            memberships = np.vstack([train_x, test_x])
            all_membership_rows = outer_train + outer_test
            artifact = out_dir / f"gmm_seed{seed}.npz"
            scaler_mean = (
                np.asarray([], dtype=np.float64)
                if transform.scaler is None
                else transform.scaler.mean_
            )
            scaler_scale = (
                np.asarray([], dtype=np.float64)
                if transform.scaler is None
                else transform.scaler.scale_
            )
            np.savez(
                artifact, weights=allocation_model.weights_, means=allocation_model.means_,
                covariances=allocation_model.covariances_, precisions_cholesky=allocation_model.precisions_cholesky_,
                composition_transform=np.asarray(transform.name),
                clr_pseudocount=np.asarray(transform.clr_pseudocount),
                scaler_mean=scaler_mean, scaler_scale=scaler_scale,
                classifier_type=np.asarray(selected_candidate.classifier_type),
                classifier_c=np.asarray(selected_candidate.c_value),
                classifier_l1_ratio=np.asarray(selected_candidate.l1_ratio),
                classifier_coef=classifier.coef_,
                classifier_intercept=classifier.intercept_, classes=classifier.classes_,
            )
        else:
            allocation_model, _, history = train_supervised(
                transformed, outer_train, selected_candidate,
                stable_seed(
                    "outer_supervised", args.outer_fold,
                    selected_candidate.pca_dim, selected_candidate.n_anchors,
                    selected_candidate.temperature, selected_candidate.diversity_lambda, seed,
                ),
                args, device, refit_epochs, {refit_epochs},
            )
            outer_training_history_rows.extend({
                "outer_fold": args.outer_fold,
                "seed": seed,
                "candidate_id": selected_candidate.candidate_id,
                **row,
            } for row in history)
            probability, _ = supervised_probabilities(
                allocation_model, transformed, outer_test, selected_candidate.pca_dim, device
            )
            _, train_membership = supervised_probabilities(
                allocation_model, transformed, outer_train, selected_candidate.pca_dim, device
            )
            _, test_membership = supervised_probabilities(
                allocation_model, transformed, outer_test, selected_candidate.pca_dim, device
            )
            memberships = np.vstack([train_membership, test_membership])
            all_membership_rows = outer_train + outer_test
            anchor_path = out_dir / f"anchors_seed{seed}.npy"
            normalized_anchors = F.normalize(allocation_model.anchors, dim=-1).detach().cpu().numpy()
            np.save(anchor_path, normalized_anchors)
            artifact = out_dir / f"supervised_model_seed{seed}.npz"
            np.savez(
                artifact,
                anchors=normalized_anchors,
                classifier_weight=allocation_model.classifier.weight.detach().cpu().numpy(),
                classifier_bias=allocation_model.classifier.bias.detach().cpu().numpy(),
            )
            model_artifacts.append(anchor_path)
        model_artifacts.append(artifact)
        if args.model == "supervised":
            n_train = len(outer_train)
            outer_anchor_usage_rows.extend([
                {
                    "outer_fold": args.outer_fold,
                    "seed": seed,
                    "candidate_id": selected_candidate.candidate_id,
                    "split": "outer_train",
                    **membership_diagnostics(memberships[:n_train]),
                },
                {
                    "outer_fold": args.outer_fold,
                    "seed": seed,
                    "candidate_id": selected_candidate.candidate_id,
                    "split": "outer_test",
                    **membership_diagnostics(memberships[n_train:]),
                },
            ])
        replicate_probabilities.append(probability)
        replicate_metric_rows.append({"seed": seed, "result_type": "individual_seed", **score(labels(outer_test), probability)})
        for row, truth, values in zip(outer_test, labels(outer_test), probability, strict=True):
            seed_prediction_rows.append({
                "seed": seed, "sample_id": row["biosample_accession"],
                "true_label": ENV_ORDER[int(truth)],
                "predicted_label": ENV_ORDER[int(np.argmax(values))],
                "project": row["benchmark_project_id"],
                "benchmark_project_id": row["benchmark_project_id"],
                "source_bioproject_accession": row["source_bioproject_accession"],
                **{f"prob_{environment}": values[index] for index, environment in enumerate(ENV_ORDER)},
            })
        for row, values in zip(all_membership_rows, memberships, strict=True):
            membership_entropy, effective_membership_anchors = sample_membership_entropy(values)
            membership_rows.append({
                "seed": seed,
                "split": "outer_train" if row["biosample_accession"] in outer_train_ids else "outer_test",
                "sample_id": row["biosample_accession"], "environment": row["environment"],
                "project": row["benchmark_project_id"],
                "benchmark_project_id": row["benchmark_project_id"],
                "source_bioproject_accession": row["source_bioproject_accession"],
                "membership_entropy": membership_entropy,
                "effective_membership_anchors": effective_membership_anchors,
                **{f"theta_{index + 1}": value for index, value in enumerate(values)},
            })
    ensemble = np.mean(replicate_probabilities, axis=0)
    replicate_metric_rows.append({"seed": "ensemble", "result_type": "probability_mean_ensemble", **score(labels(outer_test), ensemble)})
    prediction_rows = []
    for row, truth, probability in zip(outer_test, labels(outer_test), ensemble, strict=True):
        prediction_rows.append({
            "sample_id": row["biosample_accession"], "true_label": ENV_ORDER[int(truth)],
            "predicted_label": ENV_ORDER[int(np.argmax(probability))], "project": row["benchmark_project_id"],
            "benchmark_project_id": row["benchmark_project_id"],
            "source_bioproject_accession": row["source_bioproject_accession"],
            **{f"prob_{environment}": probability[index] for index, environment in enumerate(ENV_ORDER)},
        })
    write_tsv(out_dir / "inner_cv_results.tsv", inner_rows, list(inner_rows[0]))
    write_tsv(
        out_dir / "inner_cv_seed_predictions.tsv",
        inner_prediction_rows,
        list(inner_prediction_rows[0]),
    )
    write_tsv(
        out_dir / "inner_cv_ensemble_results.tsv",
        ensemble_fold_rows,
        list(ensemble_fold_rows[0]),
    )
    write_tsv(out_dir / "candidate_summary.tsv", summaries, list(summaries[0]))
    atomic_json(out_dir / "selected_hyperparameters.json", selected_summary)
    write_tsv(out_dir / "outer_predictions.tsv", prediction_rows, list(prediction_rows[0]))
    write_tsv(out_dir / "outer_seed_metrics.tsv", replicate_metric_rows, list(replicate_metric_rows[0]))
    write_tsv(out_dir / "outer_seed_predictions.tsv", seed_prediction_rows, list(seed_prediction_rows[0]))
    write_tsv(out_dir / "sample_memberships.tsv", membership_rows, list(membership_rows[0]))
    if args.model == "supervised":
        write_tsv(
            out_dir / "inner_anchor_usage.tsv",
            inner_anchor_usage_rows,
            list(inner_anchor_usage_rows[0]),
        )
        write_tsv(
            out_dir / "outer_anchor_usage.tsv",
            outer_anchor_usage_rows,
            list(outer_anchor_usage_rows[0]),
        )
        write_tsv(
            out_dir / "outer_training_history.tsv",
            outer_training_history_rows,
            list(outer_training_history_rows[0]),
        )
    outer_metrics = {"individual_seeds": replicate_metric_rows[:-1], "ensemble": replicate_metric_rows[-1]}
    atomic_json(out_dir / "outer_metrics.json", outer_metrics)
    manifest = {
        "schema_version": 1, "model": args.model, "outer_fold": args.outer_fold,
        "outer_heldout_projects": heldout, "args": vars(args),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__},
        "implementation_sha256": implementation_sha256(),
        "packed_complete_sha256": sha256_file(Path(args.packed_dir) / "COMPLETE.json"),
        "packed_fast_verify_sha256": sha256_file(Path(args.packed_dir) / "FAST_VERIFY.json"),
        "pca_cache_complete_sha256": sha256_file(
            cache_directory(cache_root, args.outer_fold, "outer_refit") / "COMPLETE.json"
        ),
    }
    atomic_json(out_dir / "run_manifest.json", manifest)
    artifacts = {name: sha256_file(out_dir / name) for name in (
        "inner_cv_results.tsv", "inner_cv_seed_predictions.tsv",
        "inner_cv_ensemble_results.tsv", "candidate_summary.tsv", "selected_hyperparameters.json",
        "outer_predictions.tsv", "outer_seed_metrics.tsv", "outer_seed_predictions.tsv",
        "sample_memberships.tsv", "outer_metrics.json", "run_manifest.json",
    )}
    if args.model == "supervised":
        artifacts["inner_anchor_usage.tsv"] = sha256_file(
            out_dir / "inner_anchor_usage.tsv"
        )
        artifacts["outer_anchor_usage.tsv"] = sha256_file(
            out_dir / "outer_anchor_usage.tsv"
        )
        artifacts["outer_training_history.tsv"] = sha256_file(
            out_dir / "outer_training_history.tsv"
        )
    artifacts.update({artifact.name: sha256_file(artifact) for artifact in model_artifacts})
    atomic_json(out_dir / "COMPLETE.json", {
        "schema_version": 2,
        "implementation_sha256": implementation_sha256(),
        "artifacts": artifacts,
    })
    print(json.dumps(outer_metrics, indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()
    if args.outer_fold not in range(1, 7):
        raise RuntimeError("outer-fold must be in 1..6")
    if args.print_task_count:
        print(5 * len(unit_panel(args)))
        return
    packed_dir, out_dir = Path(args.packed_dir), Path(args.out_dir)
    cache_root = Path(args.pca_cache_dir) if args.pca_cache_dir else out_dir.parent / "pca_cache"
    if args.phase != "prewarm":
        out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "prewarm":
        if (packed_dir / "FAST_VERIFY.json").is_file():
            packed_complete = json.loads((packed_dir / "COMPLETE.json").read_text())
            packed_fast_verify = verify_fast_verification_sidecar(packed_dir)
        else:
            packed_complete = verify_completion(packed_dir, verify_hashes=True)
            packed_fast_verify = write_fast_verification_sidecar(packed_dir, packed_complete)
    else:
        packed_complete = json.loads((packed_dir / "COMPLETE.json").read_text())
        packed_fast_verify = verify_fast_verification_sidecar(packed_dir)
    matrix = np.load(packed_dir / "embeddings.npy", mmap_mode="r")
    rows = read_tsv(packed_dir / "samples.tsv")
    if matrix.shape != (150 * 2000, 4096) or matrix.dtype != np.float32 or len(rows) != 150:
        raise RuntimeError(f"Unexpected packed asset dimensions: {matrix.shape}, {len(rows)} samples")
    if packed_complete.get("reads_per_sample") != 2000 or packed_complete.get("normalization") != "per_read_l2":
        raise RuntimeError("Anchor allocation requires fixed 2,000-read, per-read-L2-normalized bags")
    if len(parse_numbers(args.seeds, int)) != 3:
        raise RuntimeError("The formal nested protocol requires exactly three seeds")
    if any(value <= 0 for value in (
        parse_numbers(args.pca_dims, int)
        + parse_numbers(args.anchor_counts, int)
        + parse_numbers(args.unsupervised_pca_dims, int)
        + parse_numbers(args.unsupervised_anchor_counts, int)
    )):
        raise RuntimeError("PCA dimensions and anchor counts must be positive")
    if any(value <= 0 for value in parse_numbers(args.c_grid, float) + parse_numbers(args.temperatures, float)):
        raise RuntimeError("Logistic C and anchor temperatures must be positive")
    if any(value < 0 for value in parse_numbers(args.diversity_lambdas, float)):
        raise RuntimeError("Diversity penalties must be nonnegative")
    if args.clr_pseudocount <= 0:
        raise RuntimeError("CLR pseudocount must be positive")
    transforms = parse_numbers(args.composition_transforms, str)
    if set(transforms) != {"none", "standard", "clr_standard"}:
        raise RuntimeError(
            "Formal composition transforms must be none,standard,clr_standard"
        )
    classifier_types = parse_numbers(args.unsupervised_classifiers, str)
    if set(classifier_types) != {
        "logistic_l2", "logistic_elasticnet", "shrinkage_lda"
    }:
        raise RuntimeError(
            "Formal unsupervised classifiers must be logistic_l2,"
            "logistic_elasticnet,shrinkage_lda"
        )
    l1_ratios = parse_numbers(args.elasticnet_l1_ratios, float)
    if not l1_ratios or any(not 0 < value < 1 for value in l1_ratios):
        raise RuntimeError("Elastic-net l1 ratios must lie strictly between zero and one")
    panel = candidates(args)
    if len({candidate.candidate_id for candidate in panel}) != len(panel):
        raise RuntimeError("Candidate IDs are not unique")
    epoch_budgets = parse_numbers(args.epoch_budgets, int)
    if not epoch_budgets or epoch_budgets != sorted(set(epoch_budgets)) or any(
        value <= 0 for value in epoch_budgets
    ):
        raise RuntimeError("Epoch budgets must be unique, positive, and increasing")
    if args.phase == "refit" and (out_dir / "COMPLETE.json").is_file():
        complete = verify_completion(out_dir)
        pca_complete_path = (
            cache_directory(cache_root, args.outer_fold, "outer_refit") / "COMPLETE.json"
        )
        verify_completion(pca_complete_path.parent, verify_hashes=False)
        manifest = json.loads((out_dir / "run_manifest.json").read_text())
        expected_manifest_identity = {
            "model": args.model,
            "outer_fold": args.outer_fold,
            "args": vars(args),
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "sklearn": sklearn.__version__,
                "torch": torch.__version__,
            },
            "implementation_sha256": implementation_sha256(),
            "packed_complete_sha256": sha256_file(packed_dir / "COMPLETE.json"),
            "packed_fast_verify_sha256": sha256_file(packed_fast_verify),
            "pca_cache_complete_sha256": sha256_file(pca_complete_path),
        }
        observed_manifest_identity = {
            key: manifest.get(key) for key in expected_manifest_identity
        }
        if observed_manifest_identity != expected_manifest_identity:
            raise RuntimeError(f"Completed refit identity mismatch: {out_dir}")
        if complete.get("implementation_sha256") != implementation_sha256():
            raise RuntimeError(f"Completed refit implementation mismatch: {out_dir}")
        collect_inner_rows(args, cache_root, out_dir)
        print(f"[SKIP] fully verified {out_dir / 'COMPLETE.json'}")
        return
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    if args.model == "supervised" and args.phase in {"inner", "refit"} and device.type != "cuda":
        raise RuntimeError("Supervised anchor training requires CUDA in the formal workflow")
    if args.phase == "prewarm":
        prewarm(args, matrix, rows, cache_root)
    elif args.phase == "inner":
        run_inner_unit(args, rows, cache_root, out_dir, device)
    else:
        refit(args, rows, cache_root, out_dir, device)


if __name__ == "__main__":
    main()
