#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import copy
import gzip
import json
import random
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from method_benchmark_common import (
    chunk_indices_by_biosamples,
    load_core_rows,
    load_matrix_and_metadata,
    load_minmax_matrix_and_metadata,
    make_folds,
    read_tsv,
    write_tsv,
)


ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]
DEFAULT_SCORE_FEATURE_COLUMNS = [
    "mean_NLL",
    "std_NLL",
    "q10_NLL",
    "q50_NLL",
    "q90_NLL",
    "max_NLL",
    "fraction_high_NLL_bases",
]


def ensure_torch_dynamo_compat() -> None:
    """Provide a minimal no-op torch._dynamo shim for broken torch builds.

    Some cluster-side torch installs expose ``torch._compile`` but omit
    ``torch._dynamo``. Optimizer construction then fails before training starts.
    Our MIL jobs do not rely on dynamo/compile, so a no-op shim is sufficient.
    """
    try:
        import torch._dynamo  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        if exc.name != "torch._dynamo":
            raise

    dynamo_stub = types.ModuleType("torch._dynamo")

    def _disable(fn=None, recursive=True):  # noqa: ARG001
        if fn is None:
            def decorator(inner_fn):
                return inner_fn
            return decorator
        return fn

    dynamo_stub.disable = _disable
    dynamo_stub.graph_break = lambda *args, **kwargs: None
    dynamo_stub.is_compiling = lambda: False
    sys.modules["torch._dynamo"] = dynamo_stub
    setattr(torch, "_dynamo", dynamo_stub)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Attention-based multiple instance learning for read-level environmental inference. "
            "Each biosample is a bag of read embeddings; a shared read encoder scores each read "
            "with scalar attention, then weighted pooling feeds a sample-level classifier."
        )
    )
    parser.add_argument("--run-index", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--embedding-mode", choices=["shift0", "shift0_rc", "shift0_rc_minmax", "rc_only"], default="shift0")
    parser.add_argument("--path-column", default="embedding_path_l20_frag4000")
    parser.add_argument("--test-read-subset-manifest", default="")
    parser.add_argument("--test-read-subset-chunk-count", type=int, default=0)
    parser.add_argument("--test-read-subset-replicate-id", type=int, default=0)
    parser.add_argument("--layer-label", default="L20")
    parser.add_argument("--fragment-label", default="4kb")
    parser.add_argument("--reads-per-biosample", type=int, default=2000)
    parser.add_argument("--score-index-tsv", default="")
    parser.add_argument("--score-feature-columns", default=",".join(DEFAULT_SCORE_FEATURE_COLUMNS))
    parser.add_argument("--pca-dim", type=int, default=0, help="0 disables PCA.")
    parser.add_argument("--standardize-input", action="store_true")
    parser.add_argument("--pooling-type", choices=["attention", "attention_gated", "mean", "max"], default="attention")
    parser.add_argument("--encoder-hidden-dim", type=int, default=256)
    parser.add_argument("--attention-hidden-dim", type=int, default=128)
    parser.add_argument("--classifier-hidden-dim", type=int, default=0, help="0 uses a linear sample classifier head.")
    parser.add_argument(
        "--classifier-head-type",
        choices=["auto", "linear", "mlp", "residual"],
        default="auto",
        help=(
            "'auto' preserves historical behavior: linear when classifier_hidden_dim=0, "
            "otherwise a small MLP head."
        ),
    )
    parser.add_argument(
        "--context-conditioning",
        choices=["none", "film"],
        default="none",
        help=(
            "Optional sample-context conditioning computed only from reads within each biosample bag. "
            "'film' uses a bag-derived context vector to generate per-bag gamma/beta that modulate read encodings."
        ),
    )
    parser.add_argument(
        "--context-hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension for the bag-context network used when --context-conditioning=film.",
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--min-epochs-before-selection", type=int, default=1)
    parser.add_argument("--min-epochs-before-stop", type=int, default=15)
    parser.add_argument("--selection-smoothing-window", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size-bags", type=int, default=8)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--export-top-k-reads", type=int, default=20)
    parser.add_argument("--export-train-attention", action="store_true")
    parser.add_argument("--export-pooled-embeddings", action="store_true")
    parser.add_argument("--save-fold-models", action="store_true")
    return parser.parse_args()


def load_test_read_subset(
    manifest_path: str,
    chunk_count: int,
    replicate_id: int,
) -> dict[str, set[str]]:
    if not manifest_path:
        return {}
    rows = read_tsv(Path(manifest_path))
    by_biosample: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if int(row["chunk_count"]) != chunk_count or int(row["replicate_id"]) != replicate_id:
            continue
        by_biosample[row["biosample_accession"]].add(row["read_id"])
    return by_biosample


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metric_rows(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> tuple[float, float, float, float, list[dict[str, object]], list[dict[str, object]]]:
    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, labels=np.arange(len(labels)), average="macro", zero_division=0))
    weighted = float(f1_score(y_true, y_pred, labels=np.arange(len(labels)), average="weighted", zero_division=0))
    balanced = float(balanced_accuracy_score(y_true, y_pred))
    per_class = []
    for idx, label in enumerate(labels):
        f1 = f1_score(y_true == idx, y_pred == idx, zero_division=0)
        per_class.append({"class_label": label, "f1": f"{f1:.6f}", "support": int(np.sum(y_true == idx))})
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(labels)))
    confusion = []
    for i, label in enumerate(labels):
        row: dict[str, object] = {"true_label": label}
        for j, pred_label in enumerate(labels):
            row[f"pred_{pred_label}"] = int(cm[i, j])
        confusion.append(row)
    return acc, macro, weighted, balanced, per_class, confusion


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x_std < 1e-12 or y_std < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def resolve_score_embedding_column(layer_label: str) -> str:
    layer = layer_label.strip().upper()
    if layer == "L20":
        return "embedding_path_l20"
    if layer == "L27":
        return "embedding_path_l27"
    raise ValueError(f"Unsupported layer label for score index: {layer_label}")


def parse_score_feature_columns(raw: str) -> list[str]:
    cols = [part.strip() for part in raw.split(",") if part.strip()]
    if not cols:
        raise ValueError("At least one score feature column is required when score index is enabled.")
    return cols


def read_score_index_rows(path: Path) -> list[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = []
        for raw_row in reader:
            row = {}
            for key, value in raw_row.items():
                clean_key = key.rstrip("\r") if key is not None else key
                clean_value = value.rstrip("\r") if isinstance(value, str) else value
                row[clean_key] = clean_value
            rows.append(row)
        return rows


def load_score_feature_matrix(
    meta_rows: list[dict[str, str]],
    score_index_path: Path,
    embedding_column: str,
    feature_columns: list[str],
) -> np.ndarray:
    score_rows = read_score_index_rows(score_index_path)
    by_embedding_path: dict[str, dict[str, str]] = {}
    for row in score_rows:
        path = row.get(embedding_column, "").strip()
        if path:
            by_embedding_path[path] = row

    features = np.zeros((len(meta_rows), len(feature_columns)), dtype=np.float32)
    missing_paths: list[str] = []
    for idx, row in enumerate(meta_rows):
        embedding_path = row["embedding_path"]
        score_row = by_embedding_path.get(embedding_path)
        if score_row is None:
            missing_paths.append(embedding_path)
            continue
        for col_idx, feature_name in enumerate(feature_columns):
            try:
                features[idx, col_idx] = float(score_row[feature_name])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Failed to parse score feature {feature_name!r} for embedding {embedding_path}"
                ) from exc

    if missing_paths:
        preview = missing_paths[:5]
        raise RuntimeError(
            f"Score index is missing {len(missing_paths)} embedding paths for {embedding_column}; "
            f"examples: {preview}"
        )
    if not np.all(np.isfinite(features)):
        bad = np.argwhere(~np.isfinite(features))[:10]
        raise RuntimeError(f"Non-finite score features found, examples: {bad.tolist()}")
    return features


class AttentionMIL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        pooling_type: str,
        encoder_hidden_dim: int,
        attention_hidden_dim: int,
        classifier_hidden_dim: int,
        classifier_head_type: str,
        context_conditioning: str,
        context_hidden_dim: int,
        score_feat_dim: int,
        n_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.pooling_type = pooling_type
        self.context_conditioning = context_conditioning
        self.read_linear = nn.Linear(input_dim, encoder_hidden_dim)
        self.read_activation = nn.ReLU()
        self.read_dropout = nn.Dropout(dropout)
        if context_conditioning == "film":
            self.context_proj = nn.Sequential(
                nn.Linear(encoder_hidden_dim, context_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.context_to_film = nn.Linear(context_hidden_dim, 2 * encoder_hidden_dim)
            nn.init.zeros_(self.context_to_film.weight)
            nn.init.zeros_(self.context_to_film.bias)
        else:
            self.context_proj = None
            self.context_to_film = None
        if pooling_type == "attention":
            self.attention_scorer = nn.Sequential(
                nn.Linear(encoder_hidden_dim, attention_hidden_dim),
                nn.Tanh(),
                nn.Linear(attention_hidden_dim, 1),
            )
            self.gated_attention_v = None
            self.gated_attention_u = None
            self.gated_attention_w = None
        elif pooling_type == "attention_gated":
            self.attention_scorer = None
            self.gated_attention_v = nn.Linear(encoder_hidden_dim, attention_hidden_dim)
            self.gated_attention_u = nn.Linear(encoder_hidden_dim, attention_hidden_dim)
            self.gated_attention_w = nn.Linear(attention_hidden_dim, 1, bias=False)
        else:
            self.attention_scorer = None
            self.gated_attention_v = None
            self.gated_attention_u = None
            self.gated_attention_w = None
        if score_feat_dim > 0 and pooling_type in {"attention", "attention_gated"}:
            self.score_bias = nn.Linear(score_feat_dim, 1, bias=False)
            nn.init.zeros_(self.score_bias.weight)
        else:
            self.score_bias = None
        self.classifier_head_type = classifier_head_type
        if classifier_head_type == "auto":
            classifier_head_type = "mlp" if classifier_hidden_dim > 0 else "linear"
        self.effective_classifier_head_type = classifier_head_type
        if classifier_head_type == "mlp":
            if classifier_hidden_dim <= 0:
                raise ValueError("classifier_hidden_dim must be > 0 for mlp head")
            self.sample_classifier = nn.Sequential(
                nn.Linear(encoder_hidden_dim, classifier_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(classifier_hidden_dim, n_classes),
            )
        elif classifier_head_type == "residual":
            if classifier_hidden_dim <= 0:
                raise ValueError("classifier_hidden_dim must be > 0 for residual head")
            self.sample_classifier = nn.Linear(encoder_hidden_dim, n_classes)
            self.residual_classifier = nn.Sequential(
                nn.Linear(encoder_hidden_dim, classifier_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(classifier_hidden_dim, n_classes),
            )
            nn.init.zeros_(self.residual_classifier[-1].weight)
            nn.init.zeros_(self.residual_classifier[-1].bias)
        elif classifier_head_type == "linear":
            self.sample_classifier = nn.Linear(encoder_hidden_dim, n_classes)
            self.residual_classifier = None
        else:
            self.sample_classifier = nn.Linear(encoder_hidden_dim, n_classes)
            self.residual_classifier = None

    def forward(
        self,
        batch_x: torch.Tensor,
        batch_mask: torch.Tensor,
        batch_score_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        read_hidden = self.read_activation(self.read_linear(batch_x))
        read_latent = self.read_dropout(read_hidden)
        valid_counts = batch_mask.to(read_latent.dtype).sum(dim=1, keepdim=True).clamp_min(1.0)
        if self.context_conditioning == "film":
            # Context is computed strictly within each bag from that bag's own reads only.
            # Use pre-dropout hidden states for a stabler bag summary, then modulate the
            # dropout-regularized read latents with bounded FiLM parameters.
            context_weights = batch_mask.to(read_hidden.dtype) / valid_counts
            context_vec = torch.sum(context_weights.unsqueeze(-1) * read_hidden, dim=1)
            context_hidden = self.context_proj(context_vec)
            film_params = self.context_to_film(context_hidden)
            gamma, beta = torch.chunk(film_params, 2, dim=1)
            gamma = torch.tanh(gamma)
            read_latent = read_latent * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        if self.pooling_type == "attention":
            attention_logits = self.attention_scorer(read_latent).squeeze(-1)
            if self.score_bias is not None:
                if batch_score_feats is None:
                    raise RuntimeError("batch_score_feats is required when score_bias is enabled.")
                attention_logits = attention_logits + self.score_bias(batch_score_feats).squeeze(-1)
            attention_logits = attention_logits.masked_fill(~batch_mask, -1e9)
            attention_weights = F.softmax(attention_logits, dim=1)
            attention_weights = attention_weights * batch_mask.to(attention_weights.dtype)
            attention_weights = attention_weights / attention_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
            pooled = torch.sum(attention_weights.unsqueeze(-1) * read_latent, dim=1)
        elif self.pooling_type == "attention_gated":
            gated_hidden = torch.tanh(self.gated_attention_v(read_latent)) * torch.sigmoid(self.gated_attention_u(read_latent))
            attention_logits = self.gated_attention_w(gated_hidden).squeeze(-1)
            if self.score_bias is not None:
                if batch_score_feats is None:
                    raise RuntimeError("batch_score_feats is required when score_bias is enabled.")
                attention_logits = attention_logits + self.score_bias(batch_score_feats).squeeze(-1)
            attention_logits = attention_logits.masked_fill(~batch_mask, -1e9)
            attention_weights = F.softmax(attention_logits, dim=1)
            attention_weights = attention_weights * batch_mask.to(attention_weights.dtype)
            attention_weights = attention_weights / attention_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
            pooled = torch.sum(attention_weights.unsqueeze(-1) * read_latent, dim=1)
        elif self.pooling_type == "mean":
            attention_weights = batch_mask.to(read_latent.dtype) / valid_counts
            pooled = torch.sum(attention_weights.unsqueeze(-1) * read_latent, dim=1)
        elif self.pooling_type == "max":
            masked_latent = read_latent.masked_fill(~batch_mask.unsqueeze(-1), -1e9)
            pooled = torch.max(masked_latent, dim=1).values
            attention_weights = batch_mask.to(read_latent.dtype) / valid_counts
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling_type}")
        sample_logits = self.sample_classifier(pooled)
        if self.effective_classifier_head_type == "residual":
            sample_logits = sample_logits + self.residual_classifier(pooled)
        return sample_logits, attention_weights, pooled


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit_read_space(
    train_x: np.ndarray,
    pca_dim: int,
    standardize_input: bool,
) -> tuple[np.ndarray, dict[str, object]]:
    metadata: dict[str, object] = {
        "standardize_input": standardize_input,
        "pca_dim": pca_dim,
    }
    if standardize_input:
        scaler = StandardScaler()
        train_x = scaler.fit_transform(train_x)
        metadata["scaler"] = scaler
    if pca_dim and pca_dim > 0:
        pca = PCA(n_components=pca_dim, random_state=0)
        train_x = pca.fit_transform(train_x)
        metadata["pca"] = pca
        metadata["effective_dim"] = int(train_x.shape[1])
    else:
        metadata["effective_dim"] = int(train_x.shape[1])
    return train_x.astype(np.float32), metadata


def apply_read_space(
    x: np.ndarray,
    metadata: dict[str, object],
) -> np.ndarray:
    out = x
    scaler = metadata.get("scaler")
    if scaler is not None:
        out = scaler.transform(out)
    pca = metadata.get("pca")
    if pca is not None:
        out = pca.transform(out)
    return out.astype(np.float32, copy=False)


def fit_score_space(train_x: np.ndarray) -> tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x)
    return train_x.astype(np.float32), scaler


def apply_score_space(x: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(x).astype(np.float32, copy=False)


def build_bag_inputs(
    matrix: np.ndarray,
    meta_rows: list[dict[str, str]],
    score_matrix: np.ndarray | None = None,
) -> tuple[list[str], list[torch.Tensor], list[torch.Tensor] | None, list[dict[str, str]], list[list[dict[str, str]]]]:
    indices_by_biosample: dict[str, list[int]] = {}
    sample_meta: dict[str, dict[str, str]] = {}
    for idx, row in enumerate(meta_rows):
        biosample = row["biosample_accession"]
        indices_by_biosample.setdefault(biosample, []).append(idx)
        sample_meta.setdefault(
            biosample,
            {
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "source_bioproject_accession": row["source_bioproject_accession"],
                "biosample_accession": biosample,
                "run_accession": row["run_accession"],
            },
        )

    ordered_biosamples = sorted(
        sample_meta,
        key=lambda b: (
            sample_meta[b]["environment"],
            sample_meta[b]["benchmark_project_id"],
            sample_meta[b]["biosample_accession"],
        ),
    )
    bags: list[torch.Tensor] = []
    bag_score_feats: list[torch.Tensor] | None = [] if score_matrix is not None else None
    ordered_meta: list[dict[str, str]] = []
    ordered_read_meta: list[list[dict[str, str]]] = []
    for biosample in ordered_biosamples:
        idxs = np.array(indices_by_biosample[biosample], dtype=np.int64)
        bags.append(torch.from_numpy(matrix[idxs]))
        if bag_score_feats is not None:
            bag_score_feats.append(torch.from_numpy(score_matrix[idxs]))
        ordered_meta.append(sample_meta[biosample])
        ordered_read_meta.append([meta_rows[int(i)] for i in idxs.tolist()])
    return ordered_biosamples, bags, bag_score_feats, ordered_meta, ordered_read_meta


def collate_bag_batch(
    bags: list[torch.Tensor],
    score_feats: list[torch.Tensor] | None,
    labels: np.ndarray | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, np.ndarray]:
    batch_size = len(bags)
    max_reads = max(int(bag.shape[0]) for bag in bags)
    feature_dim = int(bags[0].shape[1])
    batch_x = torch.zeros((batch_size, max_reads, feature_dim), dtype=torch.float32, device=device)
    batch_mask = torch.zeros((batch_size, max_reads), dtype=torch.bool, device=device)
    batch_score = None
    if score_feats is not None:
        score_dim = int(score_feats[0].shape[1])
        batch_score = torch.zeros((batch_size, max_reads, score_dim), dtype=torch.float32, device=device)
    lengths = np.zeros(batch_size, dtype=np.int64)
    for i, bag in enumerate(bags):
        n_reads = int(bag.shape[0])
        batch_x[i, :n_reads] = bag.to(device)
        batch_mask[i, :n_reads] = True
        if batch_score is not None:
            batch_score[i, :n_reads] = score_feats[i].to(device)
        lengths[i] = n_reads
    batch_y = None if labels is None else torch.as_tensor(labels, dtype=torch.long, device=device)
    return batch_x, batch_mask, batch_score, batch_y, lengths


def choose_validation_projects(train_samples: list[dict[str, str]], seed: int) -> dict[str, str]:
    projects_by_env: dict[str, list[str]] = defaultdict(list)
    for row in train_samples:
        projects_by_env[row["environment"]].append(row["benchmark_project_id"])
    rng = np.random.default_rng(seed)
    heldout: dict[str, str] = {}
    for env in sorted(projects_by_env):
        projects = sorted(set(projects_by_env[env]))
        if len(projects) < 2:
            raise RuntimeError(f"{env} has fewer than 2 training-side projects; cannot create validation split.")
        heldout[env] = projects[int(rng.integers(len(projects)))]
    return heldout


@torch.inference_mode()
def evaluate_bags(
    model: AttentionMIL,
    bags: list[torch.Tensor],
    bag_score_feats: list[torch.Tensor] | None,
    labels: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    logits_all = []
    loss_sum = 0.0
    y_true = labels.astype(np.int64, copy=False)
    for start in range(0, len(bags), batch_size):
        batch_bags = bags[start : start + batch_size]
        batch_score_rows = None if bag_score_feats is None else bag_score_feats[start : start + batch_size]
        batch_labels = labels[start : start + batch_size]
        batch_x, batch_mask, batch_score, batch_y, _ = collate_bag_batch(batch_bags, batch_score_rows, batch_labels, device)
        logits, _, _ = model(batch_x, batch_mask, batch_score)
        loss = F.cross_entropy(logits, batch_y, reduction="sum")
        loss_sum += float(loss.item())
        logits_all.append(logits.cpu().numpy())
    logits_np = np.vstack(logits_all)
    probs_np = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    pred = np.argmax(probs_np, axis=1).astype(np.int64)
    n_classes = int(logits_np.shape[1])
    return {
        "logits": logits_np,
        "probs": probs_np,
        "pred": pred,
        "loss_mean": loss_sum / max(len(bags), 1),
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, labels=np.arange(n_classes), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, labels=np.arange(n_classes), average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
    }


def train_fold_model(
    model: AttentionMIL,
    train_bags: list[torch.Tensor],
    train_score_feats: list[torch.Tensor] | None,
    train_labels: np.ndarray,
    val_bags: list[torch.Tensor],
    val_score_feats: list[torch.Tensor] | None,
    val_labels: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    min_epochs_before_selection: int,
    min_epochs_before_stop: int,
    selection_smoothing_window: int,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    model.to(device)
    ensure_torch_dynamo_compat()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator()
    gen.manual_seed(seed)

    best_state = copy.deepcopy({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    best_epoch = 0
    best_val_macro = -float("inf")
    best_val_loss = float("inf")
    stale_epochs = 0
    history_rows: list[dict[str, object]] = []
    raw_val_macro_history: list[float] = []
    raw_val_loss_history: list[float] = []
    n = len(train_bags)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).tolist()
        train_loss_sum = 0.0
        seen = 0
        for start in range(0, n, batch_size):
            batch_idx = perm[start : start + batch_size]
            batch_bags = [train_bags[idx] for idx in batch_idx]
            batch_scores = None if train_score_feats is None else [train_score_feats[idx] for idx in batch_idx]
            batch_labels = train_labels[np.array(batch_idx, dtype=np.int64)]
            batch_x, batch_mask, batch_score, batch_y, _ = collate_bag_batch(batch_bags, batch_scores, batch_labels, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(batch_x, batch_mask, batch_score)
            loss = F.cross_entropy(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(batch_idx)
            seen += len(batch_idx)

        # Early stopping is driven strictly by training-side validation metrics.
        # Never use outer-test metrics here; outer test must remain untouched until
        # the final post-selection evaluation step.
        val_metrics = evaluate_bags(model, val_bags, val_score_feats, val_labels, batch_size, device)
        unexpected_metric_keys = {"test_loss", "test_accuracy", "test_macro_f1"} & set(val_metrics)
        if unexpected_metric_keys:
            raise RuntimeError(
                f"Validation metrics unexpectedly contain test metrics: {sorted(unexpected_metric_keys)}"
            )
        train_loss_mean = train_loss_sum / max(seen, 1)
        val_macro = float(val_metrics["macro_f1"])
        val_loss = float(val_metrics["loss_mean"])
        raw_val_macro_history.append(val_macro)
        raw_val_loss_history.append(val_loss)

        if selection_smoothing_window <= 1:
            selection_macro = val_macro
            selection_loss = val_loss
        else:
            start_idx = max(0, len(raw_val_macro_history) - selection_smoothing_window)
            selection_macro = float(np.mean(raw_val_macro_history[start_idx:]))
            selection_loss = float(np.mean(raw_val_loss_history[start_idx:]))

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": f"{train_loss_mean:.8f}",
                "val_loss": f"{val_loss:.8f}",
                "val_accuracy": f"{float(val_metrics['accuracy']):.6f}",
                "val_macro_f1": f"{val_macro:.6f}",
                "selection_val_loss": f"{selection_loss:.8f}",
                "selection_val_macro_f1": f"{selection_macro:.6f}",
            }
        )

        improved = False
        if epoch >= min_epochs_before_selection:
            if selection_macro > best_val_macro + 1e-12:
                improved = True
            elif abs(selection_macro - best_val_macro) <= 1e-12 and selection_loss < best_val_loss:
                improved = True

            if improved:
                best_val_macro = selection_macro
                best_val_loss = selection_loss
                best_epoch = epoch
                stale_epochs = 0
                best_state = copy.deepcopy({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            else:
                stale_epochs += 1

        if epoch >= min_epochs_before_stop and stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro,
        "best_val_loss": best_val_loss,
        "best_state_dict": best_state,
        "history_rows": history_rows,
    }


def train_fixed_epochs(
    model: AttentionMIL,
    train_bags: list[torch.Tensor],
    train_score_feats: list[torch.Tensor] | None,
    train_labels: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
) -> None:
    model.to(device)
    ensure_torch_dynamo_compat()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator()
    gen.manual_seed(seed)
    n = len(train_bags)
    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).tolist()
        for start in range(0, n, batch_size):
            batch_idx = perm[start : start + batch_size]
            batch_bags = [train_bags[idx] for idx in batch_idx]
            batch_scores = None if train_score_feats is None else [train_score_feats[idx] for idx in batch_idx]
            batch_labels = train_labels[np.array(batch_idx, dtype=np.int64)]
            batch_x, batch_mask, batch_score, batch_y, _ = collate_bag_batch(batch_bags, batch_scores, batch_labels, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(batch_x, batch_mask, batch_score)
            loss = F.cross_entropy(logits, batch_y)
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def score_bags(
    model: AttentionMIL,
    bags: list[torch.Tensor],
    bag_score_feats: list[torch.Tensor] | None,
    ordered_biosamples: list[str],
    sample_meta: list[dict[str, str]],
    read_meta_by_bag: list[list[dict[str, str]]],
    labels: np.ndarray,
    device: torch.device,
    label_names: list[str],
    top_k: int,
    fold_id: int,
    split_name: str,
    batch_size: int,
    random_seed: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    model.eval()
    model.to(device)

    read_rows: list[dict[str, object]] = []
    top_rows: list[dict[str, object]] = []
    sample_rows: list[dict[str, object]] = []
    pooled_rows: list[dict[str, object]] = []
    logits_all = []
    probs_all = []
    pred_all = []

    for start in range(0, len(bags), batch_size):
        batch_bags = bags[start : start + batch_size]
        batch_score_rows = None if bag_score_feats is None else bag_score_feats[start : start + batch_size]
        batch_meta = sample_meta[start : start + batch_size]
        batch_bios = ordered_biosamples[start : start + batch_size]
        batch_read_meta = read_meta_by_bag[start : start + batch_size]
        batch_labels = labels[start : start + batch_size]
        batch_x, batch_mask, batch_score, _, lengths = collate_bag_batch(batch_bags, batch_score_rows, None, device)
        logits, attention_weights, pooled = model(batch_x, batch_mask, batch_score)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        logits_np = logits.cpu().numpy()
        attn_np = attention_weights.cpu().numpy()
        pooled_np = pooled.cpu().numpy()
        pred = np.argmax(probs, axis=1).astype(np.int64)
        logits_all.append(logits_np)
        probs_all.append(probs)
        pred_all.append(pred)

        for i, (biosample, sample_row, read_meta_rows, true_idx) in enumerate(
            zip(batch_bios, batch_meta, batch_read_meta, batch_labels.tolist(), strict=True)
        ):
            n_reads = int(lengths[i])
            attn = attn_np[i, :n_reads]
            order = np.argsort(-attn)
            top_take = order[: min(top_k, len(order))]
            rank_by_read = np.empty(n_reads, dtype=np.int64)
            rank_by_read[order] = np.arange(1, n_reads + 1, dtype=np.int64)
            attn_entropy = float(-(np.clip(attn, 1e-12, 1.0) * np.log(np.clip(attn, 1e-12, 1.0))).sum())
            norm_attn_entropy = attn_entropy / max(float(np.log(n_reads)), 1e-12) if n_reads > 1 else 0.0
            effective_num_reads = float(np.exp(attn_entropy))
            prediction_confidence = float(np.max(probs[i]))
            predicted_label = label_names[int(pred[i])]
            true_label = label_names[int(true_idx)]
            sample_rows.append(
                {
                    "fold": fold_id,
                    "split": split_name,
                    "biosample_accession": biosample,
                    "benchmark_project_id": sample_row["benchmark_project_id"],
                    "run_accession": sample_row["run_accession"],
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "valid_read_count": n_reads,
                    "attention_entropy": f"{attn_entropy:.8f}",
                    "attention_entropy_normalized": f"{norm_attn_entropy:.8f}",
                    "effective_num_reads": f"{effective_num_reads:.8f}",
                    "effective_read_fraction": f"{(effective_num_reads / max(n_reads, 1)):.8f}",
                    "attention_top1_weight": f"{float(attn.max()):.8f}",
                    "prediction_confidence": f"{prediction_confidence:.8f}",
                    "is_correct": int(int(true_idx) == int(pred[i])),
                    **{f"prob_{label_names[j]}": f"{float(probs[i, j]):.8f}" for j in range(len(label_names))},
                }
            )
            pooled_rows.append(
                {
                    "fold": fold_id,
                    "split": split_name,
                    "biosample_accession": biosample,
                    "benchmark_project_id": sample_row["benchmark_project_id"],
                    "run_accession": sample_row["run_accession"],
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    **{f"prob_{label_names[j]}": f"{float(probs[i, j]):.8f}" for j in range(len(label_names))},
                    **{f"embed_{j:03d}": f"{float(v):.8f}" for j, v in enumerate(pooled_np[i].tolist())},
                }
            )
            for rank, read_idx in enumerate(top_take, start=1):
                read_row = read_meta_rows[int(read_idx)]
                top_rows.append(
                    {
                        "fold": fold_id,
                        "outer_fold": fold_id,
                        "split": split_name,
                        "random_seed": random_seed,
                        "biosample_accession": biosample,
                        "benchmark_project_id": sample_row["benchmark_project_id"],
                        "run_accession": sample_row["run_accession"],
                        "environment": sample_row["environment"],
                        "rank_within_bag": rank,
                        "rank_within_sample": rank,
                        "attention_percentile_within_sample": (
                            f"{(1.0 if n_reads == 1 else 1.0 - ((rank - 1) / (n_reads - 1))):.8f}"
                        ),
                        "attention_weight": f"{float(attn[read_idx]):.8f}",
                        "true_label": true_label,
                        "predicted_label": predicted_label,
                        "predicted_class_probability": f"{prediction_confidence:.8f}",
                        "attention_entropy": f"{attn_entropy:.8f}",
                        "effective_num_reads": f"{effective_num_reads:.8f}",
                        "read_id": read_row["read_id"],
                        "embedding_path": read_row["embedding_path"],
                    }
                )
            for read_idx, (weight, read_row) in enumerate(zip(attn.tolist(), read_meta_rows, strict=True)):
                rank = int(rank_by_read[read_idx])
                read_rows.append(
                    {
                        "fold": fold_id,
                        "outer_fold": fold_id,
                        "split": split_name,
                        "random_seed": random_seed,
                        "biosample_accession": biosample,
                        "benchmark_project_id": sample_row["benchmark_project_id"],
                        "run_accession": sample_row["run_accession"],
                        "environment": sample_row["environment"],
                        "true_label": true_label,
                        "predicted_label": predicted_label,
                        "predicted_class_probability": f"{prediction_confidence:.8f}",
                        "read_rank_by_input_order": read_idx + 1,
                        "rank_within_sample": rank,
                        "attention_percentile_within_sample": (
                            f"{(1.0 if n_reads == 1 else 1.0 - ((rank - 1) / (n_reads - 1))):.8f}"
                        ),
                        "attention_weight": f"{float(weight):.8f}",
                        "attention_entropy": f"{attn_entropy:.8f}",
                        "effective_num_reads": f"{effective_num_reads:.8f}",
                        "read_id": read_row["read_id"],
                        "embedding_path": read_row["embedding_path"],
                        **{f"sample_prob_{label_names[j]}": f"{float(probs[i, j]):.8f}" for j in range(len(label_names))},
                    }
                )

    return (
        np.vstack(logits_all),
        np.vstack(probs_all),
        read_rows,
        top_rows,
        sample_rows,
        pooled_rows,
    )


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    labels = ENV_ORDER
    label_to_idx = {label: idx for idx, label in enumerate(labels)}

    seed_everything(args.seed)
    core_rows = load_core_rows(Path(args.run_index))
    test_read_subset = load_test_read_subset(
        args.test_read_subset_manifest,
        args.test_read_subset_chunk_count,
        args.test_read_subset_replicate_id,
    )
    if args.embedding_mode == "shift0_rc_minmax":
        matrix, meta_rows, biosample_rows = load_minmax_matrix_and_metadata(
            core_rows,
            args.path_column,
            args.layer_label,
            args.reads_per_biosample,
            args.seed,
        )
    else:
        matrix, meta_rows, biosample_rows = load_matrix_and_metadata(
            core_rows,
            args.path_column,
            args.layer_label,
            args.reads_per_biosample,
            args.seed,
            args.embedding_mode,
        )
    score_matrix = None
    score_feature_columns: list[str] = []
    if args.score_index_tsv:
        score_feature_columns = parse_score_feature_columns(args.score_feature_columns)
        score_matrix = load_score_feature_matrix(
            meta_rows,
            Path(args.score_index_tsv),
            resolve_score_embedding_column(args.layer_label),
            score_feature_columns,
        )
    score_bias_enabled = bool(score_matrix is not None and args.pooling_type in {"attention", "attention_gated"})
    score_tag = "scorebias" if score_bias_enabled else "noscore"

    outer_folds = make_folds(biosample_rows)
    device = choose_device(args.device)
    head_tag = args.classifier_head_type
    if head_tag == "auto":
        head_tag = f"mlp{args.classifier_hidden_dim}" if args.classifier_hidden_dim > 0 else "linear"
    elif head_tag in {"mlp", "residual"}:
        head_tag = f"{head_tag}{args.classifier_hidden_dim}"
    model_name = (
        f"{args.pooling_type}_mil"
        f"_{score_tag}"
        f"_enc{args.encoder_hidden_dim}"
        f"_attn{args.attention_hidden_dim}"
        f"_clf{head_tag}"
        f"_ctx{args.context_conditioning}"
        f"_pca{args.pca_dim if args.pca_dim > 0 else 'none'}"
    )

    fold_summary_rows: list[dict[str, object]] = []
    sample_prediction_rows: list[dict[str, object]] = []
    pooled_true: list[int] = []
    pooled_pred: list[int] = []
    all_read_attention_rows: list[dict[str, object]] = []
    all_top_read_rows: list[dict[str, object]] = []

    for outer_fold in outer_folds:
        outer_id = int(outer_fold["fold"])
        fold_dir = out_root / f"fold_{outer_id}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        heldout = outer_fold["heldout"]
        outer_train_samples = [row for row in biosample_rows if row["benchmark_project_id"] != heldout[row["environment"]]]
        outer_test_samples = [row for row in biosample_rows if row["benchmark_project_id"] == heldout[row["environment"]]]

        val_projects = choose_validation_projects(outer_train_samples, args.seed + outer_id)
        train_samples = [row for row in outer_train_samples if row["benchmark_project_id"] != val_projects[row["environment"]]]
        val_samples = [row for row in outer_train_samples if row["benchmark_project_id"] == val_projects[row["environment"]]]
        train_biosamples = {row["biosample_accession"] for row in train_samples}
        val_biosamples = {row["biosample_accession"] for row in val_samples}
        test_biosamples = {row["biosample_accession"] for row in outer_test_samples}

        train_idx = chunk_indices_by_biosamples(meta_rows, train_biosamples)
        val_idx = chunk_indices_by_biosamples(meta_rows, val_biosamples)
        test_idx = chunk_indices_by_biosamples(meta_rows, test_biosamples)

        search_train_matrix_raw = matrix[train_idx]
        val_matrix_raw = matrix[val_idx]
        search_train_score_raw = None if score_matrix is None else score_matrix[train_idx]
        val_score_raw = None if score_matrix is None else score_matrix[val_idx]
        outer_train_biosamples = train_biosamples | val_biosamples
        outer_train_idx = chunk_indices_by_biosamples(meta_rows, outer_train_biosamples)
        outer_train_matrix_raw = matrix[outer_train_idx]
        outer_train_score_raw = None if score_matrix is None else score_matrix[outer_train_idx]
        test_matrix_raw = matrix[test_idx]
        test_score_raw = None if score_matrix is None else score_matrix[test_idx]
        search_train_meta = [meta_rows[int(i)] for i in train_idx.tolist()]
        val_meta = [meta_rows[int(i)] for i in val_idx.tolist()]
        outer_train_meta = [meta_rows[int(i)] for i in outer_train_idx.tolist()]
        test_meta = [meta_rows[int(i)] for i in test_idx.tolist()]

        if test_read_subset:
            keep_local_idx = [
                i
                for i, row in enumerate(test_meta)
                if row["biosample_accession"] in test_read_subset
                and row["read_id"] in test_read_subset[row["biosample_accession"]]
            ]
            if not keep_local_idx:
                raise RuntimeError(
                    f"No test reads kept for fold {outer_id} with subset "
                    f"chunk_count={args.test_read_subset_chunk_count} replicate_id={args.test_read_subset_replicate_id}"
            )
            test_matrix_raw = test_matrix_raw[np.array(keep_local_idx, dtype=np.int64)]
            if test_score_raw is not None:
                test_score_raw = test_score_raw[np.array(keep_local_idx, dtype=np.int64)]
            test_meta = [test_meta[i] for i in keep_local_idx]

        search_train_matrix, search_transform_meta = fit_read_space(
            search_train_matrix_raw,
            args.pca_dim,
            args.standardize_input,
        )
        val_matrix = apply_read_space(val_matrix_raw, search_transform_meta)
        search_train_score = None
        val_score = None
        search_score_transform_meta = None
        if search_train_score_raw is not None:
            search_train_score, search_score_transform_meta = fit_score_space(search_train_score_raw)
            val_score = apply_score_space(val_score_raw, search_score_transform_meta)

        search_train_bag_ids, search_train_bags, search_train_score_bags, search_train_sample_meta, search_train_read_meta = build_bag_inputs(
            search_train_matrix,
            search_train_meta,
            search_train_score,
        )
        val_bag_ids, val_bags, val_score_bags, val_sample_meta, val_read_meta = build_bag_inputs(
            val_matrix,
            val_meta,
            val_score,
        )
        search_train_y = np.array([label_to_idx[row["environment"]] for row in search_train_sample_meta], dtype=np.int64)
        val_y = np.array([label_to_idx[row["environment"]] for row in val_sample_meta], dtype=np.int64)

        search_model = AttentionMIL(
            input_dim=int(search_train_matrix.shape[1]),
            pooling_type=args.pooling_type,
            encoder_hidden_dim=args.encoder_hidden_dim,
            attention_hidden_dim=args.attention_hidden_dim,
            classifier_hidden_dim=args.classifier_hidden_dim,
            classifier_head_type=args.classifier_head_type,
            context_conditioning=args.context_conditioning,
            context_hidden_dim=args.context_hidden_dim,
            score_feat_dim=0 if search_train_score is None else int(search_train_score.shape[1]),
            n_classes=len(labels),
            dropout=args.dropout,
        )
        train_info = train_fold_model(
            search_model,
            train_bags=search_train_bags,
            train_score_feats=search_train_score_bags,
            train_labels=search_train_y,
            val_bags=val_bags,
            val_score_feats=val_score_bags,
            val_labels=val_y,
            epochs=args.epochs,
            batch_size=args.batch_size_bags,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.early_stopping_patience,
            min_epochs_before_selection=args.min_epochs_before_selection,
            min_epochs_before_stop=args.min_epochs_before_stop,
            selection_smoothing_window=args.selection_smoothing_window,
            device=device,
            seed=args.seed + outer_id,
        )
        write_tsv(
            fold_dir / "training_history.tsv",
            train_info["history_rows"],
            ["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "selection_val_loss", "selection_val_macro_f1"],
        )
        best_val_checkpoint_path = fold_dir / "best_validation_checkpoint.pt"
        torch.save(
            {
                "state_dict": train_info["best_state_dict"],
                "args": vars(args),
                "labels": labels,
                "heldout_projects": heldout,
                "validation_projects": val_projects,
                "selection_metric": "validation_macro_f1_then_validation_loss",
                "best_epoch": int(train_info["best_epoch"]),
                "best_val_macro_f1": float(train_info["best_val_macro_f1"]),
                "best_val_loss": float(train_info["best_val_loss"]),
                "score_feature_columns": score_feature_columns,
                "score_transform_meta": search_score_transform_meta,
            },
            best_val_checkpoint_path,
        )

        full_train_matrix, transform_meta = fit_read_space(
            outer_train_matrix_raw,
            args.pca_dim,
            args.standardize_input,
        )
        test_matrix = apply_read_space(test_matrix_raw, transform_meta)
        full_train_score = None
        test_score = None
        score_transform_meta = None
        if outer_train_score_raw is not None:
            full_train_score, score_transform_meta = fit_score_space(outer_train_score_raw)
            test_score = apply_score_space(test_score_raw, score_transform_meta)
        full_train_bag_ids, full_train_bags, full_train_score_bags, full_train_sample_meta, full_train_read_meta = build_bag_inputs(
            full_train_matrix,
            outer_train_meta,
            full_train_score,
        )
        test_bag_ids, test_bags, test_score_bags, test_sample_meta, test_read_meta = build_bag_inputs(
            test_matrix,
            test_meta,
            test_score,
        )
        full_train_y = np.array([label_to_idx[row["environment"]] for row in full_train_sample_meta], dtype=np.int64)
        test_y = np.array([label_to_idx[row["environment"]] for row in test_sample_meta], dtype=np.int64)

        model = AttentionMIL(
            input_dim=int(full_train_matrix.shape[1]),
            pooling_type=args.pooling_type,
            encoder_hidden_dim=args.encoder_hidden_dim,
            attention_hidden_dim=args.attention_hidden_dim,
            classifier_hidden_dim=args.classifier_hidden_dim,
            classifier_head_type=args.classifier_head_type,
            context_conditioning=args.context_conditioning,
            context_hidden_dim=args.context_hidden_dim,
            score_feat_dim=0 if full_train_score is None else int(full_train_score.shape[1]),
            n_classes=len(labels),
            dropout=args.dropout,
        )
        train_fixed_epochs(
            model=model,
            train_bags=full_train_bags,
            train_score_feats=full_train_score_bags,
            train_labels=full_train_y,
            epochs=max(int(train_info["best_epoch"]), 1),
            batch_size=args.batch_size_bags,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
            seed=args.seed + outer_id + 10000,
        )

        if args.save_fold_models:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "args": vars(args),
                    "transform_meta": transform_meta,
                    "labels": labels,
                    "heldout_projects": heldout,
                    "validation_projects": val_projects,
                    "best_epoch": int(train_info["best_epoch"]),
                    "best_val_macro_f1": float(train_info["best_val_macro_f1"]),
                    "best_val_loss": float(train_info["best_val_loss"]),
                    "score_feature_columns": score_feature_columns,
                    "score_transform_meta": score_transform_meta,
                    "test_evaluation_protocol": (
                        "full outer-train retrained model checkpoint saved for fixed-model "
                        "inference-only reuse on alternate test subsets"
                    ),
                },
                fold_dir / "model.pt",
            )

        if args.export_train_attention or args.export_pooled_embeddings:
            _, _, train_read_rows, train_top_rows, train_sample_rows, train_pooled_rows = score_bags(
                model=model,
                bags=full_train_bags,
                bag_score_feats=full_train_score_bags,
                ordered_biosamples=full_train_bag_ids,
                sample_meta=full_train_sample_meta,
                read_meta_by_bag=full_train_read_meta,
                labels=full_train_y,
                device=device,
                label_names=labels,
                top_k=args.export_top_k_reads,
                fold_id=outer_id,
                split_name="train",
                batch_size=args.batch_size_bags,
                random_seed=args.seed,
            )
            all_read_attention_rows.extend(train_read_rows)
            all_top_read_rows.extend(train_top_rows)
            write_tsv(
                out_root / f"fold_{outer_id}" / "train_sample_predictions.tsv",
                train_sample_rows,
                list(train_sample_rows[0].keys()),
            )
            if args.export_pooled_embeddings and train_pooled_rows:
                write_tsv(
                    out_root / f"fold_{outer_id}" / "train_pooled_embeddings.tsv",
                    train_pooled_rows,
                    list(train_pooled_rows[0].keys()),
                )

        _, _, val_read_rows, val_top_rows, val_sample_rows, val_pooled_rows = score_bags(
            model=search_model,
            bags=val_bags,
            bag_score_feats=val_score_bags,
            ordered_biosamples=val_bag_ids,
            sample_meta=val_sample_meta,
            read_meta_by_bag=val_read_meta,
            labels=val_y,
            device=device,
            label_names=labels,
            top_k=args.export_top_k_reads,
            fold_id=outer_id,
            split_name="validation",
            batch_size=args.batch_size_bags,
            random_seed=args.seed,
        )
        write_tsv(
            out_root / f"fold_{outer_id}" / "validation_sample_predictions.tsv",
            val_sample_rows,
            list(val_sample_rows[0].keys()),
        )
        if args.export_pooled_embeddings and val_pooled_rows:
            write_tsv(
                out_root / f"fold_{outer_id}" / "validation_pooled_embeddings.tsv",
                val_pooled_rows,
                list(val_pooled_rows[0].keys()),
            )
        all_read_attention_rows.extend(val_read_rows)
        all_top_read_rows.extend(val_top_rows)

        _, test_prob, test_read_rows, test_top_rows, test_sample_rows, test_pooled_rows = score_bags(
            model=model,
            bags=test_bags,
            bag_score_feats=test_score_bags,
            ordered_biosamples=test_bag_ids,
            sample_meta=test_sample_meta,
            read_meta_by_bag=test_read_meta,
            labels=test_y,
            device=device,
            label_names=labels,
            top_k=args.export_top_k_reads,
            fold_id=outer_id,
            split_name="test",
            batch_size=args.batch_size_bags,
            random_seed=args.seed,
        )
        all_read_attention_rows.extend(test_read_rows)
        all_top_read_rows.extend(test_top_rows)
        if args.export_pooled_embeddings and test_pooled_rows:
            write_tsv(
                out_root / f"fold_{outer_id}" / "test_pooled_embeddings.tsv",
                test_pooled_rows,
                list(test_pooled_rows[0].keys()),
            )

        pred = np.argmax(test_prob, axis=1).astype(np.int64)
        acc, macro, weighted, balanced, _, _ = metric_rows(test_y, pred, labels)
        protocol_summary = {
            "fold": outer_id,
            "checkpoint_path": str(best_val_checkpoint_path),
            "selection_metric": "validation_macro_f1_then_validation_loss",
            "best_epoch": int(train_info["best_epoch"]),
            "best_val_metric_name": "macro_f1",
            "best_val_metric": float(train_info["best_val_macro_f1"]),
            "best_val_loss": float(train_info["best_val_loss"]),
            "final_test_metric_name": "macro_f1",
            "final_test_metric": float(macro),
            "final_test_accuracy": float(acc),
            "final_test_weighted_f1": float(weighted),
            "final_test_balanced_accuracy": float(balanced),
            "test_evaluation_protocol": (
                "outer test is evaluated only after hyperparameter-free selection of best_epoch "
                "on training-side validation; final test model is retrained on full outer-train "
                "for best_epoch epochs rather than directly using the validation-selected checkpoint"
            ),
        }
        (fold_dir / "protocol_summary.json").write_text(json.dumps(protocol_summary, indent=2) + "\n")
        fold_summary_rows.append(
            {
                "fold": outer_id,
                "model": model_name,
                "pooling_type": args.pooling_type,
                "score_bias_enabled": score_bias_enabled,
                "score_feat_dim": 0 if full_train_score is None else int(full_train_score.shape[1]),
                "score_feature_columns": ",".join(score_feature_columns),
                "score_index_tsv": args.score_index_tsv,
                "pca_dim": args.pca_dim,
                "effective_input_dim": int(full_train_matrix.shape[1]),
                "standardize_input": args.standardize_input,
                "encoder_hidden_dim": args.encoder_hidden_dim,
                "attention_hidden_dim": args.attention_hidden_dim,
                "classifier_hidden_dim": args.classifier_hidden_dim,
                "classifier_head_type": args.classifier_head_type,
                "dropout": f"{args.dropout:.6f}",
                "epochs": args.epochs,
                "best_epoch": int(train_info["best_epoch"]),
                "best_val_macro_f1": f"{float(train_info['best_val_macro_f1']):.6f}",
                "best_val_loss": f"{float(train_info['best_val_loss']):.8f}",
                "lr": f"{args.lr:.8f}",
                "weight_decay": f"{args.weight_decay:.8f}",
                "n_train_reads": len(outer_train_meta),
                "n_val_reads": len(val_meta),
                "n_test_reads": len(test_meta),
                "n_train_samples": len(full_train_sample_meta),
                "n_val_samples": len(val_sample_meta),
                "n_test_samples": len(test_sample_meta),
                "final_test_accuracy": f"{acc:.6f}",
                "final_test_macro_f1": f"{macro:.6f}",
                "final_test_weighted_f1": f"{weighted:.6f}",
                "final_test_balanced_accuracy": f"{balanced:.6f}",
                "heldout_projects": ";".join(f"{env}:{heldout[env]}" for env in sorted(heldout)),
                "validation_projects": ";".join(f"{env}:{val_projects[env]}" for env in sorted(val_projects)),
            }
        )

        for row in test_sample_rows:
            sample_prediction_rows.append(row)
        pooled_true.extend(test_y.tolist())
        pooled_pred.extend(pred.tolist())

    write_tsv(
        out_root / "fold_summary.tsv",
        fold_summary_rows,
        [
            "fold",
            "model",
            "pooling_type",
            "score_bias_enabled",
            "score_feat_dim",
            "score_feature_columns",
            "score_index_tsv",
            "pca_dim",
            "effective_input_dim",
            "standardize_input",
            "encoder_hidden_dim",
            "attention_hidden_dim",
            "classifier_hidden_dim",
            "classifier_head_type",
            "dropout",
            "epochs",
            "best_epoch",
            "best_val_macro_f1",
            "best_val_loss",
            "lr",
            "weight_decay",
            "n_train_reads",
            "n_val_reads",
            "n_test_reads",
            "n_train_samples",
            "n_val_samples",
            "n_test_samples",
            "final_test_accuracy",
            "final_test_macro_f1",
            "final_test_weighted_f1",
            "final_test_balanced_accuracy",
            "heldout_projects",
            "validation_projects",
        ],
    )
    write_tsv(out_root / "sample_predictions.tsv", sample_prediction_rows, list(sample_prediction_rows[0].keys()))
    if all_read_attention_rows:
        write_tsv(out_root / "read_attention.tsv", all_read_attention_rows, list(all_read_attention_rows[0].keys()))
    if all_top_read_rows:
        write_tsv(out_root / "top_attention_reads.tsv", all_top_read_rows, list(all_top_read_rows[0].keys()))

    y_true = np.array(pooled_true, dtype=np.int64)
    y_pred = np.array(pooled_pred, dtype=np.int64)
    acc, macro, weighted, balanced, per_class, confusion = metric_rows(y_true, y_pred, labels)
    model_dir = out_root / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(model_dir / "per_class_f1.tsv", per_class, ["class_label", "f1", "support"])
    write_tsv(model_dir / "confusion_matrix.tsv", confusion, ["true_label"] + [f"pred_{label}" for label in labels])
    fold_macro = [float(row["final_test_macro_f1"]) for row in fold_summary_rows]
    write_tsv(
        out_root / "environment_prediction_summary.tsv",
        [
            {
                "layer": args.layer_label,
                "fragment": args.fragment_label,
                "embedding_mode": args.embedding_mode,
                "pooling_type": args.pooling_type,
                "score_bias_enabled": score_bias_enabled,
                "score_feat_dim": 0 if score_matrix is None else int(score_matrix.shape[1]),
                "score_feature_columns": ",".join(score_feature_columns),
                "score_index_tsv": args.score_index_tsv,
                "pca_dim": args.pca_dim,
                "effective_input_dim": int(fold_summary_rows[0]["effective_input_dim"]),
                "model": model_name,
                "standardize_input": args.standardize_input,
                "encoder_hidden_dim": args.encoder_hidden_dim,
                "attention_hidden_dim": args.attention_hidden_dim,
                "classifier_hidden_dim": args.classifier_hidden_dim,
                "classifier_head_type": args.classifier_head_type,
                "dropout": f"{args.dropout:.6f}",
                "epochs": args.epochs,
                "early_stopping_patience": args.early_stopping_patience,
                "min_epochs_before_stop": args.min_epochs_before_stop,
                "lr": f"{args.lr:.8f}",
                "weight_decay": f"{args.weight_decay:.8f}",
                "accuracy": f"{acc:.6f}",
                "macro_f1": f"{macro:.6f}",
                "weighted_f1": f"{weighted:.6f}",
                "balanced_accuracy": f"{balanced:.6f}",
                "fold_macro_f1_mean": f"{float(np.mean(fold_macro)):.6f}",
                "fold_macro_f1_sd": f"{float(np.std(fold_macro, ddof=1)):.6f}",
                "attention_exported": True,
                "top_k_reads_per_sample": args.export_top_k_reads,
            }
        ],
        [
            "layer",
            "fragment",
            "embedding_mode",
            "pooling_type",
            "score_bias_enabled",
            "score_feat_dim",
            "score_feature_columns",
            "score_index_tsv",
            "pca_dim",
            "effective_input_dim",
            "model",
            "standardize_input",
            "encoder_hidden_dim",
            "attention_hidden_dim",
            "classifier_hidden_dim",
            "classifier_head_type",
            "dropout",
            "epochs",
            "early_stopping_patience",
            "min_epochs_before_stop",
            "lr",
            "weight_decay",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "balanced_accuracy",
            "fold_macro_f1_mean",
            "fold_macro_f1_sd",
            "attention_exported",
            "top_k_reads_per_sample",
        ],
    )

    test_rows = [row for row in sample_prediction_rows if row["split"] == "test"]
    by_env: dict[str, list[float]] = defaultdict(list)
    confidence = []
    effective_reads = []
    correct_effective = []
    incorrect_effective = []
    for row in test_rows:
        env = str(row["true_label"])
        eff = float(row["effective_num_reads"])
        by_env[env].append(eff)
        effective_reads.append(eff)
        confidence.append(float(row["prediction_confidence"]))
        if int(row["is_correct"]) == 1:
            correct_effective.append(eff)
        else:
            incorrect_effective.append(eff)

    env_summary_rows = []
    for env in labels:
        vals = np.array(by_env.get(env, []), dtype=np.float64)
        env_summary_rows.append(
            {
                "environment": env,
                "n_samples": int(vals.size),
                "median_effective_num_reads": f"{float(np.median(vals)) if vals.size else float('nan'):.8f}",
            }
        )
    write_tsv(
        out_root / "effective_num_reads_by_environment.tsv",
        env_summary_rows,
        ["environment", "n_samples", "median_effective_num_reads"],
    )

    eff_arr = np.array(effective_reads, dtype=np.float64)
    conf_arr = np.array(confidence, dtype=np.float64)
    corr_rows = [
        {
            "metric_x": "effective_num_reads",
            "metric_y": "prediction_confidence",
            "pearson_r": f"{pearson_corr(eff_arr, conf_arr):.8f}",
            "n_samples": int(eff_arr.size),
        }
    ]
    write_tsv(
        out_root / "effective_num_reads_confidence_correlation.tsv",
        corr_rows,
        ["metric_x", "metric_y", "pearson_r", "n_samples"],
    )

    comparison_rows = []
    for group_name, vals_list in [
        ("correct", correct_effective),
        ("incorrect", incorrect_effective),
    ]:
        vals = np.array(vals_list, dtype=np.float64)
        comparison_rows.append(
            {
                "group": group_name,
                "n_samples": int(vals.size),
                "mean_effective_num_reads": f"{float(np.mean(vals)) if vals.size else float('nan'):.8f}",
                "median_effective_num_reads": f"{float(np.median(vals)) if vals.size else float('nan'):.8f}",
                "mean_effective_read_fraction": (
                    f"{float(np.mean(vals / args.reads_per_biosample)) if vals.size else float('nan'):.8f}"
                ),
                "median_effective_read_fraction": (
                    f"{float(np.median(vals / args.reads_per_biosample)) if vals.size else float('nan'):.8f}"
                ),
            }
        )
    write_tsv(
        out_root / "effective_num_reads_correct_vs_incorrect.tsv",
        comparison_rows,
        [
            "group",
            "n_samples",
            "mean_effective_num_reads",
            "median_effective_num_reads",
            "mean_effective_read_fraction",
            "median_effective_read_fraction",
        ],
    )


if __name__ == "__main__":
    main()
