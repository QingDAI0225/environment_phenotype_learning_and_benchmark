from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TaxonomyCandidate:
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


def load_taxonomy_candidates(path: Path) -> list[TaxonomyCandidate]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    fields = list(TaxonomyCandidate.__dataclass_fields__)
    if not rows or set(rows[0]) != set(fields):
        raise RuntimeError(f"Taxonomy candidate fields mismatch in {path}")
    integer = {
        "prevalence_min_samples", "embedding_dim", "attention_hidden_dim",
        "classifier_hidden_dim", "training_epochs",
    }
    floating = {"dropout", "learning_rate", "weight_decay"}
    candidates = []
    for row in rows:
        values = {
            key: int(value) if key in integer else float(value) if key in floating else value
            for key, value in row.items()
        }
        candidate = TaxonomyCandidate(**values)
        if candidate.prevalence_min_samples != 1:
            raise RuntimeError(f"Taxonomy candidate uses prevalence filtering: {candidate}")
        if candidate.attention_type not in {"standard", "gated"}:
            raise RuntimeError(f"Invalid taxonomy attention type: {candidate}")
        if candidate.classifier_head_type == "linear" and candidate.classifier_hidden_dim != 0:
            raise RuntimeError(f"Linear taxonomy head has hidden units: {candidate}")
        if candidate.classifier_head_type == "mlp" and candidate.classifier_hidden_dim < 1:
            raise RuntimeError(f"MLP taxonomy head lacks hidden units: {candidate}")
        candidates.append(candidate)
    if len(candidates) != 30 or len({item.candidate_id for item in candidates}) != 30:
        raise RuntimeError("Taxonomy candidate panel must contain 30 unique rows")
    signatures = {
        tuple((key, value) for key, value in asdict(candidate).items() if key != "candidate_id")
        for candidate in candidates
    }
    if len(signatures) != len(candidates):
        raise RuntimeError("Taxonomy candidate panel contains duplicate estimator configurations")
    return candidates


def taxonomy_candidate_dict(candidate: TaxonomyCandidate) -> dict[str, object]:
    return asdict(candidate)


class GatedAttention(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.tanh_projection = nn.Linear(input_dim, hidden_dim)
        self.sigmoid_projection = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, instances: torch.Tensor) -> torch.Tensor:
        values = torch.tanh(self.tanh_projection(instances))
        values = values * torch.sigmoid(self.sigmoid_projection(instances))
        return self.output(values)


class TaxonomyOnlyAttentionMIL(nn.Module):
    """The standalone taxonomy estimator included in fallback selection."""

    def __init__(self, n_taxa: int, candidate: TaxonomyCandidate, n_classes: int = 5) -> None:
        super().__init__()
        self.taxon_embedding = nn.Embedding(n_taxa, candidate.embedding_dim)
        self.abundance_projection = nn.Linear(2, candidate.embedding_dim)
        self.instance_norm = nn.LayerNorm(candidate.embedding_dim)
        self.dropout = nn.Dropout(candidate.dropout)
        if candidate.attention_type == "standard":
            self.attention = nn.Sequential(
                nn.Linear(candidate.embedding_dim, candidate.attention_hidden_dim),
                nn.Tanh(),
                nn.Linear(candidate.attention_hidden_dim, 1),
            )
        else:
            self.attention = GatedAttention(candidate.embedding_dim, candidate.attention_hidden_dim)
        if candidate.classifier_head_type == "linear":
            self.classifier = nn.Linear(candidate.embedding_dim, n_classes)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(candidate.embedding_dim, candidate.classifier_hidden_dim),
                nn.GELU(),
                nn.Dropout(candidate.dropout),
                nn.Linear(candidate.classifier_hidden_dim, n_classes),
            )

    def forward(
        self,
        taxon_ids: torch.Tensor,
        counts: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total = (counts * mask).sum(dim=1, keepdim=True).clamp_min(1.0)
        abundance = counts / total
        abundance_features = torch.stack(
            (torch.log1p(counts) / torch.log1p(total), abundance), dim=-1
        )
        instances = self.taxon_embedding(taxon_ids)
        instances = self.instance_norm(instances + self.abundance_projection(abundance_features))
        instances = self.dropout(torch.tanh(instances))
        learned_logits = self.attention(instances).squeeze(-1)
        attention_logits = learned_logits + torch.log(abundance.clamp_min(1e-12))
        attention_logits = attention_logits.masked_fill(~mask, -1e9)
        attention = F.softmax(attention_logits, dim=1) * mask
        attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        pooled = (attention.unsqueeze(-1) * instances).sum(dim=1)
        return self.classifier(pooled), attention
