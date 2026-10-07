from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TaxonAttentionMIL(nn.Module):
    """Attention over taxon instances with abundance as the base measure."""

    def __init__(
        self,
        n_taxa: int,
        embedding_dim: int,
        attention_hidden_dim: int,
        n_classes: int,
        dropout: float,
        attention_type: str = "standard",
        classifier_head_type: str = "linear",
        classifier_hidden_dim: int = 0,
    ) -> None:
        super().__init__()
        self.taxon_embedding = nn.Embedding(n_taxa, embedding_dim)
        self.abundance_projection = nn.Linear(2, embedding_dim)
        self.instance_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)
        if attention_type == "standard":
            self.attention = nn.Sequential(
                nn.Linear(embedding_dim, attention_hidden_dim),
                nn.Tanh(),
                nn.Linear(attention_hidden_dim, 1),
            )
        elif attention_type == "gated":
            self.attention = GatedAttention(embedding_dim, attention_hidden_dim)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")
        if classifier_head_type == "linear":
            self.classifier = nn.Linear(embedding_dim, n_classes)
        elif classifier_head_type == "mlp" and classifier_hidden_dim > 0:
            self.classifier = nn.Sequential(
                nn.Linear(embedding_dim, classifier_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(classifier_hidden_dim, n_classes),
            )
        else:
            raise ValueError(
                f"Invalid classifier head: type={classifier_head_type} hidden={classifier_hidden_dim}"
            )

    def forward(
        self,
        taxon_ids: torch.Tensor,
        counts: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total = (counts * mask).sum(dim=1, keepdim=True).clamp_min(1.0)
        relative_abundance = counts / total
        abundance_features = torch.stack(
            (
                torch.log1p(counts) / torch.log1p(total),
                relative_abundance,
            ),
            dim=-1,
        )
        instances = self.taxon_embedding(taxon_ids)
        instances = self.instance_norm(instances + self.abundance_projection(abundance_features))
        instances = self.dropout(torch.tanh(instances))

        learned_logits = self.attention(instances).squeeze(-1)
        attention_logits = learned_logits + torch.log(relative_abundance.clamp_min(1e-12))
        attention_logits = attention_logits.masked_fill(~mask, -1e9)
        attention = F.softmax(attention_logits, dim=1) * mask
        attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        pooled = (attention.unsqueeze(-1) * instances).sum(dim=1)
        return self.classifier(pooled), attention, pooled


class GatedAttention(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.tanh_projection = nn.Linear(input_dim, hidden_dim)
        self.sigmoid_projection = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, instances: torch.Tensor) -> torch.Tensor:
        gated = torch.tanh(self.tanh_projection(instances))
        gated = gated * torch.sigmoid(self.sigmoid_projection(instances))
        return self.output(gated)
