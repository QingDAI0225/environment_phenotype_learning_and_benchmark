from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GatedAttention(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.v = nn.Linear(input_dim, hidden_dim)
        self.u = nn.Linear(input_dim, hidden_dim)
        self.w = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.w(torch.tanh(self.v(values)) * torch.sigmoid(self.u(values)))


def attention_module(kind: str, input_dim: int, hidden_dim: int) -> nn.Module:
    if kind == "standard":
        return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))
    if kind == "gated":
        return GatedAttention(input_dim, hidden_dim)
    raise ValueError(f"Unknown attention type: {kind}")


class TaxonomyBranch(nn.Module):
    def __init__(self, n_taxa: int, latent_dim: int, attention_dim: int, attention_type: str, dropout: float) -> None:
        super().__init__()
        self.embedding = nn.Embedding(n_taxa, latent_dim)
        self.abundance_projection = nn.Linear(2, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.attention = attention_module(attention_type, latent_dim, attention_dim)

    def forward(self, taxon_ids: torch.Tensor, counts: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total = (counts * mask).sum(1, keepdim=True).clamp_min(1.0)
        abundance = counts / total
        abundance_features = torch.stack((torch.log1p(counts) / torch.log1p(total), abundance), dim=-1)
        instances = self.embedding(taxon_ids) + self.abundance_projection(abundance_features)
        instances = self.dropout(torch.tanh(self.norm(instances)))
        logits = self.attention(instances).squeeze(-1) + torch.log(abundance.clamp_min(1e-12))
        logits = logits.masked_fill(~mask, -1e9)
        weights = F.softmax(logits, dim=1) * mask
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
        return (weights.unsqueeze(-1) * instances).sum(1), weights


class ReadBranch(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        n_layers: int,
        residual: bool,
        layer_norm: bool,
        attention_dim: int,
        attention_type: str,
        dropout: float,
    ) -> None:
        super().__init__()
        if n_layers not in {1, 2, 3}:
            raise ValueError("Read encoder supports one to three layers")
        self.input = nn.Linear(input_dim, latent_dim)
        self.input_norm = nn.LayerNorm(latent_dim) if layer_norm else nn.Identity()
        self.hidden = nn.ModuleList(
            nn.Linear(latent_dim, latent_dim) for _ in range(n_layers - 1)
        )
        self.hidden_norm = nn.ModuleList(
            nn.LayerNorm(latent_dim) if layer_norm else nn.Identity()
            for _ in range(n_layers - 1)
        )
        self.residual = residual
        self.dropout = nn.Dropout(dropout)
        self.attention = attention_module(attention_type, latent_dim, attention_dim)

    def forward(self, reads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.dropout(F.relu(self.input_norm(self.input(reads))))
        for layer, norm in zip(self.hidden, self.hidden_norm, strict=True):
            updated = self.dropout(F.relu(norm(layer(latent))))
            latent = latent + updated if self.residual else updated
        weights = F.softmax(self.attention(latent).squeeze(-1), dim=1)
        return (weights.unsqueeze(-1) * latent).sum(1), weights


class TaxonomyEmbeddingAttentionMIL(nn.Module):
    """Independent taxonomy/read attention followed by late sample-level fusion."""

    def __init__(
        self,
        *,
        n_taxa: int,
        pca_dim: int,
        taxon_dim: int,
        taxon_attention_dim: int,
        taxon_attention_type: str,
        read_dim: int,
        read_layers: int,
        read_residual: bool,
        read_layer_norm: bool,
        read_attention_dim: int,
        read_attention_type: str,
        fusion_head: str,
        fusion_hidden_dim: int,
        n_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.taxonomy = TaxonomyBranch(n_taxa, taxon_dim, taxon_attention_dim, taxon_attention_type, dropout)
        self.reads = ReadBranch(
            pca_dim, read_dim, read_layers, read_residual, read_layer_norm,
            read_attention_dim, read_attention_type, dropout,
        )
        self.taxon_pool_norm = nn.LayerNorm(taxon_dim)
        self.read_pool_norm = nn.LayerNorm(read_dim)
        fusion_dim = taxon_dim + read_dim
        if fusion_head == "linear":
            self.fusion = nn.Linear(fusion_dim, n_classes)
        elif fusion_head == "mlp" and fusion_hidden_dim > 0:
            self.fusion = nn.Sequential(
                nn.Linear(fusion_dim, fusion_hidden_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(fusion_hidden_dim, n_classes),
            )
        else:
            raise ValueError(f"Invalid fusion head: {fusion_head}/{fusion_hidden_dim}")
        self.taxon_auxiliary = nn.Linear(taxon_dim, n_classes)
        self.read_auxiliary = nn.Linear(read_dim, n_classes)
        final_layer = self.fusion if isinstance(self.fusion, nn.Linear) else self.fusion[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def forward(
        self,
        taxon_ids: torch.Tensor,
        counts: torch.Tensor,
        taxon_mask: torch.Tensor,
        reads: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        taxon_pool, taxon_attention = self.taxonomy(taxon_ids, counts, taxon_mask)
        read_pool, read_attention = self.reads(reads)
        taxon_pool = self.taxon_pool_norm(taxon_pool)
        read_pool = self.read_pool_norm(read_pool)
        taxon_logits = self.taxon_auxiliary(taxon_pool)
        read_logits = self.read_auxiliary(read_pool)
        correction = self.fusion(torch.cat((taxon_pool, read_pool), dim=-1))
        fused = taxon_logits + correction
        return fused, taxon_logits, read_logits, taxon_attention, read_attention
