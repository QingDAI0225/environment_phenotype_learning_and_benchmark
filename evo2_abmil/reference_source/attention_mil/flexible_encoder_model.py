#!/usr/bin/env python3
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _parse_encoder_layer_norm(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Unsupported encoder layer norm flag: {value!r}")


class ResidualMLPBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dropout: float,
        *,
        use_layer_norm: bool,
        use_residual: bool,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim) if use_layer_norm else None
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.use_residual = use_residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.norm is not None:
            out = self.norm(out)
        out = self.activation(out)
        out = self.dropout(out)
        if self.use_residual:
            out = out + x
        return out


class FlexibleEncoderAttentionMIL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        pooling_type: str,
        encoder_hidden_dim: int,
        encoder_num_layers: int,
        encoder_residual_mode: str,
        encoder_layer_norm: str | bool,
        attention_hidden_dim: int,
        classifier_hidden_dim: int,
        classifier_head_type: str,
        context_conditioning: str,
        context_hidden_dim: int,
        n_classes: int,
        dropout: float,
        score_feat_dim: int = 0,
    ) -> None:
        super().__init__()
        if encoder_num_layers < 1:
            raise ValueError("encoder_num_layers must be >= 1")
        if encoder_residual_mode not in {"none", "residual"}:
            raise ValueError(f"Unsupported encoder_residual_mode: {encoder_residual_mode}")
        self.pooling_type = pooling_type
        self.context_conditioning = context_conditioning
        self.encoder_num_layers = int(encoder_num_layers)
        self.encoder_residual_mode = encoder_residual_mode
        self.encoder_layer_norm = _parse_encoder_layer_norm(encoder_layer_norm)

        self.input_proj = nn.Linear(input_dim, encoder_hidden_dim)
        self.input_norm = nn.LayerNorm(encoder_hidden_dim) if self.encoder_layer_norm else None
        self.input_activation = nn.ReLU()
        self.input_dropout = nn.Dropout(dropout)

        hidden_blocks = []
        for _ in range(self.encoder_num_layers - 1):
            hidden_blocks.append(
                ResidualMLPBlock(
                    encoder_hidden_dim,
                    dropout,
                    use_layer_norm=self.encoder_layer_norm,
                    use_residual=(self.encoder_residual_mode == "residual"),
                )
            )
        self.hidden_blocks = nn.ModuleList(hidden_blocks)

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
            self.residual_classifier = None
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
            raise ValueError(f"Unsupported classifier head type: {classifier_head_type}")

    def encode_reads(self, batch_x: torch.Tensor) -> torch.Tensor:
        read_latent = self.input_proj(batch_x)
        if self.input_norm is not None:
            read_latent = self.input_norm(read_latent)
        read_latent = self.input_activation(read_latent)
        read_latent = self.input_dropout(read_latent)
        for block in self.hidden_blocks:
            read_latent = block(read_latent)
        return read_latent

    def forward(
        self,
        batch_x: torch.Tensor,
        batch_mask: torch.Tensor,
        batch_score_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        read_latent = self.encode_reads(batch_x)
        valid_counts = batch_mask.to(read_latent.dtype).sum(dim=1, keepdim=True).clamp_min(1.0)
        if self.context_conditioning == "film":
            context_weights = batch_mask.to(read_latent.dtype) / valid_counts
            context_vec = torch.sum(context_weights.unsqueeze(-1) * read_latent, dim=1)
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
