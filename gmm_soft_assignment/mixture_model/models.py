from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SupervisedAnchorNet(nn.Module):
    def __init__(self, input_dim: int, n_anchors: int, n_classes: int, temperature: float) -> None:
        super().__init__()
        self.anchors = nn.Parameter(torch.randn(n_anchors, input_dim))
        self.classifier = nn.Linear(n_anchors, n_classes)
        self.temperature = float(temperature)

    def allocations(self, reads: torch.Tensor) -> torch.Tensor:
        anchors = F.normalize(self.anchors, dim=-1)
        return torch.softmax((reads @ anchors.T) / self.temperature, dim=-1)

    def sample_membership(self, reads: torch.Tensor) -> torch.Tensor:
        return self.allocations(reads).mean(dim=-2)

    def forward(self, reads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        membership = self.sample_membership(reads)
        return self.classifier(membership), membership

    def diversity_loss(self, similarity_margin: float = 0.2) -> torch.Tensor:
        anchors = F.normalize(self.anchors, dim=-1)
        gram = anchors @ anchors.T
        diagonal = torch.eye(gram.shape[0], dtype=torch.bool, device=gram.device)
        nearest_positive_neighbor = gram.masked_fill(diagonal, -torch.inf).max(dim=1).values
        return F.relu(nearest_positive_neighbor - float(similarity_margin)).square().mean()
