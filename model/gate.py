"""MarketGate: MASTER-style softmax gating over input features from cross-stock mean+variance."""
from __future__ import annotations

import torch
from torch import nn

class MarketGate(nn.Module):
    def __init__(self, feature_dim: int, beta: float = 1.0):
        super().__init__()
        self.feature_dim = feature_dim
        self.beta = beta
        self.proj = nn.Linear(2 * feature_dim, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_last = x[:, -1, :, :]
        mean = x_last.mean(dim=1)
        var = x_last.var(dim=1, unbiased=False)
        market_vec = torch.cat([mean, var], dim=-1)
        gate = torch.softmax(self.proj(market_vec) / self.beta, dim=-1) * self.feature_dim
        return x * gate.view(x.size(0), 1, 1, self.feature_dim)


