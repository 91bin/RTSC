"""Default input tokenizer used by StockTimeBackbone (--feature-tokenizer cell)."""
from __future__ import annotations

import torch
from torch import nn

class CellTokenizer(nn.Module):
    def __init__(self, feature_dim: int, max_stocks: int, max_seq_len: int, d_model: int, dropout: float):
        super().__init__()
        self.value_proj = nn.Linear(feature_dim, d_model)
        self.stock_embed = nn.Embedding(max_stocks, d_model)
        self.time_embed = nn.Embedding(max_seq_len, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, _features = x.shape
        stock_idx = torch.arange(n_stocks, device=x.device)
        time_idx = torch.arange(seq_len, device=x.device)
        stock = self.stock_embed(stock_idx).view(1, 1, n_stocks, -1)
        time_emb = self.time_embed(time_idx).view(1, seq_len, 1, -1)
        z = self.value_proj(x) + stock + time_emb
        return self.dropout(self.norm(z))


