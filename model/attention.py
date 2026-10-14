"""Attention building blocks used by the backbone."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

class AttentionFFN(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop_attn = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm_attn(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop_attn(attn_out)
        return x + self.ffn(self.norm_ffn(x))


class AxialStockBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float, attention_order: str):
        super().__init__()
        self.temporal = AttentionFFN(d_model, n_heads, ff_mult, dropout)
        self.stock = AttentionFFN(d_model, n_heads, ff_mult, dropout)
        self.attention_order = attention_order

    def _temporal_attention(self, z: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, d_model = z.shape
        h = z.permute(0, 2, 1, 3).reshape(batch * n_stocks, seq_len, d_model)
        h = self.temporal(h)
        return h.reshape(batch, n_stocks, seq_len, d_model).permute(0, 2, 1, 3)

    def _stock_attention(self, z: torch.Tensor, stock_attn_mask: torch.Tensor | None) -> torch.Tensor:
        batch, seq_len, n_stocks, d_model = z.shape
        h = z.reshape(batch * seq_len, n_stocks, d_model)
        h = self.stock(h, attn_mask=stock_attn_mask)
        return h.reshape(batch, seq_len, n_stocks, d_model)

    def forward(self, z: torch.Tensor, stock_attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.attention_order == "stock_first":
            return self._temporal_attention(self._stock_attention(z, stock_attn_mask))
        return self._stock_attention(self._temporal_attention(z), stock_attn_mask)


class TemporalOnlyBlock(nn.Module):
    """One temporal-axis attention + FFN. Used with StockOnlyBlock to build a
    stacked-mode backbone: [T, T, T, S, S, S] instead of alternating [T,S,T,S,T,S]."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float, attention_order: str = "temporal_first"):
        super().__init__()
        self.temporal = AttentionFFN(d_model, n_heads, ff_mult, dropout)

    def forward(self, z: torch.Tensor, stock_attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, n_stocks, d_model = z.shape
        h = z.permute(0, 2, 1, 3).reshape(batch * n_stocks, seq_len, d_model)
        h = self.temporal(h)
        return h.reshape(batch, n_stocks, seq_len, d_model).permute(0, 2, 1, 3)


class StockOnlyBlock(nn.Module):
    """One stock-axis (cross-sectional) attention + FFN."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float, attention_order: str = "temporal_first"):
        super().__init__()
        self.stock = AttentionFFN(d_model, n_heads, ff_mult, dropout)

    def forward(self, z: torch.Tensor, stock_attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, n_stocks, d_model = z.shape
        h = z.reshape(batch * seq_len, n_stocks, d_model)
        h = self.stock(h, attn_mask=stock_attn_mask)
        return h.reshape(batch, seq_len, n_stocks, d_model)


class TriAxialFeatureBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float, attention_axes: str):
        super().__init__()
        self.temporal = AttentionFFN(d_model, n_heads, ff_mult, dropout)
        self.stock = AttentionFFN(d_model, n_heads, ff_mult, dropout)
        self.feature = AttentionFFN(d_model, n_heads, ff_mult, dropout)
        self.attention_axes = attention_axes

    def _temporal_attention(self, z: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim, d_model = z.shape
        h = z.permute(0, 2, 3, 1, 4).reshape(batch * n_stocks * feature_dim, seq_len, d_model)
        h = self.temporal(h)
        return h.reshape(batch, n_stocks, feature_dim, seq_len, d_model).permute(0, 3, 1, 2, 4)

    def _stock_attention(self, z: torch.Tensor, stock_attn_mask: torch.Tensor | None) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim, d_model = z.shape
        h = z.permute(0, 1, 3, 2, 4).reshape(batch * seq_len * feature_dim, n_stocks, d_model)
        if n_stocks >= 200 and h.size(0) > 256:
            h = torch.cat(
                [self.stock(chunk, attn_mask=stock_attn_mask) for chunk in h.split(256, dim=0)],
                dim=0,
            )
        else:
            h = self.stock(h, attn_mask=stock_attn_mask)
        return h.reshape(batch, seq_len, feature_dim, n_stocks, d_model).permute(0, 1, 3, 2, 4)

    def _feature_attention(self, z: torch.Tensor, feature_attn_mask: torch.Tensor | None) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim, d_model = z.shape
        h = z.reshape(batch * seq_len * n_stocks, feature_dim, d_model)
        if n_stocks >= 200 and h.size(0) > 4096:
            h = torch.cat(
                [self.feature(chunk, attn_mask=feature_attn_mask) for chunk in h.split(4096, dim=0)],
                dim=0,
            )
        else:
            h = self.feature(h, attn_mask=feature_attn_mask)
        return h.reshape(batch, seq_len, n_stocks, feature_dim, d_model)

    def forward(
        self,
        z: torch.Tensor,
        feature_attn_mask: torch.Tensor | None = None,
        stock_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        checkpoint_large_panel = self.training and z.is_cuda and z.size(2) >= 200
        for axis in self.attention_axes:
            if axis == "t":
                if checkpoint_large_panel:
                    z = checkpoint(
                        self._temporal_attention,
                        z,
                        use_reentrant=False,
                        determinism_check="none",
                    )
                else:
                    z = self._temporal_attention(z)
            elif axis == "s":
                if checkpoint_large_panel:
                    z = checkpoint(
                        lambda inp: self._stock_attention(inp, stock_attn_mask),
                        z,
                        use_reentrant=False,
                        determinism_check="none",
                    )
                else:
                    z = self._stock_attention(z, stock_attn_mask)
            elif axis == "f":
                if checkpoint_large_panel:
                    z = checkpoint(
                        lambda inp: self._feature_attention(inp, feature_attn_mask),
                        z,
                        use_reentrant=False,
                        determinism_check="none",
                    )
                else:
                    z = self._feature_attention(z, feature_attn_mask)
            else:
                raise ValueError(f"Unknown attention axis: {axis}")
        return z


