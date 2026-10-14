"""Alternative input tokenizers (FT, DAFT, Channel, Hybrid, MixedFT, FlatMLPStock, etc.).

These are experimental tokenizer variants added by the tokenization branch merge.
They are selected via `--feature-tokenizer` and not used by our default runs.
Preserved intact so other branches can continue their experiments.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from attention import AttentionFFN, AxialStockBlock, TriAxialFeatureBlock
from features import (
    append_temporal_features_np,
    build_feature_attention_mask,
    feature_relation_matrix,
    make_temporal_features_torch,
    relation_allowed_mask,
    temporal_feature_count,
)
from tokenizers import CellTokenizer

class GatedCellTokenizer(nn.Module):
    """MASTER-style feature gate followed by the baseline cell projection."""

    def __init__(self, feature_dim: int, max_stocks: int, max_seq_len: int, d_model: int, dropout: float):
        super().__init__()
        self.feature_dim = feature_dim
        self.gate = nn.Linear(feature_dim, feature_dim)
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
        gate = torch.softmax(self.gate(x[:, -1]), dim=-1) * self.feature_dim
        z = self.value_proj(x * gate.unsqueeze(1)) + stock + time_emb
        return self.dropout(self.norm(z))


class FTFeatureTokenizer(nn.Module):
    """FT-Transformer style tokenizer for numeric features inside each stock-time cell."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
        feature_reduction: str,
    ):
        super().__init__()
        self.feature_reduction = feature_reduction
        self.weight = nn.Parameter(torch.empty(feature_dim, d_model))
        self.bias = nn.Parameter(torch.zeros(feature_dim, d_model))
        self.stock_embed = nn.Embedding(max_stocks, d_model)
        self.time_embed = nn.Embedding(max_seq_len, d_model)
        self.feature_norm = nn.LayerNorm(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.feature_score = (
            nn.Linear(d_model, 1, bias=False)
            if feature_reduction in {"attention", "mean_attention"}
            else None
        )
        self.mean_attention_gate = nn.Parameter(torch.tensor(-1.0)) if feature_reduction == "mean_attention" else None
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim = x.shape
        stock_idx = torch.arange(n_stocks, device=x.device)
        time_idx = torch.arange(seq_len, device=x.device)
        stock = self.stock_embed(stock_idx).view(1, 1, n_stocks, -1)
        time_emb = self.time_embed(time_idx).view(1, seq_len, 1, -1)
        feature_tokens = x.unsqueeze(-1) * self.weight.view(1, 1, 1, feature_dim, -1)
        feature_tokens = feature_tokens + self.bias.view(1, 1, 1, feature_dim, -1)
        feature_tokens = self.feature_norm(feature_tokens)
        if self.feature_reduction == "mean":
            z = feature_tokens.mean(dim=3)
        elif self.feature_reduction == "attention":
            assert self.feature_score is not None
            weights = torch.softmax(self.feature_score(feature_tokens), dim=3)
            z = (weights * feature_tokens).sum(dim=3)
        else:
            assert self.feature_score is not None and self.mean_attention_gate is not None
            mean_z = feature_tokens.mean(dim=3)
            weights = torch.softmax(self.feature_score(feature_tokens), dim=3)
            attn_z = (weights * feature_tokens).sum(dim=3)
            z = mean_z + torch.sigmoid(self.mean_attention_gate) * (attn_z - mean_z)
        z = z + stock + time_emb
        return self.dropout(self.norm(z))


class FeatureTransformerTokenizer(nn.Module):
    """FT-style numeric tokenizer with self-attention only across features in each cell."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        n_heads: int,
        ff_mult: int,
        dropout: float,
        feature_reduction: str,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.feature_reduction = feature_reduction
        self.weight = nn.Parameter(torch.empty(feature_dim, d_model))
        self.bias = nn.Parameter(torch.zeros(feature_dim, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.feature_embed = nn.Embedding(feature_dim, d_model)
        self.stock_embed = nn.Embedding(max_stocks, d_model)
        self.time_embed = nn.Embedding(max_seq_len, d_model)
        self.feature_block = AttentionFFN(d_model, n_heads, ff_mult, dropout)
        self.feature_score = (
            nn.Linear(d_model, 1, bias=False)
            if feature_reduction in {"attention", "mean_attention"}
            else None
        )
        self.mean_attention_gate = nn.Parameter(torch.tensor(-1.0)) if feature_reduction == "mean_attention" else None
        self.feature_norm = nn.LayerNorm(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim = x.shape
        if feature_dim != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} features, got {feature_dim}")
        stock_idx = torch.arange(n_stocks, device=x.device)
        time_idx = torch.arange(seq_len, device=x.device)
        feature_idx = torch.arange(feature_dim, device=x.device)
        stock = self.stock_embed(stock_idx).view(1, 1, n_stocks, -1)
        time_emb = self.time_embed(time_idx).view(1, seq_len, 1, -1)
        feature = self.feature_embed(feature_idx).view(1, 1, 1, feature_dim, -1)

        tokens = x.unsqueeze(-1) * self.weight.view(1, 1, 1, feature_dim, -1)
        tokens = tokens + self.bias.view(1, 1, 1, feature_dim, -1) + feature
        tokens = self.feature_norm(tokens)
        flat = tokens.reshape(batch * seq_len * n_stocks, feature_dim, -1)
        cls = self.cls_token.expand(flat.size(0), -1, -1)
        flat = torch.cat([cls, flat], dim=1)
        # Chunk oversized attention launches on large panels (see colleague's note).
        if flat.size(0) > 8192:
            flat = torch.cat([self.feature_block(chunk) for chunk in flat.split(8192, dim=0)], dim=0)
        else:
            flat = self.feature_block(flat)
        if self.feature_reduction == "mean":
            z = flat[:, 1:].mean(dim=1)
        elif self.feature_reduction == "attention":
            assert self.feature_score is not None
            weights = torch.softmax(self.feature_score(flat), dim=1)
            z = (weights * flat).sum(dim=1)
        else:
            assert self.feature_score is not None and self.mean_attention_gate is not None
            mean_z = flat[:, 1:].mean(dim=1)
            weights = torch.softmax(self.feature_score(flat), dim=1)
            attn_z = (weights * flat).sum(dim=1)
            z = mean_z + torch.sigmoid(self.mean_attention_gate) * (attn_z - mean_z)
        z = z.reshape(batch, seq_len, n_stocks, -1)
        z = z + stock + time_emb
        return self.dropout(self.norm(z))


class FeatureTransformerHybridTokenizer(nn.Module):
    """Baseline cell projection plus a feature-only transformer residual."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        n_heads: int,
        ff_mult: int,
        dropout: float,
        feature_reduction: str,
    ):
        super().__init__()
        self.cell = CellTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout)
        self.feature = FeatureTransformerTokenizer(
            feature_dim,
            max_stocks,
            max_seq_len,
            d_model,
            n_heads,
            ff_mult,
            dropout,
            feature_reduction,
        )
        self.gate = nn.Parameter(torch.tensor(-1.0))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.cell(x) + torch.sigmoid(self.gate) * self.feature(x))


class DAFTFeatureTokenizer(nn.Module):
    """Distribution-adaptive financial tokenizer with sparse transform routing."""

    EXPERTS = ("raw", "robust", "winsor_z", "rank_gaussian", "piecewise", "periodic", "monotone_spline")

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
        feature_reduction: str,
        router_top_k: int,
        expert_clip: float,
        router_hidden: int,
        temporal_features: str,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.feature_reduction = feature_reduction
        self.router_top_k = router_top_k
        self.expert_clip = expert_clip
        self.n_experts = len(self.EXPERTS)
        temporal_count = temporal_feature_count(temporal_features)
        if temporal_count <= 0 or feature_dim % temporal_count != 0:
            temporal_count = 1
        raw_dim = max(1, feature_dim // temporal_count)
        descriptor_dim = 8
        hidden = max(4, router_hidden)

        self.router = nn.Sequential(
            nn.Linear(descriptor_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.n_experts),
        )
        self.router_feature_bias = nn.Parameter(torch.zeros(feature_dim, self.n_experts))
        self.weight = nn.Parameter(torch.empty(self.n_experts, feature_dim, d_model))
        self.bias = nn.Parameter(torch.zeros(self.n_experts, feature_dim, d_model))
        self.feature_embed = nn.Embedding(feature_dim, d_model)
        self.transform_embed = nn.Embedding(self.n_experts, d_model)
        self.family_embed = nn.Embedding(4, d_model)
        self.horizon_embed = nn.Embedding(max(1, temporal_count), d_model)
        self.stock_embed = nn.Embedding(max_stocks, d_model)
        self.time_embed = nn.Embedding(max_seq_len, d_model)
        self.feature_norm = nn.LayerNorm(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.feature_score = (
            nn.Linear(d_model, 1, bias=False)
            if feature_reduction in {"attention", "mean_attention"}
            else None
        )
        self.mean_attention_gate = nn.Parameter(torch.tensor(-1.0)) if feature_reduction == "mean_attention" else None
        self.spline_slopes = nn.Parameter(torch.zeros(feature_dim, 5))
        knots = torch.linspace(-expert_clip, expert_clip, 5)
        self.register_buffer("spline_knots", knots, persistent=False)
        feature_idx = torch.arange(feature_dim, dtype=torch.long)
        base_idx = torch.remainder(feature_idx, raw_dim)
        channel_idx = torch.div(feature_idx, raw_dim, rounding_mode="floor").clamp(max=max(0, temporal_count - 1))
        family_idx = torch.div(base_idx * 4, raw_dim, rounding_mode="floor").clamp(max=3)
        self.register_buffer("feature_family_idx", family_idx, persistent=False)
        self.register_buffer("feature_horizon_idx", channel_idx, persistent=False)
        self.last_router_probs: torch.Tensor | None = None
        nn.init.xavier_uniform_(self.weight)

    def _prefix_descriptors(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim = x.shape
        count = torch.arange(1, seq_len + 1, device=x.device, dtype=x.dtype).view(1, seq_len, 1, 1)
        safe_count = count.clamp_min(1.0)
        c1 = x.cumsum(dim=1)
        c2 = x.square().cumsum(dim=1)
        c3 = x.pow(3).cumsum(dim=1)
        c4 = x.pow(4).cumsum(dim=1)
        mean = c1 / safe_count
        raw_second = c2 / safe_count
        var = (raw_second - mean.square()).clamp_min(1e-6)
        std = var.sqrt()
        raw_third = c3 / safe_count
        raw_fourth = c4 / safe_count
        third = raw_third - 3.0 * mean * raw_second + 2.0 * mean.pow(3)
        fourth = raw_fourth - 4.0 * mean * raw_third + 6.0 * mean.square() * raw_second - 3.0 * mean.pow(4)
        skew = third / std.pow(3).clamp_min(1e-6)
        kurt = fourth / var.square().clamp_min(1e-6) - 3.0
        abs_mean = x.abs().cumsum(dim=1) / safe_count
        zscore = (x - mean) / std.clamp_min(1e-6)
        prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        trend = x - prev
        age = count.expand(batch, seq_len, n_stocks, feature_dim) / float(max(1, seq_len))
        descriptors = torch.stack([mean, std, skew, kurt, abs_mean, zscore, trend, age], dim=-1)
        return descriptors.clamp(-self.expert_clip, self.expert_clip)

    def _rank_gaussian_current(self, x: torch.Tensor) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        sqrt_two = math.sqrt(2.0)
        for idx in range(x.size(1)):
            history = x[:, : idx + 1]
            current = x[:, idx : idx + 1]
            rank = (history <= current).to(x.dtype).sum(dim=1, keepdim=True)
            quantile = (rank - 0.5) / float(idx + 1)
            quantile = quantile.clamp(1e-4, 1.0 - 1e-4)
            pieces.append(sqrt_two * torch.erfinv(2.0 * quantile - 1.0))
        return torch.cat(pieces, dim=1).clamp(-self.expert_clip, self.expert_clip)

    def _robust_current(self, x: torch.Tensor) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        for idx in range(x.size(1)):
            history = x[:, : idx + 1]
            median = history.median(dim=1, keepdim=True).values
            q75 = torch.quantile(history, 0.75, dim=1, keepdim=True)
            q25 = torch.quantile(history, 0.25, dim=1, keepdim=True)
            iqr = (q75 - q25).clamp_min(1e-4)
            pieces.append((x[:, idx : idx + 1] - median) / iqr)
        return torch.cat(pieces, dim=1).clamp(-self.expert_clip, self.expert_clip)

    def _monotone_spline(self, x: torch.Tensor) -> torch.Tensor:
        clipped = x.clamp(-self.expert_clip, self.expert_clip)
        slopes = nn.functional.softplus(self.spline_slopes).view(1, 1, 1, self.feature_dim, -1)
        knots = self.spline_knots.to(device=x.device, dtype=x.dtype).view(1, 1, 1, 1, -1)
        hinges = nn.functional.relu(clipped.unsqueeze(-1) - knots)
        out = clipped + (hinges * slopes).mean(dim=-1)
        scale = self.expert_clip * (1.0 + slopes.mean(dim=-1)).clamp_min(1.0)
        return (out / scale).clamp(-self.expert_clip, self.expert_clip)

    def _experts(self, x: torch.Tensor, descriptors: torch.Tensor) -> torch.Tensor:
        mean = descriptors[..., 0]
        std = descriptors[..., 1].abs().clamp_min(1e-4)
        raw = x.clamp(-self.expert_clip, self.expert_clip) / self.expert_clip
        robust = self._robust_current(x) / self.expert_clip
        winsor_z = ((x - mean) / std).clamp(-self.expert_clip, self.expert_clip) / self.expert_clip
        rank_gaussian = self._rank_gaussian_current(x) / self.expert_clip
        piecewise = nn.functional.hardtanh(x / self.expert_clip, -1.0, 1.0)
        periodic = 0.5 * (torch.sin(math.pi * x) + torch.cos(2.0 * math.pi * x))
        monotone_spline = self._monotone_spline(x)
        return torch.stack([raw, robust, winsor_z, rank_gaussian, piecewise, periodic, monotone_spline], dim=-1)

    def _sparse_router_probs(self, logits: torch.Tensor) -> torch.Tensor:
        top_k = min(max(1, self.router_top_k), self.n_experts)
        if top_k >= self.n_experts:
            return torch.softmax(logits, dim=-1)
        top_values, top_indices = torch.topk(logits, k=top_k, dim=-1)
        sparse_logits = torch.full_like(logits, -torch.finfo(logits.dtype).max)
        sparse_logits.scatter_(-1, top_indices, top_values)
        return torch.softmax(sparse_logits, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim = x.shape
        x_float = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        descriptors = self._prefix_descriptors(x_float)
        logits = self.router(descriptors) + self.router_feature_bias.view(1, 1, 1, feature_dim, self.n_experts)
        router_probs = self._sparse_router_probs(logits)
        expert_values = self._experts(x_float, descriptors)
        weighted_values = router_probs * expert_values

        feature_tokens = torch.einsum("btsfe,efd->btsfd", weighted_values, self.weight)
        feature_tokens = feature_tokens + torch.einsum("btsfe,efd->btsfd", router_probs, self.bias)
        feature_tokens = feature_tokens + torch.einsum("btsfe,ed->btsfd", router_probs, self.transform_embed.weight)
        feature_idx = torch.arange(feature_dim, device=x.device)
        feature_tokens = feature_tokens + self.feature_embed(feature_idx).view(1, 1, 1, feature_dim, -1)
        family_idx = self.feature_family_idx.to(device=x.device)
        horizon_idx = self.feature_horizon_idx.to(device=x.device)
        feature_tokens = feature_tokens + self.family_embed(family_idx).view(1, 1, 1, feature_dim, -1)
        feature_tokens = feature_tokens + self.horizon_embed(horizon_idx).view(1, 1, 1, feature_dim, -1)
        feature_tokens = self.feature_norm(feature_tokens)
        self.last_router_probs = router_probs

        if self.feature_reduction == "mean":
            z = feature_tokens.mean(dim=3)
        elif self.feature_reduction == "attention":
            assert self.feature_score is not None
            weights = torch.softmax(self.feature_score(feature_tokens), dim=3)
            z = (weights * feature_tokens).sum(dim=3)
        else:
            assert self.feature_score is not None and self.mean_attention_gate is not None
            mean_z = feature_tokens.mean(dim=3)
            weights = torch.softmax(self.feature_score(feature_tokens), dim=3)
            attn_z = (weights * feature_tokens).sum(dim=3)
            z = mean_z + torch.sigmoid(self.mean_attention_gate) * (attn_z - mean_z)

        stock_idx = torch.arange(n_stocks, device=x.device)
        time_idx = torch.arange(seq_len, device=x.device)
        stock = self.stock_embed(stock_idx).view(1, 1, n_stocks, -1)
        time_emb = self.time_embed(time_idx).view(1, seq_len, 1, -1)
        z = z + stock + time_emb
        return self.dropout(self.norm(z))

    def router_regularization(self, smooth_weight: float, balance_weight: float, entropy_weight: float) -> torch.Tensor:
        probs = self.last_router_probs
        if probs is None:
            return self.weight.sum() * 0.0
        reg = probs.sum() * 0.0
        if smooth_weight > 0 and probs.size(1) > 1:
            reg = reg + smooth_weight * (probs[:, 1:] - probs[:, :-1]).square().mean()
        if balance_weight > 0:
            mean_probs = probs.mean(dim=(0, 1, 2, 3))
            target = torch.full_like(mean_probs, 1.0 / float(self.n_experts))
            reg = reg + balance_weight * (mean_probs - target).square().mean()
        if entropy_weight > 0:
            entropy = -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
            reg = reg + entropy_weight * entropy
        return reg

    @torch.no_grad()
    def router_usage(self) -> dict[str, float]:
        probs = self.last_router_probs
        if probs is None:
            return {}
        mean_probs = probs.float().mean(dim=(0, 1, 2, 3)).detach().cpu().numpy()
        top1 = probs.argmax(dim=-1)
        usage = []
        for idx in range(self.n_experts):
            usage.append(float((top1 == idx).float().mean().detach().cpu()))
        out: dict[str, float] = {}
        for idx, name in enumerate(self.EXPERTS):
            out[f"daft_prob_{name}"] = float(mean_probs[idx])
            out[f"daft_top1_{name}"] = usage[idx]
        return out


class DAFTHybridFeatureTokenizer(nn.Module):
    """Cell projection with a DAFT sparse-router residual branch."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
        feature_reduction: str,
        router_top_k: int,
        expert_clip: float,
        router_hidden: int,
        temporal_features: str,
    ):
        super().__init__()
        self.cell = CellTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout)
        self.daft = DAFTFeatureTokenizer(
            feature_dim,
            max_stocks,
            max_seq_len,
            d_model,
            dropout,
            feature_reduction,
            router_top_k,
            expert_clip,
            router_hidden,
            temporal_features,
        )
        self.gate = nn.Parameter(torch.tensor(-0.5))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.cell(x) + torch.sigmoid(self.gate) * self.daft(x))

    def router_regularization(self, smooth_weight: float, balance_weight: float, entropy_weight: float) -> torch.Tensor:
        return self.daft.router_regularization(smooth_weight, balance_weight, entropy_weight)

    @torch.no_grad()
    def router_usage(self) -> dict[str, float]:
        return self.daft.router_usage()


class ChannelFTFeatureTokenizer(nn.Module):
    """FT-style tokenizer that keeps temporal channels tied to their base feature."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
        feature_reduction: str,
        channels: int,
    ):
        super().__init__()
        if channels <= 0 or feature_dim % channels != 0:
            raise ValueError(f"feature_dim={feature_dim} is not divisible by channels={channels}")
        self.feature_reduction = feature_reduction
        self.channels = channels
        self.base_dim = feature_dim // channels
        self.weight = nn.Parameter(torch.empty(self.base_dim, channels, d_model))
        self.bias = nn.Parameter(torch.zeros(self.base_dim, channels, d_model))
        self.base_feature_embed = nn.Embedding(self.base_dim, d_model)
        self.channel_embed = nn.Embedding(channels, d_model)
        self.stock_embed = nn.Embedding(max_stocks, d_model)
        self.time_embed = nn.Embedding(max_seq_len, d_model)
        self.feature_norm = nn.LayerNorm(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.feature_score = (
            nn.Linear(d_model, 1, bias=False)
            if feature_reduction in {"attention", "mean_attention"}
            else None
        )
        self.mean_attention_gate = nn.Parameter(torch.tensor(-1.0)) if feature_reduction == "mean_attention" else None
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim = x.shape
        values = x.reshape(batch, seq_len, n_stocks, self.base_dim, self.channels)
        stock_idx = torch.arange(n_stocks, device=x.device)
        time_idx = torch.arange(seq_len, device=x.device)
        base_idx = torch.arange(self.base_dim, device=x.device)
        channel_idx = torch.arange(self.channels, device=x.device)
        stock = self.stock_embed(stock_idx).view(1, 1, n_stocks, -1)
        time_emb = self.time_embed(time_idx).view(1, seq_len, 1, -1)
        base = self.base_feature_embed(base_idx).view(1, 1, 1, self.base_dim, 1, -1)
        channel = self.channel_embed(channel_idx).view(1, 1, 1, 1, self.channels, -1)
        tokens = values.unsqueeze(-1) * self.weight.view(1, 1, 1, self.base_dim, self.channels, -1)
        tokens = tokens + self.bias.view(1, 1, 1, self.base_dim, self.channels, -1) + base + channel
        tokens = self.feature_norm(tokens)
        if self.feature_reduction == "mean":
            z = tokens.mean(dim=(3, 4))
        elif self.feature_reduction == "attention":
            assert self.feature_score is not None
            flat = tokens.reshape(batch, seq_len, n_stocks, self.base_dim * self.channels, -1)
            weights = torch.softmax(self.feature_score(flat), dim=3)
            z = (weights * flat).sum(dim=3)
        else:
            assert self.feature_score is not None and self.mean_attention_gate is not None
            flat = tokens.reshape(batch, seq_len, n_stocks, self.base_dim * self.channels, -1)
            mean_z = flat.mean(dim=3)
            weights = torch.softmax(self.feature_score(flat), dim=3)
            attn_z = (weights * flat).sum(dim=3)
            z = mean_z + torch.sigmoid(self.mean_attention_gate) * (attn_z - mean_z)
        z = z + stock + time_emb
        return self.dropout(self.norm(z))


class HybridFeatureTokenizer(nn.Module):
    """Baseline cell projection plus reduced FT-style feature tokens."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
        feature_reduction: str,
    ):
        super().__init__()
        self.cell = CellTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout)
        self.feature = FTFeatureTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction)
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.cell(x) + torch.sigmoid(self.gate) * self.feature(x))


class ChannelHybridFeatureTokenizer(nn.Module):
    """Baseline cell projection plus channel-aware FT-style feature tokens."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
        feature_reduction: str,
        channels: int,
    ):
        super().__init__()
        self.cell = CellTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout)
        self.feature = ChannelFTFeatureTokenizer(
            feature_dim,
            max_stocks,
            max_seq_len,
            d_model,
            dropout,
            feature_reduction,
            channels,
        )
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.cell(x) + torch.sigmoid(self.gate) * self.feature(x))


class FTResidualCellTokenizer(nn.Module):
    """FT-style tokenizer with a small learnable baseline cell residual."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
        feature_reduction: str,
    ):
        super().__init__()
        self.feature = FTFeatureTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction)
        self.cell = CellTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout)
        self.gate = nn.Parameter(torch.tensor(-2.0))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.feature(x) + torch.sigmoid(self.gate) * self.cell(x))


class MixedFTGatedTokenizer(nn.Module):
    """Cell projection blended with FT-style and MASTER-like gated feature views."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
        feature_reduction: str,
    ):
        super().__init__()
        self.cell = CellTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout)
        self.feature = FTFeatureTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction)
        self.gated = GatedCellTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout)
        self.ft_gate = nn.Parameter(torch.tensor(0.0))
        self.gated_gate = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.cell(x)
        z = z + torch.sigmoid(self.ft_gate) * self.feature(x)
        z = z + torch.sigmoid(self.gated_gate) * self.gated(x)
        return self.norm(z)


class FeatureTokenEmbedding(nn.Module):
    """Numeric feature tokenizer that preserves the feature axis (for tri-axial attention).

    Supports an optional aggregate cell/ft token and temporal patching (patch_len/stride > 1
    tokenises overlapping temporal windows instead of individual timesteps).
    """

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
        aggregate_token: str = "none",
        aggregate_reduction: str = "attention",
        temporal_patch_len: int = 1,
        temporal_patch_stride: int = 1,
    ):
        super().__init__()
        if aggregate_token not in {"none", "cell", "ft"}:
            raise ValueError(f"Unknown aggregate token mode: {aggregate_token}")
        if aggregate_reduction not in {"attention", "mean", "mean_attention"}:
            raise ValueError(f"Unknown aggregate reduction mode: {aggregate_reduction}")
        self.feature_dim = feature_dim
        self.aggregate_token = aggregate_token
        self.aggregate_reduction = aggregate_reduction
        self.temporal_patch_len = max(1, int(temporal_patch_len))
        self.temporal_patch_stride = max(1, int(temporal_patch_stride))
        self.patch_mode = self.temporal_patch_len > 1 or self.temporal_patch_stride > 1
        weight_shape = (
            (feature_dim, self.temporal_patch_len, d_model)
            if self.patch_mode
            else (feature_dim, d_model)
        )
        self.weight = nn.Parameter(torch.empty(*weight_shape))
        self.bias = nn.Parameter(torch.zeros(feature_dim, d_model))
        self.stock_embed = nn.Embedding(max_stocks, d_model)
        self.time_embed = nn.Embedding(max_seq_len, d_model)
        self.feature_embed = nn.Embedding(feature_dim + (1 if aggregate_token != "none" else 0), d_model)
        self.cell_proj = nn.Linear(feature_dim, d_model) if aggregate_token == "cell" else None
        self.aggregate_norm = nn.LayerNorm(d_model) if aggregate_token == "ft" else None
        self.aggregate_score = (
            nn.Linear(d_model, 1, bias=False)
            if aggregate_token == "ft" and aggregate_reduction in {"attention", "mean_attention"}
            else None
        )
        self.aggregate_mean_attention_gate = (
            nn.Parameter(torch.tensor(-1.0))
            if aggregate_token == "ft" and aggregate_reduction == "mean_attention"
            else None
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.weight)

    def _aggregate_ft_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        assert self.aggregate_norm is not None
        tokens = self.aggregate_norm(tokens)
        if self.aggregate_reduction == "mean":
            return tokens.mean(dim=3)
        assert self.aggregate_score is not None
        weights = torch.softmax(self.aggregate_score(tokens), dim=3)
        attn = (weights * tokens).sum(dim=3)
        if self.aggregate_reduction == "attention":
            return attn
        assert self.aggregate_mean_attention_gate is not None
        mean = tokens.mean(dim=3)
        return mean + torch.sigmoid(self.aggregate_mean_attention_gate) * (attn - mean)

    def _temporal_patches(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len < self.temporal_patch_len:
            pad_len = self.temporal_patch_len - seq_len
            prefix = x[:, :1].expand(-1, pad_len, -1, -1)
            x = torch.cat([prefix, x], dim=1)
        return x.unfold(dimension=1, size=self.temporal_patch_len, step=self.temporal_patch_stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim = x.shape
        if feature_dim != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} features, got {feature_dim}")
        if self.patch_mode:
            patches = self._temporal_patches(x)
            seq_len = patches.size(1)
            token_values = torch.einsum("btsfl,fld->btsfd", patches, self.weight)
            cell_values = patches.mean(dim=-1)
        else:
            token_values = x.unsqueeze(-1) * self.weight.view(1, 1, 1, feature_dim, -1)
            cell_values = x
        stock_idx = torch.arange(n_stocks, device=x.device)
        time_idx = torch.arange(seq_len, device=x.device)
        feature_idx = torch.arange(feature_dim, device=x.device)
        stock = self.stock_embed(stock_idx).view(1, 1, n_stocks, 1, -1)
        time_emb = self.time_embed(time_idx).view(1, seq_len, 1, 1, -1)
        feature = self.feature_embed(feature_idx).view(1, 1, 1, feature_dim, -1)
        base_tokens = token_values + self.bias.view(1, 1, 1, feature_dim, -1)
        z = base_tokens + stock + time_emb + feature
        if self.aggregate_token == "cell":
            assert self.cell_proj is not None
            agg_feature = self.feature_embed(
                torch.full((1,), feature_dim, device=x.device, dtype=torch.long)
            ).view(1, 1, 1, 1, -1)
            agg = self.cell_proj(cell_values).unsqueeze(3) + stock + time_emb + agg_feature
            z = torch.cat([z, agg], dim=3)
        elif self.aggregate_token == "ft":
            agg_feature = self.feature_embed(
                torch.full((1,), feature_dim, device=x.device, dtype=torch.long)
            ).view(1, 1, 1, 1, -1)
            agg = self._aggregate_ft_tokens(base_tokens).unsqueeze(3) + stock + time_emb + agg_feature
            z = torch.cat([z, agg], dim=3)
        return self.dropout(self.norm(z))


class FlatMLPStockTokenizer(nn.Module):
    """Project each stock's full lookback window into one stock token."""

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_seq_len = max_seq_len
        input_dim = feature_dim * max_seq_len
        hidden = max(d_model, input_dim // 2)
        self.input_norm = nn.LayerNorm(input_dim)
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )
        self.stock_embed = nn.Embedding(max_stocks, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim = x.shape
        if feature_dim != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} features, got {feature_dim}")
        if seq_len != self.max_seq_len:
            raise ValueError(f"Expected sequence length {self.max_seq_len}, got {seq_len}")
        flat = x.permute(0, 2, 1, 3).reshape(batch, n_stocks, seq_len * feature_dim)
        stock_idx = torch.arange(n_stocks, device=x.device)
        z = self.proj(self.input_norm(flat)) + self.stock_embed(stock_idx).view(1, n_stocks, -1)
        return self.dropout(self.norm(z)).unsqueeze(1)


class FlatMLPTemporalPanelTokenizer(nn.Module):
    """Project each date's complete cross-sectional panel into one time token.

    Input ``(B, T, S, F)`` becomes ``(B, T, 1, D)``.  The singleton stock
    axis lets the existing temporal/stock axial blocks operate unchanged
    (stock attention is intentionally trivial for this ablation).
    """

    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        dropout: float,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_stocks = max_stocks
        input_dim = max_stocks * feature_dim
        hidden = max(d_model, input_dim // 2)
        self.input_norm = nn.LayerNorm(input_dim)
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )
        self.time_embed = nn.Embedding(max_seq_len, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_stocks, feature_dim = x.shape
        if feature_dim != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} features, got {feature_dim}")
        if n_stocks != self.max_stocks:
            raise ValueError(f"Expected {self.max_stocks} stocks, got {n_stocks}")
        flat = x.reshape(batch, seq_len, n_stocks * feature_dim)
        time_idx = torch.arange(seq_len, device=x.device)
        time = self.time_embed(time_idx).view(1, seq_len, -1)
        z = self.proj(self.input_norm(flat)) + time
        return self.dropout(self.norm(z)).unsqueeze(2)
