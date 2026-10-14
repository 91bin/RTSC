"""StockTimeBackbone: dispatches to a tokenizer + stacked axial attention blocks."""
from __future__ import annotations

import math

import torch
from torch import nn

from attention import AttentionFFN, AxialStockBlock, StockOnlyBlock, TemporalOnlyBlock, TriAxialFeatureBlock
from features import (
    build_feature_attention_mask,
    feature_relation_matrix,
    relation_allowed_mask,
    temporal_feature_count,
)
from tokenizers import CellTokenizer
from tokenizers_alt import (
    ChannelFTFeatureTokenizer,
    ChannelHybridFeatureTokenizer,
    DAFTFeatureTokenizer,
    DAFTHybridFeatureTokenizer,
    FTFeatureTokenizer,
    FTResidualCellTokenizer,
    FeatureTokenEmbedding,
    FeatureTransformerHybridTokenizer,
    FeatureTransformerTokenizer,
    FlatMLPStockTokenizer,
    FlatMLPTemporalPanelTokenizer,
    GatedCellTokenizer,
    HybridFeatureTokenizer,
    MixedFTGatedTokenizer,
)


def layer_attention_axes(default_axes: str, schedule: str, n_layers: int) -> list[str]:
    """Parse an optional per-layer attention-axes schedule (CSV) into a list of len ``n_layers``."""
    pieces = [piece.strip() for piece in str(schedule).split(",") if piece.strip()]
    if not pieces:
        return [default_axes for _ in range(n_layers)]
    if len(pieces) == 1:
        return pieces * n_layers
    if len(pieces) != n_layers:
        raise ValueError("--attention-axes-schedule must contain one entry or exactly --layers entries")
    return pieces


class StockTimeBackbone(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        max_stocks: int,
        max_seq_len: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        ff_mult: int,
        dropout: float,
        pooling: str,
        attention_order: str,
        feature_tokenizer: str = "cell",
        feature_reduction: str = "attention",
        attention_axes: str = "tsf",
        temporal_features: str = "value",
        daft_router_top_k: int = 2,
        daft_expert_clip: float = 5.0,
        daft_router_hidden: int = 32,
        feature_attn_mask: torch.Tensor | None = None,
        stock_attn_mask: torch.Tensor | None = None,
        temporal_patch_len: int = 1,
        temporal_patch_stride: int = 1,
        attention_axes_schedule: str = "",
        axial_residual_gate_init: float = -4.0,
        attention_block_mode: str = "alternating",
    ):
        super().__init__()
        self.pooling = pooling
        self.attention_block_mode = attention_block_mode
        self.feature_tokenizer = feature_tokenizer
        self.feature_reduction = feature_reduction
        self.linear_axial_residual = feature_tokenizer == "ft_linear_axial_residual"
        self.temporal_panel = feature_tokenizer == "flat_mlp_temporal_panel"
        if feature_tokenizer == "dual_ft_hybrid":
            self.ft_tokenizer = FTFeatureTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction
            )
            self.hybrid_tokenizer = HybridFeatureTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction
            )
            self.ft_blocks = nn.ModuleList(
                [AxialStockBlock(d_model, n_heads, ff_mult, dropout, attention_order) for _ in range(n_layers)]
            )
            self.hybrid_blocks = nn.ModuleList(
                [AxialStockBlock(d_model, n_heads, ff_mult, dropout, attention_order) for _ in range(n_layers)]
            )
            self.branch_logits = nn.Parameter(torch.zeros(2))
            self.branch_norm = nn.LayerNorm(d_model)
            self.tokenizer = None
        elif feature_tokenizer == "dual_view_ft_hybrid":
            temporal_count = temporal_feature_count(temporal_features)
            if feature_dim % (2 * temporal_count) != 0:
                raise ValueError(
                    "dual_view_ft_hybrid expects standard_gaussian features before temporal expansion"
                )
            view_dim = feature_dim // 2
            self.view_dim = view_dim
            self.dual_temporal_count = temporal_count
            self.dual_raw_dim = view_dim // temporal_count
            self.gaussian_branch_seq_len = min(5, max_seq_len)
            self.ft_tokenizer = FTFeatureTokenizer(
                view_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction
            )
            self.hybrid_tokenizer = HybridFeatureTokenizer(
                view_dim, max_stocks, self.gaussian_branch_seq_len, d_model, dropout, feature_reduction
            )
            self.ft_blocks = nn.ModuleList(
                [AxialStockBlock(d_model, n_heads, ff_mult, dropout, attention_order) for _ in range(n_layers)]
            )
            self.hybrid_blocks = nn.ModuleList(
                [AxialStockBlock(d_model, n_heads, ff_mult, dropout, attention_order) for _ in range(n_layers)]
            )
            self.branch_proj = nn.Sequential(
                nn.LayerNorm(d_model * 2),
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            self.branch_norm = nn.LayerNorm(d_model)
            self.tokenizer = None
        elif feature_tokenizer == "cell":
            self.tokenizer = CellTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout)
        elif feature_tokenizer == "gated_cell":
            self.tokenizer = GatedCellTokenizer(feature_dim, max_stocks, max_seq_len, d_model, dropout)
        elif feature_tokenizer == "ft_linear":
            self.tokenizer = FTFeatureTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction
            )
        elif feature_tokenizer == "ft_linear_axial_residual":
            self.tokenizer = FTFeatureTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction
            )
        elif feature_tokenizer == "ft_hybrid":
            self.tokenizer = HybridFeatureTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction
            )
        elif feature_tokenizer == "ft_feature_transformer":
            self.tokenizer = FeatureTransformerTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, n_heads, ff_mult, dropout, feature_reduction
            )
        elif feature_tokenizer == "ft_feature_transformer_hybrid":
            self.tokenizer = FeatureTransformerHybridTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, n_heads, ff_mult, dropout, feature_reduction
            )
        elif feature_tokenizer == "daft":
            self.tokenizer = DAFTFeatureTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction,
                daft_router_top_k, daft_expert_clip, daft_router_hidden, temporal_features,
            )
        elif feature_tokenizer == "daft_hybrid":
            self.tokenizer = DAFTHybridFeatureTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction,
                daft_router_top_k, daft_expert_clip, daft_router_hidden, temporal_features,
            )
        elif feature_tokenizer == "channel_ft":
            self.tokenizer = ChannelFTFeatureTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction,
                temporal_feature_count(temporal_features),
            )
        elif feature_tokenizer == "channel_hybrid":
            self.tokenizer = ChannelHybridFeatureTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction,
                temporal_feature_count(temporal_features),
            )
        elif feature_tokenizer == "ft_residual_cell":
            self.tokenizer = FTResidualCellTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction
            )
        elif feature_tokenizer == "mixed_ft_gated":
            self.tokenizer = MixedFTGatedTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction
            )
        elif feature_tokenizer == "flat_mlp_stock":
            self.tokenizer = FlatMLPStockTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout
            )
        elif feature_tokenizer == "flat_mlp_temporal_panel":
            self.tokenizer = FlatMLPTemporalPanelTokenizer(
                feature_dim, max_stocks, max_seq_len, d_model, dropout
            )
        elif feature_tokenizer in {"ft_axial", "ft_axial_cell", "ft_axial_ftcell", "ft_axial_residual"}:
            aggregate_token = "cell" if feature_tokenizer == "ft_axial_cell" else "none"
            if feature_tokenizer == "ft_axial_ftcell":
                aggregate_token = "ft"
            if feature_tokenizer == "ft_axial_residual":
                aggregate_token = "cell"
            self.tokenizer = FeatureTokenEmbedding(
                feature_dim,
                max_stocks,
                max_seq_len,
                d_model,
                dropout,
                aggregate_token=aggregate_token,
                aggregate_reduction=feature_reduction,
                temporal_patch_len=temporal_patch_len,
                temporal_patch_stride=temporal_patch_stride,
            )
            if feature_tokenizer == "ft_axial_residual":
                self.residual_tokenizer = FTFeatureTokenizer(
                    feature_dim, max_stocks, max_seq_len, d_model, dropout, feature_reduction
                )
                self.residual_blocks = nn.ModuleList(
                    [AxialStockBlock(d_model, n_heads, ff_mult, dropout, attention_order) for _ in range(n_layers)]
                )
                self.axial_residual_gate = nn.Parameter(torch.tensor(float(axial_residual_gate_init)))
        else:
            raise ValueError(f"Unknown feature tokenizer: {feature_tokenizer}")

        if feature_tokenizer in {"dual_ft_hybrid", "dual_view_ft_hybrid"}:
            self.blocks = nn.ModuleList()
        elif feature_tokenizer in {"ft_axial", "ft_axial_cell", "ft_axial_ftcell", "ft_axial_residual"}:
            axis_schedule = layer_attention_axes(attention_axes, attention_axes_schedule, n_layers)
            self.blocks = nn.ModuleList(
                [TriAxialFeatureBlock(d_model, n_heads, ff_mult, dropout, axes) for axes in axis_schedule]
            )
        else:
            if attention_block_mode == "stacked":
                # N TemporalOnly then N StockOnly (or reversed under stock_first).
                # This tests whether "consolidate one axis fully before switching"
                # helps vs. the default interleaved schedule.
                first_ctor, second_ctor = (
                    (StockOnlyBlock, TemporalOnlyBlock)
                    if attention_order == "stock_first"
                    else (TemporalOnlyBlock, StockOnlyBlock)
                )
                self.blocks = nn.ModuleList(
                    [first_ctor(d_model, n_heads, ff_mult, dropout) for _ in range(n_layers)]
                    + [second_ctor(d_model, n_heads, ff_mult, dropout) for _ in range(n_layers)]
                )
            else:
                self.blocks = nn.ModuleList(
                    [AxialStockBlock(d_model, n_heads, ff_mult, dropout, attention_order) for _ in range(n_layers)]
                )
        self.feature_score = (
            nn.Linear(d_model, 1, bias=False)
            if feature_tokenizer == "ft_axial" and feature_reduction == "attention"
            else None
        )
        self.pool_query = nn.Linear(d_model, d_model, bias=False) if pooling == "attention" else None
        self.output_norm = nn.LayerNorm(d_model)
        if self.temporal_panel:
            self.panel_stock_embed = nn.Embedding(max_stocks, d_model)
            self.panel_decoder = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.panel_decoder_norm = nn.LayerNorm(d_model)
        if feature_attn_mask is not None and feature_tokenizer in {
            "ft_axial_cell",
            "ft_axial_ftcell",
            "ft_axial_residual",
            "ft_linear_axial_residual",
        }:
            feature_count = int(feature_attn_mask.size(0))
            extended_mask = feature_attn_mask.new_zeros((feature_count + 1, feature_count + 1))
            extended_mask[:feature_count, :feature_count] = feature_attn_mask
            feature_attn_mask = extended_mask
        if feature_attn_mask is None:
            self.register_buffer("feature_attn_mask", None, persistent=False)
        else:
            self.register_buffer("feature_attn_mask", feature_attn_mask, persistent=False)
        if stock_attn_mask is None:
            self.register_buffer("stock_attn_mask", None, persistent=False)
        else:
            self.register_buffer("stock_attn_mask", stock_attn_mask, persistent=False)
        if self.linear_axial_residual:
            with torch.random.fork_rng(devices=[]):
                self.tri_tokenizer = FeatureTokenEmbedding(
                    feature_dim,
                    max_stocks,
                    max_seq_len,
                    d_model,
                    dropout,
                    aggregate_token="cell",
                    aggregate_reduction=feature_reduction,
                    temporal_patch_len=temporal_patch_len,
                    temporal_patch_stride=temporal_patch_stride,
                )
                axis_schedule = layer_attention_axes(attention_axes, attention_axes_schedule, n_layers)
                self.tri_blocks = nn.ModuleList(
                    [TriAxialFeatureBlock(d_model, n_heads, ff_mult, dropout, axes) for axes in axis_schedule]
                )
                self.axial_residual_gate = nn.Parameter(torch.tensor(float(axial_residual_gate_init)))

    def _reduce_features(self, z: torch.Tensor) -> torch.Tensor:
        if self.feature_reduction == "mean":
            return z.mean(dim=3)
        assert self.feature_score is not None
        weights = torch.softmax(self.feature_score(z), dim=3)
        return (weights * z).sum(dim=3)

    def _pool_time(self, z: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            return z.mean(dim=1)
        if self.pooling == "last":
            return z[:, -1]
        assert self.pool_query is not None
        h = self.pool_query(z)
        query = h[:, -1].unsqueeze(1)
        scores = (h * query).sum(dim=-1) / math.sqrt(h.size(-1))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (weights * z).sum(dim=1)

    def _split_dual_views(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        view_shape = (*x.shape[:-1], self.dual_temporal_count, 2, self.dual_raw_dim)
        views = x.reshape(view_shape)
        standard_x = views[..., :, 0, :].reshape(*x.shape[:-1], self.view_dim)
        gaussian_x = views[..., :, 1, :].reshape(*x.shape[:-1], self.view_dim)
        return standard_x, gaussian_x

    def forward(self, x: torch.Tensor, return_tokens: bool = False):
        if self.feature_tokenizer == "dual_ft_hybrid":
            ft_z = self.ft_tokenizer(x)
            hybrid_z = self.hybrid_tokenizer(x)
            for block in self.ft_blocks:
                ft_z = block(ft_z)
            for block in self.hybrid_blocks:
                hybrid_z = block(hybrid_z)
            branch_weights = torch.softmax(self.branch_logits, dim=0)
            pooled = branch_weights[0] * self._pool_time(ft_z) + branch_weights[1] * self._pool_time(hybrid_z)
            out = self.output_norm(self.branch_norm(pooled))
            if return_tokens:
                return out, ft_z
            return out

        if self.feature_tokenizer == "dual_view_ft_hybrid":
            standard_x, gaussian_x = self._split_dual_views(x)
            gaussian_x = gaussian_x[:, -self.gaussian_branch_seq_len :]
            ft_z = self.ft_tokenizer(standard_x)
            hybrid_z = self.hybrid_tokenizer(gaussian_x)
            for block in self.ft_blocks:
                ft_z = block(ft_z)
            for block in self.hybrid_blocks:
                hybrid_z = block(hybrid_z)
            pooled = torch.cat([self._pool_time(ft_z), self._pool_time(hybrid_z)], dim=-1)
            out = self.output_norm(self.branch_norm(self.branch_proj(pooled)))
            if return_tokens:
                return out, ft_z
            return out

        z = self.tokenizer(x)
        tokens = z
        stock_attn_mask = self.stock_attn_mask
        if self.temporal_panel:
            stock_attn_mask = None
        if stock_attn_mask is not None:
            stock_attn_mask = stock_attn_mask.to(device=z.device, dtype=z.dtype)
        if self.linear_axial_residual:
            for block in self.blocks:
                z = block(z, stock_attn_mask)
            tri_z = self.tri_tokenizer(x)
            feature_attn_mask = self.feature_attn_mask
            if feature_attn_mask is not None:
                feature_attn_mask = feature_attn_mask.to(device=tri_z.device, dtype=tri_z.dtype)
            for block in self.tri_blocks:
                tri_z = block(tri_z, feature_attn_mask, stock_attn_mask)
            tri_z = tri_z[:, :, :, -1, :]
            pooled = self._pool_time(z) + torch.sigmoid(self.axial_residual_gate) * self._pool_time(tri_z)
            out = self.output_norm(pooled)
            if return_tokens:
                return out, tokens
            return out

        if self.feature_tokenizer in {"ft_axial", "ft_axial_cell", "ft_axial_ftcell", "ft_axial_residual"}:
            feature_attn_mask = self.feature_attn_mask
            if feature_attn_mask is not None:
                feature_attn_mask = feature_attn_mask.to(device=z.device, dtype=z.dtype)
            for block in self.blocks:
                z = block(z, feature_attn_mask, stock_attn_mask)
            if self.feature_tokenizer in {"ft_axial_cell", "ft_axial_ftcell", "ft_axial_residual"}:
                z = z[:, :, :, -1, :]
            else:
                z = self._reduce_features(z)
            if self.feature_tokenizer == "ft_axial_residual":
                residual_z = self.residual_tokenizer(x)
                for block in self.residual_blocks:
                    residual_z = block(residual_z, stock_attn_mask)
                pooled = self._pool_time(residual_z) + torch.sigmoid(self.axial_residual_gate) * self._pool_time(z)
                out = self.output_norm(pooled)
                if return_tokens:
                    return out, residual_z
                return out
        else:
            for block in self.blocks:
                z = block(z, stock_attn_mask)

        pooled = self._pool_time(z)
        out = self._finalize_pooled(pooled)
        if return_tokens:
            if self.feature_tokenizer in {"ft_axial", "ft_axial_cell", "ft_axial_ftcell", "ft_axial_residual"}:
                # Reduce the extra feature axis so LensAuxLoss (rank-4) can consume it.
                tokens = tokens.mean(dim=3)
            return out, tokens
        return out

    def forward_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run the block stack + pool + output_norm starting from tokenizer output.

        Only supports the standard (non-axial, non-dual) tokenizer path used by
        R1/R2 configs (ft_linear, cell, gated_cell, ...). Raises for tokenizers
        whose forward requires the raw input `x` again (dual / ft_axial*).
        """
        if self.feature_tokenizer in {
            "dual_ft_hybrid", "dual_view_ft_hybrid",
            "ft_axial", "ft_axial_cell", "ft_axial_ftcell", "ft_axial_residual",
            "ft_linear_axial_residual",
        }:
            raise NotImplementedError(
                f"forward_from_tokens not supported for tokenizer '{self.feature_tokenizer}'"
            )
        z = self.encode_from_tokens(tokens)
        return self.pool_from_hidden(z)

    def encode_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run the standard block stack and return pre-pooling hidden states."""
        stock_attn_mask = self.stock_attn_mask
        if self.temporal_panel:
            stock_attn_mask = None
        if stock_attn_mask is not None:
            stock_attn_mask = stock_attn_mask.to(device=tokens.device, dtype=tokens.dtype)
        z = tokens
        for block in self.blocks:
            z = block(z, stock_attn_mask)
        return z

    def pool_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """Pool encoded temporal hidden states and apply the output norm."""
        pooled = self._pool_time(hidden)
        return self._finalize_pooled(pooled)

    def _finalize_pooled(self, pooled: torch.Tensor) -> torch.Tensor:
        """Decode a pooled representation to one embedding per stock."""
        if self.temporal_panel:
            # The tokenizer has a singleton stock axis.  Condition the global
            # panel representation on a learned stock query so the shared
            # prediction head can still emit date-varying per-stock scores.
            global_state = pooled[:, 0]
            stock = self.panel_stock_embed.weight
            global_expanded = global_state.unsqueeze(1).expand(-1, stock.size(0), -1)
            stock_expanded = stock.unsqueeze(0).expand(global_state.size(0), -1, -1)
            pooled = self.panel_decoder(
                torch.cat([global_expanded, stock_expanded], dim=-1)
            )
            pooled = self.panel_decoder_norm(pooled)
        return self.output_norm(pooled)

    def forward_with_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pooled embeddings plus post-encoder/pre-pooling hidden states.

        This is intentionally limited to the standard tokenizer path used by
        the paper's ft_linear configuration.
        """
        if self.feature_tokenizer in {
            "dual_ft_hybrid", "dual_view_ft_hybrid",
            "ft_axial", "ft_axial_cell", "ft_axial_ftcell", "ft_axial_residual",
            "ft_linear_axial_residual",
        }:
            raise NotImplementedError(
                f"forward_with_hidden not supported for tokenizer '{self.feature_tokenizer}'"
            )
        tokens = self.tokenizer(x)
        hidden = self.encode_from_tokens(tokens)
        return self.pool_from_hidden(hidden), hidden

    def router_regularization(self, smooth_weight: float, balance_weight: float, entropy_weight: float) -> torch.Tensor:
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is not None and hasattr(tokenizer, "router_regularization"):
            return tokenizer.router_regularization(smooth_weight, balance_weight, entropy_weight)
        return self.output_norm.weight.sum() * 0.0

    @torch.no_grad()
    def router_usage(self) -> dict[str, float]:
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is not None and hasattr(tokenizer, "router_usage"):
            return tokenizer.router_usage()
        return {}
