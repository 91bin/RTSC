"""Student-t head + BCE/tNLL classifier wrapping backbone with gate and optional aux loss."""
from __future__ import annotations

import argparse
import math

import torch
from torch import nn

from aux import LensAuxLoss
from backbone import StockTimeBackbone
from gate import MarketGate
from prior_head import MarketPriorResidual

class StudentTHead(nn.Module):
    """Per-cell Student-t head: emits (mu, sigma, nu) with sigma>0 and nu>2."""

    def __init__(
        self,
        d_model: int,
        dropout: float,
        nu_init: float = 30.0,
        sigma_min: float = 1e-4,
        nu_min_offset: float = 1e-4,
    ):
        super().__init__()
        hidden = max(1, d_model // 2)
        self.trunk = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, hidden),
            nn.GELU(),
        )
        self.proj = nn.Linear(hidden, 3)
        self.sigma_min = sigma_min
        self.nu_min_offset = nu_min_offset
        with torch.no_grad():
            self.proj.bias.zero_()
            nu_offset = max(nu_init - 2.0 - nu_min_offset, 1e-4)
            self.proj.bias[2] = math.log(math.expm1(nu_offset))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        raw = self.proj(h)
        mu = raw[..., 0]
        sigma = nn.functional.softplus(raw[..., 1]) + self.sigma_min
        nu = 2.0 + nn.functional.softplus(raw[..., 2]) + self.nu_min_offset
        return mu, sigma, nu


class StockDirectionClassifier(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        n_stocks: int,
        seq_len: int,
        args: argparse.Namespace,
        feature_attn_mask: torch.Tensor | None = None,
        stock_attn_mask: torch.Tensor | None = None,
    ):
        super().__init__()
        # Construct optional MarketPriorResidual BEFORE the backbone, wrapped in
        # `torch.random.fork_rng`, so that the backbone's initialization RNG
        # sequence is identical regardless of whether the market prior head is
        # enabled, and so that the prior head itself is initialized from the
        # seed state (not the post-backbone state). Ensures per-seed
        # reproducibility across configurations.
        market_prior_head_mode = getattr(args, "market_prior_head", "none")
        if market_prior_head_mode == "mlp":
            history_extras_mode = getattr(args, "history_extra_features", "none")
            if history_extras_mode not in {"label", "label_return", "label_return_marketidx"}:
                raise ValueError(
                    "--market-prior-head mlp requires --history-extra-features label, "
                    "label_return, or label_return_marketidx"
                )
            with torch.random.fork_rng(devices=[]):
                self.market_prior_head = MarketPriorResidual(
                    feature_dim=feature_dim,
                    history_extra_features=history_extras_mode,
                    hidden=int(getattr(args, "market_prior_hidden", 16)),
                    dropout=float(getattr(args, "dropout", 0.1)),
                    scale=float(getattr(args, "market_prior_scale", 1.0)),
                    history_window=int(getattr(args, "market_prior_history_window", 3)),
                    zero_init=bool(getattr(args, "market_prior_zero_init", True)),
                )
        else:
            self.market_prior_head = None

        # Optional: hide the last N feature channels from the backbone (they remain
        # available to the prior head via x_original). Used to expose only
        # unstandardized market-index extras to the prior head while keeping the
        # backbone blind to that duplicated column.
        self.backbone_drop_last_n = max(0, int(getattr(args, "backbone_drop_last_n_extras", 0)))
        if self.backbone_drop_last_n >= feature_dim:
            raise ValueError(
                f"--backbone-drop-last-n-extras={self.backbone_drop_last_n} must be < feature_dim={feature_dim}"
            )
        backbone_feature_dim = feature_dim - self.backbone_drop_last_n

        market_gate_mode = getattr(args, "market_gate", "none")
        if market_gate_mode == "mean_var":
            self.market_gate = MarketGate(
                feature_dim=backbone_feature_dim,
                beta=getattr(args, "market_gate_beta", 1.0),
            )
        else:
            self.market_gate = None
        self.backbone = StockTimeBackbone(
            feature_dim=backbone_feature_dim,
            max_stocks=n_stocks,
            max_seq_len=seq_len,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=args.layers,
            ff_mult=args.ff_mult,
            dropout=args.dropout,
            pooling=args.pooling,
            attention_order=args.attention_order,
            feature_tokenizer=getattr(args, "feature_tokenizer", "cell"),
            feature_reduction=getattr(args, "feature_reduction", "attention"),
            attention_axes=getattr(args, "attention_axes", "tsf"),
            temporal_features=getattr(args, "temporal_features", "value"),
            daft_router_top_k=getattr(args, "daft_router_top_k", 2),
            daft_expert_clip=getattr(args, "daft_expert_clip", 5.0),
            daft_router_hidden=getattr(args, "daft_router_hidden", 32),
            feature_attn_mask=feature_attn_mask,
            stock_attn_mask=stock_attn_mask,
            temporal_patch_len=getattr(args, "temporal_patch_len", 1),
            temporal_patch_stride=getattr(args, "temporal_patch_stride", 1),
            attention_axes_schedule=getattr(args, "attention_axes_schedule", ""),
            axial_residual_gate_init=getattr(args, "axial_residual_gate_init", -4.0),
            attention_block_mode=getattr(args, "attention_block_mode", "alternating"),
        )
        self.head_type = getattr(args, "head_type", "bce")
        if self.head_type in ("bce", "mse_return"):
            # Same architecture; only differs in loss/target and (for mse_return)
            # no sigmoid at eval time. Kept identical so bce↔mse_return checkpoints
            # are structurally compatible.
            hidden = max(1, args.d_model // 2)
            self.head = nn.Sequential(
                nn.LayerNorm(args.d_model),
                nn.Dropout(args.dropout),
                nn.Linear(args.d_model, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
        elif self.head_type == "t_nll":
            self.head = StudentTHead(
                d_model=args.d_model,
                dropout=args.dropout,
                nu_init=getattr(args, "t_nu_init", 30.0),
            )
        else:
            raise ValueError(f"Unknown head_type: {self.head_type}")

        aux_mode = getattr(args, "aux_lens_mode", "none")
        if aux_mode != "none":
            self.lens_aux = LensAuxLoss(
                d_model=args.d_model,
                feature_dim=backbone_feature_dim,
                mode=aux_mode,
                noise_std=getattr(args, "lens_noise_std", 0.05),
                n_negs=getattr(args, "lens_n_negs", 4),
                temperature=getattr(args, "lens_temperature", 0.1),
                lambda_nce=getattr(args, "lens_lambda_nce", 0.1),
                lambda_recon=getattr(args, "lens_lambda_recon", 0.1),
                triplet_margin=getattr(args, "lens_triplet_margin", 0.2),
                view_feature_dropout=getattr(args, "lens_view_feature_dropout", 0.0),
                view_time_mask_prob=getattr(args, "lens_view_time_mask_prob", 0.0),
                return_distance_threshold=getattr(args, "sup_return_distance_threshold", 1.0),
                noise_distribution=getattr(args, "lens_noise_distribution", "gaussian"),
                noise_nu=getattr(args, "lens_noise_nu", 4.0),
                neg_selection=getattr(args, "lens_neg_selection", "same_date_binary"),
                neg_nu=getattr(args, "lens_neg_nu", 4.0),
                neg_scale=getattr(args, "lens_neg_scale", 1.0),
                neg_p_threshold=getattr(args, "lens_neg_p_threshold", 0.05),
                pos_selection=getattr(args, "lens_pos_selection", "noise_view"),
                pos_nu=getattr(args, "lens_pos_nu", 4.0),
                pos_scale=getattr(args, "lens_pos_scale", 1.0),
                pos_p_threshold=getattr(args, "lens_pos_p_threshold", 0.1),
                lambda_adaptive=bool(getattr(args, "lens_lambda_adaptive", False)),
                noise_location=str(getattr(args, "lens_noise_location", "input")),
            )
        else:
            self.lens_aux = None
        # Two-stage: set by trainer to skip aux in stage 2 (avoid extra backbone
        # forward when the aux gradient can't flow through a frozen backbone).
        self.suspend_aux = False

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        norm_return: torch.Tensor | None = None,
    ):
        x_original = x  # kept for market_prior_head which reads history extras
        if self.backbone_drop_last_n > 0:
            x = x[..., : -self.backbone_drop_last_n]
        if self.market_gate is not None:
            x = self.market_gate(x)
        aux_total, aux_breakdown = None, {}
        positive_embeddings = None

        deep_modes = {"sup_triplet", "sup_infonce", "dist_triplet", "dist_infonce"}
        aux_active = self.lens_aux is not None and self.training and not self.suspend_aux
        if aux_active and self.lens_aux.mode in deep_modes:
            mode = self.lens_aux.mode
            if mode in ("sup_triplet", "sup_infonce") and (y is None or mask is None):
                raise ValueError(f"{mode} aux mode requires y and mask")
            if mode in ("dist_triplet", "dist_infonce") and (norm_return is None or mask is None):
                raise ValueError(f"{mode} aux mode requires norm_return and mask")
            if self.lens_aux.noise_location == "token":
                embeddings, tokens = self.backbone(x, return_tokens=True)
                tokens_pos = self.lens_aux.augment_tokens(tokens)
                positive_embeddings = self.backbone.forward_from_tokens(tokens_pos)
            elif self.lens_aux.noise_location == "hidden_prepool":
                embeddings, hidden = self.backbone.forward_with_hidden(x)
                hidden_pos = self.lens_aux.augment_hidden(hidden)
                positive_embeddings = self.backbone.pool_from_hidden(hidden_pos)
            else:
                embeddings = self.backbone(x)
                positive_x_original = self.lens_aux.augment_view(x_original)
                x_pos = positive_x_original
                if self.backbone_drop_last_n > 0:
                    x_pos = x_pos[..., : -self.backbone_drop_last_n]
                if self.market_gate is not None:
                    x_pos = self.market_gate(x_pos)
                positive_embeddings = self.backbone(x_pos)
            if mode == "sup_triplet":
                aux_total, aux_breakdown = self.lens_aux.compute_supervised_triplet(
                    embeddings, positive_embeddings, y, mask
                )
            elif mode == "sup_infonce":
                aux_total, aux_breakdown = self.lens_aux.compute_supervised_infonce(
                    embeddings, positive_embeddings, y, mask
                )
            elif mode == "dist_triplet":
                aux_total, aux_breakdown = self.lens_aux.compute_distance_triplet(
                    embeddings, positive_embeddings, norm_return, mask
                )
            else:  # dist_infonce
                aux_total, aux_breakdown = self.lens_aux.compute_distance_infonce(
                    embeddings, positive_embeddings, norm_return, mask
                )
            aux_total = self.lens_aux.lambda_nce * aux_total
        else:
            tokenizer = getattr(self.backbone, "tokenizer", None)
            if aux_active and tokenizer is not None:
                embeddings, tokens = self.backbone(x, return_tokens=True)
                aux_total, aux_breakdown = self.lens_aux(x, tokenizer, tokens)
            else:
                embeddings = self.backbone(x)

        # Expose pooled stock embeddings for optional supervised-contrastive aux.
        self.last_stock_embeddings = embeddings

        if self.head_type in ("bce", "mse_return"):
            main = self.head(embeddings).squeeze(-1)
            if self.market_prior_head is not None:
                main = self.market_prior_head(x_original, main)
        else:
            mu, sigma, nu = self.head(embeddings)
            if self.market_prior_head is not None:
                mu = self.market_prior_head(x_original, mu)
            main = (mu, sigma, nu)
        return main, aux_total, aux_breakdown
