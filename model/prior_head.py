"""MarketPriorResidual — MLP residual on logits/mu from history + market stats.

Restricted to the `mlp` mode used by the default configuration. Assumes no
regime_features augmentation (default) and single temporal channel
(`--temporal-features value`).
"""
from __future__ import annotations

import torch
from torch import nn


class MarketPriorResidual(nn.Module):
    """MLP that reads history label/return + market stats + current logit and
    emits a scalar residual added to the logit (or, for tNLL, to μ).

    Expected input shape: x is (B, T, S, F). Uses the last channels of x as
    history extras (label + optional return) — this only works if data was built
    with --history-extra-features {label, label_return}.

    Args:
      feature_dim: total feature dim (raw + history_extra_dim).
      history_extra_features: 'label' or 'label_return' (must match data build).
      hidden: MLP hidden width.
      dropout: MLP dropout.
      scale: fixed scale on the residual output (multiplied by runtime scale).
      history_window: how many trailing timesteps to average for stats.
      zero_init: zero the final layer so training starts as identity.
    """

    def __init__(
        self,
        feature_dim: int,
        history_extra_features: str,
        hidden: int,
        dropout: float,
        scale: float,
        history_window: int,
        zero_init: bool,
    ):
        super().__init__()
        if history_extra_features not in {"label", "label_return", "label_return_marketidx"}:
            raise ValueError(
                "MarketPriorResidual requires --history-extra-features to be label, label_return, "
                "or label_return_marketidx"
            )
        # We index features by their position in the last dim:
        #   label mode                 : label at (F - 1)
        #   label_return mode          : label at (F - 2), return at (F - 1)
        #   label_return_marketidx mode: label at (F - 3), return at (F - 2), midx at (F - 1)
        if history_extra_features == "label_return":
            self.label_idx = feature_dim - 2
            self.return_idx = feature_dim - 1
            self.market_idx_idx: int | None = None
        elif history_extra_features == "label_return_marketidx":
            self.label_idx = feature_dim - 3
            self.return_idx = feature_dim - 2
            self.market_idx_idx = feature_dim - 1
        else:
            self.label_idx = feature_dim - 1
            self.return_idx = None
            self.market_idx_idx = None
        if self.label_idx < 0:
            raise ValueError(
                f"MarketPriorResidual could not locate label channel (feature_dim={feature_dim})"
            )
        self.history_window = max(1, int(history_window))
        self.scale = float(scale)
        # Input feature count: 18 base + 3 extra when market_idx channel is available.
        # (midx_last, midx_mean, midx_slope stacked at the tail — see forward().)
        input_dim = 18 if self.market_idx_idx is None else 21
        hidden = max(1, int(hidden))
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        if zero_init:
            final = self.head[-1]
            assert isinstance(final, nn.Linear)
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
        # Multiplier is set at runtime by train loop (e.g., 0 when
        # train_positive_rate < args.market_prior_train_positive_rate_floor).
        self.runtime_scale = 1.0

    def _series_stats(self, values: torch.Tensor, idx: int) -> tuple[torch.Tensor, ...]:
        """values: (B, T, S). idx selects the appended channel already present."""
        series = values[..., idx]
        window = min(self.history_window, series.size(1))
        recent = series[:, -window:]
        last = series[:, -1]
        mean = recent.mean(dim=1)
        slope = last - recent[:, 0]
        market_last = last.mean(dim=1, keepdim=True).expand_as(last)
        market_mean = mean.mean(dim=1, keepdim=True).expand_as(last)
        market_slope = slope.mean(dim=1, keepdim=True).expand_as(last)
        return last, mean, slope, market_last, market_mean, market_slope

    def forward(self, x: torch.Tensor, base_output: torch.Tensor) -> torch.Tensor:
        """x: (B, T, S, F). base_output: (B, S) — logits (BCE) or μ (tNLL).

        Returns updated (B, S).
        """
        # Reduce x to (B, T, S) using the label channel; but we need to index by
        # feature axis. `values` is (B, T, S, F_with_extras).
        values = x  # (B, T, S, F)
        label_last, label_mean, label_slope, market_last, market_mean, market_slope = self._series_stats(
            values, self.label_idx,
        )
        if self.return_idx is None:
            ret_last = torch.zeros_like(label_last)
            ret_mean = torch.zeros_like(label_last)
            ret_market_last = torch.zeros_like(label_last)
            ret_market_mean = torch.zeros_like(label_last)
        else:
            ret_last, ret_mean, _rs, ret_market_last, ret_market_mean, _rms = self._series_stats(
                values, self.return_idx,
            )

        # Stats on the current base_output (shape B, S)
        logits = base_output
        logit_mean = logits.mean(dim=1, keepdim=True)
        centered = logits - logit_mean
        logit_std = logits.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        zscore = centered / logit_std
        prob = torch.sigmoid(logits)
        prob_mean = prob.mean(dim=1, keepdim=True)

        feature_list = [
            label_last,
            label_mean,
            label_slope,
            market_last,
            market_mean,
            market_slope,
            label_last * market_last,
            label_mean * market_mean,
            ret_last,
            ret_mean,
            ret_market_last,
            ret_market_mean,
            logits,
            prob,
            centered,
            zscore,
            logit_mean.expand_as(logits),
            prob_mean.expand_as(logits),
        ]
        # Optional market-index-return stats (extra 3 features) when history extras
        # include the market index channel (label_return_marketidx mode). The
        # market-index return is broadcast identically across all stocks per date,
        # so we just extract series stats and expand along S.
        if self.market_idx_idx is not None:
            midx_series = values[..., self.market_idx_idx]        # (B, T, S)
            midx_window = min(self.history_window, midx_series.size(1))
            midx_recent = midx_series[:, -midx_window:]
            midx_last = midx_series[:, -1]                        # (B, S)
            midx_mean = midx_recent.mean(dim=1)                   # (B, S)
            midx_slope = midx_last - midx_recent[:, 0]            # (B, S)
            feature_list.extend([midx_last, midx_mean, midx_slope])
        features = torch.stack(feature_list, dim=-1)
        features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        delta = self.head(features).squeeze(-1)
        return logits + (self.scale * self.runtime_scale) * delta
