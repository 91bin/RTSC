"""Masked BCE, Student-t NLL, and P(X>0) helper."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

def masked_bce_with_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None,
) -> torch.Tensor:
    valid = mask.bool()
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return nn.functional.binary_cross_entropy_with_logits(
        logits[valid],
        labels[valid],
        pos_weight=pos_weight,
    )


def rank_mask_by_return(
    raw_y: torch.Tensor,
    mask: torch.Tensor,
    keep_pct: float,
) -> torch.Tensor:
    """Per-row (per-date) keep only cells whose raw_y rank is in the top-keep_pct
    or bottom-keep_pct fraction; drop the middle. Rows with too few valid cells
    are returned unmodified. keep_pct in (0, 0.5); 0.3 → keep 30% top + 30% bot,
    drop middle 40%.
    """
    if keep_pct <= 0.0 or keep_pct >= 0.5:
        return mask
    m = mask.bool()
    B, S = raw_y.shape
    n_valid = m.sum(dim=1)                                       # (B,)
    # Sort raw_y per row, pushing invalid cells to the end (+inf) so their
    # rank is always >= n_valid. Use stable sort so ties are deterministic.
    y_for_sort = torch.where(m, raw_y, torch.full_like(raw_y, float("inf")))
    sort_idx = torch.argsort(y_for_sort, dim=1, stable=True)     # (B, S)
    rank_val = torch.arange(S, device=raw_y.device).unsqueeze(0).expand(B, S)
    rank = torch.empty_like(sort_idx)
    rank.scatter_(1, sort_idx, rank_val)                         # rank of each cell within its row
    n_keep_each = torch.clamp((n_valid.float() * keep_pct).long(), min=1)  # (B,)
    is_bot = rank < n_keep_each.unsqueeze(1)
    is_top = rank >= (n_valid.long() - n_keep_each).unsqueeze(1)
    # Rows with too few valid cells (2*keep would leave nothing) → keep as-is.
    too_small = (n_valid < (2 * n_keep_each + 1)).unsqueeze(1)
    kept = m & (is_bot | is_top)
    return torch.where(too_small.expand_as(m), m, kept)


def masked_mse_return(
    pred: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Mean squared error over valid cells (mask=1). Target is raw return.

    Matches MASTER paper's loss (SequenceModel.loss_fn) but without their
    per-batch drop_extreme + zscore preprocessing — those live in the
    training loop when head_type='mse_return' if desired.
    """
    valid = mask.bool()
    if not bool(valid.any()):
        return pred.sum() * 0.0
    diff = pred[valid] - targets[valid]
    return (diff * diff).mean()


def masked_student_t_nll(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    nu: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    valid = mask.bool()
    if not bool(valid.any()):
        return (mu.sum() + sigma.sum() + nu.sum()) * 0.0
    dist = torch.distributions.StudentT(df=nu[valid], loc=mu[valid], scale=sigma[valid])
    return -dist.log_prob(targets[valid]).mean()


def student_t_prob_positive(
    mu: np.ndarray, sigma: np.ndarray, nu: np.ndarray
) -> np.ndarray:
    """P(X > 0) for X ~ StudentT(nu, mu, sigma). Uses scipy for eval-only paths."""
    from scipy.stats import t as student_t_dist

    # Symmetry: P(X > 0) = P((X - mu)/sigma > -mu/sigma) = F_t(mu/sigma; nu)
    return student_t_dist.cdf(mu / sigma, df=nu).astype(np.float32)


def supervised_contrastive_stock_loss(
    embeddings: torch.Tensor | None,
    labels: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
    max_tokens: int,
    mode: str = "global",
) -> torch.Tensor:
    """Supervised NT-Xent on pooled stock embeddings.

    Same-label anchors → positives, other-label same-day anchors → negatives.
    'daily' iterates rows (dates) and averages per-date global loss.
    """
    if embeddings is None:
        return labels.sum() * 0.0
    valid = mask.bool()
    if not bool(valid.any()):
        return embeddings.sum() * 0.0
    if mode == "daily":
        losses: list[torch.Tensor] = []
        per_row_max_tokens = max(2, int(max_tokens))
        for row_embeddings, row_labels, row_valid in zip(embeddings, labels, valid):
            if not bool(row_valid.any()):
                continue
            row_y = row_labels[row_valid] > 0.5
            if row_y.numel() < 3 or row_y.all() or (~row_y).all():
                continue
            row_loss = supervised_contrastive_stock_loss(
                row_embeddings.unsqueeze(0),
                row_labels.unsqueeze(0),
                row_valid.unsqueeze(0),
                temperature,
                per_row_max_tokens,
                mode="global",
            )
            losses.append(row_loss)
        if not losses:
            return embeddings.sum() * 0.0
        return torch.stack(losses).mean()
    if mode != "global":
        raise ValueError(f"Unknown contrastive mode: {mode}")
    z = embeddings[valid]
    y = labels[valid] > 0.5
    if z.size(0) < 3 or y.all() or (~y).all():
        return embeddings.sum() * 0.0
    max_tokens = max(2, int(max_tokens))
    if z.size(0) > max_tokens:
        perm = torch.randperm(z.size(0), device=z.device)[:max_tokens]
        z = z[perm]
        y = y[perm]
        if y.all() or (~y).all():
            return embeddings.sum() * 0.0
    z = nn.functional.normalize(z.float(), dim=-1)
    logits = z @ z.T / max(float(temperature), 1e-6)
    self_mask = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
    same_label = y[:, None].eq(y[None, :]) & ~self_mask
    usable = same_label.any(dim=1)
    if not bool(usable.any()):
        return embeddings.sum() * 0.0
    logits = logits.masked_fill(self_mask, -torch.finfo(logits.dtype).max)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    per_anchor = -(log_prob * same_label.float()).sum(dim=1) / same_label.float().sum(dim=1).clamp_min(1.0)
    return per_anchor[usable].mean().to(dtype=embeddings.dtype)


