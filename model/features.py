"""Feature preprocessing helpers (ACL18-style features, temporal derivatives, feature/stock relation matrices)."""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
import torch

from constants import ACL18_STYLE_FEATURE_COLS, PLACEHOLDER_CUTOFF

def add_acl18_style_features(df: pd.DataFrame) -> pd.DataFrame:
    required = {"datadate", "tic", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"acl18_style requires columns {required}, missing {missing}")
    df = df.sort_values(["tic", "datadate"]).reset_index(drop=True)
    close = df["close"]
    df["acl_open_close_pct"] = (df["open"] / close - 1.0) * 100.0
    df["acl_high_close_pct"] = (df["high"] / close - 1.0) * 100.0
    df["acl_low_close_pct"] = (df["low"] / close - 1.0) * 100.0
    grouped_close = df.groupby("tic")["close"]
    close_return = grouped_close.pct_change() * 100.0
    df["acl_close_return_pct"] = close_return
    df["acl_adj_close_return_pct"] = close_return
    for k in (5, 10, 15, 20, 25, 30):
        ma = grouped_close.transform(lambda x, kk=k: x.rolling(window=kk, min_periods=kk).mean())
        df[f"acl_ma{k}_disparity_pct"] = (ma / close - 1.0) * 100.0
    return df

def temporal_feature_count(mode: str) -> int:
    return {
        "value": 1,
        "delta": 1,
        "value_delta": 2,
        "value_delta_abs": 3,
        "value_pct": 2,
        "value_delta_pct": 3,
    }[mode]


def append_temporal_features_np(values: np.ndarray, mode: str, pct_clip: float) -> np.ndarray:
    if mode == "value":
        return values.astype(np.float32, copy=False)
    prev = np.concatenate([values[:, :1], values[:, :-1]], axis=1)
    delta = values - prev
    if mode == "delta":
        out = delta
    elif mode == "value_delta":
        out = np.concatenate([values, delta], axis=-1)
    elif mode == "value_delta_abs":
        out = np.concatenate([values, delta, np.abs(delta)], axis=-1)
    elif mode in {"value_pct", "value_delta_pct"}:
        pct = delta / np.maximum(np.abs(prev), 1e-6)
        if pct_clip > 0:
            pct = np.clip(pct, -pct_clip, pct_clip)
        out = np.concatenate([values, pct], axis=-1) if mode == "value_pct" else np.concatenate([values, delta, pct], axis=-1)
    else:
        raise ValueError(f"Unknown temporal feature mode: {mode}")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def make_temporal_features_torch(values: torch.Tensor, mode: str, pct_clip: float) -> torch.Tensor:
    x = values.unsqueeze(-1)
    if mode == "value":
        return x
    prev = torch.cat([values[:, :1], values[:, :-1]], dim=1)
    delta = values - prev
    if mode == "delta":
        out = delta.unsqueeze(-1)
    elif mode == "value_delta":
        out = torch.stack([values, delta], dim=-1)
    elif mode == "value_delta_abs":
        out = torch.stack([values, delta, delta.abs()], dim=-1)
    elif mode in {"value_pct", "value_delta_pct"}:
        pct = delta / prev.abs().clamp_min(1e-6)
        if pct_clip > 0:
            pct = pct.clamp(-pct_clip, pct_clip)
        out = torch.stack([values, pct], dim=-1) if mode == "value_pct" else torch.stack([values, delta, pct], dim=-1)
    else:
        raise ValueError(f"Unknown temporal feature mode: {mode}")
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def feature_relation_matrix(values: np.ndarray, mode: str, ridge: float) -> np.ndarray:
    flat = values.reshape(-1, values.shape[-1]).astype(np.float64, copy=False)
    flat = flat[np.isfinite(flat).all(axis=1)]
    feature_dim = values.shape[-1]
    if len(flat) < 2 or feature_dim < 2:
        return np.eye(feature_dim, dtype=np.float64)
    if mode == "corr":
        relation = np.abs(np.corrcoef(flat, rowvar=False))
    elif mode == "precision":
        cov = np.cov(flat, rowvar=False)
        scale = float(np.nanmean(np.diag(cov))) if cov.ndim == 2 else 1.0
        scale = scale if np.isfinite(scale) and scale > 1e-12 else 1.0
        precision = np.linalg.pinv(cov + np.eye(feature_dim) * ridge * scale)
        diag = np.sqrt(np.clip(np.diag(precision), 1e-12, None))
        relation = -precision / np.outer(diag, diag)
        np.fill_diagonal(relation, 1.0)
        relation = np.abs(relation)
    else:
        raise ValueError(f"Unknown feature mask mode: {mode}")
    relation = np.nan_to_num(relation, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(relation, 1.0)
    return relation


def stock_relation_matrix(values: np.ndarray, mode: str, ridge: float) -> np.ndarray:
    n_stocks = values.shape[2]
    if n_stocks < 2:
        return np.eye(n_stocks, dtype=np.float64)
    flat = values.transpose(0, 1, 3, 2).reshape(-1, n_stocks).astype(np.float64, copy=False)
    flat = flat[np.isfinite(flat).all(axis=1)]
    if len(flat) < 2:
        return np.eye(n_stocks, dtype=np.float64)
    if mode == "corr":
        relation = np.abs(np.corrcoef(flat, rowvar=False))
    elif mode == "covariance":
        relation = np.abs(np.cov(flat, rowvar=False))
    elif mode == "precision":
        cov = np.cov(flat, rowvar=False)
        scale = float(np.nanmean(np.diag(cov))) if cov.ndim == 2 else 1.0
        scale = scale if np.isfinite(scale) and scale > 1e-12 else 1.0
        precision = np.linalg.pinv(cov + np.eye(n_stocks) * ridge * scale)
        diag = np.sqrt(np.clip(np.diag(precision), 1e-12, None))
        relation = -precision / np.outer(diag, diag)
        np.fill_diagonal(relation, 1.0)
        relation = np.abs(relation)
    else:
        raise ValueError(f"Unknown stock mask mode: {mode}")
    relation = np.nan_to_num(relation, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(relation, 1.0)
    return relation


def relation_allowed_mask(relation: np.ndarray, keep_frac: float, threshold: float, top_k: int = 0) -> np.ndarray:
    item_count = relation.shape[0]
    allowed = np.eye(item_count, dtype=bool)
    if item_count <= 1:
        return allowed
    if top_k <= 0 and keep_frac >= 1.0 and threshold <= 0:
        return np.ones((item_count, item_count), dtype=bool)

    if top_k > 0 or keep_frac > 0:
        offdiag_count = item_count - 1
        if top_k > 0:
            keep_count = max(1, min(offdiag_count, int(top_k)))
        else:
            keep_count = max(1, min(offdiag_count, int(math.ceil(offdiag_count * keep_frac))))
        for i in range(item_count):
            candidates = np.argsort(-relation[i])
            candidates = [j for j in candidates if j != i]
            for j in candidates[:keep_count]:
                allowed[i, j] = True
    else:
        allowed |= relation >= threshold

    if threshold > 0:
        allowed &= relation >= threshold
        np.fill_diagonal(allowed, True)
    return allowed | allowed.T


FT_AXIAL_MASK_VARIANTS = {
    "ft_axial",
    "ft_axial_cell",
    "ft_axial_ftcell",
    "ft_axial_residual",
    "ft_linear_axial_residual",
    "ft_axial_late_residual",
    "flat_axial_late_residual",
    "value_full_axial_late_residual",
}


def build_feature_attention_mask(
    values: np.ndarray,
    args: argparse.Namespace,
) -> tuple[torch.Tensor | None, dict[str, object]]:
    mode = getattr(args, "feature_mask_mode", "none")
    keep_frac = float(getattr(args, "feature_mask_keep_frac", 1.0))
    top_k = int(getattr(args, "feature_mask_top_k", 0))
    threshold = float(getattr(args, "feature_mask_threshold", 0.0))
    ridge = float(getattr(args, "feature_mask_ridge", 1e-3))
    tokenizer = getattr(args, "feature_tokenizer", "cell")
    meta: dict[str, object] = {
        "feature_mask_mode": mode,
        "feature_mask_keep_frac": keep_frac,
        "feature_mask_top_k": top_k,
        "feature_mask_threshold": threshold,
    }
    if tokenizer not in FT_AXIAL_MASK_VARIANTS or mode == "none":
        meta.update({"feature_mask_density": 1.0, "feature_relation_mean": float("nan")})
        return None, meta
    relation = feature_relation_matrix(values, mode, ridge)
    allowed = relation_allowed_mask(relation, keep_frac, threshold, top_k)
    if not allowed.any(axis=1).all():
        np.fill_diagonal(allowed, True)
    attn_mask = np.where(allowed, 0.0, float("-inf")).astype(np.float32)
    meta.update(
        {
            "feature_mask_density": float(allowed.mean()),
            "feature_relation_mean": float(relation[~np.eye(relation.shape[0], dtype=bool)].mean())
            if relation.shape[0] > 1
            else float("nan"),
        }
    )
    return torch.from_numpy(attn_mask), meta


def build_stock_attention_mask(
    values: np.ndarray,
    args: argparse.Namespace,
) -> tuple[torch.Tensor | None, dict[str, object]]:
    mode = getattr(args, "stock_mask_mode", "none")
    keep_frac = float(getattr(args, "stock_mask_keep_frac", 1.0))
    top_k = int(getattr(args, "stock_mask_top_k", 0))
    threshold = float(getattr(args, "stock_mask_threshold", 0.0))
    ridge = float(getattr(args, "stock_mask_ridge", 1e-3))
    meta: dict[str, object] = {
        "stock_mask_mode": mode,
        "stock_mask_keep_frac": keep_frac,
        "stock_mask_top_k": top_k,
        "stock_mask_threshold": threshold,
    }
    if mode == "none":
        meta.update({"stock_mask_density": 1.0, "stock_relation_mean": float("nan")})
        return None, meta
    relation = stock_relation_matrix(values, mode, ridge)
    allowed = relation_allowed_mask(relation, keep_frac, threshold, top_k)
    if not allowed.any(axis=1).all():
        np.fill_diagonal(allowed, True)
    attn_mask = np.where(allowed, 0.0, float("-inf")).astype(np.float32)
    meta.update(
        {
            "stock_mask_density": float(allowed.mean()),
            "stock_relation_mean": float(relation[~np.eye(relation.shape[0], dtype=bool)].mean())
            if relation.shape[0] > 1
            else float("nan"),
        }
    )
    return torch.from_numpy(attn_mask), meta


