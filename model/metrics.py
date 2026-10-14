"""Rank correlations, Sharpe/Sortino/MDD, portfolio metrics."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.sum() < 2:
        return float("nan")
    a = a[finite]
    b = b[finite]
    if np.nanstd(a) < 1e-12 or np.nanstd(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def safe_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.sum() < 2:
        return float("nan")
    ar = pd.Series(a[finite]).rank(method="average").to_numpy(dtype=np.float64)
    br = pd.Series(b[finite]).rank(method="average").to_numpy(dtype=np.float64)
    return safe_corr(ar, br)


def annualized_sharpe(returns: np.ndarray, annualization: float) -> float:
    returns = returns[np.isfinite(returns)]
    if len(returns) < 2 or returns.std(ddof=1) < 1e-12:
        return float("nan")
    return float(returns.mean() / returns.std(ddof=1) * math.sqrt(annualization))


def annualized_sortino(returns: np.ndarray, annualization: float) -> float:
    returns = returns[np.isfinite(returns)]
    downside = returns[returns < 0.0]
    if len(returns) < 2 or len(downside) < 2 or downside.std(ddof=1) < 1e-12:
        return float("nan")
    return float(returns.mean() / downside.std(ddof=1) * math.sqrt(annualization))


def max_drawdown_from_pnl(returns: np.ndarray) -> float:
    returns = returns[np.isfinite(returns)]
    if len(returns) == 0:
        return float("nan")
    pnl = np.cumsum(returns)
    peak = np.maximum.accumulate(pnl)
    drawdown = peak - pnl
    return float(drawdown.max(initial=0.0))


def ranking_portfolio_metrics(
    scores: np.ndarray,
    actual: np.ndarray,
    groups: np.ndarray,
    assets: np.ndarray,
    labels: np.ndarray | None,
    cost_bps: float,
    annualization: float,
    top_frac: float,
) -> dict[str, float]:
    order = np.lexsort((assets, groups))
    scores = scores[order]
    actual = actual[order]
    groups = groups[order]
    assets = assets[order]
    labels = labels[order] if labels is not None else (actual > 0).astype(np.int64)

    ic_values: list[float] = []
    rankic_values: list[float] = []
    precision_at_1: list[float] = []
    precision_at_5: list[float] = []
    precision_at_10: list[float] = []
    precision_at_10pct: list[float] = []
    long_short: list[float] = []
    adjusted: list[float] = []
    turnovers: list[float] = []
    previous_weights: dict[int, float] = {}
    cost_rate = cost_bps / 10000.0

    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        if len(idx) < 2:
            continue
        s = scores[idx].astype(np.float64)
        r = actual[idx].astype(np.float64)
        lab = labels[idx].astype(np.float64)
        asset = assets[idx].astype(np.int64)
        finite = np.isfinite(s) & np.isfinite(r)
        if finite.sum() < 2:
            continue
        s = s[finite]
        r = r[finite]
        lab = lab[finite]
        asset = asset[finite]
        ic_values.append(safe_corr(s, r))
        rankic_values.append(safe_rank_corr(s, r))
        desc = np.argsort(-s)
        for k, bucket in ((1, precision_at_1), (5, precision_at_5), (10, precision_at_10)):
            kk = min(k, len(desc))
            bucket.append(float(lab[desc[:kk]].mean()))
        pct_k = max(1, int(math.ceil(len(desc) * 0.10)))
        precision_at_10pct.append(float(lab[desc[:pct_k]].mean()))

        q = max(1, int(math.ceil(len(desc) * top_frac)))
        long_idx = desc[:q]
        short_idx = desc[-q:]
        raw_return = float(r[long_idx].mean() - r[short_idx].mean())
        weights = {int(asset[i]): 1.0 / q for i in long_idx}
        for i in short_idx:
            weights[int(asset[i])] = weights.get(int(asset[i]), 0.0) - 1.0 / q
        all_assets = set(weights) | set(previous_weights)
        turnover = 0.5 * sum(abs(weights.get(a, 0.0) - previous_weights.get(a, 0.0)) for a in all_assets)
        previous_weights = weights
        long_short.append(raw_return)
        turnovers.append(float(turnover))
        adjusted.append(raw_return - cost_rate * turnover)

    long_short_arr = np.asarray(long_short, dtype=np.float64)
    adjusted_arr = np.asarray(adjusted, dtype=np.float64)
    turnover_arr = np.asarray(turnovers, dtype=np.float64)
    return {
        "ic": float(np.nanmean(ic_values)) if ic_values else float("nan"),
        "rankic": float(np.nanmean(rankic_values)) if rankic_values else float("nan"),
        "precision_at_1": float(np.nanmean(precision_at_1)) if precision_at_1 else float("nan"),
        "precision_at_5": float(np.nanmean(precision_at_5)) if precision_at_5 else float("nan"),
        "precision_at_10": float(np.nanmean(precision_at_10)) if precision_at_10 else float("nan"),
        "precision_at_10pct": float(np.nanmean(precision_at_10pct)) if precision_at_10pct else float("nan"),
        "long_short_return": float(np.nanmean(long_short_arr)) if len(long_short_arr) else float("nan"),
        "long_short_sharpe": annualized_sharpe(long_short_arr, annualization),
        "sortino": annualized_sortino(adjusted_arr, annualization),
        "mdd": max_drawdown_from_pnl(adjusted_arr),
        "turnover": float(np.nanmean(turnover_arr)) if len(turnover_arr) else float("nan"),
        "turnover_adjusted_return": float(np.nanmean(adjusted_arr)) if len(adjusted_arr) else float("nan"),
        "cumulative_turnover_adjusted_return": float(np.nansum(adjusted_arr)) if len(adjusted_arr) else float("nan"),
        "ranking_groups": int(len(long_short_arr)),
    }


