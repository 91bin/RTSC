#!/usr/bin/env python3
"""Run paper MASTER (Li et al., AAAI 2024) on our 6 DTML benchmark datasets.

Model: uses the exact architecture from `baseline/model/MASTER/master.py` —
Gate → Linear(d_feat→d_model) → PositionalEncoding → TAttention (intra-stock
temporal) → SAttention (inter-stock cross-sectional) → TemporalAttention
(query = last time-step) → Linear(d_model→1). Same as paper §3.2–3.4.

Adaptation notes vs paper CSI300/CSI800 setup:
- Paper features: 158 Alpha158 factors + 63 market info. Our features: 11
  ACL18-style basic features + 11 synthesized market info (from index.csv).
- Paper T=8, prediction interval=5. Qlib LABEL0 (per workflow_config yaml
  line 25): `Ref($close, -5) / Ref($close, -1) - 1` → forward return =
  close[d+5]/close[d+1] - 1, meaning buy at day d+1's close and sell at
  day d+5's close (4 trading days of holding, referenced against date d+5
  hence "5-day interval"). We match exactly.
- Paper preprocessing (drop_extreme 2.5% + per-day zscore) + MSE loss + Adam
  lr=1e-5 + grad_clip_value=3.0 + train_stop_loss_thred=0.95: all matched.
- d_model=256, t_nhead=4, s_nhead=2, dropout=0.5, beta=5 (CSI300-scale).

Market info per date (Option A: rolling stats of market index, from index.csv
/ SNP.csv / SPY.csv, per paper's structure):
  m[0]        = index return at date d
  for k in [5, 10, 20, 30, 60]:
      m += [mean(returns[d-k+1:d+1]), std(returns[d-k+1:d+1])]
  → 1 + 5*2 = 11-dim vector, shared across all stocks on that date.

Output: one npz per (dataset, seed) with keys {prob, mask, raw_y} — same
format as dtml_real_runner so portfolio_from_predictions can consume it.
`prob` holds the model's predicted return (higher = long).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[2]
# Import the paper MASTER class as-is.
sys.path.insert(0, str(ROOT / "baseline" / "model" / "MASTER"))
# Add the FTTCL package root so DTML_STOCK_EXCLUDE + DTML_LEADING_TRIM can
# be imported inside load_panel(). Without this, cleanup silently defaults
# to no-op (docker exec has no PYTHONPATH set).
sys.path.insert(0, str(ROOT / "model"))
from master import MASTER  # noqa: E402  (uses base_model.SequenceModel — we skip that)


DATA_ROOT = Path("/data/cl_stock")
PLACEHOLDER_CUTOFF = -123320.0

# Panel + index path config (matches dtml_real_runner.py).
PANEL_CFG = {
    "ACL18":   {"panel": "ACL18/price/ourpped",  "dates": "ACL18/price/trading_dates.csv",
                "index": "ACL18/price/ourpped/SNP.csv",
                "split": ("2014-01-02", "2015-08-03", "2015-10-01")},
    "KDD17":   {"panel": "KDD17/ourpped",         "dates": "KDD17/trading_dates.csv",
                "index": "KDD17/ourpped/SPY.csv",
                "split": ("2007-01-03", "2015-01-02", "2016-01-04")},
    "NDX100":  {"panel": "NDX100/ourpped",        "dates": "NDX100/trading_dates.csv",
                "index": "NDX100/index.csv",     "split": None},
    "CSI300":  {"panel": "CSI300/ourpped",        "dates": "CSI300/trading_dates.csv",
                "index": "CSI300/index.csv",     "split": None},
    "NI225":   {"panel": "NI225/ourpped",         "dates": "NI225/trading_dates.csv",
                "index": "NI225/index.csv",      "split": None},
    "FTSE100": {"panel": "FTSE100/ourpped",       "dates": "FTSE100/trading_dates.csv",
                "index": "FTSE100/index.csv",    "split": None},
}


def load_panel(name: str, horizon: int = 5, max_stocks: int = 300):
    # Import cleanup constants lazily (env may not have FTTCL on pythonpath).
    try:
        from constants import DTML_STOCK_EXCLUDE, DTML_LEADING_TRIM
    except Exception:
        DTML_STOCK_EXCLUDE, DTML_LEADING_TRIM = {}, {}

    cfg = PANEL_CFG[name]
    dates = pd.read_csv(DATA_ROOT / cfg["dates"], header=None)[0].astype(str).tolist()
    files = sorted((DATA_ROOT / cfg["panel"]).glob("*.csv"))
    excluded = DTML_STOCK_EXCLUDE.get(name, set())
    if excluded:
        files = [f for f in files if f.stem not in excluded]
    arrays = [pd.read_csv(p, header=None).to_numpy(dtype=np.float32) for p in files]
    # index price series (last column)
    idx_arr = pd.read_csv(DATA_ROOT / cfg["index"], header=None).to_numpy(dtype=np.float64)
    idx_close = idx_arr[:, -1]
    feat_dim = arrays[0].shape[1] - 2  # last 2 cols = label, close
    if cfg["split"]:
        d2i = {d: i for i, d in enumerate(dates)}
        for d in cfg["split"]:
            if d not in d2i:
                raise ValueError(f"{name}: split date {d} missing")
        tr_i, va_i, te_i = (d2i[d] for d in cfg["split"])
    else:
        n = len(dates)
        tr_i, va_i, te_i = 0, int(n * 0.8), int(n * 0.9)
    trim = DTML_LEADING_TRIM.get(name, 0)
    if trim > 0:
        arrays = [a[trim:] for a in arrays]
        idx_close = idx_close[trim:]
        dates = dates[trim:]
        tr_i = max(0, tr_i - trim)
        va_i = max(0, va_i - trim)
        te_i = max(0, te_i - trim)
    return dates, files, arrays, idx_close, feat_dim, tr_i, va_i, te_i


def load_nasdaq_top_175_panel(args, horizon: int = 10):
    """Load NASDAQ_TOP_175 (Compustat pkl) and return the same tuple as load_panel().

    Applies (in order): exchange filter, marketcap auto-compute, PIT top-N ticker
    selection by --marketcap-ranking-date, date range filter,
    11 ACL18-style price / MA disparity features, sign(future h-day return) label.
    Market index is a per-date mean-of-tickers proxy (same as _load_custom_usa_panel).
    """
    import pickle
    pkl_path = DATA_ROOT / "custom_usa" / "price_US.pkl"
    with pkl_path.open("rb") as f:
        bundle = pickle.load(f)
    if isinstance(bundle, pd.DataFrame):
        df = bundle
    elif isinstance(bundle, dict) and "data" in bundle:
        df = bundle["data"]
    else:
        raise ValueError(
            f"{pkl_path}: expected DataFrame or dict with 'data' key, got {type(bundle).__name__}"
        )

    if not pd.api.types.is_datetime64_any_dtype(df["datadate"]):
        df = df.copy()
        df["datadate"] = pd.to_datetime(df["datadate"])

    # Auto-compute marketcap if missing.
    if "marketcap" not in df.columns and {"cshoc", "prccd"}.issubset(df.columns):
        df = df.copy()
        df["marketcap"] = df["cshoc"] * df["prccd"]

    # Exchange filter.
    exchange_filter = getattr(args, "exchange_filter", None)
    if exchange_filter and "exchg" in df.columns:
        df = df[df["exchg"].isin(exchange_filter)]

    # PIT top-N ticker selection.
    mc_ranking_date = getattr(args, "marketcap_ranking_date", None)
    max_stocks = int(getattr(args, "dtml_max_stocks", 0) or 0)
    if mc_ranking_date:
        if "marketcap" not in df.columns:
            raise ValueError(f"{pkl_path}: marketcap column required for --marketcap-ranking-date")
        ranking_ts = pd.Timestamp(mc_ranking_date)
        n_pick = max_stocks if max_stocks > 0 else 10**9
        df_mc = df.loc[df["datadate"] <= ranking_ts, ["tic", "datadate", "marketcap"]].copy()
        df_mc = df_mc.dropna(subset=["marketcap"])
        df_mc = df_mc[df_mc["marketcap"] > 0]
        df_mc = df_mc.sort_values("datadate").groupby("tic", as_index=False)["marketcap"].last()
        df_mc = df_mc.sort_values("marketcap", ascending=False).head(n_pick)
        pit_tickers = df_mc["tic"].tolist()
        if not pit_tickers:
            raise ValueError(f"{pkl_path}: no tickers with positive marketcap <= {mc_ranking_date}")
        df = df[df["tic"].isin(pit_tickers)]

    # Date filter.
    data_start_date = getattr(args, "data_start_date", None)
    data_end_date = getattr(args, "data_end_date", None)
    if data_start_date:
        df = df[df["datadate"] >= pd.Timestamp(data_start_date)]
    if data_end_date:
        df = df[df["datadate"] < pd.Timestamp(data_end_date)]

    # 11 ACL18-style price / MA disparity features.
    raw_needed = ["prccd", "prcod", "prchd", "prcld", "ajexdi"]
    missing = set(["datadate", "tic", *raw_needed]) - set(df.columns)
    if missing:
        raise ValueError(f"{pkl_path}: missing Compustat columns {sorted(missing)}")
    df = df[["datadate", "tic", *raw_needed]].copy()
    df = df.sort_values(["tic", "datadate"]).reset_index(drop=True)
    df["close"] = df["prccd"] / df["ajexdi"]
    df["high"]  = df["prchd"] / df["ajexdi"]
    df["low"]   = df["prcld"] / df["ajexdi"]
    df["open"]  = df["prcod"] / df["ajexdi"]
    df["open"]  = df["open"].fillna(df.groupby("tic")["close"].shift(1))
    close = df["close"]
    df["acl_open_close_pct"]   = (df["open"] / close - 1.0) * 100.0
    df["acl_high_close_pct"]   = (df["high"] / close - 1.0) * 100.0
    df["acl_low_close_pct"]    = (df["low"]  / close - 1.0) * 100.0
    grouped = df.groupby("tic")["close"]
    ret = grouped.pct_change() * 100.0
    df["acl_close_return_pct"] = ret
    df["acl_adj_close_return_pct"] = ret
    for k in (5, 10, 15, 20, 25, 30):
        ma = grouped.transform(lambda x, kk=k: x.rolling(window=kk, min_periods=kk).mean())
        df[f"acl_ma{k}_disparity_pct"] = (ma / close - 1.0) * 100.0
    feat_cols = [
        "acl_open_close_pct","acl_high_close_pct","acl_low_close_pct",
        "acl_close_return_pct","acl_adj_close_return_pct",
        "acl_ma5_disparity_pct","acl_ma10_disparity_pct","acl_ma15_disparity_pct",
        "acl_ma20_disparity_pct","acl_ma25_disparity_pct","acl_ma30_disparity_pct",
    ]

    # Label: sign(future h-day return) — the master MSE loss uses raw forward return
    # from close prices anyway (via gather_test_windows), so the stored label is
    # only used for reference. Keep the same convention as _load_custom_usa_panel.
    df["_future_ret"] = df.groupby("tic")["close"].shift(-horizon) / df["close"] - 1.0
    label_col = "_future_ret"

    tickers = sorted(df["tic"].unique().tolist())
    if not tickers:
        raise ValueError(f"{pkl_path}: no tickers after filters")
    dates = sorted(df["datadate"].unique().tolist())
    date_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]

    pivot = df.pivot_table(
        index="datadate", columns="tic", values=feat_cols + [label_col, "close"],
        aggfunc="last", observed=False,
    ).reindex(index=dates)

    def wide(col: str) -> np.ndarray:
        return pivot[col].reindex(columns=tickers).to_numpy(dtype=np.float32)

    feat_wides = [wide(c) for c in feat_cols]
    label_wide = wide(label_col)
    close_wide = wide("close")
    sign_label = np.where(
        np.isfinite(label_wide) & (np.abs(label_wide) > 1e-8),
        np.sign(label_wide),
        0.0,
    ).astype(np.float32)
    stacked = np.stack([*feat_wides, sign_label, close_wide], axis=-1)
    stacked = np.where(np.isfinite(stacked), stacked, PLACEHOLDER_CUTOFF - 1.0).astype(np.float32)
    arrays = [stacked[:, j, :] for j in range(len(tickers))]
    feat_dim = len(feat_cols)

    # Proxy market index = per-date mean-of-close.
    close_wide_finite = np.where(np.isfinite(close_wide), close_wide, np.nan)
    idx_close = np.nanmean(close_wide_finite, axis=1).astype(np.float64)
    for i in range(1, len(idx_close)):
        if not np.isfinite(idx_close[i]):
            idx_close[i] = idx_close[i-1] if np.isfinite(idx_close[i-1]) else 1.0
    if not np.isfinite(idx_close[0]):
        idx_close[0] = 1.0

    # Split indices from val_start / test_start dates.
    tr_i = 0
    val_start = getattr(args, "val_start_date", None)
    test_start = getattr(args, "test_start_date", None)
    if not val_start or not test_start:
        raise ValueError("NASDAQ_TOP_175 requires --val-start-date and --test-start-date")
    val_ts = pd.Timestamp(val_start)
    test_ts = pd.Timestamp(test_start)
    va_i = next((i for i, d in enumerate(dates) if pd.Timestamp(d) >= val_ts), len(dates))
    te_i = next((i for i, d in enumerate(dates) if pd.Timestamp(d) >= test_ts), len(dates))
    if not (tr_i < va_i < te_i < len(dates)):
        raise ValueError(
            f"NASDAQ_TOP_175: invalid split indices tr_i={tr_i} va_i={va_i} te_i={te_i} n_dates={len(dates)}"
        )
    files = tickers
    return date_strs, files, arrays, idx_close, feat_dim, tr_i, va_i, te_i


def build_market_info(idx_close: np.ndarray, T_full: int) -> np.ndarray:
    """Compute paper-style market info per date (Option A).

    Returns (T_full, 11) array. Rows before enough history are NaN.
    """
    T_idx = len(idx_close)
    # Align: assume idx_close covers the same trading days (last T_full).
    # If lengths differ we take the tail.
    if T_idx >= T_full:
        idx_close = idx_close[-T_full:]
    else:
        # left-pad with NaN
        pad = np.full(T_full - T_idx, np.nan)
        idx_close = np.concatenate([pad, idx_close])
    # returns[d] = close[d] / close[d-1] - 1
    ret = np.full(T_full, np.nan)
    ret[1:] = idx_close[1:] / np.where(idx_close[:-1] > 0, idx_close[:-1], np.nan) - 1.0

    out = np.full((T_full, 11), np.nan, dtype=np.float32)
    out[:, 0] = ret
    col = 1
    for k in (5, 10, 20, 30, 60):
        # rolling mean/std of `ret` over trailing k days (inclusive of day d)
        s = pd.Series(ret)
        mean = s.rolling(window=k, min_periods=k).mean().to_numpy(dtype=np.float32)
        std = s.rolling(window=k, min_periods=k).std(ddof=1).to_numpy(dtype=np.float32)
        out[:, col] = mean; col += 1
        out[:, col] = std;  col += 1
    return out


def gather_test_windows(arrays, market: np.ndarray, feat_dim: int, T: int,
                         horizon: int, split_start: int, split_end: int):
    """Return list of (date_idx, X, y_raw, mask, closes_now, closes_fwd).

    - X: (N_valid, T, feat_dim + 11) with stock features + broadcast market info
    - y_raw: (N_valid,) actual forward return (from close prices) — for eval
    - mask: (N_stocks,) bool where valid
    - closes_now, closes_fwd: (N_stocks,) for computing raw forward return
    """
    N = len(arrays)
    market_dim = market.shape[1]
    F = feat_dim + market_dim
    date_batches = []
    for d in range(split_start, split_end):
        # Need close[d+1] (buy) and close[d+horizon] (sell) — Qlib LABEL0
        # convention: Ref($close, -horizon) / Ref($close, -1) - 1.
        if d - T + 1 < 0 or d + horizon >= max(a.shape[0] for a in arrays):
            continue
        X_stocks, y_stocks, valid = [], [], []
        for i, arr in enumerate(arrays):
            if d + horizon >= arr.shape[0]:
                valid.append(False); continue
            window = arr[d - T + 1: d + 1, :feat_dim]  # (T, feat_dim)
            if (window <= PLACEHOLDER_CUTOFF).any() or not np.isfinite(window).all():
                valid.append(False); continue
            close_buy = arr[d + 1, -1]        # tomorrow's close = buy price
            close_sell = arr[d + horizon, -1]  # d+horizon close = sell price
            if not (np.isfinite(close_buy) and close_buy > 0 and np.isfinite(close_sell)):
                valid.append(False); continue
            r = float(close_sell / close_buy - 1.0)
            valid.append(True)
            X_stocks.append(window)
            y_stocks.append(r)
        if len(X_stocks) < 2:
            continue
        X_stocks = np.stack(X_stocks, axis=0)  # (N_valid, T, feat_dim)
        # append market info at day d, broadcast over T
        m = market[d]
        if not np.isfinite(m).all():
            continue  # market history insufficient; skip
        m_tile = np.broadcast_to(m, (X_stocks.shape[0], T, market_dim)).copy()
        X_full = np.concatenate([X_stocks, m_tile], axis=-1)  # (N_valid, T, F)
        y_arr = np.asarray(y_stocks, dtype=np.float32)
        valid_mask = np.asarray(valid, dtype=bool)
        date_batches.append((d, X_full, y_arr, valid_mask))
    return date_batches


def standardize_by_train(train_batches, val_batches, test_batches, feat_dim: int):
    """Per-feature global z-score using train batch statistics. Applied to
    the first `feat_dim` columns of X (stock features). Market info columns
    are left alone (already scale-normalized returns and rolling stats).
    """
    if not train_batches:
        return train_batches, val_batches, test_batches
    all_train = np.concatenate([b[1][:, :, :feat_dim].reshape(-1, feat_dim) for b in train_batches], axis=0)
    mu = np.nanmean(all_train, axis=0, keepdims=True)
    sd = np.nanstd(all_train, axis=0, ddof=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    def apply(batches):
        out = []
        for d, X, y, m in batches:
            X = X.copy()
            X[:, :, :feat_dim] = (X[:, :, :feat_dim] - mu) / sd
            out.append((d, X, y, m))
        return out
    return apply(train_batches), apply(val_batches), apply(test_batches)


def drop_extreme_zscore(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Paper's drop_extreme + zscore. Returns (mask, y_normalized).
    Excludes top 2.5% and bottom 2.5% then z-scores the survivors."""
    sorted_v, sorted_i = y.sort()
    N = y.shape[0]
    p = int(0.025 * N)
    if N - 2 * p <= 1:
        # too few; keep all
        mask = torch.ones_like(y, dtype=torch.bool)
    else:
        keep_i = sorted_i[p:N - p]
        mask = torch.zeros_like(y, dtype=torch.bool)
        mask[keep_i] = True
    y_kept = y[mask]
    y_z = (y_kept - y_kept.mean()) / y_kept.std(unbiased=True).clamp_min(1e-8)
    return mask, y_z


def _prepare_ds_gpu(ds: str, args, device):
    """Load panel + build tr/va/te windows + standardize + pre-move to GPU.
    Pre-computes drop_extreme_zscore for training items since it's a
    deterministic function of y only. Shared across all seeds."""
    if ds == "NASDAQ_TOP_175":
        dates, files, arrays, idx_close, feat_dim, tr_i, va_i, te_i = load_nasdaq_top_175_panel(
            args, horizon=args.horizon
        )
    else:
        dates, files, arrays, idx_close, feat_dim, tr_i, va_i, te_i = load_panel(ds, horizon=args.horizon)
    T_full = len(dates)
    market = build_market_info(idx_close, T_full)
    if not np.isfinite(market[te_i:]).all(axis=1).any():
        raise RuntimeError(f"{ds}: no valid market info in test range")

    T = args.T; H = args.horizon
    tr = gather_test_windows(arrays, market, feat_dim, T, H, tr_i + T - 1, va_i)
    va = gather_test_windows(arrays, market, feat_dim, T, H, va_i, te_i)
    te = gather_test_windows(arrays, market, feat_dim, T, H, te_i, T_full)
    tr, va, te = standardize_by_train(tr, va, te, feat_dim)
    if not tr or not te:
        raise RuntimeError(f"{ds}: empty train/test after windowing")

    tr_gpu = []
    for d, X, y, valid in tr:
        X_t = torch.from_numpy(X).float().to(device, non_blocking=True)
        y_t = torch.from_numpy(y).float().to(device, non_blocking=True)
        mask, y_z = drop_extreme_zscore(y_t)
        X_masked = X_t[mask]
        tr_gpu.append((int(d), X_masked, y_z))

    def _to_infer_gpu(batches):
        out = []
        for d, X, y, valid in batches:
            X_t = torch.from_numpy(X).float().to(device, non_blocking=True)
            out.append((int(d), X_t, y, valid))
        return out

    va_gpu = _to_infer_gpu(va)
    te_gpu = _to_infer_gpu(te)
    meta = {
        "n_stocks": len(arrays),
        "feat_dim": feat_dim,
        "gate_start": feat_dim,
        "gate_end": feat_dim + market.shape[1],
    }
    return tr_gpu, va_gpu, te_gpu, meta


def _train_seed(tr_gpu, va_gpu, te_gpu, meta, ds: str, seed: int, args, device):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

    feat_dim = meta["feat_dim"]
    n_stocks = meta["n_stocks"]
    model = MASTER(
        d_feat=feat_dim, d_model=args.d_model, t_nhead=args.t_nhead, s_nhead=args.s_nhead,
        T_dropout_rate=args.dropout, S_dropout_rate=args.dropout,
        gate_input_start_index=meta["gate_start"], gate_input_end_index=meta["gate_end"],
        beta=args.beta,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_ic = -1e9
    best_state = None
    # Shuffle indices instead of the tr_gpu list to keep seed-to-seed independence.
    order = list(range(len(tr_gpu)))
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(order)
        losses = []
        for k in order:
            _, X_masked, y_z = tr_gpu[k]
            if X_masked.shape[0] == 0:
                continue
            pred = model(X_masked)
            loss = ((pred - y_z) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 3.0)
            opt.step()
            losses.append(loss.item())
        train_loss = float(np.mean(losses)) if losses else float("nan")

        model.eval()
        ics = []
        with torch.no_grad():
            for _, X_t, y, valid in va_gpu:
                pred = model(X_t).cpu().numpy()
                if len(pred) < 2 or np.std(pred) < 1e-8 or np.std(y) < 1e-8:
                    continue
                ics.append(float(np.corrcoef(pred, y)[0, 1]))
        val_ic = float(np.mean(ics)) if ics else 0.0
        print(f"  [{ds} seed{seed}] ep{epoch+1}/{args.epochs} train_loss={train_loss:.4f} val_ic={val_ic:.4f}")

        if val_ic > best_val_ic:
            best_val_ic = val_ic
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if train_loss <= args.train_stop_loss_thred:
            print(f"  [{ds} seed{seed}] train_loss below threshold, stopping.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    prob = np.full((len(te_gpu), n_stocks), np.nan, dtype=np.float32)
    raw_y = np.full((len(te_gpu), n_stocks), np.nan, dtype=np.float32)
    mask_arr = np.zeros((len(te_gpu), n_stocks), dtype=bool)
    test_dates = []
    model.eval()
    ic_test = []
    with torch.no_grad():
        for i, (d, X_t, y, valid) in enumerate(te_gpu):
            pred = model(X_t).cpu().numpy()
            valid_idx = np.flatnonzero(valid)
            prob[i, valid_idx] = pred
            raw_y[i, valid_idx] = y
            mask_arr[i, valid_idx] = True
            test_dates.append(d)
            if len(pred) > 1 and np.std(pred) > 1e-8 and np.std(y) > 1e-8:
                ic_test.append(float(np.corrcoef(pred, y)[0, 1]))
    ic_mean = float(np.mean(ic_test)) if ic_test else float("nan")
    print(f"  [{ds} seed{seed}] test IC={ic_mean:.4f} (n_days={len(test_dates)})")
    return {
        "prob": prob, "mask": mask_arr, "raw_y": raw_y,
        "test_dates": np.asarray(test_dates, dtype=np.int32),
        "val_best_ic": float(best_val_ic), "test_ic": ic_mean,
        "n_stocks": n_stocks, "feat_dim": feat_dim,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(PANEL_CFG.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(21, 31)))
    ap.add_argument("--out-dir", required=True)
    # Paper-exact hyperparameters
    ap.add_argument("--T", type=int, default=8, help="lookback window (paper: 8)")
    ap.add_argument("--horizon", type=int, default=5,
        help="Prediction interval per Qlib LABEL0 (paper: 5). Forward return = "
             "close[d+horizon] / close[d+1] - 1, i.e. buy at d+1 close, sell at d+horizon close.")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--t-nhead", type=int, default=4)
    ap.add_argument("--s-nhead", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=5.0, help="Gate temperature (paper: 5 for CSI300)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--train-stop-loss-thred", type=float, default=0.95)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fail-fast", action="store_true")
    # NASDAQ_TOP_175 (Compustat pkl) loader args.
    ap.add_argument("--data-start-date", default=None,
                    help="NASDAQ_TOP_175: keep rows with datadate >= this date (YYYY-MM-DD).")
    ap.add_argument("--data-end-date", default=None,
                    help="NASDAQ_TOP_175: keep rows with datadate < this date (YYYY-MM-DD).")
    ap.add_argument("--val-start-date", default=None,
                    help="NASDAQ_TOP_175: val split start date (YYYY-MM-DD).")
    ap.add_argument("--test-start-date", default=None,
                    help="NASDAQ_TOP_175: test split start date (YYYY-MM-DD).")
    ap.add_argument("--marketcap-ranking-date", default=None,
                    help="NASDAQ_TOP_175: PIT top-N ticker selection cutoff date (YYYY-MM-DD).")
    ap.add_argument("--exchange-filter", type=int, nargs="+", default=None,
                    help="NASDAQ_TOP_175: Compustat exchg codes to keep (e.g. 14 for NASDAQ).")
    ap.add_argument("--dtml-max-stocks", type=int, default=0,
                    help="NASDAQ_TOP_175: PIT top-N ticker count (0 = no cap).")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"; pred_dir.mkdir(exist_ok=True)
    results_jsonl = out_dir / "master_results.jsonl"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for ds in args.datasets:
        pending_seeds = [s for s in args.seeds
                         if not (pred_dir / f"test_predictions_{ds}_seed{s}.npz").exists()]
        if not pending_seeds:
            print(f"[skip] {ds} (all {len(args.seeds)} seeds already have predictions)")
            continue
        print(f"[prepare] {ds}: loading panel + building windows (shared across {len(pending_seeds)} seeds)")
        try:
            tr_gpu, va_gpu, te_gpu, meta = _prepare_ds_gpu(ds, args, device)
        except Exception as e:
            print(f"[error-prepare] {ds}: {e}")
            if args.fail_fast: raise
            continue

        for seed in args.seeds:
            npz_path = pred_dir / f"test_predictions_{ds}_seed{seed}.npz"
            if npz_path.exists():
                print(f"[skip] {ds} seed={seed} (exists)")
                continue
            print(f"[start] {ds} seed={seed}")
            t0 = time.time()
            try:
                res = _train_seed(tr_gpu, va_gpu, te_gpu, meta, ds, seed, args, device)
            except Exception as e:
                print(f"[error] {ds} seed={seed}: {e}")
                if args.fail_fast: raise
                continue
            elapsed = time.time() - t0
            np.savez_compressed(
                npz_path,
                prob=res["prob"], mask=res["mask"], raw_y=res["raw_y"],
                test_dates=res["test_dates"],
            )
            with results_jsonl.open("a") as f:
                json.dump({
                    "dataset": ds, "seed": seed,
                    "val_best_ic": res["val_best_ic"], "test_ic": res["test_ic"],
                    "n_stocks": res["n_stocks"], "feat_dim": res["feat_dim"],
                    "elapsed_seconds": round(elapsed, 2),
                }, f)
                f.write("\n")
            print(f"[done] {ds} seed={seed} elapsed={elapsed:.1f}s val_ic={res['val_best_ic']:.4f} test_ic={res['test_ic']:.4f}")

        del tr_gpu, va_gpu, te_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Done. Predictions under {pred_dir}, log at {results_jsonl}")


if __name__ == "__main__":
    raise SystemExit(main())
