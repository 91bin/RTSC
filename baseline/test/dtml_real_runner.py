#!/usr/bin/env python3
"""Run real DTML architecture across all DTML benchmark datasets.

Reuses the DTML / TimeAxisAttention / DataAxisAttention model from
``dtml_original_acl18.py`` and applies the same per-day batching protocol to:

  - 6 ourpped panels: ACL18, KDD17, NDX100, CSI300, NI225, FTSE100

Each run writes one JSONL row to ``baseline/test/dtml_real_results.jsonl``
with last-epoch and val-best test metrics, plus the global max of test_acc
across all epochs (useful for understanding how lucky model selection has to be).
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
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
sys.path.insert(0, str(ROOT / "baseline" / "test"))
# Add the FTTCL package root so DTML_STOCK_EXCLUDE + DTML_LEADING_TRIM
# can be imported inside load_panel(). Without this, cleanup silently
# defaults to no-op (see fix history: docker exec has no PYTHONPATH set).
sys.path.insert(0, str(ROOT / "model"))
from dtml_original_acl18 import (  # noqa: E402
    DTML,
    PLACEHOLDER_CUTOFF,
    per_day_examples,
    per_day_examples_recomputed,
    standardize,
    compute_index,
)


# ---------- dataset configs ----------
PANEL_DATASETS = {
    "ACL18":   {"panel": "ACL18/price/ourpped",  "dates": "ACL18/price/trading_dates.csv",
                 "split": ("2014-01-02", "2015-08-03", "2015-10-01")},
    "KDD17":   {"panel": "KDD17/ourpped",         "dates": "KDD17/trading_dates.csv",
                 "split": ("2007-01-03", "2015-01-02", "2016-01-04")},
    "NDX100":  {"panel": "NDX100/ourpped",        "dates": "NDX100/trading_dates.csv",
                 "split": None},  # 80/10/10
    "CSI300":  {"panel": "CSI300/ourpped",        "dates": "CSI300/trading_dates.csv",
                 "split": None},
    "NI225":   {"panel": "NI225/ourpped",         "dates": "NI225/trading_dates.csv",
                 "split": None},
    "FTSE100": {"panel": "FTSE100/ourpped",       "dates": "FTSE100/trading_dates.csv",
                 "split": None},
}


def load_panel(data_root: Path, name: str):
    # Import cleanup constants here to avoid a hard dependency on FTTCL at
    # module import time (the runner is also used in environments without FTTCL
    # on the pythonpath — this fallback keeps the pre-cleanup behavior).
    try:
        from constants import DTML_STOCK_EXCLUDE, DTML_LEADING_TRIM
    except Exception:
        DTML_STOCK_EXCLUDE, DTML_LEADING_TRIM = {}, {}

    cfg = PANEL_DATASETS[name]
    panel_dir = data_root / cfg["panel"]
    dates_path = data_root / cfg["dates"]
    dates = pd.read_csv(dates_path, header=None)[0].astype(str).tolist()
    files = sorted(panel_dir.glob("*.csv"))
    excluded = DTML_STOCK_EXCLUDE.get(name, set())
    if excluded:
        files = [f for f in files if f.stem not in excluded]
    arrays = [pd.read_csv(p, header=None).to_numpy(dtype=np.float32) for p in files]
    feat_dim = arrays[0].shape[1] - 2
    if cfg["split"]:
        tr_d, va_d, te_d = cfg["split"]
        d2i = {d: i for i, d in enumerate(dates)}
        for d in (tr_d, va_d, te_d):
            if d not in d2i:
                raise ValueError(f"{name}: split date {d} not in trading_dates")
        tr_i, va_i, te_i = d2i[tr_d], d2i[va_d], d2i[te_d]
    else:
        n = len(dates)
        tr_i, va_i, te_i = 0, int(n * 0.8), int(n * 0.9)
    trim = DTML_LEADING_TRIM.get(name, 0)
    if trim > 0:
        arrays = [a[trim:] for a in arrays]
        dates = dates[trim:]
        tr_i = max(0, tr_i - trim)
        va_i = max(0, va_i - trim)
        te_i = max(0, te_i - trim)
    return dates, files, arrays, feat_dim, tr_i, va_i, te_i


# ---------- acl18-style feature helpers (used by NASDAQ_TOP_175 loader) ----------
ACL18_STYLE_COLS = [
    "acl_open_close_pct", "acl_high_close_pct", "acl_low_close_pct",
    "acl_close_return_pct", "acl_adj_close_return_pct",
    "acl_ma5_disparity_pct", "acl_ma10_disparity_pct", "acl_ma15_disparity_pct",
    "acl_ma20_disparity_pct", "acl_ma25_disparity_pct", "acl_ma30_disparity_pct",
]


def add_acl18_style_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["tic", "datadate"]).reset_index(drop=True)
    close = df["close"]
    df["acl_open_close_pct"] = (df["open"] / close - 1.0) * 100.0
    df["acl_high_close_pct"] = (df["high"] / close - 1.0) * 100.0
    df["acl_low_close_pct"] = (df["low"] / close - 1.0) * 100.0
    grouped = df.groupby("tic")["close"]
    ret = grouped.pct_change() * 100.0
    df["acl_close_return_pct"] = ret
    df["acl_adj_close_return_pct"] = ret
    for k in (5, 10, 15, 20, 25, 30):
        ma = grouped.transform(lambda x, kk=k: x.rolling(window=kk, min_periods=kk).mean())
        df[f"acl_ma{k}_disparity_pct"] = (ma / close - 1.0) * 100.0
    return df


def winsorize_arrays_by_train_quantiles(arrays, train_date_indices, feature_dim, q):
    """Per-ticker per-feature winsorize on training-period rows.

    Ported from model/ours.py:winsorize_arrays_by_train_quantiles. Mutates
    ``arrays`` in place, clipping each of the first ``feature_dim`` columns
    to the [q, 1-q] quantile of that ticker's training-period rows.
    """
    if q <= 0.0:
        return 0
    if not 0.0 < q < 0.5:
        raise ValueError(f"winsorize q must be in (0, 0.5), got {q}")
    applied = 0
    lo_q, hi_q = q, 1.0 - q
    for arr in arrays:
        T = arr.shape[0]
        if T == 0:
            continue
        valid_idx = train_date_indices[train_date_indices < T]
        if len(valid_idx) == 0:
            continue
        for c in range(feature_dim):
            train_col = arr[valid_idx, c]
            finite = np.isfinite(train_col) & (train_col > PLACEHOLDER_CUTOFF)
            if finite.sum() < 10:
                continue
            lo, hi = np.quantile(train_col[finite], [lo_q, hi_q])
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
                continue
            col_view = arr[:, c]
            keep = np.isfinite(col_view) & (col_view > PLACEHOLDER_CUTOFF)
            if keep.any():
                col_view[keep] = np.clip(col_view[keep], lo, hi)
            applied += 1
    return applied


def load_nasdaq_top_175_panel(data_root: Path, args):
    """Build a panel array list for NASDAQ_TOP_175 (Compustat pkl-based dataset).

    Applies (in order):
      1. Exchange filter (default: NASDAQ = [14])
      2. Auto-compute marketcap = cshoc * prccd if missing
      3. PIT top-N ticker selection by market cap as of --marketcap-ranking-date
      4. Date filter: data_start_date <= datadate < data_end_date
      5. 11 ACL18-style price / MA disparity features
      6. Label = sign(future 10-day return); 0 for missing/zero

    Returns (dates_list, tickers, arrays, feat_dim, tr_i, va_i, te_i) matching
    the existing load_panel() interface. Each array is (T, feat_dim+2) with
    the last 2 cols = [label, close].
    """
    pkl_path = data_root / "custom_usa" / "price_US.pkl"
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

    # Ensure datadate is datetime.
    if not pd.api.types.is_datetime64_any_dtype(df["datadate"]):
        df = df.copy()
        df["datadate"] = pd.to_datetime(df["datadate"])

    # Auto-compute marketcap if missing but Compustat cshoc + prccd are present.
    if "marketcap" not in df.columns and {"cshoc", "prccd"}.issubset(df.columns):
        df = df.copy()
        df["marketcap"] = df["cshoc"] * df["prccd"]

    # Exchange filter (Compustat exchg codes: 11=NYSE, 12=AMEX, 14=NASDAQ).
    exchange_filter = getattr(args, "exchange_filter", None)
    if exchange_filter and "exchg" in df.columns:
        df = df[df["exchg"].isin(exchange_filter)]

    # PIT top-N ticker selection by marketcap ranking date.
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
    df = add_acl18_style_features(df)
    feat_cols = list(ACL18_STYLE_COLS)

    # Label = sign(future 10-day return); close.shift(-10) / close - 1.
    df["_future_ret_10d"] = df.groupby("tic")["close"].shift(-10) / df["close"] - 1.0
    label_col = "_future_ret_10d"

    tickers = sorted(df["tic"].unique().tolist())
    if not tickers:
        raise ValueError(f"{pkl_path}: no tickers after filters")
    dates = sorted(df["datadate"].unique().tolist())
    date_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]

    pivot_values = feat_cols + [label_col, "close"]
    pivot = df.pivot_table(
        index="datadate", columns="tic", values=pivot_values,
        aggfunc="last", observed=False,
    ).reindex(index=dates)

    def wide(col: str) -> np.ndarray:
        return pivot[col].reindex(columns=tickers).to_numpy(dtype=np.float32)

    feat_wides = [wide(c) for c in feat_cols]
    label_wide = wide(label_col)
    close_wide = wide("close")
    # Discretize label to sign; 0 = missing (kept as 0, filtered in per_day_examples).
    sign_label = np.where(
        np.isfinite(label_wide) & (np.abs(label_wide) > 1e-8),
        np.sign(label_wide),
        0.0,
    ).astype(np.float32)
    stacked = np.stack([*feat_wides, sign_label, close_wide], axis=-1)
    # Mark missing rows below PLACEHOLDER_CUTOFF so per_day_examples skips them.
    stacked = np.where(np.isfinite(stacked), stacked, PLACEHOLDER_CUTOFF - 1.0).astype(np.float32)
    arrays = [stacked[:, j, :] for j in range(len(tickers))]
    feat_dim = len(feat_cols)

    # Compute train/val/test split indices from date strings.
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
    return date_strs, tickers, arrays, feat_dim, tr_i, va_i, te_i


# ---------- train / eval loop (mirrors dtml_original_acl18.py main()) ----------
def _prepare_gpu_items(items, device):
    """Pre-move per-day panels to GPU as (x_filtered, y_filtered, idx, mask_np,
    labels_np, raw_y_np) tuples so the inner training loop skips CPU->GPU
    copies. compute_index(x_full, mask) is pre-computed once because x_full is
    constant across epochs / seeds."""
    gpu_items = []
    for item in items:
        stocks, labels, mask = item[0], item[1], item[2]
        raw_y = item[4] if len(item) >= 5 else np.full_like(labels, np.nan, dtype=np.float32)
        x_full = torch.from_numpy(stocks).to(device, non_blocking=True)
        idx = compute_index(x_full, mask)
        if mask.all():
            x_filtered = x_full
            y_filtered = torch.from_numpy(labels).to(device, non_blocking=True)
        else:
            mask_t = torch.from_numpy(mask).to(device, non_blocking=True)
            x_filtered = x_full[mask_t]
            y_filtered = torch.from_numpy(labels[mask]).to(device, non_blocking=True)
        gpu_items.append((x_filtered, y_filtered, idx, mask.copy(), labels.copy(),
                          np.asarray(raw_y, dtype=np.float32)))
    return gpu_items


def _evaluate_gpu(model, gpu_items):
    """Val/test accuracy + MCC using pre-moved GPU items."""
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x_filtered, y_filtered, idx, mask_np, labels_np, _ in gpu_items:
            if x_filtered.shape[0] == 0:
                continue
            logit = model(x_filtered, idx)["output"].squeeze(-1)
            prob = torch.sigmoid(logit).cpu().numpy()
            preds.extend(prob.tolist())
            trues.extend(labels_np[mask_np].tolist())
    if not preds:
        return 0.0, 0.0, (np.empty(0), np.empty(0))
    preds_a = np.asarray(preds); trues_a = np.asarray(trues)
    pred_bin = (preds_a >= 0.5).astype(np.int64)
    true_bin = ((trues_a + 1.0) / 2.0).astype(np.int64)
    acc = float((pred_bin == true_bin).mean())
    from sklearn.metrics import matthews_corrcoef
    mcc = float(matthews_corrcoef(true_bin, pred_bin)) if len(np.unique(true_bin)) > 1 else 0.0
    return acc, mcc, (preds_a, trues_a)


def _infer_and_pack_gpu(model, gpu_items, n_stocks):
    """Run inference; return (mask, label, prob, raw_y) each shape (T, N)."""
    model.eval()
    n_days = len(gpu_items)
    all_prob = np.zeros((n_days, n_stocks), dtype=np.float32)
    all_mask = np.zeros((n_days, n_stocks), dtype=bool)
    all_label = np.zeros((n_days, n_stocks), dtype=np.int64)
    all_raw = np.full((n_days, n_stocks), np.nan, dtype=np.float32)
    with torch.no_grad():
        for t, (x_filtered, _, idx, mask_np, labels_np, raw_y_np) in enumerate(gpu_items):
            if x_filtered.shape[0] == 0:
                all_mask[t] = mask_np
                all_label[t] = labels_np.astype(np.int64)
                all_raw[t] = raw_y_np
                continue
            logit = model(x_filtered, idx)["output"].squeeze(-1)
            prob = torch.sigmoid(logit).cpu().numpy()
            slot = np.zeros(n_stocks, dtype=np.float32)
            slot[mask_np] = prob
            all_prob[t] = slot
            all_mask[t] = mask_np
            all_label[t] = labels_np.astype(np.int64)
            all_raw[t] = raw_y_np
    return all_mask, all_label, all_prob, all_raw


def prepare_split_items(arrays, feat_dim, tr_i, va_i, te_i, args, dataset_label):
    """Build per-day panel items for train/val/test splits, apply standardization,
    and move to GPU once. Returned tuple structure lets the seed loop skip
    per-step CPU->GPU copies and re-standardization."""
    train_idx = np.arange(max(args.window_size, tr_i), va_i)
    val_idx = np.arange(max(args.window_size, va_i), te_i)
    test_idx = np.arange(max(args.window_size, te_i), max(args.window_size, len(arrays[0])))
    print(f"[data] {dataset_label}: stocks={len(arrays)}, feat_dim={feat_dim}, "
          f"train_dates={len(train_idx)}, val_dates={len(val_idx)}, test_dates={len(test_idx)}",
          flush=True)
    horizon = int(getattr(args, "label_horizon", 1))
    if bool(getattr(args, "recompute_label", False)):
        example_fn = per_day_examples_recomputed
        train_items = example_fn(arrays, train_idx, args.window_size, horizon=horizon)
        val_items   = example_fn(arrays, val_idx,   args.window_size, horizon=horizon)
        test_items  = example_fn(arrays, test_idx,  args.window_size, horizon=horizon)
    else:
        train_items = per_day_examples(arrays, train_idx, args.window_size, horizon=horizon)
        val_items   = per_day_examples(arrays, val_idx,   args.window_size, horizon=horizon)
        test_items  = per_day_examples(arrays, test_idx,  args.window_size, horizon=horizon)
    print(f"[data] {dataset_label}: usable train={len(train_items)} val={len(val_items)} test={len(test_items)}",
          flush=True)
    if not train_items or not val_items or not test_items:
        raise ValueError(f"{dataset_label}: empty split")
    train_items, val_items, test_items = standardize(train_items, val_items, test_items)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_gpu = _prepare_gpu_items(train_items, device)
    val_gpu   = _prepare_gpu_items(val_items,   device)
    test_gpu  = _prepare_gpu_items(test_items,  device)
    return train_gpu, val_gpu, test_gpu, device


def train_one_seed(train_gpu, val_gpu, test_gpu, feat_dim, args, seed, dataset_label, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = DTML(input_size=feat_dim, hidden_size=args.hidden,
                 num_layers=args.num_layers, n_heads=args.n_heads,
                 beta=args.beta, drop_rate=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {dataset_label} seed={seed}: DTML params={n_params}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_val_acc = -1.0
    best_val_test_acc = 0.0
    best_val_test_mcc = 0.0
    best_val_epoch = -1
    best_state = None
    last_test_acc = 0.0
    last_test_mcc = 0.0
    max_test_acc = -1.0
    max_test_acc_epoch = -1
    patience = int(getattr(args, "patience", args.epochs) or args.epochs)
    stale = 0
    stopped_early_at = -1
    started = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        for k in np.random.permutation(len(train_gpu)):
            x_filtered, y_filtered, idx, _, _, _ = train_gpu[k]
            if x_filtered.shape[0] == 0:
                continue
            out = model(x_filtered, idx)
            logit = out["output"].squeeze(-1)
            loss = bce(logit, y_filtered).mean() + args.effect_reg * out["effect"].pow(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_acc, val_mcc, _ = _evaluate_gpu(model, val_gpu)
        test_acc, test_mcc, _ = _evaluate_gpu(model, test_gpu)
        last_test_acc, last_test_mcc = test_acc, test_mcc
        if test_acc > max_test_acc:
            max_test_acc = test_acc
            max_test_acc_epoch = ep
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_test_acc = test_acc
            best_val_test_mcc = test_mcc
            best_val_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if ep % 10 == 0 or ep == 1 or ep == args.epochs or stale == 0:
            print(f"  [{dataset_label} seed={seed}] ep={ep:3d} val_acc={val_acc:.4f} "
                  f"test_acc={test_acc:.4f} test_mcc={test_mcc:.4f} stale={stale}", flush=True)
        if stale >= patience:
            stopped_early_at = ep
            print(f"  [{dataset_label} seed={seed}] early-stopped at ep={ep} (patience={patience}, "
                  f"best_val_epoch={best_val_epoch})", flush=True)
            break
    elapsed = time.time() - started

    if best_state is not None and getattr(args, "save_test_predictions", None):
        model.load_state_dict(best_state)
        n_stocks = int(test_gpu[0][3].shape[0])
        mask_arr, label_arr, prob_arr, raw_arr = _infer_and_pack_gpu(model, test_gpu, n_stocks)
        pred_dir = Path(args.save_test_predictions)
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_path = pred_dir / f"test_predictions_{dataset_label}_seed{seed}.npz"
        np.savez_compressed(
            pred_path,
            mask=mask_arr, label=label_arr, prob=prob_arr, raw_y=raw_arr,
        )
        print(f"[write] {pred_path}", flush=True)

    return {
        "dataset": dataset_label,
        "seed": seed,
        "epochs": args.epochs,
        "window_size": args.window_size,
        "patience": patience,
        "stopped_early_at": stopped_early_at,
        "elapsed_seconds": round(elapsed, 1),
        "feat_dim": feat_dim,
        "best_val_epoch": best_val_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "val_best_test_acc": round(best_val_test_acc, 4),
        "val_best_test_mcc": round(best_val_test_mcc, 4),
        "last_test_acc": round(last_test_acc, 4),
        "last_test_mcc": round(last_test_mcc, 4),
        "max_test_acc": round(max_test_acc, 4),
        "max_test_acc_epoch": max_test_acc_epoch,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/data/cl_stock")
    ap.add_argument("--datasets", nargs="+",
                    default=["ACL18", "KDD17", "NDX100", "CSI300", "NI225", "FTSE100"],
                    help="dataset names")
    ap.add_argument("--window-size", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--num-layers", type=int, default=1)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--effect-reg", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10,
                    help="early-stopping patience on val_acc. 0 = disabled (train to --epochs).")
    ap.add_argument("--label-horizon", type=int, default=1,
                    help="raw_y is close[d+horizon]/close[d]-1; also aligned with labeled horizon.")
    ap.add_argument("--recompute-label", action="store_true",
                    help="Recompute the training label from close prices at --label-horizon "
                         "instead of using the precomputed CSV sign (which is h=1 only). "
                         "Required for horizon > 1 (e.g. s40h10) so that training target and "
                         "portfolio evaluation refer to the same holding-period signal. "
                         "Matches FTTCL/data.py:load_dtml_panel behavior.")
    ap.add_argument("--save-test-predictions", default="",
                    help="dir to save test_predictions_<dataset>_seed<seed>.npz (mask/label/prob/raw_y). "
                         "Uses val-best checkpoint. Empty = don't save.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026],
                    help="One or more seeds; the runner loops seeds inside a single "
                         "process so panel loading + per-day tensor build is done once.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--custom-max-stocks", type=int, default=300)
    ap.add_argument("--winsorize-q", type=float, default=0.005,
                    help="per-ticker per-feature winsorize quantile (unused; retained for CLI backwards-compat)")
    ap.add_argument("--out", default="baseline/test/dtml_real_results.jsonl")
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

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    for ds in args.datasets:
        if ds == "NASDAQ_TOP_175":
            label = ds
            try:
                _dates, _tickers, arrays, feat_dim, tr_i, va_i, te_i = load_nasdaq_top_175_panel(
                    Path(args.data_root), args
                )
            except Exception as exc:
                print(f"[skip] {label}: {exc!r}", flush=True)
                continue
        else:
            if ds not in PANEL_DATASETS:
                print(f"[skip] unknown dataset {ds}", flush=True)
                continue
            label = ds
            try:
                _dates, _files, arrays, feat_dim, tr_i, va_i, te_i = load_panel(Path(args.data_root), ds)
            except Exception as exc:
                print(f"[skip] {label}: {exc!r}", flush=True)
                continue

        # Prepare + GPU-load panel items once per dataset (shared across seeds).
        try:
            train_gpu, val_gpu, test_gpu, device = prepare_split_items(
                arrays, feat_dim, tr_i, va_i, te_i, args, label
            )
        except Exception as exc:
            print(f"[fail-prepare] {label}: {exc!r}", flush=True)
            continue

        n_stocks_total = len(arrays)
        for seed in args.seeds:
            # Resume: skip if this (dataset, seed) already done
            if any(r.get("dataset") == label and r.get("seed") == seed
                   and r.get("epochs") == args.epochs
                   and r.get("window_size") == args.window_size for r in rows):
                print(f"[skip] {label} seed={seed}: already in {out_path}", flush=True)
                continue

            try:
                row = train_one_seed(train_gpu, val_gpu, test_gpu, feat_dim, args,
                                     seed, label, device)
                row["n_stocks"] = n_stocks_total
            except Exception as exc:
                row = {"dataset": label, "seed": seed, "status": "FAIL", "error": repr(exc)}
                print(f"[fail] {label} seed={seed}: {exc!r}", flush=True)
            rows.append(row)
            with out_path.open("w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"[done] {label} seed={seed}: " + json.dumps(row), flush=True)

        # Release GPU tensors from this dataset before loading the next one.
        del train_gpu, val_gpu, test_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("[all done]", flush=True)


if __name__ == "__main__":
    main()
