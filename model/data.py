"""DTML panel data loading: split index construction, winsorize, standardize, panel build, loaders."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from bundles import DTMLPanelBundle, DTMLPanelDataset
from constants import (
    ACL18_STYLE_FEATURE_COLS,
    CUSTOM_PKL_DATASETS,
    DTML_DATASET_PATHS,
    DTML_FIXED_SPLITS,
    DTML_LEADING_TRIM,
    DTML_STOCK_EXCLUDE,
    PLACEHOLDER_CUTOFF,
)
from features import add_acl18_style_features

# Market-index CSV lookup — shared by both CSV and pkl loaders.
# Path is relative to args.data_root. The reader takes column [-1] as close price.
INDEX_CSV: dict[str, str] = {
    "ACL18":       "ACL18/price/ourpped/SNP.csv",
    "KDD17":       "KDD17/ourpped/SPY.csv",
    "NDX100":      "NDX100/index.csv",
    "CSI300":      "CSI300/index.csv",
    "NI225":       "NI225/index.csv",
    "FTSE100":     "FTSE100/index.csv",
    "NASDAQ_TOP_175":  "custom_usa/NASDAQ.csv",
}


def load_index_returns_from_csv(idx_path: Path, trim: int = 0) -> np.ndarray:
    if not idx_path.exists():
        raise FileNotFoundError(idx_path)
    idx_close = pd.read_csv(idx_path, header=None).to_numpy(dtype=np.float32)[:, -1]
    if trim > 0:
        idx_close = idx_close[trim:]
    prev_close = np.concatenate([idx_close[:1], idx_close[:-1]])
    return np.where(np.abs(prev_close) > 1e-8, idx_close / prev_close - 1.0, 0.0).astype(np.float32)


def read_dates(path: Path) -> list[str]:
    return pd.read_csv(path, header=None)[0].astype(str).tolist()


def dtml_split_indices(dataset: str, dates: list[str]) -> tuple[int, int, int, str]:
    date_to_idx = {date: idx for idx, date in enumerate(dates)}
    if dataset in DTML_FIXED_SPLITS:
        train_date, val_date, test_date = DTML_FIXED_SPLITS[dataset]
        missing = [d for d in (train_date, val_date, test_date) if d not in date_to_idx]
        if missing:
            raise ValueError(f"{dataset} missing configured split dates: {missing}")
        return date_to_idx[train_date], date_to_idx[val_date], date_to_idx[test_date], "fixed_dtml_paper"
    n_dates = len(dates)
    return 0, int(n_dates * 0.8), int(n_dates * 0.9), "chronological_80_10_10"


def limit_indices(indices: np.ndarray, max_count: int, seed: int) -> tuple[np.ndarray, int, bool]:
    full = int(len(indices))
    if max_count <= 0 or full <= max_count:
        return indices.astype(np.int64, copy=False), full, False
    rng = np.random.default_rng(seed)
    selected = rng.choice(indices, size=max_count, replace=False)
    selected.sort()
    return selected.astype(np.int64), full, True


def winsorize_arrays_by_train_quantiles(
    arrays: list[np.ndarray],
    train_date_indices: np.ndarray,
    feature_dim: int,
    q: float,
) -> int:
    """Per-ticker per-feature winsorize before standardization.

    Fits the lower (q) and upper (1-q) quantiles on training-period rows
    (excluding NaN and placeholder values), then clips every row of that
    ticker's first ``feature_dim`` columns. Label/close columns are untouched.
    Returns the number of (ticker, feature) bound pairs successfully applied.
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


def standardize_panel_splits(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    *,
    keep_last_n_raw: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score standardization over train panel stats.

    keep_last_n_raw > 0: the last `keep_last_n_raw` feature channels are NOT
    standardized (they get concatenated back after normalization). Used for
    history_extras with placement=post_norm so the appended label/return columns
    stay in their natural scale.
    """
    if keep_last_n_raw > 0 and keep_last_n_raw < x_train.shape[-1]:
        base_train = x_train[..., :-keep_last_n_raw]
        base_val = x_val[..., :-keep_last_n_raw]
        base_test = x_test[..., :-keep_last_n_raw]
        raw_train = x_train[..., -keep_last_n_raw:]
        raw_val = x_val[..., -keep_last_n_raw:]
        raw_test = x_test[..., -keep_last_n_raw:]
    else:
        base_train, base_val, base_test = x_train, x_val, x_test
        raw_train = raw_val = raw_test = None

    mean = np.nanmean(base_train, axis=(0, 1, 2), keepdims=True)
    std = np.nanstd(base_train, axis=(0, 1, 2), keepdims=True)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where((std < 1e-6) | ~np.isfinite(std), 1.0, std)

    def transform(values: np.ndarray) -> np.ndarray:
        out = (values - mean) / std
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    base_train_z = transform(base_train)
    base_val_z = transform(base_val)
    base_test_z = transform(base_test)

    if raw_train is None:
        return base_train_z, base_val_z, base_test_z

    def cat_raw(base_z: np.ndarray, raw: np.ndarray) -> np.ndarray:
        raw_clean = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return np.concatenate([base_z, raw_clean], axis=-1)

    return cat_raw(base_train_z, raw_train), cat_raw(base_val_z, raw_val), cat_raw(base_test_z, raw_test)


def _trailing_daily_vol(arr: np.ndarray, date_idx: int, window: int) -> float:
    """Std of trailing `window` daily returns from close column up to (but not
    including) date_idx. Returns NaN if any close in the window is missing or
    if fewer than `window` returns are available.
    """
    start = date_idx - window - 1
    if start < 0:
        return float("nan")
    prices = arr[start : date_idx, -1]
    if prices.size != window + 1:
        return float("nan")
    if not np.isfinite(prices).all() or prices.min() <= PLACEHOLDER_CUTOFF:
        return float("nan")
    if (np.abs(prices[:-1]) < 1e-12).any():
        return float("nan")
    rets = prices[1:] / prices[:-1] - 1.0
    if rets.size < 2:
        return float("nan")
    return float(np.std(rets, ddof=1))


HISTORY_EXTRA_DIM = {"none": 0, "label": 1, "return": 1, "label_return": 2, "label_return_marketidx": 3}


def _build_dtml_split(
    arrays: list[np.ndarray],
    date_indices: np.ndarray,
    seq_len: int,
    feature_dim: int,
    counters: dict[str, int],
    dataset: str,
    horizon: int = 1,
    momentum_window: int = 20,
    history_extras_mode: str = "none",
    market_index_ret: np.ndarray | None = None,
    label_anchor: str = "prev",
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Build a panel tensor for one split.

    horizon=1 (default): label = paper-preprocessed sign at arr[date_idx, -2];
        returns = close[date_idx]/close[date_idx-1] - 1 (1-day return).
    horizon>1: two anchor conventions depending on ``label_anchor``:
        * "prev" (default): label = sign(close[t + h - 1] / close[t - 1] - 1)
            → h-period return using yesterday's close as reference.
        * "next" (MASTER / Qlib LABEL0): label = sign(close[t + h] / close[t + 1] - 1)
            → (h-1)-period return with T+1 execution anchor, matches Option A
            stride=(h-1) backtest exactly.
        raw_y = the corresponding return; cells where either close is
        missing/invalid are skipped.

    Also returns `norm_return[row, stock]` = raw h-day return divided by the
    ticker's trailing daily-return std times sqrt(h). NaN when the trailing
    window is incomplete or its std is degenerate. Used only for the return-
    distance based auxiliary contrastive modes; the main classifier/eval
    pipeline ignores it.
    """
    extra_dim = HISTORY_EXTRA_DIM.get(history_extras_mode, 0)
    raw_feature_dim = feature_dim - extra_dim
    if raw_feature_dim <= 0:
        raise ValueError(
            f"raw_feature_dim={raw_feature_dim} after subtracting extras (mode={history_extras_mode})"
        )

    n_dates = len(date_indices)
    n_stocks = len(arrays)
    x = np.full((n_dates, seq_len, n_stocks, feature_dim), np.nan, dtype=np.float32)
    y = np.zeros((n_dates, n_stocks), dtype=np.float32)
    raw_y = np.zeros((n_dates, n_stocks), dtype=np.float32)
    mask = np.zeros((n_dates, n_stocks), dtype=bool)
    returns = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    norm_return = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)

    h_scale = float(np.sqrt(max(horizon, 1)))
    if label_anchor not in {"prev", "next"}:
        raise ValueError(f"label_anchor must be 'prev' or 'next', got {label_anchor!r}")

    for row_idx, date_idx in enumerate(date_indices):
        for stock_idx, arr in enumerate(arrays):
            if date_idx >= len(arr) or date_idx < seq_len:
                counters["skipped_short_ticker_cells"] += 1
                continue
            # bounds check: for label_anchor="next" we need close[t+horizon];
            # for "prev" we need close[t+horizon-1]
            if horizon > 1:
                need = date_idx + horizon if label_anchor == "next" else date_idx + horizon - 1
                if need >= len(arr):
                    counters["skipped_short_ticker_cells"] += 1
                    continue
            history = arr[date_idx - seq_len : date_idx]
            if not np.isfinite(history).all() or history.min() <= PLACEHOLDER_CUTOFF:
                counters["skipped_placeholder_history"] += 1
                continue

            # Assemble feature tensor for this cell: base + optional history extras.
            # `history[:, :-2]` is the base raw feature block; `history[:, -2]` is the
            # paper-preprocessed prior label; `history[:, -1]` is the close series.
            feature_parts = [history[:, :raw_feature_dim]]
            if history_extras_mode in {"label", "label_return", "label_return_marketidx"}:
                feature_parts.append(history[:, -2:-1])
            if history_extras_mode in {"return", "label_return", "label_return_marketidx"}:
                closes = history[:, -1]
                prev_closes = np.concatenate([closes[:1], closes[:-1]])
                hist_return = closes / np.maximum(np.abs(prev_closes), 1e-12) - 1.0
                feature_parts.append(hist_return.reshape(-1, 1))
            if history_extras_mode == "label_return_marketidx":
                # Third extra: market-index daily return, broadcast identically to every stock.
                # Only used by MarketPriorResidual; backbone treats it as one more input column
                # only if --include-market-index is also set (which duplicates the info).
                if market_index_ret is None:
                    raise ValueError("history_extras_mode='label_return_marketidx' requires market_index_ret")
                lo = date_idx - seq_len
                hi = date_idx
                if hi > len(market_index_ret):
                    counters["skipped_short_ticker_cells"] += 1
                    continue
                midx_hist = market_index_ret[lo:hi].reshape(-1, 1)
                feature_parts.append(midx_hist.astype(np.float32))
            assembled_feature = np.concatenate(feature_parts, axis=1) if extra_dim > 0 else history[:, :raw_feature_dim]
            # Write x for this cell BEFORE any label/return validity checks so that
            # zero-label / invalid-return cells still contribute their raw features
            # to cross-stock attention.
            x[row_idx, :, stock_idx, :] = assembled_feature
            if horizon == 1:
                label = float(arr[date_idx, -2])
                if abs(label) <= 1e-8:
                    counters["skipped_zero_label"] += 1
                    continue
                prev_close = float(arr[date_idx - 1, -1])
                close = float(arr[date_idx, -1])
                if np.isfinite(prev_close) and np.isfinite(close) and abs(prev_close) >= 1e-12:
                    realized = close / prev_close - 1.0
                else:
                    counters["skipped_invalid_return"] += 1
                    realized = float("nan")
                y[row_idx, stock_idx] = 1.0 if label > 0 else 0.0
                raw_y[row_idx, stock_idx] = label
                mask[row_idx, stock_idx] = True
                returns[row_idx, stock_idx] = realized
                h_ret_for_norm = realized if np.isfinite(realized) else float("nan")
            else:
                if label_anchor == "next":
                    anchor_close = float(arr[date_idx + 1, -1])
                    future_close = float(arr[date_idx + horizon, -1])
                else:
                    anchor_close = float(arr[date_idx - 1, -1])
                    future_close = float(arr[date_idx + horizon - 1, -1])
                if not (np.isfinite(anchor_close) and np.isfinite(future_close)) or abs(anchor_close) < 1e-12:
                    counters["skipped_invalid_return"] += 1
                    continue
                if anchor_close <= PLACEHOLDER_CUTOFF or future_close <= PLACEHOLDER_CUTOFF:
                    counters["skipped_invalid_return"] += 1
                    continue
                h_return = future_close / anchor_close - 1.0
                if abs(h_return) <= 1e-8:
                    counters["skipped_zero_label"] += 1
                    continue
                y[row_idx, stock_idx] = 1.0 if h_return > 0 else 0.0
                raw_y[row_idx, stock_idx] = h_return
                mask[row_idx, stock_idx] = True
                returns[row_idx, stock_idx] = h_return
                h_ret_for_norm = h_return

            if momentum_window > 0 and np.isfinite(h_ret_for_norm):
                vol = _trailing_daily_vol(arr, date_idx, momentum_window)
                if np.isfinite(vol) and vol > 1e-6:
                    norm_return[row_idx, stock_idx] = h_ret_for_norm / (vol * h_scale)

    keep = mask.sum(axis=1) > 0
    if not keep.any():
        raise ValueError(f"{dataset} produced no labeled panel dates")
    return (
        x[keep],
        y[keep],
        raw_y[keep],
        mask[keep],
        returns[keep],
        date_indices[keep],
        norm_return[keep],
    )


def load_dtml_panel_from_pkl(args: argparse.Namespace, dataset: str, seed: int) -> DTMLPanelBundle:
    config = CUSTOM_PKL_DATASETS[dataset]
    pkl_path = Path(args.data_root) / config["pkl_path"]
    if not pkl_path.exists():
        raise FileNotFoundError(pkl_path)
    with pkl_path.open("rb") as f:
        bundle = pickle.load(f)
    if isinstance(bundle, pd.DataFrame):
        df = bundle
    elif isinstance(bundle, dict) and "data" in bundle:
        df = bundle["data"]
    else:
        raise ValueError(f"{pkl_path}: expected DataFrame or dict with 'data' key, got {type(bundle).__name__}")

    # Ensure datadate is datetime up-front (some pkls store it as string).
    if not pd.api.types.is_datetime64_any_dtype(df["datadate"]):
        df = df.copy()
        df["datadate"] = pd.to_datetime(df["datadate"])
    # Auto-compute marketcap if missing but Compustat cshoc + prccd are present.
    if "marketcap" not in df.columns and {"cshoc", "prccd"}.issubset(df.columns):
        df = df.copy()
        df["marketcap"] = df["cshoc"] * df["prccd"]
    # Optional exchange filter (Compustat exchg codes: 11=NYSE, 12=AMEX, 14=NASDAQ).
    exchange_filter = getattr(args, "exchange_filter", None)
    if exchange_filter and "exchg" in df.columns:
        df = df[df["exchg"].isin(exchange_filter)]

    # Point-in-time market-cap ticker selection (before column filtering, so `marketcap` col is still present).
    mc_ranking_date = getattr(args, "marketcap_ranking_date", None)
    mc_selection_info: dict | None = None
    if mc_ranking_date:
        if "marketcap" not in df.columns:
            raise ValueError(f"{pkl_path}: marketcap column required for --marketcap-ranking-date")
        ranking_ts = pd.Timestamp(mc_ranking_date)
        n_pick = args.dtml_max_stocks if args.dtml_max_stocks > 0 else 10**9
        df_mc = df.loc[df["datadate"] <= ranking_ts, ["tic", "datadate", "marketcap"]].copy()
        df_mc = df_mc.dropna(subset=["marketcap"])
        df_mc = df_mc[df_mc["marketcap"] > 0]
        df_mc = df_mc.sort_values("datadate").groupby("tic", as_index=False)["marketcap"].last()
        df_mc = df_mc.sort_values("marketcap", ascending=False).head(n_pick)
        pit_tickers = df_mc["tic"].tolist()
        if not pit_tickers:
            raise ValueError(f"{pkl_path}: no tickers with positive marketcap ≤ {mc_ranking_date}")
        df = df[df["tic"].isin(pit_tickers)]
        mc_selection_info = {
            "ranking_date": mc_ranking_date,
            "n_selected": len(pit_tickers),
            "top5": pit_tickers[:5],
            "min_mc_selected": float(df_mc["marketcap"].min()),
        }

    label_col = config["label_col"]
    close_col = config["close_col"]
    compute = config.get("feature_compute")
    if compute == "acl18_style":
        raw_needed = ["open", "high", "low", "close"]
        missing = set(["datadate", "tic", *raw_needed, label_col]) - set(df.columns)
        if missing:
            raise ValueError(f"{pkl_path}: missing columns {sorted(missing)}")
        cols_to_keep = list(dict.fromkeys(["datadate", "tic", *raw_needed, label_col, close_col]))
        df = df[cols_to_keep].copy()
        df["datadate"] = pd.to_datetime(df["datadate"])
        df = add_acl18_style_features(df)
        feature_cols = list(ACL18_STYLE_FEATURE_COLS)
        needed = list(dict.fromkeys([*feature_cols, label_col, close_col]))
    elif compute == "compustat_acl18":
        # Raw Compustat US Security Daily columns → compute adj OHLC + close_return
        # + 11 ACL18-style price / MA disparity features.
        raw_needed = ["prccd", "prcod", "prchd", "prcld", "ajexdi"]
        missing = set(["datadate", "tic", *raw_needed]) - set(df.columns)
        if missing:
            raise ValueError(f"{pkl_path}: missing Compustat columns {sorted(missing)}")
        cols_to_keep = list(dict.fromkeys(["datadate", "tic", *raw_needed]))
        df = df[cols_to_keep].copy()
        df["datadate"] = pd.to_datetime(df["datadate"])
        df = df.sort_values(["tic", "datadate"]).reset_index(drop=True)
        df["close"] = df["prccd"] / df["ajexdi"]
        df["high"]  = df["prchd"] / df["ajexdi"]
        df["low"]   = df["prcld"] / df["ajexdi"]
        df["open"]  = df["prcod"] / df["ajexdi"]
        df["open"] = df["open"].fillna(df.groupby("tic")["close"].shift(1))
        df["close_return"] = df.groupby("tic")["close"].pct_change()
        df = add_acl18_style_features(df)
        feature_cols = list(ACL18_STYLE_FEATURE_COLS)
        needed = list(dict.fromkeys([*feature_cols, label_col, close_col]))
    else:
        raise ValueError(
            f"{pkl_path}: unsupported feature_compute={compute!r} "
            "(expected 'acl18_style' or 'compustat_acl18')"
        )

    dates_full = sorted(df["datadate"].unique().tolist())
    data_start_date = getattr(args, "data_start_date", None)
    data_end_date = getattr(args, "data_end_date", None)
    date_offset = 0
    if data_start_date:
        cutoff = pd.Timestamp(data_start_date)
        date_offset = int(sum(1 for d in dates_full if pd.Timestamp(d) < cutoff))
        if date_offset >= len(dates_full):
            raise ValueError(
                f"{dataset}: data_start_date={data_start_date} filters out all dates "
                f"(last date={dates_full[-1]})"
            )
        df = df[df["datadate"] >= cutoff]
    dates = dates_full[date_offset:]
    if data_end_date:
        end_cutoff = pd.Timestamp(data_end_date)
        dates = [d for d in dates if pd.Timestamp(d) < end_cutoff]
        if not dates:
            raise ValueError(
                f"{dataset}: data_end_date={data_end_date} filters out all dates "
                f"(after applying data_start_date={data_start_date})"
            )
        df = df[df["datadate"] < end_cutoff]

    tickers = sorted(df["tic"].unique().tolist())
    if args.dtml_max_stocks > 0:
        tickers = tickers[: args.dtml_max_stocks]
    if not tickers:
        raise ValueError(f"{dataset} has no tickers")
    df = df[df["tic"].isin(tickers)]

    T = len(dates)
    n_stocks = len(tickers)
    raw_feature_dim = len(feature_cols)
    history_extras_mode = getattr(args, "history_extra_features", "none")
    history_extra_dim = HISTORY_EXTRA_DIM.get(history_extras_mode, 0)
    history_placement = getattr(args, "history_extra_placement", "pre_norm")

    pivot = df.pivot_table(index="datadate", columns="tic", values=needed, aggfunc="last", observed=False)
    pivot = pivot.reindex(index=dates)

    def wide(col: str) -> np.ndarray:
        return pivot[col].reindex(columns=tickers).to_numpy(dtype=np.float32)

    feature_wides = [wide(col) for col in feature_cols]
    label_wide = wide(label_col)
    close_wide = wide(close_col)
    stacked = np.stack([*feature_wides, label_wide, close_wide], axis=-1)
    stacked = np.where(np.isfinite(stacked), stacked, PLACEHOLDER_CUTOFF - 1.0).astype(np.float32)
    arrays = [stacked[:, j, :] for j in range(n_stocks)]

    # Market-index loading — shared logic for --include-market-index and
    # --history-extra-features label_return_marketidx. SPY.csv rows are
    # date-aligned to the FULL panel; slice by date_offset to match filter.
    market_index_ret_for_extra: np.ndarray | None = None
    _need_index = getattr(args, "include_market_index", False) or history_extras_mode == "label_return_marketidx"
    if _need_index:
        if dataset not in INDEX_CSV:
            raise ValueError(f"market-index requested but no index path for dataset={dataset}")
        idx_path = Path(args.data_root) / INDEX_CSV[dataset]
        idx_ret_full = load_index_returns_from_csv(idx_path, trim=0)
        idx_ret = idx_ret_full[date_offset:date_offset + T]
        if len(idx_ret) < T:
            idx_ret = np.concatenate([idx_ret, np.zeros(T - len(idx_ret), dtype=np.float32)])
        if getattr(args, "include_market_index", False):
            # Insert as broadcast column BEFORE label/close (matches CSV loader).
            for stock_i, arr in enumerate(arrays):
                T_arr = arr.shape[0]
                col = idx_ret[:T_arr] if T_arr <= len(idx_ret) else np.concatenate(
                    [idx_ret, np.zeros(T_arr - len(idx_ret), dtype=np.float32)]
                )
                raw_f = arr.shape[1] - 2
                arrays[stock_i] = np.concatenate(
                    [arr[:, :raw_f], col.reshape(-1, 1), arr[:, -2:]], axis=1
                ).astype(np.float32)
            raw_feature_dim += 1
        if history_extras_mode == "label_return_marketidx":
            market_index_ret_for_extra = idx_ret

    feature_dim = raw_feature_dim + history_extra_dim

    seq_len = args.dtml_seq_len
    horizon = max(1, int(getattr(args, "dtml_pred_horizon", 1)))
    n = T
    val_start_date = getattr(args, "val_start_date", None)
    test_start_date = getattr(args, "test_start_date", None)
    if val_start_date and test_start_date:
        val_cut = pd.Timestamp(val_start_date)
        test_cut = pd.Timestamp(test_start_date)
        train_idx = 0
        val_idx = int(sum(1 for d in dates if pd.Timestamp(d) < val_cut))
        test_idx = int(sum(1 for d in dates if pd.Timestamp(d) < test_cut))
        split_mode = "explicit_dates"
    else:
        train_idx = 0
        val_idx = int(n * 0.8)
        test_idx = int(n * 0.9)
        split_mode = "chronological_80_10_10"
    if not (seq_len < val_idx < test_idx < n):
        raise ValueError(f"{dataset}: invalid split with seq_len={seq_len}, n_dates={n}, "
                         f"train_idx={train_idx}, val_idx={val_idx}, test_idx={test_idx}")

    h_pad = horizon - 1
    split_date_indices = {
        "train": np.arange(max(seq_len, train_idx), max(seq_len, val_idx - h_pad), dtype=np.int64),
        "val": np.arange(max(seq_len, val_idx), max(seq_len, test_idx - h_pad), dtype=np.int64),
        "test": np.arange(max(seq_len, test_idx), max(seq_len, n - h_pad), dtype=np.int64),
    }
    split_date_indices["train"], train_full, train_capped = limit_indices(
        split_date_indices["train"], args.max_train, seed + 11
    )
    split_date_indices["val"], val_full, val_capped = limit_indices(
        split_date_indices["val"], args.max_val, seed + 23
    )
    split_date_indices["test"], test_full, test_capped = limit_indices(
        split_date_indices["test"], args.max_test, seed + 37
    )

    counters = {
        "skipped_zero_label": 0,
        "skipped_placeholder_history": 0,
        "skipped_short_ticker_cells": 0,
        "skipped_invalid_return": 0,
    }
    winsorize_q = getattr(args, "dtml_winsorize_q", 0.0)
    winsorize_applied = winsorize_arrays_by_train_quantiles(
        arrays, split_date_indices["train"], raw_feature_dim, winsorize_q,
    )
    label_anchor = str(getattr(args, "label_anchor", "prev"))
    momentum_window = int(getattr(args, "sup_momentum_window", 20))
    x_train, y_train, raw_y_train, mask_train, _ret_train, date_train, norm_return_train = _build_dtml_split(
        arrays, split_date_indices["train"], seq_len, feature_dim, counters, dataset,
        horizon=horizon, momentum_window=momentum_window, history_extras_mode=history_extras_mode,
        market_index_ret=market_index_ret_for_extra,
        label_anchor=label_anchor,
    )
    x_val, y_val, raw_y_val, mask_val, _ret_val, date_val, norm_return_val = _build_dtml_split(
        arrays, split_date_indices["val"], seq_len, feature_dim, counters, dataset,
        horizon=horizon, momentum_window=momentum_window, history_extras_mode=history_extras_mode,
        market_index_ret=market_index_ret_for_extra,
        label_anchor=label_anchor,
    )
    x_test, y_test, raw_y_test, mask_test, ret_test, date_test, norm_return_test = _build_dtml_split(
        arrays, split_date_indices["test"], seq_len, feature_dim, counters, dataset,
        horizon=horizon, momentum_window=momentum_window, history_extras_mode=history_extras_mode,
        market_index_ret=market_index_ret_for_extra,
        label_anchor=label_anchor,
    )
    _keep_last_n_raw = history_extra_dim if history_placement == "post_norm" else 0
    x_train, x_val, x_test = standardize_panel_splits(
        x_train, x_val, x_test, keep_last_n_raw=_keep_last_n_raw,
    )

    def positive_rate(y: np.ndarray, mask: np.ndarray) -> float:
        return float(y[mask].mean()) if mask.any() else float("nan")

    date_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]
    split_info: dict[str, object] = {
        "dataset": dataset,
        "experiment": "dtml",
        "pkl_path": str(pkl_path),
        "stocks": n_stocks,
        "stock_selection": (f"marketcap_pit_{mc_selection_info['ranking_date']}"
                            if mc_selection_info else "alphabetical"),
        "trading_dates": T,
        "date_start": date_strs[0],
        "date_end": date_strs[-1],
        "split_mode": split_mode,
        "train_start": date_strs[train_idx],
        "val_start": date_strs[val_idx],
        "test_start": date_strs[test_idx],
        "train_date_index": train_idx,
        "val_date_index": val_idx,
        "test_date_index": test_idx,
        "seq_len": seq_len,
        "feature_columns": feature_dim,
        "feature_names": ",".join(feature_cols),
        "label_column": label_col,
        "close_column": close_col,
        "input_tensor": "date_batch x seq_len x stocks x feature_columns",
        "label_mapping": (
            f"sign({label_col}) -> +1=1, -1=0, 0 masked" if horizon == 1
            else f"sign(close[t+{horizon - 1}]/close[t-1] - 1)"
        ),
        "pred_horizon": int(horizon),
        "normalization": "train_panel_standard_score",
        "winsorize_q": float(winsorize_q),
        "winsorize_pairs_applied": int(winsorize_applied),
        "train_full_count": train_full,
        "val_full_count": val_full,
        "test_full_count": test_full,
        "train_count": int(len(date_train)),
        "val_count": int(len(date_val)),
        "test_count": int(len(date_test)),
        "train_label_cells": int(mask_train.sum()),
        "val_label_cells": int(mask_val.sum()),
        "test_label_cells": int(mask_test.sum()),
        "train_capped": train_capped,
        "val_capped": val_capped,
        "test_capped": test_capped,
        "train_positive_rate": positive_rate(y_train, mask_train),
        "val_positive_rate": positive_rate(y_val, mask_val),
        "test_positive_rate": positive_rate(y_test, mask_test),
        "momentum_window": momentum_window,
        "train_norm_return_valid": int(np.isfinite(norm_return_train[mask_train]).sum()) if mask_train.any() else 0,
        **counters,
    }
    return DTMLPanelBundle(
        name=dataset,
        x_train=x_train,
        y_train=y_train,
        raw_y_train=raw_y_train,
        mask_train=mask_train,
        date_train=date_train,
        x_val=x_val,
        y_val=y_val,
        raw_y_val=raw_y_val,
        mask_val=mask_val,
        date_val=date_val,
        x_test=x_test,
        y_test=y_test,
        raw_y_test=raw_y_test,
        mask_test=mask_test,
        ret_test=ret_test,
        date_test=date_test,
        stock_names=tickers,
        split_info=split_info,
        norm_return_train=norm_return_train,
        norm_return_val=norm_return_val,
        norm_return_test=norm_return_test,
    )


def load_dtml_panel(args: argparse.Namespace, dataset: str, seed: int) -> DTMLPanelBundle:
    data_root = Path(args.data_root)
    panel_rel, dates_rel = DTML_DATASET_PATHS[dataset]
    panel_dir = data_root / panel_rel
    dates_path = data_root / dates_rel
    if not panel_dir.exists():
        raise FileNotFoundError(panel_dir)
    if not dates_path.exists():
        raise FileNotFoundError(dates_path)

    dates = read_dates(dates_path)
    train_idx, val_idx, test_idx, split_mode = dtml_split_indices(dataset, dates)
    files = sorted(panel_dir.glob("*.csv"))
    excluded_stocks = DTML_STOCK_EXCLUDE.get(dataset, set())
    if excluded_stocks:
        files = [f for f in files if f.stem not in excluded_stocks]
    if args.dtml_max_stocks > 0:
        files = files[: args.dtml_max_stocks]
    if not files:
        raise ValueError(f"No CSV files found under {panel_dir}")

    arrays = [pd.read_csv(path, header=None).to_numpy(dtype=np.float32) for path in files]

    # Trim the shared leading placeholder-prefix rows for datasets where every
    # stock starts with the same -123321 run. Both the panel arrays and the
    # dates list are sliced, and split indices are shifted (clamped at 0).
    trim = DTML_LEADING_TRIM.get(dataset, 0)
    if trim > 0:
        arrays = [a[trim:] for a in arrays]
        dates = dates[trim:]
        train_idx = max(0, train_idx - trim)
        val_idx = max(0, val_idx - trim)
        test_idx = max(0, test_idx - trim)

    # Optionally append a broadcast market-index-return channel BEFORE the label/close columns.
    # Each stock array grows by 1 feature col. All stocks share the same per-date value.
    # We use `close[t]/close[t-1] - 1` (no look-ahead — only uses info up to t).
    def _load_index_returns() -> np.ndarray:
        if dataset not in INDEX_CSV:
            raise ValueError(f"market-index requested but no index path for dataset={dataset}")
        return load_index_returns_from_csv(data_root / INDEX_CSV[dataset], trim=trim)

    if getattr(args, "include_market_index", False):
        idx_ret = _load_index_returns()
        for stock_i, arr in enumerate(arrays):
            T_arr = arr.shape[0]
            if T_arr <= len(idx_ret):
                col = idx_ret[:T_arr]
            else:
                col = np.concatenate([idx_ret, np.zeros(T_arr - len(idx_ret), dtype=np.float32)])
            raw_f = arr.shape[1] - 2
            arrays[stock_i] = np.concatenate(
                [arr[:, :raw_f], col.reshape(-1, 1), arr[:, -2:]], axis=1
            ).astype(np.float32)

    # For history_extras_mode='label_return_marketidx', load the market-index return
    # independently (may or may not overlap with --include-market-index above) and store
    # it as a separate array to be appended as an extra channel inside _build_dtml_split.
    _extras_mode_early = getattr(args, "history_extra_features", "none")
    market_index_ret_for_extra: np.ndarray | None = None
    if _extras_mode_early == "label_return_marketidx":
        market_index_ret_for_extra = _load_index_returns()

    feature_dims = {arr.shape[1] - 2 for arr in arrays}
    if len(feature_dims) != 1:
        raise ValueError(f"{dataset} has inconsistent feature dimensions: {sorted(feature_dims)}")
    raw_feature_dim = feature_dims.pop()
    if raw_feature_dim <= 0:
        raise ValueError(f"{dataset} has no feature columns before label/close columns")
    history_extras_mode = getattr(args, "history_extra_features", "none")
    history_extra_dim = HISTORY_EXTRA_DIM.get(history_extras_mode, 0)
    feature_dim = raw_feature_dim + history_extra_dim
    history_placement = getattr(args, "history_extra_placement", "pre_norm")

    seq_len = args.dtml_seq_len
    horizon = max(1, int(getattr(args, "dtml_pred_horizon", 1)))
    h_pad = horizon - 1
    n_dates = len(dates)
    split_date_indices = {
        "train": np.arange(max(seq_len, train_idx), max(seq_len, val_idx - h_pad), dtype=np.int64),
        "val": np.arange(max(seq_len, val_idx), max(seq_len, test_idx - h_pad), dtype=np.int64),
        "test": np.arange(max(seq_len, test_idx), max(seq_len, n_dates - h_pad), dtype=np.int64),
    }
    split_date_indices["train"], train_full, train_capped = limit_indices(
        split_date_indices["train"], args.max_train, seed + 11
    )
    split_date_indices["val"], val_full, val_capped = limit_indices(
        split_date_indices["val"], args.max_val, seed + 23
    )
    split_date_indices["test"], test_full, test_capped = limit_indices(
        split_date_indices["test"], args.max_test, seed + 37
    )

    counters = {
        "skipped_zero_label": 0,
        "skipped_placeholder_history": 0,
        "skipped_short_ticker_cells": 0,
        "skipped_invalid_return": 0,
    }

    winsorize_q = getattr(args, "dtml_winsorize_q", 0.0)
    winsorize_applied = winsorize_arrays_by_train_quantiles(
        arrays, split_date_indices["train"], raw_feature_dim, winsorize_q,
    )

    label_anchor = str(getattr(args, "label_anchor", "prev"))
    momentum_window = int(getattr(args, "sup_momentum_window", 20))
    x_train, y_train, raw_y_train, mask_train, _ret_train, date_train, norm_return_train = _build_dtml_split(
        arrays, split_date_indices["train"], seq_len, feature_dim, counters, dataset,
        horizon=horizon, momentum_window=momentum_window, history_extras_mode=history_extras_mode,
        market_index_ret=market_index_ret_for_extra,
        label_anchor=label_anchor,
    )
    x_val, y_val, raw_y_val, mask_val, _ret_val, date_val, norm_return_val = _build_dtml_split(
        arrays, split_date_indices["val"], seq_len, feature_dim, counters, dataset,
        horizon=horizon, momentum_window=momentum_window, history_extras_mode=history_extras_mode,
        market_index_ret=market_index_ret_for_extra,
        label_anchor=label_anchor,
    )
    x_test, y_test, raw_y_test, mask_test, ret_test, date_test, norm_return_test = _build_dtml_split(
        arrays, split_date_indices["test"], seq_len, feature_dim, counters, dataset,
        horizon=horizon, momentum_window=momentum_window, history_extras_mode=history_extras_mode,
        market_index_ret=market_index_ret_for_extra,
        label_anchor=label_anchor,
    )
    _keep_last_n_raw = history_extra_dim if history_placement == "post_norm" else 0
    x_train, x_val, x_test = standardize_panel_splits(
        x_train, x_val, x_test, keep_last_n_raw=_keep_last_n_raw,
    )

    def positive_rate(y: np.ndarray, mask: np.ndarray) -> float:
        return float(y[mask].mean()) if mask.any() else float("nan")

    stock_names = [path.stem for path in files]
    split_info: dict[str, object] = {
        "dataset": dataset,
        "experiment": "dtml",
        "panel_dir": str(panel_dir),
        "dates_path": str(dates_path),
        "stocks": len(files),
        "trading_dates": len(dates),
        "date_start": dates[0],
        "date_end": dates[-1],
        "split_mode": split_mode,
        "train_start": dates[train_idx],
        "val_start": dates[val_idx],
        "test_start": dates[test_idx],
        "train_date_index": train_idx,
        "val_date_index": val_idx,
        "test_date_index": test_idx,
        "seq_len": seq_len,
        "feature_columns": feature_dim,
        "input_tensor": "date_batch x seq_len x stocks x feature_columns",
        "label_mapping": (
            "-1->0, +1->1, 0 masked" if horizon == 1
            else f"sign(close[t+{horizon - 1}]/close[t-1] - 1)"
        ),
        "pred_horizon": int(horizon),
        "normalization": "train_panel_standard_score",
        "winsorize_q": float(winsorize_q),
        "winsorize_pairs_applied": int(winsorize_applied),
        "train_full_count": train_full,
        "val_full_count": val_full,
        "test_full_count": test_full,
        "train_count": int(len(date_train)),
        "val_count": int(len(date_val)),
        "test_count": int(len(date_test)),
        "train_label_cells": int(mask_train.sum()),
        "val_label_cells": int(mask_val.sum()),
        "test_label_cells": int(mask_test.sum()),
        "train_capped": train_capped,
        "val_capped": val_capped,
        "test_capped": test_capped,
        "train_positive_rate": positive_rate(y_train, mask_train),
        "val_positive_rate": positive_rate(y_val, mask_val),
        "test_positive_rate": positive_rate(y_test, mask_test),
        "momentum_window": momentum_window,
        "train_norm_return_valid": int(np.isfinite(norm_return_train[mask_train]).sum()) if mask_train.any() else 0,
        **counters,
    }
    return DTMLPanelBundle(
        name=dataset,
        x_train=x_train,
        y_train=y_train,
        raw_y_train=raw_y_train,
        mask_train=mask_train,
        date_train=date_train,
        x_val=x_val,
        y_val=y_val,
        raw_y_val=raw_y_val,
        mask_val=mask_val,
        date_val=date_val,
        x_test=x_test,
        y_test=y_test,
        raw_y_test=raw_y_test,
        mask_test=mask_test,
        ret_test=ret_test,
        date_test=date_test,
        stock_names=stock_names,
        split_info=split_info,
        norm_return_train=norm_return_train,
        norm_return_val=norm_return_val,
        norm_return_test=norm_return_test,
    )


def make_dtml_loader(
    x: np.ndarray,
    y: np.ndarray,
    raw_y: np.ndarray,
    mask: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    norm_return: np.ndarray | None = None,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        DTMLPanelDataset(x, y, raw_y, mask, norm_return=norm_return),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


