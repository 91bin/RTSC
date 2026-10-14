#!/usr/bin/env python3
"""Pre-bake per-dataset test-window close price matrices for stagger_portfolio.py
--entry-offset > 0.

Reads the same panel via FTTCL loader as the model runners, extracts the test-
period close price series aligned with the npz test dates, and saves as
`<out-dir>/close_prices_<DATASET>.npz` (field: close, shape (T_test, N_stocks)).

Supports:
  * Fixed-split datasets (ACL18/KDD17/NDX100/CSI300/NI225/FTSE100) via
    load_dtml_panel (matches every model runner's panel).
  * NASDAQ_TOP_175 rolling fold via load_dtml_panel_from_pkl with per-fold
    date args (--fold, --data-start/end/val/test-start-date etc.).

Usage examples:
  # 6-panel fixed split
  python3 baseline/run/bake_close_prices.py \\
      --datasets ACL18 KDD17 NDX100 CSI300 NI225 FTSE100 \\
      --out-dir /app/result/close_prices/6panel

  # NASDAQ_TOP_175 fold 17
  python3 baseline/run/bake_close_prices.py \\
      --datasets NASDAQ_TOP_175 \\
      --data-start-date 2010-01-01 --data-end-date 2018-07-01 \\
      --val-start-date 2013-01-01 --test-start-date 2017-01-01 \\
      --marketcap-ranking-date 2010-01-01 --exchange-filter 14 \\
      --dtml-max-stocks 175 \\
      --out-dir /app/result/close_prices/nasdaq_fold17
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model"))

from data import load_dtml_panel, load_dtml_panel_from_pkl  # noqa: E402
from constants import CUSTOM_PKL_DATASETS, DTML_DATASET_PATHS  # noqa: E402


def _mk_args(runner_args):
    return SimpleNamespace(
        data_root=runner_args.data_root,
        dtml_max_stocks=runner_args.dtml_max_stocks,
        include_market_index=True,
        history_extra_features="label_return_marketidx",
        history_extra_placement="post_norm",
        dtml_seq_len=40,
        dtml_pred_horizon=10,
        max_train=0, max_val=0, max_test=0,
        dtml_winsorize_q=0.0,
        sup_momentum_window=20,
        data_start_date=runner_args.data_start_date,
        data_end_date=runner_args.data_end_date,
        val_start_date=runner_args.val_start_date,
        test_start_date=runner_args.test_start_date,
        marketcap_ranking_date=runner_args.marketcap_ranking_date,
        exchange_filter=runner_args.exchange_filter,
    )


_PLACEHOLDER_CUTOFF = -1e5   # matches FTTCL placeholder marker (-123321.0)


def _extract_close_test_from_panel(args, dataset, bundle, hold_days=10):
    """Extract daily close prices for the test window directly from the
    per-stock panel CSVs (bundle only carries H-day returns, not daily prices).

    Returns close of shape (T_test + hold_days, N_stocks) aligned with
    bundle.date_test[0..T_test-1] and continuing hold_days rows past T_test
    (needed for close[t+hold_days] on the last sleeve).
    """
    import pandas as pd
    from pathlib import Path
    from constants import DTML_DATASET_PATHS, DTML_STOCK_EXCLUDE, DTML_LEADING_TRIM
    from data import read_dates, dtml_split_indices

    data_root = Path(args.data_root)
    panel_rel, dates_rel = DTML_DATASET_PATHS[dataset]
    panel_dir = data_root / panel_rel
    dates = read_dates(data_root / dates_rel)
    train_idx, val_idx, test_idx, _ = dtml_split_indices(dataset, dates)

    files = sorted(panel_dir.glob("*.csv"))
    excluded = DTML_STOCK_EXCLUDE.get(dataset, set())
    if excluded:
        files = [f for f in files if f.stem not in excluded]
    if args.dtml_max_stocks > 0:
        files = files[: args.dtml_max_stocks]

    trim = DTML_LEADING_TRIM.get(dataset, 0)
    test_idx_local = max(0, test_idx - trim)
    T_test = int(np.asarray(bundle.mask_test).shape[0])
    end = test_idx_local + T_test + hold_days

    arrs = []
    for f in files:
        a = pd.read_csv(f, header=None).to_numpy(dtype=np.float64)
        if trim > 0:
            a = a[trim:]
        arrs.append(a)
    N = len(arrs)
    close = np.full((T_test + hold_days, N), np.nan, dtype=np.float64)
    for i, a in enumerate(arrs):
        seg = a[test_idx_local:min(end, a.shape[0]), -1]
        L = seg.shape[0]
        close[:L, i] = np.where(seg > _PLACEHOLDER_CUTOFF, seg, np.nan)
    return close


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="/data/cl_stock")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    # Optional args for pkl-loader datasets (NASDAQ_TOP_175 rolling)
    ap.add_argument("--data-start-date", default=None)
    ap.add_argument("--data-end-date",   default=None)
    ap.add_argument("--val-start-date",  default=None)
    ap.add_argument("--test-start-date", default=None)
    ap.add_argument("--marketcap-ranking-date", default=None)
    ap.add_argument("--exchange-filter", type=int, nargs="+", default=None)
    ap.add_argument("--dtml-max-stocks", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ns = _mk_args(args)

    for ds in args.datasets:
        try:
            if ds in CUSTOM_PKL_DATASETS:
                bundle = load_dtml_panel_from_pkl(ns, ds, seed=21)
            elif ds in DTML_DATASET_PATHS:
                bundle = load_dtml_panel(ns, ds, seed=21)
            else:
                print(f"[skip] {ds}: unknown loader")
                continue
        except Exception as e:
            print(f"[fail] {ds}: {e!r}")
            continue
        close = _extract_close_test_from_panel(args, ds, bundle)
        out = out_dir / f"close_prices_{ds}.npz"
        np.savez_compressed(out, close=close.astype(np.float32))
        print(f"[write] {out}  shape={close.shape}")


if __name__ == "__main__":
    raise SystemExit(main())
