"""Per-fold IC / RankIC / LS-AR for the NASDAQ_TOP_175 rolling experiment.

For each (model, fold, seed):
  * IC       = cross-sectional Pearson corr(pred, shifted_raw_y) then mean over test days
  * RankIC   = same with Spearman ranks
  * LS-AR    = long-short Option A stride=9 annualized return (K=10 each leg, 30 bps)

`shifted_raw_y[t, i] = close[t+10, i] / close[t+1, i] - 1` (matches Option A stride=9
backtest and MASTER's Qlib LABEL0 target — same reference for every model).

Aggregation:
  per model → (16 folds x 10 seeds = 160 samples) mean & std of IC/RankIC/LS-AR.

Writes /app/result/paper_table_results/tables/rolling_ic_lsar.csv
  columns: model, ic_mean, ic_std, rankic_mean, rankic_std,
           lsar_mean_pct, lsar_std_pct
"""
from __future__ import annotations
import math
import pickle
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from scipy.stats import rankdata

sys.path.insert(0, '/app/model')
from data import load_dtml_panel_from_pkl

FOLDS = list(range(17, 33))
SEEDS = list(range(21, 31))
K = 10
HOLD = 10
ENTRY_OFFSET = 1
STRIDE = 9
COST_BPS = 30.0
COST_RATE = COST_BPS / 10000.0

DS = 'NASDAQ_TOP_175'
ROLLING_BASE  = Path('/app/result/nasdaq175_rolling')
BASELINE_BASE = Path('/app/result/nasdaq175_baselines')

MODELS = [
    ('RTSC (ours)',  ROLLING_BASE,                       DS),
    ('MASTER',       BASELINE_BASE / 'MASTER_dur9',      DS),
    ('DTML',         BASELINE_BASE / 'DTML',             DS),
    ('TS2Vec',       BASELINE_BASE / 'TS2Vec',           DS),
    ('StockMixer',   BASELINE_BASE / 'StockMixer',       DS),
    ('TCN',          BASELINE_BASE / 'TCN',              DS),
    ('iTransformer', BASELINE_BASE / 'iTransformer',     DS),
    ('Adv-ALSTM',    BASELINE_BASE / 'Adv-ALSTM',        DS),
]


def fold_dates(fold):
    ts = date(2006, 1, 1) + relativedelta(months=6 * (fold - 1))
    val = ts + relativedelta(years=3)
    test = val + relativedelta(years=1)
    end = test + relativedelta(months=6)
    return pd.Timestamp(ts), pd.Timestamp(val), pd.Timestamp(test), pd.Timestamp(end)


def _shift_raw_y(close_ext, T_orig):
    """close_ext shape (T_ext, N). Return shifted_raw of shape (T_orig, N).
    shifted[t, i] = close_ext[t+HOLD, i] / close_ext[t+ENTRY_OFFSET, i] - 1
    for t in [0, T_orig), assuming close_ext has enough tail (T_ext >= T_orig + HOLD).
    """
    N = close_ext.shape[1]
    out = np.full((T_orig, N), np.nan, dtype=np.float64)
    for t in range(T_orig):
        exit_ = close_ext[t + HOLD]
        entry = close_ext[t + ENTRY_OFFSET]
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.where((entry > 0) & np.isfinite(entry) & np.isfinite(exit_),
                         exit_ / entry - 1.0, np.nan)
        out[t] = r
    return out


def _daily_ic(prob, mask, raw_y):
    """Per-day cross-sectional IC/RankIC. Skip days with <3 valid stocks
    or degenerate variance. Returns (list_ic, list_rankic)."""
    ics, rks = [], []
    T = prob.shape[0]
    for t in range(T):
        m = mask[t] & np.isfinite(prob[t]) & np.isfinite(raw_y[t])
        if m.sum() < 3:
            continue
        p = prob[t, m]; y = raw_y[t, m]
        if np.std(p) < 1e-12 or np.std(y) < 1e-12:
            continue
        ics.append(float(np.corrcoef(p, y)[0, 1]))
        rp = rankdata(p); ry = rankdata(y)
        if np.std(rp) < 1e-12 or np.std(ry) < 1e-12:
            continue
        rks.append(float(np.corrcoef(rp, ry)[0, 1]))
    return ics, rks


def _ls_sub(prob, mask, raw_y, top_k, hold, cost_bps, off, stride):
    cost_rate = cost_bps / 10000.0
    T = prob.shape[0]
    prev_wL, prev_wS = {}, {}
    per_reb = []
    for t in range(off, T - hold + 1, stride):
        m = mask[t] & np.isfinite(raw_y[t]) & np.isfinite(prob[t])
        if int(m.sum()) < 2 * top_k:
            continue
        idx = np.flatnonzero(m); order = np.argsort(prob[t, idx])
        bot = idx[order[:top_k]]; top = idx[order[-top_k:]]
        gross = float(np.mean(raw_y[t, top])) - float(np.mean(raw_y[t, bot]))
        wL = {int(a): 1.0 / top_k for a in top}
        wS = {int(a): 1.0 / top_k for a in bot}
        aL = set(wL) | set(prev_wL); aS = set(wS) | set(prev_wS)
        ow  = 0.5 * sum(abs(wL.get(a, 0.) - prev_wL.get(a, 0.)) for a in aL)
        ow += 0.5 * sum(abs(wS.get(a, 0.) - prev_wS.get(a, 0.)) for a in aS)
        per_reb.append(gross - cost_rate * ow)
        prev_wL, prev_wS = wL, wS
    if (prev_wL or prev_wS) and cost_rate > 0 and per_reb:
        per_reb[-1] -= cost_rate * 0.5 * (
            sum(abs(v) for v in prev_wL.values())
            + sum(abs(v) for v in prev_wS.values())
        )
    return per_reb


def _seed_lsar_pct(prob, mask, raw_y):
    """Per-seed Option A stride=9 LS annualized return (%)."""
    T = prob.shape[0]
    subs_cum = []
    for off in range(STRIDE):
        rebs = _ls_sub(prob, mask, raw_y, K, HOLD, COST_BPS, off, STRIDE)
        if not rebs:
            continue
        subs_cum.append(float(np.prod([1.0 + r for r in rebs]) - 1.0))
    if not subs_cum:
        return float('nan')
    port_cum = float(np.mean(subs_cum))
    ann = (1 + port_cum) ** (252.0 / T) - 1.0 if port_cum > -1.0 else float('nan')
    return ann * 100


# ------------------------------------------------------------------
print('loading pkl ...', flush=True)
with open('/data/cl_stock/custom_usa/price_US.pkl', 'rb') as f:
    bundle = pickle.load(f)
df = bundle if isinstance(bundle, pd.DataFrame) else bundle['data']
df['datadate'] = pd.to_datetime(df['datadate'])
df = df[df['exchg'] == 14].copy()
if 'marketcap' not in df.columns:
    df['marketcap'] = df['cshoc'] * df['prccd']
df['adj_close'] = df['prccd'] / df['ajexdi']
close_wide = df.pivot_table(index='datadate', columns='tic',
                            values='adj_close', aggfunc='last').sort_index()
all_dates = close_wide.index.tolist()

# Pre-cache each fold's (test_dates_ext, close_p_ext, tickers_avail, col_idx, mask_loader)
fold_cache = {}
for fold in FOLDS:
    ts_train, ts_val, ts_test, ts_end = fold_dates(fold)
    loader_args = SimpleNamespace(
        data_root='/data/cl_stock',
        dtml_max_stocks=175, dtml_seq_len=40, dtml_pred_horizon=10,
        max_train=0, max_val=0, max_test=0, dtml_winsorize_q=0.0,
        history_extra_features='label_return_marketidx',
        history_extra_placement='post_norm',
        include_market_index=True, sup_momentum_window=20,
        data_start_date=str(ts_train.date()), data_end_date=str(ts_end.date()),
        val_start_date=str(ts_val.date()), test_start_date=str(ts_test.date()),
        marketcap_ranking_date=str(ts_train.date()), exchange_filter=[14],
    )
    b = load_dtml_panel_from_pkl(loader_args, DS, 21)
    tickers_loader = list(b.stock_names)
    mask_loader = b.mask_test.astype(bool)
    T_orig = mask_loader.shape[0]
    test_dates_orig = [d for d in all_dates if ts_test <= d < ts_end][:T_orig]
    if len(test_dates_orig) < T_orig:
        T_orig = len(test_dates_orig); mask_loader = mask_loader[:T_orig]
    last_idx = all_dates.index(test_dates_orig[-1])
    tail = all_dates[last_idx + 1: last_idx + 1 + HOLD + 2]
    test_dates_ext = test_dates_orig + tail
    tickers_avail = [t for t in tickers_loader if t in close_wide.columns]
    col_idx = [i for i, t in enumerate(tickers_loader) if t in close_wide.columns]
    close_p_ext = close_wide.loc[test_dates_ext, tickers_avail].to_numpy(dtype=np.float64)
    mask_orig = (mask_loader[:, col_idx]
                 & np.isfinite(close_p_ext[:T_orig])
                 & (close_p_ext[:T_orig] > 0))
    shifted_raw_y = _shift_raw_y(close_p_ext, T_orig)
    fold_cache[fold] = dict(
        T_orig=T_orig, tickers_avail=tickers_avail, col_idx=col_idx,
        mask_orig=mask_orig, shifted_raw_y=shifted_raw_y,
    )
    print(f'  fold {fold}: T_orig={T_orig}  N={len(tickers_avail)}', flush=True)


# ------------------------------------------------------------------
rows_flat = []          # per (model, fold, seed) row
rows_summary = []       # per-model aggregate

for model_name, root, npz_ds in MODELS:
    ic_all, rk_all, ls_all = [], [], []
    print(f'\n=== {model_name} ===', flush=True)
    for fold in FOLDS:
        info = fold_cache[fold]
        T_orig = info['T_orig']
        mask_orig = info['mask_orig']
        shifted_raw_y = info['shifted_raw_y']
        pred_dir = root / f'fold{fold}'
        if not pred_dir.exists():
            print(f'  fold{fold}: no dir {pred_dir}'); continue
        pred_subdir = pred_dir / 'predictions'
        if not pred_subdir.is_dir():
            pred_subdir = pred_dir
        for s in SEEDS:
            p = pred_subdir / f'test_predictions_{npz_ds}_seed{s}.npz'
            if not p.exists():
                continue
            d = np.load(p)
            prob = np.asarray(d['test_prob' if 'test_prob' in d.files else 'prob'],
                              dtype=np.float64)
            mask = np.asarray(d['test_mask' if 'test_mask' in d.files else 'mask'],
                              dtype=bool)
            if prob.shape[0] > T_orig:
                prob = prob[:T_orig]; mask = mask[:T_orig]
            elif prob.shape[0] < T_orig:
                Tp = prob.shape[0]
                pf = np.zeros((T_orig, prob.shape[1])); pf[:Tp] = prob
                mf = np.zeros((T_orig, mask.shape[1]), dtype=bool); mf[:Tp] = mask
                prob, mask = pf, mf
            N_min = min(prob.shape[1], mask_orig.shape[1])
            prob_a = prob[:, :N_min]
            mask_a = mask[:, :N_min] & mask_orig[:, :N_min]
            raw_a = shifted_raw_y[:, :N_min]
            ics, rks = _daily_ic(prob_a, mask_a, raw_a)
            ic_seed = float(np.mean(ics)) if ics else float('nan')
            rk_seed = float(np.mean(rks)) if rks else float('nan')
            ls_seed = _seed_lsar_pct(prob_a, mask_a, raw_a)
            rows_flat.append(dict(model=model_name, fold=fold, seed=s,
                                  ic=ic_seed, rankic=rk_seed, lsar_pct=ls_seed))
            if np.isfinite(ic_seed):  ic_all.append(ic_seed)
            if np.isfinite(rk_seed):  rk_all.append(rk_seed)
            if np.isfinite(ls_seed):  ls_all.append(ls_seed)
    def _m(v): return float(np.mean(v)) if v else float('nan')
    def _s(v): return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    rec = dict(
        model=model_name,
        n_samples=len(ic_all),
        ic_mean=_m(ic_all), ic_std=_s(ic_all),
        rankic_mean=_m(rk_all), rankic_std=_s(rk_all),
        lsar_mean_pct=_m(ls_all), lsar_std_pct=_s(ls_all),
    )
    rows_summary.append(rec)
    print(f'  IC={rec["ic_mean"]:+.4f}±{rec["ic_std"]:.4f}  '
          f'RankIC={rec["rankic_mean"]:+.4f}±{rec["rankic_std"]:.4f}  '
          f'LS-AR={rec["lsar_mean_pct"]:+7.2f}%±{rec["lsar_std_pct"]:5.2f}  n={rec["n_samples"]}')

out_dir = Path('/app/result/paper_table_results/tables')
out_dir.mkdir(parents=True, exist_ok=True)

out_flat = out_dir / 'rolling_ic_lsar_per_fold_seed.csv'
pd.DataFrame(rows_flat).to_csv(out_flat, index=False)
print(f'\n[write] {out_flat}  ({len(rows_flat)} rows)')

out_sum = out_dir / 'rolling_ic_lsar.csv'
pd.DataFrame(rows_summary).to_csv(out_sum, index=False)
print(f'[write] {out_sum}  ({len(rows_summary)} rows)')
