"""NASDAQ_TOP_175 rolling cumulative-return plot under Option A stride=9
execution:

  * entry at close[t+1] (T+1, leakage-safe)
  * exit at close[t+10]  (10-day duration → 9 close-to-close days held)
  * rebalance stride = 9 → 9 parallel sub-portfolios, no idle capital
  * daily mark-to-market using price PKL close prices
  * per-fold sub-portfolio averaging, then compounded across folds

Compares RTSC-Former vs 7 baselines vs 1/N equal-weight vs Random selection.

Writes the rolling PNG under the rolling output directory.
"""
from __future__ import annotations
import pickle
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

sys.path.insert(0, '/app/model')
from data import load_dtml_panel_from_pkl

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

FOLDS = list(range(17, 33))
SEEDS = list(range(21, 31))
K = 10
HOLD = 10
ENTRY_OFFSET = 1
STRIDE = 9
COST_BPS = 30.0
COST_RATE = COST_BPS / 10000.0
RNG_BASE = 1000
TAIL_EXTEND = 10          # ≥ HOLD; enough extra days for the last sleeve to exit

DS = 'NASDAQ_TOP_175'
ROLLING_BASE = Path('/app/result/nasdaq175_rolling')
BASELINE_BASE = Path('/app/result/nasdaq175_baselines')

STRATEGIES = [
    ('RTSC (ours)',   ROLLING_BASE,                       DS,  '#d62728', '-',  2.4),
    ('MASTER',        BASELINE_BASE / 'MASTER_dur9',      DS, '#1f77b4', '-',  1.4),
    ('DTML',          BASELINE_BASE / 'DTML',             DS,  '#ff7f0e', '-',  1.4),
    ('TS2Vec',        BASELINE_BASE / 'TS2Vec',           DS,  '#9467bd', '-',  1.4),
    ('StockMixer',    BASELINE_BASE / 'StockMixer',       DS,  '#8c564b', '-',  1.4),
    ('TCN',           BASELINE_BASE / 'TCN',              DS,  '#e377c2', '-',  1.4),
    ('iTransformer',  BASELINE_BASE / 'iTransformer',     DS,  '#bcbd22', '-',  1.4),
    ('Adv-ALSTM',     BASELINE_BASE / 'Adv-ALSTM',        DS,  '#17becf', '-',  1.4),
    ('Equal weight',  None,                               None,      '#7f7f7f', '--', 1.3),
    ('Random',        None,                               None,      '#000000', ':',  1.0),
]

# Strategy names that should get emphasized markers along the line
HIGHLIGHT = {'RTSC (ours)'}


def fold_dates(fold):
    ts = date(2006, 1, 1) + relativedelta(months=6 * (fold - 1))
    val = ts + relativedelta(years=3)
    test = val + relativedelta(years=1)
    end = test + relativedelta(months=6)
    return pd.Timestamp(ts), pd.Timestamp(val), pd.Timestamp(test), pd.Timestamp(end)


def stagger_option_a_daily_equity(prob, mask, close_p, T_orig, T_ext):
    """Option A stride=9 daily mark-to-market equity for one fold.

    STRIDE parallel sub-portfolios: sub `off` opens new sleeves at
    day t=off, off+STRIDE, off+2*STRIDE, ... Each sleeve:
       enter at close[t+ENTRY_OFFSET], exit at close[t+HOLD]
       held for HOLD - ENTRY_OFFSET close-to-close days.

    Between rebalances the sleeve is marked-to-market daily by the mean
    daily return of the held stocks. Sub-portfolio equities are averaged
    across offsets to get the fold's daily equity curve.
    """
    N = mask.shape[1]
    sub_eq = np.ones((STRIDE, T_ext), dtype=np.float64)
    for off in range(STRIDE):
        prev_w = np.zeros(N, dtype=np.float64)
        equity = 1.0
        last_touched = -1
        # Sleeves start at day t; entry executes at t+ENTRY_OFFSET
        for t in range(off, T_orig, STRIDE):
            entry = t + ENTRY_OFFSET
            exit_ = t + HOLD
            if exit_ >= T_ext:
                break
            m = mask[t].copy()
            if prob is None:
                pick = np.flatnonzero(m)
            else:
                m &= np.isfinite(prob[t])
                idx = np.flatnonzero(m)
                if len(idx) < 1:
                    sub_eq[off, t:exit_] = equity
                    last_touched = exit_ - 1
                    continue
                k_use = min(K, len(idx))
                pick = idx[np.argsort(-prob[t, idx])[:k_use]]
            if len(pick) == 0:
                sub_eq[off, t:exit_] = equity
                last_touched = exit_ - 1
                continue
            curr_w = np.zeros(N)
            curr_w[pick] = 1.0 / len(pick)
            one_way = 0.5 * float(np.abs(curr_w - prev_w).sum())
            equity *= (1.0 - COST_RATE * one_way)
            # Fill flat from prediction day t up to entry (no position marked)
            for day in range(t, entry + 1):
                if 0 <= day < T_ext:
                    sub_eq[off, day] = equity
            # Daily mark-to-market from entry+1 to exit
            for day in range(entry + 1, exit_ + 1):
                px_now = close_p[day, pick]
                px_prev = close_p[day - 1, pick]
                with np.errstate(divide='ignore', invalid='ignore'):
                    dr_per = np.where(
                        (px_prev > 0) & np.isfinite(px_now) & np.isfinite(px_prev),
                        px_now / px_prev - 1.0, 0.0)
                equity *= (1.0 + float(np.mean(dr_per)))
                sub_eq[off, day] = equity
            prev_w = curr_w
            last_touched = exit_
        # Extrapolate flat after last sleeve
        if last_touched >= 0 and last_touched + 1 < T_ext:
            sub_eq[off, last_touched + 1:T_ext] = equity
    return sub_eq.mean(axis=0)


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

per_strategy_daily_equity = {label: [] for label, *_ in STRATEGIES}
per_strategy_dates_ext = []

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
        T_orig = len(test_dates_orig)
        mask_loader = mask_loader[:T_orig]
    last_idx = all_dates.index(test_dates_orig[-1])
    extended = all_dates[last_idx + 1: last_idx + 1 + TAIL_EXTEND]
    test_dates_ext = test_dates_orig + extended
    T_ext = len(test_dates_ext)
    tickers_avail = [t for t in tickers_loader if t in close_wide.columns]
    col_idx = [i for i, t in enumerate(tickers_loader) if t in close_wide.columns]
    close_p_ext = close_wide.loc[test_dates_ext, tickers_avail].to_numpy()
    mask_orig = (mask_loader[:, col_idx]
                 & np.isfinite(close_p_ext[:T_orig])
                 & (close_p_ext[:T_orig] > 0))
    print(f'fold {fold} T_orig={T_orig} T_ext={T_ext} N_avail={len(tickers_avail)}',
          flush=True)

    per_strategy_dates_ext.append(test_dates_ext)
    for label, root, npz_ds, *_ in STRATEGIES:
        if label == 'Equal weight':
            eq = stagger_option_a_daily_equity(None, mask_orig, close_p_ext, T_orig, T_ext)
        elif label == 'Random':
            seed_eq = []
            for si, s in enumerate(SEEDS):
                rng = np.random.default_rng(RNG_BASE + fold * 100 + si)
                prob_rand = rng.random((T_orig, mask_orig.shape[1]))
                seed_eq.append(stagger_option_a_daily_equity(
                    prob_rand, mask_orig, close_p_ext, T_orig, T_ext))
            eq = np.mean(seed_eq, axis=0)
        else:
            # Locate npz dir: model may or may not use predictions/ subdir
            fold_root = root / f'fold{fold}'
            pred_dir = fold_root / 'predictions'
            if not pred_dir.is_dir():
                pred_dir = fold_root
            seed_eq = []
            for s in SEEDS:
                p = pred_dir / f'test_predictions_{npz_ds}_seed{s}.npz'
                if not p.exists():
                    continue
                d_ = np.load(p)
                prob_key = 'test_prob' if 'test_prob' in d_.files else 'prob'
                mask_key = 'test_mask' if 'test_mask' in d_.files else 'mask'
                prob_npz = np.asarray(d_[prob_key], dtype=np.float64)
                mask_npz = np.asarray(d_[mask_key], dtype=bool)
                if prob_npz.shape[0] > T_orig:
                    prob_npz = prob_npz[:T_orig]
                    mask_npz = mask_npz[:T_orig]
                elif prob_npz.shape[0] < T_orig:
                    pf = np.zeros((T_orig, prob_npz.shape[1]))
                    pf[:prob_npz.shape[0]] = prob_npz
                    mf = np.zeros((T_orig, mask_npz.shape[1]), dtype=bool)
                    mf[:mask_npz.shape[0]] = mask_npz
                    prob_npz, mask_npz = pf, mf
                N_min = min(prob_npz.shape[1], mask_orig.shape[1])
                seed_eq.append(stagger_option_a_daily_equity(
                    prob_npz[:, :N_min],
                    mask_npz[:, :N_min] & mask_orig[:, :N_min],
                    close_p_ext[:, :N_min], T_orig, T_ext))
            if seed_eq:
                eq = np.mean(seed_eq, axis=0)
            else:
                print(f'  [warn] {label} fold{fold}: no npz found under {pred_dir}',
                      flush=True)
                eq = np.ones(T_ext)
        per_strategy_daily_equity[label].append(eq)


start_date = pd.Timestamp('2018-01-01')
fig, ax = plt.subplots(figsize=(13, 7))
print()
print('=' * 80)
print(f'Option A stride=9 (K={K}, HOLD={HOLD}, ENTRY_OFFSET={ENTRY_OFFSET}, '
      f'STRIDE={STRIDE}, cost={COST_BPS}bps)')
print('=' * 80)
for label, _, _, color, ls, lw in STRATEGIES:
    dates_all, equity_all = [], []
    cum_multiplier = 1.0
    for dts_ext, eq in zip(per_strategy_dates_ext, per_strategy_daily_equity[label]):
        dates_all.extend(dts_ext)
        equity_all.extend((eq * cum_multiplier).tolist())
        cum_multiplier *= float(eq[-1])
    total = cum_multiplier - 1.0
    n_years = (dates_all[-1] - start_date).days / 365.25
    ann = (1 + total) ** (1.0 / n_years) - 1.0 if n_years > 0 else float('nan')
    print(f'  {label:<15s}  total={total*100:+8.2f}%  ann={ann*100:+7.2f}%  '
          f'cum_x={cum_multiplier:6.4f}')
    if label in HIGHLIGHT:
        ax.plot(dates_all, equity_all, label=label, color=color,
                linestyle=ls, linewidth=lw, alpha=0.95,
                marker='^', markersize=8, markerfacecolor=color,
                markeredgecolor='white', markeredgewidth=1.0,
                markevery=max(1, len(dates_all) // 30))
    else:
        ax.plot(dates_all, equity_all, label=label, color=color,
                linestyle=ls, linewidth=lw, alpha=0.9)

ax.axhline(1.0, color='black', linewidth=0.4, alpha=0.4)
ax.set_ylabel('Cumulative equity (start = 1.0)', fontsize=11)
ax.set_xlabel('Date', fontsize=11)
ax.set_title(f'NASDAQ TOP-175 rolling — Option A stride={STRIDE} '
             f'(K={K}, {COST_BPS:.0f}bps, {len(FOLDS)} folds)',
             fontsize=12)
ax.legend(loc='upper left', fontsize=9, ncol=2)
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.tight_layout()
out = ROLLING_BASE / 'cumret_option_a_stride9.png'
plt.savefig(out, dpi=140)
print(f'\nwrote {out}')
