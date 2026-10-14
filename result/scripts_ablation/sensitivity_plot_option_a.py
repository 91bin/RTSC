"""Sensitivity analysis figure (α and σ sweeps) under Option A stride=9.

Two side-by-side sub-plots:
  * Left: α (Student-t neg-gate tail probability) sweep. Values shown:
      α ∈ {0.01, 0.05 (default = 3d_index_in_both), 0.10, 0.20}
  * Right: σ (positive-view Gaussian noise) sweep. Values shown:
      σ ∈ {0.00, 0.01, 0.02, 0.05 (default), 0.10}

For each variant plot both:
  * AR   = long-only Option A stride=9 annualized return (K=10, 30bps)
  * LS-AR = long-short Option A stride=9 annualized return (K=10 each leg)

Statistics use the new convention:
  center = mean of per-dataset per-seed means (equal weight across 6 datasets)
  error  = mean of per-dataset per-seed stds  (average within-dataset noise)

Writes /app/result/sensitivity_combined_option_a.png.
"""
from __future__ import annotations
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
DATASETS = ['ACL18', 'KDD17', 'NDX100', 'CSI300', 'NI225', 'FTSE100']
SEEDS = list(range(21, 31))
K, HOLD, COST_BPS = 10, 10, 30.0
ENTRY_OFFSET, STRIDE = 1, 9

# Error-bar convention: SEM (Standard Error of the Mean) over seeds
# per_dataset SEM = seed_std / sqrt(n_seeds)
# Cross-dataset error = mean(per_dataset SEM)  (equal-weight)
N_SEEDS = len(SEEDS)
SEM_SCALE = 1.0 / math.sqrt(N_SEEDS)   # multiply raw std by this
ERR_LABEL = 'SEM'

METRICS_DIR = Path('/app/result/paper_table_results')
CLOSE_DIR   = Path('/app/result/close_prices/6panel')
PRED_ROOT   = Path('/app')

# variant_key on disk → (label, pred_dir)
ALPHA_SWEEP = [
    (0.01, 'neg_p_0p01_3d',    'result/ablation/neg_p_0p01_3d/merged'),
    (0.05, '3d_index_in_both', 'result/ablation/3d_index_in_both/all'),
    (0.10, 'neg_p_0p10_3d',    'result/ablation/neg_p_0p10_3d/merged'),
    (0.20, 'neg_p_0p20_3d',    'result/ablation/neg_p_0p20_3d/merged'),
]
SIGMA_SWEEP = [
    (0.00, 'noise_std_0p00_3d', 'result/ablation/noise_std_0p00_3d/all'),
    (0.01, 'noise_std_0p01_3d', 'result/ablation/noise_std_0p01_3d/all'),
    (0.02, 'noise_std_0p02_3d', 'result/ablation/noise_std_0p02_3d/all'),
    (0.05, '3d_index_in_both',  'result/ablation/3d_index_in_both/all'),
    (0.10, 'noise_std_0p10_3d', 'result/ablation/noise_std_0p10_3d/all'),
]


# ------------------------------------------------------------------
# Long-only AR from stagger CSV (already computed)
# ------------------------------------------------------------------
def load_ar_stats(key):
    """Return (per_ds_ar_pct_mean_list, per_ds_ar_pct_std_list) for a config."""
    p = METRICS_DIR / 'stagger' / f'stagger_{key}.csv'
    df = pd.read_csv(p)
    df = df[df['dataset'].isin(DATASETS)]
    ar_mean = (df['port_ann_mean'].astype(float) * 100).tolist()
    ar_std  = (df['port_ann_std' ].astype(float) * 100).tolist()
    return ar_mean, ar_std


def load_ic_stats(key):
    """Return (ic_mean_list, ic_std_list, rankic_mean_list, rankic_std_list) per dataset."""
    p = METRICS_DIR / 'ic' / f'ic_{key}.csv'
    df = pd.read_csv(p)
    df = df[df['dataset'].isin(DATASETS)]
    ic_m  = df['ic_mean'    ].astype(float).tolist()
    ic_s  = df['ic_std'     ].astype(float).tolist()
    rk_m  = df['rankic_mean'].astype(float).tolist()
    rk_s  = df['rankic_std' ].astype(float).tolist()
    return ic_m, ic_s, rk_m, rk_s


# ------------------------------------------------------------------
# Long-short AR from raw npz (Option A stride=9 exec)
# ------------------------------------------------------------------
def _shift_raw_y(close_test, hold_days, entry_offset):
    T, N = close_test.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    T_valid = T - hold_days
    if T_valid <= 0:
        return out
    exit_ = close_test[hold_days:hold_days + T_valid, :]
    entry = close_test[entry_offset:entry_offset + T_valid, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where((entry > 0) & np.isfinite(entry) & np.isfinite(exit_),
                     exit_ / entry - 1.0, np.nan)
    out[:T_valid, :] = r
    return out


def _ls_sub(prob, mask, raw_y, top_k, hold_days, cost_bps, offset, stride):
    cost_rate = cost_bps / 10000.0
    T = prob.shape[0]
    prev_wL, prev_wS = {}, {}
    per_reb = []
    for t in range(offset, T - hold_days + 1, stride):
        m = mask[t] & np.isfinite(raw_y[t]) & np.isfinite(prob[t])
        if int(m.sum()) < 2 * top_k:
            continue
        idx = np.flatnonzero(m); order = np.argsort(prob[t, idx])
        bot = idx[order[:top_k]]; top = idx[order[-top_k:]]
        gross = float(np.mean(raw_y[t, top])) - float(np.mean(raw_y[t, bot]))
        wL_new = {int(a): 1.0/top_k for a in top}
        wS_new = {int(a): 1.0/top_k for a in bot}
        all_L = set(wL_new) | set(prev_wL); all_S = set(wS_new) | set(prev_wS)
        one_way = 0.5*sum(abs(wL_new.get(a, 0.) - prev_wL.get(a, 0.)) for a in all_L)
        one_way += 0.5*sum(abs(wS_new.get(a, 0.) - prev_wS.get(a, 0.)) for a in all_S)
        per_reb.append(gross - cost_rate * one_way)
        prev_wL, prev_wS = wL_new, wS_new
    if (prev_wL or prev_wS) and cost_rate > 0 and per_reb:
        per_reb[-1] -= cost_rate * 0.5 * (
            sum(abs(v) for v in prev_wL.values()) + sum(abs(v) for v in prev_wS.values()))
    return per_reb


def load_lsar_stats(pred_dir_rel):
    """For each of the 6 datasets, produce per-seed LS-AR (%). Return
    (per_ds_lsar_mean_pct, per_ds_lsar_std_pct)."""
    pred_dir = PRED_ROOT / pred_dir_rel
    per_ds_mean, per_ds_std = [], []
    for ds in DATASETS:
        close_p = np.asarray(np.load(CLOSE_DIR / f'close_prices_{ds}.npz')['close'],
                             dtype=np.float64)
        shifted = _shift_raw_y(close_p, HOLD, ENTRY_OFFSET)
        ar_seeds = []
        for s in SEEDS:
            p = pred_dir / f'test_predictions_{ds}_seed{s}.npz'
            if not p.exists():
                continue
            d = np.load(p)
            prob = np.asarray(d['test_prob' if 'test_prob' in d.files else 'prob'],
                              dtype=np.float64)
            mask = np.asarray(d['test_mask' if 'test_mask' in d.files else 'mask'],
                              dtype=bool)
            T = prob.shape[0]
            raw_y = shifted[:T]
            subs_cum, all_rebs = [], []
            for off in range(STRIDE):
                rebs = _ls_sub(prob, mask, raw_y, K, HOLD, COST_BPS, off, STRIDE)
                if not rebs:
                    continue
                subs_cum.append(float(np.prod([1.0 + r for r in rebs]) - 1.0))
                all_rebs.extend(rebs)
            if not subs_cum:
                continue
            port_cum = float(np.mean(subs_cum))
            ann = (1 + port_cum) ** (252.0 / T) - 1.0 if port_cum > -1.0 else float('nan')
            ar_seeds.append(ann * 100)
        arr = np.asarray(ar_seeds, dtype=np.float64)
        if arr.size == 0:
            continue
        per_ds_mean.append(float(np.nanmean(arr)))
        per_ds_std.append(float(np.nanstd(arr, ddof=1)) if arr.size > 1 else 0.0)
    return per_ds_mean, per_ds_std


# ------------------------------------------------------------------
def collect(sweep):
    """Aggregate per-variant. Center = mean of per-dataset seed means.
    Error = mean of per-dataset seed 95% CI half-widths (= 1.96 * seed_std / sqrt(n_seeds)).
    """
    xs = []
    ar_mus, ar_errs, ls_mus, ls_errs = [], [], [], []
    ic_mus, ic_errs, rk_mus, rk_errs = [], [], [], []
    for x, key, pred_dir_rel in sweep:
        ar_ds_m, ar_ds_s = load_ar_stats(key)
        ls_ds_m, ls_ds_s = load_lsar_stats(pred_dir_rel)
        ic_ds_m, ic_ds_s, rk_ds_m, rk_ds_s = load_ic_stats(key)
        xs.append(x)
        ar_mus.append(float(np.mean(ar_ds_m)));  ar_errs.append(float(np.mean(ar_ds_s)) * SEM_SCALE)
        ls_mus.append(float(np.mean(ls_ds_m)));  ls_errs.append(float(np.mean(ls_ds_s)) * SEM_SCALE)
        ic_mus.append(float(np.mean(ic_ds_m)));  ic_errs.append(float(np.mean(ic_ds_s)) * SEM_SCALE)
        rk_mus.append(float(np.mean(rk_ds_m)));  rk_errs.append(float(np.mean(rk_ds_s)) * SEM_SCALE)
        print(f'  x={x:>5.2f}  AR={ar_mus[-1]:+6.2f}%±{ar_errs[-1]:5.2f}   '
              f'LS-AR={ls_mus[-1]:+6.2f}%±{ls_errs[-1]:5.2f}   '
              f'IC={ic_mus[-1]:+.3f}±{ic_errs[-1]:.3f}   '
              f'RankIC={rk_mus[-1]:+.3f}±{rk_errs[-1]:.3f}   ({key})   [{ERR_LABEL}]')
    return dict(x=xs,
                ar=ar_mus, ar_e=ar_errs,
                ls=ls_mus, ls_e=ls_errs,
                ic=ic_mus, ic_e=ic_errs,
                rk=rk_mus, rk_e=rk_errs)


print('=== α sweep ===')
a = collect(ALPHA_SWEEP)
print('=== σ sweep ===')
s = collect(SIGMA_SWEEP)


# ------------------------------------------------------------------
# Write unified sensitivity CSV (raw seed std + SEM for both sweeps)
# ------------------------------------------------------------------
_raw_scale = 1.0 / SEM_SCALE   # to recover raw std from stored *_e (which are SEM)
_csv_rows = []
for label, sweep_def, sweep_data in [('alpha', ALPHA_SWEEP, a), ('sigma', SIGMA_SWEEP, s)]:
    for (v, key, _), i in zip(sweep_def, range(len(sweep_data['x']))):
        _csv_rows.append(dict(
            sweep=label, value=v, variant_key=key, is_default=(v == 0.05),
            n_seeds=N_SEEDS,
            ic_mean=sweep_data['ic'][i], ic_std_seed=sweep_data['ic_e'][i]*_raw_scale, ic_sem=sweep_data['ic_e'][i],
            rankic_mean=sweep_data['rk'][i], rankic_std_seed=sweep_data['rk_e'][i]*_raw_scale, rankic_sem=sweep_data['rk_e'][i],
            ar_mean_pct=sweep_data['ar'][i], ar_std_seed_pct=sweep_data['ar_e'][i]*_raw_scale, ar_sem_pct=sweep_data['ar_e'][i],
            lsar_mean_pct=sweep_data['ls'][i], lsar_std_seed_pct=sweep_data['ls_e'][i]*_raw_scale, lsar_sem_pct=sweep_data['ls_e'][i],
        ))
_csv_path = Path('/app/result/paper_table_results/tables/sensitivity_sweep.csv')
_csv_path.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(_csv_rows).to_csv(_csv_path, index=False, float_format='%.4f')
print(f'[write] {_csv_path}')


# ------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------
plt.rcParams.update({
    'font.size': 13,
    'axes.linewidth': 1.4,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
})

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
AR_COLOR   = '#d62728'
LSAR_COLOR = '#1f77b4'
IC_COLOR   = '#2ca02c'
RK_COLOR   = '#9467bd'
MARKERSIZE = 12
LINEWIDTH  = 3.2
ELINEWIDTH = 2.5
CAPSIZE    = 8
CAPTHICK   = 2.2


DEFAULT_A = 0.05
DEFAULT_S = 0.05


def _apply_log_center(ax, xs, default):
    """Log-scale x-axis, symmetric around `default` so it sits in the center."""
    ax.set_xscale('log')
    log_default = math.log10(default)
    max_offset = max(abs(math.log10(v) - log_default) for v in xs)
    pad = 0.15   # extra padding around outermost point for visual breathing
    xmin = 10 ** (log_default - max_offset - pad)
    xmax = 10 ** (log_default + max_offset + pad)
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f'{v:g}' for v in xs])
    from matplotlib.ticker import NullLocator
    ax.xaxis.set_minor_locator(NullLocator())   # hide minor log ticks


def _plot_ar_lsar(ax, xs, ar, ar_e, ls, ls_e, xlabel, default, log_center=False):
    xs = np.asarray(xs, dtype=np.float64)
    ax2 = ax.twinx()
    l1 = ax.errorbar(xs, ar, yerr=ar_e,
                     fmt='-o', color=AR_COLOR, markersize=MARKERSIZE,
                     linewidth=LINEWIDTH, elinewidth=ELINEWIDTH,
                     capsize=CAPSIZE, capthick=CAPTHICK,
                     markerfacecolor=AR_COLOR, markeredgecolor='white',
                     markeredgewidth=1.6, label='AR')
    l2 = ax2.errorbar(xs, ls, yerr=ls_e,
                      fmt='-s', color=LSAR_COLOR, markersize=MARKERSIZE,
                      linewidth=LINEWIDTH, elinewidth=ELINEWIDTH,
                      capsize=CAPSIZE, capthick=CAPTHICK,
                      markerfacecolor=LSAR_COLOR, markeredgecolor='white',
                      markeredgewidth=1.6, label='LS-AR')
    ax.axvline(default, color='gray', linestyle=':', linewidth=1.4, alpha=0.7)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('AR (%)')
    ax2.set_ylabel('LS-AR (%)')
    ax.set_ylim(17.5, 35)
    ax2.set_ylim(-5, 20)
    ax.grid(True, alpha=0.3, linestyle='--')
    if log_center:
        _apply_log_center(ax, xs, default)
    else:
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{v:g}' for v in xs])
    lines = [l1, l2]; lbls = [ln.get_label() for ln in lines]
    ax2.legend(lines, lbls, loc='center left', bbox_to_anchor=(1.14, 0.5),
               frameon=True, framealpha=0.95)


def _plot_ic_rk(ax, xs, ic, ic_e, rk, rk_e, xlabel, default, log_center=False):
    xs = np.asarray(xs, dtype=np.float64)
    l1 = ax.errorbar(xs, ic, yerr=ic_e,
                     fmt='-D', color=IC_COLOR, markersize=MARKERSIZE,
                     linewidth=LINEWIDTH, elinewidth=ELINEWIDTH,
                     capsize=CAPSIZE, capthick=CAPTHICK,
                     markerfacecolor=IC_COLOR, markeredgecolor='white',
                     markeredgewidth=1.6, label='IC')
    l2 = ax.errorbar(xs, rk, yerr=rk_e,
                     fmt='-^', color=RK_COLOR, markersize=MARKERSIZE,
                     linewidth=LINEWIDTH, elinewidth=ELINEWIDTH,
                     capsize=CAPSIZE, capthick=CAPTHICK,
                     markerfacecolor=RK_COLOR, markeredgecolor='white',
                     markeredgewidth=1.6, label='RankIC')
    ax.axvline(default, color='gray', linestyle=':', linewidth=1.4, alpha=0.7)
    ax.axhline(0.0, color='black', linewidth=0.6, alpha=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('IC / RankIC')
    ax.set_ylim(0.0, 0.06)
    ax.grid(True, alpha=0.3, linestyle='--')
    if log_center:
        _apply_log_center(ax, xs, default)
    else:
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{v:g}' for v in xs])
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
              frameon=True, framealpha=0.95)


# Row 0: AR + LS-AR
_plot_ar_lsar(axes[0, 0], a['x'], a['ar'], a['ar_e'], a['ls'], a['ls_e'],
              r'$\alpha$ (Student-t Neg-Gate Tail Probability)', DEFAULT_A, log_center=True)
_plot_ar_lsar(axes[0, 1], s['x'], s['ar'], s['ar_e'], s['ls'], s['ls_e'],
              r'$\sigma$ (Positive-View Gaussian Noise Std)', DEFAULT_S)

# Row 1: IC + RankIC
_plot_ic_rk(axes[1, 0], a['x'], a['ic'], a['ic_e'], a['rk'], a['rk_e'],
            r'$\alpha$ (Student-t Neg-Gate Tail Probability)', DEFAULT_A, log_center=True)
_plot_ic_rk(axes[1, 1], s['x'], s['ic'], s['ic_e'], s['rk'], s['rk_e'],
            r'$\sigma$ (Positive-View Gaussian Noise Std)', DEFAULT_S)

plt.tight_layout()
out = Path('/app/result/paper_table_results/sensitivity_combined_option_a.png')
plt.savefig(out, dpi=140, bbox_inches='tight')
print(f'\nwrote {out}')
