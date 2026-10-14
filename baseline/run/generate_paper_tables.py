"""Assemble paper Table 3 (baseline comparison), Table 4 (RTSC per-dataset),
Table 5 (ablation), and Figure 3 (sigma sensitivity) from the aggregated
IC + Option-A-stagger CSVs produced by external/aggregate_option_a.sh.

Also computes per-config LS-AR / LS-SR on the fly from raw npz (Option A
stride=9 execution).

Output: <out-dir>/table3_baselines.csv
        <out-dir>/table4_rtsc_per_dataset.csv
        <out-dir>/table5_ablation.csv
        <out-dir>/figure3_sigma_sweep.csv
        <out-dir>/summary.md   (all four tables in markdown, ready for paper)
"""
from __future__ import annotations
import argparse, math, sys, re
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ["ACL18", "KDD17", "NDX100", "CSI300", "NI225", "FTSE100"]
SEEDS = list(range(21, 31))
TOP_K, HOLD_DAYS, COST_BPS = 10, 10, 30.0
ENTRY_OFFSET = 1
REBAL_STRIDE = 9   # Option A + no idle capital


# ------------------------------------------------------------------
# LS stagger (Option A stride=9). Inlined so this script is standalone.
# ------------------------------------------------------------------
def _shift_raw_y(close_test, hold_days, entry_offset):
    T, N = close_test.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    T_valid = T - hold_days
    if T_valid <= 0: return out
    exit_ = close_test[hold_days:hold_days + T_valid, :]
    entry = close_test[entry_offset:entry_offset + T_valid, :]
    with np.errstate(divide="ignore", invalid="ignore"):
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
        if int(m.sum()) < 2 * top_k: continue
        idx = np.flatnonzero(m); order = np.argsort(prob[t, idx])
        bot = idx[order[:top_k]]; top = idx[order[-top_k:]]
        gross = float(np.mean(raw_y[t, top])) - float(np.mean(raw_y[t, bot]))
        wL_new = {int(a): 1.0/top_k for a in top}
        wS_new = {int(a): 1.0/top_k for a in bot}
        all_L = set(wL_new) | set(prev_wL); all_S = set(wS_new) | set(prev_wS)
        one_way = 0.5*sum(abs(wL_new.get(a,0.) - prev_wL.get(a,0.)) for a in all_L)
        one_way += 0.5*sum(abs(wS_new.get(a,0.) - prev_wS.get(a,0.)) for a in all_S)
        per_reb.append(gross - cost_rate * one_way)
        prev_wL, prev_wS = wL_new, wS_new
    if (prev_wL or prev_wS) and cost_rate > 0 and per_reb:
        per_reb[-1] -= cost_rate * 0.5 * (sum(abs(v) for v in prev_wL.values())
                                          + sum(abs(v) for v in prev_wS.values()))
    return per_reb


def compute_ls_ar_sr(pred_dir, ds, close_test):
    """Return (per-seed LS AR list, per-seed LS SR list) for one dataset."""
    raw_y_shifted = _shift_raw_y(close_test, HOLD_DAYS, ENTRY_OFFSET)
    ar_list, sr_list = [], []
    for s in SEEDS:
        p = Path(pred_dir) / f"test_predictions_{ds}_seed{s}.npz"
        if not p.exists(): continue
        d = np.load(p)
        prob = np.asarray(d["test_prob" if "test_prob" in d.files else "prob"], dtype=np.float64)
        mask = np.asarray(d["test_mask" if "test_mask" in d.files else "mask"], dtype=bool)
        T = prob.shape[0]
        subs_cum = []; all_rebs = []
        for off in range(REBAL_STRIDE):
            rebs = _ls_sub(prob, mask, raw_y_shifted, TOP_K, HOLD_DAYS, COST_BPS, off, REBAL_STRIDE)
            if not rebs: continue
            subs_cum.append(float(np.prod([1.0+r for r in rebs]) - 1.0))
            all_rebs.extend(rebs)
        if not subs_cum: continue
        port_cum = float(np.mean(subs_cum))
        ann = (1 + port_cum)**(252.0/T) - 1.0 if port_cum > -1.0 else float("nan")
        if len(all_rebs) >= 2 and np.std(all_rebs, ddof=1) > 1e-12:
            sr = float(np.mean(all_rebs)/np.std(all_rebs, ddof=1)*math.sqrt(252.0/HOLD_DAYS))
        else:
            sr = float("nan")
        ar_list.append(ann * 100)
        sr_list.append(sr)
    return ar_list, sr_list


# ------------------------------------------------------------------
# Main aggregator
# ------------------------------------------------------------------
def _fmt(mean, std=None, pct=False):
    if pct:
        base = f"{mean:.2f}%"
    else:
        base = f"{mean:.3f}"
    return base if std is None else f"{base} ± {std:.2f}" if pct else f"{base} ± {std:.3f}"


def load_and_stagger(metrics_dir, key):
    ic_path = metrics_dir / f"ic/ic_{key}.csv"
    st_path = metrics_dir / f"stagger/stagger_{key}.csv"
    if not (ic_path.exists() and st_path.exists()):
        return None
    ic = pd.read_csv(ic_path); ic = ic[ic["dataset"].isin(DATASETS)]
    st = pd.read_csv(st_path); st = st[st["dataset"].isin(DATASETS)]
    return {"ic": ic, "st": st}


def per_dataset_summary(row_dict, per_ds):
    """Return {DATASET: {ic, rankic, ar, sr}}."""
    out = {}
    ic = row_dict["ic"].set_index("dataset")
    st = row_dict["st"].set_index("dataset")
    for ds in DATASETS:
        if ds not in ic.index or ds not in st.index: continue
        sr_std_col = "port_sharpe_std" if "port_sharpe_std" in st.columns else None
        out[ds] = {
            "ic_mean": float(ic.loc[ds, "ic_mean"]),
            "ic_std":  float(ic.loc[ds, "ic_std"]),
            "rk_mean": float(ic.loc[ds, "rankic_mean"]),
            "rk_std":  float(ic.loc[ds, "rankic_std"]),
            "ar_mean": float(st.loc[ds, "port_ann_mean"]) * 100,
            "ar_std":  float(st.loc[ds, "port_ann_std"]) * 100,
            "sr_mean": float(st.loc[ds, "port_sharpe_mean"]),
            "sr_std":  float(st.loc[ds, sr_std_col]) if sr_std_col else float("nan"),
        }
    return out


def aggregate_row(per_ds, per_ds_ls):
    """Aggregate across 6 datasets.

    Center = mean of per-dataset means (equal weight, as in paper).
    Dispersion = mean of per-dataset seed-stds (average within-dataset seed
    variability, NOT cross-dataset dispersion). This tracks how noisy each
    per-dataset result is on average.
    """
    def _mean(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return float(np.nanmean(arr)) if arr.size else float("nan")

    ic_means  = [v["ic_mean"]  for v in per_ds.values()]
    ic_stds   = [v["ic_std"]   for v in per_ds.values()]
    rk_means  = [v["rk_mean"]  for v in per_ds.values()]
    rk_stds   = [v["rk_std"]   for v in per_ds.values()]
    ar_means  = [v["ar_mean"]  for v in per_ds.values()]
    ar_stds   = [v["ar_std"]   for v in per_ds.values()]
    sr_means  = [v["sr_mean"]  for v in per_ds.values()]
    sr_stds   = [v["sr_std"]   for v in per_ds.values()]

    # Long-short: per-dataset seed lists → per-dataset seed-std, mean across datasets
    def _ls_stat(ls_dict, idx):
        ds_means, ds_stds = [], []
        for ls in ls_dict.values():
            arr = np.asarray(ls[idx], dtype=np.float64) if ls[idx] else np.array([])
            if arr.size == 0:
                continue
            ds_means.append(float(np.nanmean(arr)))
            ds_stds.append(float(np.nanstd(arr, ddof=1)) if arr.size > 1 else 0.0)
        if not ds_means:
            return float("nan"), float("nan")
        return _mean(ds_means), _mean(ds_stds)

    return {
        "ic":     (_mean(ic_means), _mean(ic_stds)),
        "rankic": (_mean(rk_means), _mean(rk_stds)),
        "ar":     (_mean(ar_means), _mean(ar_stds)),
        "sr":     (_mean(sr_means), _mean(sr_stds)),
        "ls_ar":  _ls_stat(per_ds_ls, 0),
        "ls_sr":  _ls_stat(per_ds_ls, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", required=True, help="dir containing ic/, stagger/ subdirs (from aggregate_option_a.sh)")
    ap.add_argument("--close-prices-dir", required=True, help="close_prices_<DATASET>.npz files")
    ap.add_argument("--pred-root", required=True, help="root under which per-config prediction dirs live (usually $REPO/result)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    metrics_dir = Path(args.metrics_dir)
    close_dir = Path(args.close_prices_dir)
    pred_root = Path(args.pred_root)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # Load close prices once
    close_by_ds = {ds: np.asarray(np.load(close_dir / f"close_prices_{ds}.npz")["close"], dtype=np.float64)
                   for ds in DATASETS if (close_dir / f"close_prices_{ds}.npz").exists()}

    # Config → (label, pred_dir, ic_key)
    CONFIGS = [
        # Table 3 baselines
        ("Table3", "Adv-ALSTM",   "result/main/baselines/Adv-ALSTM/all",   "bl_Adv-ALSTM"),
        ("Table3", "DTML",        "result/main/baselines/DTML/all",        "bl_DTML"),
        ("Table3", "iTransformer","result/main/baselines/iTransformer/all","bl_iTransformer"),
        ("Table3", "MASTER",      "result/main/baselines/MASTER/all",      "bl_MASTER"),
        ("Table3", "StockMixer",  "result/main/baselines/StockMixer/all",  "bl_StockMixer"),
        ("Table3", "TCN",         "result/main/baselines/TCN/all",         "bl_TCN"),
        ("Table3", "TS2Vec",      "result/main/baselines/TS2Vec/all",      "bl_TS2Vec"),
        ("Table3", "RTSC",        "result/ablation/3d_index_in_both/all",  "3d_index_in_both"),

        # Table 5 ablations
        ("Table5", "Full Model | RTSC (Proposed)",                        "result/ablation/3d_index_in_both/all",             "3d_index_in_both"),
        ("Table5", "Tokenization | Stock-Window Token",                   "result/tokenization_ablation/stock_window/all",     "tok_stock_window"),
        ("Table5", "Tokenization | Temporal-Panel Token",                 "result/tokenization_ablation/temporal_panel/all",   "tok_temporal_panel"),
        ("Table5", "Tokenization | Feature-Wise Token",                   "result/tokenization_ablation/feature_wise/all",     "tok_feature_wise"),
        ("Table5", "System & Market Context | w/o Contrastive Objective", "result/ablation/1_no_cl_3d/all",                    "1_no_cl_3d"),
        ("Table5", "System & Market Context | w/o MC in tokenizer input", "result/ablation/mctx_prior_only/all",               "mctx_prior_only"),
        ("Table5", "System & Market Context | w/o Prior Head",            "result/ablation/3_no_market_prior/all",             "3_no_market_prior"),
        ("Table5", "System & Market Context | w/o MC in both",            "result/ablation/mctx_nowhere/all",                  "mctx_nowhere"),
        ("Table5", "Augmentation | No Augmentation (σ=0)",                "result/ablation/noise_std_0p00_3d/all",             "noise_std_0p00_3d"),
        ("Table5", "Augmentation | Input-Space Gaussian Noise",           "result/ablation/aug_input_noise_3d/all",            "aug_input_noise_3d"),
        ("Table5", "Augmentation | Post-Encoder Hidden-State Noise",      "result/ablation/aug_hidden_prepool_noise_3d/all",   "aug_hidden_prepool_noise_3d"),
        ("Table5", "Negative | Random In-Batch",                          "result/ablation/neg_random_inbatch_3d/all",         "neg_random_inbatch_3d"),
        ("Table5", "Negative | Return-Distance w/o Student-t Gating",     "result/ablation/neg_return_distance_3d/all",        "neg_return_distance_3d"),
        ("Table5", "Contrastive Loss | Multi-Negative InfoNCE",           "result/ablation/loss_dist_infonce_3d/all",          "loss_dist_infonce_3d"),
        # Note: sensitivity α/σ sweep goes to
        # result/scripts_ablation/sensitivity_plot_option_a.py which writes both
        # the figure and paper_table_results/tables/sensitivity_sweep.csv.
    ]

    rows_by_table = {"Table3": [], "Table4": [], "Table5": []}
    rtsc_full_per_ds = None  # for Table 4
    for tab, label, pd_rel, key in CONFIGS:
        row = load_and_stagger(metrics_dir, key)
        if row is None:
            print(f"[skip] {label}: missing CSV for key={key}", file=sys.stderr)
            continue
        per_ds = per_dataset_summary(row, None)
        pred_dir = pred_root / pd_rel
        per_ds_ls = {}
        for ds, ct in close_by_ds.items():
            per_ds_ls[ds] = compute_ls_ar_sr(pred_dir, ds, ct)
        agg = aggregate_row(per_ds, per_ds_ls)
        rec = {
            "table": tab, "label": label,
            "ic": f"{agg['ic'][0]:+.3f} ± {agg['ic'][1]:.3f}",
            "rankic": f"{agg['rankic'][0]:+.3f} ± {agg['rankic'][1]:.3f}",
            "ar": f"{agg['ar'][0]:+.2f}% ± {agg['ar'][1]:.2f}",
            "sr": f"{agg['sr'][0]:+.2f} ± {agg['sr'][1]:.2f}",
            "ls_ar": f"{agg['ls_ar'][0]:+.2f}% ± {agg['ls_ar'][1]:.2f}",
            "ls_sr": f"{agg['ls_sr'][0]:+.2f} ± {agg['ls_sr'][1]:.2f}",
        }
        rows_by_table[tab].append(rec)
        # Full model → Table 4 per-dataset breakdown
        if label == "RTSC" and tab == "Table3":
            rtsc_full_per_ds = (per_ds, per_ds_ls)

    # Table 4
    if rtsc_full_per_ds:
        per_ds, per_ds_ls = rtsc_full_per_ds
        for ds in DATASETS:
            if ds not in per_ds: continue
            v = per_ds[ds]
            ls = per_ds_ls.get(ds, ([],[]))
            lsar_m = np.mean(ls[0]) if ls[0] else float("nan")
            lsar_s = np.std(ls[0], ddof=1) if len(ls[0]) > 1 else 0
            lssr_m = np.mean(ls[1]) if ls[1] else float("nan")
            lssr_s = np.std(ls[1], ddof=1) if len(ls[1]) > 1 else 0
            rows_by_table["Table4"].append({
                "table": "Table4", "label": ds,
                "ic": f"{v['ic_mean']:+.3f} ± {v['ic_std']:.3f}",
                "rankic": f"{v['rk_mean']:+.3f} ± {v['rk_std']:.3f}",
                "ar": f"{v['ar_mean']:+.2f}% ± {v['ar_std']:.2f}",
                "sr": f"{v['sr_mean']:+.2f} ± {v['sr_std']:.2f}",
                "ls_ar": f"{lsar_m:+.2f}% ± {lsar_s:.2f}",
                "ls_sr": f"{lssr_m:+.2f} ± {lssr_s:.2f}",
            })

    # 1/N (Equal Weight) and Random null baselines for Table 3.
    # 1/N is deterministic — read bench_ann / bench_sharpe from any stagger
    # CSV (identical across configs). Random uses fixed seed rng per (seed).
    ref_stagger = pd.read_csv(metrics_dir / "stagger" / "stagger_bl_DTML.csv")
    ref_stagger = ref_stagger[ref_stagger["dataset"].isin(DATASETS)]
    n_ar_mean = float((ref_stagger["bench_ann"] * 100).mean()); n_ar_std = 0.0
    n_sr_mean = float(ref_stagger["bench_sharpe"].mean());       n_sr_std = 0.0

    # Random selection portfolio via stagger (K=10, hold=10, cost=30, stride=9,
    # entry_offset=1) using rng.random for prob. Uses close_prices for shifted raw_y.
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from stagger_portfolio import _shift_raw_y as _sh, stagger_portfolio_via_parallel_subs as _stag, metrics_from_subs as _msubs
    _ref_pd = pred_root / "result/main/baselines/DTML/all"
    r_ds_arm, r_ds_ars, r_ds_srm, r_ds_srs = [], [], [], []
    for ds in DATASETS:
        _close = np.load(close_dir / f"close_prices_{ds}.npz")["close"]
        _shifted = _sh(_close, HOLD_DAYS, ENTRY_OFFSET)
        _ref = np.load(_ref_pd / f"test_predictions_{ds}_seed21.npz")
        _mk = "test_mask" if "test_mask" in _ref.files else "mask"
        _mask = np.asarray(_ref[_mk], bool)
        _T, _N = _mask.shape
        _raw = _shifted[:_T]
        _ar_s, _sr_s = [], []
        for _s in SEEDS:
            _rng = np.random.default_rng(1000 + _s)
            _prob = _rng.random((_T, _N))
            _res = _stag(_prob, _mask, _raw, TOP_K, HOLD_DAYS, COST_BPS, rebalance_stride=REBAL_STRIDE)
            _m = _msubs(_res, HOLD_DAYS, _T)
            _ar_s.append(_m["ann_return"] * 100); _sr_s.append(_m["sharpe"])
        r_ds_arm.append(np.mean(_ar_s));  r_ds_ars.append(np.std(_ar_s, ddof=1))
        r_ds_srm.append(np.mean(_sr_s));  r_ds_srs.append(np.std(_sr_s, ddof=1))
    r_ar_mean, r_ar_std = float(np.mean(r_ds_arm)), float(np.mean(r_ds_ars))
    r_sr_mean, r_sr_std = float(np.mean(r_ds_srm)), float(np.mean(r_ds_srs))

    for tab_key, null_rows in [("Table3", [
        {"table": "Table3", "label": "1/N", "ic": "", "rankic": "",
         "ar": f"{n_ar_mean:+.2f}% ± {n_ar_std:.2f}",
         "sr": f"{n_sr_mean:+.2f} ± {n_sr_std:.2f}", "ls_ar": "", "ls_sr": ""},
        {"table": "Table3", "label": "Random", "ic": "", "rankic": "",
         "ar": f"{r_ar_mean:+.2f}% ± {r_ar_std:.2f}",
         "sr": f"{r_sr_mean:+.2f} ± {r_sr_std:.2f}", "ls_ar": "", "ls_sr": ""},
    ])]:
        rows_by_table[tab_key].extend(null_rows)

    # Write CSVs
    for tab, rows in rows_by_table.items():
        if not rows: continue
        df = pd.DataFrame(rows).drop(columns=["table"])
        out = out_dir / f"{tab.lower()}.csv"
        df.to_csv(out, index=False)
        print(f"[write] {out}  ({len(rows)} rows)")

    # Markdown summary
    md_lines = ["# Paper Tables (Option A stride=9 backtest)\n"]
    for tab in ["Table3", "Table4", "Table5"]:
        rows = rows_by_table.get(tab, [])
        if not rows: continue
        md_lines.append(f"## {tab}\n")
        md_lines.append("| Row | IC | RankIC | AR | Sharpe | LS-AR | LS-SR |")
        md_lines.append("|:--|:--:|:--:|:--:|:--:|:--:|:--:|")
        for r in rows:
            md_lines.append(f"| {r['label']} | {r['ic']} | {r['rankic']} | {r['ar']} | {r['sr']} | {r['ls_ar']} | {r['ls_sr']} |")
        md_lines.append("")
    (out_dir / "summary.md").write_text("\n".join(md_lines))
    print(f"[write] {out_dir / 'summary.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
