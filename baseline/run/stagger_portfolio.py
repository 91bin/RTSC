#!/usr/bin/env python3
"""Daily-stagger portfolio: each day buy top-K by predicted prob, hold for
hold_days, sell. Portfolio maintains hold_days concurrent slots each with
1/hold_days weight → smoother return series than non-overlap rebalance.

Uses per-cell hold_days-day forward return (raw_y) already stored in the
FTTCL npz files. Assumes buy at day t close and sell at day t+hold_days
close (matches dtml_portfolio_from_predictions.py convention).

Portfolio value P&L attribution per slot bought at day t:
  slot_gross = mean(raw_y[t, top_K])                         # h-day return
  contribution_gross = slot_gross * (1 / hold_days)          # slot is 1/h weight
  # Cost matches dtml_portfolio_from_predictions.py convention:
  #   per-rebalance cost = cost_rate * one_way_turnover, where
  #   one_way_turnover = 0.5 * sum(|Δw|). For stagger's per-day rotation of a
  #   1/h slot with no overlap between exit/entry stocks, one_way = 1/h.
  contribution_cost = cost_rate * (1.0 / hold_days)
  daily_contribution = contribution_gross - contribution_cost
This keeps annualized cost drag identical between non-overlap and stagger.

Daily return series := list of per-slot contributions (one per test day where
a new slot could be opened). Aggregated:
  total_return = sum(daily_ret_series)
  annualized_return = (1 + total)^(252 / T_test) - 1
  Sharpe = mean(daily_ret_series) / std(...) * sqrt(252)
    (uses 252 factor because there is one contribution per trading day, even
     though slots overlap; note this overstates Sharpe under autocorrelation
     but is the standard convention.)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


DS_ALL = ["ACL18","KDD17","NDX100","CSI300","NI225","FTSE100"]


def _load(path, raw_y_dir=None):
    d = np.load(path)
    if "test_prob" in d.files:
        if "test_raw_y" in d.files:
            raw_y = d["test_raw_y"]
        elif raw_y_dir:
            ref = np.load(Path(raw_y_dir) / Path(path).name)
            raw_y = ref["test_raw_y"]
        else:
            raise KeyError(f"{path}: no test_raw_y; pass --raw-y-dir")
        return d["test_prob"], d["test_mask"].astype(bool), raw_y
    return d["prob"], d["mask"].astype(bool), d["raw_y"]


def _shift_raw_y(close_test, hold_days, entry_offset):
    """Rebuild sleeve returns for T+entry_offset execution.

    Given close_test of shape (T, N) aligned with npz test dates,
    return shifted_raw_y[t, i] = close_test[t + hold_days, i] / close_test[t + entry_offset, i] - 1
    for t in [0, T - hold_days - 1]; last rows padded with NaN.

    entry_offset=0 recovers the original close-to-close_{t}→_{t+hold_days} return.
    entry_offset=1 corresponds to Option A (T+1 entry, T+hold_days exit,
    holding = hold_days - 1 close-to-close periods).
    """
    if entry_offset < 0 or entry_offset >= hold_days:
        raise ValueError(f"entry_offset must be in [0, hold_days-1]; got {entry_offset} vs hold_days={hold_days}")
    T, N = close_test.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    T_valid = T - hold_days
    if T_valid <= 0:
        return out
    exit_slice = close_test[hold_days:hold_days + T_valid, :]
    entry_slice = close_test[entry_offset:entry_offset + T_valid, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(
            (entry_slice > 0) & np.isfinite(entry_slice) & np.isfinite(exit_slice),
            exit_slice / entry_slice - 1.0,
            np.nan,
        )
    out[:T_valid, :] = r
    return out


def _sub_portfolio_series(prob, mask, raw_y, top_k, hold_days, cost_bps, offset,
                           benchmark=False, rebalance_stride=None):
    """Compound one sub-portfolio starting at day `offset`, rebalancing every
    ``rebalance_stride`` days (default = hold_days). Returns list of
    per-rebalance NET returns (post-cost).

    Setting rebalance_stride < hold_days makes each sleeve overlap with the
    next (partial overlap). Setting rebalance_stride = hold_days − entry_offset
    (where entry_offset controls the shifted raw_y) gives back-to-back sleeves
    with no idle capital. entry_offset itself lives in raw_y (via _shift_raw_y)
    so we don't need to know it here.
    """
    if rebalance_stride is None:
        rebalance_stride = hold_days
    cost_rate = float(cost_bps) / 10000.0
    T = raw_y.shape[0] if benchmark else prob.shape[0]
    prev_w = {}
    per_reb = []
    for t in range(offset, T - hold_days + 1, rebalance_stride):
        if benchmark:
            m = mask[t] & np.isfinite(raw_y[t])
        else:
            m = mask[t] & np.isfinite(raw_y[t]) & np.isfinite(prob[t])
        if int(m.sum()) < top_k: continue
        idx = np.flatnonzero(m)
        if benchmark:
            top = idx  # 1/N: all valid stocks
        else:
            top = idx[np.argsort(-prob[t, idx])[:top_k]]
        gross = float(np.mean(raw_y[t, top]))
        w_new = {int(a): 1.0 / len(top) for a in top}
        # cost via one_way = 0.5*sum|Δw| (matches non-overlap convention)
        all_a = set(w_new) | set(prev_w)
        one_way = 0.5 * sum(abs(w_new.get(a, 0.0) - prev_w.get(a, 0.0)) for a in all_a)
        cost = cost_rate * one_way
        per_reb.append(gross - cost)
        prev_w = w_new
    # Final close cost at end (sell everything)
    if prev_w and cost_rate > 0:
        one_way_close = 0.5 * sum(abs(v) for v in prev_w.values())
        # subtract this as an extra cost on the last rebalance (or a terminal
        # 0-return "close" period). We fold it into the last return here.
        if per_reb:
            per_reb[-1] = per_reb[-1] - cost_rate * one_way_close
    return per_reb


def stagger_portfolio_via_parallel_subs(prob, mask, raw_y, top_k, hold_days, cost_bps,
                                          benchmark=False, rebalance_stride=None):
    """Model stagger as ``rebalance_stride`` parallel sub-portfolios each with
    1/rebalance_stride capital, starting at offsets 0, 1, ..., stride-1. Each
    sub-portfolio compounds over its own rebalance sequence.

    rebalance_stride defaults to hold_days (back-to-back non-overlap sleeves).
    Setting rebalance_stride < hold_days produces overlapping sleeves in the
    same sub, which lets Option A (T+1 execution) run with no idle capital
    (set rebalance_stride = hold_days - entry_offset).
    """
    if rebalance_stride is None:
        rebalance_stride = hold_days
    subs_cum = []
    subs_n_rebs = []
    subs_rebs = []
    for offset in range(rebalance_stride):
        per_reb = _sub_portfolio_series(prob, mask, raw_y, top_k, hold_days,
                                          cost_bps, offset, benchmark=benchmark,
                                          rebalance_stride=rebalance_stride)
        if not per_reb:
            continue
        cum = float(np.prod([1.0 + r for r in per_reb]) - 1.0)
        subs_cum.append(cum)
        subs_n_rebs.append(len(per_reb))
        subs_rebs.append(per_reb)
    if not subs_cum:
        return None
    port_cum = float(np.mean(subs_cum))  # equal-weight combination of sub-equities
    return {"port_cum": port_cum, "subs_cum": np.asarray(subs_cum),
            "subs_n_rebs": subs_n_rebs, "subs_rebs": subs_rebs}


def bench_parallel_subs(mask, raw_y, hold_days, cost_bps=0.0, rebalance_stride=None):
    return stagger_portfolio_via_parallel_subs(None, mask, raw_y, top_k=1,
                                                 hold_days=hold_days, cost_bps=cost_bps,
                                                 benchmark=True,
                                                 rebalance_stride=rebalance_stride)


def metrics_from_subs(res, hold_days, T_full):
    """Compute portfolio metrics from parallel-sub-portfolios result.

    - port_cum = mean of sub cum returns (portfolio-wide cumulative return)
    - ann = (1 + port_cum)^(252 / T_full) - 1
    - Sharpe: use per-rebalance returns aggregated across all subs (each is a
      hold_days-day return). Annualization factor = 252/hold_days.
    - MDD: on the mean-of-subs cumulative equity curve, sampled at each
      sub's rebalance schedule (approximate — takes mean over per-sub
      equity curves at aligned rebalance count).
    """
    if res is None:
        return {"port_cum": float("nan"), "ann_return": float("nan"),
                "sharpe": float("nan"), "mdd": float("nan"), "n_rebs": 0}
    port_cum = res["port_cum"]
    ann = (1 + port_cum) ** (252.0 / T_full) - 1.0 if port_cum > -1.0 else float("nan")
    # Aggregate per-rebalance returns for Sharpe
    all_rebs = [r for sub in res["subs_rebs"] for r in sub]
    if len(all_rebs) >= 2 and np.std(all_rebs, ddof=1) > 1e-12:
        sharpe = float(np.mean(all_rebs) / np.std(all_rebs, ddof=1) * math.sqrt(252.0 / hold_days))
    else:
        sharpe = float("nan")
    # MDD on average sub equity curve, aligned by rebalance index (0..min_n-1)
    min_n = min(res["subs_n_rebs"])
    if min_n >= 1:
        # For each rebalance step i (0-indexed), compute mean equity across subs
        avg_eq = []
        for i in range(min_n):
            eqs = []
            for sub in res["subs_rebs"]:
                if len(sub) > i:
                    eqs.append(np.prod([1.0 + r for r in sub[:i+1]]))
            avg_eq.append(float(np.mean(eqs)))
        avg_eq = np.asarray(avg_eq)
        peak = np.maximum.accumulate(avg_eq)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd = np.where(peak > 0, (peak - avg_eq) / peak, 0.0)
        mdd = float(dd.max(initial=0.0))
    else:
        mdd = float("nan")
    return {"port_cum": port_cum, "ann_return": ann, "sharpe": sharpe,
            "mdd": mdd, "n_rebs": len(all_rebs)}


def process_dataset(seed_files, top_k, hold_days, cost_bps, raw_y_dir=None,
                     close_test=None, entry_offset=0, rebalance_stride=None):
    """Return per-seed metrics + consensus (seed-averaged prob) metrics.

    Uses the parallel-sub-portfolios model (proper compounding within each sub,
    equal-weight average across subs).

    entry_offset=0 (default): sleeve return = raw_y stored in npz
      (usually close[t+hold_days]/close[t] - 1; same-close execution).
    entry_offset>0: sleeve return recomputed from close_test as
      close[t+hold_days]/close[t+entry_offset] - 1  (T+entry_offset execution).
      Requires close_test aligned with npz test dates.
    """
    probs, masks, raw_ys = [], [], []
    for p in seed_files:
        pr, m, y = _load(p, raw_y_dir=raw_y_dir)
        probs.append(pr); masks.append(m); raw_ys.append(y)
    T_full = probs[0].shape[0]
    if entry_offset > 0:
        if close_test is None:
            raise ValueError("entry_offset>0 requires close_test (--close-prices-dir).")
        shifted = _shift_raw_y(close_test, hold_days, entry_offset)
        # close_test has T_npz + hold_days rows; align to npz T so it matches mask.
        raw_ys = [shifted[:T_full] for _ in raw_ys]
    per_seed = []
    for pr, m, y in zip(probs, masks, raw_ys):
        res = stagger_portfolio_via_parallel_subs(pr, m, y, top_k, hold_days, cost_bps,
                                                    rebalance_stride=rebalance_stride)
        per_seed.append(metrics_from_subs(res, hold_days, T_full))
    stacked = np.stack([np.where(m, pr, np.nan) for pr, m, y in zip(probs, masks, raw_ys)])
    prob_avg = np.nanmean(stacked, axis=0)
    res_c = stagger_portfolio_via_parallel_subs(prob_avg, masks[0], raw_ys[0],
                                                  top_k, hold_days, cost_bps,
                                                  rebalance_stride=rebalance_stride)
    cons_m = metrics_from_subs(res_c, hold_days, T_full)
    res_b = bench_parallel_subs(masks[0], raw_ys[0], hold_days, cost_bps=0.0,
                                  rebalance_stride=rebalance_stride)
    bench_m = metrics_from_subs(res_b, hold_days, T_full)
    return per_seed, cons_m, bench_m


def resolve_files(args):
    files_by_ds = {}
    if args.results_csv:
        df = pd.read_csv(args.results_csv)
        df = df[df["prediction_path"].notna() & (df["prediction_path"] != "")]
        for ds, g in df.groupby("dataset"):
            files_by_ds[ds] = sorted(g["prediction_path"].tolist())
    elif args.pred_dir:
        pd_path = Path(args.pred_dir)
        for ds in args.datasets:
            paths = [pd_path / f"test_predictions_{ds}_seed{s}.npz" for s in args.seeds]
            paths = [str(p) for p in paths if p.exists()]
            if paths: files_by_ds[ds] = paths
    else:
        raise ValueError("Must specify --results-csv or --pred-dir")
    return files_by_ds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-csv", help="Per-run results CSV with prediction_path per row.")
    ap.add_argument("--pred-dir", help="Directory with test_predictions_<ds>_seed<s>.npz")
    ap.add_argument("--raw-y-dir", help="Reference prediction directory supplying test_raw_y")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(21, 31)))
    ap.add_argument("--datasets", nargs="+", default=DS_ALL)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--hold-days", type=int, default=10)
    ap.add_argument("--cost-bps", type=float, default=0.0)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--entry-offset", type=int, default=0,
                    help="0 = use npz raw_y as-is (close-to-close from t to t+hold_days). "
                         ">0 = T+entry_offset execution: recompute sleeve return as "
                         "close[t+hold_days]/close[t+entry_offset]-1 (holding = hold_days - "
                         "entry_offset periods). Requires --close-prices-dir.")
    ap.add_argument("--close-prices-dir", default=None,
                    help="Directory containing close_prices_<DATASET>.npz files, "
                         "each with a 'close' array of shape (T_test, N_stocks) aligned "
                         "with the test dates of the prediction npz. Required if --entry-offset>0.")
    ap.add_argument("--rebalance-stride", type=int, default=None,
                    help="Rebalance interval in trading days. Default = hold_days "
                         "(non-overlap sleeves with entry_offset days idle per sleeve). "
                         "Set to hold_days - entry_offset for back-to-back sleeves with "
                         "no idle capital (e.g., hold_days=10, entry_offset=1 -> stride=9).")
    args = ap.parse_args()

    if args.entry_offset > 0 and not args.close_prices_dir:
        ap.error("--entry-offset>0 requires --close-prices-dir")

    files_by_ds = resolve_files(args)
    rows = []
    for ds in args.datasets:
        if ds not in files_by_ds: continue
        close_test = None
        if args.entry_offset > 0:
            close_path = Path(args.close_prices_dir) / f"close_prices_{ds}.npz"
            if not close_path.exists():
                print(f"[skip] {ds}: missing close prices at {close_path}")
                continue
            close_test = np.asarray(np.load(close_path)["close"], dtype=np.float64)
        per_seed, cons, bench = process_dataset(files_by_ds[ds], args.top_k,
                                                 args.hold_days, args.cost_bps,
                                                 raw_y_dir=args.raw_y_dir,
                                                 close_test=close_test,
                                                 entry_offset=args.entry_offset,
                                                 rebalance_stride=args.rebalance_stride)
        arr_ann = np.array([r["ann_return"] for r in per_seed], dtype=np.float64)
        arr_sh = np.array([r["sharpe"] for r in per_seed], dtype=np.float64)
        arr_mdd = np.array([r["mdd"] for r in per_seed], dtype=np.float64)
        n_rebs = per_seed[0]["n_rebs"] if per_seed else 0
        rows.append({
            "dataset": ds,
            "n_seeds": len(per_seed),
            "n_rebs": n_rebs,
            "port_ann_mean": float(np.nanmean(arr_ann)),
            "port_ann_std":  float(np.nanstd(arr_ann, ddof=1)) if len(arr_ann) > 1 else float("nan"),
            "port_sharpe_mean": float(np.nanmean(arr_sh)),
            "port_sharpe_std":  float(np.nanstd(arr_sh, ddof=1)) if len(arr_sh) > 1 else float("nan"),
            "port_mdd_mean": float(np.nanmean(arr_mdd)),
            "port_mdd_std":  float(np.nanstd(arr_mdd, ddof=1)) if len(arr_mdd) > 1 else float("nan"),
            "cons_ann": cons["ann_return"],
            "cons_sharpe": cons["sharpe"],
            "cons_mdd": cons["mdd"],
            "bench_ann": bench["ann_return"],
            "bench_sharpe": bench["sharpe"],
            "port_ann_vs_bench": float(np.nanmean(arr_ann)) - bench["ann_return"],
        })
    out = pd.DataFrame(rows).round(6)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    raise SystemExit(main())
