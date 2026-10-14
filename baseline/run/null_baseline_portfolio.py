#!/usr/bin/env python3
"""Null-baseline portfolios: generate predictions WITHOUT training and run
the same top-K portfolio protocol we use for real models.

Loads the test-side mask / raw_y / date_indices from an existing prediction
npz (any of our FTTCL or DTML runs), replaces `test_prob` with a synthetic
score, and computes portfolio ann/Sharpe/α at K=3,5,10 with cost=0/30bps.

Modes:
  random    U(0,1) per (date, stock, seed). Each seed = independent draw.
  one_over_n
            Equal-weight every valid stock; no learned score.
  constant  All scores equal → tie-break falls back to argsort's stable
            ordering (alphabetical stock index order in our arrays).
  reverse   Take the real per-seed model prob and negate → predicts the
            opposite ranking. Skill inverted (should give negative α).

Consensus in `random` mode = mean over seed draws → converges to constant
(law of large numbers) with tiny finite-sample noise. Reported as a sanity
check on the seed-random path.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from stagger_portfolio import (
    bench_parallel_subs,
    metrics_from_subs,
    stagger_portfolio_via_parallel_subs,
)


DS_ALL = ["ACL18","KDD17","NDX100","CSI300","NI225","FTSE100"]


def _load(path):
    d = np.load(path)
    if "test_prob" in d.files:
        return d["test_prob"], d["test_mask"].astype(bool), d["test_raw_y"]
    return d["prob"], d["mask"].astype(bool), d["raw_y"]


def _portfolio(prob, mask, raw_y, top_k, hold_days, cost_bps):
    cost_rate = float(cost_bps) / 10000.0
    prev_w = {}
    port, bench = [], []
    T = prob.shape[0]
    for i in range(0, T, hold_days):
        m = mask[i] & np.isfinite(raw_y[i]) & np.isfinite(prob[i])
        if int(m.sum()) < top_k: continue
        idx = np.flatnonzero(m)
        top = idx[np.argsort(-prob[i, idx])[:top_k]]
        w = {int(a): 1.0 / top_k for a in top}
        g = float(np.mean(raw_y[i, top]))
        if cost_rate > 0:
            all_a = set(w) | set(prev_w)
            one_way = 0.5 * sum(abs(w.get(a, 0.0) - prev_w.get(a, 0.0)) for a in all_a)
            g -= cost_rate * one_way
        prev_w = w
        port.append(g); bench.append(float(np.mean(raw_y[i, idx])))
    return np.asarray(port), np.asarray(bench)


def _ann(r, hd):
    r = r[np.isfinite(r)]
    if len(r) == 0: return float("nan")
    t = float(np.prod(1 + r))
    if t <= 0: return float("nan")
    return float(t ** (252 / (len(r) * hd)) - 1)


def _sharpe(r, ppy):
    r = r[np.isfinite(r)]
    if len(r) < 2 or r.std(ddof=1) < 1e-12: return float("nan")
    return float(r.mean() / r.std(ddof=1) * math.sqrt(ppy))


def one_dataset(files, mode, top_k, hold_days, cost_bps, rng_base):
    """Return parallel-stagger metrics per seed and for seed consensus."""
    per_seed_ann, per_seed_sh = [], []
    n_seeds = len(files)
    # For consensus in random mode: mean over seed draws (tends to constant)
    all_probs = []
    mask_ref, raw_y_ref = None, None
    for si, p in enumerate(files):
        real_prob, mask, raw_y = _load(p)
        if mode == "one_over_n":
            prob = None
        elif mode == "random":
            rng = np.random.default_rng(rng_base + si)
            prob = rng.random(real_prob.shape)
        elif mode == "constant":
            prob = np.zeros_like(real_prob)
        elif mode == "reverse":
            prob = -real_prob
        else:
            raise ValueError(mode)
        if mode == "one_over_n":
            res = bench_parallel_subs(mask, raw_y, hold_days, cost_bps=cost_bps)
        else:
            res = stagger_portfolio_via_parallel_subs(
                prob, mask, raw_y, top_k, hold_days, cost_bps)
            all_probs.append(np.where(mask, prob, np.nan))
        met = metrics_from_subs(res, hold_days, raw_y.shape[0])
        per_seed_ann.append(met["ann_return"])
        per_seed_sh.append(met["sharpe"])
        if mask_ref is None:
            mask_ref = mask; raw_y_ref = raw_y
    if mode == "one_over_n":
        cons_res = bench_parallel_subs(mask_ref, raw_y_ref, hold_days, cost_bps=cost_bps)
    else:
        cons_prob = np.nanmean(np.stack(all_probs), axis=0)
        cons_res = stagger_portfolio_via_parallel_subs(
            cons_prob, mask_ref, raw_y_ref, top_k, hold_days, cost_bps)
    cons = metrics_from_subs(cons_res, hold_days, raw_y_ref.shape[0])
    bench = metrics_from_subs(
        bench_parallel_subs(mask_ref, raw_y_ref, hold_days, cost_bps=0.0),
        hold_days, raw_y_ref.shape[0])
    return {
        "n_seeds": n_seeds,
        "seed_ann_mean": float(np.nanmean(per_seed_ann)),
        "seed_ann_std":  float(np.nanstd(per_seed_ann, ddof=1)) if len(per_seed_ann) > 1 else float("nan"),
        "seed_sharpe_mean": float(np.nanmean(per_seed_sh)),
        "cons_ann": cons["ann_return"],
        "cons_sharpe": cons["sharpe"],
        "bench_ann": bench["ann_return"],
        "n_rebalances": cons["n_rebs"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", help="Directory of test_predictions_<ds>_seed<s>.npz")
    ap.add_argument("--results-csv", help="Per-run results CSV with prediction_path per row.")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(21, 31)))
    ap.add_argument("--datasets", nargs="+", default=DS_ALL)
    ap.add_argument("--mode", choices=["random","one_over_n","constant","reverse"], default="random")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--hold-days", type=int, default=10)
    ap.add_argument("--cost-bps", type=float, default=0.0)
    ap.add_argument("--rng-base", type=int, default=1000)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    files_by_ds = {}
    if args.results_csv:
        df = pd.read_csv(args.results_csv)
        df = df[df["prediction_path"].notna() & (df["prediction_path"] != "")]
        for ds, g in df.groupby("dataset"):
            files_by_ds[ds] = sorted(g["prediction_path"].tolist())
    elif args.pred_dir:
        pred = Path(args.pred_dir)
        for ds in args.datasets:
            paths = [pred / f"test_predictions_{ds}_seed{s}.npz" for s in args.seeds]
            paths = [str(p) for p in paths if p.exists()]
            if paths: files_by_ds[ds] = paths
    else:
        ap.error("--results-csv or --pred-dir required")

    rows = []
    for ds in args.datasets:
        if ds not in files_by_ds: continue
        r = one_dataset(files_by_ds[ds], args.mode, args.top_k, args.hold_days,
                        args.cost_bps, args.rng_base)
        r["dataset"] = ds
        rows.append(r)
    out = pd.DataFrame(rows)[["dataset","n_seeds","n_rebalances","seed_ann_mean",
                              "seed_ann_std","seed_sharpe_mean","cons_ann","cons_sharpe","bench_ann"]].round(6)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    raise SystemExit(main())
