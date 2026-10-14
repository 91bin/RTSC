#!/usr/bin/env python3
"""Compute IC / ICIR / RankIC / RankICIR from saved test predictions.

No retraining. Uses `test_prob` (or `prob`) and `test_raw_y` (or `raw_y`)
already stored in the npz files, plus `test_mask` (or `mask`) to filter
valid cells. Per-date correlations are computed cross-sectionally over
valid stocks; then aggregated across test dates.

Two aggregation modes:
- per-seed: compute daily IC/RankIC for each seed → per-seed
  ICIR = mean(ic_daily) / std(ic_daily). Then take 10-seed mean±std of
  each metric.
- consensus: seed-average the per-cell prob first (cell-wise nanmean over
  seeds), then compute daily IC/RankIC/ICIR/RankICIR from that single
  averaged series. Matches the consensus_portfolio.py logic.

Supports two npz schemas:
- FTTCL: keys {test_prob, test_mask, test_raw_y}
- DTML real: keys {prob, mask, raw_y}

Input modes:
- --results-csv <results_csv>              (uses prediction_path per row)
- --pred-dir <dir> --seeds S1 S2 ...       (npz files at
                                            test_predictions_<ds>_seed<s>.npz)

Output: one CSV row per dataset (+ optionally an AVG row) with per-seed
mean±std and consensus values.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd


DS_CANONICAL = ["ACL18","KDD17","NDX100","CSI300","NI225","FTSE100"]


def _load_npz(path, raw_y_dir=None):
    d = np.load(path)
    if "test_prob" in d.files:
        prob = d["test_prob"].astype(np.float64)
        mask = d["test_mask"].astype(bool)
        # Some FTTCL runs may not carry raw_y in test namespace — fall back
        # if needed. For our recent runs we save `test_raw_y`.
        if "test_raw_y" in d.files:
            raw_y = d["test_raw_y"].astype(np.float64)
        elif raw_y_dir:
            ref = np.load(Path(raw_y_dir) / Path(path).name)
            raw_y = ref["test_raw_y"].astype(np.float64)
        else:
            raise KeyError(f"{path}: no test_raw_y; pass --raw-y-dir")
    elif "prob" in d.files:
        prob = d["prob"].astype(np.float64)
        mask = d["mask"].astype(bool)
        raw_y = d["raw_y"].astype(np.float64)
    else:
        raise KeyError(f"{path}: neither test_prob nor prob found")
    return prob, mask, raw_y


def daily_metrics(prob, mask, raw_y):
    """Return (ic_daily, ric_daily) arrays over test dates.

    Cross-sectional per-date Pearson and Spearman correlations between
    prob and raw_y over valid cells. Days with <2 valid or zero variance
    contribute NaN, which are dropped in aggregation.
    """
    T = prob.shape[0]
    ics, rics = np.full(T, np.nan), np.full(T, np.nan)
    for t in range(T):
        m = mask[t] & np.isfinite(prob[t]) & np.isfinite(raw_y[t])
        if m.sum() < 2:
            continue
        p = prob[t, m]; y = raw_y[t, m]
        if p.std() < 1e-12 or y.std() < 1e-12:
            continue
        ics[t] = float(np.corrcoef(p, y)[0, 1])
        # Spearman: correlation of ranks
        pr = pd.Series(p).rank(method="average").to_numpy()
        yr = pd.Series(y).rank(method="average").to_numpy()
        rics[t] = float(np.corrcoef(pr, yr)[0, 1])
    return ics, rics


def agg(ic_daily):
    v = ic_daily[np.isfinite(ic_daily)]
    if len(v) < 2:
        return float("nan"), float("nan")
    m = float(np.mean(v))
    s = float(np.std(v, ddof=1))
    return m, m / s if s > 1e-12 else float("nan")


def process_dataset(seed_files, raw_y_dir=None):
    """Load all seed npz for a dataset. Return dict with:
      per_seed: list of (ic, icir, ric, ricir) per seed
      consensus: (ic, icir, ric, ricir) from seed-averaged prob
    """
    probs, masks, raw_ys = [], [], []
    for p in seed_files:
        pr, m, y = _load_npz(p, raw_y_dir=raw_y_dir)
        probs.append(pr); masks.append(m); raw_ys.append(y)
    if not probs:
        return None

    # Per-seed
    per_seed = []
    for pr, m, y in zip(probs, masks, raw_ys):
        ic_d, ric_d = daily_metrics(pr, m, y)
        ic, icir = agg(ic_d)
        ric, ricir = agg(ric_d)
        per_seed.append((ic, icir, ric, ricir))
    per_seed = np.asarray(per_seed)  # (n_seeds, 4)

    # Consensus: cell-wise nanmean of prob across seeds (using each seed's mask)
    stacked = np.stack([np.where(m, pr, np.nan) for pr, m, y in zip(probs, masks, raw_ys)])
    prob_avg = np.nanmean(stacked, axis=0)
    # Combined mask: valid in at least 1 seed (matches consensus_portfolio.py)
    # Use first-seed mask since all seeds share the data pipeline
    mask_cons = masks[0]
    raw_y_ref = raw_ys[0]  # forward returns are data-derived, seed-invariant
    ic_d, ric_d = daily_metrics(prob_avg, mask_cons, raw_y_ref)
    ic_c, icir_c = agg(ic_d)
    ric_c, ricir_c = agg(ric_d)
    consensus = (ic_c, icir_c, ric_c, ricir_c)

    return {"per_seed": per_seed, "consensus": consensus, "n_seeds": len(probs)}


def resolve_files(args):
    """Return dict {dataset: [npz paths...]}."""
    files_by_ds = {}
    if args.results_csv:
        df = pd.read_csv(args.results_csv)
        df = df[df["prediction_path"].notna() & (df["prediction_path"] != "")]
        for ds, group in df.groupby("dataset"):
            paths = sorted(group["prediction_path"].tolist())
            files_by_ds[ds] = paths
    elif args.pred_dir:
        pred_dir = Path(args.pred_dir)
        for ds in args.datasets:
            paths = []
            for s in args.seeds:
                p = pred_dir / f"test_predictions_{ds}_seed{s}.npz"
                if p.exists():
                    paths.append(str(p))
            if paths:
                files_by_ds[ds] = paths
    else:
        raise ValueError("Must specify --results-csv or --pred-dir")
    return files_by_ds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-csv", help="Per-run results CSV with prediction_path per row.")
    ap.add_argument("--pred-dir", help="Directory containing test_predictions_<ds>_seed<s>.npz")
    ap.add_argument("--raw-y-dir", help="Reference prediction directory supplying test_raw_y")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(21, 31)))
    ap.add_argument("--datasets", nargs="+", default=DS_CANONICAL)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--label", default="config", help="Label prefix for output rows")
    args = ap.parse_args()

    files_by_ds = resolve_files(args)
    if not files_by_ds:
        raise SystemExit("No prediction files found.")

    rows = []
    for ds in args.datasets:
        if ds not in files_by_ds:
            continue
        res = process_dataset(files_by_ds[ds], raw_y_dir=args.raw_y_dir)
        if res is None:
            continue
        per = res["per_seed"]  # (n_seeds, 4): ic, icir, ric, ricir
        cons = res["consensus"]
        row = {
            "config": args.label,
            "dataset": ds,
            "n_seeds": res["n_seeds"],
            "ic_mean": float(np.nanmean(per[:, 0])),
            "ic_std":  float(np.nanstd(per[:, 0], ddof=1)) if len(per) > 1 else float("nan"),
            "icir_mean": float(np.nanmean(per[:, 1])),
            "rankic_mean": float(np.nanmean(per[:, 2])),
            "rankic_std":  float(np.nanstd(per[:, 2], ddof=1)) if len(per) > 1 else float("nan"),
            "rankicir_mean": float(np.nanmean(per[:, 3])),
            "cons_ic": cons[0], "cons_icir": cons[1],
            "cons_rankic": cons[2], "cons_rankicir": cons[3],
        }
        rows.append(row)

    df = pd.DataFrame(rows).round(6)
    # Add AVG row (unweighted across datasets)
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    avg = df[numeric].mean(axis=0)
    avg_row = {"config": args.label, "dataset": "AVG", "n_seeds": int(df.n_seeds.iloc[0]) if len(df) else 0}
    for c in numeric:
        if c != "n_seeds": avg_row[c] = float(avg[c])
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    raise SystemExit(main())
