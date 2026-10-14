#!/usr/bin/env bash
# Stagger portfolio backtest (Method 2, daily mark-to-market) for
# NASDAQ_TOP_175 rolling folds. K=10 sub-portfolios, HOLD=10 days,
# cost=30 bps round-trip, 10 seeds per fold — the paper's primary setting.
#
# Runs stagger_portfolio.py once per fold per model. Per-fold CSVs land under
# result/nasdaq_top_175/metrics/stagger/<model>/fold<K>.csv; combine them into
# a single fold-vs-fold curve or seed-averaged summary with whatever post-
# processing you prefer (the paper uses an even-weighted average across seeds
# and a mean of independently compounded equity paths across seeds for the
# cumulative-return figure).
#
# Prerequisite: train_rtsc_former_fold.sh (and train_baseline_fold.sh if you
# want baselines too) has been run for every fold in [FOLD_START, FOLD_END].
#
# Usage: bash compute_stagger.sh <fold_start> <fold_end>
# Example (paper test window: 2018-H1 -> 2026-H1): bash compute_stagger.sh 17 33

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"

FOLD_START="${1:?fold_start required}"
FOLD_END="${2:?fold_end required}"
SEEDS=(21 22 23 24 25 26 27 28 29 30)
OUT_ROOT=result/nasdaq_top_175/metrics/stagger
mkdir -p "$OUT_ROOT"

run_stagger() {
  local label="$1" base_dir="$2"
  mkdir -p "$OUT_ROOT/$label"
  for k in $(seq "$FOLD_START" "$FOLD_END"); do
    fold_dir="$base_dir/fold${k}"
    [ -d "$fold_dir" ] || continue
    out_csv="$OUT_ROOT/$label/fold${k}.csv"
    "$PYTHON_BIN" baseline/run/stagger_portfolio.py \
      --pred-dir "$fold_dir" \
      --datasets NASDAQ_TOP_175 --seeds "${SEEDS[@]}" \
      --top-k 10 --hold-days 10 --cost-bps 30 \
      --out-csv "$out_csv"
    echo "[$label] fold${k} -> $out_csv"
  done
}

# RTSC-Former
[ -d result/nasdaq_top_175/rtsc_former ] && \
  run_stagger rtsc_former result/nasdaq_top_175/rtsc_former

# Baselines
for m in Adv-ALSTM DTML iTransformer MASTER StockMixer TCN TS2Vec; do
  d="result/nasdaq_top_175/baselines/$m"
  [ -d "$d" ] && run_stagger "$m" "$d"
done

# Null baselines: run once per fold per mode (equal-weight = one_over_n, random)
run_null() {
  local mode="$1" label="$2"
  mkdir -p "$OUT_ROOT/$label"
  for k in $(seq "$FOLD_START" "$FOLD_END"); do
    # Use any per-fold pred dir that exists so the loader can read the mask
    src=""
    for cand in result/nasdaq_top_175/rtsc_former/fold${k} \
                result/nasdaq_top_175/baselines/*/fold${k}; do
      if [ -d "$cand" ]; then src="$cand"; break; fi
    done
    [ -n "$src" ] || continue
    "$PYTHON_BIN" baseline/run/null_baseline_portfolio.py \
      --pred-dir "$src" --datasets NASDAQ_TOP_175 --seeds "${SEEDS[@]}" \
      --mode "$mode" --top-k 10 --hold-days 10 --cost-bps 30 \
      --out-csv "$OUT_ROOT/$label/fold${k}.csv"
    echo "[$label] fold${k}"
  done
}
run_null one_over_n equal_weight
run_null random random_selection

echo "[done] Per-fold stagger metrics under $OUT_ROOT"
