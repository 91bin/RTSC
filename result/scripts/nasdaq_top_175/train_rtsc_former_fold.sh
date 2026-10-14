#!/usr/bin/env bash
# NASDAQ_TOP_175 rolling-window launcher — RTSC-Former (full model).
#
# Universe: NASDAQ-listed (Compustat exchg=14) filtered to the point-in-time
# top-175 by market capitalization at the training-window start. Market-index
# feature = NASDAQ Composite (^IXIC).
#
# Fold schedule (k = 1..K): 3y train + 1y val + 0.5y test, stride 0.5y
#     train_start = 2006-01-01 + 6·(k-1) months
#     val_start   = train_start + 3 years
#     test_start  = val_start   + 1 year
#     test_end    = test_start  + 6 months
#
# The last fold you can run is bounded by your data-end availability. With
# panel data through 2026-07 you can go up to k=33 (test 2026-01 -> 2026-07).
#
# Usage: bash train_rtsc_former_fold.sh <fold_k> <gpu_id> <seed1> [seed2 ...]
#
# Output: result/nasdaq_top_175/rtsc_former/fold<K>/test_predictions_*.npz

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"

FOLD="${1:?fold k required (1..33)}"
GPU_ID="${2:?gpu_id required}"
shift 2
SEEDS=("$@")
[ ${#SEEDS[@]} -ge 1 ] || { echo "Need at least one seed"; exit 2; }

IFS='|' read -r DATA_START VAL_START TEST_START DATA_END < <("$PYTHON_BIN" - "$FOLD" <<'PY'
import sys
from datetime import date
from dateutil.relativedelta import relativedelta
k = int(sys.argv[1])
train_start = date(2006, 1, 1) + relativedelta(months=6*(k-1))
val_start   = train_start + relativedelta(years=3)
test_start  = val_start   + relativedelta(years=1)
test_end    = test_start  + relativedelta(months=6)
print(f"{train_start.isoformat()}|{val_start.isoformat()}|{test_start.isoformat()}|{test_end.isoformat()}")
PY
)

export CUDA_VISIBLE_DEVICES="$GPU_ID"

OUT="result/nasdaq_top_175/rtsc_former/fold${FOLD}"
LOG_DIR=result/logs/nasdaq_top_175
mkdir -p "$OUT" "$LOG_DIR"
LOGFILE="$LOG_DIR/rtsc_former_fold${FOLD}_gpu${GPU_ID}.log"

echo "[$(date +%F_%T)] START rtsc_former fold=${FOLD} gpu=${GPU_ID} seeds=${SEEDS[*]} data=[${DATA_START}, ${DATA_END}) val=${VAL_START} test=${TEST_START}" | tee -a "$LOGFILE"

PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u -m cli \
  --experiments dtml \
  --dtml-datasets NASDAQ_TOP_175 \
  --seeds "${SEEDS[@]}" \
  --data-start-date "$DATA_START" \
  --data-end-date   "$DATA_END" \
  --val-start-date  "$VAL_START" \
  --test-start-date "$TEST_START" \
  --marketcap-ranking-date "$DATA_START" \
  --exchange-filter 14 \
  --dtml-max-stocks 175 \
  --dtml-seq-len 40 --dtml-pred-horizon 10 \
  --epochs 40 --patience 40 \
  --feature-tokenizer ft_linear --feature-reduction mean \
  --history-extra-features label_return_marketidx --history-extra-placement post_norm \
  --include-market-index \
  --market-prior-head mlp --market-prior-scale 0.5 --market-prior-hidden 32 \
  --market-prior-train-positive-rate-floor 0.495 \
  --market-prior-train-positive-rate-low-scale 0.0 \
  --dtml-threshold 0.49 --dtml-threshold-mode train_self_positive_rate_clipped \
  --dtml-threshold-min 0.4 --dtml-threshold-max 0.5 \
  --dtml-positive-rate-target-offset 0.1 \
  --dtml-positive-rate-target-low-train-rate-floor 0.495 \
  --dtml-positive-rate-target-low-train-rate-offset 0.15 \
  --dtml-train-rate-fixed-threshold-band 0.489:0.491:0.505 \
  --dtml-train-rate-fixed-threshold-band 0.497:0.5:0.535 \
  --dtml-train-rate-fixed-threshold-band 0.501:0.503:0.39 \
  --dtml-train-rate-fixed-threshold-band 0.503:0.505:0.39 \
  --dtml-train-rate-fixed-threshold-band 0.506:0.508:0.455 \
  --dtml-train-rate-fixed-threshold-band 0.51:0.513:0.43 \
  --dtml-train-rate-fixed-threshold-band 0.52:0.523:0.455 \
  --aux-lens-mode dist_triplet \
  --lens-neg-selection student_t_tail \
  --lens-neg-nu 4 --lens-neg-scale 1.0 --lens-neg-p-threshold 0.05 \
  --lens-lambda-nce 0.1 --lens-lambda-adaptive \
  --lens-noise-location token \
  --lens-view-feature-dropout 0.0 --lens-view-time-mask-prob 0.0 \
  --dtml-batch-size 32 --dtml-eval-batch-size 128 \
  --amp --save-test-predictions \
  --val-selection-multi \
  --val-selection-top-k 10 --val-selection-hold 10 --val-selection-cost-bps 30.0 \
  --gpu-memory-fraction 0.85 \
  --run-id "nasdaq_top_175_fold${FOLD}" \
  --out-dir "$OUT" \
  >>"$LOGFILE" 2>&1

echo "[$(date +%F_%T)] END rtsc_former fold=${FOLD} gpu=${GPU_ID} (exit=$?)" | tee -a "$LOGFILE"
