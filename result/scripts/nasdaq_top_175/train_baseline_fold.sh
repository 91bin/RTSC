#!/usr/bin/env bash
# NASDAQ_TOP_175 rolling-window launcher — single (baseline, fold, GPU, seeds).
#
# Fold-date logic identical to the RTSC-Former launcher.
#
# Usage:
#   bash train_baseline_fold.sh <model> <fold_k> <gpu_id> <seed1> [seed2 ...]
#     model ∈ {Adv-ALSTM, DTML, iTransformer, MASTER, StockMixer, TCN, TS2Vec}
#
# Output: result/nasdaq_top_175/baselines/<model>/fold<K>/test_predictions_*.npz

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"

MODEL="${1:?model required}"
FOLD="${2:?fold k required (1..33)}"
GPU_ID="${3:?gpu_id required}"
shift 3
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
OUT="result/nasdaq_top_175/baselines/${MODEL}/fold${FOLD}"
LOG_DIR="result/logs/nasdaq_top_175/${MODEL}"
mkdir -p "$OUT" "$LOG_DIR"
LOGFILE="$LOG_DIR/fold${FOLD}_gpu${GPU_ID}.log"

echo "[$(date +%F_%T)] START model=${MODEL} fold=${FOLD} gpu=${GPU_ID} seeds=${SEEDS[*]} test=[${TEST_START}, ${DATA_END})" | tee -a "$LOGFILE"

FOLD_ARGS=(
  --datasets NASDAQ_TOP_175
  --data-start-date "$DATA_START"
  --data-end-date   "$DATA_END"
  --val-start-date  "$VAL_START"
  --test-start-date "$TEST_START"
  --marketcap-ranking-date "$DATA_START"
  --exchange-filter 14
  --dtml-max-stocks 175
)

case "$MODEL" in
  Adv-ALSTM)
    PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u baseline/run/adv_alstm_runner.py \
      --out-dir "$OUT" --seeds "${SEEDS[@]}" "${FOLD_ARGS[@]}" --gpu-memory-gib 40 \
      >>"$LOGFILE" 2>&1
    ;;
  StockMixer)
    PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u baseline/run/stockmixer_paper_faithful_runner.py \
      --out-dir "$OUT" --seeds "${SEEDS[@]}" "${FOLD_ARGS[@]}" --gpu-memory-gib 40 \
      >>"$LOGFILE" 2>&1
    ;;
  TCN|TS2Vec|iTransformer)
    PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u baseline/run/matched_deep_baselines_runner.py \
      --model "$MODEL" --out-dir "$OUT" --seeds "${SEEDS[@]}" "${FOLD_ARGS[@]}" --gpu-memory-gib 40 \
      >>"$LOGFILE" 2>&1
    ;;
  DTML)
    # dtml_real_runner takes --seeds (list) and loops seeds internally,
    # sharing panel load + GPU-pre-loaded per-day tensors across seeds.
    # Resume gate is (dataset, seed)-level so a rerun on a partial jsonl works.
    PYTHONPATH="$ROOT/model:$ROOT/baseline/test" "$PYTHON_BIN" -u baseline/test/dtml_real_runner.py \
      --seeds "${SEEDS[@]}" --save-test-predictions "$OUT" \
      --out "$OUT/dtml_results.jsonl" \
      --device cuda:0 "${FOLD_ARGS[@]}" \
      >>"$LOGFILE" 2>&1
    ;;
  MASTER)
    PYTHONPATH="$ROOT/model:$ROOT/baseline/test" "$PYTHON_BIN" -u baseline/test/master_runner.py \
      --out-dir "$OUT" --seeds "${SEEDS[@]}" --device cuda:0 "${FOLD_ARGS[@]}" \
      >>"$LOGFILE" 2>&1
    ;;
  *)
    echo "unknown model: $MODEL" | tee -a "$LOGFILE"; exit 3 ;;
esac

echo "[$(date +%F_%T)] END model=${MODEL} fold=${FOLD} gpu=${GPU_ID} (exit=$?)" | tee -a "$LOGFILE"
