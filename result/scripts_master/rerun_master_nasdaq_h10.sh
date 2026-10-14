#!/usr/bin/env bash
# NASDAQ_TOP_175 MASTER rolling re-run with --horizon 10 (Option A alignment).
# 16 folds (17..32), per-fold GPU 0 (seeds 21-25) + GPU 1 (seeds 26-30).
# Output: /app/result/nasdaq175_baselines/MASTER_dur9/foldX/
#         (dur9 = 9-day active hold under T+1 execution)
#
# Feeds the updated cumret plot after completion.

set -uo pipefail
cd /app

FOLD_START=17
FOLD_END=32
QLOG=/app/result/logs/baselines_postcleanup/master_nasdaq_h10.log
mkdir -p /app/result/logs/baselines_postcleanup
log() { echo "[$(date +%F_%T)] $*" | tee -a "$QLOG"; }

log "=========================================="
log "MASTER NASDAQ_TOP_175 rolling --horizon 10 START"
log "folds ${FOLD_START}..${FOLD_END}"
log "=========================================="

mk_dates() {
  local K="$1"
  python3 - "$K" <<'PY'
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
}

for FOLD in $(seq "$FOLD_START" "$FOLD_END"); do
  IFS='|' read -r DS_ VS_ TS_ TE_ < <(mk_dates "$FOLD")
  log "fold ${FOLD} test=[${TS_}, ${TE_}) — GPU 0 (21-25) + GPU 1 (26-30)"
  FOLD_OUT=/app/result/nasdaq175_baselines/MASTER_dur9/fold${FOLD}
  mkdir -p "$FOLD_OUT"

  CUDA_VISIBLE_DEVICES=0 python3 -u /app/baseline/test/master_runner.py \
      --datasets NASDAQ_TOP_175 \
      --seeds 21 22 23 24 25 \
      --horizon 10 \
      --device cuda:0 \
      --out-dir "$FOLD_OUT" \
      --data-start-date "$DS_" --data-end-date "$TE_" \
      --val-start-date "$VS_" --test-start-date "$TS_" \
      --marketcap-ranking-date "$DS_" \
      --exchange-filter 14 \
      --dtml-max-stocks 175 >>"$QLOG" 2>&1 &
  PID0=$!

  FOLD_OUT_G1=/app/result/nasdaq175_baselines/MASTER_dur9_gpu1/fold${FOLD}
  mkdir -p "$FOLD_OUT_G1"
  CUDA_VISIBLE_DEVICES=1 python3 -u /app/baseline/test/master_runner.py \
      --datasets NASDAQ_TOP_175 \
      --seeds 26 27 28 29 30 \
      --horizon 10 \
      --device cuda:0 \
      --out-dir "$FOLD_OUT_G1" \
      --data-start-date "$DS_" --data-end-date "$TE_" \
      --val-start-date "$VS_" --test-start-date "$TS_" \
      --marketcap-ranking-date "$DS_" \
      --exchange-filter 14 \
      --dtml-max-stocks 175 >>"$QLOG" 2>&1 &
  PID1=$!

  wait $PID0; EC0=$?
  wait $PID1; EC1=$?
  cp -f "$FOLD_OUT_G1/predictions/"*.npz "$FOLD_OUT/predictions/" 2>/dev/null || true
  cat "$FOLD_OUT_G1/master_results.jsonl" >> "$FOLD_OUT/master_results.jsonl" 2>/dev/null || true
  n=$(ls "$FOLD_OUT/predictions" 2>/dev/null | wc -l)
  log "  fold ${FOLD} done (gpu0=${EC0} gpu1=${EC1}, npz=$n/10)"
done

log "=========================================="
log "NASDAQ MASTER h=10 rolling END"
log "=========================================="
