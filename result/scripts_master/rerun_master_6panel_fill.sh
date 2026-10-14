#!/usr/bin/env bash
set -uo pipefail
cd /app
LOG=/app/result/logs/master_6panel_fill.log
mkdir -p /app/result/logs
log(){ echo "[$(date +%F_%T)] $*" | tee -a "$LOG"; }

MRUN="python3 -u /app/baseline/test/master_runner.py --horizon 10"

# GPU 0: NDX100 seeds 24-28, then FTSE100 seed 28
(
  log "[GPU0] START NDX100 seeds 24-28"
  CUDA_VISIBLE_DEVICES=0 $MRUN --datasets NDX100 --seeds 24 25 26 27 28 \
     --device cuda:0 --out-dir /app/result/main/baselines/MASTER/all_gpu0 >>"$LOG" 2>&1
  log "[GPU0] START FTSE100 seed 28"
  CUDA_VISIBLE_DEVICES=0 $MRUN --datasets FTSE100 --seeds 28 \
     --device cuda:0 --out-dir /app/result/main/baselines/MASTER/all_gpu0 >>"$LOG" 2>&1
  log "[GPU0] DONE"
) &
PID0=$!

# GPU 1: NDX100 seeds 29-30, NI225 seed 30, FTSE100 seeds 29-30
(
  log "[GPU1] START NDX100 seeds 29-30"
  CUDA_VISIBLE_DEVICES=1 $MRUN --datasets NDX100 --seeds 29 30 \
     --device cuda:0 --out-dir /app/result/main/baselines/MASTER/all_gpu1 >>"$LOG" 2>&1
  log "[GPU1] START NI225 seed 30"
  CUDA_VISIBLE_DEVICES=1 $MRUN --datasets NI225 --seeds 30 \
     --device cuda:0 --out-dir /app/result/main/baselines/MASTER/all_gpu1 >>"$LOG" 2>&1
  log "[GPU1] START FTSE100 seeds 29-30"
  CUDA_VISIBLE_DEVICES=1 $MRUN --datasets FTSE100 --seeds 29 30 \
     --device cuda:0 --out-dir /app/result/main/baselines/MASTER/all_gpu1 >>"$LOG" 2>&1
  log "[GPU1] DONE"
) &
PID1=$!

wait $PID0; log "gpu0 exit=$?"
wait $PID1; log "gpu1 exit=$?"

log "MERGE step: flatten all_gpu*/predictions/*.npz → all/"
for d in /app/result/main/baselines/MASTER/all_gpu0 /app/result/main/baselines/MASTER/all_gpu1; do
  cp -n "$d/predictions/"*.npz /app/result/main/baselines/MASTER/all/ 2>/dev/null || true
done
n=$(ls /app/result/main/baselines/MASTER/all/test_predictions_*.npz | wc -l)
log "final flat count: $n/60"
