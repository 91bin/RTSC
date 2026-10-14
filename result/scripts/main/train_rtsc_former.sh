#!/usr/bin/env bash
# RTSC-Former (full model) on the six h=10 panels — 10 seeds per dataset.
#
# Usage:
#   bash result/scripts/main/train_rtsc_former.sh <mode>
#     mode ∈ {gpu0, gpu1, gpu0_all}
#       gpu0     : ACL18 KDD17 NDX100      (on GPU 0)
#       gpu1     : CSI300 NI225 FTSE100    (on GPU 1)
#       gpu0_all : all six datasets        (on GPU 0)
#
# Output predictions:
#   result/main/rtsc_former/<mode>/test_predictions_<DATASET>_seed<SEED>.npz
#
# Depends on: python env with PyTorch + CUDA available under $PYTHON_BIN
# (default: `python3`, override via env var if you use a conda binary).

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

MODE="${1:?mode required: gpu0|gpu1|gpu0_all}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

case "$MODE" in
  gpu0)     DATASETS=(ACL18 KDD17 NDX100);                       export CUDA_VISIBLE_DEVICES=0 ;;
  gpu1)     DATASETS=(CSI300 NI225 FTSE100);                     export CUDA_VISIBLE_DEVICES=1 ;;
  gpu0_all) DATASETS=(ACL18 KDD17 NDX100 CSI300 NI225 FTSE100);  export CUDA_VISIBLE_DEVICES=0 ;;
  all)      DATASETS=(ACL18 KDD17 NDX100 CSI300 NI225 FTSE100) ;; # honor caller's CUDA_VISIBLE_DEVICES
  *) echo "mode must be gpu0|gpu1|gpu0_all" >&2; exit 2 ;;
esac

OUT="result/main/rtsc_former/${MODE}"
LOG_DIR=result/logs/main
mkdir -p "$OUT" "$LOG_DIR"
LOGFILE="$LOG_DIR/rtsc_former_${MODE}.log"

echo "[$(date +%F_%T)] START rtsc_former mode=${MODE} datasets=${DATASETS[*]}" | tee -a "$LOGFILE"

PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u -m cli \
  --experiments dtml \
  --dtml-datasets "${DATASETS[@]}" \
  --seeds 21 22 23 24 25 26 27 28 29 30 \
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
  --gpu-memory-fraction 0.42 \
  --run-id "rtsc_former_${MODE}" \
  --out-dir "$OUT" \
  >>"$LOGFILE" 2>&1

echo "[$(date +%F_%T)] END rtsc_former mode=${MODE} (exit=$?)" | tee -a "$LOGFILE"
