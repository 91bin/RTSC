#!/usr/bin/env bash
# Seven external baselines on the six h=10 panels — 10 seeds per dataset.
#
# Baselines: Adv-ALSTM, DTML, iTransformer, MASTER, StockMixer, TCN, TS2Vec
#
# Usage:
#   bash result/scripts/main/train_baselines.sh <model> <mode>
#     model ∈ {Adv-ALSTM, DTML, iTransformer, MASTER, StockMixer, TCN, TS2Vec}
#     mode  ∈ {gpu0, gpu1, gpu0_all}
#
# Output predictions:
#   result/main/baselines/<model>/<mode>/test_predictions_<DATASET>_seed<SEED>.npz

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

MODEL="${1:?model required: Adv-ALSTM|DTML|iTransformer|MASTER|StockMixer|TCN|TS2Vec}"
MODE="${2:?mode required: gpu0|gpu1|gpu0_all}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

case "$MODE" in
  gpu0)     DATASETS=(ACL18 KDD17 NDX100);                       GPU_ID=0; export CUDA_VISIBLE_DEVICES="$GPU_ID" ;;
  gpu1)     DATASETS=(CSI300 NI225 FTSE100);                     GPU_ID=1; export CUDA_VISIBLE_DEVICES="$GPU_ID" ;;
  gpu0_all) DATASETS=(ACL18 KDD17 NDX100 CSI300 NI225 FTSE100);  GPU_ID=0; export CUDA_VISIBLE_DEVICES="$GPU_ID" ;;
  all)      DATASETS=(ACL18 KDD17 NDX100 CSI300 NI225 FTSE100); ;;  # honor caller's CUDA_VISIBLE_DEVICES
  *) echo "mode must be gpu0|gpu1|gpu0_all|all" >&2; exit 2 ;;
esac

OUT="result/main/baselines/${MODEL}/${MODE}"
LOG_DIR=result/logs/main
mkdir -p "$OUT" "$LOG_DIR"
LOGFILE="$LOG_DIR/baseline_${MODEL}_${MODE}.log"
SEEDS=(21 22 23 24 25 26 27 28 29 30)

echo "[$(date +%F_%T)] START baseline=${MODEL} mode=${MODE} datasets=${DATASETS[*]}" | tee -a "$LOGFILE"

case "$MODEL" in
  Adv-ALSTM)
    PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u baseline/run/adv_alstm_runner.py \
      --datasets "${DATASETS[@]}" --seeds "${SEEDS[@]}" \
      --out-dir "$OUT" --gpu-memory-gib 40 \
      >>"$LOGFILE" 2>&1
    ;;
  StockMixer)
    PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u baseline/run/stockmixer_paper_faithful_runner.py \
      --datasets "${DATASETS[@]}" --seeds "${SEEDS[@]}" \
      --out-dir "$OUT" --gpu-memory-gib 40 \
      >>"$LOGFILE" 2>&1
    ;;
  TCN|TS2Vec|iTransformer)
    PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u baseline/run/matched_deep_baselines_runner.py \
      --model "$MODEL" --datasets "${DATASETS[@]}" --seeds "${SEEDS[@]}" \
      --out-dir "$OUT" --gpu-memory-gib 40 \
      >>"$LOGFILE" 2>&1
    ;;
  DTML)
    for ds in "${DATASETS[@]}"; do
      for s in "${SEEDS[@]}"; do
        PYTHONPATH="$ROOT/model:$ROOT/baseline/test" "$PYTHON_BIN" -u baseline/test/dtml_real_runner.py \
          --datasets "$ds" --seed "$s" --device "cuda:0" \
          --save-test-predictions "$OUT" \
          --out "$OUT/dtml_results_${ds}_seed${s}.jsonl" \
          >>"$LOGFILE" 2>&1
      done
    done
    ;;
  MASTER)
    # --horizon 10 aligns with paper's Option A stride=9 execution: label becomes
    # P_{t+10}/P_{t+1} - 1 (9-day close-to-close), matching the RTSC/classifier
    # backtest anchor exactly (T+1 entry, exit t+10).
    PYTHONPATH="$ROOT/model:$ROOT/baseline/test" "$PYTHON_BIN" -u baseline/test/master_runner.py \
      --datasets "${DATASETS[@]}" --seeds "${SEEDS[@]}" --device "cuda:0" \
      --horizon 10 \
      --out-dir "$OUT" \
      >>"$LOGFILE" 2>&1
    ;;
  *)
    echo "unknown model: $MODEL" | tee -a "$LOGFILE"; exit 3 ;;
esac

echo "[$(date +%F_%T)] END baseline=${MODEL} mode=${MODE} (exit=$?)" | tee -a "$LOGFILE"
