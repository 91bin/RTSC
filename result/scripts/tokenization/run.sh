#!/usr/bin/env bash
# Section 3 (Tokenization) ablation — three alternative token definitions
# trained against the full RTSC-Former recipe. The proposed cell-token row in
# result/paper_table_results/ablation_results.csv reuses
# result/ablation/3d_index_in_both, since it is byte-for-byte the ft_linear main
# configuration.
#
# Variants:
#   stock_window   — one L×F sequence per stock  (flat_mlp_stock)
#   temporal_panel — one S×F cross-section per time  (flat_mlp_temporal_panel)
#   feature_wise   — one scalar per feature + within-cell attention  (ft_feature_transformer)
#
# Usage:
#   bash result/scripts/tokenization/run.sh <variant> <mode>
#     variant ∈ {stock_window, temporal_panel, feature_wise}
#     mode    ∈ {gpu0, gpu1, gpu0_all}
#
# Output: result/tokenization_ablation/<variant>/<mode>/test_predictions_*.npz

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"

VARIANT="${1:?variant required: stock_window|temporal_panel|feature_wise}"
MODE="${2:?mode required: gpu0|gpu1|gpu0_all}"

case "$VARIANT" in
  stock_window)   TOKENIZER=flat_mlp_stock ;;
  temporal_panel) TOKENIZER=flat_mlp_temporal_panel ;;
  feature_wise)   TOKENIZER=ft_feature_transformer ;;
  *) echo "variant must be stock_window|temporal_panel|feature_wise" >&2; exit 2 ;;
esac

case "$MODE" in
  gpu0)     DATASETS=(ACL18 KDD17 NDX100);                       export CUDA_VISIBLE_DEVICES=0 ;;
  gpu1)     DATASETS=(CSI300 NI225 FTSE100);                     export CUDA_VISIBLE_DEVICES=1 ;;
  gpu0_all) DATASETS=(ACL18 KDD17 NDX100 CSI300 NI225 FTSE100);  export CUDA_VISIBLE_DEVICES=0 ;;
  all)      DATASETS=(ACL18 KDD17 NDX100 CSI300 NI225 FTSE100) ;; # honor caller's CUDA_VISIBLE_DEVICES
  *) echo "mode must be gpu0|gpu1|gpu0_all" >&2; exit 2 ;;
esac

OUT="result/tokenization_ablation/${VARIANT}/${MODE}"
LOG_DIR=result/logs/tokenization
mkdir -p "$OUT" "$LOG_DIR"
LOGFILE="$LOG_DIR/${VARIANT}_${MODE}.log"

echo "[$(date +%F_%T)] START tokenization ${VARIANT} ${MODE} datasets=${DATASETS[*]}" | tee -a "$LOGFILE"

PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u -m cli \
  --experiments dtml \
  --dtml-datasets "${DATASETS[@]}" \
  --seeds 21 22 23 24 25 26 27 28 29 30 \
  --dtml-seq-len 40 --dtml-pred-horizon 10 \
  --epochs 40 --patience 40 \
  --feature-tokenizer "$TOKENIZER" --feature-reduction mean \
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
  --run-id "tokenization_${VARIANT}_${MODE}" \
  --out-dir "$OUT" \
  >>"$LOGFILE" 2>&1

echo "[$(date +%F_%T)] END tokenization ${VARIANT} ${MODE} (exit=$?)" | tee -a "$LOGFILE"
