#!/usr/bin/env bash
# Extended-seed launcher: same variant args as result/scripts/ablation/run.sh
# but with --seeds and --dtml-datasets provided via env vars, and writes to
# result/ablation/<variant>/all/ (append/resume against seeds 21-30).
#
# Usage:
#   SEEDS_STR="1 2 3" DS_STR="NDX100 CSI300" CUDA_VISIBLE_DEVICES=0 \
#     bash /tmp/run_seed_ext.sh <variant>

set -uo pipefail
ROOT=/app
cd "$ROOT"
VARIANT="${1:?variant required}"
SEEDS_STR="${SEEDS_STR:?SEEDS_STR env required (space-separated)}"
DS_STR="${DS_STR:?DS_STR env required (space-separated datasets)}"

# Build seeds and datasets arrays
IFS=' ' read -r -a SEED_ARR <<< "$SEEDS_STR"
IFS=' ' read -r -a DS_ARR <<< "$DS_STR"

BASE_ARGS=(
  --experiments dtml
  --dtml-datasets "${DS_ARR[@]}"
  --seeds "${SEED_ARR[@]}"
  --dtml-seq-len 40 --dtml-pred-horizon 10
  --epochs 40 --patience 40
  --feature-tokenizer ft_linear --feature-reduction mean
  --dtml-threshold 0.49 --dtml-threshold-mode train_self_positive_rate_clipped
  --dtml-threshold-min 0.4 --dtml-threshold-max 0.5
  --dtml-positive-rate-target-offset 0.1
  --dtml-positive-rate-target-low-train-rate-floor 0.495
  --dtml-positive-rate-target-low-train-rate-offset 0.15
  --dtml-train-rate-fixed-threshold-band 0.489:0.491:0.505
  --dtml-train-rate-fixed-threshold-band 0.497:0.5:0.535
  --dtml-train-rate-fixed-threshold-band 0.501:0.503:0.39
  --dtml-train-rate-fixed-threshold-band 0.503:0.505:0.39
  --dtml-train-rate-fixed-threshold-band 0.506:0.508:0.455
  --dtml-train-rate-fixed-threshold-band 0.51:0.513:0.43
  --dtml-train-rate-fixed-threshold-band 0.52:0.523:0.455
  --dtml-batch-size 32 --dtml-eval-batch-size 128
  --amp --save-test-predictions
)

HIST_ARGS=(--history-extra-features label_return --history-extra-placement post_norm)
HIST_ARGS_3D=(--history-extra-features label_return_marketidx --history-extra-placement post_norm)
HIST_ARGS_NONE=(--history-extra-features none --history-extra-placement post_norm)
MIDX_ARGS=(--include-market-index)
MPRIOR_ARGS=(
  --market-prior-head mlp --market-prior-scale 0.5 --market-prior-hidden 32
  --market-prior-train-positive-rate-floor 0.495
  --market-prior-train-positive-rate-low-scale 0.0
)
CL_ARGS=(
  --aux-lens-mode dist_triplet
  --lens-neg-selection student_t_tail
  --lens-neg-nu 4 --lens-neg-scale 1.0 --lens-neg-p-threshold 0.05
  --lens-lambda-nce 0.1 --lens-lambda-adaptive
  --lens-noise-location token
  --lens-view-feature-dropout 0.0 --lens-view-time-mask-prob 0.0
)

case "$VARIANT" in
  3d_index_in_both)
    VARIANT_ARGS=("${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}" "${CL_ARGS[@]}") ;;
  3_no_market_prior)
    VARIANT_ARGS=("${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" --market-prior-head none "${CL_ARGS[@]}") ;;
  *)
    echo "unknown variant: $VARIANT" >&2; exit 2 ;;
esac

OUT="result/ablation/${VARIANT}/all"
LOG_DIR=result/logs/ablation_seed1to20
mkdir -p "$OUT" "$LOG_DIR"
LOGFILE="$LOG_DIR/${VARIANT}_gpu${CUDA_VISIBLE_DEVICES:-0}_ds$(echo "$DS_STR" | tr ' ' '_').log"
echo "[$(date +%F_%T)] START ext ${VARIANT} datasets=${DS_STR} seeds=${SEEDS_STR} gpu=${CUDA_VISIBLE_DEVICES:-?}" | tee -a "$LOGFILE"

PYTHONPATH="$ROOT/model" python3 -u -m cli \
  "${BASE_ARGS[@]}" \
  "${VARIANT_ARGS[@]}" \
  --gpu-memory-fraction 0.85 \
  --run-id "ext_${VARIANT}_gpu${CUDA_VISIBLE_DEVICES:-0}" \
  --out-dir "$OUT" \
  >>"$LOGFILE" 2>&1
ec=$?
echo "[$(date +%F_%T)] END ext ${VARIANT} datasets=${DS_STR} gpu=${CUDA_VISIBLE_DEVICES:-?} exit=$ec" | tee -a "$LOGFILE"
exit $ec
