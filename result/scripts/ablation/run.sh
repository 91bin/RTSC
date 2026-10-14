#!/usr/bin/env bash
# Ablation launcher for RTSC-Former on the six h=10 panels.
#
# All 14 variants correspond directly to rows in
# result/paper_table_results/ablation_results.csv:
#
#   Section 1 (Market Context)
#     3d_index_in_both              — Full model (RTSC-Former-AW)
#     mctx_prior_only               — Not In feature tokenizer input
#     3e_prior_no_index             — Not in Prior feature
#     mctx_nowhere                  — NoWhere
#
#   Section 2 (Contrastive Mechanism)
#     1_no_cl_3d                    — No Contrastive objective
#     noise_std_0p00_3d             — No augmentation (σ=0)
#     noise_std_0p10_3d             — Higher noise (σ=0.10)
#     aug_input_noise_3d            — Input-space Gaussian noise
#     aug_hidden_prepool_noise_3d   — Post-encoder hidden noise
#     neg_random_inbatch_3d         — Random in-batch negative
#     neg_return_distance_3d        — Return-distance hard negative
#     fixed_lambda_3d               — Fixed lambda 0.1
#     loss_dist_infonce_3d          — InfoNCE Loss
#
#   Section 3 (Tokenization) — see result/scripts/tokenization/run.sh
#
# Usage:
#   bash result/scripts/ablation/run.sh <variant> <mode>
#     mode ∈ {gpu0, gpu1, gpu0_all}
#       gpu0     : ACL18 KDD17 NDX100      (on GPU 0)
#       gpu1     : CSI300 NI225 FTSE100    (on GPU 1)
#       gpu0_all : all six datasets        (on GPU 0)
#
# Output: result/ablation/<variant>/<mode>/test_predictions_*.npz

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"

VARIANT="${1:?variant required; see comments above for full list}"
MODE="${2:?mode required: gpu0|gpu1|gpu0_all}"

case "$MODE" in
  gpu0)     DATASETS=(ACL18 KDD17 NDX100);                       export CUDA_VISIBLE_DEVICES=0 ;;
  gpu1)     DATASETS=(CSI300 NI225 FTSE100);                     export CUDA_VISIBLE_DEVICES=1 ;;
  gpu0_all) DATASETS=(ACL18 KDD17 NDX100 CSI300 NI225 FTSE100);  export CUDA_VISIBLE_DEVICES=0 ;;
  all)      DATASETS=(ACL18 KDD17 NDX100 CSI300 NI225 FTSE100) ;; # honor caller's CUDA_VISIBLE_DEVICES
  *) echo "mode must be gpu0|gpu1|gpu0_all" >&2; exit 2 ;;
esac

# ---- shared base arguments ----
BASE_ARGS=(
  --experiments dtml
  --dtml-datasets "${DATASETS[@]}"
  --seeds 21 22 23 24 25 26 27 28 29 30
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

# Group flags added/dropped per variant.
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
    # Full model. Market index is fed to BOTH backbone (broadcast channel) and
    # prior head (via label_return_marketidx history extras).
    VARIANT_ARGS=("${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}" "${CL_ARGS[@]}") ;;
  mctx_prior_only)
    # Sec1 "Not In feature tokenizer input": backbone sees only raw 11 features,
    # prior head reads label/return/midx via history extras.
    VARIANT_ARGS=("${HIST_ARGS_3D[@]}" "${MPRIOR_ARGS[@]}" "${CL_ARGS[@]}" --backbone-drop-last-n-extras 3) ;;
  3e_prior_no_index)
    # Sec1 "Not in Prior feature": prior head exists but never sees the index;
    # backbone doesn't get the broadcast midx either. Prior reads label+return only.
    VARIANT_ARGS=("${HIST_ARGS[@]}" "${MPRIOR_ARGS[@]}" "${CL_ARGS[@]}") ;;
  mctx_nowhere)
    # Sec1 "NoWhere": no market-context anywhere (no broadcast, no prior, no history).
    VARIANT_ARGS=("${HIST_ARGS_NONE[@]}" --market-prior-head none "${CL_ARGS[@]}") ;;
  1_no_cl_3d)
    # Sec2 "No Contrastive objective": full 3d but aux lens disabled.
    VARIANT_ARGS=("${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}" --aux-lens-mode none) ;;
  noise_std_0p00_3d)
    # Sec2 "No augmentation (σ=0)": positive view identical to anchor.
    VARIANT_ARGS=("${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}" "${CL_ARGS[@]}" --lens-noise-std 0.0) ;;
  noise_std_0p10_3d)
    # Sec2 "Higher noise (σ=0.10)".
    VARIANT_ARGS=("${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}" "${CL_ARGS[@]}" --lens-noise-std 0.10) ;;
  aug_input_noise_3d)
    # Sec2 "Input-space Gaussian noise": noise applied before tokenizer.
    VARIANT_ARGS=(
      "${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}"
      --aux-lens-mode dist_triplet
      --lens-neg-selection student_t_tail
      --lens-neg-nu 4 --lens-neg-scale 1.0 --lens-neg-p-threshold 0.05
      --lens-lambda-nce 0.1 --lens-lambda-adaptive
      --lens-noise-location input
      --lens-view-feature-dropout 0.0 --lens-view-time-mask-prob 0.0
    ) ;;
  aug_hidden_prepool_noise_3d)
    # Sec2 "Post-encoder hidden noise": noise applied after encoder, before pool.
    VARIANT_ARGS=(
      "${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}"
      --aux-lens-mode dist_triplet
      --lens-neg-selection student_t_tail
      --lens-neg-nu 4 --lens-neg-scale 1.0 --lens-neg-p-threshold 0.05
      --lens-lambda-nce 0.1 --lens-lambda-adaptive
      --lens-noise-location hidden_prepool
      --lens-view-feature-dropout 0.0 --lens-view-time-mask-prob 0.0
    ) ;;
  neg_random_inbatch_3d)
    # Sec2 "Random in-batch negative": no Student-t gating.
    VARIANT_ARGS=(
      "${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}"
      --aux-lens-mode dist_triplet
      --lens-neg-selection random_inbatch
      --lens-lambda-nce 0.1 --lens-lambda-adaptive
      --lens-noise-location token
      --lens-view-feature-dropout 0.0 --lens-view-time-mask-prob 0.0
    ) ;;
  neg_return_distance_3d)
    # Sec2 "Return-distance hard negative; no Student-t gating".
    VARIANT_ARGS=(
      "${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}"
      --aux-lens-mode dist_triplet
      --lens-neg-selection return_distance
      --lens-neg-scale 1.0
      --lens-lambda-nce 0.1 --lens-lambda-adaptive
      --lens-noise-location token
      --lens-view-feature-dropout 0.0 --lens-view-time-mask-prob 0.0
    ) ;;
  fixed_lambda_3d)
    # Sec2 "fixed lambda 0.1": no adaptive weighting.
    VARIANT_ARGS=(
      "${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}"
      --aux-lens-mode dist_triplet
      --lens-neg-selection student_t_tail
      --lens-neg-nu 4 --lens-neg-scale 1.0 --lens-neg-p-threshold 0.05
      --lens-lambda-nce 0.1
      --lens-noise-location token
      --lens-view-feature-dropout 0.0 --lens-view-time-mask-prob 0.0
    ) ;;
  loss_dist_infonce_3d)
    # Sec2 "InfoNCE Loss, with Multi-Negatives".
    VARIANT_ARGS=(
      "${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}"
      --aux-lens-mode dist_infonce
      --lens-neg-selection student_t_tail
      --lens-neg-nu 4 --lens-neg-scale 1.0 --lens-neg-p-threshold 0.05
      --lens-lambda-nce 0.1 --lens-lambda-adaptive
      --lens-noise-location token
      --lens-view-feature-dropout 0.0 --lens-view-time-mask-prob 0.0
    ) ;;
  3_no_market_prior)
    # Sec1 (Table 5): "w/o Prior Head" — keep midx in both backbone (broadcast)
    # and history extras (label_return_marketidx), but drop the residual prior
    # head so the classifier logit comes purely from the backbone.
    VARIANT_ARGS=(
      "${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" --market-prior-head none "${CL_ARGS[@]}"
    ) ;;
  noise_std_0p01_3d)
    # Sensitivity (Fig 3): σ = 0.01 (very low positive-view noise).
    VARIANT_ARGS=(
      "${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}" "${CL_ARGS[@]}"
      --lens-noise-std 0.01
    ) ;;
  noise_std_0p02_3d)
    # Sensitivity (Fig 3): σ = 0.02 (low positive-view noise).
    VARIANT_ARGS=(
      "${HIST_ARGS_3D[@]}" "${MIDX_ARGS[@]}" "${MPRIOR_ARGS[@]}" "${CL_ARGS[@]}"
      --lens-noise-std 0.02
    ) ;;
  *)
    echo "unknown variant: $VARIANT" >&2; exit 2 ;;
esac

OUT="result/ablation/${VARIANT}/${MODE}"
LOG_DIR=result/logs/ablation
mkdir -p "$OUT" "$LOG_DIR"
LOGFILE="$LOG_DIR/${VARIANT}_${MODE}.log"

echo "[$(date +%F_%T)] START ablation ${VARIANT} ${MODE} datasets=${DATASETS[*]}" | tee -a "$LOGFILE"

PYTHONPATH="$ROOT/model" "$PYTHON_BIN" -u -m cli \
  "${BASE_ARGS[@]}" \
  "${VARIANT_ARGS[@]}" \
  --gpu-memory-fraction 0.42 \
  --run-id "ablation_${VARIANT}_${MODE}" \
  --out-dir "$OUT" \
  >>"$LOGFILE" 2>&1

echo "[$(date +%F_%T)] END ablation ${VARIANT} ${MODE} (exit=$?)" | tee -a "$LOGFILE"
