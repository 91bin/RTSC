#!/usr/bin/env bash
# Aggregate every trained variant into IC + Option A stride=9 stagger CSVs
# under result/paper_table_results/{ic,stagger}/, then generate the paper
# tables (Table 3/4/5, summary.md) under result/paper_table_results/tables/.
#
# Prerequisites:
#   - result/scripts/ablation/run.sh <variant> <mode> has been run for every
#     variant (produces test_predictions_*.npz under result/ablation/<v>/<mode>/).
#   - result/scripts/main/train_baselines.sh + train_rtsc_former.sh have
#     populated result/main/{rtsc_former,baselines/<MODEL>}/.
#   - baseline/run/bake_close_prices.py has produced
#     result/close_prices/6panel/close_prices_<DS>.npz (needed for
#     entry_offset > 0 Option A execution).
#
# Usage: bash result/scripts/ablation/aggregate.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DATASETS=(ACL18 KDD17 NDX100 CSI300 NI225 FTSE100)
SEEDS=(21 22 23 24 25 26 27 28 29 30)
CLOSE_DIR="result/close_prices/6panel"

METRICS_DIR="result/paper_table_results"
IC_DIR="$METRICS_DIR/ic"
STAGGER_DIR="$METRICS_DIR/stagger"
TABLES_DIR="$METRICS_DIR/tables"
mkdir -p "$IC_DIR" "$STAGGER_DIR" "$TABLES_DIR"

# (key, pred_dir_rel). Ablation variants use result/ablation/<v>/all/;
# baselines use result/main/baselines/<M>/all/.
declare -a PAIRS=(
  # Table 5 ablations (13)
  "3d_index_in_both|result/ablation/3d_index_in_both/all"
  "mctx_prior_only|result/ablation/mctx_prior_only/all"
  "3_no_market_prior|result/ablation/3_no_market_prior/all"
  "mctx_nowhere|result/ablation/mctx_nowhere/all"
  "1_no_cl_3d|result/ablation/1_no_cl_3d/all"
  "noise_std_0p00_3d|result/ablation/noise_std_0p00_3d/all"
  "aug_input_noise_3d|result/ablation/aug_input_noise_3d/all"
  "aug_hidden_prepool_noise_3d|result/ablation/aug_hidden_prepool_noise_3d/all"
  "neg_random_inbatch_3d|result/ablation/neg_random_inbatch_3d/all"
  "neg_return_distance_3d|result/ablation/neg_return_distance_3d/all"
  "loss_dist_infonce_3d|result/ablation/loss_dist_infonce_3d/all"
  # σ sensitivity sweep (3 new + noise_std_0p00 + 3d_index_in_both reused)
  "noise_std_0p01_3d|result/ablation/noise_std_0p01_3d/all"
  "noise_std_0p02_3d|result/ablation/noise_std_0p02_3d/all"
  "noise_std_0p10_3d|result/ablation/noise_std_0p10_3d/all"
  # α sensitivity sweep (in merged/ subdir per legacy layout)
  "neg_p_0p01_3d|result/ablation/neg_p_0p01_3d/merged"
  "neg_p_0p10_3d|result/ablation/neg_p_0p10_3d/merged"
  "neg_p_0p20_3d|result/ablation/neg_p_0p20_3d/merged"
  # Tokenization variants
  "tok_stock_window|result/tokenization_ablation/stock_window/all"
  "tok_temporal_panel|result/tokenization_ablation/temporal_panel/all"
  "tok_feature_wise|result/tokenization_ablation/feature_wise/all"
  # Baselines
  "bl_Adv-ALSTM|result/main/baselines/Adv-ALSTM/all"
  "bl_DTML|result/main/baselines/DTML/all"
  "bl_iTransformer|result/main/baselines/iTransformer/all"
  "bl_MASTER|result/main/baselines/MASTER/all"
  "bl_StockMixer|result/main/baselines/StockMixer/all"
  "bl_TCN|result/main/baselines/TCN/all"
  "bl_TS2Vec|result/main/baselines/TS2Vec/all"
)

for entry in "${PAIRS[@]}"; do
  IFS='|' read -r key pdir <<< "$entry"
  if [ ! -d "$pdir" ] || ! ls "$pdir"/test_predictions_*.npz > /dev/null 2>&1; then
    echo "[skip] $key: no npz at $pdir"; continue
  fi
  echo "[agg] $key ($pdir)"
  "$PYTHON_BIN" -u baseline/run/compute_ic.py \
    --pred-dir "$pdir" --datasets "${DATASETS[@]}" --seeds "${SEEDS[@]}" \
    --out-csv "$IC_DIR/ic_${key}.csv" --label "$key" >/dev/null
  "$PYTHON_BIN" -u baseline/run/stagger_portfolio.py \
    --pred-dir "$pdir" --datasets "${DATASETS[@]}" --seeds "${SEEDS[@]}" \
    --top-k 10 --hold-days 10 --cost-bps 30 \
    --entry-offset 1 --rebalance-stride 9 \
    --close-prices-dir "$CLOSE_DIR" \
    --out-csv "$STAGGER_DIR/stagger_${key}.csv" >/dev/null
done

echo
echo "[tables] baseline/run/generate_paper_tables.py"
"$PYTHON_BIN" -u baseline/run/generate_paper_tables.py \
  --metrics-dir "$METRICS_DIR" \
  --close-prices-dir "$CLOSE_DIR" \
  --pred-root . \
  --out-dir "$TABLES_DIR"

echo
echo "[sensitivity] result/scripts_ablation/sensitivity_plot_option_a.py"
"$PYTHON_BIN" -u result/scripts_ablation/sensitivity_plot_option_a.py

echo
echo "[done] IC + stagger + tables + sensitivity written under $METRICS_DIR/"
