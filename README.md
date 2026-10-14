# RTSC (Reproduction Package)

Cross-sectional stock direction prediction with a **R**eturn-Aware **T**oken-**S**pace
**C**ontrastive- transFormer (RTSC): an axial-attention backbone over
per-cell stock–time tokens, a residual market-prior head, and a token-space
contrastive auxiliary loss with Student-t tail negative gating.

The paper trains on two experiment tracks:

1. **Fixed-split panel benchmarks** (six datasets, T=40 window, h=10 label):
   ACL18, KDD17, NDX100, CSI300, NI225, FTSE100.
2. **Rolling-window backtest** (NASDAQ_TOP_175): 3-year train + 1-year val +
   6-month test, stride 6 months, using a point-in-time NASDAQ-listed universe
   filtered to top-175 by market capitalization.

Portfolio primary setting throughout: **top-K = 10, hold = 10 days,
cost = 30 bps round-trip**, stagger portfolio (Method 2, daily mark-to-market).

---

## 1. Environment

- Python 3.10+
- PyTorch 2.x with CUDA (Flash-SDPA compatible)
- Dependencies in `requirements.txt`

```bash
pip install -r requirements.txt
```

A ready-to-run docker image is defined in `docker/` and `docker-compose.yml`
(python 3.10, torch 2.6.0+cu124, repo mounted at `/app`). Every command below
runs identically on host or inside docker; if you use docker, prefix the
command with:

```bash
docker exec -e PYTHON_BIN=/usr/bin/python3 <container_name> bash -c "cd /app && <cmd>"
```

---

## 2. Data

Panel data expected at `/data/cl_stock/` (override with `--data-root <path>`
in every launcher). Paths are configured in `model/FTTCL/constants.py`.

**Fixed-split panels** (Track 1):

```
/data/cl_stock/
├── ACL18/price/ourpped/*.csv    + trading_dates.csv + SNP.csv (index)
├── KDD17/ourpped/*.csv          + trading_dates.csv + SPY.csv (index)
├── NDX100/ourpped/*.csv         + trading_dates.csv + index.csv
├── CSI300/ourpped/*.csv         + trading_dates.csv + index.csv
├── NI225/ourpped/*.csv          + trading_dates.csv + index.csv
└── FTSE100/ourpped/*.csv        + trading_dates.csv + index.csv
```

Each per-stock CSV has 13 columns `[feat_0…feat_10, label, close]`; the
loader computes h-day labels from `close` when `--dtml-pred-horizon > 1`.

**NASDAQ_TOP_175 rolling panel** (Track 2):

```
/data/cl_stock/custom_usa/
├── price_US.pkl        # Compustat US Security Daily, all NASDAQ tickers
└── NASDAQ.csv          # NASDAQ Composite (^IXIC) close prices
```

The `NASDAQ_TOP_175` loader (see `CUSTOM_PKL_DATASETS` in `constants.py`)
filters `price_US.pkl` down to `exchg == 14` (NASDAQ) and, for each fold,
selects the top-175 tickers by market cap as of the fold's training-window
start (`--marketcap-ranking-date`). It computes 11 ACL18-style price / MA
disparity features on the fly.

**Automatic dataset cleanup** (applied only to fixed-split panels; controlled
by `DTML_STOCK_EXCLUDE` / `DTML_LEADING_TRIM` in `constants.py`):
- ACL18 drops `AGFS`, `BABA` (long pre-listing placeholder runs).
- NDX100 drops `CDW`, `GOOG`, `KHC`, `PYPL`, `TEAM`.
- KDD17 trims 29 leading placeholder rows (SPY.csv trimmed in lockstep).
- CSI300 trims 28 leading placeholder rows.

---

## 3. Main results — six fixed-split panels

Reproduces `result/paper_table_results/tables/table3.csv` (and `table4.csv`
for per-dataset RTSC-Former breakdown).

### 3.1 Train RTSC-Former (main model)

```bash
# GPU 0 covers ACL18, KDD17, NDX100
bash result/scripts/main/train_rtsc_former.sh gpu0

# GPU 1 covers CSI300, NI225, FTSE100 (launch in parallel)
bash result/scripts/main/train_rtsc_former.sh gpu1

# Or all six sequentially on GPU 0:
bash result/scripts/main/train_rtsc_former.sh gpu0_all
```

Runtime: ~45 min per GPU, 6 datasets × 10 seeds × 40 epochs, AMP enabled,
`--dtml-batch-size 32`. Per-seed predictions land in
`result/main/rtsc_former/<mode>/test_predictions_<DATASET>_seed<SEED>.npz`.

### 3.2 Train the seven external baselines

```bash
# One model at a time (per-baseline hyperparameters live in each runner):
for m in Adv-ALSTM DTML iTransformer MASTER StockMixer TCN TS2Vec; do
  bash result/scripts/main/train_baselines.sh "$m" gpu0
  bash result/scripts/main/train_baselines.sh "$m" gpu1
done
```

Output: `result/main/baselines/<MODEL>/<mode>/test_predictions_*.npz`.

### 3.3 IC + Option A stride=9 portfolio metrics

Aggregation for both main baselines and every ablation variant is unified
under one command:

```bash
bash result/scripts/ablation/aggregate.sh
```

For each config it runs `baseline/run/compute_ic.py` and
`baseline/run/stagger_portfolio.py` with `--entry-offset 1
--rebalance-stride 9 --close-prices-dir result/close_prices/6panel`
(Option A: T+1 entry, 9-day rebalance stride, no idle capital),
then calls `baseline/run/generate_paper_tables.py` to assemble
`result/paper_table_results/tables/{table3,table4,table5}.csv` and
`summary.md`. Sensitivity α/σ sweep + figure are produced by
`result/scripts_ablation/sensitivity_plot_option_a.py` (also invoked at
the end of `aggregate.sh`).

Per-config raw metrics land at:
- `result/paper_table_results/ic/ic_<key>.csv`
- `result/paper_table_results/stagger/stagger_<key>.csv`

Close prices must be baked once before aggregation:

```bash
python3 baseline/run/bake_close_prices.py \
  --datasets ACL18 KDD17 NDX100 CSI300 NI225 FTSE100 \
  --out-dir result/close_prices/6panel
```

The null baselines shown in `table3.csv` are:
- **Equal Weight (1/N)** — deterministic; reads `bench_ann`/`bench_sharpe`
  from any stagger CSV (identical across models).
- **Random Selection** — averaged over 10 seeds
  (`np.random.default_rng(1000 + seed)`).

---

## 4. Ablation studies

Reproduces `result/paper_table_results/tables/table5.csv`. Thirteen
variants, all derived from the full model:

- **Section 1 — Market Context** (4 configs):
  `3d_index_in_both` (full), `mctx_prior_only`, `3e_prior_no_index`, `mctx_nowhere`.
- **Section 2 — Contrastive Mechanism** (9 configs):
  `1_no_cl_3d`, `noise_std_0p00_3d`, `noise_std_0p10_3d`,
  `aug_input_noise_3d`, `aug_hidden_prepool_noise_3d`,
  `neg_random_inbatch_3d`, `neg_return_distance_3d`,
  `fixed_lambda_3d`, `loss_dist_infonce_3d`.
- **Section 3 — Tokenization** (3 configs): see 4.2 below.

Variant → CSV-row mapping is documented inline in
`result/scripts/ablation/run.sh`.

### 4.1 Run any ablation variant

```bash
# Both-GPU parallel (recommended):
bash result/scripts/ablation/run.sh 3d_index_in_both gpu0    # ACL18 KDD17 NDX100
bash result/scripts/ablation/run.sh 3d_index_in_both gpu1    # CSI300 NI225 FTSE100

# Or single-GPU sequential:
bash result/scripts/ablation/run.sh 3d_index_in_both gpu0_all
```

Predictions land in `result/ablation/<variant>/<mode>/test_predictions_*.npz`.

### 4.2 Tokenization ablation (Section 3)

```bash
for v in stock_window temporal_panel feature_wise; do
  bash result/scripts/tokenization/run.sh "$v" gpu0
  bash result/scripts/tokenization/run.sh "$v" gpu1
done
```

The "Proposed (cell token)" row in the tokenization table reuses the
`3d_index_in_both` outputs since it is byte-for-byte the `ft_linear`
main configuration.

### 4.3 Aggregate ablation metrics

Once every variant has completed both `gpu0` and `gpu1`:

```bash
bash result/scripts/ablation/aggregate.sh
```

This merges each variant's `gpu0/` + `gpu1/` predictions with relative
symlinks, then computes IC and stagger portfolio metrics for every variant
into `result/metrics/ic/ablation_<variant>.csv` and
`result/metrics/stagger/ablation_<variant>_k10_c30.csv`.

---

## 5. NASDAQ_TOP_175 rolling backtest

Reproduces the extended-panel cumulative-return figure and the top-175
long-window results reported in the paper.

### 5.1 Fold schedule

Fold `k = 1..K`, stride 6 months, 3y train / 1y val / 6m test:

```
train_start = 2006-01-01 + 6·(k-1) months
val_start   = train_start + 3 years
test_start  = val_start   + 1 year
test_end    = test_start  + 6 months
```

With panel data through 2026-07 you can run up to `k = 33` (test window
2026-01 → 2026-07). The paper reports **k = 17..33** (test windows spanning
2018-H1 → 2026-H1).

### 5.2 Train RTSC-Former on every fold

```bash
# One fold at a time (10 seeds):
for k in $(seq 17 33); do
  bash result/scripts/nasdaq_top_175/train_rtsc_former_fold.sh "$k" 0 \
    21 22 23 24 25 26 27 28 29 30
done
```

Runtime per fold on a single GPU ~60–90 min (varies with universe size and
early-stop patience). Predictions land in
`result/nasdaq_top_175/rtsc_former/fold<K>/test_predictions_NASDAQ_TOP_175_seed<S>.npz`.

### 5.3 Train baselines on every fold

```bash
for m in Adv-ALSTM DTML iTransformer MASTER StockMixer TCN TS2Vec; do
  for k in $(seq 17 33); do
    bash result/scripts/nasdaq_top_175/train_baseline_fold.sh "$m" "$k" 0 \
      21 22 23 24 25 26 27 28 29 30
  done
done
```

### 5.4 Stagger portfolio metrics

```bash
# Same fold range you trained on (paper: 17..33)
bash result/scripts/nasdaq_top_175/compute_stagger.sh 17 33
```

Per-fold CSVs land in
`result/nasdaq_top_175/metrics/stagger/<model>/fold<K>.csv`.

The paper's cumulative-return figure is built by averaging the ten
seed-level equity paths per fold (independent compounding, then mean),
concatenating the resulting fold curves end-to-end, and multiplying the
concatenated curve with a +9-trading-day tail extension so the final
stagger cycle can close out cleanly.

---

## 6. Main model configuration reference

The full model corresponds to the `3d_index_in_both` variant. All launchers
above hard-code these settings; the table documents what each flag does.

### 6.1 Market-index dual routing (RTSC-Former's core)

| Flag | Value | What it does |
|:--|:--|:--|
| `--include-market-index` | on | Broadcast daily index return as feature slot 11 (standardized). Backbone attends to it. |
| `--history-extra-features` | `label_return_marketidx` | Append unstandardized label / return / midx as slots 12–14. |
| `--history-extra-placement` | `post_norm` | Keep slots 12–14 in raw scale (excluded from standardization). |
| `--market-prior-head` | `mlp` | Constructs `MarketPriorResidual` (input dim 21) reading slots 12–14. |
| `--market-prior-scale` | `0.5` | Multiplier on the residual output. |
| `--market-prior-hidden` | `32` | MLP hidden dim. |
| `--market-prior-train-positive-rate-floor` | `0.495` | Gate the residual off when train positive rate falls below this. |
| `--market-prior-train-positive-rate-low-scale` | `0.0` | Multiplier below the floor (0 = disabled). |

### 6.2 Contrastive auxiliary loss

| Flag | Value | Purpose |
|:--|:--|:--|
| `--aux-lens-mode` | `dist_triplet` | Return-distance triplet objective. |
| `--lens-neg-selection` | `student_t_tail` | Negatives = cross-date cells beyond the Student-t tail. |
| `--lens-neg-nu` | `4` | Student-t degrees of freedom. |
| `--lens-neg-scale` | `1.0` | Scale for `Δr` normalization. |
| `--lens-neg-p-threshold` | `0.05` | Tail p-value → x_crit ≈ 2.776 for ν=4. |
| `--lens-lambda-nce` | `0.1` | Base λ (initial value for adaptive λ). |
| `--lens-lambda-adaptive` | on | Learn λ via softplus (dropped by `fixed_lambda_3d`). |
| `--lens-noise-location` | `token` | Positive view = tokenizer output + Gaussian noise. |
| `--lens-view-feature-dropout` | `0.0` | No feature dropout in the positive view. |
| `--lens-view-time-mask-prob` | `0.0` | No temporal masking. |

### 6.3 Backbone + tokenizer + training

| Flag | Value | Purpose |
|:--|:--|:--|
| `--feature-tokenizer` | `ft_linear` | Per-feature linear embedding. |
| `--feature-reduction` | `mean` | Reduce feature tokens back to `d_model` per cell. |
| `--dtml-seq-len` | `40` | Look-back window T. |
| `--dtml-pred-horizon` | `10` | Predict h-day forward return direction. |
| `--epochs` | `40` | Max training epochs. |
| `--patience` | `40` | No early stop (matches paper). |
| `--dtml-batch-size` | `32` | Train batch (per-date panel). Must stay ≤ 32 to avoid Flash-SDPA hard limits at these sequence lengths. |
| `--dtml-eval-batch-size` | `128` | Eval batch. |
| `--amp` | on | Mixed-precision. |
| `--save-test-predictions` | on | Persist per-seed npz for downstream backtest. |

### 6.4 Classification-threshold policy

`--dtml-threshold`, `--dtml-threshold-mode`, `--dtml-threshold-min/max`,
`--dtml-positive-rate-target-*`, `--dtml-train-rate-fixed-threshold-band`
produce a calibrated decision threshold per dataset so that
`test_pred_positive_rate` stays close to the train positive rate under
bounded drift. Values in the launchers reproduce the paper's setting;
changing them moves Accuracy but leaves the ranking-based metrics (IC,
RankIC, AR, Sharpe) invariant.

---

## 7. Repository layout

```
model/FTTCL/
  cli.py            argparse entry point (all training flags)
  constants.py      DTML_DATASET_PATHS, CUSTOM_PKL_DATASETS, cleanup dicts
  data.py           panel loader (fixed-split + rolling pkl); winsorize + standardize
  backbone.py       axial cross-sectional attention encoder
  heads.py          StockDirectionClassifier + backbone-drop routing
  prior_head.py     MarketPriorResidual MLP
  aux.py            LensAuxLoss (dist_triplet, dist_infonce, sup_triplet, Student-t gating)
  ...

baseline/
  run/adv_alstm_runner.py                Adv-ALSTM (Feng et al. IJCAI 2019)
  run/stockmixer_paper_faithful_runner.py StockMixer (Fan et al. AAAI 2024)
  run/matched_deep_baselines_runner.py    TCN, TS2Vec, iTransformer
  run/compute_ic.py                       IC / RankIC / ICIR / RankICIR
  run/stagger_portfolio.py                Method-2 stagger backtest
  run/null_baseline_portfolio.py          1/N (equal weight), Random Selection
  test/dtml_real_runner.py                DTML (Yoo et al. KDD 2021, self-contained port)
  test/master_runner.py                   MASTER (Li et al. AAAI 2024)

result/
  scripts/main/                     RTSC-Former + baselines on the six fixed panels
  scripts/ablation/                 Sec-1 + Sec-2 ablations
  scripts/tokenization/             Sec-3 tokenization ablations
  scripts/nasdaq_top_175/           Rolling-window training + stagger metric
  paper_table_results/
    ic/                             Per-config IC CSVs
    stagger/                        Per-config Option A stride=9 stagger CSVs
    tables/
      table3.csv                    Reproduces main-table numbers
      table4.csv                    Per-dataset RTSC-Former breakdown
      table5.csv                    Reproduces ablation table numbers
      sensitivity_sweep.csv         α and σ sensitivity aggregates
      summary.md                    All tables in markdown form
    sensitivity_combined_option_a.png
```

---

## 8. Reproduction quick-start

```bash
# Track 1: six-panel main + baselines
bash result/scripts/main/train_rtsc_former.sh gpu0 & \
bash result/scripts/main/train_rtsc_former.sh gpu1 & wait
for m in Adv-ALSTM DTML iTransformer MASTER StockMixer TCN TS2Vec; do
  bash result/scripts/main/train_baselines.sh "$m" gpu0
  bash result/scripts/main/train_baselines.sh "$m" gpu1
done
# Aggregate everything (main + ablation + tokenization + sensitivity)
bash result/scripts/ablation/aggregate.sh

# Track 1: ablations (13 variants)
for v in 3d_index_in_both mctx_prior_only 3e_prior_no_index mctx_nowhere \
         1_no_cl_3d noise_std_0p00_3d noise_std_0p10_3d \
         aug_input_noise_3d aug_hidden_prepool_noise_3d \
         neg_random_inbatch_3d neg_return_distance_3d \
         fixed_lambda_3d loss_dist_infonce_3d; do
  bash result/scripts/ablation/run.sh "$v" gpu0
  bash result/scripts/ablation/run.sh "$v" gpu1
done
for v in stock_window temporal_panel feature_wise; do
  bash result/scripts/tokenization/run.sh "$v" gpu0
  bash result/scripts/tokenization/run.sh "$v" gpu1
done
bash result/scripts/ablation/aggregate.sh

# Track 2: NASDAQ_TOP_175 rolling (folds 17..33 = paper reporting range)
for k in $(seq 17 33); do
  bash result/scripts/nasdaq_top_175/train_rtsc_former_fold.sh "$k" 0 \
    21 22 23 24 25 26 27 28 29 30
done
for m in Adv-ALSTM DTML iTransformer MASTER StockMixer TCN TS2Vec; do
  for k in $(seq 17 33); do
    bash result/scripts/nasdaq_top_175/train_baseline_fold.sh "$m" "$k" 0 \
      21 22 23 24 25 26 27 28 29 30
  done
done
bash result/scripts/nasdaq_top_175/compute_stagger.sh 17 33
```
