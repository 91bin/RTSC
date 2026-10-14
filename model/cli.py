"""CLI entry point: parse_args, run_dtml, main."""
from __future__ import annotations

import argparse
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

from constants import MODEL_NAME, REPO_ROOT
from data import (
    CUSTOM_PKL_DATASETS,
    DTML_DATASET_PATHS,
    load_dtml_panel,
    load_dtml_panel_from_pkl,
)
from output import (
    base_row,
    clean_row,
    completed_keys,
    load_existing_rows,
    metric_columns,
    write_outputs,
)
from training import train_dtml_seed
from utils import choose_device, parse_name_list, seed_everything

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/data/cl_stock")
    parser.add_argument("--out-dir", default="baseline/results/default")
    parser.add_argument("--experiments", nargs="+", default=["dtml"], choices=["dtml"])
    parser.add_argument("--dtml-datasets", nargs="+", default=["all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--dtml-seq-len", type=int, default=5)
    parser.add_argument(
        "--dtml-pred-horizon", type=int, default=1,
        help="Prediction horizon in trading days. h=1 uses the paper-preprocessed next-day label; "
        "h>1 overrides labels as sign(close[t+h-1]/close[t-1] - 1) computed from the close column "
        "and shrinks each split's tail by h-1 dates to prevent forward leakage across split boundaries.",
    )
    parser.add_argument(
        "--label-anchor", choices=["prev", "next"], default="prev",
        help="Anchor convention for h>1 labels. 'prev' (default): close[t+h-1]/close[t-1] - 1 "
        "(uses yesterday's close). 'next' (MASTER / Qlib LABEL0): close[t+h]/close[t+1] - 1 "
        "(T+1 execution anchor; matches Option A stride=h-1 backtest exactly).",
    )
    parser.add_argument(
        "--data-start-date", type=str, default=None,
        help="Filter dataset to trading dates >= this ISO date (YYYY-MM-DD) before chronological "
        "80/10/10 split. Currently applied by the pkl-based loader only.",
    )
    parser.add_argument(
        "--data-end-date", type=str, default=None,
        help="Filter dataset to trading dates < this ISO date. Used with --data-start-date for rolling-window folds.",
    )
    parser.add_argument(
        "--val-start-date", type=str, default=None,
        help="Explicit val-split start date (YYYY-MM-DD). If set together with --test-start-date, overrides "
        "the default 80/10/10 chronological split.",
    )
    parser.add_argument(
        "--test-start-date", type=str, default=None,
        help="Explicit test-split start date (YYYY-MM-DD). Used together with --val-start-date.",
    )
    parser.add_argument(
        "--marketcap-ranking-date", type=str, default=None,
        help="If set, rank pkl-based dataset tickers by marketcap AS OF this date (using the "
        "most recent value ≤ date) and select top --dtml-max-stocks. Enables point-in-time "
        "market-cap universe for rolling-window folds. Zero lookahead: uses only info ≤ this date.",
    )
    parser.add_argument(
        "--exchange-filter", type=int, nargs="+", default=None,
        help="If set, filter pkl-based dataset to only these Compustat exchg codes "
        "(11=NYSE, 12=AMEX, 14=NASDAQ). Applied before marketcap ranking. Example: "
        "--exchange-filter 14 (NASDAQ-only, tech-heavy universe).",
    )
    parser.add_argument(
        "--val-selection-multi", action="store_true",
        help="During training, additionally track best-val-AR and best-val-LS-AR model states "
        "(alongside the primary best-val-MCC). At end, save 3 test-prediction npz files "
        "with suffixes _bestAR / _bestLSAR / (unsuffixed = bestMCC). Enables multi-criterion "
        "validation model selection.",
    )
    parser.add_argument("--val-selection-top-k", type=int, default=10,
        help="Top-K used for val AR / LS-AR selection when --val-selection-multi is on.")
    parser.add_argument("--val-selection-hold", type=int, default=10,
        help="Hold period for val AR / LS-AR selection.")
    parser.add_argument("--val-selection-cost-bps", type=float, default=30.0,
        help="Cost (bps) for val AR / LS-AR selection.")
    parser.add_argument("--dtml-batch-size", type=int, default=64)
    parser.add_argument("--dtml-eval-batch-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-mult", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--pooling", choices=["attention", "mean", "last"], default="attention")
    parser.add_argument("--attention-order", choices=["temporal_first", "stock_first"], default="temporal_first")
    parser.add_argument("--attention-block-mode", choices=["alternating", "stacked"], default="alternating",
        help="'alternating' (default) uses N AxialStockBlocks each doing [T,S] or [S,T]. "
        "'stacked' replaces them with N TemporalOnlyBlocks then N StockOnlyBlocks "
        "(or S then T under stock_first). Only affects the default (non-axial) backbone path.")
    parser.add_argument(
        "--feature-tokenizer",
        choices=[
            "cell",
            "gated_cell",
            "ft_linear",
            "ft_linear_axial_residual",
            "ft_hybrid",
            "ft_feature_transformer",
            "ft_feature_transformer_hybrid",
            "dual_ft_hybrid",
            "dual_view_ft_hybrid",
            "channel_ft",
            "channel_hybrid",
            "ft_residual_cell",
            "mixed_ft_gated",
            "flat_mlp_stock",
            "flat_mlp_temporal_panel",
            "ft_axial",
            "ft_axial_cell",
            "ft_axial_ftcell",
            "ft_axial_residual",
            "daft",
            "daft_hybrid",
        ],
        default="cell",
        help="Feature tokenizer used inside StockTimeBackbone.",
    )
    parser.add_argument("--feature-reduction", choices=["attention", "mean", "mean_attention"], default="attention")
    parser.add_argument("--attention-axes", default="tsf",
        help="Attention axis order for ft_axial* tokenizers (subset/permutation of t,s,f).")
    parser.add_argument("--attention-axes-schedule", default="",
        help="Optional comma-separated per-layer axis schedule for tri-axial blocks. "
        "One entry means all layers share it; otherwise the number of entries must equal --layers.")
    parser.add_argument("--temporal-patch-len", type=int, default=1,
        help="Patch length used by feature-preserving tri-axial tokenizers when >1.")
    parser.add_argument("--temporal-patch-stride", type=int, default=1,
        help="Stride between temporal patches for tri-axial tokenizers.")
    parser.add_argument("--axial-residual-gate-init", type=float, default=-4.0,
        help="Initial value of the sigmoid gate on the ft_axial_residual / ft_linear_axial_residual branch.")
    parser.add_argument(
        "--temporal-features",
        choices=["value", "delta", "value_delta", "value_delta_abs", "value_pct", "value_delta_pct"],
        default="value",
    )
    parser.add_argument("--pct-clip", type=float, default=10.0)
    parser.add_argument("--feature-mask-mode", choices=["none", "corr", "precision"], default="none")
    parser.add_argument("--feature-mask-keep-frac", type=float, default=1.0)
    parser.add_argument("--feature-mask-top-k", type=int, default=0,
        help="If >0, keep only the top-k highest-relation neighbours per feature (overrides keep-frac).")
    parser.add_argument("--feature-mask-threshold", type=float, default=0.0)
    parser.add_argument("--feature-mask-ridge", type=float, default=1e-3)
    parser.add_argument("--stock-mask-mode", choices=["none", "corr", "covariance", "precision"], default="none",
        help="If not 'none', build a per-training-panel stock attention mask from cross-stock relations.")
    parser.add_argument("--stock-mask-keep-frac", type=float, default=1.0)
    parser.add_argument("--stock-mask-top-k", type=int, default=0,
        help="If >0, keep only the top-k highest-relation neighbour stocks per stock (overrides keep-frac).")
    parser.add_argument("--stock-mask-threshold", type=float, default=0.0)
    parser.add_argument("--stock-mask-ridge", type=float, default=1e-3)
    parser.add_argument("--daft-router-top-k", type=int, default=2)
    parser.add_argument("--daft-expert-clip", type=float, default=5.0)
    parser.add_argument("--daft-router-hidden", type=int, default=32)
    parser.add_argument("--daft-router-smooth-weight", type=float, default=1e-3)
    parser.add_argument("--daft-router-balance-weight", type=float, default=1e-3)
    parser.add_argument("--daft-router-entropy-weight", type=float, default=0.0)
    parser.add_argument(
        "--head-type",
        choices=["bce", "t_nll", "mse_return"],
        default="bce",
        help="DTML output head: 'bce' (BCE on sign label), 't_nll' (Student-t NLL on raw return), "
             "'mse_return' (MSE on raw forward return, MASTER-style regression). "
             "For mse_return, ranking is by predicted return magnitude (higher=long).",
    )
    parser.add_argument(
        "--t-nu-init", type=float, default=30.0,
        help="Initial degrees-of-freedom (nu) for Student-t head. Larger -> closer to Gaussian at init.",
    )
    parser.add_argument(
        "--market-gate",
        choices=["none", "mean_var"],
        default="none",
        help="MASTER-style market gating on input features. 'mean_var' builds a market vector "
        "from cross-stock mean+variance at the last timestep and emits a softmax gate over features.",
    )
    parser.add_argument(
        "--market-gate-beta", type=float, default=1.0,
        help="Temperature for the market gate softmax. Lower beta -> sharper gate.",
    )
    parser.add_argument(
        "--aux-lens-mode",
        choices=[
            "none", "infonce", "triplet", "nce_tri", "sup_infonce", "sup_triplet",
            "dist_infonce", "dist_triplet", "recon", "both",
        ],
        default="none",
        help="Auxiliary contrastive/reconstruction loss. 'infonce'/'triplet' work at tokenizer "
        "output with noise-positive vs time-flipped negatives (self-supervised). "
        "'sup_infonce'/'sup_triplet' work at backbone-output embeddings with rich-augmented "
        "positive views and same-date/different-label negatives. "
        "'dist_infonce'/'dist_triplet' also work at backbone output, but pick negatives by "
        "return-distance (|Δnorm_return|>threshold on the same date). "
        "'recon' = Linear decoder MSE. 'both' = infonce + recon.",
    )
    parser.add_argument("--lens-lambda-nce", type=float, default=0.1,
        help="Weight for the contrastive aux loss (used for infonce/triplet/sup_triplet).")
    parser.add_argument("--lens-lambda-recon", type=float, default=0.1)
    parser.add_argument("--lens-noise-std", type=float, default=0.05)
    parser.add_argument("--lens-noise-distribution", choices=["gaussian", "student_t"], default="gaussian",
        help="Distribution used for the aux positive-view noise. student_t uses df=lens_noise_nu.")
    parser.add_argument("--lens-noise-nu", type=float, default=4.0,
        help="Degrees of freedom for Student-t noise (heavier tails at lower nu). Ignored for gaussian.")
    parser.add_argument("--lens-n-negs", type=int, default=4)
    parser.add_argument("--lens-temperature", type=float, default=0.1)
    parser.add_argument("--lens-triplet-margin", type=float, default=0.2,
        help="Cosine margin for triplet and sup_triplet modes (embeddings are L2-normalized).")
    parser.add_argument("--lens-view-feature-dropout", type=float, default=0.10,
        help="Feature-axis dropout probability for the sup_triplet positive view augmentation. "
        "Set 0 to disable. Ignored by other modes.")
    parser.add_argument("--lens-view-time-mask-prob", type=float, default=0.10,
        help="Time-axis mask probability for the sup_triplet positive view augmentation. "
        "Set 0 to disable. Ignored by other modes.")
    parser.add_argument("--sup-momentum-window", type=int, default=20,
        help="K = trailing daily returns used to compute per-ticker volatility for "
        "norm_return = h_return / (daily_std * sqrt(h)). 0 disables norm_return computation.")
    parser.add_argument("--sup-return-distance-threshold", type=float, default=1.0,
        help="Threshold on |Δnorm_return| for dist_infonce / dist_triplet negative selection. "
        "Same-date cells with return distance above this become negatives.")
    parser.add_argument("--lens-neg-selection",
        choices=["same_date_binary", "student_t_tail", "random_inbatch", "return_distance"], default="same_date_binary",
        help="How dist_triplet/dist_infonce pick negatives. 'same_date_binary' uses the legacy "
        "same-date + |Δr|>threshold rule. 'student_t_tail' drops the same-date constraint and "
        "keeps pairs whose |Δr/scale| is in the tail of a Student-t reference distribution. "
        "'random_inbatch' disables all gating — every valid non-self batch cell is a candidate; "
        "batch-hard mining downstream picks the hardest. "
        "'return_distance' uses a fixed |Δr/scale| > return_distance_threshold gate (cross-date "
        "allowed, no Student-t) — pure return-distance criterion.")
    parser.add_argument("--lens-neg-nu", type=float, default=4.0,
        help="Degrees of freedom for the Student-t reference distribution when neg_selection=student_t_tail.")
    parser.add_argument("--lens-neg-scale", type=float, default=1.0,
        help="Scale used to standardize |Δnorm_return| before evaluating Student-t survival prob.")
    parser.add_argument("--lens-neg-p-threshold", type=float, default=0.05,
        help="Two-tailed survival probability cutoff for student_t_tail negatives. Smaller = harder negatives.")
    parser.add_argument("--lens-pos-selection",
        choices=["noise_view", "student_t_center"], default="noise_view",
        help="How dist_triplet/dist_infonce pick positives. 'noise_view' keeps the legacy "
        "noise-augmented view. 'student_t_center' drops the noise view and picks a hardest "
        "positive from batch cells whose |Δr/scale| falls in the central mass of a Student-t.")
    parser.add_argument("--lens-pos-nu", type=float, default=4.0,
        help="Degrees of freedom for the Student-t reference distribution used to pick positives.")
    parser.add_argument("--lens-pos-scale", type=float, default=1.0,
        help="Scale used to standardize |Δnorm_return| before evaluating the positive central-mass prob.")
    parser.add_argument("--lens-pos-p-threshold", type=float, default=0.1,
        help="Central-mass probability P(|T|<x_crit) cutoff for student_t_center positives. "
        "Smaller = tighter positives (only very close returns).")
    parser.add_argument("--lens-lambda-adaptive", action="store_true",
        help="Learn the contrastive loss weight via softplus(param). Overrides --lens-lambda-nce "
        "which is only used as the initial value (via softplus^-1).")
    parser.add_argument(
        "--lens-noise-location",
        choices=["input", "token", "hidden_prepool"],
        default="input",
        help="Where to add the Gaussian/Student-t positive-view noise. 'input' (default) matches R1; "
        "'token' injects noise on tokenizer outputs; 'hidden_prepool' injects it after the "
        "attention encoder and before temporal pooling.")
    parser.add_argument("--bce-rank-keep-pct", type=float, default=0.0,
        help="Cross-sectional rank filter for BCE loss. Per date, keep only cells whose raw_y "
        "rank is in the top keep_pct or bottom keep_pct fraction; drop the middle. E.g. 0.3 "
        "→ keep top 30%% + bottom 30%%, drop middle 40%%. 0.0 (default) disables. Only affects "
        "BCE — aux/contrastive losses see the original mask.")
    # Legacy supervised contrastive on pooled stock embeddings. Separate from
    # the LensAuxLoss stack above (this one operates on the final pooled
    # embeddings directly and uses labels rather than return-distance for
    # negatives).
    parser.add_argument("--contrastive-loss-weight", type=float, default=0.0,
        help="Weight on the legacy same-label supervised contrastive auxiliary. 0 disables.")
    parser.add_argument("--contrastive-loss-mode", choices=["global", "daily"], default="global",
        help="'global' = InfoNCE across all valid cells in the batch. "
        "'daily' = InfoNCE within each date row separately then mean.")
    parser.add_argument("--contrastive-temperature", type=float, default=0.1)
    parser.add_argument("--contrastive-max-tokens", type=int, default=1024,
        help="Subsample cap for the contrastive similarity matrix.")
    parser.add_argument("--two-stage", action="store_true",
        help="Two-stage training: (1) contrastive-only warmup for --stage1-epochs, then freeze "
        "backbone; (2) train head (and market_prior) with main loss only.")
    parser.add_argument("--stage1-epochs", type=int, default=20,
        help="Number of contrastive-only warmup epochs when --two-stage is set.")
    parser.add_argument(
        "--disable-flash-sdp",
        action="store_true",
        help="Disable Flash Attention SDPA kernel (uses math+mem-efficient). "
        "Needed when batch*stocks*heads > 65535 (Flash backward hard limit).",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--top-frac", type=float, default=0.10)
    parser.add_argument("--dtml-annualization", type=float, default=252.0)
    parser.add_argument("--amp", action="store_true",
        help="Enable torch.cuda.amp autocast + GradScaler for training. CUDA-only.")
    parser.add_argument(
        "--gpu-memory-fraction",
        type=float,
        default=None,
        help="Optional per-process CUDA caching-allocator cap in (0, 1].",
    )
    parser.add_argument("--history-extra-features",
        choices=["none", "label", "return", "label_return", "label_return_marketidx"], default="none",
        help="Append prior-window per-day label and/or close-return to input features. "
             "`label_return_marketidx` additionally appends the market-index daily return as a "
             "third extra channel so the prior head can consume it — the backbone still does NOT "
             "see the market-index unless --include-market-index is separately set.")
    parser.add_argument("--history-extra-placement",
        choices=["pre_norm", "post_norm"], default="pre_norm",
        help="Whether history extras go through train-panel standardization or stay raw.")
    parser.add_argument("--include-market-index", action="store_true",
        help="Append daily market-index return as a new broadcast feature channel "
        "(same value across all stocks per date). Inserted BEFORE the label/close "
        "columns so it flows through the raw feature block and gets standardized "
        "via standardize_panel_splits (like the DTML z-features).")
    parser.add_argument("--dtml-threshold", type=float, default=0.5,
        help="Fixed probability threshold used unless overridden by --dtml-threshold-mode.")
    parser.add_argument("--dtml-threshold-mode", default="fixed",
        choices=[
            "fixed",
            "train_positive_rate", "train_positive_rate_clipped",
            "val_positive_rate", "val_positive_rate_clipped",
            "trainval_positive_rate", "trainval_positive_rate_clipped",
            "train_self_positive_rate", "train_self_positive_rate_clipped",
        ],
        help="How to select the final probability threshold. See threshold.py for semantics.")
    parser.add_argument("--dtml-threshold-min", type=float, default=0.0)
    parser.add_argument("--dtml-threshold-max", type=float, default=1.0)
    parser.add_argument("--dtml-positive-rate-target-offset", type=float, default=0.0,
        help="Offset added to positive-rate target before clipping.")
    parser.add_argument("--dtml-positive-rate-target-low-train-rate-floor", type=float, default=0.0,
        help="If train positive rate < this floor, use the low-train-rate offset instead.")
    parser.add_argument("--dtml-positive-rate-target-low-train-rate-offset", type=float, default=0.0,
        help="Offset used below --dtml-positive-rate-target-low-train-rate-floor.")
    parser.add_argument("--market-prior-head", choices=["none", "mlp"], default="none",
        help="Add MLP residual to logits/mu from history label/return + market stats + current output.")
    parser.add_argument("--market-prior-scale", type=float, default=1.0,
        help="Fixed scale on the market-prior residual output.")
    parser.add_argument("--market-prior-hidden", type=int, default=16)
    parser.add_argument("--market-prior-history-window", type=int, default=3)
    parser.add_argument("--market-prior-zero-init", action=argparse.BooleanOptionalAction, default=True,
        help="Zero-init the final layer so training starts as identity.")
    parser.add_argument("--market-prior-train-positive-rate-floor", type=float, default=0.0,
        help="If train positive rate < this floor, use --market-prior-train-positive-rate-low-scale.")
    parser.add_argument("--market-prior-train-positive-rate-low-scale", type=float, default=1.0,
        help="Multiplier applied to market_prior.scale below the train rate floor.")
    parser.add_argument("--backbone-drop-last-n-extras", type=int, default=0,
        help="Drop the last N feature channels from the backbone's input tensor only. "
        "The prior head still sees the full input, so this exposes the last N history-extra "
        "channels exclusively to the prior head. Requires N to be strictly less than the "
        "full feature_dim (usually N=1 to hide the label_return_marketidx midx-extra column).")
    parser.add_argument("--dtml-train-rate-fixed-threshold-band",
        dest="dtml_train_rate_fixed_threshold_bands",
        action="append", default=[],
        help="Fixed-threshold band overriding computed threshold when train positive rate falls in "
        "[lo, hi]. Format: min:max:threshold. May be repeated.")
    parser.add_argument("--save-test-predictions", action="store_true",
        help="Save per-cell test predictions (raw_y, label, mask, prob, plus mu/sigma/nu for tNLL) "
        "to test_predictions_{dataset}_seed{seed}.npz alongside the CSV. Used for ambiguity / "
        "abstention analysis.")
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-val", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--dtml-max-stocks", type=int, default=0)
    parser.add_argument(
        "--dtml-winsorize-q", type=float, default=0.0,
        help="Per-ticker per-feature winsorization quantile (e.g. 0.005 clips below 0.5%% and above 99.5%%). "
        "Fit on training-period rows only, applied to all splits BEFORE standardize_panel_splits. "
        "Set to 0 to disable (default).",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run-data", action="store_true")
    parser.add_argument("--compare-dtml-csv", default=str(REPO_ROOT / "baseline/results/dtml_adapted/all_results.csv"))
    args = parser.parse_args()
    from threshold import parse_train_rate_fixed_threshold_bands
    args.dtml_train_rate_fixed_threshold_bands = parse_train_rate_fixed_threshold_bands(
        args.dtml_train_rate_fixed_threshold_bands
    )
    args.dtml_datasets = parse_name_list(
        args.dtml_datasets, list(DTML_DATASET_PATHS) + list(CUSTOM_PKL_DATASETS)
    )
    args.run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.d_model % args.heads != 0:
        raise ValueError("--d-model must be divisible by --heads for multi-head attention")
    if not args.attention_axes or any(axis not in {"t", "s", "f"} for axis in args.attention_axes):
        raise ValueError("--attention-axes must be a non-empty string containing only t, s, and f")
    ft_axial_requires_f = {
        "ft_axial",
        "ft_axial_cell",
        "ft_axial_ftcell",
        "ft_axial_residual",
        "ft_linear_axial_residual",
    }
    if args.feature_tokenizer in ft_axial_requires_f and "f" not in args.attention_axes:
        raise ValueError(
            "--feature-tokenizer ft_axial* / ft_linear_axial_residual requires f in --attention-axes"
        )
    if not (0.0 <= args.feature_mask_keep_frac <= 1.0):
        raise ValueError("--feature-mask-keep-frac must be in [0, 1]")
    if args.feature_mask_top_k < 0:
        raise ValueError("--feature-mask-top-k must be non-negative")
    if args.feature_mask_threshold < 0:
        raise ValueError("--feature-mask-threshold must be non-negative")
    if args.feature_mask_ridge < 0:
        raise ValueError("--feature-mask-ridge must be non-negative")
    if not (0.0 <= args.stock_mask_keep_frac <= 1.0):
        raise ValueError("--stock-mask-keep-frac must be in [0, 1]")
    if args.stock_mask_top_k < 0:
        raise ValueError("--stock-mask-top-k must be non-negative")
    if args.stock_mask_threshold < 0:
        raise ValueError("--stock-mask-threshold must be non-negative")
    if args.stock_mask_ridge < 0:
        raise ValueError("--stock-mask-ridge must be non-negative")
    if args.temporal_patch_len < 1:
        raise ValueError("--temporal-patch-len must be >= 1")
    if args.temporal_patch_stride < 1:
        raise ValueError("--temporal-patch-stride must be >= 1")
    if args.daft_router_top_k <= 0:
        raise ValueError("--daft-router-top-k must be positive")
    if args.daft_expert_clip <= 0:
        raise ValueError("--daft-expert-clip must be positive")
    if args.daft_router_hidden <= 0:
        raise ValueError("--daft-router-hidden must be positive")
    if args.pct_clip < 0:
        raise ValueError("--pct-clip must be non-negative")
    if args.contrastive_loss_weight < 0:
        raise ValueError("--contrastive-loss-weight must be non-negative")
    return args


def run_dtml(args: argparse.Namespace, rows: list[dict[str, object]], split_infos: dict[str, dict[str, object]], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    done = completed_keys(rows)
    for dataset in args.dtml_datasets:
        cached_custom_bundle = None
        for seed in args.seeds:
            print(f"[data] dtml {dataset} seed={seed}", flush=True)
            if dataset in CUSTOM_PKL_DATASETS:
                # With uncapped date splits the custom panel is seed-invariant.
                # Keep one in memory so rolling runs do not reload and engineer
                # the source pkl once for every training seed.
                if args.max_train == args.max_val == args.max_test == 0:
                    if cached_custom_bundle is None:
                        cached_custom_bundle = load_dtml_panel_from_pkl(args, dataset, seed)
                    bundle = cached_custom_bundle
                else:
                    bundle = load_dtml_panel_from_pkl(args, dataset, seed)
            else:
                bundle = load_dtml_panel(args, dataset, seed)
            split_infos[f"dtml/{dataset}"] = bundle.split_info
            write_outputs(out_dir, rows, split_infos, args)
            if args.dry_run_data:
                continue
            key = ("dtml", dataset, seed)
            if args.resume and key in done:
                print(f"[skip] dtml {dataset} seed={seed}", flush=True)
                continue
            row = base_row(args.run_id, "dtml", dataset, seed, args, bundle.split_info)
            row["batch_size"] = args.dtml_batch_size
            row["eval_batch_size"] = args.dtml_eval_batch_size
            started = time.time()
            print(f"[run] dtml {dataset} / {MODEL_NAME} seed={seed}", flush=True)
            try:
                train_metrics, val_metrics, test_metrics, meta = train_dtml_seed(bundle, args, seed, device)
                row.update(metric_columns("train", train_metrics))
                row.update(metric_columns("val", val_metrics))
                row.update(metric_columns("test", test_metrics))
                test_predictions = meta.pop("test_predictions", None)
                alt_predictions = {
                    "bestAR": meta.pop("test_predictions_bestAR", None),
                    "bestLSAR": meta.pop("test_predictions_bestLSAR", None),
                }
                row.update(meta)
                row["status"] = "OK"
                if test_predictions is not None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    import numpy as _np
                    pred_path = out_dir / f"test_predictions_{dataset}_seed{seed}.npz"
                    _np.savez_compressed(pred_path, **test_predictions)
                    row["prediction_path"] = str(pred_path)
                    print(f"[write] {pred_path}", flush=True)
                    for suffix, alt in alt_predictions.items():
                        if alt is None:
                            continue
                        alt_path = out_dir / f"test_predictions_{dataset}_seed{seed}_{suffix}.npz"
                        _np.savez_compressed(alt_path, **alt)
                        print(f"[write] {alt_path}", flush=True)
                row["elapsed_seconds"] = round(time.time() - started, 3)
                print(
                    f"[ok] dtml {dataset} / {MODEL_NAME} seed={seed} "
                    f"acc={row['test_accuracy']:.4f} mcc={row['test_mcc']:.4f}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 - benchmark should record failures.
                row["status"] = "FAIL"
                row["error"] = repr(exc)
                row["traceback"] = traceback.format_exc()
                row["elapsed_seconds"] = round(time.time() - started, 3)
                print(f"[fail] dtml {dataset} / {MODEL_NAME} seed={seed}: {exc!r}", flush=True)
                if args.fail_fast:
                    rows.append(row)
                    write_outputs(out_dir, rows, split_infos, args)
                    raise
            rows.append(row)
            if row["status"] == "OK":
                done.add(key)
            write_outputs(out_dir, rows, split_infos, args)


def main() -> int:
    args = parse_args()
    torch.set_num_threads(args.torch_threads)
    # Leave matmul / cudnn TF32 at their PyTorch defaults for numeric parity
    # with the reference training runs. Enabling TF32 would use a 10-bit
    # mantissa fp32 matmul path and produce slightly different values than
    # the numbers the README was generated against.
    if args.disable_flash_sdp and torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    device = choose_device(args.device)
    args.device = str(device)
    if args.gpu_memory_fraction is not None:
        if not 0.0 < args.gpu_memory_fraction <= 1.0:
            raise ValueError("--gpu-memory-fraction must be in (0, 1]")
        if device.type != "cuda":
            raise ValueError("--gpu-memory-fraction requires a CUDA device")
        torch.cuda.set_per_process_memory_fraction(
            args.gpu_memory_fraction,
            device=torch.cuda.current_device(),
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_rows(out_dir) if args.resume else []
    split_infos: dict[str, dict[str, object]] = {}
    split_path = out_dir / "split_metadata.json"
    if args.resume and split_path.exists():
        with split_path.open() as f:
            split_infos = json.load(f)

    started = time.time()
    print(
        f"[start] model={MODEL_NAME} experiments={args.experiments} d_model={args.d_model} "
        f"layers={args.layers} heads={args.heads} pooling={args.pooling} device={device}",
        flush=True,
    )
    if "dtml" in args.experiments:
        run_dtml(args, rows, split_infos, device)
    write_outputs(out_dir, rows, split_infos, args)
    ok = sum(row.get("status") == "OK" for row in rows)
    print(f"[done] rows={len(rows)} ok={ok} elapsed={time.time() - started:.1f}s", flush=True)
    print(f"[write] {out_dir / 'run_results.csv'}", flush=True)
    print(f"[write] {out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
