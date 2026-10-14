"""Threshold selection helpers.

Focused on the modes used by the default configuration:
- 'fixed'                                  (use args.dtml_threshold as-is)
- 'train_self_positive_rate_clipped'       (target = train positive rate + offset,
                                            find threshold on train probs, clip)
- 'train_positive_rate_clipped'            (train label rate, threshold on val probs)
- 'val_positive_rate_clipped'
- 'trainval_positive_rate_clipped'

Plus fixed-band overrides via `--dtml-train-rate-fixed-threshold-band`.
Other modes (val_accuracy, val_mcc, grid, daily) are not implemented here — this
is intentional to keep the port small; add them if needed.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def parse_train_rate_fixed_threshold_bands(values: Iterable[str]) -> list[tuple[float, float, float]]:
    bands: list[tuple[float, float, float]] = []
    for value in values:
        pieces = [piece.strip() for piece in value.split(":")]
        if len(pieces) != 3:
            raise ValueError(
                "--dtml-train-rate-fixed-threshold-band entries must be formatted as min:max:threshold"
            )
        lo, hi, threshold = (float(piece) for piece in pieces)
        if not (0.0 <= lo <= hi <= 1.0):
            raise ValueError(
                "--dtml-train-rate-fixed-threshold-band min/max values must satisfy 0 <= min <= max <= 1"
            )
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(
                "--dtml-train-rate-fixed-threshold-band threshold values must be in [0, 1]"
            )
        bands.append((lo, hi, threshold))
    return bands


def fixed_threshold_for_train_rate(
    bands: list[tuple[float, float, float]],
    train_positive_rate: float,
) -> tuple[float | None, tuple[float, float] | None]:
    for lo, hi, threshold in bands:
        if lo <= train_positive_rate <= hi:
            return float(threshold), (float(lo), float(hi))
    return None, None


def positive_rate_threshold(y_prob: np.ndarray, target_rate: float) -> tuple[float, float]:
    """Threshold whose >=threshold positive rate matches target_rate."""
    if len(y_prob) == 0 or not np.isfinite(target_rate):
        return 0.5, float("nan")
    finite = np.isfinite(y_prob)
    if not finite.any():
        return 0.5, float("nan")
    y_prob = y_prob[finite].astype(np.float64, copy=False)
    target_rate = float(np.clip(target_rate, 0.0, 1.0))
    unique_probs = np.unique(y_prob)
    if len(unique_probs) == 1:
        candidates = np.array([0.0, 0.5, unique_probs[0], 1.0], dtype=np.float64)
    else:
        mids = (unique_probs[:-1] + unique_probs[1:]) / 2.0
        candidates = np.concatenate(([0.0], mids, [1.0]))

    best_threshold = 0.5
    best_rate = float("nan")
    best_error = float("inf")
    best_distance = float("inf")
    for candidate in candidates:
        rate = float((y_prob >= candidate).mean())
        error = abs(rate - target_rate)
        distance = abs(float(candidate) - 0.5)
        if error < best_error or (math.isclose(error, best_error) and distance < best_distance):
            best_threshold = float(candidate)
            best_rate = rate
            best_error = error
            best_distance = distance
    return best_threshold, best_rate


def adjusted_positive_rate_target(target_rate: float, offset: float) -> float:
    if not np.isfinite(target_rate):
        return float("nan")
    return float(np.clip(target_rate + offset, 0.0, 1.0))


def compute_selected_threshold(
    args,
    train_positive_rate: float,
    train_prob_flat: np.ndarray | None,
    train_label_flat: np.ndarray | None,
    val_prob_flat: np.ndarray | None,
    val_label_flat: np.ndarray | None,
) -> tuple[float, str, float]:
    """Return (threshold, metric_name, threshold_score) for the given mode.

    `train_prob_flat` is required for 'train_self_positive_rate*' mode
    (post-train forward probs), otherwise falls back to val probs.
    Fixed-band overrides always take precedence when they match.
    """
    mode = getattr(args, "dtml_threshold_mode", "fixed")
    offset_effective = _effective_positive_rate_target_offset(args, train_positive_rate)
    threshold = float(args.dtml_threshold)
    metric = "fixed"
    score = float("nan")

    if mode in {"train_positive_rate", "train_positive_rate_clipped"}:
        if val_prob_flat is None or len(val_prob_flat) == 0:
            threshold, score = float(args.dtml_threshold), float("nan")
        else:
            target_rate = adjusted_positive_rate_target(train_positive_rate, offset_effective)
            threshold, score = positive_rate_threshold(val_prob_flat, target_rate)
        metric = "train_positive_rate"
    elif mode in {"val_positive_rate", "val_positive_rate_clipped"}:
        if val_prob_flat is None or val_label_flat is None:
            threshold, score = float(args.dtml_threshold), float("nan")
        else:
            val_rate = float(val_label_flat.mean()) if len(val_label_flat) else float("nan")
            target_rate = adjusted_positive_rate_target(val_rate, offset_effective)
            threshold, score = positive_rate_threshold(val_prob_flat, target_rate)
        metric = "val_positive_rate"
    elif mode in {"trainval_positive_rate", "trainval_positive_rate_clipped"}:
        if val_prob_flat is None or val_label_flat is None or train_label_flat is None:
            threshold, score = float(args.dtml_threshold), float("nan")
        else:
            all_labels = np.concatenate([train_label_flat, val_label_flat])
            trainval_rate = float(all_labels.mean()) if len(all_labels) else float("nan")
            target_rate = adjusted_positive_rate_target(trainval_rate, offset_effective)
            threshold, score = positive_rate_threshold(val_prob_flat, target_rate)
        metric = "trainval_positive_rate"
    elif mode in {"train_self_positive_rate", "train_self_positive_rate_clipped"}:
        if train_prob_flat is None:
            threshold, score = float(args.dtml_threshold), float("nan")
        else:
            target_rate = adjusted_positive_rate_target(train_positive_rate, offset_effective)
            threshold, score = positive_rate_threshold(train_prob_flat, target_rate)
        metric = "train_self_positive_rate"
    elif mode != "fixed":
        raise ValueError(f"Unknown dtml threshold mode: {mode}")

    # Fixed band overrides everything if train_positive_rate falls in one.
    bands = getattr(args, "dtml_train_rate_fixed_threshold_bands", []) or []
    band_threshold, band_range = fixed_threshold_for_train_rate(bands, train_positive_rate)
    if band_threshold is not None:
        threshold = band_threshold
        assert band_range is not None
        metric = f"train_rate_fixed_threshold_{band_range[0]:g}_{band_range[1]:g}"
        score = float(train_positive_rate)

    if mode.endswith("_clipped"):
        threshold = float(np.clip(threshold, args.dtml_threshold_min, args.dtml_threshold_max))
        metric = f"{metric}_clipped"

    return threshold, metric, score


def _effective_positive_rate_target_offset(args, train_positive_rate: float) -> float:
    """Low-train-rate offset dispatch."""
    floor = float(getattr(args, "dtml_positive_rate_target_low_train_rate_floor", 0.0))
    if floor > 0.0 and np.isfinite(train_positive_rate) and train_positive_rate < floor:
        return float(getattr(args, "dtml_positive_rate_target_low_train_rate_offset", 0.0))
    return float(getattr(args, "dtml_positive_rate_target_offset", 0.0))
