"""Output writers: CSV / JSONL / summary md / baseline comparisons."""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from constants import MODEL_NAME, REPO_ROOT

def metric_columns(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def clean_value(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    return value


def clean_row(row: dict[str, object]) -> dict[str, object]:
    return {key: clean_value(value) for key, value in row.items()}


def collect_fieldnames(rows: list[dict[str, object]]) -> list[str]:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = collect_fieldnames(rows)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([clean_row(row) for row in rows])


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(clean_row(row), sort_keys=True) + "\n")


def load_existing_rows(out_dir: Path) -> list[dict[str, object]]:
    path = out_dir / "run_results.csv"
    if not path.exists() or path.stat().st_size == 0:
        return []
    return pd.read_csv(path).to_dict(orient="records")


def completed_keys(rows: list[dict[str, object]]) -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = set()
    for row in rows:
        if row.get("status") != "OK":
            continue
        try:
            seed = int(row["seed"])
        except (KeyError, TypeError, ValueError):
            continue
        keys.add((str(row.get("experiment")), str(row.get("dataset")), seed))
    return keys


def base_row(
    run_id: str,
    experiment: str,
    dataset: str,
    seed: int,
    args: argparse.Namespace,
    split_info: dict[str, object],
) -> dict[str, object]:
    row: dict[str, object] = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment": experiment,
        "dataset": dataset,
        "model": MODEL_NAME,
        "seed": seed,
        "status": "PENDING",
        "epochs_requested": args.epochs,
        "d_model": args.d_model,
        "layers": args.layers,
        "heads": args.heads,
        "ff_mult": args.ff_mult,
        "dropout": args.dropout,
        "pooling": args.pooling,
        "attention_order": args.attention_order,
        "feature_tokenizer": args.feature_tokenizer,
        "feature_reduction": args.feature_reduction,
        "attention_axes": args.attention_axes,
        "temporal_features": args.temporal_features,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "cost_bps": args.cost_bps,
        "top_frac": args.top_frac,
        "device": args.device,
    }
    row.update(split_info)
    return row


def numeric_or_nan(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def aggregate_current_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    ok_rows = [row for row in rows if row.get("status") == "OK"]
    if not ok_rows:
        return []
    df = pd.DataFrame(ok_rows)
    metric_cols = [
        col
        for col in df.columns
        if col.startswith(("train_", "val_", "test_"))
        or col
        in {
            "epochs_ran",
            "parameters",
            "elapsed_seconds",
            "best_val_loss",
            "best_val_mse",
            "best_val_mcc",
        }
    ]
    metric_cols = [col for col in metric_cols if col not in {"train_start", "val_start", "test_start"}]
    out_rows: list[dict[str, object]] = []
    for keys, group in df.groupby(["experiment", "dataset", "model"], dropna=False):
        out = dict(zip(["experiment", "dataset", "model"], keys))
        out["seeds_completed"] = int(group["seed"].nunique())
        out["seeds"] = " ".join(str(int(seed)) for seed in sorted(group["seed"].unique()))
        for col in metric_cols:
            vals = pd.to_numeric(group[col], errors="coerce")
            if vals.notna().any():
                out[f"{col}_mean"] = float(vals.mean())
                out[f"{col}_std"] = float(vals.std(ddof=1)) if vals.notna().sum() > 1 else 0.0
        out_rows.append(out)
    return out_rows


def comparison_frame(existing_path: Path, current: pd.DataFrame, experiment: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if existing_path.exists() and existing_path.stat().st_size > 0:
        existing = pd.read_csv(existing_path)
        existing = existing[existing.get("status", "OK") == "OK"].copy()
        if not existing.empty:
            existing["source"] = existing_path.parent.name
            frames.append(existing)
    if not current.empty:
        cur = current[current["experiment"] == experiment].copy()
        if not cur.empty:
            cur["source"] = "current_run"
            frames.append(cur)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def aggregate_for_ranking(frame: pd.DataFrame, metric_cols: list[str]) -> pd.DataFrame:
    meta_cols = [
        "seq_len",
        "pred_len",
        "input_dim",
        "stocks",
        "feature_columns",
        "train_count",
        "val_count",
        "test_count",
        "train_capped",
        "val_capped",
        "test_capped",
    ]
    meta_cols = [col for col in meta_cols if col in frame.columns]
    metric_cols = [col for col in metric_cols if col in frame.columns]
    cols = ["source", "dataset", "model"] + meta_cols + metric_cols
    work = frame[cols].copy()
    for col in metric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    key_cols = ["source", "dataset", "model"]
    grouped_metrics = work.groupby(key_cols, dropna=False)[metric_cols].mean(numeric_only=True).reset_index()
    if not meta_cols:
        return grouped_metrics
    grouped_meta = work.groupby(key_cols, dropna=False)[meta_cols].first().reset_index()
    return grouped_meta.merge(grouped_metrics, on=key_cols, how="left")


def write_comparisons(out_dir: Path, rows: list[dict[str, object]], args: argparse.Namespace) -> None:
    ok_current = pd.DataFrame([clean_row(row) for row in rows if row.get("status") == "OK"])
    if ok_current.empty:
        return

    dtml_cmp = comparison_frame(Path(args.compare_dtml_csv), ok_current, "dtml")
    if not dtml_cmp.empty:
        dtml_rank = aggregate_for_ranking(dtml_cmp, ["test_accuracy", "test_mcc", "val_mcc", "parameters"])
        if "test_mcc" in dtml_rank.columns:
            dtml_rank["rank_by_mcc"] = dtml_rank.groupby("dataset")["test_mcc"].rank(ascending=False, method="min")
        if "test_accuracy" in dtml_rank.columns:
            dtml_rank["rank_by_accuracy"] = dtml_rank.groupby("dataset")["test_accuracy"].rank(
                ascending=False, method="min"
            )
        dtml_rank = dtml_rank.sort_values(["dataset", "rank_by_mcc", "rank_by_accuracy", "model"])
        dtml_rank.to_csv(out_dir / "comparison_dtml_adapted.csv", index=False)


def write_summary(out_dir: Path, rows: list[dict[str, object]], split_infos: dict[str, dict[str, object]]) -> None:
    ok_rows = [row for row in rows if row.get("status") == "OK"]
    fail_rows = [row for row in rows if row.get("status") != "OK"]
    aggregate = aggregate_current_rows(rows)
    lines = [
        "# RTSC-Former",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Architecture: stock-time cell tokenization, learnable stock/time embeddings, alternating temporal and cross-stock attention blocks, configurable time pooling, and per-stock heads.",
        "",
        "",
        "Comparison note: comparison CSVs join these rows with existing adapted-result CSVs when present. Check the dimension and cap columns before treating ranks as strict apples-to-apples comparisons.",
        "",
        f"Raw rows: {len(rows)}",
        f"Completed rows: {len(ok_rows)}",
        f"Failed rows: {len(fail_rows)}",
        "",
        "## Splits",
        "",
        "| Experiment | Dataset | Train | Val | Test | Dim | Mode |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for key, info in sorted(split_infos.items()):
        dim = info.get("stocks", info.get("input_dim", ""))
        lines.append(
            "| {experiment} | {dataset} | {train_count} | {val_count} | {test_count} | {dim} | {split_mode} |".format(
                experiment=info.get("experiment"),
                dataset=info.get("dataset"),
                train_count=info.get("train_count"),
                val_count=info.get("val_count"),
                test_count=info.get("test_count"),
                dim=dim,
                split_mode=info.get("split_mode"),
            )
        )

    if aggregate:
        lines.extend(
            [
                "",
                "## Current Results",
                "",
                "| Experiment | Dataset | Seeds | Accuracy | MCC | MSE | MAE | RMSE | Params |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in aggregate:
            lines.append(
                "| {experiment} | {dataset} | {seeds} | {acc:.6f} | {mcc:.6f} | {mse:.6f} | {mae:.6f} | {rmse:.6f} | {params:.0f} |".format(
                    experiment=row.get("experiment"),
                    dataset=row.get("dataset"),
                    seeds=row.get("seeds_completed"),
                    acc=numeric_or_nan(row.get("test_accuracy_mean")),
                    mcc=numeric_or_nan(row.get("test_mcc_mean")),
                    mse=numeric_or_nan(row.get("test_mse_mean")),
                    mae=numeric_or_nan(row.get("test_mae_mean")),
                    rmse=numeric_or_nan(row.get("test_rmse_mean")),
                    params=numeric_or_nan(row.get("parameters_mean")),
                )
            )

    if fail_rows:
        lines.extend(["", "## Failures", "", "| Experiment | Dataset | Seed | Error |", "|---|---|---:|---|"])
        for row in fail_rows:
            err = str(row.get("error", "")).replace("|", "\\|").splitlines()[0]
            lines.append(f"| {row.get('experiment')} | {row.get('dataset')} | {row.get('seed')} | {err} |")

    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `run_results.csv`: raw per-run rows.",
            "- `aggregate_results.csv`: mean/std over seeds.",
            "- `comparison_dtml_adapted.csv`: ranking against `baseline/results/dtml_adapted/all_results.csv` when present.",
            "- `comparison_forecast_adapted.csv`: ranking against `baseline/results/forecast_adapted/all_results.csv` when present.",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


def write_outputs(out_dir: Path, rows: list[dict[str, object]], split_infos: dict[str, dict[str, object]], args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "run_results.csv", rows)
    write_jsonl(out_dir / "run_results.jsonl", rows)
    write_csv(out_dir / "aggregate_results.csv", aggregate_current_rows(rows))
    write_csv(out_dir / "errors.csv", [row for row in rows if row.get("status") != "OK"])
    with (out_dir / "split_metadata.json").open("w") as f:
        json.dump({key: clean_row(value) for key, value in split_infos.items()}, f, indent=2, sort_keys=True)
    write_comparisons(out_dir, rows, args)
    write_summary(out_dir, rows, split_infos)


