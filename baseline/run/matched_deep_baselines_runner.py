#!/usr/bin/env python3
"""Matched T=40, h=10 runner for three general time-series baselines.

Models:
  TCN          causal dilated residual temporal convolutions
  TS2Vec       hierarchical instance/temporal contrastive encoder + linear probe
  iTransformer variate tokens (each feature's full history is one token)

All supervised heads use BCE, Adam, and validation-MCC checkpoint selection.
The data, labels, dates, seeds, and saved prediction schema match the other
README-table baselines in this repository.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, matthews_corrcoef
from torch import nn
from torch.nn.utils import weight_norm


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model"))

from data import load_dtml_panel, load_dtml_panel_from_pkl  # noqa: E402


DATASETS = ("ACL18", "KDD17", "NDX100", "CSI300", "NI225", "FTSE100")
PKL_DATASETS = {"NASDAQ_TOP_175"}
MODELS = ("TCN", "TS2Vec", "iTransformer")
SOURCE_REVISIONS = {
    "TCN": "locuslab/TCN@2f8c2b817050206397458dfd1f5a25ce8a32fe65",
    "TS2Vec": "zhihanyue/ts2vec@b0088e14a99706c05451316dc6db8d3da9351163",
    "iTransformer": "thuml/iTransformer@c2426e68ca13f74aaec08045c5c724d8ad328124",
}


def data_args(runner_args) -> SimpleNamespace:
    return SimpleNamespace(
        data_root=runner_args.data_root,
        dtml_max_stocks=getattr(runner_args, "dtml_max_stocks", 0),
        include_market_index=True,
        history_extra_features="label_return",
        history_extra_placement="post_norm",
        dtml_seq_len=40,
        dtml_pred_horizon=10,
        max_train=0,
        max_val=0,
        max_test=0,
        dtml_winsorize_q=0.0,
        sup_momentum_window=20,
        data_start_date=getattr(runner_args, "data_start_date", None),
        data_end_date=getattr(runner_args, "data_end_date", None),
        val_start_date=getattr(runner_args, "val_start_date", None),
        test_start_date=getattr(runner_args, "test_start_date", None),
        marketcap_ranking_date=getattr(runner_args, "marketcap_ranking_date", None),
        exchange_filter=getattr(runner_args, "exchange_filter", None),
    )


def load_bundle(runner_args, dataset: str, seed: int):
    args_ns = data_args(runner_args)
    if dataset in PKL_DATASETS:
        return load_dtml_panel_from_pkl(args_ns, dataset, seed)
    return load_dtml_panel(args_ns, dataset, seed)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Fixed data/model/RNG seeds are retained. Benchmarking is needed here:
    # deterministic Conv1d kernels are prohibitively slow for the large
    # cell-level batches used by TCN and TS2Vec on H100.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def panel_cells(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cells = np.transpose(x, (0, 2, 1, 3))[mask]
    labels = y[mask]
    cells = np.nan_to_num(cells, nan=0.0, posinf=0.0, neginf=0.0)
    return (
        cells.astype(np.float32, copy=False),
        labels.astype(np.float32, copy=False),
    )


class Chomp1d(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.size].contiguous() if self.size else x


class TemporalBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            weight_norm(
                nn.Conv1d(
                    input_dim,
                    output_dim,
                    kernel_size,
                    padding=padding,
                    dilation=dilation,
                )
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            weight_norm(
                nn.Conv1d(
                    output_dim,
                    output_dim,
                    kernel_size,
                    padding=padding,
                    dilation=dilation,
                )
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.residual = (
            nn.Conv1d(input_dim, output_dim, 1) if input_dim != output_dim else nn.Identity()
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.net(x) + self.residual(x))


class TCNClassifier(nn.Module):
    def __init__(self, feature_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        channels = [hidden, hidden, hidden]
        layers = []
        for level, output_dim in enumerate(channels):
            input_dim = feature_dim if level == 0 else channels[level - 1]
            layers.append(
                TemporalBlock(input_dim, output_dim, 3, 2**level, dropout)
            )
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.network(x.transpose(1, 2))
        return self.head(encoded[:, :, -1]).squeeze(-1)


def transformer_layer(hidden: int, heads: int, dropout: float) -> nn.Module:
    return nn.TransformerEncoderLayer(
        d_model=hidden,
        nhead=heads,
        dim_feedforward=hidden * 4,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class ITransformerClassifier(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        seq_len: int,
        hidden: int,
        heads: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.variate_embedding = nn.Linear(seq_len, hidden)
        self.variate_identity = nn.Parameter(torch.zeros(1, feature_dim, hidden))
        nn.init.trunc_normal_(self.variate_identity, std=0.02)
        self.encoder = nn.TransformerEncoder(
            transformer_layer(hidden, heads, dropout),
            num_layers=layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.variate_embedding(x.transpose(1, 2)) + self.variate_identity
        z = self.norm(self.encoder(z)).mean(dim=1)
        return self.head(z).squeeze(-1)


class SamePadConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, kernel: int, dilation: int) -> None:
        super().__init__()
        receptive = (kernel - 1) * dilation + 1
        self.remove = 1 if receptive % 2 == 0 else 0
        self.conv = nn.Conv1d(
            in_dim,
            out_dim,
            kernel,
            padding=receptive // 2,
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return x[:, :, :-1] if self.remove else x


class TS2VecBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        dilation: int,
        final: bool,
    ) -> None:
        super().__init__()
        self.conv1 = SamePadConv(input_dim, output_dim, 3, dilation)
        self.conv2 = SamePadConv(output_dim, output_dim, 3, dilation)
        self.projector = (
            nn.Conv1d(input_dim, output_dim, 1)
            if input_dim != output_dim or final
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.projector(x)
        x = self.conv1(F.gelu(x))
        x = self.conv2(F.gelu(x))
        return x + residual


class TS2VecEncoder(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden: int = 64,
        output_dim: int = 128,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(feature_dim, hidden)
        dims = [hidden] * depth + [output_dim]
        self.blocks = nn.Sequential(
            *[
                TS2VecBlock(
                    hidden if index == 0 else dims[index - 1],
                    dim,
                    2**index,
                    index == len(dims) - 1,
                )
                for index, dim in enumerate(dims)
            ]
        )
        self.dropout = nn.Dropout(0.1)

    def forward(
        self,
        x: torch.Tensor,
        apply_binomial_mask: bool = False,
    ) -> torch.Tensor:
        x = self.input_projection(x)
        if apply_binomial_mask:
            keep = torch.rand(x.shape[:2], device=x.device) < 0.5
            x = x.masked_fill(~keep.unsqueeze(-1), 0.0)
        x = self.blocks(x.transpose(1, 2)).transpose(1, 2)
        return self.dropout(x)


def instance_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    batch = z1.size(0)
    if batch == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=0).transpose(0, 1)
    similarity = z @ z.transpose(1, 2)
    logits = torch.tril(similarity, diagonal=-1)[:, :, :-1]
    logits = logits + torch.triu(similarity, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    index = torch.arange(batch, device=z1.device)
    return (
        logits[:, index, batch + index - 1].mean()
        + logits[:, batch + index, index].mean()
    ) / 2


def temporal_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    time_steps = z1.size(1)
    if time_steps == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=1)
    similarity = z @ z.transpose(1, 2)
    logits = torch.tril(similarity, diagonal=-1)[:, :, :-1]
    logits = logits + torch.triu(similarity, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    index = torch.arange(time_steps, device=z1.device)
    return (
        logits[:, index, time_steps + index - 1].mean()
        + logits[:, time_steps + index, index].mean()
    ) / 2


def hierarchical_contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    loss = z1.new_tensor(0.0)
    depth = 0
    while z1.size(1) > 1:
        loss = loss + alpha * instance_contrastive_loss(z1, z2)
        loss = loss + (1 - alpha) * temporal_contrastive_loss(z1, z2)
        depth += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), 2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), 2).transpose(1, 2)
    loss = loss + alpha * instance_contrastive_loss(z1, z2)
    return loss / (depth + 1)


def take_per_row(
    x: torch.Tensor,
    offsets: torch.Tensor,
    length: int,
) -> torch.Tensor:
    columns = offsets[:, None] + torch.arange(length, device=x.device)[None, :]
    rows = torch.arange(x.size(0), device=x.device)[:, None]
    return x[rows, columns]


def ts2vec_pretrain(
    x: torch.Tensor,
    seed: int,
    device: torch.device,
    iterations: int,
    batch_size: int,
    learning_rate: float,
) -> nn.Module:
    encoder = TS2VecEncoder(x.size(-1)).to(device)
    averaged = torch.optim.swa_utils.AveragedModel(encoder)
    averaged.update_parameters(encoder)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + 1701)
    sample_count, time_steps = x.shape[:2]

    encoder.train()
    for _ in range(iterations):
        index = torch.randint(
            0,
            sample_count,
            (min(batch_size, sample_count),),
            generator=generator,
        )
        batch = x[index].to(device)
        crop_len = int(
            torch.randint(2, time_steps + 1, (1,), generator=generator).item()
        )
        crop_left = int(
            torch.randint(0, time_steps - crop_len + 1, (1,), generator=generator).item()
        )
        crop_right = crop_left + crop_len
        crop_extended_left = int(
            torch.randint(0, crop_left + 1, (1,), generator=generator).item()
        )
        crop_extended_right = int(
            torch.randint(crop_right, time_steps + 1, (1,), generator=generator).item()
        )
        offsets = torch.randint(
            -crop_extended_left,
            time_steps - crop_extended_right + 1,
            (len(batch),),
            generator=generator,
        ).to(device)
        first = take_per_row(
            batch,
            offsets + crop_extended_left,
            crop_right - crop_extended_left,
        )
        second = take_per_row(
            batch,
            offsets + crop_left,
            crop_extended_right - crop_left,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z1 = encoder(first, apply_binomial_mask=True)[:, -crop_len:]
            z2 = encoder(second, apply_binomial_mask=True)[:, :crop_len]
            loss = hierarchical_contrastive_loss(z1, z2)
        loss.backward()
        optimizer.step()
        averaged.update_parameters(encoder)
    return averaged


@torch.no_grad()
def ts2vec_encode(
    encoder: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    encoder.eval()
    values = []
    for start in range(0, len(x), batch_size):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z = encoder(x[start : start + batch_size].to(device), apply_binomial_mask=False)
        values.append(z.amax(dim=1).float().cpu())
    return torch.cat(values)


def build_model(
    name: str,
    feature_dim: int,
    seq_len: int,
    hidden: int,
    heads: int,
    layers: int,
    dropout: float,
) -> nn.Module:
    if name == "TCN":
        return TCNClassifier(feature_dim, hidden, dropout)
    if name == "iTransformer":
        return ITransformerClassifier(
            feature_dim, seq_len, hidden, heads, layers, dropout
        )
    raise ValueError(f"unknown supervised model: {name}")


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    x: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    chunks = []
    for start in range(0, len(x), batch_size):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x[start : start + batch_size]).squeeze(-1)
        chunks.append(logits.float().cpu())
    return torch.cat(chunks) if chunks else torch.empty(0)


def score_labels(labels: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    predicted = (probability >= 0.5).astype(np.int64)
    target = labels.astype(np.int64)
    accuracy = float(accuracy_score(target, predicted))
    mcc = float(matthews_corrcoef(target, predicted)) if len(np.unique(target)) > 1 else 0.0
    return accuracy, mcc


def train_supervised(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val_np: np.ndarray,
    x_test: torch.Tensor,
    y_test_np: np.ndarray,
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float]]:
    model = model.to(device)
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_val = x_val.to(device)
    x_test = x_test.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + 313)
    best_state = None
    best_val_mcc = -2.0
    best_epoch = 0
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x_train[index]).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, y_train[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        val_probability = torch.sigmoid(
            predict_logits(model, x_val, batch_size)
        ).numpy()
        _, val_mcc = score_labels(y_val_np, val_probability)
        if val_mcc > best_val_mcc + 1e-12:
            best_val_mcc = val_mcc
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    test_probability = torch.sigmoid(
        predict_logits(model, x_test, batch_size)
    ).numpy()
    accuracy, mcc = score_labels(y_test_np, test_probability)
    return test_probability.astype(np.float32), {
        "accuracy1": accuracy,
        "mcc1": mcc,
        "val_mcc": best_val_mcc,
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


def train_one(
    model_name: str,
    bundle,
    seed: int,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    hidden: int,
    heads: int,
    layers: int,
    dropout: float,
    ts2vec_iterations: int,
    ts2vec_batch_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    seed_everything(seed)
    x_train_np, y_train_np = panel_cells(
        bundle.x_train, bundle.y_train, bundle.mask_train
    )
    x_val_np, y_val_np = panel_cells(bundle.x_val, bundle.y_val, bundle.mask_val)
    x_test_np, y_test_np = panel_cells(
        bundle.x_test, bundle.y_test, bundle.mask_test
    )
    x_train = torch.from_numpy(x_train_np)
    y_train = torch.from_numpy(y_train_np)
    x_val = torch.from_numpy(x_val_np)
    x_test = torch.from_numpy(x_test_np)
    pretrain_parameters = 0

    if model_name == "TS2Vec":
        encoder = ts2vec_pretrain(
            x_train,
            seed,
            device,
            ts2vec_iterations,
            ts2vec_batch_size,
            learning_rate,
        )
        pretrain_parameters = sum(parameter.numel() for parameter in encoder.parameters())
        x_train = ts2vec_encode(encoder, x_train, device, batch_size)
        x_val = ts2vec_encode(encoder, x_val, device, batch_size)
        x_test = ts2vec_encode(encoder, x_test, device, batch_size)
        model = nn.Linear(x_train.size(-1), 1)
    else:
        model = build_model(
            model_name,
            bundle.feature_dim,
            bundle.seq_len,
            hidden,
            heads,
            layers,
            dropout,
        )

    probability, metrics = train_supervised(
        model,
        x_train,
        y_train,
        x_val,
        y_val_np,
        x_test,
        y_test_np,
        seed,
        epochs,
        patience,
        batch_size,
        learning_rate,
        device,
    )
    metrics["parameters"] += pretrain_parameters
    panel_probability = np.full(bundle.mask_test.shape, np.nan, dtype=np.float32)
    panel_probability[bundle.mask_test] = probability
    return panel_probability, metrics


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "model", "dataset", "seed", "status", "accuracy1", "mcc1", "val_mcc",
        "best_epoch", "epochs_ran", "parameters", "elapsed_seconds", "seq_len",
        "pred_horizon", "input_contract", "loss", "selection_rule",
        "learning_rate", "cell_batch_size", "hidden", "heads", "layers",
        "dropout", "ts2vec_iterations", "source_revision", "prediction_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data-root", default="/data/cl_stock")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(21, 31)))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ts2vec-iterations", type=int, default=200)
    parser.add_argument("--ts2vec-batch-size", type=int, default=64)
    parser.add_argument("--gpu-memory-gib", type=float, default=40.0)
    parser.add_argument("--resume", action="store_true")
    # Fold-based rolling-window args (used by pkl datasets like NASDAQ_TOP_175).
    parser.add_argument("--data-start-date", default=None)
    parser.add_argument("--data-end-date", default=None)
    parser.add_argument("--val-start-date", default=None)
    parser.add_argument("--test-start-date", default=None)
    parser.add_argument("--marketcap-ranking-date", default=None)
    parser.add_argument("--exchange-filter", type=int, nargs="+", default=None)
    parser.add_argument("--dtml-max-stocks", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda:0")
    total_memory = torch.cuda.get_device_properties(0).total_memory
    fraction = args.gpu_memory_gib * (1024**3) / total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, fraction), device=0)
    torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "run_results.csv"
    rows: list[dict[str, object]] = []
    if args.resume and csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    completed = {
        (str(row["dataset"]), int(row["seed"]))
        for row in rows
        if row.get("status") == "ok"
        and Path(str(row.get("prediction_path", ""))).exists()
    }

    for dataset in args.datasets:
        print(f"LOADING model={args.model} dataset={dataset}", flush=True)
        bundle = load_bundle(args, dataset, args.seeds[0])
        print(
            f"DATASET model={args.model} dataset={dataset} "
            f"dates={len(bundle.x_train)}/{len(bundle.x_val)}/{len(bundle.x_test)} "
            f"stocks={bundle.n_stocks} features={bundle.feature_dim}",
            flush=True,
        )
        for seed in args.seeds:
            if (dataset, seed) in completed:
                print(f"SKIP model={args.model} dataset={dataset} seed={seed}", flush=True)
                continue
            started = time.time()
            print(f"START model={args.model} dataset={dataset} seed={seed}", flush=True)
            probability, metrics = train_one(
                args.model,
                bundle,
                seed,
                device,
                args.epochs,
                args.patience,
                args.batch_size,
                args.learning_rate,
                args.hidden,
                args.heads,
                args.layers,
                args.dropout,
                args.ts2vec_iterations,
                args.ts2vec_batch_size,
            )
            prediction_path = out_dir / f"test_predictions_{dataset}_seed{seed}.npz"
            np.savez_compressed(
                prediction_path,
                test_prob=probability,
                test_label=bundle.y_test.astype(np.float32),
                test_mask=bundle.mask_test.astype(bool),
                test_raw_y=bundle.raw_y_test.astype(np.float32),
                test_date_indices=bundle.date_test.astype(np.int64),
            )
            row: dict[str, object] = {
                "model": args.model,
                "dataset": dataset,
                "seed": seed,
                "status": "ok",
                **metrics,
                "elapsed_seconds": time.time() - started,
                "seq_len": bundle.seq_len,
                "pred_horizon": 10,
                "input_contract": "market-index + label_return history (post_norm)",
                "loss": (
                    "hierarchical_contrastive_then_frozen_linear_BCE"
                    if args.model == "TS2Vec"
                    else "BCE"
                ),
                "selection_rule": "validation MCC at threshold 0.5",
                "learning_rate": args.learning_rate,
                "cell_batch_size": args.batch_size,
                "hidden": args.hidden,
                "heads": args.heads,
                "layers": args.layers,
                "dropout": args.dropout,
                "ts2vec_iterations": (
                    args.ts2vec_iterations if args.model == "TS2Vec" else 0
                ),
                "source_revision": SOURCE_REVISIONS[args.model],
                "prediction_path": str(prediction_path),
            }
            rows.append(row)
            write_rows(csv_path, rows)
            print(
                f"DONE model={args.model} dataset={dataset} seed={seed} "
                f"accuracy={metrics['accuracy1']:.6f} mcc={metrics['mcc1']:.6f} "
                f"best_epoch={metrics['best_epoch']} seconds={row['elapsed_seconds']:.1f}",
                flush=True,
            )
            del probability
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
