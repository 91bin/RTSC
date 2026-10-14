#!/usr/bin/env python3
"""Paper-faithful StockMixer for the repository's six T=40, h=10 panels
and the NASDAQ_TOP_175 rolling folds.

Follows the ICAIF 2024 paper (Fan et al.) more closely than the public
GitHub port:

  1) MULTI-SCALE TIME MIXING (paper Eq 5-7): three scales k∈{1,2,4}
     matching the paper's "if T=16 we set k∈{1,2,4}" recipe. Concat length
     for T=40 becomes 40+20+10 = 70.

  2) NO RAW INPUTS IN THE TIME CONCAT (paper Eq 7 = FC(concat(h^(k)))).

  3) HARDSWISH IN THE INDICATOR MIXER (paper Fig 3) for parity with the
     HardSwish stock-mixing branch.

Loss, optimizer, market hyperparameter (m), α ranking weight, T=40 window
and h=10 forward horizon match the paper. Predictions are written in the
same npz schema `compute_ic.py` and `stagger_portfolio.py` expect.
"""
from __future__ import annotations

import argparse
import csv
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


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model"))

from data import load_dtml_panel, load_dtml_panel_from_pkl  # noqa: E402


DATASETS = ("ACL18", "KDD17", "NDX100", "CSI300", "NI225", "FTSE100")
PKL_DATASETS = {"NASDAQ_TOP_175"}


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class MixerBlock(nn.Module):
    """Two-layer MLP used inside indicator mixing.

    Fix 3: activation = HardSwish (paper Fig 3), not GELU.
    """

    def __init__(self, mlp_dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = dropout
        self.dense_1 = nn.Linear(mlp_dim, hidden_dim)
        self.dense_2 = nn.Linear(hidden_dim, mlp_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.hardswish(self.dense_1(x))
        if self.dropout:
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.dense_2(x)
        if self.dropout:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class TriU(nn.Module):
    """Causal (upper-triangular masked) time mixing (paper Eq 4).

    Equivalent to `U2·σ(U1·LN(x))` with U1, U2 constrained upper-triangular.
    Implemented as a ModuleList of Linear(i+1, 1) — position t only sees
    positions [0..t].
    """

    def __init__(self, time_step: int) -> None:
        super().__init__()
        self.time_step = time_step
        self.tri_u = nn.ModuleList([nn.Linear(i + 1, 1) for i in range(time_step)])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [layer(inputs[:, :, : i + 1]) for i, layer in enumerate(self.tri_u)],
            dim=-1,
        )


class Mixer2dTriU(nn.Module):
    """Per-scale mixing block (paper §Indicator + §Time Mixing).

    Order per paper: indicator mixing (on F) → time mixing (causal on T).
    Both wrapped with LayerNorm + residual.
    """

    def __init__(self, time_steps: int, channels: int) -> None:
        super().__init__()
        # Indicator (channel) mixing block — first per paper Eq 3
        self.ln_channel = nn.LayerNorm([time_steps, channels])
        self.channel_mixer = MixerBlock(channels, channels)
        # Time mixing block — second per paper Eq 4
        self.ln_time = nn.LayerNorm([time_steps, channels])
        self.time_mixer = TriU(time_steps)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (B, T, F)
        x = inputs + self.channel_mixer(self.ln_channel(inputs))  # indicator mix + residual
        y = self.ln_time(x).permute(0, 2, 1)                       # (B, F, T)
        y = self.time_mixer(y).permute(0, 2, 1)                    # (B, T, F)
        return x + y                                               # time mix + residual


class MultTimeScaleMixer(nn.Module):
    """Multi-scale time mixing per paper Eq 5-7.

    Fix 1: 3 scales k ∈ (1, 2, 4) instead of the official port's (1, T/2).
    Fix 2: concat only the mixed embeddings h^(k), NOT the raw inputs.
    """

    def __init__(self, time_steps: int, channels: int, scales: tuple[int, ...]) -> None:
        super().__init__()
        for k in scales:
            if time_steps % k:
                raise ValueError(
                    f"time_steps={time_steps} must be divisible by every scale k; "
                    f"failed on k={k}, scales={scales}"
                )
        self.scales = tuple(scales)
        self.pools = nn.ModuleList([
            nn.Identity() if k == 1 else nn.AvgPool1d(kernel_size=k, stride=k)
            for k in scales
        ])
        self.mixers = nn.ModuleList([
            Mixer2dTriU(time_steps // k, channels) for k in scales
        ])
        # Concat length across scales — used by StockMixer's downstream FCs.
        self.total_steps = sum(time_steps // k for k in scales)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (B, T, F)
        outs = []
        for pool, mixer, k in zip(self.pools, self.mixers, self.scales):
            if isinstance(pool, nn.Identity):
                x = inputs
            else:
                # AvgPool1d expects (B, C, L) — permute (B, T, F) → (B, F, T)
                x = pool(inputs.permute(0, 2, 1)).permute(0, 2, 1)   # (B, T/k, F)
            outs.append(mixer(x))                                    # (B, T/k, F)
        return torch.cat(outs, dim=1)                                # (B, sum(T/k), F)


class NoGraphMixer(nn.Module):
    """Stock mixing = MLP-hypergraph M2·σ(M1·LN(H)) (paper Eq 8).

    The residual `H + ...` in Eq 8 is realized in the outer `StockMixer.forward`
    by summing separate FC heads on H and on Ĥ_extra — mathematically
    equivalent to FC(concat(H, Ĥ)).
    """

    def __init__(self, stocks: int, hidden_dim: int = 20) -> None:
        super().__init__()
        self.dense_1 = nn.Linear(stocks, hidden_dim)
        self.dense_2 = nn.Linear(hidden_dim, stocks)
        self.layer_norm_stock = nn.LayerNorm(stocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (dates, stocks, d).  Mix along the stocks dim.
        x = inputs.permute(0, 2, 1)                # (dates, d, stocks)
        x = self.layer_norm_stock(x)
        x = F.hardswish(self.dense_1(x))
        return self.dense_2(x).permute(0, 2, 1)    # (dates, stocks, d)


class StockMixer(nn.Module):
    def __init__(
        self,
        stocks: int,
        time_steps: int,
        channels: int,
        market: int = 20,
        scales: tuple[int, ...] = (1, 2, 4),
    ) -> None:
        super().__init__()
        self.channels = channels
        self.scales = tuple(scales)
        self.time_scale_mixer = MultTimeScaleMixer(time_steps, channels, scales)
        mixed_steps = self.time_scale_mixer.total_steps
        self.channel_fc = nn.Linear(channels, 1)
        self.time_fc = nn.Linear(mixed_steps, 1)
        self.stock_mixer = NoGraphMixer(stocks, market)
        self.time_fc_stock = nn.Linear(mixed_steps, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (dates, stocks, T, F)
        batch, stocks, time_steps, channels = inputs.shape
        flat = inputs.reshape(batch * stocks, time_steps, channels)
        mixed = self.time_scale_mixer(flat)                              # (B*S, sum_T/k, F)
        mixed = self.channel_fc(mixed).squeeze(-1).reshape(batch, stocks, -1)
        stock_mixed = self.stock_mixer(mixed)
        temporal = self.time_fc(mixed).squeeze(-1)                        # (dates, stocks)
        cross_sectional = self.time_fc_stock(stock_mixed).squeeze(-1)
        return temporal + cross_sectional


# ---------------------------------------------------------------------------
# Loss (unchanged from official runner — matches paper Eq 9 with index-swap
# trick for the negation)
# ---------------------------------------------------------------------------
def official_return_loss(
    prediction: torch.Tensor,
    ground_truth: torch.Tensor,
    mask: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = mask.to(dtype=prediction.dtype)
    reg_loss = F.mse_loss(prediction * valid, ground_truth * valid)
    pred_pair = prediction.unsqueeze(2) - prediction.unsqueeze(1)
    gt_pair = ground_truth.unsqueeze(1) - ground_truth.unsqueeze(2)
    mask_pair = valid.unsqueeze(2) * valid.unsqueeze(1)
    rank_loss = F.relu(pred_pair * gt_pair * mask_pair).mean()
    return reg_loss + alpha * rank_loss, reg_loss, rank_loss


# ---------------------------------------------------------------------------
# Data plumbing (identical to official runner)
# ---------------------------------------------------------------------------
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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def panel_tensors(bundle, split: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = getattr(bundle, f"x_{split}")
    raw_y = getattr(bundle, f"raw_y_{split}")
    mask = getattr(bundle, f"mask_{split}")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.transpose(x, (0, 2, 1, 3))
    return (
        torch.from_numpy(x.astype(np.float32, copy=False)),
        torch.from_numpy(np.nan_to_num(raw_y, nan=0.0).astype(np.float32, copy=False)),
        torch.from_numpy(mask.astype(bool, copy=False)),
    )


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
    batch_size: int,
    alpha: float,
) -> tuple[float, float, float]:
    model.eval()
    totals = np.zeros(3, dtype=np.float64)
    count = 0
    for start in range(0, len(x), batch_size):
        xb = x[start : start + batch_size].to(device)
        yb = y[start : start + batch_size].to(device)
        mb = mask[start : start + batch_size].to(device)
        values = official_return_loss(model(xb), yb, mb, alpha)
        size = len(xb)
        totals += np.asarray([float(v) for v in values]) * size
        count += size
    return tuple((totals / max(count, 1)).tolist())


@torch.no_grad()
def predict(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    chunks = []
    for start in range(0, len(x), batch_size):
        chunks.append(model(x[start : start + batch_size].to(device)).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32, copy=False)


def classification_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    target = labels[mask].astype(np.int64)
    predicted = (scores[mask] >= 0.0).astype(np.int64)
    accuracy = float(accuracy_score(target, predicted))
    mcc = float(matthews_corrcoef(target, predicted)) if len(np.unique(target)) > 1 else 0.0
    return accuracy, mcc


def train_one(
    bundle,
    seed: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    alpha: float,
    market_hidden: int,
    scales: tuple[int, ...],
) -> tuple[np.ndarray, dict[str, float]]:
    seed_everything(seed)
    x_train, y_train, mask_train = panel_tensors(bundle, "train")
    x_val, y_val, mask_val = panel_tensors(bundle, "val")
    x_test, _, _ = panel_tensors(bundle, "test")

    model = StockMixer(
        stocks=bundle.n_stocks,
        time_steps=bundle.seq_len,
        channels=bundle.feature_dim,
        market=market_hidden,
        scales=scales,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            xb = x_train[idx].to(device)
            yb = y_train[idx].to(device)
            mb = mask_train[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = official_return_loss(model(xb), yb, mb, alpha)
            loss.backward()
            optimizer.step()

        val_loss, _, _ = evaluate_loss(
            model, x_val, y_val, mask_val, device, batch_size, alpha
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    test_scores = predict(model, x_test, device, batch_size)
    accuracy, mcc = classification_metrics(
        test_scores, bundle.y_test, bundle.mask_test
    )
    return test_scores, {
        "accuracy1": accuracy,
        "mcc1": mcc,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epochs_ran": epochs,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "dataset", "seed", "status", "accuracy1", "mcc1",
        "best_val_loss", "best_epoch", "epochs_ran", "parameters",
        "elapsed_seconds", "seq_len", "pred_horizon", "input_contract",
        "loss", "alpha", "learning_rate", "date_batch_size",
        "scales", "activation", "raw_in_concat",
        "prediction_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/data/cl_stock")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(21, 31)))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--market-hidden", type=int, default=20)
    parser.add_argument(
        "--scales", type=int, nargs="+", default=[1, 2, 4],
        help="Downsampling factors for multi-scale time mixing. Paper: (1,2,4).",
    )
    parser.add_argument("--gpu-memory-gib", type=float, default=40.0)
    parser.add_argument("--resume", action="store_true")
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
    fraction = args.gpu_memory_gib * (1024 ** 3) / total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, fraction), device=0)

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
        if row.get("status") == "ok" and Path(str(row.get("prediction_path", ""))).exists()
    }

    scales = tuple(args.scales)

    for dataset in args.datasets:
        print(f"LOADING dataset={dataset}", flush=True)
        bundle = load_bundle(args, dataset, args.seeds[0])
        print(
            f"DATASET dataset={dataset} dates={len(bundle.x_train)}/"
            f"{len(bundle.x_val)}/{len(bundle.x_test)} stocks={bundle.n_stocks} "
            f"features={bundle.feature_dim} scales={scales}",
            flush=True,
        )
        for seed in args.seeds:
            if (dataset, seed) in completed:
                print(f"SKIP dataset={dataset} seed={seed}", flush=True)
                continue
            started = time.time()
            print(f"START dataset={dataset} seed={seed}", flush=True)
            scores, metrics = train_one(
                bundle=bundle,
                seed=seed,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                alpha=args.alpha,
                market_hidden=args.market_hidden,
                scales=scales,
            )
            prediction_path = out_dir / f"test_predictions_{dataset}_seed{seed}.npz"
            np.savez_compressed(
                prediction_path,
                test_prob=scores,
                test_label=bundle.y_test.astype(np.float32),
                test_mask=bundle.mask_test.astype(bool),
                test_raw_y=bundle.raw_y_test.astype(np.float32),
                test_date_indices=bundle.date_test.astype(np.int64),
            )
            row: dict[str, object] = {
                "dataset": dataset,
                "seed": seed,
                "status": "ok",
                **metrics,
                "elapsed_seconds": time.time() - started,
                "seq_len": bundle.seq_len,
                "pred_horizon": 10,
                "input_contract": "market-index + label_return history (post_norm)",
                "loss": "return_MSE + alpha*pairwise_rank",
                "alpha": args.alpha,
                "learning_rate": args.learning_rate,
                "date_batch_size": args.batch_size,
                "scales": ",".join(str(k) for k in scales),
                "activation": "hardswish (indicator + stock)",
                "raw_in_concat": "no (paper-faithful)",
                "prediction_path": str(prediction_path),
            }
            rows.append(row)
            write_rows(csv_path, rows)
            print(
                f"DONE dataset={dataset} seed={seed} accuracy={metrics['accuracy1']:.6f} "
                f"mcc={metrics['mcc1']:.6f} best_epoch={metrics['best_epoch']} "
                f"seconds={row['elapsed_seconds']:.1f}",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
