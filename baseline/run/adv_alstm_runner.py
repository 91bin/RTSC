#!/usr/bin/env python3
"""PyTorch reproduction of Adv-ALSTM on the repository's six h=10 panels.

The model follows Feng et al. (IJCAI 2019): an input projection, LSTM,
temporal attention, concatenated last/context representation, and an
adversarial perturbation in that representation's gradient direction.
"""
from __future__ import annotations

import argparse
import csv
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


class AdvALSTM(nn.Module):
    def __init__(self, feature_dim: int, hidden: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(feature_dim, feature_dim)
        self.lstm = nn.LSTM(feature_dim, hidden, batch_first=True)
        self.attention_projection = nn.Linear(hidden, hidden)
        self.attention_score = nn.Linear(hidden, 1, bias=False)
        self.classifier = nn.Linear(2 * hidden, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.input_projection(x))
        sequence, _ = self.lstm(x)
        score = self.attention_score(torch.tanh(self.attention_projection(sequence)))
        weight = torch.softmax(score.squeeze(-1), dim=1)
        context = torch.sum(sequence * weight.unsqueeze(-1), dim=1)
        return torch.cat((sequence[:, -1], context), dim=-1)

    def classify(self, representation: torch.Tensor) -> torch.Tensor:
        return self.classifier(representation).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify(self.encode(x))


def panel_cells(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cells = np.transpose(x, (0, 2, 1, 3))[mask]
    labels = y[mask]
    if not np.isfinite(cells).all():
        raise ValueError("non-finite feature in a valid panel cell")
    return cells.astype(np.float32, copy=False), labels.astype(np.float32, copy=False)


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch_size: int) -> np.ndarray:
    model.eval()
    values = []
    for start in range(0, len(x), batch_size):
        logits = model(x[start : start + batch_size])
        values.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(values) if values else np.empty(0, dtype=np.float32)


def scores(y: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    pred = (prob >= 0.5).astype(np.int64)
    target = y.astype(np.int64)
    acc = float(accuracy_score(target, pred))
    mcc = float(matthews_corrcoef(target, pred)) if len(np.unique(target)) > 1 else 0.0
    return acc, mcc


def train_one(
    bundle,
    seed: int,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    hidden: int,
    learning_rate: float,
    alpha_l2: float,
    beta_adv: float,
    epsilon_adv: float,
) -> tuple[np.ndarray, dict[str, float]]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    x_train_np, y_train_np = panel_cells(bundle.x_train, bundle.y_train, bundle.mask_train)
    x_val_np, y_val_np = panel_cells(bundle.x_val, bundle.y_val, bundle.mask_val)
    x_test_np, y_test_np = panel_cells(bundle.x_test, bundle.y_test, bundle.mask_test)

    x_train = torch.from_numpy(x_train_np).to(device)
    y_train = torch.from_numpy(y_train_np).to(device)
    x_val = torch.from_numpy(x_val_np).to(device)
    x_test = torch.from_numpy(x_test_np).to(device)

    model = AdvALSTM(bundle.feature_dim, hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    best_state = None
    best_mcc = -2.0
    best_epoch = 0
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size].to(device)
            xb, yb = x_train[idx], y_train[idx]
            optimizer.zero_grad(set_to_none=True)
            representation = model.encode(xb)
            clean_logits = model.classify(representation)
            clean_loss = F.binary_cross_entropy_with_logits(clean_logits, yb)
            direction = torch.autograd.grad(
                clean_loss, representation, retain_graph=True, create_graph=False
            )[0].detach()
            delta = epsilon_adv * F.normalize(direction, p=2, dim=1)
            adv_logits = model.classify(representation + delta)
            adv_loss = F.binary_cross_entropy_with_logits(adv_logits, yb)
            l2 = 0.5 * sum(torch.sum(p.square()) for p in model.classifier.parameters())
            loss = clean_loss + beta_adv * adv_loss + alpha_l2 * l2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        val_prob = predict(model, x_val, batch_size)
        _, val_mcc = scores(y_val_np, val_prob)
        if val_mcc > best_mcc + 1e-12:
            best_mcc = val_mcc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    test_prob_cells = predict(model, x_test, batch_size)
    accuracy, mcc = scores(y_test_np, test_prob_cells)
    test_prob = np.full(bundle.mask_test.shape, np.nan, dtype=np.float32)
    test_prob[bundle.mask_test] = test_prob_cells
    return test_prob, {
        "accuracy1": accuracy,
        "mcc1": mcc,
        "val_mcc": best_mcc,
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "parameters": sum(p.numel() for p in model.parameters()),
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


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "dataset", "seed", "status", "accuracy1", "mcc1", "val_mcc",
        "best_epoch", "epochs_ran", "parameters", "elapsed_seconds",
        "seq_len", "pred_horizon", "input_contract",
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
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--alpha-l2", type=float, default=1e-3)
    parser.add_argument("--beta-adv", type=float, default=0.05)
    parser.add_argument("--epsilon-adv", type=float, default=0.01)
    parser.add_argument("--gpu-memory-gib", type=float, default=40.0)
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
    fraction = args.gpu_memory_gib * (1024 ** 3) / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, fraction), device=0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for dataset in args.datasets:
        print(f"[data] {dataset}", flush=True)
        bundle = load_bundle(args, dataset, args.seeds[0])
        for seed in args.seeds:
            started = time.time()
            print(f"[run] Adv-ALSTM {dataset} seed={seed}", flush=True)
            prob, result = train_one(
                bundle, seed, device, args.epochs, args.patience, args.batch_size,
                args.hidden, args.learning_rate, args.alpha_l2, args.beta_adv,
                args.epsilon_adv,
            )
            pred_path = out_dir / f"test_predictions_{dataset}_seed{seed}.npz"
            np.savez_compressed(
                pred_path,
                test_prob=prob,
                test_label=bundle.y_test.astype(np.int64),
                test_mask=bundle.mask_test,
                test_raw_y=bundle.raw_y_test,
                test_date_indices=bundle.date_test,
            )
            row = {
                "dataset": dataset,
                "seed": seed,
                "status": "OK",
                **result,
                "elapsed_seconds": round(time.time() - started, 3),
                "seq_len": 40,
                "pred_horizon": 10,
                "input_contract": "40-day panel: market-index + label_return history extras",
            }
            rows.append(row)
            write_rows(out_dir / "run_metrics_seed.csv", rows)
            print(
                f"[ok] {dataset} seed={seed} acc={result['accuracy1']:.4f} "
                f"mcc={result['mcc1']:.4f} epoch={result['best_epoch']}",
                flush=True,
            )
        del bundle
        torch.cuda.empty_cache()
    print(f"[done] {len(rows)}/{len(args.datasets) * len(args.seeds)} OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
