#!/usr/bin/env python3
"""Reproduce DTML-pytorch (Yoo et al., KDD 2021) on ACL18.

Goal: check whether the original DTML architecture, trained the way the paper
describes (per-day batching, seq_len=10, market-index context), reaches the
0.57+ accuracy that the paper reports.

The DTML-pytorch repo (baseline/Finance/DTML-pytorch) bundles the model
definition (notebooks/dtml.ipynb cell 17) and a data loader (src/load.py) but
NO training loop and NO market-index file. This script supplies both:

- Model: copy of TimeAxisAttention + DataAxisAttention + DTML from the notebook
  (only fix: `super.__init__()` typo -> `super().__init__()`).
- Data: the same preprocessed `ourpped` panel that adapted_dtml_benchmark uses,
  loaded as per-day cells (one trading day -> one batch of (D+1, W, L)).
- Market index proxy: cross-sectional mean of stock features at each timestamp
  (the standard substitute when no benchmark-index file is provided).
- Hyperparameters from the DTML paper: window_size=10, hidden=64, n_heads=4,
  num_layers=1, beta=0.1, dropout=0.1, lr=1e-3, Adam, BCE + 0.01 * |effect|
  regularizer, 100 epochs, ACL18 fixed splits (2014-01-02 / 2015-08-03 /
  2015-10-01) — same as the StockNet / Adv-ALSTM convention.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, matthews_corrcoef


PLACEHOLDER_CUTOFF = -123320.0
ACL18_TRAIN = "2014-01-02"
ACL18_VAL = "2015-08-03"
ACL18_TEST = "2015-10-01"


# ---------- Model (verbatim from DTML-pytorch notebooks/dtml.ipynb cell 17, with super().__init__() typo fixed) ----------
class TimeAxisAttention(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=False)
        self.lnorm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor):
        # x: (D, W, L)
        o, (h, _) = self.lstm(x)             # o: (D, W, H), h: (num_layers, D, H)
        h_last = h[-1].unsqueeze(-1)         # (D, H, 1)
        score = torch.bmm(o, h_last)         # (D, W, 1)
        attn = torch.softmax(score, dim=1)   # (D, W, 1)
        context = (attn * o).sum(dim=1)      # (D, H)
        return self.lnorm(context)


class DataAxisAttention(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, drop_rate: float = 0.1):
        super().__init__()
        self.multi_attn = nn.MultiheadAttention(hidden_size, n_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.ReLU(),
            nn.Linear(4 * hidden_size, hidden_size),
        )
        self.lnorm1 = nn.LayerNorm(hidden_size)
        self.lnorm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, hm: torch.Tensor) -> torch.Tensor:
        # hm: (1, D, H) for nn.MultiheadAttention(batch_first=True)
        hm_hat, _ = self.multi_attn(hm, hm, hm)
        hm_hat = self.lnorm1(hm + self.dropout(hm_hat))
        hp = torch.tanh(hm + hm_hat + self.mlp(hm + hm_hat))
        hp = self.lnorm2(hm_hat + self.dropout(hp))
        return hp


class DTML(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, n_heads: int,
                 beta: float = 0.1, drop_rate: float = 0.1):
        super().__init__()
        self.beta = beta
        self.txattention = TimeAxisAttention(input_size, hidden_size, num_layers)
        self.dxattention = DataAxisAttention(hidden_size, n_heads, drop_rate)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, stocks: torch.Tensor, index: torch.Tensor) -> dict:
        # stocks: (D, W, L), index: (1, W, L)
        c_stocks = self.txattention(stocks)      # (D, H)
        c_index = self.txattention(index)        # (1, H)
        hm = c_stocks + self.beta * c_index      # (D, H)
        effect = (
            c_stocks @ c_stocks.T
            + self.beta * c_index @ c_stocks.T
            + self.beta ** 2 * c_index @ c_index.T
        )                                        # (D, D)
        hp = self.dxattention(hm.unsqueeze(0)).squeeze(0)  # (D, H)
        return {"output": self.linear(hp), "effect": effect}


# ---------- Data ----------
def load_acl18_panel(panel_dir: Path, dates_path: Path):
    dates = pd.read_csv(dates_path, header=None)[0].astype(str).tolist()
    files = sorted(panel_dir.glob("*.csv"))
    arrays = [pd.read_csv(p, header=None).to_numpy(dtype=np.float32) for p in files]
    feature_dim = arrays[0].shape[1] - 2  # last 2 cols are label, close
    return dates, files, arrays, feature_dim


def per_day_examples_recomputed(arrays, date_indices, seq_len, horizon: int):
    """Variant of per_day_examples that recomputes the training label from
    close prices at horizon `h` (matches model/FTTCL/data.py:load_dtml_panel
    behavior for horizon > 1):
      anchor_close = arr[d - 1, -1]
      future_close = arr[d + h - 1, -1]
      h_return = future_close / anchor_close - 1
      label = 1 if h_return > 0 else 0
      raw_y = h_return  (same value, so training target and portfolio return
              refer to the same holding-period signal)

    The precomputed sign at `arr[d, -2]` is IGNORED. Use this for h > 1
    (e.g. s40h10). For h = 1 use the original `per_day_examples` which
    reads the CSV label directly (paper reproducibility).
    """
    n_stocks = len(arrays)
    items = []
    for d in date_indices:
        if d < seq_len or d < 1:
            continue
        if d + horizon - 1 >= len(arrays[0]):
            continue
        stocks = np.full((n_stocks, seq_len, arrays[0].shape[1] - 2), 0.0, dtype=np.float32)
        labels = np.zeros(n_stocks, dtype=np.float32)
        mask = np.zeros(n_stocks, dtype=bool)
        raw_y = np.full(n_stocks, np.nan, dtype=np.float32)
        for i, arr in enumerate(arrays):
            if d + horizon - 1 >= len(arr):
                continue
            hist = arr[d - seq_len : d, :-2]
            if hist.min() <= PLACEHOLDER_CUTOFF or not np.isfinite(hist).all():
                continue
            anchor = float(arr[d - 1, -1])
            future = float(arr[d + horizon - 1, -1])
            if not (np.isfinite(anchor) and np.isfinite(future)):
                continue
            if anchor <= PLACEHOLDER_CUTOFF or future <= PLACEHOLDER_CUTOFF or abs(anchor) < 1e-12:
                continue
            r_h = future / anchor - 1.0
            if abs(r_h) <= 1e-8:
                continue
            stocks[i] = hist
            labels[i] = 1.0 if r_h > 0 else 0.0
            mask[i] = True
            raw_y[i] = r_h
        if mask.any():
            items.append((stocks, labels, mask, d, raw_y))
    return items


def per_day_examples(arrays, date_indices, seq_len, horizon: int = 1):
    """For each trading date, yield (stocks, labels, mask, d, raw_y).

    stocks: (n_stocks, seq_len, feat_dim); labels: (n_stocks,) 0/1;
    mask: (n_stocks,) bool of usable rows; d: date index;
    raw_y: (n_stocks,) float32 future return over `horizon` days,
    computed from arr[:, -1] (close). NaN where close[d+horizon] missing
    or is a placeholder — the mask is not restricted by raw_y availability.
    """
    n_stocks = len(arrays)
    items = []
    for d in date_indices:
        if d < seq_len:
            continue
        stocks = np.full((n_stocks, seq_len, arrays[0].shape[1] - 2), 0.0, dtype=np.float32)
        labels = np.zeros(n_stocks, dtype=np.float32)
        mask = np.zeros(n_stocks, dtype=bool)
        raw_y = np.full(n_stocks, np.nan, dtype=np.float32)
        for i, arr in enumerate(arrays):
            if d >= len(arr):
                continue
            hist = arr[d - seq_len : d, :-2]
            if hist.min() <= PLACEHOLDER_CUTOFF or not np.isfinite(hist).all():
                continue
            label = float(arr[d, -2])
            if abs(label) <= 1e-8:
                continue
            stocks[i] = hist
            labels[i] = 1.0 if label > 0 else 0.0
            mask[i] = True
            if d + horizon < len(arr):
                c0 = float(arr[d, -1])
                c1 = float(arr[d + horizon, -1])
                if (np.isfinite(c0) and np.isfinite(c1)
                        and c0 > PLACEHOLDER_CUTOFF and c1 > PLACEHOLDER_CUTOFF
                        and abs(c0) > 1e-8):
                    raw_y[i] = c1 / c0 - 1.0
        if mask.any():
            items.append((stocks, labels, mask, d, raw_y))
    return items


def standardize(train_items, val_items, test_items):
    """Fit per-feature mean/std on training-period rows from *masked* stocks only.

    Important for sparse panels: including the zero-padded rows of unmasked
    stocks would heavily bias mean toward 0 and shrink std.
    """
    feat_dim = train_items[0][0].shape[-1]
    valid_blocks = []
    for item in train_items:
        s, _, m = item[0], item[1], item[2]
        if m.any():
            valid_blocks.append(s[m].reshape(-1, feat_dim))
    feat = np.concatenate(valid_blocks, axis=0) if valid_blocks else \
        np.concatenate([it[0] for it in train_items], axis=0).reshape(-1, feat_dim)
    mean = feat.mean(axis=0, keepdims=True).astype(np.float32)
    std = feat.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)

    def tr(items):
        out = []
        for item in items:
            s, y, m = item[0], item[1], item[2]
            s2 = ((s - mean) / std).astype(np.float32)
            # clip ±5σ to suppress residual outliers
            s2 = np.clip(s2, -5.0, 5.0)
            # re-zero the masked (padded) slots so they don't carry standardized junk
            if not m.all():
                s2[~m] = 0.0
            out.append((s2.astype(np.float32), y, m, *item[3:]))
        return out

    return tr(train_items), tr(val_items), tr(test_items)


# ---------- Train / eval ----------
def compute_index(x: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    """Cross-sectional mean over *masked* stocks only.

    x: (D, W, L); mask: (D,) bool. For sparse panels plain x.mean(dim=0) is
    heavily biased toward zero from the padded rows, so we restrict the
    average to mask=True.
    """
    if mask.all():
        return x.mean(dim=0, keepdim=True)
    m = torch.from_numpy(mask.astype(np.float32)).to(x.device).view(-1, 1, 1)
    denom = m.sum().clamp_min(1.0)
    return (x * m).sum(dim=0, keepdim=True) / denom


def evaluate(model, items, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for item in items:
            stocks, labels, mask = item[0], item[1], item[2]
            x_full = torch.from_numpy(stocks).to(device)    # (D, W, L)
            idx = compute_index(x_full, mask)               # (1, W, L) market proxy
            x = x_full[torch.from_numpy(mask).to(device)] if not mask.all() else x_full
            if x.shape[0] == 0:
                continue
            out = model(x, idx)["output"].squeeze(-1)
            prob = torch.sigmoid(out).cpu().numpy()
            preds.extend(prob)
            trues.extend(labels[mask])
    preds = np.array(preds)
    trues = np.array(trues, dtype=np.int64)
    pred_cls = (preds > 0.5).astype(np.int64)
    return accuracy_score(trues, pred_cls), matthews_corrcoef(trues, pred_cls), trues.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/data/cl_stock")
    ap.add_argument("--window-size", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--num-layers", type=int, default=1)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--effect-reg", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=100,
                    help="early-stopping patience; default = epochs (disabled)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="baseline/test/dtml_original_acl18_log.txt")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    panel_dir = Path(args.data_root) / "ACL18/price/ourpped"
    dates_path = Path(args.data_root) / "ACL18/price/trading_dates.csv"
    dates, files, arrays, feat_dim = load_acl18_panel(panel_dir, dates_path)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    tr_i, va_i, te_i = date_to_idx[ACL18_TRAIN], date_to_idx[ACL18_VAL], date_to_idx[ACL18_TEST]

    train_idx = np.arange(max(args.window_size, tr_i), va_i)
    val_idx = np.arange(max(args.window_size, va_i), te_i)
    test_idx = np.arange(max(args.window_size, te_i), len(dates))

    print(f"[data] {len(files)} stocks, feat_dim={feat_dim}, "
          f"train_dates={len(train_idx)}, val_dates={len(val_idx)}, test_dates={len(test_idx)}")

    train_items = per_day_examples(arrays, train_idx, args.window_size)
    val_items = per_day_examples(arrays, val_idx, args.window_size)
    test_items = per_day_examples(arrays, test_idx, args.window_size)
    print(f"[data] usable train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    train_items, val_items, test_items = standardize(train_items, val_items, test_items)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = DTML(
        input_size=feat_dim,
        hidden_size=args.hidden,
        num_layers=args.num_layers,
        n_heads=args.n_heads,
        beta=args.beta,
        drop_rate=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] DTML params={n_params}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_val_acc, best_test_acc, best_test_mcc, best_epoch = -1.0, 0.0, 0.0, -1
    stale = 0
    log_lines = []

    for ep in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(train_items))
        total_loss = 0.0
        for k in order:
            stocks, labels, mask = train_items[k][0], train_items[k][1], train_items[k][2]
            x = torch.from_numpy(stocks).to(device)
            idx = compute_index(x, mask)
            y = torch.from_numpy(labels).to(device)
            m = torch.from_numpy(mask.astype(np.float32)).to(device)
            out = model(x, idx)
            logit = out["output"].squeeze(-1)
            loss_vec = bce(logit, y) * m
            denom = m.sum().clamp_min(1.0)
            loss = loss_vec.sum() / denom + args.effect_reg * out["effect"].pow(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
        train_loss = total_loss / max(1, len(train_items))
        val_acc, val_mcc, _ = evaluate(model, val_items, device)
        test_acc, test_mcc, base = evaluate(model, test_items, device)
        line = (f"ep={ep:3d} train_loss={train_loss:.4f} "
                f"val_acc={val_acc:.4f} val_mcc={val_mcc:.4f} "
                f"test_acc={test_acc:.4f} test_mcc={test_mcc:.4f} (test_pos_rate={base:.4f})")
        print(line, flush=True)
        log_lines.append(line)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc, best_test_mcc, best_epoch = test_acc, test_mcc, ep
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"[stop] no val improvement for {args.patience} epochs", flush=True)
                break

    summary = (f"[best] epoch={best_epoch} val_acc={best_val_acc:.4f} "
               f"test_acc={best_test_acc:.4f} test_mcc={best_test_mcc:.4f}")
    print(summary, flush=True)
    log_lines.append(summary)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
