"""DTML panel bundle dataclass + Dataset wrapper."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class DTMLPanelBundle:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    raw_y_train: np.ndarray
    mask_train: np.ndarray
    date_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    raw_y_val: np.ndarray
    mask_val: np.ndarray
    date_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    raw_y_test: np.ndarray
    mask_test: np.ndarray
    ret_test: np.ndarray
    date_test: np.ndarray
    stock_names: list[str]
    split_info: dict[str, object]
    # norm_return = h_return / (trailing daily std * sqrt(horizon)), per cell.
    # NaN where the trailing daily window is not clean or the vol is degenerate.
    # Optional (may be None for bundles built by an older split builder).
    norm_return_train: np.ndarray | None = None
    norm_return_val: np.ndarray | None = None
    norm_return_test: np.ndarray | None = None

    @property
    def seq_len(self) -> int:
        return int(self.x_train.shape[1])

    @property
    def n_stocks(self) -> int:
        return int(self.x_train.shape[2])

    @property
    def feature_dim(self) -> int:
        return int(self.x_train.shape[3])


class DTMLPanelDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        raw_y: np.ndarray,
        mask: np.ndarray,
        norm_return: np.ndarray | None = None,
    ):
        self.x = x
        self.y = y
        self.raw_y = raw_y
        self.mask = mask
        if norm_return is None:
            norm_return = np.full_like(raw_y, np.nan, dtype=np.float32)
        self.norm_return = norm_return.astype(np.float32, copy=False)

    def __len__(self) -> int:
        return int(len(self.x))

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.x[idx]),
            torch.from_numpy(self.y[idx]),
            torch.from_numpy(self.raw_y[idx]),
            torch.from_numpy(self.mask[idx]),
            torch.from_numpy(self.norm_return[idx]),
        )
