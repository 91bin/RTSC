"""Seed/device helpers and CLI list parsing."""
from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def parse_name_list(values: Iterable[str], choices: list[str], ett_expands: bool = False) -> list[str]:
    parsed: list[str] = []
    for value in values:
        if value.lower() == "all":
            parsed.extend(choices)
        elif ett_expands and value.upper() == "ETT":
            parsed.extend(["ETTh1", "ETTh2", "ETTm1", "ETTm2"])
        else:
            parsed.append(value)
    unknown = [value for value in parsed if value not in choices]
    if unknown:
        raise ValueError(f"Unknown names: {unknown}. Choices: {choices}")
    deduped: list[str] = []
    for value in parsed:
        if value not in deduped:
            deduped.append(value)
    return deduped


