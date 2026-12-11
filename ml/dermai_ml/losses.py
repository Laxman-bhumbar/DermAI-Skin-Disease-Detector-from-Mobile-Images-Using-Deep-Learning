"""Class-imbalance handling: weighted cross-entropy and focal loss (PDF section 7)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights_from_counts(counts: np.ndarray, mode: str = "inverse_sqrt") -> torch.Tensor:
    counts = np.maximum(np.asarray(counts, dtype=np.float64), 1.0)
    w = (1.0 / counts) if mode == "inverse" else (1.0 / np.sqrt(counts))
    w = w / w.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        ce = F.nll_loss(logp, target, weight=self.weight, reduction="none")
        pt = torch.exp(logp.gather(1, target[:, None]).squeeze(1))
        return (((1 - pt) ** self.gamma) * ce).mean()


def build_loss(kind: str, class_weights: Optional[torch.Tensor] = None, gamma: float = 2.0) -> nn.Module:
    if kind == "ce":
        return nn.CrossEntropyLoss()
    if kind == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights)
    if kind == "focal":
        return FocalLoss(gamma=gamma, weight=class_weights)
    raise ValueError(kind)
