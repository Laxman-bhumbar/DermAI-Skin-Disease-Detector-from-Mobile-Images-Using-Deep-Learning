"""Shared training/evaluation helpers and report writers."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import ManifestDataset
from .metrics import classification_report_dict, fit_temperature
from .preprocessing import PreprocessConfig


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


@torch.no_grad()
def predict_logits(model, loader: DataLoader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        logits.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(logits), np.concatenate(ys)


def softmax_np(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def make_loader(df: pd.DataFrame, root: Path, cfg: PreprocessConfig, batch: int, workers: int, use_cache=True) -> DataLoader:
    return DataLoader(ManifestDataset(df, root, cfg, train=False, use_cache=use_cache), batch_size=batch,
                      shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())


def write_report(out: Path, prefix: str, report: dict, probs: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None,
                 ids: Optional[list] = None) -> None:
    (out / f"{prefix}_metrics.json").write_text(json.dumps(report, indent=2))
    classes = report["classes"]
    with open(out / f"{prefix}_confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow([""] + classes)
        for c, row in zip(classes, report["confusion_matrix"]):
            w.writerow([c] + row)
    if probs is not None and y is not None:
        pred = probs.argmax(1)
        pd.DataFrame({"image": ids if ids is not None else range(len(y)), "true": [classes[i] for i in y],
                      "pred": [classes[i] for i in pred], "confidence": probs.max(1),
                      "correct": pred == y}).to_csv(out / f"{prefix}_predictions.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = np.array(report["confusion_matrix"], dtype=float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        n = len(classes)
        fig, ax = plt.subplots(figsize=(max(5, n * 0.9), max(4, n * 0.8)))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xticklabels(classes, rotation=45, ha="right"); ax.set_yticklabels(classes)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix ({prefix})")
        fig.colorbar(im); fig.tight_layout(); fig.savefig(out / f"{prefix}_confusion_matrix.png", dpi=130); plt.close(fig)
        if probs is not None and y is not None:
            from sklearn.metrics import roc_curve
            fig, ax = plt.subplots(figsize=(6, 5))
            for i, c in enumerate(classes):
                yt = (y == i).astype(int)
                if 0 < yt.sum() < len(yt):
                    fpr, tpr, _ = roc_curve(yt, probs[:, i]); ax.plot(fpr, tpr, label=c)
            ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
            ax.set_title(f"One-vs-rest ROC ({prefix})"); ax.legend(fontsize=7); fig.tight_layout()
            fig.savefig(out / f"{prefix}_roc.png", dpi=130); plt.close(fig)
    except ImportError:
        pass
