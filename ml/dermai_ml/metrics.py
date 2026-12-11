"""Evaluation metrics (PDF sections 9 and 12). Numpy/sklearn only (no torch)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)


def per_class_confusion(cm: np.ndarray, classes: Sequence[str]) -> Dict[str, dict]:
    """One-vs-rest TP/TN/FP/FN + sensitivity/specificity for every class (Detection Analysis)."""
    total = cm.sum()
    out = {}
    for i, c in enumerate(classes):
        tp = int(cm[i, i]); fn = int(cm[i].sum() - tp); fp = int(cm[:, i].sum() - tp); tn = int(total - tp - fn - fp)
        out[c] = {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
                  "sensitivity": tp / (tp + fn) if tp + fn else None,
                  "specificity": tn / (tn + fp) if tn + fp else None}
    return out


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def classification_report_dict(y_true: np.ndarray, probs: np.ndarray, classes: Sequence[str]) -> dict:
    n = len(classes)
    y_pred = probs.argmax(1)
    labels = list(range(n))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    conf = per_class_confusion(cm, classes)
    # One-vs-rest AUC only for classes that have both positives and negatives in this split
    aucs: Dict[str, Optional[float]] = {}
    for i, c in enumerate(classes):
        yt = (y_true == i).astype(int)
        aucs[c] = float(roc_auc_score(yt, probs[:, i])) if 0 < yt.sum() < len(yt) else None
    valid_auc = [v for v in aucs.values() if v is not None]
    topk = {}
    for k in (1, 3):
        if n >= k:
            topk[f"top{k}_accuracy"] = float(np.mean([y in np.argsort(-pr)[:k] for y, pr in zip(y_true, probs)]))
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(pm), "macro_recall": float(rm), "macro_f1": float(fm),
        "weighted_precision": float(pw), "weighted_recall": float(rw), "weighted_f1": float(fw),
        "macro_sensitivity": float(np.mean([v["sensitivity"] for v in conf.values() if v["sensitivity"] is not None])),
        "macro_specificity": float(np.mean([v["specificity"] for v in conf.values() if v["specificity"] is not None])),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "auc_ovr_macro": float(np.mean(valid_auc)) if valid_auc else None,
        "ece": expected_calibration_error(probs, y_true),
        **topk,
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i]),
                          "auc_ovr": aucs[c], **conf[c]} for i, c in enumerate(classes)},
        "confusion_matrix": cm.tolist(),
        "classes": list(classes),
    }


# ---- Segmentation metrics (only meaningful when ground-truth masks exist) ----
def segmentation_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    from scipy.spatial.distance import directed_hausdorff
    p, g = pred.astype(bool), gt.astype(bool)
    tp = (p & g).sum(); fp = (p & ~g).sum(); fn = (~p & g).sum(); tn = (~p & ~g).sum()
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    hd = None
    if p.any() and g.any():
        pp, gp = np.argwhere(p), np.argwhere(g)
        if len(pp) > 5000: pp = pp[np.random.default_rng(0).choice(len(pp), 5000, replace=False)]
        if len(gp) > 5000: gp = gp[np.random.default_rng(0).choice(len(gp), 5000, replace=False)]
        hd = float(max(directed_hausdorff(pp, gp)[0], directed_hausdorff(gp, pp)[0]))
    return {"dice": float(dice), "iou": float(iou), "pixel_accuracy": float((tp + tn) / p.size),
            "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
            "specificity": float(tn / (tn + fp)) if tn + fp else None, "hausdorff": hd}


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling on validation logits (confidence calibration). Grid + refine on NLL."""
    def nll(t: float) -> float:
        z = logits / t; z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return float(-lp[np.arange(len(y)), y].mean())
    grid = np.concatenate([np.linspace(0.3, 3.0, 55), np.linspace(3.0, 6.0, 7)])
    best = float(grid[int(np.argmin([nll(t) for t in grid]))])
    fine = np.linspace(max(0.1, best - 0.1), best + 0.1, 21)
    return float(fine[int(np.argmin([nll(t) for t in fine]))])
