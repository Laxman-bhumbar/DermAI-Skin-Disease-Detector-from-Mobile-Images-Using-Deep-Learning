"""Lesion localisation / segmentation (PDF section 5).

The provided dataset's metadata may contain no lesion masks. Without masks a supervised U-Net cannot be
trained or scientifically evaluated, so the default engine here is an *unsupervised classical* method
(CIELAB colour distance from the surrounding skin + Otsu + morphology, k-means fallback). It yields a
mask, bounding boxes (multiple lesions) and boundary contours. If lesion masks DO exist, train the U-Net
in `unet.py` (python -m dermai_ml.train_segmentation) and point SEG_MODEL_PATH at the checkpoint.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from .preprocessing import remove_hair


def _clean(mask: np.ndarray, k: int) -> np.ndarray:
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, ker)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    return ndi.binary_fill_holes(m > 0)


def _components(mask: np.ndarray, min_area: int, max_n: int):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    comps.sort(reverse=True)
    keep = np.zeros(mask.shape, dtype=bool)
    boxes = []
    for _, i in comps[:max_n]:
        keep |= labels == i
        boxes.append(i)
    return keep, labels, stats, boxes


def _kmeans_mask(lab: np.ndarray, valid: np.ndarray, border: np.ndarray) -> Optional[np.ndarray]:
    h, w = valid.shape
    pts = lab[valid].astype(np.float32)
    if len(pts) < 200:
        return None
    if len(pts) > 20000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 20000, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, _, centers = cv2.kmeans(pts, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    flat = lab.reshape(-1, 3).astype(np.float32)
    d = np.linalg.norm(flat[:, None, :] - centers[None, :, :], axis=2)
    assign = d.argmin(1).reshape(h, w)
    # the cluster that is rarer on the image border is the lesion
    border_share = [(assign[border & valid] == c).mean() if (border & valid).any() else 0.5 for c in (0, 1)]
    lesion_c = int(np.argmin(border_share))
    return (assign == lesion_c) & valid


def segment_lesion(
    rgb: np.ndarray,
    max_side: int = 512,
    min_area_frac: float = 0.005,
    max_lesions: int = 5,
    hair_removal: bool = True,
) -> dict:
    h0, w0 = rgb.shape[:2]
    s = min(1.0, max_side / max(h0, w0))
    small = cv2.resize(rgb, (max(1, int(w0 * s)), max(1, int(h0 * s))), interpolation=cv2.INTER_AREA) if s < 1 else rgb.copy()
    if hair_removal:
        small = remove_hair(small)
    h, w = small.shape[:2]
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(blur, cv2.COLOR_RGB2GRAY)
    valid = (gray > 25) & (gray < 252)  # ignore dermoscope vignette / blown highlights
    bw = max(2, int(0.08 * min(h, w)))
    border = np.zeros((h, w), dtype=bool)
    border[:bw, :] = border[-bw:, :] = border[:, :bw] = border[:, -bw:] = True

    result = {"method": "classical-lab-otsu", "confident": False, "n_lesions": 0, "area_fraction": 0.0,
              "bboxes": [], "contrast_delta_e": 0.0, "mask": np.zeros((h0, w0), dtype=np.uint8)}
    if valid.sum() < 0.1 * h * w:
        return result

    ref_pool = lab[border & valid] if (border & valid).sum() > 50 else lab[valid]
    ref = np.median(ref_pool, axis=0)
    dist = np.linalg.norm(lab - ref, axis=2)
    dist[~valid] = 0
    d8 = np.clip(dist / max(float(dist[valid].max()), 1e-6) * 255, 0, 255).astype(np.uint8)
    try:
        t = threshold_otsu(d8[valid])
    except ValueError:
        return result
    k = max(3, int(0.015 * min(h, w)) | 1)
    min_area = int(min_area_frac * h * w)

    def finalize(m: np.ndarray):
        m = _clean(m & valid, k)
        keep, labels, stats, ids = _components(m, min_area, max_lesions)
        return keep, stats, ids

    keep, stats, ids = finalize(d8 > t)
    frac = keep.mean()
    method = "classical-lab-otsu"
    if not ids or frac > 0.85 or frac < 0.002:
        km = _kmeans_mask(lab, valid, border)
        if km is not None:
            keep2, stats2, ids2 = finalize(km)
            f2 = keep2.mean()
            if ids2 and 0.002 <= f2 <= 0.85:
                keep, stats, ids, frac, method = keep2, stats2, ids2, f2, "classical-lab-kmeans"
    if not ids or not (0.002 <= frac <= 0.95):
        result["method"] = method
        return result

    boxes: List[List[int]] = []
    for i in ids:
        x, y, bw_, bh_ = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        boxes.append([int(x / s), int(y / s), int(bw_ / s), int(bh_ / s)])
    inside = lab[keep]
    ring = cv2.dilate(keep.astype(np.uint8), np.ones((k * 3, k * 3), np.uint8)) > 0
    surround = lab[ring & ~keep & valid]
    dE = float(np.linalg.norm(np.median(inside, 0) - np.median(surround, 0))) if len(surround) > 20 else float(np.linalg.norm(np.median(inside, 0) - ref))
    full = cv2.resize(keep.astype(np.uint8) * 255, (w0, h0), interpolation=cv2.INTER_NEAREST) if s < 1 else keep.astype(np.uint8) * 255
    result.update({"method": method, "confident": True, "n_lesions": len(ids), "area_fraction": float(frac),
                   "bboxes": boxes, "contrast_delta_e": dE, "mask": full})
    return result


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color=(255, 64, 64), alpha: float = 0.25) -> np.ndarray:
    """Translucent fill + crisp boundary contour (lesion boundary detection)."""
    out = rgb.copy()
    if mask is None or mask.max() == 0:
        return out
    m = mask > 0
    fill = out.copy()
    fill[m] = color
    out = cv2.addWeighted(fill, alpha, out, 1 - alpha, 0)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, max(1, rgb.shape[1] // 250))
    return out


def lesion_contours(mask: np.ndarray, epsilon_frac: float = 0.005) -> List[List[List[int]]]:
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        eps = epsilon_frac * cv2.arcLength(c, True)
        out.append(cv2.approxPolyDP(c, eps, True).reshape(-1, 2).tolist())
    return out
