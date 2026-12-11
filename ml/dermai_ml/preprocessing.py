"""Skin-image preprocessing shared by training, evaluation and API inference.

Pipeline (PDF section 4):
Raw image -> orientation fix -> (optional hair/artifact reduction) -> (optional colour normalisation)
-> (optional contrast / denoise / sharpen) -> (optional ROI crop) -> resize -> normalise -> model input

The *same* PreprocessConfig is stored next to every trained model so inference never drifts from training.
"""
from __future__ import annotations

import io
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class PreprocessConfig:
    img_size: int = 224
    hair_removal: bool = False
    color_constancy: bool = False
    clahe: bool = False
    denoise: bool = False
    sharpen: bool = False
    roi_crop: bool = False
    roi_margin: float = 0.15
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mean"], d["std"] = list(self.mean), list(self.std)
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "PreprocessConfig":
        d = dict(d or {})
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "mean" in known:
            known["mean"] = tuple(known["mean"])
        if "std" in known:
            known["std"] = tuple(known["std"])
        return cls(**known)


def load_image_rgb(src: Union[str, Path, bytes, io.BytesIO]) -> np.ndarray:
    """Load an image as RGB uint8, applying EXIF orientation (phones store rotation in EXIF)."""
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def encode_image(rgb: np.ndarray, fmt: str = "JPEG", quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format=fmt, quality=quality) if fmt.upper() == "JPEG" else Image.fromarray(rgb).save(buf, format=fmt)
    return buf.getvalue()


def remove_hair(rgb: np.ndarray, kernel: int = 17, thresh: int = 10) -> np.ndarray:
    """DullRazor-style hair removal: black-hat to find dark thin structures, then inpaint."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    _, mask = cv2.threshold(blackhat, thresh, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if mask.mean() < 0.05:  # nothing meaningful detected
        return rgb
    return cv2.inpaint(rgb, mask, 3, cv2.INPAINT_TELEA)


def color_constancy(rgb: np.ndarray, power: int = 6) -> np.ndarray:
    """Shades-of-Gray illuminant normalisation (reduces phone white-balance differences)."""
    img = rgb.astype(np.float32)
    illum = np.power(np.mean(np.power(img, power), axis=(0, 1)), 1.0 / power)
    illum = illum / (np.linalg.norm(illum) + 1e-8)
    img = img / (illum * np.sqrt(3) + 1e-8)
    return np.clip(img, 0, 255).astype(np.uint8)


def apply_clahe(rgb: np.ndarray, clip: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def denoise(rgb: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(rgb, None, 5, 5, 7, 21)


def sharpen(rgb: np.ndarray, amount: float = 0.6) -> np.ndarray:
    blur = cv2.GaussianBlur(rgb, (0, 0), 1.5)
    return cv2.addWeighted(rgb, 1 + amount, blur, -amount, 0)


def crop_to_roi(rgb: np.ndarray, bbox: Optional[Sequence[int]], margin: float = 0.15) -> np.ndarray:
    """Crop a square-ish window around a lesion bbox (x, y, w, h) with margin; no-op if bbox missing."""
    if not bbox:
        return rgb
    h, w = rgb.shape[:2]
    x, y, bw, bh = [int(v) for v in bbox]
    side = int(max(bw, bh) * (1 + 2 * margin))
    cx, cy = x + bw // 2, y + bh // 2
    x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
    x1, y1 = min(w, x0 + side), min(h, y0 + side)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return rgb
    return rgb[y0:y1, x0:x1]


def resize_square(rgb: np.ndarray, size: int) -> np.ndarray:
    interp = cv2.INTER_AREA if max(rgb.shape[:2]) > size else cv2.INTER_CUBIC
    return cv2.resize(rgb, (size, size), interpolation=interp)


def normalize(rgb: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """uint8 HxWx3 RGB -> float32 3xHxW normalised."""
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def preprocess_image(rgb: np.ndarray, cfg: PreprocessConfig, bbox: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (display_rgb_uint8 at model resolution, model_input float32 CHW)."""
    img = rgb
    if cfg.hair_removal:
        img = remove_hair(img)
    if cfg.color_constancy:
        img = color_constancy(img)
    if cfg.denoise:
        img = denoise(img)
    if cfg.clahe:
        img = apply_clahe(img)
    if cfg.sharpen:
        img = sharpen(img)
    if cfg.roi_crop and bbox:
        img = crop_to_roi(img, bbox, cfg.roi_margin)
    img = resize_square(img, cfg.img_size)
    return img, normalize(img, cfg.mean, cfg.std)


def pil_basic_prep(rgb: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Deterministic, *pixel-level* steps used by the training Dataset before augmentation."""
    img = rgb
    if cfg.hair_removal:
        img = remove_hair(img)
    if cfg.color_constancy:
        img = color_constancy(img)
    if cfg.denoise:
        img = denoise(img)
    if cfg.clahe:
        img = apply_clahe(img)
    if cfg.sharpen:
        img = sharpen(img)
    return img
