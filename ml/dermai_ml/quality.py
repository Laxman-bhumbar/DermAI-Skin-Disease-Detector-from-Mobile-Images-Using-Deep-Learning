"""Image quality assessment for mobile skin photos (PDF sections 3 and 11).

All thresholds are *engineering heuristics*, not clinically validated values. They are configurable
(QualityThresholds) and `python -m dermai_ml.evaluate_quality` measures how well they detect synthetically
degraded copies of real dataset images, so you can tune them on your own data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np


@dataclass
class QualityThresholds:
    min_side_fail: int = 200
    min_side_warn: int = 400
    blur_fail: float = 25.0       # variance of Laplacian at normalised scale
    blur_warn: float = 70.0
    focus_fail: float = 200.0     # Tenengrad (mean squared Sobel magnitude)
    focus_warn: float = 600.0
    brightness_low_fail: float = 40.0
    brightness_low_warn: float = 70.0
    brightness_high_warn: float = 200.0
    brightness_high_fail: float = 230.0
    contrast_fail: float = 12.0
    contrast_warn: float = 22.0
    dark_fraction_fail: float = 0.60
    overexposed_fraction_fail: float = 0.30
    overexposed_fraction_warn: float = 0.10
    glare_fraction_warn: float = 0.04
    glare_fraction_fail: float = 0.15
    lesion_area_min_fail: float = 0.002
    lesion_area_min_warn: float = 0.01
    lesion_area_max_warn: float = 0.90
    lesion_contrast_warn: float = 6.0     # CIELAB delta-E of lesion vs surrounding skin
    background_warn: float = 0.60         # fraction of non-skin-coloured pixels (only for non-dermoscopic photos)


def _normalise_scale(gray: np.ndarray, side: int = 640) -> np.ndarray:
    h, w = gray.shape
    s = side / max(h, w)
    if s < 1:
        return cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return gray


def _status(value: float, fail_low=None, warn_low=None, warn_high=None, fail_high=None) -> str:
    if fail_low is not None and value < fail_low:
        return "fail"
    if fail_high is not None and value > fail_high:
        return "fail"
    if warn_low is not None and value < warn_low:
        return "warn"
    if warn_high is not None and value > warn_high:
        return "warn"
    return "pass"


def compute_metrics(rgb: np.ndarray) -> Dict[str, float]:
    h, w = rgb.shape[:2]
    gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = _normalise_scale(gray_full)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    glare = (hsv[..., 2] > 240) & (hsv[..., 1] < 30)
    return {
        "width": int(w),
        "height": int(h),
        "min_side": int(min(h, w)),
        "blur_laplacian_var": float(lap.var()),
        "focus_tenengrad": float(np.mean(gx ** 2 + gy ** 2)),
        "brightness": float(gray_full.mean()),
        "contrast": float(gray_full.std()),
        "dark_fraction": float((gray_full < 30).mean()),
        "overexposed_fraction": float((gray_full > 245).mean()),
        "glare_fraction": float(glare.mean()),
        "skin_ratio": float((skin > 0).mean()),
    }


def assess_quality(
    rgb: np.ndarray,
    segmentation: Optional[dict] = None,
    thresholds: Optional[QualityThresholds] = None,
    check_background: bool = False,
) -> dict:
    """Returns {overall: good|acceptable|poor, score, checks[], metrics{}, reasons[]}.

    `segmentation` is the dict from segmentation.segment_lesion (used for lesion visibility).
    `check_background` should only be enabled for ordinary (non-dermoscopic) photos, because
    dermoscopic images are almost entirely skin/lesion and have dark vignettes by design.
    """
    t = thresholds or QualityThresholds()
    m = compute_metrics(rgb)
    checks: List[dict] = []

    def add(name: str, value: float, status: str, msg_pass: str, msg_bad: str):
        checks.append({"name": name, "value": round(float(value), 4), "status": status,
                       "message": msg_pass if status == "pass" else msg_bad})

    add("resolution", m["min_side"], _status(m["min_side"], t.min_side_fail, t.min_side_warn),
        "Resolution is sufficient.", f"Image is small ({m['width']}x{m['height']}). Move closer or use the rear camera.")
    add("blur", m["blur_laplacian_var"], _status(m["blur_laplacian_var"], t.blur_fail, t.blur_warn),
        "Image is sharp.", "Image looks blurred. Hold the phone steady and tap to focus.")
    add("focus", m["focus_tenengrad"], _status(m["focus_tenengrad"], t.focus_fail, t.focus_warn),
        "Focus quality is good.", "Fine detail is weak. Re-focus on the skin area.")
    add("brightness", m["brightness"], _status(m["brightness"], t.brightness_low_fail, t.brightness_low_warn, t.brightness_high_warn, t.brightness_high_fail),
        "Brightness is acceptable.", "Lighting is too dark or too bright. Use even, diffuse daylight.")
    add("contrast", m["contrast"], _status(m["contrast"], t.contrast_fail, t.contrast_warn),
        "Contrast is acceptable.", "Image looks flat or washed out.")
    add("underexposure", m["dark_fraction"], "fail" if m["dark_fraction"] > t.dark_fraction_fail else "pass",
        "No large underexposed areas.", "Large dark areas detected.")
    add("overexposure", m["overexposed_fraction"], _status(m["overexposed_fraction"], warn_high=t.overexposed_fraction_warn, fail_high=t.overexposed_fraction_fail),
        "No large overexposed areas.", "Large blown-out areas detected. Avoid direct flash.")
    add("glare_occlusion", m["glare_fraction"], _status(m["glare_fraction"], warn_high=t.glare_fraction_warn, fail_high=t.glare_fraction_fail),
        "No strong glare or reflections.", "Glare or reflections may hide the lesion.")

    if check_background:
        bg = 1.0 - m["skin_ratio"]
        add("background", bg, _status(bg, warn_high=t.background_warn),
            "Background interference is low.", "Much of the frame is not skin. Crop closer to the lesion.")

    if segmentation is not None:
        frac = float(segmentation.get("area_fraction", 0.0))
        if not segmentation.get("confident", False) or frac <= 0:
            add("lesion_visibility", frac, "warn", "", "A lesion could not be located confidently. Centre the lesion and keep the frame uncluttered.")
        else:
            st = _status(frac, t.lesion_area_min_fail, t.lesion_area_min_warn, t.lesion_area_max_warn)
            add("lesion_visibility", frac, st, "Lesion is clearly visible.",
                "Lesion appears very small or fills the whole frame. Adjust distance.")
            dE = float(segmentation.get("contrast_delta_e", 0.0))
            add("lesion_contrast", dE, "warn" if dE < t.lesion_contrast_warn else "pass",
                "Lesion contrasts with surrounding skin.", "Lesion has low contrast against surrounding skin.")

    fails = [c for c in checks if c["status"] == "fail"]
    warns = [c for c in checks if c["status"] == "warn"]
    score = max(0, 100 - 30 * len(fails) - 10 * len(warns))
    overall = "poor" if fails else ("acceptable" if warns else "good")
    return {
        "overall": overall,
        "score": score,
        "checks": checks,
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
        "reasons": [c["message"] for c in fails + warns],
        "thresholds": asdict(t),
    }
