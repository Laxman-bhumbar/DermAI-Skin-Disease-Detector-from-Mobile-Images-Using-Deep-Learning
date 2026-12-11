"""Measure the image-quality module on REAL dataset images with SYNTHETIC degradations (blur, darkening,
overexposure). Reports how often clean images are accepted and degraded ones are flagged, so thresholds
in QualityThresholds can be tuned. This is a proxy for mobile-capture problems, not a field study.
  python -m dermai_ml.evaluate_quality --n 200"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config
from .preprocessing import load_image_rgb
from .quality import assess_quality
from .segmentation import segment_lesion

DEGRADE = {
    "blur_sigma3": lambda im: cv2.GaussianBlur(im, (0, 0), 3),
    "blur_sigma8": lambda im: cv2.GaussianBlur(im, (0, 0), 8),
    "motion_blur": lambda im: cv2.filter2D(im, -1, np.eye(21, dtype=np.float32)[::-1] / 21),
    "dark_x0.25": lambda im: (im * 0.25).astype(np.uint8),
    "dark_x0.10": lambda im: (im * 0.10).astype(np.uint8),
    "overexposed": lambda im: np.clip(im.astype(np.int32) * 1.9 + 60, 0, 255).astype(np.uint8),
    "low_res_96px": lambda im: cv2.resize(cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA), (im.shape[1], im.shape[0])),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(config.PROCESSED_DIR / "manifest.csv"))
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(config.ARTIFACT_DIR / "quality_eval.json"))
    a = ap.parse_args(argv)
    manifest = Path(a.manifest); df = pd.read_csv(manifest).sample(frac=1, random_state=a.seed).head(a.n)
    res = {"clean": {"good": 0, "acceptable": 0, "poor": 0}}
    res.update({k: {"good": 0, "acceptable": 0, "poor": 0} for k in DEGRADE})
    for rel in df["image_path"]:
        rgb = load_image_rgb(manifest.parent / rel)
        for name, im in [("clean", rgb)] + [(k, f(rgb)) for k, f in DEGRADE.items()]:
            res[name][assess_quality(im, segment_lesion(im))["overall"]] += 1
    n = len(df)
    summary = {"n_images": n, "outcomes": res,
               "clean_poor_rate(false rejection)": res["clean"]["poor"] / n,
               "degraded_flagged_rate(poor or acceptable)": {k: (res[k]["poor"] + res[k]["acceptable"]) / n for k in DEGRADE},
               "degraded_rejected_rate(poor)": {k: res[k]["poor"] / n for k in DEGRADE}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
