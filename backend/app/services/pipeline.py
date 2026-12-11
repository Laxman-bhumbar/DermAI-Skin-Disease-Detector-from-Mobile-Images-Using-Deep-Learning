"""Analysis pipeline: validate -> quality -> lesion segmentation -> preprocess -> classify -> explain -> risk."""
import io
import time
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from dermai_ml.preprocessing import PreprocessConfig, encode_image, load_image_rgb, preprocess_image
from dermai_ml.quality import assess_quality
from dermai_ml.risk import assess_risk, load_protocol
from dermai_ml.segmentation import lesion_contours, overlay_mask, segment_lesion

from ..config import get_settings
from ..models import Analysis, Case, User
from ..observability import ANALYSES, INFERENCE_SECONDS, PIPELINE_SECONDS, QUALITY_REJECTIONS
from . import model_registry
from .audit import audit
from .notify import notify, notify_clinicians
from .storage import get_storage

ALLOWED_FORMATS = {"JPEG", "PNG", "MPO", "WEBP"}


class PoorQuality(Exception):
    def __init__(self, quality: dict, lesion: dict):
        self.quality, self.lesion = quality, lesion


def validate_and_decode(filename: str, data: bytes) -> np.ndarray:
    """Format, file-size, completeness and resolution validation (PDF section 3)."""
    s = get_settings()
    if not data:
        raise HTTPException(400, "Empty file.")
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {s.max_upload_mb} MB limit.")
    ext = (filename.rsplit(".", 1)[-1] if "." in filename else "").lower()
    if ext not in s.ext_list:
        raise HTTPException(415, f"Unsupported file type '.{ext}'. Allowed: {', '.join(s.ext_list)}.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            im.load()  # raises on truncated / incomplete files (image completeness validation)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        raise HTTPException(422, f"Image is corrupt or incomplete: {e}")
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(415, f"Unsupported image format {fmt}.")
    rgb = load_image_rgb(data)
    if min(rgb.shape[:2]) < s.min_image_side:
        raise HTTPException(422, f"Image too small ({rgb.shape[1]}x{rgb.shape[0]}); minimum side is {s.min_image_side}px.")
    return rgb


def _seg_payload(seg: dict) -> dict:
    return {k: v for k, v in seg.items() if k != "mask"} | {"contours": lesion_contours(seg["mask"]) if seg["mask"].any() else []}


def run_segmentation(rgb: np.ndarray) -> dict:
    s = get_settings()
    if s.seg_model_path and s.seg_model_path.exists() and model_registry.torch_available():
        try:
            import torch
            from dermai_ml.unet import UNet, predict_mask
            net = UNet(); net.load_state_dict(torch.load(s.seg_model_path, map_location="cpu"))
            mask = predict_mask(net, rgb)
            if mask.any():
                n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
                boxes = [[int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])] for i in range(1, n) if stats[i, 4] > 0.005 * mask.size][:5]
                return {"method": "unet", "confident": bool(boxes), "n_lesions": len(boxes), "area_fraction": float((mask > 0).mean()),
                        "bboxes": boxes, "contrast_delta_e": 0.0, "mask": mask}
        except Exception:
            pass  # fall through to classical
    return segment_lesion(rgb)


def precheck(filename: str, data: bytes) -> dict:
    """Quality pre-check used by the capture screen (nothing is stored)."""
    rgb = validate_and_decode(filename, data)
    seg = run_segmentation(rgb)
    q = assess_quality(rgb, seg, check_background=get_settings().quality_check_background)
    return {"quality": q, "lesion": _seg_payload(seg), "width": rgb.shape[1], "height": rgb.shape[0]}


def create_analysis(db: Session, case: Case, user: User, filename: str, data: bytes, *, capture_date: Optional[datetime],
                    body_location: str, image_source: str, override_quality: bool = False, request=None) -> Analysis:
    t_all = time.perf_counter()
    s = get_settings()
    rgb = validate_and_decode(filename, data)
    seg = run_segmentation(rgb)
    quality = assess_quality(rgb, seg, check_background=s.quality_check_background)
    lesion = _seg_payload(seg)
    if quality["overall"] == "poor" and not override_quality:
        QUALITY_REJECTIONS.inc()
        notify(db, user.id, "poor_image_quality", "Image quality too low", "; ".join(quality["reasons"][:3]), "low", case_id=case.id)
        audit(db, "analysis.rejected_quality", user.id, case.id, {"reasons": quality["reasons"]}, request, commit=False)
        db.commit()
        raise PoorQuality(quality, lesion)

    mv = model_registry.active_model(db)
    bbox = seg["bboxes"][0] if seg["bboxes"] else None
    cfg = PreprocessConfig()
    result, status, inference_ms = None, "no_model", None
    pre_img = None
    if mv and model_registry.torch_available():
        try:
            pred = model_registry.get_predictor(mv)
            t0 = time.perf_counter()
            result = pred.predict(rgb, bbox, topn=s.top_n, explain=True, lesion_mask=seg["mask"] if seg["mask"].any() else None)
            inference_ms = (time.perf_counter() - t0) * 1000
            INFERENCE_SECONDS.observe(inference_ms / 1000)
            status, pre_img = "completed", result["preprocessed"]
        except Exception as e:
            status = "failed"; audit(db, "inference.error", user.id, mv.id, {"error": str(e)[:300]}, request, commit=False)
    if pre_img is None:
        pre_img, _ = preprocess_image(rgb, cfg, bbox)

    label = result["label"] if result else None
    conf = result["confidence"] if result else None
    risk = assess_risk(label, conf, quality["overall"], load_protocol(s.risk_protocol_path))

    a = Analysis(case_id=case.id, requested_by=user.id, capture_date=capture_date, body_location=body_location[:100],
                 image_source=image_source, original_filename=filename[:255], image_width=rgb.shape[1], image_height=rgb.shape[0],
                 image_bytes=len(data), status=status, quality=quality, quality_overridden=override_quality and quality["overall"] == "poor",
                 lesion=lesion, model_version_id=mv.id if mv else None, model_label=f"{mv.version} ({mv.arch or mv.kind})" if mv else "",
                 predicted_label=label, confidence=conf, top_n=result["top_n"] if result else [],
                 uncertainty=result["uncertainty"] if result else {}, risk=risk, inference_ms=inference_ms,
                 explainability=({"model": result.get("explanation_model"), "lesion_overlap_top20": result.get("lesion_overlap_top20"),
                                  "methods": list(result["explanations"])} if result else {}))
    db.add(a); db.flush()

    st = get_storage(); base = f"cases/{case.id}/{a.id}"
    arts = {"original": f"{base}/original.jpg", "processed": f"{base}/processed.jpg", "mask": f"{base}/mask.png", "overlay": f"{base}/overlay.jpg"}
    st.save(arts["original"], encode_image(rgb, "JPEG", 95))  # re-encoded: EXIF (incl. GPS) is stripped
    st.save(arts["processed"], encode_image(pre_img, "JPEG", 92))
    st.save(arts["mask"], encode_image(seg["mask"] if seg["mask"].any() else np.zeros(rgb.shape[:2], np.uint8), "PNG"))
    st.save(arts["overlay"], encode_image(overlay_mask(rgb, seg["mask"]), "JPEG", 90))
    if result:
        for k, img in result["explanations"].items():
            arts[k] = f"{base}/{k}.jpg"; st.save(arts[k], encode_image(img, "JPEG", 90))
    a.artifacts = arts

    ANALYSES.labels(status=status, quality=quality["overall"]).inc()
    PIPELINE_SECONDS.observe(time.perf_counter() - t_all)
    _notifications(db, a, case, quality, risk)
    audit(db, "analysis.create", user.id, a.id, {"case": case.id, "status": status, "quality": quality["overall"]}, request, commit=False)
    db.commit()
    return a


def _notifications(db, a, case, quality, risk):
    link = dict(case_id=case.id, analysis_id=a.id)
    owner = case.owner_id
    notify(db, owner, "analysis_completed", "Analysis completed" if a.status == "completed" else "Analysis saved (no model prediction)",
           f"Case {case.case_code}. AI-assisted result; not a diagnosis.", "informational", **link)
    if quality["overall"] == "acceptable":
        notify(db, owner, "poor_image_quality", "Image quality is only acceptable", "; ".join(quality["reasons"][:2]), "low", **link)
    if a.status == "completed" and risk.get("requires_review"):
        notify(db, owner, "low_confidence", "Low-confidence prediction", "Clinical review recommended before relying on this result.", "medium", **link)
        notify_clinicians(db, kind="review_recommended", title=f"Clinical review recommended: case {case.case_code}",
                          message="Low-confidence AI result.", level="medium", **link)
    if risk.get("supported") and risk.get("category") == "High Risk":
        notify(db, owner, "high_risk", "Clinical review recommended", "The configured protocol flags this result for professional evaluation.", "high", **link)
        notify_clinicians(db, kind="high_risk", title=f"High-risk flag (protocol): case {case.case_code}", message="", level="high", **link)
