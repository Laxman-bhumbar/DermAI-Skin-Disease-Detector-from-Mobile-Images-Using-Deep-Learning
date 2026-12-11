"""Risk / review categorisation (PDF section 8).

The PDF forbids inventing clinical thresholds. Therefore:
  * class -> risk mapping is read from a *project-defined protocol file* (ml/config/risk_protocol.json).
    It ships DISABLED and EMPTY. `prepare_dataset.py` writes a template listing the real dataset classes
    with null risk values; a clinician/supervisor must fill it in and set "enabled": true.
  * "Requires Clinical Review" is a workflow flag driven by a configurable confidence threshold and image
    quality, not a clinical severity claim.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

RISK_LEVELS = ("Low Risk", "Moderate Risk", "High Risk", "Requires Clinical Review")
RECOMMENDATION = ("This is an AI-assisted analysis, not a diagnosis. Please have any skin change evaluated by a "
                  "qualified healthcare professional.")


def load_protocol(path: Optional[str | Path]) -> dict:
    if path and Path(path).exists():
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"enabled": False, "class_risk": {}, "low_confidence_threshold": 0.5}


def assess_risk(label: Optional[str], confidence: Optional[float], quality_overall: str, protocol: dict) -> dict:
    thr = float(protocol.get("low_confidence_threshold", 0.5))
    reasons = []
    review = False
    if label is None:
        return {"category": None, "supported": False, "requires_review": True,
                "reasons": ["No trained model is active, so no prediction was made."], "recommendation": RECOMMENDATION,
                "protocol": protocol.get("name")}
    if confidence is not None and confidence < thr:
        review = True
        reasons.append(f"Model confidence {confidence:.2f} is below the project-defined threshold {thr:.2f}.")
    if quality_overall == "acceptable":
        reasons.append("Image quality was only acceptable; interpret with extra caution.")
    mapped = None
    if protocol.get("enabled"):
        mapped = protocol.get("class_risk", {}).get(label)
        if mapped is not None and mapped not in RISK_LEVELS:
            mapped = None
    category = "Requires Clinical Review" if review else mapped
    supported = bool(protocol.get("enabled")) and mapped is not None
    if not supported and not review:
        reasons.append("Risk categories are not supported for this class/dataset (no validated protocol configured).")
    return {"category": category, "supported": supported, "requires_review": review, "reasons": reasons,
            "recommendation": RECOMMENDATION, "protocol": protocol.get("name")}
