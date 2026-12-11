"""Report export: PDF (reportlab), JSON, CSV. Every report carries the non-diagnostic disclaimer."""
import csv
import io
import json
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ..models import Analysis, Case
from .storage import get_storage

DISCLAIMER = ("This report is an AI-assisted analysis produced by a screening/research decision-support system. "
              "It is NOT a standalone medical diagnosis. Consult a qualified healthcare professional.")


def report_dict(a: Analysis, case: Case) -> dict:
    return {
        "disclaimer": DISCLAIMER,
        "case_id": case.case_code, "analysis_id": a.id, "image_id": a.image_id,
        "analysis_date": a.created_at.isoformat(), "capture_date": a.capture_date.isoformat() if a.capture_date else None,
        "image": {"filename": a.original_filename, "width": a.image_width, "height": a.image_height, "bytes": a.image_bytes,
                  "source": a.image_source, "body_location": a.body_location},
        "image_quality": {"overall": a.quality.get("overall"), "score": a.quality.get("score"), "reasons": a.quality.get("reasons", []),
                          "overridden_by_clinician": a.quality_overridden},
        "detected_lesion": {k: a.lesion.get(k) for k in ("method", "confident", "n_lesions", "area_fraction", "bboxes")},
        "predicted_condition": a.predicted_label, "confidence": a.confidence, "top_n_predictions": a.top_n,
        "uncertainty": a.uncertainty, "risk_category": a.risk.get("category"), "risk_supported": a.risk.get("supported"),
        "risk_notes": a.risk.get("reasons", []), "recommendation": a.risk.get("recommendation"),
        "explainability": a.explainability, "model_version": a.model_label, "analysis_status": a.status,
        "clinician_review": {"status": a.review_status, "label": a.clinician_label, "comment": a.review_comment},
        "summary": summary_text(a),
    }


def summary_text(a: Analysis) -> str:
    if a.status != "completed" or not a.predicted_label:
        return "No model prediction was produced for this image (no active trained model or inference failed)."
    s = f"The model's top-ranked category is '{a.predicted_label}' with calibrated confidence {a.confidence:.0%}."
    if a.risk.get("requires_review"):
        s += " Confidence is below the project threshold; clinical review is recommended."
    return s + " This is not a diagnosis."


def to_json(a, case) -> bytes:
    return json.dumps(report_dict(a, case), indent=2, default=str).encode()


def to_csv(a, case) -> bytes:
    d = report_dict(a, case)
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["field", "value"])
    flat = {"case_id": d["case_id"], "analysis_id": d["analysis_id"], "analysis_date": d["analysis_date"],
            "image_quality": d["image_quality"]["overall"], "quality_score": d["image_quality"]["score"],
            "lesions_detected": d["detected_lesion"]["n_lesions"], "predicted_condition": d["predicted_condition"],
            "confidence": d["confidence"], "risk_category": d["risk_category"], "model_version": d["model_version"],
            "clinician_review_status": d["clinician_review"]["status"], "disclaimer": DISCLAIMER}
    for k, v in flat.items(): w.writerow([k, v])
    for i, t in enumerate(d["top_n_predictions"], 1): w.writerow([f"top{i}", f"{t['label']} ({t['probability']:.4f})"])
    return buf.getvalue().encode()


def to_pdf(a: Analysis, case: Case) -> bytes:
    d = report_dict(a, case)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"DermAI report {case.case_code}")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=18, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    small = ParagraphStyle("small", parent=ss["BodyText"], fontSize=8.5, textColor=colors.HexColor("#444444"))
    box = ParagraphStyle("box", parent=ss["BodyText"], fontSize=9, backColor=colors.HexColor("#FFF4DB"), borderPadding=6, spaceAfter=8)
    el = [Paragraph("DermAI analysis report", h1),
          Paragraph(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}", small), Spacer(1, 6),
          Paragraph(f"<b>{DISCLAIMER}</b>", box)]

    def table(rows):
        t = Table(rows, colWidths=[48 * mm, 120 * mm])
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#555555")),
                               ("LINEBELOW", (0, 0), (-1, -1), .25, colors.HexColor("#CCCCCC"))]))
        return t
    el += [Paragraph("Case and image", h2), table([
        ["Case ID", case.case_code], ["Analysis ID", a.id], ["Analysis date", f"{a.created_at:%Y-%m-%d %H:%M UTC}"],
        ["Image", f"{a.original_filename} ({a.image_width}x{a.image_height}px, {a.image_bytes // 1024} KB)"],
        ["Source / body location", f"{a.image_source} / {a.body_location or 'not recorded'}"], ["Model version", a.model_label or "none"]])]
    q = d["image_quality"]
    el += [Paragraph("Image quality", h2), table([["Result", f"{str(q['overall']).title()} (score {q['score']})"],
                                                  ["Notes", "; ".join(q["reasons"]) or "No issues detected"]])]
    l = d["detected_lesion"]
    el += [Paragraph("Detected lesion", h2), table([["Lesions located", str(l["n_lesions"])], ["Method", str(l["method"])],
                                                    ["Area fraction", f"{(l['area_fraction'] or 0):.1%}"]])]
    rows = [["Predicted category", a.predicted_label or "No prediction"], ["Confidence", f"{a.confidence:.1%}" if a.confidence is not None else "n/a"]]
    for i, t in enumerate(a.top_n, 1): rows.append([f"Top-{i}", f"{t['label']}  ({t['probability']:.1%})"])
    rows += [["Risk category", a.risk.get("category") or "Not supported by dataset/protocol"], ["Notes", "; ".join(a.risk.get("reasons", []))]]
    el += [Paragraph("Prediction", h2), table(rows), Spacer(1, 4), Paragraph(d["summary"], ss["BodyText"]),
           Paragraph(a.risk.get("recommendation", ""), small)]

    st = get_storage(); imgs = []
    for key in ("original", "overlay", "gradcam"):
        if key in a.artifacts:
            try: imgs.append(RLImage(io.BytesIO(st.read(a.artifacts[key])), width=55 * mm, height=55 * mm, kind="proportional"))
            except Exception: pass
    if imgs:
        el += [Paragraph("Visual explanation (original | lesion boundary | Grad-CAM)", h2), Table([imgs]),
               Paragraph("Heat-maps show regions that influenced the model; they are not proof of clinical correctness.", small)]
    if a.review_status != "pending":
        el += [Paragraph("Clinician review", h2), table([["Status", a.review_status], ["Clinician label", a.clinician_label or "-"], ["Comment", a.review_comment or "-"]])]
    doc.build(el)
    return buf.getvalue()
