from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import STAFF, get_case_for_user, get_current_user, require_roles
from ..models import Analysis, Case, Role, User
from ..schemas import CompareIn, ReviewIn
from ..services import reports
from ..services.audit import audit
from ..services.notify import notify
from ..services.pipeline import PoorQuality, create_analysis
from ..services.storage import get_storage
from .cases import summary

router = APIRouter(prefix="/api/analyses", tags=["analyses"])
viewers = require_roles(Role.patient.value, Role.clinician.value)
MEDIA = {"original": "image/jpeg", "processed": "image/jpeg", "mask": "image/png", "overlay": "image/jpeg"}


def _get(db: Session, aid: str, user: User) -> tuple[Analysis, Case]:
    a = db.get(Analysis, aid)
    if not a:
        raise HTTPException(404, "Analysis not found")
    return a, get_case_for_user(db, a.case_id, user)


def detail(a: Analysis, c: Case) -> dict:
    d = reports.report_dict(a, c)
    d.update({"id": a.id, "case_id": c.id, "case_code": c.case_code, "created_at": a.created_at, "status": a.status,
              "quality": a.quality, "lesion": {k: v for k, v in a.lesion.items() if k != "contours"}, "lesion_contours": a.lesion.get("contours", []),
              "risk": a.risk, "artifacts": sorted(a.artifacts), "inference_ms": a.inference_ms, "review_status": a.review_status,
              "clinician_label": a.clinician_label, "review_comment": a.review_comment, "model_label": a.model_label})
    return d


@router.get("")
def list_analyses(case_id: Optional[str] = None, date_from: Optional[datetime] = None, date_to: Optional[datetime] = None,
                  label: Optional[str] = None, model: Optional[str] = None, needs_review: bool = False, limit: int = 200,
                  db: Session = Depends(get_db), user: User = Depends(viewers)):
    st = select(Analysis, Case.case_code).join(Case, Case.id == Analysis.case_id).order_by(Analysis.created_at.desc())
    if user.role not in STAFF:
        st = st.where(Case.owner_id == user.id)
    if case_id: st = st.where(Analysis.case_id == case_id)
    if date_from: st = st.where(Analysis.created_at >= date_from)
    if date_to: st = st.where(Analysis.created_at <= date_to)
    if label: st = st.where(Analysis.predicted_label == label)
    if model: st = st.where(Analysis.model_label.like(f"{model}%"))
    rows = [summary(a, code) for a, code in db.execute(st.limit(min(limit, 1000)))]
    if needs_review:
        rows = [r for r in rows if r.review_status == "pending" and r.risk_category == "Requires Clinical Review"]
    return rows


@router.get("/{aid}")
def get_analysis(aid: str, request: Request, db: Session = Depends(get_db), user: User = Depends(viewers)):
    a, c = _get(db, aid, user)
    audit(db, "analysis.view", user.id, a.id, request=request)
    return detail(a, c)


@router.get("/{aid}/artifact/{name}")
def artifact(aid: str, name: str, db: Session = Depends(get_db), user: User = Depends(viewers)):
    a, _ = _get(db, aid, user)
    key = a.artifacts.get(name)
    if not key:
        raise HTTPException(404, "Artifact not available")
    return Response(get_storage().read(key), media_type=MEDIA.get(name, "image/jpeg"), headers={"Cache-Control": "private, max-age=300"})


@router.get("/{aid}/report.{fmt}")
def report(aid: str, fmt: str, request: Request, db: Session = Depends(get_db), user: User = Depends(viewers)):
    a, c = _get(db, aid, user)
    builders = {"pdf": (reports.to_pdf, "application/pdf"), "json": (reports.to_json, "application/json"), "csv": (reports.to_csv, "text/csv")}
    if fmt not in builders:
        raise HTTPException(404, "Format must be pdf, json or csv")
    fn, mt = builders[fmt]
    audit(db, "report.export", user.id, a.id, {"format": fmt}, request)
    notify(db, user.id, "report_generated", "Report generated", f"{fmt.upper()} report for case {c.case_code}", "informational", case_id=c.id, analysis_id=a.id)
    db.commit()
    return Response(fn(a, c), media_type=mt, headers={"Content-Disposition": f'attachment; filename="dermai_{c.case_code}_{a.id[:8]}.{fmt}"'})


@router.post("/compare")
def compare(body: CompareIn, db: Session = Depends(get_db), user: User = Depends(viewers)):
    (a, ca), (b, cb) = _get(db, body.a, user), _get(db, body.b, user)
    if ca.id != cb.id:
        raise HTTPException(422, "Only analyses from the same case can be compared")
    if a.created_at > b.created_at:
        a, b = b, a
    fa, fb = a.lesion.get("area_fraction"), b.lesion.get("area_fraction")
    return {"previous": detail(a, ca), "current": detail(b, ca),
            "comparison": {"days_between": (b.created_at - a.created_at).days,
                           "prediction_changed": a.predicted_label != b.predicted_label,
                           "confidence_change": (b.confidence - a.confidence) if a.confidence is not None and b.confidence is not None else None,
                           "model_changed": a.model_label != b.model_label,
                           "lesion_area_fraction_change": (fb - fa) if fa is not None and fb is not None else None,
                           "caveat": "Lesion area fraction is relative to each photo's frame; differences in distance, angle or lighting "
                                     "between photos mean this is NOT a calibrated growth measurement."}}


@router.post("/{aid}/reanalyze", status_code=201)
def reanalyze(aid: str, request: Request, db: Session = Depends(get_db), user: User = Depends(viewers)):
    """Follow-up analysis: re-run the stored image through the CURRENTLY active model (model-version tracking)."""
    a, c = _get(db, aid, user)
    data = get_storage().read(a.artifacts["original"])
    try:
        n = create_analysis(db, c, user, a.original_filename or "image.jpg", data, capture_date=a.capture_date, body_location=a.body_location,
                            image_source=a.image_source, override_quality=True, request=request)
    except PoorQuality:
        raise HTTPException(422, "Stored image no longer passes quality checks")
    return {"id": n.id, "status": n.status}


@router.patch("/{aid}/review")
def review(aid: str, body: ReviewIn, request: Request, db: Session = Depends(get_db), user: User = Depends(require_roles(Role.clinician.value))):
    a, c = _get(db, aid, user)
    a.review_status, a.review_comment, a.reviewed_by = body.status, body.comment, user.id
    a.clinician_label = body.clinician_label or a.clinician_label
    if body.escalate:
        notify(db, c.owner_id, "clinical_review", "Clinical review: please follow up", "A clinician has asked for professional follow-up on this case.",
               "critical", case_id=c.id, analysis_id=a.id)
    elif body.status != "pending":
        notify(db, c.owner_id, "clinical_review", "A clinician reviewed your analysis", body.comment[:300], "low", case_id=c.id, analysis_id=a.id)
    audit(db, "analysis.review", user.id, a.id, {"status": body.status, "escalate": body.escalate}, request, commit=False)
    db.commit()
    return detail(a, c)
