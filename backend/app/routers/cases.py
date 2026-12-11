import secrets
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import STAFF, get_case_for_user, get_current_user, require_roles
from ..models import Analysis, Case, ClinicalNote, Role, User
from ..schemas import AnalysisSummary, CaseIn, CaseOut, CaseUpdate, NoteIn, NoteOut
from ..services.audit import audit
from ..services.pipeline import PoorQuality, create_analysis, precheck
from ..services.storage import get_storage

router = APIRouter(prefix="/api", tags=["cases"])
case_users = require_roles(Role.patient.value, Role.clinician.value)  # admin implicitly allowed


def summary(a: Analysis, case_code: str = "") -> AnalysisSummary:
    return AnalysisSummary(id=a.id, case_id=a.case_id, case_code=case_code, created_at=a.created_at, status=a.status,
                           body_location=a.body_location, image_source=a.image_source, predicted_label=a.predicted_label,
                           confidence=a.confidence, model_label=a.model_label, quality_overall=a.quality.get("overall", ""),
                           risk_category=(a.risk or {}).get("category"), review_status=a.review_status)


def case_out(c: Case) -> CaseOut:
    latest = c.analyses[-1] if c.analyses else None
    out = CaseOut.model_validate(c)
    out.analysis_count = len(c.analyses)
    out.latest = summary(latest, c.case_code) if latest else None
    return out


def _new_code(db: Session) -> str:
    while True:
        code = f"DC-{datetime.now(timezone.utc):%y%m}-{secrets.token_hex(2).upper()}"
        if not db.scalar(select(Case.id).where(Case.case_code == code)):
            return code


@router.post("/cases", response_model=CaseOut, status_code=201)
def create_case(body: CaseIn, request: Request, db: Session = Depends(get_db), user: User = Depends(case_users)):
    c = Case(case_code=_new_code(db), owner_id=user.id, **body.model_dump())
    db.add(c); db.commit(); audit(db, "case.create", user.id, c.id, request=request)
    return case_out(c)


@router.get("/cases", response_model=list[CaseOut])
def list_cases(q: Optional[str] = None, status: Optional[str] = None, needs_review: bool = False,
               db: Session = Depends(get_db), user: User = Depends(case_users)):
    st = select(Case).order_by(Case.created_at.desc())
    if user.role not in STAFF:
        st = st.where(Case.owner_id == user.id)
    if status:
        st = st.where(Case.status == status)
    if q:
        st = st.where(or_(Case.case_code.ilike(f"%{q}%"), Case.patient_ref.ilike(f"%{q}%")))
    rows = db.scalars(st.limit(500)).all()
    if needs_review:
        rows = [c for c in rows if any(a.review_status == "pending" and (a.risk or {}).get("requires_review") for a in c.analyses)]
    return [case_out(c) for c in rows]


@router.get("/cases/{case_id}", response_model=CaseOut)
def get_case(case_id: str, request: Request, db: Session = Depends(get_db), user: User = Depends(case_users)):
    c = get_case_for_user(db, case_id, user)
    audit(db, "case.view", user.id, c.id, request=request)
    return case_out(c)


@router.patch("/cases/{case_id}", response_model=CaseOut)
def update_case(case_id: str, body: CaseUpdate, request: Request, db: Session = Depends(get_db), user: User = Depends(case_users)):
    c = get_case_for_user(db, case_id, user)
    data = body.model_dump(exclude_unset=True)
    if "status" in data and data["status"] not in ("open", "under_review", "closed"):
        raise HTTPException(422, "status must be open, under_review or closed")
    if "follow_up_date" in data:
        c.follow_up_notified = False
    for k, v in data.items():
        setattr(c, k, v)
    db.commit(); audit(db, "case.update", user.id, c.id, list(data), request)
    return case_out(c)


@router.delete("/cases/{case_id}", status_code=204)
def delete_case(case_id: str, request: Request, db: Session = Depends(get_db), user: User = Depends(case_users)):
    c = get_case_for_user(db, case_id, user)
    if c.owner_id != user.id and user.role != Role.admin.value:
        raise HTTPException(403, "Only the case owner or an administrator can delete a case")
    get_storage().delete_prefix(f"cases/{c.id}")
    db.delete(c); db.commit(); audit(db, "case.delete", user.id, case_id, request=request)


@router.get("/cases/{case_id}/notes", response_model=list[NoteOut])
def list_notes(case_id: str, db: Session = Depends(get_db), user: User = Depends(case_users)):
    c = get_case_for_user(db, case_id, user)
    return [NoteOut(id=n.id, author_id=n.author_id, text=n.text, created_at=n.created_at, author_name=n.author.full_name or n.author.email) for n in c.notes]


@router.post("/cases/{case_id}/notes", response_model=NoteOut, status_code=201)
def add_note(case_id: str, body: NoteIn, request: Request, db: Session = Depends(get_db), user: User = Depends(case_users)):
    c = get_case_for_user(db, case_id, user)
    n = ClinicalNote(case_id=c.id, author_id=user.id, text=body.text)
    db.add(n); db.commit(); audit(db, "case.note_add", user.id, c.id, request=request)
    return NoteOut(id=n.id, author_id=user.id, text=n.text, created_at=n.created_at, author_name=user.full_name or user.email)


@router.get("/cases/{case_id}/analyses", response_model=list[AnalysisSummary])
def case_analyses(case_id: str, db: Session = Depends(get_db), user: User = Depends(case_users)):
    c = get_case_for_user(db, case_id, user)
    return [summary(a, c.case_code) for a in reversed(c.analyses)]


@router.post("/quality/check")
async def quality_check(image: UploadFile = File(...), _: User = Depends(case_users)):
    """Capture-screen pre-check: nothing is stored."""
    return precheck(image.filename or "capture.jpg", await image.read())


@router.post("/cases/{case_id}/analyses", status_code=201)
async def upload_and_analyze(case_id: str, request: Request, image: UploadFile = File(...), body_location: str = Form(""),
                             image_source: str = Form("upload"), capture_date: Optional[datetime] = Form(None),
                             override_quality: bool = Form(False), db: Session = Depends(get_db), user: User = Depends(case_users)):
    c = get_case_for_user(db, case_id, user)
    if image_source not in ("camera", "gallery", "upload"):
        raise HTTPException(422, "image_source must be camera, gallery or upload")
    if override_quality and user.role not in STAFF:
        raise HTTPException(403, "Only clinicians can override the image-quality gate")
    data = await image.read()
    try:
        a = create_analysis(db, c, user, image.filename or "image.jpg", data, capture_date=capture_date, body_location=body_location,
                            image_source=image_source, override_quality=override_quality, request=request)
    except PoorQuality as e:
        return JSONResponse(status_code=422, content={"detail": "Image quality is too low for analysis. Please retake the photo.",
                                                      "code": "poor_quality", "quality": e.quality})
    return {"id": a.id, "status": a.status, "case_id": c.id}
