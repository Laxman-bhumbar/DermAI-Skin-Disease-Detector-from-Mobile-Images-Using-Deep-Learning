"""Role-specific dashboards (PDF section 13). Researchers only ever receive de-identified aggregates."""
from collections import Counter
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import STAFF, get_current_user, require_roles
from ..models import Analysis, AuditLog, Case, ModelVersion, Notification, Role, User
from ..routers.cases import summary
from ..services import model_registry

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


def _agg(rows: list[Analysis]) -> dict:
    done = [a for a in rows if a.predicted_label]
    confs = [a.confidence for a in done if a.confidence is not None]
    return {"disease_distribution": dict(Counter(a.predicted_label for a in done)),
            "quality_distribution": dict(Counter(a.quality.get("overall", "?") for a in rows)),
            "mean_confidence": sum(confs) / len(confs) if confs else None,
            "confidence_histogram": [sum(1 for c in confs if i / 10 <= c < (i + 1) / 10 or (i == 9 and c == 1.0)) for i in range(10)],
            "status_distribution": dict(Counter(a.status for a in rows))}


@router.get("/user")
def user_dashboard(db: Session = Depends(get_db), user: User = Depends(require_roles(Role.patient.value, Role.clinician.value))):
    st = select(Analysis, Case.case_code).join(Case, Case.id == Analysis.case_id).order_by(Analysis.created_at.desc())
    if user.role not in STAFF:
        st = st.where(Case.owner_id == user.id)
    pairs = db.execute(st.limit(500)).all()
    rows = [a for a, _ in pairs]
    unread = db.scalar(select(func.count()).select_from(Notification).where(Notification.user_id == user.id, Notification.read == False))  # noqa: E712
    ncases = db.scalar(select(func.count()).select_from(Case).where(Case.owner_id == user.id)) if user.role not in STAFF else db.scalar(select(func.count()).select_from(Case))
    return {"cases": ncases, "analyses": len(rows), "unread_notifications": unread,
            "recent": [summary(a, code) for a, code in pairs[:8]],
            "history": [{"date": a.created_at.date().isoformat(), "label": a.predicted_label, "confidence": a.confidence} for a in reversed(rows[:60])],
            **_agg(rows)}


@router.get("/clinician")
def clinician_dashboard(db: Session = Depends(get_db), _=Depends(require_roles(Role.clinician.value))):
    pairs = db.execute(select(Analysis, Case.case_code).join(Case, Case.id == Analysis.case_id).order_by(Analysis.created_at.desc()).limit(1000)).all()
    rows = [a for a, _ in pairs]
    needs = [(a, c) for a, c in pairs if a.review_status == "pending" and (a.risk or {}).get("requires_review")]
    mv = model_registry.active_model(db)
    return {"total_cases": db.scalar(select(func.count()).select_from(Case)), "total_analyses": len(rows),
            "cases_requiring_review": len(needs), "review_queue": [summary(a, c) for a, c in needs[:15]],
            "recent_cases": [summary(a, c) for a, c in pairs[:10]],
            "reviewed": dict(Counter(a.review_status for a in rows)),
            "active_model": {"version": mv.version, "arch": mv.arch, "metrics": mv.metrics} if mv else None, **_agg(rows)}


@router.get("/research")
def research_dashboard(db: Session = Depends(get_db), _=Depends(require_roles(Role.researcher.value))):
    """De-identified aggregates only: no case codes, notes, images, user ids or free text."""
    rows = db.scalars(select(Analysis)).all()
    ages = Counter()
    for c in db.scalars(select(Case)):
        if c.age is not None:
            ages[f"{(c.age // 10) * 10}-{(c.age // 10) * 10 + 9}"] += 1
    by_month = Counter(a.created_at.strftime("%Y-%m") for a in rows)
    loc = Counter(a.body_location or "unspecified" for a in rows)
    return {"n_analyses": len(rows), "age_bands": dict(ages), "analyses_by_month": dict(sorted(by_month.items())),
            "body_location": dict(loc), "review_agreement": dict(Counter(a.review_status for a in rows)), **_agg(rows)}


@router.get("/ml")
def ml_dashboard(db: Session = Depends(get_db), _=Depends(require_roles(Role.ml_engineer.value))):
    mods = db.scalars(select(ModelVersion).order_by(ModelVersion.registered_at)).all()
    lat = [a.inference_ms for a in db.scalars(select(Analysis).where(Analysis.inference_ms != None)) if a.inference_ms]  # noqa: E711
    lat.sort()
    return {"models": [{"id": m.id, "version": m.version, "arch": m.arch or m.kind, "is_active": m.is_active, **m.metrics} for m in mods],
            "pytorch_available": model_registry.torch_available(),
            "inference_ms": {"count": len(lat), "median": lat[len(lat) // 2] if lat else None, "p95": lat[int(len(lat) * .95) - 1] if len(lat) > 1 else (lat[0] if lat else None)}}


@router.get("/admin")
def admin_dashboard(db: Session = Depends(get_db), _=Depends(require_roles())):
    now = datetime.now(timezone.utc)
    users = db.scalars(select(User)).all()
    rows = db.scalars(select(Analysis)).all()
    models = Counter(a.model_label or "none" for a in rows)
    since = now - timedelta(days=14)
    activity = Counter(l.at.date().isoformat() for l in db.scalars(select(AuditLog).where(AuditLog.at >= since)))
    return {"registered_users": len(users), "users_by_role": dict(Counter(u.role for u in users)),
            "total_analyses": len(rows), "model_usage": dict(models),
            "system_activity_14d": dict(sorted(activity.items())),
            "failed_logins_24h": db.scalar(select(func.count()).select_from(AuditLog).where(AuditLog.action == "auth.login_failed", AuditLog.at >= now - timedelta(hours=24))),
            **_agg(rows)}
