from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database import get_db
from ..deps import require_roles
from ..models import Analysis, AuditLog, Case, ModelVersion, Role, User
from ..schemas import AdminUserCreate, AdminUserUpdate, UserOut
from ..security import hash_password, password_problems
from ..services import model_registry
from ..services.audit import audit
from ..services.storage import get_storage

router = APIRouter(prefix="/api/admin", tags=["admin"])
admin_only = require_roles()  # admin is always allowed; no other role listed
ROLES = {r.value for r in Role}
STARTED = datetime.now(timezone.utc)


@router.get("/users", response_model=list[UserOut])
def users(q: Optional[str] = None, db: Session = Depends(get_db), _=Depends(admin_only)):
    st = select(User).order_by(User.created_at.desc())
    if q:
        st = st.where(User.email.ilike(f"%{q}%"))
    return db.scalars(st.limit(500)).all()


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(body: AdminUserCreate, request: Request, db: Session = Depends(get_db), admin: User = Depends(admin_only)):
    if body.role not in ROLES:
        raise HTTPException(422, f"role must be one of {sorted(ROLES)}")
    probs = password_problems(body.password)
    if probs:
        raise HTTPException(422, "Password needs " + ", ".join(probs))
    if db.scalar(select(User).where(User.email == body.email.lower())):
        raise HTTPException(409, "Email already registered")
    u = User(email=body.email.lower(), full_name=body.full_name, role=body.role, password_hash=hash_password(body.password))
    db.add(u); db.commit(); audit(db, "admin.user_create", admin.id, u.id, {"role": body.role}, request)
    return u


@router.patch("/users/{uid}", response_model=UserOut)
def update_user(uid: str, body: AdminUserUpdate, request: Request, db: Session = Depends(get_db), admin: User = Depends(admin_only)):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "User not found")
    if body.role is not None:
        if body.role not in ROLES:
            raise HTTPException(422, f"role must be one of {sorted(ROLES)}")
        if u.id == admin.id and body.role != Role.admin.value:
            raise HTTPException(400, "You cannot remove your own admin role")
        u.role = body.role
    if body.is_active is not None:
        if u.id == admin.id and not body.is_active:
            raise HTTPException(400, "You cannot deactivate yourself")
        u.is_active = body.is_active
    db.commit(); audit(db, "admin.user_update", admin.id, u.id, body.model_dump(exclude_none=True), request)
    return u


@router.get("/audit")
def audit_logs(action: Optional[str] = None, user_id: Optional[str] = None, limit: int = 200, db: Session = Depends(get_db), _=Depends(admin_only)):
    st = select(AuditLog).order_by(AuditLog.id.desc()).limit(min(limit, 1000))
    if action: st = st.where(AuditLog.action.like(f"{action}%"))
    if user_id: st = st.where(AuditLog.user_id == user_id)
    return [{"id": a.id, "at": a.at, "user_id": a.user_id, "action": a.action, "resource": a.resource, "detail": a.detail, "ip": a.ip}
            for a in db.scalars(st)]


@router.get("/platform-health")
def platform_health(db: Session = Depends(get_db), _=Depends(admin_only)):
    s = get_settings()
    checks = {}
    try:
        db.execute(text("SELECT 1")); checks["database"] = "ok"
    except Exception as e:
        checks["database"] = f"error: {e}"
    try:
        st = get_storage(); st.save("healthcheck/ping.txt", b"ok"); st.read("healthcheck/ping.txt"); checks["storage"] = "ok"
    except Exception as e:
        checks["storage"] = f"error: {e}"
    mv = model_registry.active_model(db)
    return {"status": "ok" if all(v == "ok" for v in checks.values()) else "degraded", "checks": checks,
            "pytorch_available": model_registry.torch_available(), "active_model": mv.version if mv else None,
            "uptime_seconds": int((datetime.now(timezone.utc) - STARTED).total_seconds()), "environment": s.app_env,
            "storage_backend": s.storage_backend, "database": "sqlite" if s.database_url.startswith("sqlite") else "postgresql/other"}
