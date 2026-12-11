from fastapi import Request
from sqlalchemy.orm import Session

from ..models import AuditLog


def client_ip(request: Request | None) -> str:
    if request is None or request.client is None:
        return ""
    return request.client.host


def audit(db: Session, action: str, user_id: str | None = None, resource: str = "", detail: dict | None = None,
          request: Request | None = None, commit: bool = True) -> None:
    db.add(AuditLog(user_id=user_id, action=action, resource=resource, detail=detail or {}, ip=client_ip(request)))
    if commit:
        db.commit()
