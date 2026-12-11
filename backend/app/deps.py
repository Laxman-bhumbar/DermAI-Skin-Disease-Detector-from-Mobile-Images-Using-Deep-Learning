from datetime import datetime, timezone

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError
from sqlalchemy.orm import Session

from .database import get_db
from .models import Case, Role, User, UserSession
from .security import decode_access_token

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token")
STAFF = (Role.clinician.value, Role.admin.value)


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    err = HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired credentials", headers={"WWW-Authenticate": "Bearer"})
    try:
        p = decode_access_token(token)
    except JWTError:
        raise err
    user = db.get(User, p.get("sub"))
    sess = db.get(UserSession, p.get("sid")) if p.get("sid") else None
    if not user or not user.is_active or not sess or sess.revoked:
        raise err
    exp = sess.expires_at if sess.expires_at.tzinfo else sess.expires_at.replace(tzinfo=timezone.utc)
    if exp < datetime.now(timezone.utc):
        raise err
    return user


def require_roles(*roles: str):
    def dep(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles and user.role != Role.admin.value:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Your role does not allow this action")
        return user
    return dep


def get_case_for_user(db: Session, case_id: str, user: User) -> Case:
    case = db.get(Case, case_id)
    if not case:
        raise HTTPException(404, "Case not found")
    if user.role in STAFF or case.owner_id == user.id:
        return case
    # 404 (not 403) for other people's cases so IDs cannot be probed
    raise HTTPException(404, "Case not found")
