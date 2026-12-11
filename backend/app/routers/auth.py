import secrets
from datetime import datetime, timedelta, timezone

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.security import OAuth2PasswordRequestForm
from jose import JWTError, jwt
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database import get_db
from ..deps import get_current_user
from ..models import Role, User, UserSession
from ..observability import LOGINS
from ..schemas import LoginIn, PasswordChange, ProfileUpdate, RefreshIn, RegisterIn, TokenOut, UserOut
from ..security import (ALGO, create_access_token, hash_password, hash_refresh, new_refresh_token, password_problems,
                        verify_password)
from ..services.audit import audit, client_ip

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _utc(dt):
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _issue(db: Session, user: User, request: Request) -> TokenOut:
    s = get_settings()
    raw, h = new_refresh_token()
    sess = UserSession(user_id=user.id, refresh_hash=h, user_agent=(request.headers.get("user-agent") or "")[:300],
                       ip=client_ip(request), expires_at=datetime.now(timezone.utc) + timedelta(days=s.refresh_token_days))
    db.add(sess); user.last_login = datetime.now(timezone.utc); db.commit()
    return TokenOut(access_token=create_access_token(user.id, user.role, sess.id), refresh_token=raw, user=UserOut.model_validate(user))


def _authenticate(db: Session, email: str, password: str, request: Request) -> User:
    s = get_settings()
    user = db.scalar(select(User).where(User.email == email.lower()))
    bad = HTTPException(401, "Incorrect email or password")
    if user and user.locked_until and _utc(user.locked_until) > datetime.now(timezone.utc):
        audit(db, "auth.login_locked", user.id, request=request); LOGINS.labels("locked").inc()
        raise HTTPException(429, "Account temporarily locked after repeated failed logins. Try again later.")
    if not user or not verify_password(password, user.password_hash):
        if user:
            user.failed_logins += 1
            if user.failed_logins >= s.max_failed_logins:
                user.locked_until = datetime.now(timezone.utc) + timedelta(minutes=s.lockout_minutes); user.failed_logins = 0
            db.commit()
        audit(db, "auth.login_failed", user.id if user else None, email.lower()[:100], request=request); LOGINS.labels("failed").inc()
        raise bad
    if not user.is_active:
        raise HTTPException(403, "Account disabled")
    user.failed_logins = 0; user.locked_until = None
    audit(db, "auth.login", user.id, request=request, commit=False); LOGINS.labels("ok").inc()
    return user


@router.post("/register", response_model=TokenOut, status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    probs = password_problems(body.password)
    if probs:
        raise HTTPException(422, "Password needs " + ", ".join(probs))
    if db.scalar(select(User).where(User.email == body.email.lower())):
        raise HTTPException(409, "An account with this email already exists")
    user = User(email=body.email.lower(), full_name=body.full_name, password_hash=hash_password(body.password),
                role=Role.patient.value, requested_role=None if body.requested_role == Role.patient.value else body.requested_role)
    db.add(user); db.commit()
    audit(db, "auth.register", user.id, request=request, detail={"requested_role": body.requested_role, "assigned_role": user.role})
    return _issue(db, user, request)


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    return _issue(db, _authenticate(db, body.email, body.password, request), request)


@router.post("/token", response_model=TokenOut, summary="OAuth2 password flow (used by Swagger UI 'Authorize')")
def token(form: OAuth2PasswordRequestForm = Depends(), request: Request = None, db: Session = Depends(get_db)):
    return _issue(db, _authenticate(db, form.username, form.password, request), request)


@router.post("/refresh", response_model=TokenOut)
def refresh(body: RefreshIn, request: Request, db: Session = Depends(get_db)):
    sess = db.scalar(select(UserSession).where(UserSession.refresh_hash == hash_refresh(body.refresh_token)))
    if not sess or sess.revoked or _utc(sess.expires_at) < datetime.now(timezone.utc):
        raise HTTPException(401, "Refresh token invalid or expired")
    user = db.get(User, sess.user_id)
    if not user or not user.is_active:
        raise HTTPException(401, "Account unavailable")
    sess.revoked = True  # rotation: each refresh token is single-use
    db.commit()
    return _issue(db, user, request)


@router.post("/logout", status_code=204)
def logout(body: RefreshIn, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    sess = db.scalar(select(UserSession).where(UserSession.refresh_hash == hash_refresh(body.refresh_token), UserSession.user_id == user.id))
    if sess:
        sess.revoked = True; db.commit()
    audit(db, "auth.logout", user.id, request=request)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user


@router.patch("/me", response_model=UserOut)
def update_me(body: ProfileUpdate, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if body.full_name is not None: user.full_name = body.full_name
    if body.notify_email is not None: user.notify_email = body.notify_email
    db.commit(); audit(db, "profile.update", user.id, request=request)
    return user


@router.post("/change-password", status_code=204)
def change_password(body: PasswordChange, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(400, "Current password is incorrect")
    probs = password_problems(body.new_password)
    if probs:
        raise HTTPException(422, "Password needs " + ", ".join(probs))
    user.password_hash = hash_password(body.new_password)
    for s in db.scalars(select(UserSession).where(UserSession.user_id == user.id)):
        s.revoked = True  # sign out everywhere
    db.commit(); audit(db, "auth.password_change", user.id, request=request)


@router.get("/sessions")
def sessions(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    rows = db.scalars(select(UserSession).where(UserSession.user_id == user.id, UserSession.revoked == False)  # noqa: E712
                      .order_by(UserSession.created_at.desc())).all()
    return [{"id": s.id, "created_at": s.created_at, "ip": s.ip, "user_agent": s.user_agent} for s in rows if _utc(s.expires_at) > datetime.now(timezone.utc)]


@router.delete("/sessions/{sid}", status_code=204)
def revoke_session(sid: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    s = db.get(UserSession, sid)
    if not s or s.user_id != user.id:
        raise HTTPException(404, "Session not found")
    s.revoked = True; db.commit()


# ---- Optional external OAuth2 (Google, authorization-code flow). Disabled unless client id/secret are configured.
# NOTE: written to Google's documented endpoints but not exercised in this repo's automated tests.
@router.get("/oauth/google/login")
def google_login():
    s = get_settings()
    if not (s.google_client_id and s.google_client_secret):
        raise HTTPException(501, "Google sign-in is not configured (set GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET)")
    state = jwt.encode({"n": secrets.token_urlsafe(8), "exp": datetime.now(timezone.utc) + timedelta(minutes=10)}, s.secret_key, algorithm=ALGO)
    q = httpx.QueryParams({"client_id": s.google_client_id, "redirect_uri": f"{s.oauth_redirect_base}/api/auth/oauth/google/callback",
                           "response_type": "code", "scope": "openid email profile", "state": state})
    return RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{q}")


@router.get("/oauth/google/callback")
def google_callback(code: str, state: str, request: Request, db: Session = Depends(get_db)):
    s = get_settings()
    try:
        jwt.decode(state, s.secret_key, algorithms=[ALGO])
    except JWTError:
        raise HTTPException(400, "Invalid OAuth state")
    with httpx.Client(timeout=10) as c:
        tok = c.post("https://oauth2.googleapis.com/token", data={
            "code": code, "client_id": s.google_client_id, "client_secret": s.google_client_secret,
            "redirect_uri": f"{s.oauth_redirect_base}/api/auth/oauth/google/callback", "grant_type": "authorization_code"})
        if tok.status_code != 200:
            raise HTTPException(400, "Google token exchange failed")
        info = c.get("https://openidconnect.googleapis.com/v1/userinfo", headers={"Authorization": f"Bearer {tok.json()['access_token']}"}).json()
    if not info.get("email") or not info.get("email_verified"):
        raise HTTPException(400, "Google account email is not verified")
    user = db.scalar(select(User).where(User.email == info["email"].lower()))
    if not user:
        user = User(email=info["email"].lower(), full_name=info.get("name", ""), role=Role.patient.value, oauth_provider="google")
        db.add(user); db.commit()
    if not user.is_active:
        raise HTTPException(403, "Account disabled")
    out = _issue(db, user, request); audit(db, "auth.login_oauth", user.id, "google", request=request)
    return RedirectResponse(f"{s.frontend_url}/oauth#access={out.access_token}&refresh={out.refresh_token}")
