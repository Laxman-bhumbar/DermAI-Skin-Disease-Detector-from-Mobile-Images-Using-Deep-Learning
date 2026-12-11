"""In-app notifications (+ optional SMTP email). Wording avoids presenting AI output as a diagnosis."""
import logging
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Case, Notification, Role, User

log = logging.getLogger("dermai.notify")
LEVELS = ("informational", "low", "medium", "high", "critical")


def notify(db: Session, user_id: str, kind: str, title: str, message: str = "", level: str = "informational",
           case_id: str | None = None, analysis_id: str | None = None) -> Notification:
    assert level in LEVELS
    n = Notification(user_id=user_id, kind=kind, level=level, title=title, message=message, case_id=case_id, analysis_id=analysis_id)
    db.add(n)
    u = db.get(User, user_id)
    if u and u.notify_email:
        _send_email(u.email, title, message)
    return n


def notify_clinicians(db: Session, **kw) -> None:
    for uid in db.scalars(select(User.id).where(User.role == Role.clinician.value, User.is_active == True)):  # noqa: E712
        notify(db, uid, **kw)


def _send_email(to: str, subject: str, body: str) -> None:
    s = get_settings()
    if not s.smtp_host:
        return
    try:
        msg = EmailMessage(); msg["From"], msg["To"], msg["Subject"] = s.smtp_from, to, f"[DermAI] {subject}"
        msg.set_content(body + "\n\nAI-assisted analysis only; not a medical diagnosis.")
        with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=10) as c:
            c.starttls()
            if s.smtp_user:
                c.login(s.smtp_user, s.smtp_password or "")
            c.send_message(msg)
    except Exception as e:  # email must never break the request
        log.warning("email failed: %s", e)


def check_follow_ups(db: Session) -> int:
    """Create reminders for cases whose follow-up date has passed (called lazily and by a periodic task)."""
    now = datetime.now(timezone.utc)
    due = db.scalars(select(Case).where(Case.follow_up_date != None, Case.follow_up_notified == False)).all()  # noqa: E711,E712
    n = 0
    for c in due:
        fu = c.follow_up_date if c.follow_up_date.tzinfo else c.follow_up_date.replace(tzinfo=timezone.utc)
        if fu <= now:
            notify(db, c.owner_id, "follow_up_reminder", f"Follow-up due for case {c.case_code}",
                   "A follow-up skin image/assessment was scheduled for this case.", "low", case_id=c.id)
            c.follow_up_notified = True; n += 1
    if n:
        db.commit()
    return n
