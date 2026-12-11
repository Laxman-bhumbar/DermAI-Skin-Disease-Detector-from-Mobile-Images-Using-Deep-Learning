from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_user
from ..models import Notification, User
from ..schemas import NotificationOut
from ..services.notify import check_follow_ups

router = APIRouter(prefix="/api/notifications", tags=["notifications"])


@router.get("", response_model=list[NotificationOut])
def list_notifications(unread_only: bool = False, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    check_follow_ups(db)
    st = select(Notification).where(Notification.user_id == user.id).order_by(Notification.created_at.desc()).limit(200)
    if unread_only:
        st = st.where(Notification.read == False)  # noqa: E712
    return db.scalars(st).all()


@router.get("/unread-count")
def unread(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return {"count": db.scalar(select(func.count()).select_from(Notification).where(Notification.user_id == user.id, Notification.read == False))}  # noqa: E712


@router.post("/read-all", status_code=204)
def read_all(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    db.execute(update(Notification).where(Notification.user_id == user.id).values(read=True)); db.commit()


@router.post("/{nid}/read", status_code=204)
def read_one(nid: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    n = db.get(Notification, nid)
    if not n or n.user_id != user.id:
        raise HTTPException(404, "Notification not found")
    n.read = True; db.commit()
