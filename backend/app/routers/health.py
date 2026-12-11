from fastapi import APIRouter, Depends, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text
from sqlalchemy.orm import Session

from ..database import get_db
from ..services import model_registry

router = APIRouter(tags=["health"])


@router.get("/api/health")
def live():
    return {"status": "ok"}


@router.get("/api/health/ready")
def ready(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(503, "database unavailable")
    mv = model_registry.active_model(db)
    return {"status": "ready", "active_model": mv.version if mv else None, "pytorch_available": model_registry.torch_available()}


@router.get("/metrics", include_in_schema=False)
def metrics():
    # Prometheus scrape endpoint. Do not expose publicly: restrict at the network/ingress layer.
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
