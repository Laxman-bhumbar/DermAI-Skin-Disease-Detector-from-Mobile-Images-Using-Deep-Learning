import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_user, require_roles
from ..models import Analysis, ModelVersion, Role, User
from ..schemas import ModelOut
from ..services import model_registry
from ..services.audit import audit

router = APIRouter(prefix="/api/models", tags=["models"])
read_roles = require_roles(Role.clinician.value, Role.researcher.value, Role.ml_engineer.value)
write_roles = require_roles(Role.ml_engineer.value)


class NotesIn(BaseModel):
    notes: str


@router.get("/status")
def status(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    mv = model_registry.active_model(db)
    return {"pytorch_available": model_registry.torch_available(), "active": ModelOut.model_validate(mv) if mv else None,
            "registered": db.query(ModelVersion).count()}


@router.get("", response_model=list[ModelOut])
def list_models(db: Session = Depends(get_db), _=Depends(read_roles)):
    return db.scalars(select(ModelVersion).order_by(ModelVersion.registered_at)).all()


@router.post("/scan", response_model=list[ModelOut])
def scan(request: Request, db: Session = Depends(get_db), user: User = Depends(write_roles)):
    added = model_registry.scan_artifacts(db)
    audit(db, "model.scan", user.id, detail={"added": [m.version for m in added]}, request=request)
    return added


@router.post("/rollback", response_model=ModelOut)
def rollback(request: Request, db: Session = Depends(get_db), user: User = Depends(write_roles)):
    prev = model_registry.rollback(db)
    if not prev:
        raise HTTPException(409, "No previous model to roll back to")
    model_registry.clear_cache(); audit(db, "model.rollback", user.id, prev.id, request=request)
    return prev


@router.post("/{mid}/activate", response_model=ModelOut)
def activate(mid: str, request: Request, db: Session = Depends(get_db), user: User = Depends(write_roles)):
    mv = db.get(ModelVersion, mid)
    if not mv:
        raise HTTPException(404, "Model not found")
    if not Path(mv.artifact_dir).exists():
        raise HTTPException(409, "Artifact directory is missing on disk")
    model_registry.activate(db, mv); model_registry.clear_cache()
    audit(db, "model.activate", user.id, mv.id, {"version": mv.version}, request)
    return mv


@router.patch("/{mid}", response_model=ModelOut)
def set_notes(mid: str, body: NotesIn, db: Session = Depends(get_db), _=Depends(write_roles)):
    mv = db.get(ModelVersion, mid)
    if not mv:
        raise HTTPException(404, "Model not found")
    mv.notes = body.notes; db.commit()
    return mv


@router.get("/{mid}/evaluation")
def evaluation(mid: str, db: Session = Depends(get_db), _=Depends(read_roles)):
    """Full held-out evaluation written by the training script (per-class metrics, confusion matrix, TP/TN/FP/FN)."""
    mv = db.get(ModelVersion, mid)
    if not mv:
        raise HTTPException(404, "Model not found")
    p = Path(mv.artifact_dir) / "test_metrics.json"
    if not p.exists():
        raise HTTPException(404, "No test_metrics.json for this artifact")
    return json.loads(p.read_text())


@router.get("/compare/table")
def compare_table(db: Session = Depends(get_db), _=Depends(read_roles)):
    rows = []
    for m in db.scalars(select(ModelVersion).order_by(ModelVersion.registered_at)):
        n = db.query(Analysis).filter(Analysis.model_version_id == m.id).count()
        rows.append({"id": m.id, "version": m.version, "name": m.name, "arch": m.arch, "kind": m.kind, "is_active": m.is_active,
                     "dataset_version": m.dataset_version, "usage_count": n, **m.metrics})
    return rows


@router.get("/evaluation/field-concordance")
def field_concordance(db: Session = Depends(get_db), _=Depends(require_roles(Role.clinician.value, Role.ml_engineer.value))):
    """In-platform Ground Truth <-> Prediction comparison using CLINICIAN-supplied labels on reviewed cases.
    This measures agreement in field use. It is not a substitute for the held-out dataset evaluation."""
    import numpy as np
    from dermai_ml.metrics import classification_report_dict
    rows = db.scalars(select(Analysis).where(Analysis.clinician_label != None, Analysis.predicted_label != None)).all()  # noqa: E711
    if not rows:
        return {"n": 0, "message": "No clinician-labelled analyses yet."}
    classes = sorted({r.clinician_label for r in rows} | {r.predicted_label for r in rows})
    ix = {c: i for i, c in enumerate(classes)}
    y = np.array([ix[r.clinician_label] for r in rows])
    probs = np.zeros((len(rows), len(classes)))
    for i, r in enumerate(rows):
        probs[i, ix[r.predicted_label]] = 1.0
    rep = classification_report_dict(y, probs, classes)
    rep.pop("auc_ovr_macro", None); rep["n"] = len(rows)
    rep["note"] = "Hard predictions vs clinician labels; AUC/ECE not meaningful here."
    return rep
