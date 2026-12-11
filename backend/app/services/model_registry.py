"""Model registration / versioning / activation / rollback; predictor cache."""
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import ModelVersion

_cache: dict[str, object] = {}
_lock = threading.Lock()


def torch_available() -> bool:
    try:
        import torch, timm  # noqa: F401
        return True
    except Exception:
        return False


def scan_artifacts(db: Session) -> list[ModelVersion]:
    """Register every artifact dir (with metadata.json) that is not yet in the DB. Returns newly added rows."""
    root = get_settings().model_dir
    added = []
    known = {m.artifact_dir for m in db.scalars(select(ModelVersion))}
    n = db.query(ModelVersion).count()
    for meta_path in sorted(Path(root).glob("*/metadata.json")) if Path(root).exists() else []:
        d = str(meta_path.parent.resolve())
        if d in known:
            continue
        meta = json.loads(meta_path.read_text())
        n += 1
        mv = ModelVersion(version=f"v{n}", name=meta.get("name", meta_path.parent.name), artifact_dir=d,
                          arch=meta.get("arch", "ensemble" if meta.get("type") == "ensemble" else ""),
                          kind=meta.get("type", "single"), classes=meta.get("classes", []),
                          dataset_version=meta.get("dataset_version"), metrics=meta.get("metrics", {}),
                          notes=f"Registered from {meta_path.parent.name}")
        db.add(mv); added.append(mv)
    db.commit()
    return added


def active_model(db: Session) -> ModelVersion | None:
    return db.scalar(select(ModelVersion).where(ModelVersion.is_active == True))  # noqa: E712


def activate(db: Session, mv: ModelVersion) -> ModelVersion:
    cur = active_model(db)
    if cur and cur.id != mv.id:
        cur.is_active = False
        mv.previous_active_id = cur.id
    mv.is_active = True
    mv.activated_at = datetime.now(timezone.utc)
    db.commit()
    return mv


def rollback(db: Session) -> ModelVersion | None:
    cur = active_model(db)
    if not cur or not cur.previous_active_id:
        return None
    prev = db.get(ModelVersion, cur.previous_active_id)
    if not prev:
        return None
    cur.is_active = False
    prev.is_active = True
    prev.activated_at = datetime.now(timezone.utc)
    db.commit()
    return prev


def get_predictor(mv: ModelVersion):
    with _lock:
        if mv.id not in _cache:
            from dermai_ml.inference import Predictor  # imports torch lazily
            _cache[mv.id] = Predictor(mv.artifact_dir, get_settings().device)
        return _cache[mv.id]


def clear_cache():
    with _lock:
        _cache.clear()
