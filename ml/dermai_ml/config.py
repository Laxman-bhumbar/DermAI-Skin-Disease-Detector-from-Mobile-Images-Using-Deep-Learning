"""Shared configuration: reads <repo>/.env (no extra dependency) and exposes dataset/artifact paths."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_env(path: Path | None = None) -> None:
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()


def env_path(name: str, default: Path | str | None = None) -> Path | None:
    v = os.environ.get(name)
    if v:
        p = Path(v)
        return p if p.is_absolute() else (ROOT / p)
    return Path(default) if default is not None else None


DATA_DIR = env_path("DATA_DIR", ROOT / "data")
PROCESSED_DIR = env_path("PROCESSED_DIR", DATA_DIR / "processed")
ARTIFACT_DIR = env_path("MODEL_DIR", ROOT / "ml" / "artifacts")
CONFIG_DIR = ROOT / "ml" / "config"
