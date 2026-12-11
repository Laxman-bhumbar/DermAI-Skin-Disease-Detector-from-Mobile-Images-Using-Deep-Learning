import io
import os
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="dermai_test_")
os.environ.update({
    "SECRET_KEY": "test-secret-key-for-pytest-only-0123456789abcdef",
    "DATABASE_URL": f"sqlite:///{_tmp}/test.db",
    "DATA_DIR": _tmp, "MODEL_DIR": f"{_tmp}/artifacts", "RISK_PROTOCOL_PATH": f"{_tmp}/risk.json",
    "APP_ENV": "test",
})

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Role, User  # noqa: E402
from app.security import hash_password  # noqa: E402
from app.services import model_registry, storage  # noqa: E402

PW = "Str0ngPassw0rd!"


def make_image(kind="good", size=(450, 600)) -> bytes:
    """SYNTHETIC test image (skin-coloured background + dark blob). Used only to exercise the pipeline."""
    rng = np.random.default_rng(3)
    img = np.full((*size, 3), (215, 170, 150), np.uint8)
    cv2.ellipse(img, (size[1] // 2, size[0] // 2), (90, 70), 20, 0, 360, (110, 70, 60), -1)
    for _ in range(400):  # fine texture so a "sharp" image has real high-frequency content
        x, y = rng.integers(0, size[1]), rng.integers(0, size[0])
        cv2.circle(img, (int(x), int(y)), 1, (int(rng.integers(150, 230)),) * 3, -1)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    if kind == "blurry":
        img = cv2.GaussianBlur(img, (0, 0), 14)
    elif kind == "dark":
        img = (img * 0.12).astype(np.uint8)
    elif kind == "tiny":
        img = cv2.resize(img, (60, 60))
    ok, buf = cv2.imencode(".jpg", img[:, :, ::-1]); assert ok
    return buf.tobytes()


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(engine); Base.metadata.create_all(engine)
    import shutil
    shutil.rmtree(Path(os.environ['MODEL_DIR']), ignore_errors=True); Path(os.environ['RISK_PROTOCOL_PATH']).unlink(missing_ok=True)
    storage.reset_storage(); model_registry.clear_cache()
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def add_user(email, role, pw=PW):
    with SessionLocal() as db:
        u = User(email=email, role=role, full_name=email.split("@")[0], password_hash=hash_password(pw)); db.add(u); db.commit()
        return u.id


def login(client, email, pw=PW):
    r = client.post("/api/auth/login", json={"email": email, "password": pw}); assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture
def patient(client):
    r = client.post("/api/auth/register", json={"email": "pat@example.com", "password": PW, "full_name": "Pat"}); assert r.status_code == 201
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture
def clinician(client):
    add_user("doc@example.com", Role.clinician.value); return login(client, "doc@example.com")


@pytest.fixture
def admin(client):
    add_user("admin@example.com", Role.admin.value); return login(client, "admin@example.com")


@pytest.fixture
def ml_eng(client):
    add_user("ml@example.com", Role.ml_engineer.value); return login(client, "ml@example.com")


@pytest.fixture
def researcher(client):
    add_user("res@example.com", Role.researcher.value); return login(client, "res@example.com")
