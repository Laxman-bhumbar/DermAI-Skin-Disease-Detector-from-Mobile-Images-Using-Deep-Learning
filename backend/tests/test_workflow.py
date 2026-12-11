import json
from pathlib import Path

import numpy as np
import pytest

from conftest import PW, add_user, login, make_image
from app.config import get_settings
from app.models import Role
from app.services import model_registry


def new_case(client, h, **kw):
    r = client.post("/api/cases", json={"patient_ref": "demo-001", "age": 41, "gender": "female", **kw}, headers=h); assert r.status_code == 201, r.text
    return r.json()


def upload(client, h, cid, kind="good", name="lesion.jpg", data=None, **form):
    payload = make_image(kind) if data is None else data
    return client.post(f"/api/cases/{cid}/analyses", headers=h, files={"image": (name, payload, "image/jpeg")},
                       data={"body_location": "forearm", "image_source": "camera", **form})


class FakePredictor:
    """Stands in for the PyTorch Predictor so the API integration path is tested without torch."""
    def __init__(self, conf=0.91): self.conf = conf

    def predict(self, rgb, bbox=None, topn=3, explain=True, lesion_mask=None):
        import cv2
        disp = cv2.resize(rgb, (224, 224))
        return {"label": "classA", "confidence": self.conf, "top_n": [{"label": "classA", "probability": self.conf}, {"label": "classB", "probability": 1 - self.conf}],
                "uncertainty": {"normalized_entropy": .2, "top1_top2_margin": .5}, "preprocessed": disp, "explanation_model": "resnet50",
                "lesion_overlap_top20": 0.7, "explanations": {"gradcam": disp, "gradcam_pp": disp, "saliency": disp}}


def register_fake_model(client, ml, monkeypatch, conf=0.91):
    root = get_settings().model_dir / "fakeA"; root.mkdir(parents=True, exist_ok=True)
    (root / "metadata.json").write_text(json.dumps({"name": "fakeA", "arch": "resnet50", "classes": ["classA", "classB"], "dataset_version": "abc123",
                                                    "metrics": {"test_macro_f1": 0.5}}))
    (root / "test_metrics.json").write_text(json.dumps({"macro_f1": .5, "confusion_matrix": [[1, 0], [0, 1]], "classes": ["classA", "classB"]}))
    added = client.post("/api/models/scan", headers=ml).json(); assert len(added) == 1
    assert client.post(f"/api/models/{added[0]['id']}/activate", headers=ml).status_code == 200
    monkeypatch.setattr(model_registry, "torch_available", lambda: True)
    monkeypatch.setattr(model_registry, "get_predictor", lambda mv: FakePredictor(conf))
    return added[0]


def test_case_isolation_between_patients(client, patient):
    c = new_case(client, patient)
    other = client.post("/api/auth/register", json={"email": "p2@example.com", "password": PW}).json()["access_token"]
    h2 = {"Authorization": f"Bearer {other}"}
    assert client.get(f"/api/cases/{c['id']}", headers=h2).status_code == 404
    assert client.get("/api/cases", headers=h2).json() == []


def test_clinician_sees_all_and_notes(client, patient, clinician):
    c = new_case(client, patient)
    assert len(client.get("/api/cases", headers=clinician).json()) == 1
    assert client.post(f"/api/cases/{c['id']}/notes", json={"text": "Review in 4 weeks"}, headers=clinician).status_code == 201
    notes = client.get(f"/api/cases/{c['id']}/notes", headers=patient).json(); assert notes[0]["text"] == "Review in 4 weeks"


def test_researcher_cannot_see_cases(client, researcher):
    assert client.get("/api/cases", headers=researcher).status_code == 403


def test_upload_without_model_runs_quality_and_segmentation(client, patient):
    c = new_case(client, patient)
    r = upload(client, patient, c["id"]); assert r.status_code == 201, r.text
    assert r.json()["status"] == "no_model"
    d = client.get(f"/api/analyses/{r.json()['id']}", headers=patient).json()
    assert d["quality"]["overall"] in ("good", "acceptable") and d["lesion"]["n_lesions"] >= 1
    assert d["predicted_condition"] is None and d["risk"]["category"] is None
    for name in ("original", "processed", "mask", "overlay"):
        img = client.get(f"/api/analyses/{r.json()['id']}/artifact/{name}", headers=patient); assert img.status_code == 200 and len(img.content) > 100


def test_poor_quality_rejected_and_override_rules(client, patient, clinician):
    c = new_case(client, patient)
    r = upload(client, patient, c["id"], "blurry"); assert r.status_code == 422 and r.json()["code"] == "poor_quality"
    assert r.json()["quality"]["overall"] == "poor"
    assert upload(client, patient, c["id"], "dark").status_code == 422
    assert upload(client, patient, c["id"], "blurry", override_quality="true").status_code == 403  # patients cannot override
    ok = upload(client, clinician, c["id"], "blurry", override_quality="true"); assert ok.status_code == 201
    assert client.get(f"/api/analyses/{ok.json()['id']}", headers=clinician).json()["image_quality"]["overridden_by_clinician"] is True
    kinds = [n["kind"] for n in client.get("/api/notifications", headers=patient).json()]; assert "poor_image_quality" in kinds


def test_upload_validation(client, patient):
    c = new_case(client, patient)
    assert upload(client, patient, c["id"], name="x.gif").status_code == 415
    assert upload(client, patient, c["id"], data=b"not an image at all").status_code == 422
    assert upload(client, patient, c["id"], "tiny").status_code == 422
    assert upload(client, patient, c["id"], data=make_image()[:3000]).status_code == 422  # truncated JPEG
    assert upload(client, patient, c["id"], data=b"").status_code == 400


def test_precheck_stores_nothing(client, patient):
    r = client.post("/api/quality/check", headers=patient, files={"image": ("a.jpg", make_image(), "image/jpeg")}); assert r.status_code == 200
    assert "quality" in r.json() and "lesion" in r.json()


def test_exif_gps_is_stripped(client, patient):
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(make_image())); ex = Image.Exif(); ex[0x8825] = {1: "N"}; ex[0x010F] = "SecretPhone"
    buf = io.BytesIO(); im.save(buf, "JPEG", exif=ex); c = new_case(client, patient)
    aid = upload(client, patient, c["id"], data=buf.getvalue()).json()["id"]
    stored = Image.open(io.BytesIO(client.get(f"/api/analyses/{aid}/artifact/original", headers=patient).content))
    assert not stored.getexif()


def test_prediction_flow_with_model_risk_and_reports(client, patient, ml_eng, monkeypatch):
    register_fake_model(client, ml_eng, monkeypatch)
    c = new_case(client, patient); aid = upload(client, patient, c["id"]).json()["id"]
    d = client.get(f"/api/analyses/{aid}", headers=patient).json()
    assert d["predicted_condition"] == "classA" and abs(d["confidence"] - 0.91) < 1e-6 and d["model_label"].startswith("v1")
    assert d["risk"]["supported"] is False and d["risk"]["category"] is None  # no protocol configured -> honest "not supported"
    assert "gradcam" in d["artifacts"]
    pdf = client.get(f"/api/analyses/{aid}/report.pdf", headers=patient); assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    js = client.get(f"/api/analyses/{aid}/report.json", headers=patient).json(); assert "NOT a standalone medical diagnosis" in js["disclaimer"]
    assert "classA" in client.get(f"/api/analyses/{aid}/report.csv", headers=patient).text
    assert client.get(f"/api/analyses/{aid}/report.xml", headers=patient).status_code == 404


def test_low_confidence_requires_review_and_alerts_clinician(client, patient, clinician, ml_eng, monkeypatch):
    register_fake_model(client, ml_eng, monkeypatch, conf=0.35)
    c = new_case(client, patient); aid = upload(client, patient, c["id"]).json()["id"]
    d = client.get(f"/api/analyses/{aid}", headers=patient).json(); assert d["risk"]["category"] == "Requires Clinical Review"
    assert any(n["kind"] == "review_recommended" for n in client.get("/api/notifications", headers=clinician).json())
    q = client.get("/api/dashboard/clinician", headers=clinician).json(); assert q["cases_requiring_review"] == 1
    # clinician review + escalation
    r = client.patch(f"/api/analyses/{aid}/review", json={"status": "disagreed", "clinician_label": "classB", "comment": "Looks like B", "escalate": True}, headers=clinician)
    assert r.status_code == 200 and r.json()["clinician_label"] == "classB"
    assert any(n["level"] == "critical" for n in client.get("/api/notifications", headers=patient).json())
    assert client.patch(f"/api/analyses/{aid}/review", json={"status": "confirmed"}, headers=patient).status_code == 403
    fc = client.get("/api/models/evaluation/field-concordance", headers=clinician).json(); assert fc["n"] == 1 and fc["accuracy"] == 0.0


def test_risk_only_from_configured_protocol(client, patient, ml_eng, monkeypatch):
    Path(get_settings().risk_protocol_path).write_text(json.dumps({"name": "TEST-PROTOCOL", "enabled": True, "low_confidence_threshold": .5,
                                                                    "class_risk": {"classA": "High Risk"}}))
    register_fake_model(client, ml_eng, monkeypatch)
    c = new_case(client, patient); aid = upload(client, patient, c["id"]).json()["id"]
    d = client.get(f"/api/analyses/{aid}", headers=patient).json(); assert d["risk"]["category"] == "High Risk" and d["risk"]["supported"]
    assert any(n["kind"] == "high_risk" and n["level"] == "high" for n in client.get("/api/notifications", headers=patient).json())


def test_history_filters_compare_reanalyze(client, patient, ml_eng, monkeypatch):
    c = new_case(client, patient)
    a1 = upload(client, patient, c["id"]).json()["id"]
    register_fake_model(client, ml_eng, monkeypatch)
    a2 = client.post(f"/api/analyses/{a1}/reanalyze", headers=patient).json()["id"]
    cmp_ = client.post("/api/analyses/compare", json={"a": a1, "b": a2}, headers=patient).json()
    assert cmp_["comparison"]["model_changed"] and cmp_["comparison"]["prediction_changed"] and "NOT a calibrated" in cmp_["comparison"]["caveat"]
    assert len(client.get("/api/analyses", headers=patient).json()) == 2
    assert len(client.get("/api/analyses?label=classA", headers=patient).json()) == 1
    assert client.get("/api/analyses?date_from=2999-01-01T00:00:00", headers=patient).json() == []
    c2 = new_case(client, patient); a3 = upload(client, patient, c2["id"]).json()["id"]
    assert client.post("/api/analyses/compare", json={"a": a1, "b": a3}, headers=patient).status_code == 422


def test_model_management_versioning_rollback(client, ml_eng, patient, monkeypatch):
    m1 = register_fake_model(client, ml_eng, monkeypatch)
    root = get_settings().model_dir / "fakeB"; root.mkdir(); (root / "metadata.json").write_text(json.dumps({"name": "fakeB", "arch": "vit_small", "classes": ["classA"]}))
    m2 = client.post("/api/models/scan", headers=ml_eng).json()[0]; assert m2["version"] == "v2"
    client.post(f"/api/models/{m2['id']}/activate", headers=ml_eng)
    assert client.get("/api/models/status", headers=patient).json()["active"]["version"] == "v2"
    assert client.post("/api/models/rollback", headers=ml_eng).json()["version"] == "v1"
    assert client.post(f"/api/models/{m1['id']}/activate", headers=patient).status_code == 403
    assert client.get(f"/api/models/{m1['id']}/evaluation", headers=ml_eng).status_code == 200
    assert len(client.get("/api/models/compare/table", headers=ml_eng).json()) == 2


def test_dashboards_per_role(client, patient, clinician, admin, researcher, ml_eng, monkeypatch):
    register_fake_model(client, ml_eng, monkeypatch)
    c = new_case(client, patient); upload(client, patient, c["id"])
    u = client.get("/api/dashboard/user", headers=patient).json(); assert u["analyses"] == 1 and u["disease_distribution"] == {"classA": 1}
    assert client.get("/api/dashboard/admin", headers=admin).json()["registered_users"] >= 5
    r = client.get("/api/dashboard/research", headers=researcher).json(); assert r["n_analyses"] == 1
    assert "case_code" not in json.dumps(r) and "patient_ref" not in json.dumps(r)  # de-identified
    assert client.get("/api/dashboard/ml", headers=ml_eng).status_code == 200
    assert client.get("/api/dashboard/admin", headers=clinician).status_code == 403
    assert client.get("/api/dashboard/clinician", headers=patient).status_code == 403


def test_notifications_read_and_follow_up(client, patient):
    c = new_case(client, patient)
    client.patch(f"/api/cases/{c['id']}", json={"follow_up_date": "2020-01-01T00:00:00Z"}, headers=patient)
    kinds = [n["kind"] for n in client.get("/api/notifications", headers=patient).json()]; assert "follow_up_reminder" in kinds
    assert client.get("/api/notifications/unread-count", headers=patient).json()["count"] >= 1
    client.post("/api/notifications/read-all", headers=patient); assert client.get("/api/notifications/unread-count", headers=patient).json()["count"] == 0


def test_delete_case_and_health_metrics(client, patient, admin):
    c = new_case(client, patient); upload(client, patient, c["id"])
    assert client.delete(f"/api/cases/{c['id']}", headers=patient).status_code == 204
    assert client.get("/api/health").json()["status"] == "ok" and client.get("/api/health/ready").status_code == 200
    assert b"dermai_analyses_total" in client.get("/metrics").content
    assert client.get("/api/admin/platform-health", headers=admin).json()["checks"]["storage"] == "ok"
