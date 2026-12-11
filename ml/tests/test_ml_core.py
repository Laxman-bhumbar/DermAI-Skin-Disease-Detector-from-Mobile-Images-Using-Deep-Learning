"""Torch-free tests. (Training / Grad-CAM / inference tests need PyTorch: see test_torch_pipeline.py.)"""
import json, subprocess, sys, zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dermai_ml.compare import collect
from dermai_ml.metrics import classification_report_dict, fit_temperature, segmentation_metrics
from dermai_ml.preprocessing import PreprocessConfig, color_constancy, preprocess_image, remove_hair
from dermai_ml.quality import assess_quality
from dermai_ml.risk import assess_risk
from dermai_ml.segmentation import segment_lesion


def synth(w=600, h=450):
    img = np.full((h, w, 3), (215, 170, 150), np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (90, 70), 20, 0, 360, (110, 70, 60), -1)
    return np.clip(img + np.random.default_rng(0).normal(0, 5, img.shape), 0, 255).astype(np.uint8)


def test_metrics_known_values():
    y = np.array([0, 0, 1, 1, 2, 2]); probs = np.eye(3)[[0, 1, 1, 1, 2, 0]] * 0.9 + 0.05
    r = classification_report_dict(y, probs, ["a", "b", "c"])
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["per_class"]["a"]["TP"] == 1 and r["per_class"]["a"]["FP"] == 1 and r["per_class"]["a"]["FN"] == 1
    assert r["per_class"]["b"]["sensitivity"] == 1.0
    assert sum(map(sum, r["confusion_matrix"])) == 6


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(0); y = rng.integers(0, 3, 600)
    logits = rng.normal(0, 1, (600, 3)); logits[np.arange(600), y] += 1.0; logits *= 5  # overconfident
    assert fit_temperature(logits, y) > 1.5


def test_segmentation_metrics():
    a = np.zeros((50, 50), bool); a[10:30, 10:30] = True
    assert segmentation_metrics(a, a)["dice"] == 1.0
    b = np.zeros_like(a); b[20:40, 20:40] = True
    m = segmentation_metrics(a, b); assert 0 < m["iou"] < m["dice"] < 1 and m["hausdorff"] > 0


def test_segmentation_finds_synthetic_lesion_and_handles_blank():
    s = segment_lesion(synth()); assert s["confident"] and s["n_lesions"] == 1
    gt = np.zeros((450, 600), np.uint8); cv2.ellipse(gt, (300, 225), (90, 70), 20, 0, 360, 1, -1)
    assert segmentation_metrics(s["mask"] > 0, gt > 0)["dice"] > 0.9
    blank = segment_lesion(np.full((300, 300, 3), (200, 160, 140), np.uint8)); assert not blank["confident"]


def test_quality_levels():
    img = synth()
    assert assess_quality(img, segment_lesion(img))["overall"] in ("good", "acceptable")
    assert assess_quality(cv2.GaussianBlur(img, (0, 0), 12))["overall"] == "poor"
    assert assess_quality((img * 0.1).astype(np.uint8))["overall"] == "poor"
    assert assess_quality(np.full((300, 300, 3), 255, np.uint8))["overall"] == "poor"


def test_preprocessing_shapes_and_hair_removal():
    img = synth(); hair = img.copy(); cv2.line(hair, (0, 100), (600, 120), (10, 10, 10), 2)
    assert abs(float(remove_hair(hair)[110, 300].mean()) - float(img[110, 300].mean())) < abs(float(hair[110, 300].mean()) - float(img[110, 300].mean())) + 1
    disp, x = preprocess_image(img, PreprocessConfig(img_size=224, hair_removal=True, color_constancy=True, clahe=True, roi_crop=True), [200, 150, 200, 150])
    assert disp.shape == (224, 224, 3) and x.shape == (3, 224, 224) and x.dtype == np.float32
    assert PreprocessConfig.from_dict(PreprocessConfig(img_size=299).to_dict()).img_size == 299


def test_risk_never_invents_thresholds():
    off = assess_risk("mel", 0.95, "good", {"enabled": False, "class_risk": {}})
    assert off["category"] is None and not off["supported"]
    p = {"enabled": True, "low_confidence_threshold": .6, "class_risk": {"mel": "High Risk"}}
    assert assess_risk("mel", 0.95, "good", p)["category"] == "High Risk"
    assert assess_risk("mel", 0.40, "good", p)["category"] == "Requires Clinical Review"
    assert assess_risk(None, None, "good", p)["category"] is None


def test_prepare_dataset_end_to_end_group_split(tmp_path):
    rows = []
    with zipfile.ZipFile(tmp_path / "d.zip", "w") as z:
        for i in range(90):
            img = synth(200, 150); ok, b = cv2.imencode(".jpg", img); z.writestr(f"x/y/ID{i:03d}.jpg", b.tobytes())
            rows.append({"image_id": f"ID{i:03d}", "lesion_id": f"L{i // 3}", "diagnosis": "ab c"[i % 3 if i % 3 != 2 else 3:][:1] if False else ["aa", "bb", "cc"][i % 3]})
    rows.append({"image_id": "MISSING", "lesion_id": "Lx", "diagnosis": "aa"})  # row whose image is not in the zip
    pd.DataFrame(rows).to_csv(tmp_path / "m.csv", index=False)
    r = subprocess.run([sys.executable, "-m", "dermai_ml.prepare_dataset", "build", "--zip", str(tmp_path / "d.zip"), "--metadata", str(tmp_path / "m.csv"),
                        "--out", str(tmp_path / "out"), "--group-col", "lesion_id"], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr
    m = pd.read_csv(tmp_path / "out" / "manifest.csv")
    assert len(m) == 90 and set(m.split) == {"train", "val", "test"}
    assert (m.groupby("lesion_id").split.nunique() == 1).all()  # no lesion leaks across splits
    assert json.loads((tmp_path / "out" / "classes.json").read_text())["classes"] == ["aa", "bb", "cc"]
    # the template written for the real dataset must not enable any risk mapping
    tpl = Path(__file__).resolve().parents[1] / "config" / "risk_protocol.template.json"
    assert json.loads(tpl.read_text())["enabled"] is False and all(v is None for v in json.loads(tpl.read_text())["class_risk"].values()); tpl.unlink()


def test_compare_collects_metadata(tmp_path):
    for n, f1 in (("m1", .6), ("m2", .8)):
        d = tmp_path / n; d.mkdir(); (d / "metadata.json").write_text(json.dumps({"arch": n, "metrics": {"test_macro_f1": f1}}))
    df = collect(tmp_path); assert set(df.artifact) == {"m1", "m2"}
