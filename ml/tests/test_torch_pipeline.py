"""PyTorch pipeline smoke tests (skipped automatically if torch/timm are missing).
They use a tiny SYNTHETIC dataset with pretrained=False, so no download is needed and NO accuracy is implied.
NOTE FOR THE REPO OWNER: these tests could not be executed in the environment where the code was authored
(no PyTorch available there). Run `pytest ml/tests -k torch` on your machine and fix anything that surfaces."""
import json, sys
from pathlib import Path

import cv2, numpy as np, pandas as pd, pytest

torch = pytest.importorskip("torch"); pytest.importorskip("timm")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dermai_ml.models import ARCHS, build_model
from dermai_ml.gradcam import GradCAM, attention_rollout, saliency_map


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds"); (root / "images").mkdir(); rows = []
    rng = np.random.default_rng(0)
    for i in range(72):
        c = i % 3; img = np.full((120, 120, 3), (210, 165, 145), np.uint8)
        cv2.circle(img, (60, 60), 15 + 12 * c, (80 + 40 * c, 50, 50), -1)
        img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(root / "images" / f"i{i}.jpg"), img[:, :, ::-1])
        rows.append({"image_path": f"images/i{i}.jpg", "train_path": f"images/i{i}.jpg", "label": f"c{c}", "label_idx": c,
                     "split": "train" if i < 48 else ("val" if i < 60 else "test")})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    (root / "classes.json").write_text(json.dumps({"classes": ["c0", "c1", "c2"]}))
    return root


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_gradcam_all_archs(arch):
    m = build_model(arch, 3, pretrained=False).eval(); x = torch.randn(1, 3, 224, 224)
    gc = GradCAM(m, arch)
    try:
        cam, idx, _ = gc(x); camp, _, _ = gc(x, plus=True)
    finally:
        gc.close()
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1 and np.isfinite(camp).all()
    assert saliency_map(m, x).shape == (224, 224)
    if arch in ("vit_small", "vit_base", "deit_small"):
        assert attention_rollout(m, arch, x).shape == (224, 224)


def test_train_evaluate_predict_roundtrip(tiny_dataset, tmp_path):
    from dermai_ml import train
    from dermai_ml.inference import Predictor
    train.main(["--arch", "mobilenetv3", "--manifest", str(tiny_dataset / "manifest.csv"), "--out-root", str(tmp_path), "--name", "t1",
                "--epochs", "2", "--freeze-epochs", "1", "--batch-size", "8", "--workers", "0", "--no-pretrained", "--device", "cpu", "--loss", "focal"])
    art = tmp_path / "t1"
    for f in ("model.pt", "metadata.json", "test_metrics.json", "history.json", "test_confusion_matrix.csv"):
        assert (art / f).exists(), f
    p = Predictor(art, "cpu"); res = p.predict(cv2.imread(str(tiny_dataset / "images" / "i0.jpg"))[:, :, ::-1].copy(), topn=2)
    assert abs(sum(res["all_probabilities"].values()) - 1) < 1e-4 and "gradcam" in res["explanations"]
