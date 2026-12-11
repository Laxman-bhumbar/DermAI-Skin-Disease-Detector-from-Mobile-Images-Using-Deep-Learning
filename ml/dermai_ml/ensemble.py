"""Soft-voting ensemble of already-trained artifacts, evaluated on the same held-out test split.
  python -m dermai_ml.ensemble --members resnet50_x efficientnet_b0_y vit_small_z [--weighted]
The ensemble is only worth registering if its measured test metrics beat the best single model."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .engine import get_device, make_loader, predict_logits, softmax_np, write_report
from .inference import _Member
from .metrics import classification_report_dict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True, help="artifact directory names under the artifact root")
    ap.add_argument("--artifact-root", default=str(config.ARTIFACT_DIR))
    ap.add_argument("--manifest", default=str(config.PROCESSED_DIR / "manifest.csv"))
    ap.add_argument("--name"); ap.add_argument("--weighted", action="store_true", help="weight members by validation macro-F1")
    ap.add_argument("--device", default="auto"); ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args(argv)
    device = get_device(a.device); root_art = Path(a.artifact_root)
    manifest = Path(a.manifest); df = pd.read_csv(manifest)
    te = df[df.split == "test"]
    members, weights, probs_list = [], [], []
    classes = None
    for name in a.members:
        m = _Member(root_art / name, device)
        classes = classes or m.classes
        if m.classes != classes:
            raise SystemExit(f"Class lists differ between members ({name}).")
        logits, y = predict_logits(m.model, make_loader(te, manifest.parent, m.cfg, a.batch_size, 2), device)
        probs_list.append(softmax_np(logits, m.temperature))
        vf1 = json.loads((root_art / name / "val_metrics.json").read_text())["macro_f1"]
        weights.append(vf1 if a.weighted else 1.0); members.append(name)
    w = np.array(weights) / np.sum(weights)
    probs = np.tensordot(w, np.stack(probs_list), axes=1)
    rep = classification_report_dict(y, probs, classes)
    out = root_art / (a.name or f"ensemble_{time.strftime('%Y%m%d_%H%M%S')}"); out.mkdir(parents=True, exist_ok=True)
    write_report(out, "test", rep, probs, y, te["image_path"].tolist())
    single = {n: json.loads((root_art / n / "metadata.json").read_text())["metrics"]["test_macro_f1"] for n in members}
    meta = {"type": "ensemble", "name": out.name, "classes": classes,
            "members": [{"path": str((root_art / n).resolve()), "weight": float(x)} for n, x in zip(members, w)],
            "dataset_version": json.loads((root_art / members[0] / "metadata.json").read_text()).get("dataset_version"),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "member_test_macro_f1": single,
            "metrics": {"test_macro_f1": rep["macro_f1"], "test_balanced_accuracy": rep["balanced_accuracy"],
                        "test_accuracy": rep["accuracy"], "test_mcc": rep["mcc"], "test_auc_ovr_macro": rep["auc_ovr_macro"],
                        "test_ece": rep["ece"]}}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"ensemble test macro-F1={rep['macro_f1']:.4f} (best single: {max(single.values()):.4f}) -> {out}")


if __name__ == "__main__":
    main()
