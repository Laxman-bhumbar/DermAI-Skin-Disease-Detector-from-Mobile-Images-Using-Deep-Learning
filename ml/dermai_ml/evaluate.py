"""Re-evaluate a saved artifact on any split: python -m dermai_ml.evaluate --artifact ml/artifacts/<name> --split test"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from . import config
from .engine import get_device, make_loader, predict_logits, softmax_np, write_report
from .inference import Predictor, _Member
from .metrics import classification_report_dict


def evaluate_artifact(art: Path, manifest: Path, split: str, device, batch=32, workers=2, write=True) -> dict:
    root = manifest.parent
    df = pd.read_csv(manifest); df = df[df.split == split]
    pred = Predictor(art, str(device))
    import numpy as np
    probs_all = []
    for m, w in zip(pred.members, pred.weights):
        loader = make_loader(df, root, m.cfg, batch, workers)
        logits, y = predict_logits(m.model, loader, device)
        probs_all.append(w * softmax_np(logits, m.temperature))
    probs = np.sum(probs_all, axis=0)
    rep = classification_report_dict(y, probs, pred.classes)
    if write:
        write_report(Path(art), f"{split}_reeval", rep, probs, y, df["image_path"].tolist())
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True); ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--manifest", default=str(config.PROCESSED_DIR / "manifest.csv"))
    ap.add_argument("--device", default="auto"); ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args(argv)
    rep = evaluate_artifact(Path(a.artifact), Path(a.manifest), a.split, get_device(a.device), a.batch_size)
    print(json.dumps({k: v for k, v in rep.items() if not isinstance(v, (dict, list))}, indent=2))


if __name__ == "__main__":
    main()
