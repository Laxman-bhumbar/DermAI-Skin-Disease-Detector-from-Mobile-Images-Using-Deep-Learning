"""Train one architecture (transfer learning + fine-tuning) and evaluate it on the held-out test split.

Example:
  python -m dermai_ml.train --arch resnet50 --epochs 15 --loss weighted_ce --freeze-epochs 2
Everything reported comes from the manifest's own `test` split; no number is ever hard-coded.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import __version__, config
from .data import ManifestDataset, make_weighted_sampler
from .engine import get_device, make_loader, predict_logits, softmax_np, write_report
from .losses import build_loss, class_weights_from_counts
from .metrics import classification_report_dict, fit_temperature
from .models import ARCHS, build_model, set_backbone_trainable
from .preprocessing import PreprocessConfig


def seed_everything(s: int) -> None:
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(ARCHS))
    ap.add_argument("--manifest", default=str(config.PROCESSED_DIR / "manifest.csv"))
    ap.add_argument("--out-root", default=str(config.ARTIFACT_DIR))
    ap.add_argument("--name"); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--freeze-epochs", type=int, default=1, help="epochs with frozen backbone (head warm-up)")
    ap.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default="weighted_ce")
    ap.add_argument("--sampler", choices=["none", "weighted"], default="none")
    ap.add_argument("--patience", type=int, default=5); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--img-size", type=int, default=0); ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--hair-removal", action="store_true"); ap.add_argument("--color-constancy", action="store_true")
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--device", default="auto"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=0, help="debug: cap training rows")
    ap.add_argument("--mlflow", action="store_true"); ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args(argv)

    seed_everything(a.seed)
    manifest = Path(a.manifest); root = manifest.parent
    df = pd.read_csv(manifest)
    info = json.loads((root / "dataset_info.json").read_text()) if (root / "dataset_info.json").exists() else {}
    classes = json.loads((root / "classes.json").read_text())["classes"]
    n = len(classes)
    cfg = PreprocessConfig(img_size=a.img_size or ARCHS[a.arch]["size"], hair_removal=a.hair_removal,
                           color_constancy=a.color_constancy, clahe=a.clahe)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    if a.max_train:
        tr = tr.sample(min(a.max_train, len(tr)), random_state=a.seed)
    if va.empty or te.empty:
        raise SystemExit("Manifest needs non-empty val and test splits (check class sizes / prepare_dataset output).")

    device = get_device(a.device)
    name = a.name or f"{a.arch}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = Path(a.out_root) / name; out.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] device={device} train={len(tr)} val={len(va)} test={len(te)} classes={n}")

    counts = np.bincount(tr["label_idx"].values, minlength=n)
    weights = class_weights_from_counts(counts).to(device)
    criterion = build_loss(a.loss, weights).to(device)
    ds = ManifestDataset(tr, root, cfg, train=True)
    sampler = make_weighted_sampler(tr["label_idx"].values, n) if a.sampler == "weighted" else None
    tl = DataLoader(ds, batch_size=a.batch_size, shuffle=sampler is None, sampler=sampler, num_workers=a.workers,
                    pin_memory=device.type == "cuda", drop_last=len(tr) > a.batch_size)
    vl = make_loader(va, root, cfg, a.batch_size, a.workers)
    tel = make_loader(te, root, cfg, a.batch_size, a.workers)

    model = build_model(a.arch, n, pretrained=not a.no_pretrained).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))
    use_amp = device.type == "cuda" and not a.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    ml = None
    if a.mlflow:
        import mlflow
        mlflow.set_experiment("dermai"); ml = mlflow.start_run(run_name=name)
        mlflow.log_params({**vars(a), "dataset_version": info.get("dataset_version")})

    best_f1, best_ep, bad, history = -1.0, -1, 0, []
    for ep in range(a.epochs):
        frozen = ep < a.freeze_epochs
        set_backbone_trainable(model, not frozen)
        if ep == a.freeze_epochs:  # rebuild optimiser so newly unfrozen weights are updated
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs - ep))
        model.train(); run, seen, t0 = 0.0, 0, time.time()
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item() * len(y); seen += len(y)
        sched.step()
        vlog, vy = predict_logits(model, vl, device)
        vrep = classification_report_dict(vy, softmax_np(vlog), classes)
        rec = {"epoch": ep + 1, "train_loss": run / max(seen, 1), "val_macro_f1": vrep["macro_f1"],
               "val_balanced_accuracy": vrep["balanced_accuracy"], "val_accuracy": vrep["accuracy"],
               "lr": opt.param_groups[0]["lr"], "backbone_frozen": frozen, "seconds": round(time.time() - t0, 1)}
        history.append(rec); print(json.dumps(rec))
        if ml:
            import mlflow
            mlflow.log_metrics({k: v for k, v in rec.items() if isinstance(v, float)}, step=ep)
        if vrep["macro_f1"] > best_f1:
            best_f1, best_ep, bad = vrep["macro_f1"], ep + 1, 0
            torch.save(model.state_dict(), out / "model.pt")  # checkpoint management: best-on-validation
        else:
            bad += 1
            if not frozen and bad >= a.patience:
                print(f"early stopping at epoch {ep + 1}"); break

    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    vlog, vy = predict_logits(model, vl, device)
    temperature = fit_temperature(vlog, vy)  # calibrate on validation only
    tlog, ty = predict_logits(model, tel, device)
    test_raw = classification_report_dict(ty, softmax_np(tlog), classes)
    test_cal_probs = softmax_np(tlog, temperature)
    test = classification_report_dict(ty, test_cal_probs, classes)
    val = classification_report_dict(vy, softmax_np(vlog, temperature), classes)
    write_report(out, "test", test, test_cal_probs, ty, te["image_path"].tolist())
    write_report(out, "val", val)
    (out / "history.json").write_text(json.dumps(history, indent=2))
    meta = {"type": "single", "name": name, "arch": a.arch, "classes": classes, "temperature": temperature,
            "preprocess": cfg.to_dict(), "dataset_version": info.get("dataset_version"), "best_epoch": best_ep,
            "trained_with": {k: v for k, v in vars(a).items()}, "pretrained": not a.no_pretrained,
            "dermai_ml_version": __version__, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "metrics": {"test_macro_f1": test["macro_f1"], "test_balanced_accuracy": test["balanced_accuracy"],
                        "test_accuracy": test["accuracy"], "test_mcc": test["mcc"], "test_auc_ovr_macro": test["auc_ovr_macro"],
                        "test_ece": test["ece"], "test_ece_uncalibrated": test_raw["ece"]}}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    if ml:
        import mlflow
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items() if isinstance(v, float)})
        mlflow.log_artifacts(str(out)); mlflow.end_run()
    print(f"\nDone -> {out}\nTEST macro-F1={test['macro_f1']:.4f} balanced-acc={test['balanced_accuracy']:.4f} acc={test['accuracy']:.4f}")


if __name__ == "__main__":
    main()
