"""Compact U-Net + training CLI for lesion segmentation. ONLY usable when ground-truth masks exist.

  python -m dermai_ml.train_segmentation --mask-dir D:\\masks --mask-suffix _segmentation.png --epochs 20

Masks are matched to images by image-id stem + suffix. If your dataset has no masks, do not run this:
use the unsupervised classical segmenter (default) and its Dice/IoU cannot be computed.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import config
from .metrics import segmentation_metrics
from .preprocessing import load_image_rgb, normalize


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, base: int = 32, in_ch: int = 3):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([_block(in_ch, ch[0])] + [_block(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(3, -1, -1)])
        self.dec = nn.ModuleList([_block(ch[i] * 2, ch[i]) for i in range(3, -1, -1)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < 4:
                skips.append(x); x = F.max_pool2d(x, 2)
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], 1))
        return self.out(x)


def predict_mask(model: UNet, rgb: np.ndarray, size: int = 256, device="cpu", thr: float = 0.5) -> np.ndarray:
    h, w = rgb.shape[:2]
    x = torch.from_numpy(normalize(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)))[None].to(device)
    with torch.no_grad():
        p = torch.sigmoid(model.eval()(x))[0, 0].cpu().numpy()
    return (cv2.resize(p, (w, h)) > thr).astype(np.uint8) * 255


class SegDataset(Dataset):
    def __init__(self, rows, root, mask_dir, suffix, size, train):
        self.rows, self.root, self.mask_dir, self.suffix, self.size, self.train = rows, root, mask_dir, suffix, size, train

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        rel = self.rows[i]
        img = cv2.resize(load_image_rgb(self.root / rel), (self.size, self.size), interpolation=cv2.INTER_AREA)
        m = cv2.imread(str(self.mask_dir / (Path(rel).stem + self.suffix)), 0)
        m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.train and np.random.rand() < .5: img, m = img[:, ::-1], m[:, ::-1]
        if self.train and np.random.rand() < .5: img, m = img[::-1], m[::-1]
        return torch.from_numpy(normalize(np.ascontiguousarray(img))), torch.from_numpy((np.ascontiguousarray(m) > 127).astype(np.float32))[None]


def dice_loss(logits, y):
    p = torch.sigmoid(logits); inter = (p * y).sum((1, 2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(config.PROCESSED_DIR / "manifest.csv"))
    ap.add_argument("--mask-dir", required=True); ap.add_argument("--mask-suffix", default="_segmentation.png")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--size", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=str(config.ARTIFACT_DIR / "segmentation"))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    manifest = Path(a.manifest); root = manifest.parent; mdir = Path(a.mask_dir)
    df = pd.read_csv(manifest)
    df = df[df["image_path"].map(lambda r: (mdir / (Path(r).stem + a.mask_suffix)).exists())]
    if len(df) < 20:
        raise SystemExit(f"Only {len(df)} images have masks in {mdir} with suffix {a.mask_suffix!r}. Segmentation training needs real masks.")
    dev = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    sp = {s: df[df.split == s]["image_path"].tolist() for s in ("train", "val", "test")}
    mk = lambda s, tr: DataLoader(SegDataset(sp[s], root, mdir, a.mask_suffix, a.size, tr), batch_size=a.batch_size, shuffle=tr, num_workers=2)
    tl, vl, tel = mk("train", True), mk("val", False), mk("test", False)
    model = UNet().to(dev); opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); best = -1
    for ep in range(a.epochs):
        model.train()
        for x, y in tl:
            x, y = x.to(dev), y.to(dev); opt.zero_grad()
            lg = model(x); loss = F.binary_cross_entropy_with_logits(lg, y) + dice_loss(lg, y); loss.backward(); opt.step()
        d = float(np.mean([segmentation_metrics((torch.sigmoid(model.eval()(x.to(dev))) > .5).cpu().numpy(), y.numpy())["dice"] for x, y in vl]))
        print(f"epoch {ep + 1} val_dice={d:.4f}")
        if d > best: best = d; torch.save(model.state_dict(), out / "unet.pt")
    model.load_state_dict(torch.load(out / "unet.pt", map_location=dev))
    res = {"unet": [], "classical": []}
    from .segmentation import segment_lesion
    for rel in sp["test"]:
        rgb = load_image_rgb(root / rel); gt = cv2.imread(str(mdir / (Path(rel).stem + a.mask_suffix)), 0) > 127
        res["unet"].append(segmentation_metrics(predict_mask(model, rgb, a.size, dev) > 0, gt))
        res["classical"].append(segmentation_metrics(segment_lesion(rgb)["mask"] > 0, gt))
    agg = {k: {m: float(np.mean([r[m] for r in v if r[m] is not None])) for m in v[0]} for k, v in res.items() if v}
    (out / "segmentation_metrics.json").write_text(json.dumps({"n_test": len(sp["test"]), "mean": agg, "size": a.size}, indent=2))
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
