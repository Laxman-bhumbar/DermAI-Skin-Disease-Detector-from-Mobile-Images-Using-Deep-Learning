"""Dataset inspection and preparation.

I could not see your dataset while writing this, so NOTHING about its columns or classes is hard-coded.
  python -m dermai_ml.prepare_dataset inspect   # prints real columns, candidate id/label columns, class counts
  python -m dermai_ml.prepare_dataset build     # extracts images, validates, splits, writes manifest + classes

Paths come from .env (DATASET_ZIP, DATASET_METADATA) or CLI flags. Column choices can be forced with
METADATA_IMAGE_COL / METADATA_LABEL_COL / METADATA_GROUP_COL (or flags); otherwise they are auto-detected
and printed so you can confirm them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image

from . import config

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LABEL_HINTS = ["dx", "diagnosis", "disease", "label", "class", "condition", "category", "target", "lesion_type", "type"]
GROUP_HINTS = ["lesion_id", "patient_id", "patient", "subject_id", "case_id"]


def read_metadata(path: Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError as e:
            last = e
    raise last  # type: ignore[misc]


def zip_image_index(z: zipfile.ZipFile) -> Dict[str, str]:
    """Map several normalised keys (stem, basename, relative path; lowercase) -> member name."""
    idx: Dict[str, str] = {}
    dup = set()
    for n in z.namelist():
        if n.endswith("/") or "__MACOSX" in n:
            continue
        p = PurePosixPath(n)
        if p.suffix.lower() not in IMG_EXT:
            continue
        for key in {p.stem.lower(), p.name.lower(), n.lower()}:
            if key in idx and idx[key] != n:
                dup.add(key)
            idx.setdefault(key, n)
    for k in dup:  # ambiguous keys must not silently match the wrong file
        idx.pop(k, None)
    return idx


def match_series(values: pd.Series, idx: Dict[str, str]) -> pd.Series:
    def one(v):
        if pd.isna(v):
            return None
        s = str(v).strip().lower().replace("\\", "/")
        return idx.get(s) or idx.get(PurePosixPath(s).name) or idx.get(PurePosixPath(s).stem)
    return values.map(one)


def detect_image_col(df: pd.DataFrame, idx: Dict[str, str], forced: Optional[str]) -> str:
    if forced:
        if forced not in df.columns:
            sys.exit(f"Image column '{forced}' not in metadata columns: {list(df.columns)}")
        return forced
    best, best_frac = None, 0.0
    for c in df.columns:
        if df[c].dtype.kind in "fc":
            continue
        sample = df[c].dropna().head(2000)
        if sample.empty:
            continue
        frac = match_series(sample, idx).notna().mean()
        if frac > best_frac:
            best, best_frac = c, frac
    if best is None or best_frac < 0.5:
        sys.exit("Could not auto-detect the image-ID column (no column matches >=50% of the zip's image names). "
                 "Set METADATA_IMAGE_COL in .env after running `inspect`.")
    return best


def detect_label_col(df: pd.DataFrame, image_col: str, forced: Optional[str]) -> str:
    if forced:
        if forced not in df.columns:
            sys.exit(f"Label column '{forced}' not in metadata columns: {list(df.columns)}")
        return forced
    low = {c.lower(): c for c in df.columns}
    for h in LABEL_HINTS:
        if h in low and low[h] != image_col and 2 <= df[low[h]].nunique() <= 200:
            return low[h]
    sys.exit("Could not auto-detect the disease-label column. Columns are: "
             f"{list(df.columns)}\nSet METADATA_LABEL_COL in .env (or --label-col).")


def cmd_inspect(a) -> None:
    zpath, mpath = Path(a.zip), Path(a.metadata)
    df = read_metadata(mpath)
    print(f"\n== metadata: {mpath}  rows={len(df)} cols={len(df.columns)}")
    for c in df.columns:
        ex = df[c].dropna().astype(str).head(3).tolist()
        print(f"  - {c:30s} dtype={str(df[c].dtype):9s} unique={df[c].nunique():6d} missing={df[c].isna().sum():6d} e.g. {ex}")
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        ext = Counter(PurePosixPath(n).suffix.lower() for n in names)
        print(f"\n== zip: {zpath}  members={len(names)} extensions={dict(ext)}")
        print("  first members:", names[:5])
        idx = zip_image_index(z)
    img_col = detect_image_col(df, idx, a.image_col or os.environ.get("METADATA_IMAGE_COL"))
    matched = match_series(df[img_col], idx)
    print(f"\n== detected image-id column: '{img_col}'  matched {matched.notna().sum()}/{len(df)} rows to files in the zip")
    low = {c.lower(): c for c in df.columns}
    cands = [low[h] for h in LABEL_HINTS if h in low]
    print("== candidate label columns:", cands or "none by name - choose manually")
    for c in cands[:3]:
        print(f"\n   value counts for '{c}':")
        print(df[c].value_counts(dropna=False).to_string())
    groups = [low[h] for h in GROUP_HINTS if h in low]
    print("\n== candidate group columns (to prevent same-lesion/patient leakage across splits):", groups or "none")


def _split(df: pd.DataFrame, group_col: Optional[str], val: float, test: float, seed: int) -> pd.Series:
    """Stratified, group-aware train/val/test split. Classes with <3 samples stay in train (reported)."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
    split = pd.Series("train", index=df.index)
    counts = df["label"].value_counts()
    rare = counts[counts < 3].index
    work = df[~df["label"].isin(rare)]
    if len(rare):
        print(f"WARNING: classes with <3 images cannot be split and stay in train: {dict(counts[rare])}")

    def carve(frame: pd.DataFrame, frac: float, s: int):
        if frame.empty or frac <= 0:
            return frame.index[:0]
        y = frame["label"]
        if group_col and group_col in frame.columns and frame[group_col].notna().all():
            k = max(2, int(round(1 / frac)))
            sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=s)
            _, te = next(sgkf.split(frame, y, groups=frame[group_col].astype(str)))
            return frame.index[te]
        n_te = max(int(round(frac * len(frame))), y.nunique())
        sss = StratifiedShuffleSplit(n_splits=1, test_size=min(n_te, len(frame) - y.nunique()), random_state=s)
        _, te = next(sss.split(frame, y))
        return frame.index[te]

    test_idx = carve(work, test, seed)
    split.loc[test_idx] = "test"
    rest = work.drop(test_idx)
    val_idx = carve(rest, val / (1 - test), seed + 1)
    split.loc[val_idx] = "val"
    return split


def cmd_build(a) -> None:
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    df = read_metadata(Path(a.metadata))
    with zipfile.ZipFile(a.zip) as z:
        idx = zip_image_index(z)
        img_col = detect_image_col(df, idx, a.image_col or os.environ.get("METADATA_IMAGE_COL"))
        label_col = detect_label_col(df, img_col, a.label_col or os.environ.get("METADATA_LABEL_COL"))
        group_col = a.group_col or os.environ.get("METADATA_GROUP_COL") or None
        if group_col and group_col not in df.columns:
            sys.exit(f"Group column '{group_col}' not found.")
        print(f"image column = {img_col!r} | label column = {label_col!r} | group column = {group_col!r}")
        df = df.copy()
        df["_member"] = match_series(df[img_col], idx)
        n0 = len(df)
        df = df[df["_member"].notna() & df[label_col].notna()]
        print(f"rows with image in zip and non-missing label: {len(df)}/{n0}")
        df = df.drop_duplicates(subset=["_member"])
        rel_paths, widths, heights, ok = [], [], [], []
        for member in df["_member"]:
            name = re.sub(r"[^A-Za-z0-9._-]", "_", PurePosixPath(member).name)  # basename only: no zip-slip
            dest = out / "images" / name
            try:
                if not dest.exists():
                    with z.open(member) as src, open(dest, "wb") as dst:
                        dst.write(src.read())
                with Image.open(dest) as im:
                    im.verify()
                with Image.open(dest) as im:
                    w, h = im.size
                rel_paths.append(f"images/{name}"); widths.append(w); heights.append(h); ok.append(True)
            except Exception as e:  # corrupted image
                print(f"  skipping unreadable image {member}: {e}")
                rel_paths.append(None); widths.append(None); heights.append(None); ok.append(False)
    df["image_path"], df["width"], df["height"] = rel_paths, widths, heights
    df = df[ok].copy()
    df["label"] = df[label_col].astype(str).str.strip()
    classes = sorted(df["label"].unique())
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(classes)})
    df = df.reset_index(drop=True)
    df["split"] = _split(df, group_col, a.val_size, a.test_size, a.seed)

    if a.cache_size:
        cdir = out / f"images_{a.cache_size}"; cdir.mkdir(exist_ok=True)
        cached = []
        for rel in df["image_path"]:
            dest = cdir / Path(rel).name
            if not dest.exists():
                with Image.open(out / rel) as im:
                    im = im.convert("RGB"); w, h = im.size; s = a.cache_size / min(w, h)
                    if s < 1:
                        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
                    im.save(dest.with_suffix(".jpg"), quality=95)
            cached.append(f"images_{a.cache_size}/{dest.with_suffix('.jpg').name}")
        df["train_path"] = cached
    else:
        df["train_path"] = df["image_path"]

    df = df.drop(columns=["_member"])
    manifest = out / "manifest.csv"
    df.to_csv(manifest, index=False)
    counts = df["label"].value_counts().to_dict()
    (out / "classes.json").write_text(json.dumps({"classes": classes, "counts": counts}, indent=2))
    version = hashlib.sha256(manifest.read_bytes()).hexdigest()[:12]
    info = {"dataset_version": version, "source_zip": str(a.zip), "source_metadata": str(a.metadata),
            "image_column": img_col, "label_column": label_col, "group_column": group_col, "seed": a.seed,
            "n_images": int(len(df)), "n_classes": len(classes), "split_counts": df["split"].value_counts().to_dict(),
            "split_class_counts": df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict("index")}
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2, default=str))
    template = {"name": "TEMPLATE - fill with a clinician-approved protocol", "enabled": False,
                "low_confidence_threshold": 0.5, "class_risk": {c: None for c in classes},
                "allowed_values": ["Low Risk", "Moderate Risk", "High Risk"]}
    (config.CONFIG_DIR / "risk_protocol.template.json").write_text(json.dumps(template, indent=2))
    print(f"\nWrote {manifest}\nclasses ({len(classes)}): {classes}\nsplit counts: {info['split_counts']}\ndataset_version: {version}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["inspect", "build"])
    ap.add_argument("--zip", default=os.environ.get("DATASET_ZIP"))
    ap.add_argument("--metadata", default=os.environ.get("DATASET_METADATA"))
    ap.add_argument("--out", default=str(config.PROCESSED_DIR))
    ap.add_argument("--image-col"); ap.add_argument("--label-col"); ap.add_argument("--group-col")
    ap.add_argument("--val-size", type=float, default=0.15); ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-size", type=int, default=0, help="also write copies with shorter side N px (faster CPU training)")
    a = ap.parse_args(argv)
    if not a.zip or not Path(a.zip).exists():
        sys.exit(f"Dataset zip not found: {a.zip!r}. Set DATASET_ZIP in .env.")
    if not a.metadata or not Path(a.metadata).exists():
        sys.exit(f"Metadata CSV not found: {a.metadata!r}. Set DATASET_METADATA in .env.")
    (cmd_inspect if a.command == "inspect" else cmd_build)(a)


if __name__ == "__main__":
    main()
