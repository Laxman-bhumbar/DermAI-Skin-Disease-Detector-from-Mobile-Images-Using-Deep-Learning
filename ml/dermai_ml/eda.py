"""Exploratory data analysis on the prepared manifest: class distribution, image sizes, split balance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import config


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default=str(config.PROCESSED_DIR / "manifest.csv"))
    a = ap.parse_args(argv)
    m = Path(a.manifest); df = pd.read_csv(m)
    counts = df["label"].value_counts()
    rep = {"n_images": len(df), "n_classes": int(counts.size), "class_counts": counts.to_dict(),
           "imbalance_ratio_max_to_min": float(counts.max() / counts.min()),
           "split_counts": df["split"].value_counts().to_dict(),
           "split_by_class": df.groupby(["label", "split"]).size().unstack(fill_value=0).to_dict("index"),
           "image_size": {"width": df["width"].describe().to_dict(), "height": df["height"].describe().to_dict()},
           "missing_values": {c: int(v) for c, v in df.isna().sum().items() if v}}
    for col in ("age", "sex", "gender", "localization", "body_location", "dataset"):
        if col in df.columns:
            rep[f"distribution_{col}"] = df[col].astype(str).value_counts().head(25).to_dict()
    out = m.parent / "eda_report.json"; out.write_text(json.dumps(rep, indent=2, default=str))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        counts.sort_values().plot.barh(ax=ax[0]); ax[0].set_title("Images per class")
        ax[1].scatter(df["width"], df["height"], s=4, alpha=.4); ax[1].set_title("Image dimensions"); ax[1].set_xlabel("width"); ax[1].set_ylabel("height")
        plt.tight_layout(); plt.savefig(m.parent / "eda_report.png", dpi=130)
    except ImportError:
        pass
    print(json.dumps(rep, indent=2, default=str)); print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
