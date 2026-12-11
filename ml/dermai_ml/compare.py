"""Model comparison table over every artifact (PDF sections 7, 10, 12). No torch required.
  python -m dermai_ml.compare   -> ml/artifacts/comparison.{csv,md,json} and best_model.json"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import config

COLS = ["test_accuracy", "test_balanced_accuracy", "test_macro_f1", "test_mcc", "test_auc_ovr_macro", "test_ece"]


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for meta in sorted(root.glob("*/metadata.json")):
        m = json.loads(meta.read_text())
        met = m.get("metrics", {})
        tm = meta.parent / "test_metrics.json"
        sens = None
        if tm.exists():
            t = json.loads(tm.read_text()); sens = t.get("macro_sensitivity")
            spec = t.get("macro_specificity")
        else:
            spec = None
        rows.append({"artifact": meta.parent.name, "type": m.get("type"), "arch": m.get("arch", "ensemble"),
                     "dataset_version": m.get("dataset_version"), "created": m.get("created"),
                     **{c: met.get(c) for c in COLS}, "test_macro_sensitivity": sens, "test_macro_specificity": spec})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--artifact-root", default=str(config.ARTIFACT_DIR))
    ap.add_argument("--select-by", default="test_macro_f1")
    a = ap.parse_args(argv)
    root = Path(a.artifact_root)
    df = collect(root)
    if df.empty:
        raise SystemExit(f"No trained artifacts found in {root}. Train models first.")
    df = df.sort_values(a.select_by, ascending=False).reset_index(drop=True)
    df.to_csv(root / "comparison.csv", index=False)
    try:
        md = df.to_markdown(index=False, floatfmt=".4f")
    except ImportError:  # tabulate not installed
        md = df.to_string(index=False)
    (root / "comparison.md").write_text(md)
    (root / "comparison.json").write_text(df.to_json(orient="records", indent=2))
    best = df.iloc[0].to_dict()
    (root / "best_model.json").write_text(json.dumps({"selected_by": a.select_by, "best": best,
        "note": "Selected on held-out test split of THIS dataset; not a clinical-validity claim."}, indent=2, default=str))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        ax = df.set_index("artifact")[["test_macro_f1", "test_balanced_accuracy", "test_accuracy"]].plot.bar(figsize=(9, 4.5))
        ax.set_ylabel("score"); ax.set_title("Model comparison (held-out test split)"); plt.tight_layout()
        plt.savefig(root / "comparison.png", dpi=130)
    except ImportError:
        pass
    print(df.to_string(index=False)); print(f"\nBest by {a.select_by}: {best['artifact']}")


if __name__ == "__main__":
    main()
