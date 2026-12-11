"""Inference for single and ensemble artifacts, with calibrated confidence and explainability."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from .engine import softmax_np
from .gradcam import GradCAM, attention_rollout, heatmap_overlay, lesion_overlap, saliency_map
from .models import ARCHS, build_model
from .preprocessing import PreprocessConfig, preprocess_image


class _Member:
    def __init__(self, art_dir: Path, device: torch.device):
        self.dir = Path(art_dir)
        self.meta = json.loads((self.dir / "metadata.json").read_text())
        self.arch = self.meta["arch"]
        self.classes: List[str] = self.meta["classes"]
        self.cfg = PreprocessConfig.from_dict(self.meta["preprocess"])
        self.temperature = float(self.meta.get("temperature", 1.0))
        self.model = build_model(self.arch, len(self.classes), pretrained=False)
        self.model.load_state_dict(torch.load(self.dir / "model.pt", map_location=device))
        self.model.to(device).eval()


class Predictor:
    def __init__(self, artifact_dir: str | Path, device: str = "cpu"):
        self.dir = Path(artifact_dir)
        self.device = torch.device(device)
        self.meta = json.loads((self.dir / "metadata.json").read_text())
        self.is_ensemble = self.meta.get("type") == "ensemble"
        if self.is_ensemble:
            self.members = [_Member(self.dir / m["path"] if not Path(m["path"]).is_absolute() else Path(m["path"]), self.device)
                            for m in self.meta["members"]]
            self.weights = np.array([m.get("weight", 1.0) for m in self.meta["members"]], dtype=float)
            self.weights /= self.weights.sum()
        else:
            self.members = [_Member(self.dir, self.device)]
            self.weights = np.array([1.0])
        self.classes = self.members[0].classes
        self.name = self.meta.get("name", self.dir.name)

    @torch.no_grad()
    def _probs(self, rgb, bbox):
        outs, first_disp = [], None
        for m in self.members:
            disp, chw = preprocess_image(rgb, m.cfg, bbox)
            first_disp = disp if first_disp is None else first_disp
            x = torch.from_numpy(chw)[None].to(self.device)
            outs.append(softmax_np(m.model(x).float().cpu().numpy(), m.temperature)[0])
        return np.average(np.stack(outs), axis=0, weights=self.weights), first_disp

    def predict(self, rgb: np.ndarray, bbox: Optional[Sequence[int]] = None, topn: int = 3, explain: bool = True,
                lesion_mask: Optional[np.ndarray] = None) -> dict:
        probs, disp = self._probs(rgb, bbox)
        order = np.argsort(-probs)
        top = [{"label": self.classes[i], "probability": float(probs[i])} for i in order[:topn]]
        ent = float(-(probs * np.log(probs + 1e-12)).sum() / np.log(len(probs))) if len(probs) > 1 else 0.0
        margin = float(probs[order[0]] - probs[order[1]]) if len(probs) > 1 else 1.0
        res = {"label": top[0]["label"], "confidence": top[0]["probability"], "top_n": top,
               "all_probabilities": {c: float(p) for c, p in zip(self.classes, probs)},
               "uncertainty": {"normalized_entropy": ent, "top1_top2_margin": margin},
               "model_name": self.name, "preprocessed": disp, "explanations": {}}
        if explain:
            m = max(zip(self.members, self.weights), key=lambda t: t[1])[0]  # explain the highest-weight member
            _, chw = preprocess_image(rgb, m.cfg, bbox)
            x = torch.from_numpy(chw)[None].to(self.device)
            idx = int(order[0])
            gc = GradCAM(m.model, m.arch)
            try:
                cam, _, _ = gc(x, idx)
                camp, _, _ = gc(x, idx, plus=True)
            finally:
                gc.close()
            res["explanations"]["gradcam"] = heatmap_overlay(disp, cam)
            res["explanations"]["gradcam_pp"] = heatmap_overlay(disp, camp)
            res["explanations"]["saliency"] = heatmap_overlay(disp, saliency_map(m.model, x, idx))
            if ARCHS[m.arch]["family"] == "transformer" and m.arch != "swin_tiny":
                try:
                    res["explanations"]["attention"] = heatmap_overlay(disp, attention_rollout(m.model, m.arch, x))
                except Exception:
                    pass
            res["explanation_model"] = m.arch
            res["lesion_overlap_top20"] = lesion_overlap(cam, lesion_mask) if lesion_mask is not None else None
        return res
