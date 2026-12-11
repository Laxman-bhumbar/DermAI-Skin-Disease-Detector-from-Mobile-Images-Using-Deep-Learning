"""Explainability (PDF section 9): Grad-CAM, Grad-CAM++, saliency maps, ViT attention rollout.
Implemented directly with PyTorch hooks (no extra dependency)."""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .models import ARCHS, gradcam_target_layer


def _to_spatial(act: torch.Tensor, layout: str, has_cls: bool) -> torch.Tensor:
    """Convert a layer activation to (B, C, H, W)."""
    if layout == "nchw" and act.dim() == 4:
        return act
    if layout == "nhwc" and act.dim() == 4:
        return act.permute(0, 3, 1, 2)
    if act.dim() == 3:  # tokens (B, N, C)
        if has_cls:
            act = act[:, 1:, :]
        b, n, c = act.shape
        s = int(round(n ** 0.5))
        return act[:, : s * s, :].reshape(b, s, s, c).permute(0, 3, 1, 2)
    raise ValueError(f"Unsupported activation shape {tuple(act.shape)}")


class GradCAM:
    def __init__(self, model: torch.nn.Module, arch: str):
        self.model, self.arch = model, arch
        cfg = ARCHS[arch]
        self.layout, self.has_cls = cfg["layout"], cfg.get("cls", False)
        self.layer = gradcam_target_layer(model, arch)
        self._act = self._grad = None
        self._h = self.layer.register_forward_hook(self._fwd)

    def _fwd(self, _m, _i, out):
        self._act = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grad", g))

    def close(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None, plus: bool = False) -> Tuple[np.ndarray, int, torch.Tensor]:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            idx = int(logits.argmax(1)) if class_idx is None else int(class_idx)
            logits[0, idx].backward()
        A = _to_spatial(self._act.detach(), self.layout, self.has_cls)
        G = _to_spatial(self._grad.detach(), self.layout, self.has_cls)
        if plus:
            g2, g3 = G ** 2, G ** 3
            alpha = g2 / (2 * g2 + A.sum((2, 3), keepdim=True) * g3 + 1e-8)
            w = (alpha * F.relu(G)).sum((2, 3), keepdim=True)
        else:
            w = G.mean((2, 3), keepdim=True)
        cam = F.relu((w * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, idx, logits.detach()


def saliency_map(model: torch.nn.Module, x: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
    model.eval()
    x = x.clone().requires_grad_(True)
    with torch.enable_grad():
        logits = model(x)
        idx = int(logits.argmax(1)) if class_idx is None else int(class_idx)
        model.zero_grad(set_to_none=True)
        logits[0, idx].backward()
    sal = x.grad.detach().abs().max(1)[0][0].cpu().numpy()
    sal = cv2.GaussianBlur(sal, (0, 0), 2)
    return (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)


@torch.no_grad()
def attention_rollout(model: torch.nn.Module, arch: str, x: torch.Tensor) -> np.ndarray:
    """Attention rollout for plain ViT/DeiT. Not available for CNNs or Swin."""
    if arch not in ("vit_small", "vit_base", "deit_small"):
        raise ValueError("Attention rollout is only implemented for ViT/DeiT")
    attns, hooks = [], []
    for blk in model.blocks:
        blk.attn.fused_attn = False  # make timm expose the softmax matrix through attn_drop
        hooks.append(blk.attn.attn_drop.register_forward_hook(lambda _m, _i, o: attns.append(o.detach())))
    try:
        model.eval()(x)
    finally:
        for h in hooks:
            h.remove()
    result = torch.eye(attns[0].shape[-1], device=x.device)[None]
    for a in attns:
        a = a.mean(1)
        a = a + torch.eye(a.shape[-1], device=a.device)
        a = a / a.sum(-1, keepdim=True)
        result = a @ result
    mask = result[0, 0, 1:]
    s = int(round(mask.numel() ** 0.5))
    m = mask[: s * s].reshape(1, 1, s, s)
    m = F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return (m - m.min()) / (m.max() - m.min() + 1e-8)


def heatmap_overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    cam_r = cv2.resize(cam.astype(np.float32), (rgb.shape[1], rgb.shape[0]))
    hm = cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return cv2.addWeighted(hm, alpha, rgb, 1 - alpha, 0)


def lesion_overlap(cam: np.ndarray, mask: Optional[np.ndarray], top_frac: float = 0.2) -> Optional[float]:
    """Explainable-AI metric: fraction of the top-attention pixels that fall inside the lesion mask."""
    if mask is None or mask.max() == 0:
        return None
    m = cv2.resize((mask > 0).astype(np.uint8), (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    thr = np.quantile(cam, 1 - top_frac)
    top = cam >= thr
    return float((top & m).sum() / max(top.sum(), 1))
