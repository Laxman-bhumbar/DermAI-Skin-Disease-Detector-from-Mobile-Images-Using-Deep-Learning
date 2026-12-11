"""Model zoo (PDF section 7) built on timm so every architecture shares one interface."""
from __future__ import annotations

from typing import Dict

import torch.nn as nn

# key -> timm name, Grad-CAM target accessor, activation layout, whether tokens include a CLS token
ARCHS: Dict[str, dict] = {
    "resnet50": dict(timm="resnet50", family="cnn", layout="nchw", size=224),
    "densenet121": dict(timm="densenet121", family="cnn", layout="nchw", size=224),
    "efficientnet_b0": dict(timm="efficientnet_b0", family="cnn", layout="nchw", size=224),
    "mobilenetv3": dict(timm="mobilenetv3_large_100", family="cnn", layout="nchw", size=224),
    "convnext_tiny": dict(timm="convnext_tiny", family="cnn", layout="nchw", size=224),
    "vit_small": dict(timm="vit_small_patch16_224", family="transformer", layout="tokens", cls=True, size=224),
    "vit_base": dict(timm="vit_base_patch16_224", family="transformer", layout="tokens", cls=True, size=224),
    "deit_small": dict(timm="deit_small_patch16_224", family="transformer", layout="tokens", cls=True, size=224),
    "swin_tiny": dict(timm="swin_tiny_patch4_window7_224", family="transformer", layout="nhwc", size=224),
}


def build_model(arch: str, num_classes: int, pretrained: bool = True, drop_rate: float = 0.2) -> nn.Module:
    import timm
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch '{arch}'. Choose from {sorted(ARCHS)}")
    return timm.create_model(ARCHS[arch]["timm"], pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Transfer-learning helper: freeze everything except the classifier head (or unfreeze all)."""
    head = {id(p) for p in model.get_classifier().parameters()}
    for p in model.parameters():
        p.requires_grad = True if trainable else (id(p) in head)


def gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    if arch == "resnet50":
        return model.layer4[-1]
    if arch == "densenet121":
        return model.features
    if arch == "efficientnet_b0":
        return model.bn2
    if arch == "mobilenetv3":
        return model.blocks[-1]
    if arch == "convnext_tiny":
        return model.stages[-1]
    if arch in ("vit_small", "vit_base", "deit_small"):
        return model.blocks[-1].norm1
    if arch == "swin_tiny":
        return model.layers[-1].blocks[-1].norm1
    raise ValueError(arch)
