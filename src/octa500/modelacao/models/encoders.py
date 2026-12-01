"""CNN backbones that map a 3-channel image to a pooled feature vector."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

_BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}


def build_encoder(name: str, pretrained: bool = True, return_maps: bool = False) -> tuple[nn.Module, int]:
    """Return (encoder, feature_dim). The encoder outputs a pooled [B, feature_dim] tensor, or the last feature
    map [B, feature_dim, h, w] if return_maps=True (used by the attention model)."""
    if name not in _BACKBONES:
        raise ValueError(f"Unknown backbone '{name}'. Options: {list(_BACKBONES)}")
    fn, weights = _BACKBONES[name]
    net = fn(weights=weights if pretrained else None)
    if return_maps:
        if name.startswith("resnet"):
            dim = net.fc.in_features
            return nn.Sequential(*list(net.children())[:-2]), dim
        dim = net.classifier[-1].in_features
        return net.features, dim

    if name.startswith("resnet"):
        dim = net.fc.in_features
        net.fc = nn.Identity()
    else:  # efficientnet
        dim = net.classifier[-1].in_features
        net.classifier = nn.Identity()
    return net, dim
