"""Unimodal and multimodal classifiers.

- fusion: none      -> single modality, encoder + linear head
- fusion: concat    -> one encoder per modality, concatenated features + MLP head (late/feature fusion)
- fusion: attention -> placeholder for the thesis method: modality-level attention weights over the
                       per-modality features (simple version, to be replaced/extended later)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import build_encoder


class ModalityAttentionFusion(nn.Module):
    """Learns a softmax weight per modality from the features themselves; returns the weighted sum."""

    def __init__(self, dim: int, n_modalities: int, hidden: int = 128):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.n = n_modalities

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # feats: [B, M, D]
        w = torch.softmax(self.score(feats).squeeze(-1), dim=1)  # [B, M]
        return (feats * w.unsqueeze(-1)).sum(dim=1), w


class MultimodalClassifier(nn.Module):
    def __init__(self, modalities: list[str], num_classes: int, backbone: str, pretrained: bool,
                 fusion: str = "concat", dropout: float = 0.3):
        super().__init__()
        self.modalities = list(modalities)
        self.fusion = fusion if len(self.modalities) > 1 else "none"

        encoders, dims = {}, []
        for m in self.modalities:
            enc, d = build_encoder(backbone, pretrained)
            encoders[m] = enc
            dims.append(d)
        self.encoders = nn.ModuleDict(encoders)

        if self.fusion in ("none", "concat"):
            in_dim = sum(dims)
        elif self.fusion == "attention":
            assert len(set(dims)) == 1, "attention fusion needs equal feature dims"
            in_dim = dims[0]
            self.attn = ModalityAttentionFusion(in_dim, len(self.modalities))
        else:
            raise ValueError(f"Unknown fusion '{fusion}'")

        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, num_classes))
        self.last_modality_weights: torch.Tensor | None = None

    def encode(self, modality: str, x: torch.Tensor) -> torch.Tensor:
        """[B,3,H,W] -> [B,D]; a stack of slices [B,K,3,H,W] goes through the same (shared) encoder and
        the K slice features are averaged (no attention: slice attention belongs to the proposed method)."""
        if x.dim() == 5:
            b, k = x.shape[:2]
            return self.encoders[modality](x.flatten(0, 1)).view(b, k, -1).mean(dim=1)
        return self.encoders[modality](x)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        feats = [self.encode(m, inputs[m]) for m in self.modalities]
        if self.fusion == "attention":
            fused, w = self.attn(torch.stack(feats, dim=1))
            self.last_modality_weights = w.detach()
        else:
            fused = torch.cat(feats, dim=1)
        return self.head(fused)


def build_model(cfg: dict) -> nn.Module:
    if cfg["model"].get("fusion") == "hierarchical":
        from .attention import HierarchicalAttentionModel
        mods = cfg["model"]["modalities"]
        return HierarchicalAttentionModel(
            modalities=mods,
            modality_types={m: cfg["modalities"][m]["type"] for m in mods},
            num_classes=len(cfg["task"]["class_names"]),
            backbone=cfg["train"]["backbone"],
            pretrained=cfg["train"]["pretrained"],
            attention=cfg["model"].get("attention"),
            dropout=float(cfg["model"].get("dropout", 0.3)),
        )
    return MultimodalClassifier(
        modalities=cfg["model"]["modalities"],
        num_classes=len(cfg["task"]["class_names"]),
        backbone=cfg["train"]["backbone"],
        pretrained=cfg["train"]["pretrained"],
        fusion=cfg["model"].get("fusion", "concat"),
    )
