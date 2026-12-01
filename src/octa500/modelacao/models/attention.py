"""Hierarchical attention model for multimodal OCT + OCTA classification (proposed method).

Three input branches (one ResNet encoder each, ImageNet-pretrained):
    octa_proj        OCTA en-face projections          -> feature map  [B, d, h, w]  -> h*w tokens
    oct_proj         OCT en-face projections           -> feature map  [B, d, h, w]  -> h*w tokens
    oct_bscan_stack  K B-scans spread over the volume  -> one vector per slice        -> K tokens

Three attention levels, each switchable (configs/models/hierarchical.yaml -> model.attention):
    B  slice_attention   gated attention pooling over the K B-scans (attention-based MIL) instead of the mean
    C  cross_attention   bidirectional cross-modal attention: the tokens of each modality attend to the tokens of
                         the other modalities. OCT and OCTA en-face maps are co-registered, so both receive the
                         SAME 2-D positional encoding (the model can relate a vascular region to the structure at
                         the same retinal location); B-scan tokens receive a 1-D slice-position encoding.
    A  modality_gate     per-exam softmax weight for each modality before combining (adaptive contribution)
With all three switched off the model is a projected late fusion (mean over slices, concatenation).

Attention weights of the last forward pass are kept in `self.last_attention` for interpretability.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import build_encoder


def sincos_2d(h: int, w: int, dim: int, device) -> torch.Tensor:
    """Fixed 2-D sine-cosine positional encoding [h*w, dim] (shared by co-registered en-face maps)."""
    assert dim % 4 == 0
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                          torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4)))
    out = [torch.sin(y.flatten()[:, None] * omega), torch.cos(y.flatten()[:, None] * omega),
           torch.sin(x.flatten()[:, None] * omega), torch.cos(x.flatten()[:, None] * omega)]
    return torch.cat(out, dim=1)


def sincos_1d(n: int, dim: int, device) -> torch.Tensor:
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    omega = 1.0 / (10000 ** (torch.arange(dim // 2, device=device, dtype=torch.float32) / (dim // 2)))
    return torch.cat([torch.sin(pos * omega), torch.cos(pos * omega)], dim=1)


class GatedAttentionPool(nn.Module):
    """Attention-based MIL pooling with gating (Ilse et al., 2018): weights over a set of tokens."""

    def __init__(self, dim: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid())
        self.w = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # x [B, K, d]
        a = torch.softmax(self.w(self.drop(self.v(x) * self.u(x))).squeeze(-1), dim=1)  # [B, K]
        return (a.unsqueeze(-1) * x).sum(1), a


class CrossModalBlock(nn.Module):
    """Tokens of one modality (queries) attend to the tokens of the other modalities (keys/values)."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, w = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), need_weights=True,
                           average_attn_weights=True)
        q = q + out
        q = q + self.ff(self.norm_ff(q))
        return q, w


class HierarchicalAttentionModel(nn.Module):
    EN_FACE = ("octa_proj", "oct_proj")

    def __init__(self, modalities: list[str], modality_types: dict[str, str], num_classes: int, backbone: str,
                 pretrained: bool, attention: dict | None = None, dropout: float = 0.3):
        super().__init__()
        att = attention or {}
        self.modalities = list(modalities)
        self.types = {m: modality_types[m] for m in self.modalities}
        self.use_slice = bool(att.get("slice_attention", True))
        self.use_cross = bool(att.get("cross_attention", True))
        self.use_gate = bool(att.get("modality_gate", True))
        self.shared_pos = bool(att.get("shared_enface_position", True))
        d = int(att.get("dim", 128))
        heads = int(att.get("heads", 4))
        adrop = float(att.get("dropout", 0.1))
        self.dim = d

        self.encoders = nn.ModuleDict()
        self.proj = nn.ModuleDict()
        for m in self.modalities:
            enc, c = build_encoder(backbone, pretrained, return_maps=True)
            self.encoders[m] = enc
            self.proj[m] = nn.Conv2d(c, d, kernel_size=1)
        self.type_embed = nn.ParameterDict({m: nn.Parameter(torch.zeros(d)) for m in self.modalities})

        if self.use_cross and len(self.modalities) > 1:
            self.cross = nn.ModuleDict({m: CrossModalBlock(d, heads, adrop) for m in self.modalities})
        else:
            self.use_cross = False
        if self.use_slice:
            self.slice_pool = nn.ModuleDict({m: GatedAttentionPool(d, dropout=adrop)
                                             for m in self.modalities if self.types[m] == "bscan_stack"})
        if self.use_gate and len(self.modalities) > 1:
            self.gate = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
            head_in = d
        else:
            self.use_gate = False
            head_in = d * len(self.modalities)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(head_in, num_classes))
        self.last_attention: dict = {}
        self.last_modality_weights: torch.Tensor | None = None

    # ---- new (non-encoder) parameters get a higher learning rate in train.py ----
    def new_parameters(self):
        enc = {id(p) for p in self.encoders.parameters()}
        return [p for p in self.parameters() if id(p) not in enc]

    def _tokens(self, m: str, x: torch.Tensor) -> torch.Tensor:
        """Return tokens [B, T, d] (with positional + modality-type encodings)."""
        if self.types[m] == "bscan_stack":
            b, k = x.shape[:2]
            f = self.proj[m](self.encoders[m](x.flatten(0, 1)))          # [B*K, d, h, w]
            t = f.mean(dim=(2, 3)).view(b, k, self.dim)                    # one token per slice
            t = t + sincos_1d(k, self.dim, t.device)
        else:
            f = self.proj[m](self.encoders[m](x))                           # [B, d, h, w]
            b, _, h, w = f.shape
            t = f.flatten(2).transpose(1, 2)                                # [B, h*w, d]
            if self.shared_pos:
                t = t + sincos_2d(h, w, self.dim, t.device)                 # same grid for OCT and OCTA en-face
        return t + self.type_embed[m]

    def _pool(self, m: str, t: torch.Tensor) -> torch.Tensor:
        if self.types[m] == "bscan_stack" and self.use_slice:
            z, a = self.slice_pool[m](t)
            self.last_attention[f"slices:{m}"] = a.detach()
            return z
        return t.mean(dim=1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        self.last_attention = {}
        tokens = {m: self._tokens(m, inputs[m]) for m in self.modalities}
        if self.use_cross:
            updated = {}
            for m in self.modalities:
                kv = torch.cat([tokens[o] for o in self.modalities if o != m], dim=1)
                updated[m], w = self.cross[m](tokens[m], kv)
                self.last_attention[f"cross:{m}"] = w.detach()
            tokens = updated
        z = torch.stack([self._pool(m, tokens[m]) for m in self.modalities], dim=1)   # [B, M, d]
        if self.use_gate:
            w = torch.softmax(self.gate(z).squeeze(-1), dim=1)                      # [B, M]
            self.last_modality_weights = w.detach()
            fused = (w.unsqueeze(-1) * z).sum(1)
        else:
            self.last_modality_weights = None
            fused = z.flatten(1)
        return self.head(fused)


def count_parameters(model: nn.Module) -> dict:
    enc = sum(p.numel() for p in model.encoders.parameters())
    tot = sum(p.numel() for p in model.parameters())
    return {"total": tot, "encoders": enc, "fusion_and_head": tot - enc}


__all__ = ["HierarchicalAttentionModel", "count_parameters", "sincos_2d", "sincos_1d"]
