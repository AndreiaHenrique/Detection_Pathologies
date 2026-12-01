"""Inference + explanation used by the prototype (app/app.py).

Loads a trained checkpoint, preprocesses user images exactly like training, returns class
probabilities and one Grad-CAM heatmap per modality.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .dataset import build_transforms, modality_size, preprocess_bscan
from .models import build_model


def _as_uint8_gray(img) -> np.ndarray:
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    if isinstance(img, np.ndarray):
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        img = Image.fromarray(img)
    return np.asarray(img.convert("L"), dtype=np.uint8)


def _to_gray_array(img, size: int, mcfg: dict | None = None) -> np.ndarray:
    """Same image preprocessing as training (incl. retina crop for B-scans). Returns float [0,1]."""
    arr = _as_uint8_gray(img)
    if mcfg is not None and mcfg.get("type") == "bscan":
        out = preprocess_bscan(arr, mcfg, size)
    else:
        out = np.asarray(Image.fromarray(arr).resize((size, size), Image.BILINEAR), dtype=np.uint8)
    return out.astype(np.float32) / 255.0


def images_to_tensor(images: list, size: int, mcfg: dict | None = None) -> torch.Tensor:
    """1–3 grayscale images -> [3, H, W] (missing channels are filled by repeating the last image)."""
    images = [im for im in images if im is not None]
    if not images:
        raise ValueError("At least one image is required for this modality")
    chans = [_to_gray_array(im, size, mcfg) for im in images[:3]]
    while len(chans) < 3:
        chans.append(chans[-1])
    return torch.from_numpy(np.stack(chans))


def _last_conv(encoder: torch.nn.Module) -> torch.nn.Module:
    last = None
    for m in encoder.modules():
        if isinstance(m, torch.nn.Conv2d):
            last = m
    return last


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        self.cfg = ckpt["config"]
        self.cfg["train"]["pretrained"] = False  # weights come from the checkpoint
        self.model = build_model(self.cfg)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()
        self.device = device
        self.class_names = self.cfg["task"]["class_names"]
        self.modalities = self.cfg["model"]["modalities"]
        self.size = self.cfg["data"]["image_size"]
        for m in self.modalities:
            if self.cfg["modalities"][m]["type"] == "bscan_stack":
                raise NotImplementedError("The prototype does not support bscan_stack models yet")
        norm = ckpt.get("norm_stats") or {}
        self.transforms = {m: build_transforms(False, False, "none", *norm.get(m, (None, None)))
                           for m in self.modalities}
        # NOTE: images are used as given; for OS eyes flip projections top-bottom before upload
        # if the model was trained with data.align_os_to_od=true.

    def preprocess(self, images_per_modality: dict[str, list]) -> dict[str, torch.Tensor]:
        return {
            m: self.transforms[m](images_to_tensor(images_per_modality[m], modality_size(self.cfg, m),
                                                   self.cfg["modalities"][m])).unsqueeze(0).to(self.device)
            for m in self.modalities
        }

    def predict(self, images_per_modality: dict[str, list], explain: bool = True) -> dict:
        inputs = self.preprocess(images_per_modality)
        activations, gradients, hooks = {}, {}, []
        if explain:
            for m in self.modalities:
                layer = _last_conv(self.model.encoders[m])
                hooks.append(layer.register_forward_hook(lambda _mod, _i, out, m=m: activations.__setitem__(m, out)))
                hooks.append(layer.register_full_backward_hook(lambda _mod, _gi, go, m=m: gradients.__setitem__(m, go[0])))

        with torch.set_grad_enabled(explain):
            logits = self.model(inputs)
            probs = torch.softmax(logits, dim=1)[0]
            pred = int(probs.argmax())
            cams = {}
            if explain:
                self.model.zero_grad()
                logits[0, pred].backward()
                for m in self.modalities:
                    w = gradients[m].mean(dim=(2, 3), keepdim=True)
                    cam = F.relu((w * activations[m]).sum(dim=1, keepdim=True))
                    s = modality_size(self.cfg, m)
                    cam = F.interpolate(cam, size=(s, s), mode="bilinear", align_corners=False)[0, 0]
                    cam = cam - cam.min()
                    cams[m] = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
        for h in hooks:
            h.remove()

        result = {
            "prediction": self.class_names[pred],
            "probabilities": {c: float(p) for c, p in zip(self.class_names, probs.detach().cpu())},
            "gradcam": cams,
        }
        if self.model.last_modality_weights is not None:
            result["modality_weights"] = dict(zip(self.modalities, self.model.last_modality_weights[0].cpu().tolist()))
        return result


def overlay(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Simple red-yellow heatmap over a grayscale image -> uint8 RGB."""
    g = np.repeat(gray[..., None], 3, axis=2)
    heat = np.stack([np.ones_like(cam), cam, np.zeros_like(cam)], axis=2) * cam[..., None]
    out = (1 - alpha * cam[..., None]) * g + alpha * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
