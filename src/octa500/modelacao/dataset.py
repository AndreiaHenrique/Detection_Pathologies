"""Exam table from the manifest, task label mapping, preprocessing and the PyTorch dataset.

The manifest (results/tables/dataset_OCTA500_organizado.csv, notebook 04) has one row per BMP:
ID, Grupo, Disease, Age, Sex, OS/OD, Representacao, Caminho (relative to the dataset root).
It is read once and turned into an exam-level table + a path index.

Preprocessing options (all set in configs/base.yaml -> modalities / data):
  projection     : 3 en-face maps stacked as channels                      -> [3, S, S]
  bscan          : 3 B-scans around the volume centre (offsets)            -> [3, S, S]
  bscan_stack    : K B-scans spread over the volume, each with 2 neighbours
                   as channels (local 3-D context)                          -> [K, 3, S, S]
  crop (B-scans) : none = whole 640-row B-scan resized (depth squashed)
                   retina = fixed-height window centred on the retina (intensity centroid)
  normalisation  : imagenet = ImageNet mean/std
                   zscore   = per-representation (per-channel) mean/std computed on the
                              TRAINING exams of each fold only
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEQUENCES = ("OCT", "OCTA")

# Shared by all dataset instances: each preprocessed image is read from disk once (stored as uint8).
_IMAGE_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Manifest -> exams + path index
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def load_index(manifest_path: str) -> tuple[pd.DataFrame, dict, dict]:
    """Return (exams, projections, sequences).

    exams       : one row per exam (ID, Grupo, Disease, Age, Sex, OS/OD)
    projections : {(Grupo, ID, projection_name): relative_path}
    sequences   : {(Grupo, ID, "OCT"|"OCTA"): [relative paths sorted by slice number]}
    """
    m = pd.read_csv(manifest_path, dtype={"Caminho": str, "Representacao": str, "Grupo": str})
    m["ID"] = m["ID"].astype(int)
    m["Disease"] = m["Disease"].astype(str).str.strip().str.upper()

    exams = (m.drop_duplicates(["Grupo", "ID"])[["ID", "Grupo", "Disease", "Age", "Sex", "OS/OD"]]
             .sort_values(["Grupo", "ID"]).reset_index(drop=True))

    proj = m[~m["Representacao"].isin(SEQUENCES)]
    projections = {(g, i, r): c for g, i, r, c in proj[["Grupo", "ID", "Representacao", "Caminho"]].itertuples(index=False)}

    seq = m[m["Representacao"].isin(SEQUENCES)].copy()
    seq["Corte"] = seq["Caminho"].map(lambda c: int(PurePosixPath(c).stem))
    seq = seq.sort_values(["Grupo", "ID", "Representacao", "Corte"])
    sequences = {k: g["Caminho"].tolist() for k, g in seq.groupby(["Grupo", "ID", "Representacao"], sort=False)}
    return exams, projections, sequences


def build_task_table(cfg: dict) -> pd.DataFrame:
    """Exams included in the task: ID, Grupo, Disease, class_name, label (+ metadata)."""
    task = cfg["task"]
    exams, _, _ = load_index(cfg["data"]["manifest"])
    t = exams[exams["Grupo"].isin(task["subsets"])].copy()

    excl = set(int(i) for i in cfg["data"].get("exclude_ids", []) or [])
    if excl:
        t = t[~t["ID"].isin(excl)]

    label_map = {str(k).strip().upper(): v for k, v in task["label_map"].items()}
    class_to_idx = {c: i for i, c in enumerate(task["class_names"])}
    t["class_name"] = t["Disease"].map(label_map)
    dropped = t[t["class_name"].isna()]
    if len(dropped):
        print(f"[{task['name']}] excluded {len(dropped)} exams with unmapped labels: "
              f"{dropped['Disease'].value_counts().to_dict()}")
    t = t.dropna(subset=["class_name"]).copy()
    t["label"] = t["class_name"].map(class_to_idx).astype(int)
    return t.reset_index(drop=True)


def class_distribution(table: pd.DataFrame, class_names: list[str]) -> pd.Series:
    return table["class_name"].value_counts().reindex(class_names, fill_value=0)


def exam_key(grupo: str, exam_id) -> str:
    return f"{grupo}_{int(exam_id)}"


# ---------------------------------------------------------------------------
# Image-level preprocessing (shared by training and the prototype)
# ---------------------------------------------------------------------------
def modality_size(cfg: dict, modality: str) -> int:
    return int(cfg["modalities"][modality].get("size") or cfg["data"]["image_size"])


def _resize(arr: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray(arr).resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def read_gray(path: Path | str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def retina_window(bscan: np.ndarray, height: int, smooth: int = 15) -> tuple[int, int]:
    """Rows [top, top+height) of a fixed-height window centred on the retina.

    The centre is the intensity-weighted centroid of the rows whose (smoothed) mean intensity is above
    mean + 0.5*std of the row profile (the bright retinal band); it falls back to the whole image if the
    B-scan is shorter than `height`.
    """
    h = bscan.shape[0]
    if h <= height:
        return 0, h
    prof = bscan.astype(np.float32).mean(axis=1)
    if smooth > 1:
        prof = np.convolve(prof, np.ones(smooth) / smooth, mode="same")
    thr = prof.mean() + 0.5 * prof.std()
    w = np.clip(prof - thr, 0, None)
    centre = int(np.round((w * np.arange(h)).sum() / w.sum())) if w.sum() > 0 else h // 2
    top = int(np.clip(centre - height // 2, 0, h - height))
    return top, top + height


def preprocess_bscan(arr: np.ndarray, mcfg: dict, size: int) -> np.ndarray:
    """Crop (optional) and resize one B-scan. Returns uint8 [size, size]."""
    if mcfg.get("crop", "none") == "retina":
        top, bottom = retina_window(arr, int(mcfg.get("crop_height", 400)))
        arr = arr[top:bottom]
    return _resize(arr, size)


def stack_slice_indices(n: int, mcfg: dict) -> list[list[int]]:
    """For bscan_stack: K centre slices evenly spread over [span0, span1] of the volume, each with
    neighbours at +-neighbour_offset (3 channels)."""
    k = int(mcfg.get("n_slices", 7))
    lo, hi = mcfg.get("span", [0.1, 0.9])
    d = int(mcfg.get("neighbour_offset", 2))
    centres = np.round(np.linspace(lo * (n - 1), hi * (n - 1), k)).astype(int)
    return [[int(np.clip(c + o, 0, n - 1)) for o in (-d, 0, d)] for c in centres]


def build_transforms(train: bool, augment: bool, flip: str = "none",
                     mean: list[float] | None = None, std: list[float] | None = None) -> T.Compose:
    """flip: 'vertical' | 'horizontal' | 'none' (augmentation only, p=0.5). mean/std: per channel."""
    ops = []
    if train and augment:
        if flip == "vertical":
            ops.append(T.RandomVerticalFlip(p=0.5))
        elif flip == "horizontal":
            ops.append(T.RandomHorizontalFlip(p=0.5))
        ops.append(T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)))
    ops.append(T.Normalize(mean or IMAGENET_MEAN, std or IMAGENET_STD))
    return T.Compose(ops)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class OCTA500Dataset(Dataset):
    """Item: {"inputs": {modality: FloatTensor[3,H,W] or [K,3,H,W]}, "label": LongTensor, "key": "6mm_10001"}.

    norm_stats: {modality: (mean[3], std[3])} for z-score normalisation (computed on the training fold);
                None -> ImageNet statistics.
    """

    def __init__(self, table: pd.DataFrame, cfg: dict, modalities: list[str], train: bool,
                 cache: bool = True, norm_stats: dict | None = None):
        self.table = table.reset_index(drop=True)
        self.cfg = cfg
        self.modalities = modalities
        self.root = Path(cfg["data"]["root"])
        _, self.projections, self.sequences = load_index(cfg["data"]["manifest"])
        augment = cfg["train"].get("augment", True)
        norm_stats = norm_stats or {}
        self.transforms = {}
        for m in modalities:
            mean, std = norm_stats.get(m, (None, None))
            self.transforms[m] = build_transforms(train, augment, cfg["modalities"][m].get("flip", "none"), mean, std)
        self.align_os = bool(cfg["data"].get("align_os_to_od", False))
        self.cache = cache

    def __len__(self) -> int:
        return len(self.table)

    # ---- raw (uint8) loading ----
    def _projection(self, grupo: str, eid: int, mcfg: dict, size: int) -> np.ndarray:
        chans = []
        for ch in mcfg["channels"]:
            rel = self.projections.get((grupo, eid, ch))
            if rel is None:
                raise FileNotFoundError(f"No {ch} projection for exam {grupo}/{eid} in the manifest")
            chans.append(_resize(read_gray(self.root / rel), size))
        return np.stack(chans)

    def _files(self, grupo: str, eid: int, mcfg: dict) -> list[str]:
        files = self.sequences.get((grupo, eid, mcfg.get("sequence", "OCT")))
        if not files:
            raise FileNotFoundError(f"No {mcfg.get('sequence', 'OCT')} sequence for exam {grupo}/{eid}")
        return files

    def _bscans(self, grupo: str, eid: int, mcfg: dict, size: int) -> np.ndarray:
        files = self._files(grupo, eid, mcfg)
        centre = len(files) // 2
        idx = [int(np.clip(centre + o, 0, len(files) - 1)) for o in mcfg.get("offsets", [0])]
        chans = [preprocess_bscan(read_gray(self.root / files[i]), mcfg, size) for i in idx]
        while len(chans) < 3:
            chans.append(chans[-1])
        return np.stack(chans[:3])

    def _bscan_stack(self, grupo: str, eid: int, mcfg: dict, size: int) -> np.ndarray:
        files = self._files(grupo, eid, mcfg)
        out = []
        for trio in stack_slice_indices(len(files), mcfg):
            out.append(np.stack([preprocess_bscan(read_gray(self.root / files[i]), mcfg, size) for i in trio]))
        return np.stack(out)  # [K, 3, S, S]

    def load_raw(self, grupo: str, eid: int, modality: str) -> torch.Tensor:
        """uint8 tensor before alignment/augmentation/normalisation (cached)."""
        mcfg = self.cfg["modalities"][modality]
        size = modality_size(self.cfg, modality)
        ck = (str(self.root), grupo, int(eid), json.dumps(mcfg, sort_keys=True), size)
        if self.cache and ck in _IMAGE_CACHE:
            return _IMAGE_CACHE[ck]
        kind = mcfg["type"]
        if kind == "projection":
            arr = self._projection(grupo, int(eid), mcfg, size)
        elif kind == "bscan":
            arr = self._bscans(grupo, int(eid), mcfg, size)
        elif kind == "bscan_stack":
            arr = self._bscan_stack(grupo, int(eid), mcfg, size)
        else:
            raise ValueError(f"Unknown modality type: {kind}")
        t = torch.from_numpy(arr)
        if self.cache:
            _IMAGE_CACHE[ck] = t
        return t

    def load_modality(self, grupo: str, eid: int, modality: str) -> torch.Tensor:
        """Float tensor in [0, 1] (kept for scripts/check_data_modelacao.py)."""
        return self.load_raw(grupo, eid, modality).float() / 255.0

    def __getitem__(self, i: int) -> dict:
        row = self.table.iloc[i]
        is_os = self.align_os and str(row.get("OS/OD", "")).strip().upper() == "OS"
        inputs = {}
        for m in self.modalities:
            x = self.load_raw(row["Grupo"], row["ID"], m).float() / 255.0
            if is_os and self.cfg["modalities"][m]["type"] == "projection":
                x = torch.flip(x, dims=[-2])  # top-bottom: OS -> OD orientation
            inputs[m] = self.transforms[m](x)
        return {"inputs": inputs,
                "label": torch.tensor(int(row["label"]), dtype=torch.long),
                "key": exam_key(row["Grupo"], row["ID"])}


def compute_norm_stats(table: pd.DataFrame, cfg: dict, modalities: list[str]) -> dict:
    """Per-modality, per-channel mean/std in [0, 1] over the given (training) exams."""
    ds = OCTA500Dataset(table, cfg, modalities, train=False)
    stats = {}
    for m in modalities:
        s = torch.zeros(3, dtype=torch.float64)
        s2 = torch.zeros(3, dtype=torch.float64)
        n = 0
        for _, row in table.iterrows():
            x = ds.load_raw(row["Grupo"], row["ID"], m).double() / 255.0
            x = x.reshape(-1, 3, x.shape[-2], x.shape[-1]).transpose(0, 1).reshape(3, -1)  # [3, pixels]
            s += x.sum(1)
            s2 += (x ** 2).sum(1)
            n += x.shape[1]
        mean = s / n
        std = torch.sqrt(torch.clamp(s2 / n - mean ** 2, min=1e-8))
        stats[m] = (mean.float().tolist(), std.float().tolist())
    return stats
