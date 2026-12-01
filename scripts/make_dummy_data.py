

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = ["OCT(FULL)", "OCT(ILM_OPL)", "OCT(OPL_BM)", "OCTA(FULL)", "OCTA(ILM_OPL)", "OCTA(OPL_BM)"]
LAYOUT = {
    "6mm": (10001, {"NORMAL": 12, "AMD": 8, "CNV": 6, "DR": 8, "CSC": 6, "RVO": 6, "OTHERS": 6}),
    "3mm": (10301, {"NORMAL": 12, "AMD": 5, "CNV": 5, "DR": 6}),
}
CLASS_SEED = {"NORMAL": 0, "AMD": 1, "CNV": 2, "DR": 3, "CSC": 4, "RVO": 5, "OTHERS": 6}


def make(out: Path, n_bscans: int = 12, size: int = 64, seed: int = 0) -> Path:
    """Write images under out/dataset and the manifest to out/manifest.csv. Returns the manifest path."""
    rng = np.random.default_rng(seed)
    root = out / "dataset"
    rows = []

    def save(arr, rel):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((arr.clip(0, 1) * 255).astype(np.uint8)).save(p)

    for grupo, (first_id, counts) in LAYOUT.items():
        eid = first_id
        for disease, n in counts.items():
            for j in range(n):
                part = f"OCTA_{grupo}_part{1 + j % 2}"
                base = f"{grupo}/{part}/OCTA_{grupo}"
                meta = dict(ID=eid, Grupo=grupo, Disease=disease, Age=50, Sex="M", **{"OS/OD": "OD"})
                k = CLASS_SEED[disease]
                for seq in ("OCT", "OCTA"):
                    for b in range(1, n_bscans + 1):
                        rel = f"{base}/{seq}/{eid}/{b}.bmp"
                        save(rng.normal(0.6 - 0.05 * k, 0.1, (size, size)), rel)
                        rows.append(meta | {"Representacao": seq, "Caminho": rel})
                for p in PROJ:
                    rel = f"{base}/Projection Maps/{p}/{eid}.bmp"
                    save(rng.normal(0.3 + 0.08 * k, 0.1, (size, size)), rel)
                    rows.append(meta | {"Representacao": p, "Caminho": rel})
                eid += 1
    manifest = out / "manifest.csv"
    cols = ["ID", "Grupo", "Disease", "Age", "Sex", "OS/OD", "Representacao", "Caminho"]
    pd.DataFrame(rows)[cols].to_csv(manifest, index=False)
    print(f"Dummy dataset: {root}\nDummy manifest: {manifest}")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    make(Path(ap.parse_args().out))
