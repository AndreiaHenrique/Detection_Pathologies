

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from octa500.modelacao.dataset import (build_task_table, load_index, preprocess_bscan, read_gray,  # noqa: E402
                                       retina_window, stack_slice_indices)
from octa500.modelacao.exp_config import load_config  # noqa: E402
from octa500.visual import aplicar_estilo, exportar_figura  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out-fig", default=str(ROOT / "results" / "figures"))
    ap.add_argument("--out-tab", default=str(ROOT / "results" / "tables"))
    args = ap.parse_args()

    cfg = load_config("h3_multiclass", "late_fusion", data_root=args.data_root, manifest=args.manifest)
    root = Path(cfg["data"]["root"])
    _, projections, sequences = load_index(cfg["data"]["manifest"])
    table = build_task_table(cfg)
    bcfg = dict(cfg["modalities"]["oct_bscan"], crop="retina")
    scfg = cfg["modalities"]["oct_bscan_stack"]
    crop_h = int(bcfg["crop_height"])

    # ---- retina-crop check on every exam (central B-scan) ----
    rows = []
    for _, r in table.iterrows():
        files = sequences[(r["Grupo"], int(r["ID"]), "OCT")]
        img = read_gray(root / files[len(files) // 2])
        top, bottom = retina_window(img, crop_h)
        rows.append({"ID": int(r["ID"]), "Disease": r["Disease"], "Rows": img.shape[0], "Top": top, "Bottom": bottom,
                     "Touches_top": top == 0, "Touches_bottom": bottom == img.shape[0]})
    chk = pd.DataFrame(rows)
    Path(args.out_tab).mkdir(parents=True, exist_ok=True)
    chk.to_csv(Path(args.out_tab) / "06_retina_crop_check.csv", index=False)
    print(f"Crop window (rows {crop_h}): top median {chk['Top'].median():.0f} "
          f"[min {chk['Top'].min()}, max {chk['Top'].max()}]; touching top: {chk['Touches_top'].sum()}, "
          f"touching bottom: {chk['Touches_bottom'].sum()} of {len(chk)}")

    # ---- figure: one exam per class (prefer an OS eye to show the alignment) ----
    aplicar_estilo()
    classes = cfg["task"]["class_names"]
    k = int(scfg["n_slices"])
    fig = plt.figure(figsize=(17, 2.55 * len(classes) + 0.9))
    gs = fig.add_gridspec(len(classes), 5, width_ratios=[1, 1, 1, 1, 2.6], wspace=0.06, hspace=0.12,
                          top=1 - 0.9 / (2.55 * len(classes) + 0.9), bottom=0.01, left=0.075, right=0.995)
    for i, c in enumerate(classes):
        sub = table[table["class_name"] == c]
        os_ = sub[sub["OS/OD"].astype(str).str.upper() == "OS"]
        r = (os_ if len(os_) else sub).iloc[0]
        g, eid, eye = r["Grupo"], int(r["ID"]), str(r["OS/OD"]).upper()
        octa = read_gray(root / projections[(g, eid, "OCTA(FULL)")])
        aligned = np.flipud(octa) if eye == "OS" else octa
        files = sequences[(g, eid, "OCT")]
        b = read_gray(root / files[len(files) // 2])
        top, bottom = retina_window(b, crop_h)
        cropped = preprocess_bscan(b, bcfg, 224)
        trios = stack_slice_indices(len(files), scfg)
        strip = np.concatenate([preprocess_bscan(read_gray(root / files[t[1]]), dict(scfg, crop="retina"), 112)
                                for t in trios], axis=1)

        panels = [(octa, "OCTA (FULL)\nas stored"),
                  (aligned, "OCTA (FULL)\nOS flipped to OD orientation"),
                  (b, "Central OCT B-scan\n(640 rows, crop window in red)"),
                  (cropped, f"Retina crop\n({crop_h} rows → 224 × 224)"),
                  (strip, f"{k} B-scans spread over the volume (B3), retina-cropped\n(10 % → 90 % of the volume)")]
        for j, (img, title) in enumerate(panels):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(img, cmap="gray", aspect="auto" if j in (2, 4) else "equal")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=10, pad=6)
            if j == 2:
                ax.add_patch(Rectangle((0, top), b.shape[1] - 1, bottom - top, fill=False, ec="#C44E52", lw=1.5))
            if j == 0:
                ax.set_ylabel(f"{c}\n(ID {eid}, {eye})", fontsize=11, fontweight="bold", rotation=0, ha="right", va="center")
    fig.suptitle("Preprocessing examples — task H3 (6 mm), one exam per class", fontsize=14, fontweight="bold",
                 y=1 - 0.15 / (2.55 * len(classes) + 0.9))
    Path(args.out_fig).mkdir(parents=True, exist_ok=True)
    exportar_figura(fig, Path(args.out_fig), "06_preprocessing_examples")
    print(f"Figure: {Path(args.out_fig) / '06_preprocessing_examples.png'}")


if __name__ == "__main__":
    main()
