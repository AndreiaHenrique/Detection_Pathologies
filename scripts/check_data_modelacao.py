

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from octa500.modelacao.dataset import OCTA500Dataset, build_task_table, class_distribution, load_index  # noqa: E402
from octa500.modelacao.exp_config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--n", type=int, default=2, help="exams to test-load per group")
    args = ap.parse_args()

    ok = True
    cfg = load_config("h1_binary", "late_fusion", data_root=args.data_root, manifest=args.manifest)
    print(f"Dataset root : {cfg['data']['root']}  (exists: {Path(cfg['data']['root']).is_dir()})")
    print(f"Manifest     : {cfg['data']['manifest']}  (exists: {Path(cfg['data']['manifest']).is_file()})")
    exams, projections, sequences = load_index(cfg["data"]["manifest"])
    print(f"Exams in manifest: {len(exams)} | projections: {len(projections)} | sequences: {len(sequences)}")
    print(f"Excluded IDs: {cfg['data']['exclude_ids']}\n")

    for task in ("h1_binary", "h2_grouped", "h3_multiclass"):
        tcfg = load_config(task, "late_fusion", data_root=args.data_root, manifest=args.manifest)
        table = build_task_table(tcfg)
        dist = class_distribution(table, tcfg["task"]["class_names"])
        print(f"{task:14s} n={len(table):3d} | " + " | ".join(f"{k}: {v}" for k, v in dist.items()))
        if dist.min() < tcfg["cv"]["n_folds"]:
            print(f"   [WARNING] smallest class < n_folds ({tcfg['cv']['n_folds']})")
    print()

    sample = exams.groupby("Grupo").head(args.n)
    ds = OCTA500Dataset(sample.assign(label=0), cfg, list(cfg["modalities"]), train=False, cache=False)
    for _, row in sample.iterrows():
        for m in cfg["modalities"]:
            try:
                t = ds.load_modality(row["Grupo"], row["ID"], m)
                print(f"[ok]    {row['Grupo']}/{row['ID']} {m:9s} {tuple(t.shape)} range=({t.min():.2f}, {t.max():.2f})")
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"[ERROR] {row['Grupo']}/{row['ID']} {m}: {e}")

    print("\nAll checks passed." if ok else "\nSome checks failed.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
