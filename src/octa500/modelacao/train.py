"""Cross-validated training of one (task, model) combination.

Example:
    python -m octa500.modelacao.train --task h1_binary --model octa_only
    python -m octa500.modelacao.train --task h2_grouped --model late_fusion --folds 0 1 -o train.epochs=5
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .dataset import OCTA500Dataset, build_task_table, class_distribution, compute_norm_stats
from .exp_config import load_config
from .splits import get_or_create_splits, subset_table
from .metrics import compute_metrics
from .models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collate(batch: list[dict]) -> dict:
    return {
        "inputs": {m: torch.stack([b["inputs"][m] for b in batch]) for m in batch[0]["inputs"]},
        "label": torch.stack([b["label"] for b in batch]),
        "key": [b["key"] for b in batch],
    }


def make_loader(table, cfg, train: bool, norm_stats: dict | None = None) -> DataLoader:
    ds = OCTA500Dataset(table, cfg, cfg["model"]["modalities"], train=train, norm_stats=norm_stats)
    return DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=train,
        num_workers=cfg["data"].get("num_workers", 0),
        collate_fn=collate,
        drop_last=False,
    )


@torch.no_grad()
def predict(model, loader, device, return_attention: bool = False):
    """Returns (probs, labels, keys) or, with return_attention, also a dict of per-exam attention columns
    (modality weights 'w_<modality>' and B-scan weights 'slice<k>_<modality>') when the model provides them."""
    model.eval()
    probs, labels, keys, extra = [], [], [], {}
    for batch in loader:
        inputs = {m: x.to(device, non_blocking=True) for m, x in batch["inputs"].items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(batch["label"].numpy())
        keys += batch["key"]
        if return_attention:
            w = getattr(model, "last_modality_weights", None)
            if w is not None:
                for j, m in enumerate(model.modalities):
                    extra.setdefault(f"w_{m}", []).append(w[:, j].float().cpu().numpy())
            for name, a in getattr(model, "last_attention", {}).items():
                if name.startswith("slices:"):
                    m = name.split(":", 1)[1]
                    for k in range(a.shape[1]):
                        extra.setdefault(f"slice{k}_{m}", []).append(a[:, k].float().cpu().numpy())
    out = (np.concatenate(probs), np.concatenate(labels), keys)
    if return_attention:
        return out + ({k: np.concatenate(v) for k, v in extra.items()},)
    return out


_RESNET_TO_SEQ = {"conv1": "0", "bn1": "1", "layer1": "4", "layer2": "5", "layer3": "6", "layer4": "7"}


def init_encoders_from_checkpoint(model, path: str | Path) -> int:
    """Two-stage training: copy the encoder weights of a trained late-fusion model (same fold, same seed) into
    this model. Handles the key layout of the attention model (encoders as nn.Sequential without pool/fc).
    Returns the number of tensors copied."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    src = ckpt["state_dict"]
    own = model.state_dict()
    new, n = {}, 0
    for k, v in src.items():
        if not k.startswith("encoders."):
            continue
        _, mod, rest = k.split(".", 2)
        cand = [f"encoders.{mod}.{rest}"]
        first = rest.split(".", 1)
        if first[0] in _RESNET_TO_SEQ and len(first) == 2:
            cand.append(f"encoders.{mod}.{_RESNET_TO_SEQ[first[0]]}.{first[1]}")
        for c in cand:
            if c in own and own[c].shape == v.shape:
                new[c] = v
                n += 1
                break
    model.load_state_dict(new, strict=False)
    return n


def set_encoders_trainable(model, trainable: bool) -> None:
    enc = getattr(model, "encoders", None)
    if enc is not None:
        for p in enc.parameters():
            p.requires_grad_(trainable)


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def train_fold(cfg: dict, table: pd.DataFrame, split: dict, out_dir: Path, device: torch.device) -> dict:
    fold = split["fold"]
    class_names = cfg["task"]["class_names"]
    tcfg = cfg["train"]
    # cv.seed fixes the splits; train.seed changes initialisation/augmentation/batch order (repeat runs)
    seed_everything(1000 * int(tcfg.get("seed", 0)) + cfg["cv"]["seed"] + fold)

    tr, va, te = (subset_table(table, split[k]) for k in ("train", "val", "test"))
    norm_stats = None
    if cfg["data"].get("normalization", "imagenet") == "zscore":
        norm_stats = compute_norm_stats(tr, cfg, cfg["model"]["modalities"])  # training exams only
    train_loader = make_loader(tr, cfg, True, norm_stats)
    val_loader, test_loader = make_loader(va, cfg, False, norm_stats), make_loader(te, cfg, False, norm_stats)

    model = build_model(cfg)
    init = tcfg.get("init_checkpoint")
    if init:
        from .exp_config import PROJECT_ROOT
        path = Path(str(init).format(seed=int(tcfg.get("seed", 0)), fold=fold))
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"init_checkpoint not found: {path}")
        n = init_encoders_from_checkpoint(model, path)
        print(f"  fold {fold} | encoders initialised from {path.name} ({n} tensors)")
    model = model.to(device)
    freeze_epochs = int(tcfg.get("freeze_encoders_epochs", 0) or 0)
    weight = class_weights(tr["label"].to_numpy(), len(class_names)).to(device) if tcfg["class_weighted_loss"] else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=float(tcfg.get("label_smoothing", 0.0) or 0.0))
    if hasattr(model, "new_parameters") and float(tcfg.get("new_modules_lr_mult", 1.0)) != 1.0:
        # randomly initialised fusion/attention modules learn faster than the pretrained encoders
        new = model.new_parameters()
        new_ids = {id(p) for p in new}
        groups = [{"params": [p for p in model.parameters() if id(p) not in new_ids], "lr": tcfg["lr"]},
                  {"params": new, "lr": tcfg["lr"] * float(tcfg["new_modules_lr_mult"])}]
        optimizer = torch.optim.AdamW(groups, weight_decay=tcfg["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    use_amp = device.type == "cuda" and tcfg.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    accum = max(1, int(tcfg.get("accum_steps", 1)))
    best_score, best_state, best_epoch, patience = -np.inf, None, -1, 0
    history = []
    for epoch in range(tcfg["epochs"]):
        if freeze_epochs:
            set_encoders_trainable(model, epoch >= freeze_epochs)  # first epochs: only the new modules learn
        model.train()
        t0, running = time.time(), 0.0
        optimizer.zero_grad()
        n_batches = len(train_loader)
        for step, batch in enumerate(train_loader):
            inputs = {m: x.to(device, non_blocking=True) for m, x in batch["inputs"].items()}
            y = batch["label"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(inputs).float(), y)
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0 or step + 1 == n_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            running += loss.item() * len(y)
        scheduler.step()

        vp, vy, _ = predict(model, val_loader, device)
        vm = compute_metrics(vy, vp, class_names)
        score = vm[tcfg["monitor"]]
        history.append({"epoch": epoch, "train_loss": running / len(tr), **{k: vm[k] for k in ("macro_f1", "balanced_accuracy", "auc")}})
        print(f"  fold {fold} | epoch {epoch:3d} | loss {running/len(tr):.4f} | val {tcfg['monitor']} {score:.4f} | {time.time()-t0:.1f}s")

        if score > best_score:
            best_score, best_epoch, patience = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= tcfg["early_stopping_patience"]:
                print(f"  fold {fold} | early stopping at epoch {epoch} (best {best_epoch})")
                break

    model.load_state_dict(best_state)
    tp, ty, tkeys, tatt = predict(model, test_loader, device, return_attention=True)
    metrics = compute_metrics(ty, tp, class_names)
    metrics.update({"fold": fold, "seed": int(tcfg.get("seed", 0)), "norm_stats": norm_stats,
                    "best_epoch": best_epoch, "best_val_score": float(best_score),
                    "n_train": len(tr), "n_val": len(va), "n_test": len(te)})

    fold_dir = out_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    with open(fold_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
    preds = pd.DataFrame(tp, columns=[f"prob_{c}" for c in class_names])
    preds.insert(0, "key", tkeys)
    preds.insert(1, "y_true", ty)
    preds.insert(2, "y_pred", tp.argmax(1))
    for k, v in tatt.items():
        preds[k] = v
    preds["fold"] = fold
    preds.to_csv(fold_dir / "predictions.csv", index=False)
    if cfg["output"]["save_checkpoints"]:
        torch.save({"state_dict": best_state, "config": cfg, "norm_stats": norm_stats}, fold_dir / "best.pt")
    print(f"  fold {fold} | TEST macro_f1 {metrics['macro_f1']:.4f} | bal_acc {metrics['balanced_accuracy']:.4f} | auc {metrics['auc']:.4f}")
    return metrics


def summarise(cfg: dict, fold_metrics: list[dict], out_dir: Path, table: pd.DataFrame) -> dict:
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "kappa", "auc"]
    summary = {"task": cfg["task"]["name"], "model": cfg["model"]["name"], "n_folds": len(fold_metrics)}
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=float)
        summary[f"{k}_mean"] = float(np.nanmean(vals))
        summary[f"{k}_std"] = float(np.nanstd(vals))

    # pooled out-of-fold metrics (all test predictions together)
    preds = pd.concat([pd.read_csv(out_dir / f"fold_{m['fold']}" / "predictions.csv") for m in fold_metrics])
    preds.to_csv(out_dir / "oof_predictions.csv", index=False)
    class_names = cfg["task"]["class_names"]
    probs = preds[[f"prob_{c}" for c in class_names]].to_numpy()
    summary["pooled"] = compute_metrics(preds["y_true"].to_numpy(), probs, class_names)
    # per acquisition group (3mm / 6mm): notebook 05 shows the group alone is predictive in H1
    preds["Grupo"] = preds["key"].str.split("_").str[0]
    if preds["Grupo"].nunique() > 1:
        summary["per_group"] = {}
        for g, gp in preds.groupby("Grupo"):
            gm = compute_metrics(gp["y_true"].to_numpy(), gp[[f"prob_{c}" for c in class_names]].to_numpy(), class_names)
            summary["per_group"][g] = {k: gm[k] for k in ("n", "accuracy", "balanced_accuracy", "macro_f1", "auc") if k in gm} | {"n": int(len(gp))}
    summary["class_distribution"] = class_distribution(table, class_names).to_dict()

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run(cfg: dict, folds: list[int] | None = None) -> dict:
    device = get_device(cfg["train"]["device"])
    out_dir = Path(cfg["output"]["results_dir"]) / cfg["task"]["name"] / cfg["model"]["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    table = build_task_table(cfg)
    dist = class_distribution(table, cfg["task"]["class_names"])
    print(f"\n=== {cfg['task']['name']} | {cfg['model']['name']} | device={device} | n={len(table)} ===")
    print("class distribution:", dist.to_dict())

    splits = get_or_create_splits(table, cfg)
    selected = [s for s in splits if folds is None or s["fold"] in folds]
    fold_metrics = [train_fold(cfg, table, s, out_dir, device) for s in selected]
    summary = summarise(cfg, fold_metrics, out_dir, table)
    print(f"=== {cfg['task']['name']} | {cfg['model']['name']} | macro_f1 "
          f"{summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f} ===\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="task config name (configs/tasks) or path")
    ap.add_argument("--model", required=True, help="model config name (configs/models) or path")
    ap.add_argument("--data-root", default=None, help="override data.root")
    ap.add_argument("--manifest", default=None, help="override data.manifest")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="run only these folds")
    ap.add_argument("-o", "--override", nargs="*", default=[], help="dotted overrides, e.g. train.epochs=5")
    args = ap.parse_args()

    cfg = load_config(args.task, args.model, overrides=args.override, data_root=args.data_root,
                      manifest=args.manifest)
    run(cfg, args.folds)


if __name__ == "__main__":
    main()
