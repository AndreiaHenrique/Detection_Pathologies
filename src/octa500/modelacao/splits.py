"""Exam-level (= subject-level: one eye per subject in OCTA-500) stratified K-fold splits, saved to disk so every model sees exactly the same folds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def _subject_key(row) -> str:
    return f"{row['Grupo']}_{int(row['ID'])}"


def create_splits(table: pd.DataFrame, n_folds: int, val_fraction: float, seed: int) -> list[dict]:
    """One row per subject in OCTA-500 (one eye per subject), so stratifying rows == stratifying subjects."""
    keys = table.apply(_subject_key, axis=1).to_numpy()
    y = table["label"].to_numpy()
    # stratify by class AND acquisition group when both groups are used (notebook 05 decision)
    if "Grupo" in table and table["Grupo"].nunique() > 1:
        strat_all = (table["label"].astype(str) + "_" + table["Grupo"].astype(str)).astype("category").cat.codes.to_numpy()
    else:
        strat_all = y

    min_count = np.bincount(strat_all).min()
    if min_count < n_folds:
        raise ValueError(
            f"Smallest class has {min_count} samples, fewer than n_folds={n_folds}. "
            "Reduce cv.n_folds or merge classes."  # (class x group cell when both groups are used)
        )

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for fold, (trainval_idx, test_idx) in enumerate(skf.split(keys, strat_all)):
        y_tv = strat_all[trainval_idx]
        # stratify the inner validation split when possible
        strat = y_tv if np.bincount(y_tv).min() >= 2 else None
        test_size = val_fraction
        if strat is not None:
            n_strata = len(np.unique(y_tv))
            if int(np.ceil(val_fraction * len(y_tv))) < n_strata:  # tiny datasets only (e.g. tests)
                test_size = n_strata
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=test_size, stratify=strat, random_state=seed + fold
        )
        folds.append(
            {
                "fold": fold,
                "train": sorted(keys[train_idx].tolist()),
                "val": sorted(keys[val_idx].tolist()),
                "test": sorted(keys[test_idx].tolist()),
            }
        )
    return folds


def get_or_create_splits(table: pd.DataFrame, cfg: dict) -> list[dict]:
    """Load splits for this task if they exist (and match the subjects); otherwise create and save them."""
    cv = cfg["cv"]
    path = Path(cfg["output"]["splits_dir"]) / f"{cfg['task']['name']}_k{cv['n_folds']}_seed{cv['seed']}.json"
    keys = set(table.apply(_subject_key, axis=1))

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        saved_keys = set(saved["folds"][0]["train"] + saved["folds"][0]["val"] + saved["folds"][0]["test"])
        if saved_keys == keys:
            return saved["folds"]
        print(f"[splits] subjects changed since {path.name} was created — regenerating.")

    folds = create_splits(table, cv["n_folds"], cv["val_fraction"], cv["seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"task": cfg["task"]["name"], "cv": cv, "folds": folds}, f, indent=2)
    print(f"[splits] saved {path}")
    return folds


def subset_table(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    k = table.apply(_subject_key, axis=1)
    return table[k.isin(set(keys))].reset_index(drop=True)
