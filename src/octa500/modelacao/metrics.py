
from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: list[str]) -> dict:
    y_pred = probs.argmax(axis=1)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float("nan"),
    }

    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    out["per_class_f1"] = {c: float(v) for c, v in zip(class_names, per_class_f1)}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if n_classes == 2:
                out["auc"] = float(roc_auc_score(y_true, probs[:, 1]))
            else:
                out["auc"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels))
        except ValueError:  # a class missing from y_true in this fold
            out["auc"] = float("nan")

    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out
