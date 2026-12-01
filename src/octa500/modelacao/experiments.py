"""Run a set of models with the same folds/seeds and compare them statistically.

    python -m octa500.modelacao.experiments                                   # configs/experiments/h3_baselines.yaml
    python -m octa500.modelacao.experiments --config configs/experiments/<x>.yaml
    python -m octa500.modelacao.experiments --report-only                     # only rebuild the comparison

For every model: K folds x S seeds (resumes if interrupted). Optional age-only reference (shortcut check).
Comparison (results/<name>/):
    comparison_report.md / comparison.csv
        mean ± std of fold metrics; pooled out-of-fold macro-F1 with a 95 % bootstrap CI (exams resampled,
        metric averaged over seeds); per-class F1; paired bootstrap difference vs. the reference model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .dataset import build_task_table
from .exp_config import CONFIG_DIR, PROJECT_ROOT, load_config, load_yaml
from .metrics import compute_metrics
from .preproc_ablation import canonical, config_hash
from .splits import get_or_create_splits, subset_table
from .train import run


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def preprocessing_overrides(exp: dict) -> list[str]:
    pre = exp.get("preprocessing")
    if not pre:
        return []
    return list(load_yaml(_abs(pre))["overrides"])


def model_dirs(exp: dict, model: str, out_root: Path) -> list[Path]:
    return [out_root / model / f"seed_{s}" / exp["task"] / model for s in exp["seeds"]]


def reusable_ablation_dir(exp: dict, overrides: list[str], seed: int) -> Path | None:
    """The preprocessing ablation already trained the chosen configuration (late fusion): reuse it."""
    pre = preprocessing_overrides(exp)
    if canonical(overrides) != canonical(pre):
        return None
    h = config_hash(pre, [])
    d = PROJECT_ROOT / "results" / "preproc_ablation" / "runs" / h / f"seed_{seed}" / exp["task"] / "late_fusion"
    return d if (d / "summary.json").exists() else None


def run_models(exp: dict, out_root: Path, data_root: str | None, extra: list[str], report_only: bool) -> dict:
    pre = preprocessing_overrides(exp)
    sources = {}
    for name, spec in exp["models"].items():
        if "from_experiment" in spec:
            # re-use the runs of another experiment (same task, folds and seeds) without retraining
            other = load_yaml(_abs(spec["from_experiment"]))
            other["seeds"] = exp["seeds"]
            other["models"] = {name: other["models"][name]}
            other_root = PROJECT_ROOT / "results" / other["name"]
            got = run_models(other, other_root, data_root, extra, report_only=True)[name]
            if len(got) != len(exp["seeds"]):
                raise RuntimeError(f"{name}: runs of {spec['from_experiment']} are missing — run that experiment first")
            sources[name] = got
            continue
        ov = pre + spec.get("overrides", [])
        dirs = []
        for s in exp["seeds"]:
            target = out_root / name / f"seed_{s}" / exp["task"] / name
            # only the late-fusion baseline was trained in the preprocessing ablation: never reuse it for another
            # architecture, even when the overrides are identical (e.g. the full attention model has none)
            same_arch = spec.get("base_model", "late_fusion") == "late_fusion"
            reuse = reusable_ablation_dir(exp, ov, s) if (same_arch and not extra) else None
            if (target / "summary.json").exists():
                dirs.append(target)
            elif reuse is not None:
                print(f"[experiments] {name} seed {s}: reusing {reuse}")
                dirs.append(reuse)
            elif report_only:
                print(f"[experiments] {name} seed {s}: not run yet")
            else:
                cfg = load_config(exp["task"], spec.get("base_model", "late_fusion"),
                                  overrides=ov + extra + [f"model.name={name}", f"train.seed={s}"], data_root=data_root)
                cfg["output"]["results_dir"] = str(out_root / name / f"seed_{s}")
                run(cfg)
                dirs.append(target)
        sources[name] = dirs
    return sources


def run_age_baseline(exp: dict, out_root: Path, data_root: str | None, extra: list[str]) -> Path:
    """Logistic regression on age only (class-balanced), trained on train+val of each fold."""
    cfg = load_config(exp["task"], "late_fusion", overrides=extra, data_root=data_root)
    table = build_task_table(cfg)
    folds = get_or_create_splits(table, cfg)
    classes = cfg["task"]["class_names"]
    out = out_root / "age_only" / "seed_0" / exp["task"] / "age_only"
    rows = []
    for f in folds:
        tr = pd.concat([subset_table(table, f["train"]), subset_table(table, f["val"])])
        te = subset_table(table, f["test"])
        mu, sd = tr["Age"].astype(float).mean(), tr["Age"].astype(float).std() or 1.0
        clf = LogisticRegression(class_weight="balanced", max_iter=2000)
        clf.fit(((tr["Age"].astype(float) - mu) / sd).to_frame(), tr["label"])
        p = np.zeros((len(te), len(classes)))
        p[:, clf.classes_] = clf.predict_proba(((te["Age"].astype(float) - mu) / sd).to_frame())
        m = compute_metrics(te["label"].to_numpy(), p, classes)
        fd = out / f"fold_{f['fold']}"
        fd.mkdir(parents=True, exist_ok=True)
        (fd / "metrics.json").write_text(json.dumps(m | {"fold": f["fold"]}, indent=2))
        df = pd.DataFrame(p, columns=[f"prob_{c}" for c in classes])
        df.insert(0, "key", (te["Grupo"] + "_" + te["ID"].astype(int).astype(str)).to_numpy())
        df.insert(1, "y_true", te["label"].to_numpy())
        df.insert(2, "y_pred", p.argmax(1))
        df["fold"] = f["fold"]
        rows.append(df)
    pd.concat(rows).to_csv(out / "oof_predictions.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def load_runs(dirs: list[Path]) -> tuple[list[pd.DataFrame], list[dict]]:
    oofs, folds = [], []
    for d in dirs:
        oofs.append(pd.read_csv(d / "oof_predictions.csv").sort_values("key").reset_index(drop=True))
        for f in sorted(d.glob("fold_*/metrics.json")):
            folds.append(json.loads(f.read_text()))
    return oofs, folds


def macro_f1(y, p, n):
    return f1_score(y, p, average="macro", labels=list(range(n)), zero_division=0)


def _bootstrap_table(y: np.ndarray, preds_by_model: dict, idx: np.ndarray, n_cls: int) -> dict:
    """{model: bootstrap distribution of macro-F1}; each model = list of prediction vectors (averaged metric)."""
    return {m: np.array([np.mean([macro_f1(y[i], p[i], n_cls) for p in preds]) for i in idx])
            for m, preds in preds_by_model.items()}


def compare(exp: dict, sources: dict, classes: list[str], out_root: Path) -> pd.DataFrame:
    n_cls = len(classes)
    labels = list(range(n_cls))
    rng = np.random.default_rng(0)
    data = {m: load_runs(d) for m, d in sources.items() if d}
    first = next(iter(data))
    keys = data[first][0][0]["key"].to_numpy()
    for m, (oofs, _) in data.items():
        for o in oofs:
            assert (o["key"].to_numpy() == keys).all(), f"{m}: different exams in the predictions"
    y = data[first][0][0]["y_true"].to_numpy()
    B = int(exp.get("bootstrap", 2000))
    idx = rng.integers(0, len(y), size=(B, len(y)))
    ref = exp.get("reference")
    model_minus_ref = exp.get("delta", "reference_minus_model") == "model_minus_reference"
    pcols = [f"prob_{c}" for c in classes]

    single = {m: [o["y_pred"].to_numpy() for o in oofs] for m, (oofs, _) in data.items()}
    ens = {m: [np.mean([o[pcols].to_numpy() for o in oofs], axis=0).argmax(1)] for m, (oofs, _) in data.items()}
    analyses = [("single", single)] + ([("ensemble", ens)] if exp.get("ensemble") else [])

    rows = []
    for kind, preds in analyses:
        boot = _bootstrap_table(y, preds, idx, n_cls)
        for m, pl in preds.items():
            folds = data[m][1]
            per_class = np.mean([f1_score(y, p, average=None, labels=labels, zero_division=0) for p in pl], axis=0)
            r = {"analysis": kind, "model": m, "n_seeds": len(data[m][0]),
                 "macro_f1_oof": np.mean([macro_f1(y, p, n_cls) for p in pl]),
                 "ci_low": np.percentile(boot[m], 2.5), "ci_high": np.percentile(boot[m], 97.5),
                 "accuracy_oof": np.mean([(p == y).mean() for p in pl]),
                 **{f"f1_{c}": v for c, v in zip(classes, per_class)}}
            if kind == "single":
                r.update({"macro_f1_folds_mean": np.mean([f["macro_f1"] for f in folds]),
                          "macro_f1_folds_std": np.std([f["macro_f1"] for f in folds]),
                          "balanced_accuracy": np.mean([f["balanced_accuracy"] for f in folds]),
                          "auc": np.nanmean([f["auc"] for f in folds])})
            if ref in boot and m != ref:
                d = (boot[m] - boot[ref]) if model_minus_ref else (boot[ref] - boot[m])
                point = r["macro_f1_oof"] - np.mean([macro_f1(y, p, n_cls) for p in preds[ref]])
                r["diff_vs_ref"] = point if model_minus_ref else -point
                r["diff_ci_low"], r["diff_ci_high"] = np.percentile(d, [2.5, 97.5])
                r["p_not_better"] = float((d <= 0).mean())   # share of resamples where the favoured side is not better
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "comparison.csv", index=False)

    dlabel = f"model − {ref}" if model_minus_ref else f"{ref} − model"
    L = [f"# {exp['name']} — task {exp['task']}", "",
         f"Seeds {exp['seeds']} × same folds. Pooled out-of-fold macro-F1 with 95 % bootstrap CI ({B} resamples of "
         f"exams). Δ = {dlabel} (paired bootstrap); p = share of resamples in which Δ ≤ 0.", ""]
    for kind, _ in analyses:
        sub = df[df["analysis"] == kind]
        if kind == "single":
            L += ["## Single models (metric averaged over seeds)", "",
                  "| Model | Macro-F1 (folds) | Bal. acc. | AUC | Accuracy | Macro-F1 OOF [95 % CI] | Δ [95 % CI] | p |",
                  "|---|---|---|---|---|---|---|---|"]
        else:
            L += ["", "## Seed ensemble (mean of the probabilities of all seeds) — primary analysis", "",
                  "| Model | Accuracy | Macro-F1 OOF [95 % CI] | Δ [95 % CI] | p |", "|---|---|---|---|---|"]
        for _, r in sub.iterrows():
            has = "diff_vs_ref" in r and not pd.isna(r.get("diff_vs_ref"))
            delta = f"{r['diff_vs_ref']:+.3f} [{r['diff_ci_low']:+.3f}, {r['diff_ci_high']:+.3f}]" if has else "—"
            p = f"{r['p_not_better']:.3f}" if has else "—"
            ci = f"{r['macro_f1_oof']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
            if kind == "single":
                L.append(f"| {r['model']} | {r['macro_f1_folds_mean']:.3f} ± {r['macro_f1_folds_std']:.3f} | "
                         f"{r['balanced_accuracy']:.3f} | {r['auc']:.3f} | {r['accuracy_oof']:.3f} | {ci} | {delta} | {p} |")
            else:
                L.append(f"| {r['model']} | {r['accuracy_oof']:.3f} | {ci} | {delta} | {p} |")
        L += ["", f"F1 per class ({kind}, out-of-fold):", "", "| Model | " + " | ".join(classes) + " |",
              "|---|" + "---|" * n_cls]
        for _, r in sub.iterrows():
            L.append(f"| {r['model']} | " + " | ".join(f"{r[f'f1_{c}']:.2f}" for c in classes) + " |")
    (out_root / "comparison_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG_DIR / "experiments" / "h3_baselines.yaml"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None, help="default: results/<name>")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("-o", "--override", nargs="*", default=[], help="extra overrides for every run (e.g. smoke test)")
    args = ap.parse_args()

    exp = load_yaml(args.config)
    if args.seeds is not None:
        exp["seeds"] = args.seeds
    out_root = Path(args.out) if args.out else PROJECT_ROOT / "results" / exp["name"]
    out_root.mkdir(parents=True, exist_ok=True)

    sources = run_models(exp, out_root, args.data_root, args.override, args.report_only)
    if exp.get("age_baseline"):
        sources["age_only"] = [run_age_baseline(exp, out_root, args.data_root, args.override)]
    classes = load_config(exp["task"], "late_fusion", overrides=args.override,
                          data_root=args.data_root)["task"]["class_names"]
    if all(len(d) == len(exp["seeds"]) for m, d in sources.items() if m != "age_only"):
        compare(exp, sources, classes, out_root)
    else:
        print("[experiments] some runs are missing; comparison not written")


if __name__ == "__main__":
    main()
