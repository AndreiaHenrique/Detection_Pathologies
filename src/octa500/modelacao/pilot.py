

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .exp_config import CONFIG_DIR, PROJECT_ROOT, load_config, load_yaml
from .train import run

UNIMODAL = ("octa_only", "oct_only")
FUSION = "late_fusion"


def collect_results(results_dir: Path, tasks: list[str], models: list[str]) -> pd.DataFrame:
    rows = []
    for t in tasks:
        for m in models:
            p = results_dir / t / m / "summary.json"
            if not p.exists():
                print(f"[pilot] missing results: {p}")
                continue
            s = json.loads(p.read_text())
            rows.append({k: v for k, v in s.items() if not isinstance(v, dict)} | {
                "min_class_support": min(s["class_distribution"].values()),
                "n_subjects": sum(s["class_distribution"].values()),
            })
    return pd.DataFrame(rows)


def decision_matrix(res: pd.DataFrame, pilot_cfg: dict) -> pd.DataFrame:
    metric = pilot_cfg["primary_metric"]
    crit = pilot_cfg["decision_criteria"]
    rows = []
    for task, g in res.groupby("task"):
        by_model = g.set_index("model")
        uni = [by_model.loc[m, f"{metric}_mean"] for m in UNIMODAL if m in by_model.index]
        fus = by_model.loc[FUSION, f"{metric}_mean"] if FUSION in by_model.index else np.nan
        rows.append({
            "task": task,
            "n_subjects": int(g["n_subjects"].iloc[0]),
            "best_octa": by_model.loc["octa_only", f"{metric}_mean"] if "octa_only" in by_model.index else np.nan,
            "best_oct": by_model.loc["oct_only", f"{metric}_mean"] if "oct_only" in by_model.index else np.nan,
            "fusion": fus,
            "multimodal_gain": fus - max(uni) if uni and not np.isnan(fus) else np.nan,
            "headroom": 1 - g[f"{metric}_mean"].max(),
            "stability": -g[f"{metric}_std"].mean(),
            "mean_std": g[f"{metric}_std"].mean(),
            "min_class_support": int(g["min_class_support"].iloc[0]),
            "clinical_relevance": crit["clinical_relevance"]["scores"].get(task, np.nan),
        })
    dm = pd.DataFrame(rows).set_index("task")

    total = pd.Series(0.0, index=dm.index)
    for c, spec in crit.items():
        col = dm[c].astype(float)
        rng = col.max() - col.min()
        norm = (col - col.min()) / rng if rng > 0 else pd.Series(1.0, index=col.index)
        dm[f"{c}_norm"] = norm
        total += spec["weight"] * norm
    dm["weighted_score"] = total
    dm["rank"] = dm["weighted_score"].rank(ascending=False, method="min").astype(int)
    return dm.sort_values("rank")


def write_report(res: pd.DataFrame, dm: pd.DataFrame, pilot_cfg: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "pilot_results.csv", index=False)
    dm.to_csv(out_dir / "pilot_decision_matrix.csv")

    m = pilot_cfg["primary_metric"]
    fmt = lambda r, k: f"{r[f'{k}_mean']:.3f} ± {r[f'{k}_std']:.3f}"
    lines = ["# Task-selection pilot — results", "",
             f"Primary metric: **{m}** (mean ± std over folds)", "",
             "| Task | Model | Macro-F1 | Balanced acc. | AUC |", "|---|---|---|---|---|"]
    for _, r in res.sort_values(["task", "model"]).iterrows():
        lines.append(f"| {r['task']} | {r['model']} | {fmt(r, 'macro_f1')} | {fmt(r, 'balanced_accuracy')} | {fmt(r, 'auc')} |")

    lines += ["", "## Decision matrix", "",
              "| Task | N | Multimodal gain | Headroom | Mean std | Min class | Clinical | **Score** | Rank |",
              "|---|---|---|---|---|---|---|---|---|"]
    for t, r in dm.iterrows():
        lines.append(f"| {t} | {int(r['n_subjects'])} | {r['multimodal_gain']:+.3f} | {r['headroom']:.3f} | "
                     f"{r['mean_std']:.3f} | {int(r['min_class_support'])} | {r['clinical_relevance']:g} | "
                     f"**{r['weighted_score']:.3f}** | {int(r['rank'])} |")
    weights = ", ".join(f"{k} {v['weight']:.2f}" for k, v in pilot_cfg["decision_criteria"].items())
    lines += ["", f"Weights: {weights}. Each criterion is min-max normalised across tasks."]
    (out_dir / "pilot_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot-config", default=str(CONFIG_DIR / "pilot.yaml"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("-o", "--override", nargs="*", default=[])
    args = ap.parse_args()

    pilot_cfg = load_yaml(args.pilot_config)
    tasks = args.tasks or pilot_cfg["tasks"]
    models = args.models or pilot_cfg["models"]

    results_dir = None
    for t in tasks:
        for m in models:
            cfg = load_config(t, m, overrides=args.override, data_root=args.data_root,
                              manifest=args.manifest)
            results_dir = Path(cfg["output"]["results_dir"])
            if not args.aggregate_only:
                run(cfg)

    results_dir = results_dir or PROJECT_ROOT / "results" / "experiments"
    res = collect_results(results_dir, tasks, models)
    if res.empty:
        print("[pilot] no results to aggregate")
        return
    dm = decision_matrix(res, pilot_cfg)
    write_report(res, dm, pilot_cfg, results_dir / "pilot")


if __name__ == "__main__":
    main()
