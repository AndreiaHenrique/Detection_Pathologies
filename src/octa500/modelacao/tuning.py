"""Hyperparameter tuning with Optuna on the inner validation splits, then a single final test evaluation.

    python -m octa500.modelacao.tuning                      # both studies, then final evaluation + comparison
    python -m octa500.modelacao.tuning --study hier_BCA     # one study only (tuning)
    python -m octa500.modelacao.tuning --final-only         # skip tuning; evaluate the best configurations
    python -m octa500.modelacao.tuning --report-only        # only rebuild tables/figures from saved results

Everything is resumable: the trials are stored in results/h3_tuning/optuna.db (SQLite) and finished final runs
are not repeated. Outputs (results/h3_tuning/):
    <study>/trials.csv, <study>/best_params.yaml, <study>/param_importance.csv
    figures: <study>_optimization_history.png/.pdf, <study>_param_importance.png/.pdf
    final/<study>_tuned/seed_<s>/...      final runs (3 seeds, test folds)
    comparison_report.md / comparison.csv tuned vs. untuned vs. baselines (95 % bootstrap CIs)
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .dataset import build_task_table
from .exp_config import CONFIG_DIR, PROJECT_ROOT, load_config, load_yaml
from .experiments import compare, preprocessing_overrides, run_models
from .preproc_ablation import config_hash
from .splits import get_or_create_splits
from .train import get_device, run, train_fold


# ---------------------------------------------------------------------------
# Search space -> overrides
# ---------------------------------------------------------------------------
def suggest(trial, space: dict, study: str) -> dict:
    params = {}
    for name, spec in space.items():
        if "only" in spec and study not in spec["only"]:
            continue
        cond = spec.get("only_if")
        if cond and any(params.get(k) != v for k, v in cond.items()):
            continue
        t = spec["type"]
        if t == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif t == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif t == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown parameter type {t}")
    return params


def params_to_overrides(params: dict, tun: dict) -> list[str]:
    ov = []
    for k, v in params.items():
        if k == "init":
            if v == "late_fusion":
                ov.append(f"train.init_checkpoint={init_checkpoint_template(tun)}")
            continue
        ov.append(f"{k}={v}")
    return ov


def init_checkpoint_template(tun: dict) -> str:
    h = config_hash(preprocessing_overrides(tun), [])
    return tun["init_checkpoint"].format(hash=h)


def study_config(tun: dict, study: str, params: dict, seed: int, extra: list[str], data_root: str | None,
                 final: bool = False) -> dict:
    spec = tun["studies"][study]
    ov = (preprocessing_overrides(tun) + spec.get("overrides", []) + list(tun.get("fixed_overrides", []))
          + params_to_overrides(params, tun) + extra + [f"train.seed={seed}", f"model.name={study + ('_tuned' if final else '')}"])
    if final:
        ov.append("output.save_checkpoints=true")
    return load_config(tun["task"], spec.get("base_model", "hierarchical"), overrides=ov, data_root=data_root)


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
def tune(tun: dict, study_name: str, out_root: Path, storage: str, extra: list[str], data_root: str | None,
         n_trials: int) -> None:
    import optuna

    sampler = optuna.samplers.TPESampler(seed=int(tun.get("sampler_seed", 42)))
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    study = optuna.create_study(study_name=f"{tun['name']}_{study_name}", storage=storage, direction="maximize",
                                sampler=sampler, pruner=pruner, load_if_exists=True)
    done = len([t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")])
    todo = max(0, n_trials - done)
    print(f"\n######## Optuna study {study_name}: {done} trials done, {todo} to go ########")
    if todo == 0:
        return
    device = get_device("auto")
    trial_root = out_root / study_name / "trials"

    def objective(trial):
        params = suggest(trial, tun["search_space"], study_name)
        cfg = study_config(tun, study_name, params, int(tun.get("tuning_seed", 0)), extra, data_root)
        table = build_task_table(cfg)
        folds = get_or_create_splits(table, cfg)
        tdir = trial_root / f"trial_{trial.number:03d}"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "params.json").write_text(json.dumps(params, indent=2))
        vals, t0 = [], time.time()
        for split in folds:
            m = train_fold(cfg, table, split, tdir, device)
            if device.type == "cuda":
                import torch
                torch.cuda.empty_cache()
            vals.append(m["best_val_score"])
            trial.report(float(np.mean(vals)), step=split["fold"])
            trial.set_user_attr(f"val_fold{split['fold']}", m["best_val_score"])
            if trial.should_prune():
                shutil.rmtree(tdir, ignore_errors=True)
                raise optuna.TrialPruned()
        trial.set_user_attr("minutes", (time.time() - t0) / 60)
        shutil.rmtree(tdir, ignore_errors=True)   # tuning runs are not kept (only their validation score)
        return float(np.mean(vals))

    study.optimize(objective, n_trials=todo, gc_after_trial=True)


def export_study(tun: dict, study_name: str, out_root: Path, storage: str) -> dict | None:
    import optuna

    try:
        study = optuna.load_study(study_name=f"{tun['name']}_{study_name}", storage=storage)
    except KeyError:
        return None
    complete = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not complete:
        return None
    d = out_root / study_name
    d.mkdir(parents=True, exist_ok=True)
    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "duration"))
    df.to_csv(d / "trials.csv", index=False)
    best = study.best_trial
    (d / "best_params.yaml").write_text(yaml.safe_dump(
        {"study": study_name, "trial": best.number, "mean_val_macro_f1": best.value, "params": best.params,
         "n_complete": len(complete), "n_pruned": sum(t.state.name == "PRUNED" for t in study.trials)},
        sort_keys=False), encoding="utf-8")

    imp = {}
    if len(complete) >= 5:
        try:
            imp = optuna.importance.get_param_importances(study)
            pd.Series(imp, name="importance").to_csv(d / "param_importance.csv")
        except Exception as e:  # noqa: BLE001
            print(f"[tuning] importance not computed: {e}")
    _figures(study_name, df, imp, out_root)
    return best.params


def _figures(study_name: str, df: pd.DataFrame, imp: dict, out_root: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from octa500.visual import aplicar_estilo, exportar_figura
        aplicar_estilo()
    except Exception:  # noqa: BLE001
        exportar_figura = None
    fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    c = df[df["state"] == "COMPLETE"].sort_values("number")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(c["number"], c["value"], s=18, color="#4C72B0", label="Completed trial")
    ax.plot(c["number"], c["value"].cummax(), color="#C44E52", lw=2, label="Best so far")
    ax.set_xlabel("Trial"); ax.set_ylabel("Mean validation macro-F1 (5 folds)")
    ax.set_title(f"Optuna optimisation history — {study_name}"); ax.legend()
    _save(fig, fig_dir, f"07_tuning_{study_name}_optimization_history", exportar_figura)

    if imp:
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(imp) + 1.2))
        names = list(imp)[::-1]
        ax.barh(names, [imp[n] for n in names], color="#4C72B0")
        ax.set_xlabel("Importance (fANOVA)"); ax.set_title(f"Hyperparameter importance — {study_name}")
        _save(fig, fig_dir, f"07_tuning_{study_name}_param_importance", exportar_figura)


def _save(fig, folder: Path, name: str, exporter) -> None:
    if exporter:
        exporter(fig, folder, name)
    else:
        for ext in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    import matplotlib.pyplot as plt
    plt.close(fig)


# ---------------------------------------------------------------------------
# Final evaluation (test folds, once) + comparison
# ---------------------------------------------------------------------------
def final_runs(tun: dict, study_name: str, params: dict, out_root: Path, extra: list[str], data_root: str | None,
               report_only: bool) -> list[Path]:
    name = f"{study_name}_tuned"
    dirs = []
    for s in tun["final_seeds"]:
        target = out_root / "final" / name / f"seed_{s}" / tun["task"] / name
        if not (target / "summary.json").exists():
            if report_only:
                print(f"[tuning] {name} seed {s}: not run yet")
                continue
            cfg = study_config(tun, study_name, params, s, extra, data_root, final=True)
            cfg["output"]["results_dir"] = str(out_root / "final" / name / f"seed_{s}")
            run(cfg)
        dirs.append(target)
    return dirs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG_DIR / "experiments" / "h3_tuning.yaml"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--study", default=None, help="tune only this study")
    ap.add_argument("--trials", type=int, default=None, help="override n_trials")
    ap.add_argument("--final-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("-o", "--override", nargs="*", default=[], help="extra overrides for every run (smoke test)")
    args = ap.parse_args()

    tun = load_yaml(args.config)
    out_root = Path(args.out) if args.out else PROJECT_ROOT / "results" / tun["name"]
    out_root.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(out_root / 'optuna.db').as_posix()}"
    studies = [args.study] if args.study else list(tun["studies"])
    n_trials = args.trials or int(tun["n_trials"])

    if not (args.final_only or args.report_only):
        for st in studies:
            tune(tun, st, out_root, storage, args.override, args.data_root, n_trials)

    best = {st: export_study(tun, st, out_root, storage) for st in tun["studies"]}
    if args.study and not (args.final_only or args.report_only):
        print("[tuning] single study tuned; run without --study (or with --final-only) for the final evaluation")
        return

    sources = {}
    for st, params in best.items():
        if params is None:
            print(f"[tuning] study {st} has no completed trials")
            continue
        sources[f"{st}_tuned"] = final_runs(tun, st, params, out_root, args.override, args.data_root,
                                            args.report_only)
    # untuned models and baselines (not retrained)
    ref_exp = {"name": tun["name"], "task": tun["task"], "seeds": tun["final_seeds"],
               "models": {m: {"from_experiment": p} for m, p in tun.get("compare_with", {}).items()}}
    if not args.override:
        sources = {**run_models(ref_exp, out_root, args.data_root, [], report_only=True), **sources}
    if not sources or any(len(d) != len(tun["final_seeds"]) for d in sources.values()):
        print("[tuning] some final runs are missing; comparison not written")
        return
    classes = load_config(tun["task"], "late_fusion", overrides=args.override,
                          data_root=args.data_root)["task"]["class_names"]
    cmp_exp = {"name": tun["name"], "task": tun["task"], "seeds": tun["final_seeds"],
               "reference": tun.get("reference"), "bootstrap": tun.get("bootstrap", 2000)}
    compare(cmp_exp, sources, classes, out_root)


if __name__ == "__main__":
    main()
