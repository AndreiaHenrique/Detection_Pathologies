"""Sequential preprocessing ablation (one factor per stage, winner carried forward).

    python -m octa500.modelacao.preproc_ablation                 # run (resumes where it stopped)
    python -m octa500.modelacao.preproc_ablation --report-only   # rebuild the report from saved runs
    python -m octa500.modelacao.preproc_ablation -o train.epochs=2 cv.n_folds=3 --seeds 0   # smoke test

Every option is trained with the same folds and several seeds. Identical configurations are trained
once and reused (e.g. the default of a stage = the winner of the previous stage).
Outputs (results/preproc_ablation/):
    runs/<config-hash>/seed_<s>/...        per-run results (same layout as train.py)
    preproc_ablation_report.md             tables + decisions, ready to adapt for the thesis
    preproc_ablation_options.csv           one row per (stage, option)
    chosen_preprocessing.yaml              final overrides to use in the next experiments
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .exp_config import CONFIG_DIR, PROJECT_ROOT, load_config, load_yaml
from .train import run


def canonical(overrides: list[str]) -> dict:
    """Last assignment of each key wins; returns {key: value_string}."""
    out = {}
    for o in overrides:
        k, v = o.split("=", 1)
        out[k.strip()] = v.strip()
    return dict(sorted(out.items()))


def config_hash(overrides: list[str], extra: list[str]) -> str:
    blob = json.dumps({"o": canonical(overrides), "x": canonical(extra)}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def run_option(abl: dict, overrides: list[str], extra: list[str], seeds: list[int], out_root: Path,
               data_root: str | None) -> tuple[str, list[dict], float]:
    h = config_hash(overrides, extra)
    summaries, t0 = [], time.time()
    for s in seeds:
        cfg = load_config(abl["task"], abl["model"], overrides=overrides + extra + [f"train.seed={s}"],
                          data_root=data_root)
        cfg["output"]["results_dir"] = str(out_root / "runs" / h / f"seed_{s}")
        summ = Path(cfg["output"]["results_dir"]) / cfg["task"]["name"] / cfg["model"]["name"] / "summary.json"
        if summ.exists():
            print(f"[ablation] reuse {h} seed {s}")
        else:
            run(cfg)
        summaries.append(json.loads(summ.read_text()) | {"_dir": str(summ.parent)})
    (out_root / "runs" / h / "overrides.json").write_text(json.dumps(canonical(overrides + extra), indent=2))
    return h, summaries, time.time() - t0


def aggregate(summaries: list[dict], metric: str) -> dict:
    fold_vals, per_class = [], []
    for s in summaries:
        d = Path(s["_dir"])
        for f in sorted(d.glob("fold_*/metrics.json")):
            fold_vals.append(json.loads(f.read_text())[metric])
        per_class.append(s["pooled"]["per_class_f1"])
    seed_means = [s[f"{metric}_mean"] for s in summaries]
    out = {
        f"{metric}_mean": float(np.mean(fold_vals)),
        f"{metric}_std": float(np.std(fold_vals)),
        f"{metric}_seed_std": float(np.std(seed_means)),
        "balanced_accuracy_mean": float(np.mean([s["balanced_accuracy_mean"] for s in summaries])),
        "auc_mean": float(np.nanmean([s["auc_mean"] for s in summaries])),
        "n_runs": len(fold_vals),
    }
    classes = per_class[0].keys()
    out["per_class_f1"] = {c: float(np.mean([p[c] for p in per_class])) for c in classes}
    return out


def decide(stage_rows: list[dict], metric: str, min_gain: float) -> str:
    default = stage_rows[0]
    best = max(stage_rows, key=lambda r: r[f"{metric}_mean"])
    if best is default or best[f"{metric}_mean"] - default[f"{metric}_mean"] < min_gain:
        return default["option"]
    return best["option"]


def write_report(abl: dict, rows: list[dict], decisions: list[dict], chosen: list[str], out_root: Path) -> None:
    m = abl["primary_metric"]
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "per_class_f1"} |
                       {f"f1_{c}": v for c, v in r["per_class_f1"].items()} for r in rows])
    df.to_csv(out_root / "preproc_ablation_options.csv", index=False)

    L = ["# Preprocessing ablation — task H3 (late-fusion baseline)", "",
         f"Sequential one-factor-at-a-time design. Each option: {len(abl['seeds'])} seeds × same 5 folds. "
         f"Metric: **{m}** (mean ± std over all fold×seed runs). Decision rule (fixed beforehand): the first "
         f"option of each stage is kept unless another option is better by ≥ {abl['decision_rule']['min_gain']}.", ""]
    for d in decisions:
        st = [r for r in rows if r["stage"] == d["stage"]]
        classes = list(st[0]["per_class_f1"].keys())
        L += [f"## {d['stage']}", "", f"*{d['question']}*", "",
              "| Option | Macro-F1 | Seed std | Bal. acc. | AUC | " + " | ".join(f"F1 {c}" for c in classes) + " | Time (min) |",
              "|---|---|---|---|---|" + "---|" * len(classes) + "---|"]
        for r in st:
            mark = " **(chosen)**" if r["option"] == d["chosen"] else ""
            L.append(f"| {r['option']}{mark} | {r[f'{m}_mean']:.3f} ± {r[f'{m}_std']:.3f} | {r[f'{m}_seed_std']:.3f} | "
                     f"{r['balanced_accuracy_mean']:.3f} | {r['auc_mean']:.3f} | "
                     + " | ".join(f"{r['per_class_f1'][c]:.2f}" for c in classes)
                     + f" | {r['minutes']:.0f} |")
        L += ["", f"Decision: **{d['chosen']}**", ""]
    L += ["## Final preprocessing (overrides)", "", "```", *chosen, "```"]
    (out_root / "preproc_ablation_report.md").write_text("\n".join(L), encoding="utf-8")
    (out_root / "chosen_preprocessing.yaml").write_text(
        yaml.safe_dump({"task": abl["task"], "overrides": chosen,
                        "stages": {d["stage"]: d["chosen"] for d in decisions}}, sort_keys=False),
        encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG_DIR / "preproc_ablation.yaml"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "preproc_ablation"))
    ap.add_argument("--report-only", action="store_true", help="only use runs that already exist")
    ap.add_argument("-o", "--override", nargs="*", default=[], help="extra overrides for every run (e.g. smoke test)")
    args = ap.parse_args()

    abl = load_yaml(args.config)
    if args.seeds is not None:
        abl["seeds"] = args.seeds
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    metric, min_gain = abl["primary_metric"], abl["decision_rule"]["min_gain"]

    chosen = list(abl.get("base_overrides", []))
    rows, decisions = [], []
    for stage in abl["stages"]:
        print(f"\n######## {stage['name']} ########")
        stage_rows = []
        for opt in stage["options"]:
            ov = chosen + opt["overrides"]
            if args.report_only:
                h = config_hash(ov, args.override)
                dirs = [out_root / "runs" / h / f"seed_{s}" / abl["task"] / abl["model"] for s in abl["seeds"]]
                if not all((d / "summary.json").exists() for d in dirs):
                    print(f"[ablation] {stage['name']}/{opt['name']}: not run yet")
                    continue
                summaries = [json.loads((d / "summary.json").read_text()) | {"_dir": str(d)} for d in dirs]
                secs = 0.0
            else:
                h, summaries, secs = run_option(abl, ov, args.override, abl["seeds"], out_root, args.data_root)
            agg = aggregate(summaries, metric)
            stage_rows.append({"stage": stage["name"], "option": opt["name"], "hash": h,
                               "overrides": "; ".join(opt["overrides"]), "minutes": secs / 60, **agg})
            print(f"[ablation] {stage['name']}/{opt['name']}: {metric} {agg[f'{metric}_mean']:.4f}")
        if not stage_rows:
            break
        rows += stage_rows
        win = decide(stage_rows, metric, min_gain)
        win_opt = next(o for o in stage["options"] if o["name"] == win)
        chosen = chosen + win_opt["overrides"]
        decisions.append({"stage": stage["name"], "question": stage.get("question", ""), "chosen": win})
        write_report(abl, rows, decisions, [f"{k}={v}" for k, v in canonical(chosen).items()], out_root)
        print(f"[ablation] {stage['name']} -> {win}")
        if len(stage_rows) < len(stage["options"]):
            break  # report-only with a partially run stage

    print(f"\nReport: {out_root / 'preproc_ablation_report.md'}")


if __name__ == "__main__":
    main()
