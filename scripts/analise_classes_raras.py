"""Effect of the rare classes (CNV, CSC, RVO) on the common classes (NORMAL, AMD, DR).

    python scripts/analise_classes_raras.py

Same 169 exams (6mm NORMAL/AMD/DR), same models, same seeds (0, 1, 2) and seed ensembles:
  * H3 (trained with 6 classes), evaluated in two ways:
      - "6-class": the prediction may be a rare class (counts as an error)
      - "restricted": argmax over NORMAL/AMD/DR only
  * H4a (trained with NORMAL/AMD/DR only)
Output: results/h4_rare_class_effect/rare_class_effect.md / .csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from octa500.modelacao.exp_config import load_yaml  # noqa: E402
from octa500.modelacao.experiments import run_models  # noqa: E402

H3_CLASSES = ["NORMAL", "AMD", "CNV", "DR", "CSC", "RVO"]
COMMON = ["NORMAL", "AMD", "DR"]
MODELS = {"oct_only": "h3_baselines", "late_fusion": "h3_baselines", "hier_none": "h3_attention", "hier_BCA": "h3_attention"}


def ensemble_probs(dirs: list[Path], classes: list[str]) -> pd.DataFrame:
    oofs = [pd.read_csv(d / "oof_predictions.csv").sort_values("key").set_index("key") for d in dirs]
    p = np.mean([o[[f"prob_{c}" for c in classes]].to_numpy() for o in oofs], axis=0)
    return pd.DataFrame(p, index=oofs[0].index, columns=classes)


def mf1(y, p):
    return f1_score(y, p, labels=COMMON, average="macro", zero_division=0), \
        f1_score(y, p, labels=COMMON, average=None, zero_division=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--h4-config", default=str(ROOT / "configs" / "experiments" / "h4a_common.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "h4_rare_class_effect"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    h4 = load_yaml(args.h4_config)
    h4["seeds"] = args.seeds
    h4["models"] = {m: h4["models"][m] for m in MODELS}
    h4_dirs = run_models(h4, ROOT / "results" / h4["name"], None, [], report_only=True)

    rows, rng = [], np.random.default_rng(0)
    for m, exp_name in MODELS.items():
        cfg = load_yaml(ROOT / "configs" / "experiments" / f"{exp_name}.yaml")
        cfg["seeds"] = args.seeds
        cfg["models"] = {m: cfg["models"][m]}
        h3_dirs = run_models(cfg, ROOT / "results" / cfg["name"], None, [], report_only=True)[m]
        if len(h3_dirs) != len(args.seeds) or len(h4_dirs[m]) != len(args.seeds):
            print(f"[rare] {m}: runs missing, skipped")
            continue
        p3 = ensemble_probs(h3_dirs, H3_CLASSES)
        p4 = ensemble_probs(h4_dirs[m], COMMON)
        truth3 = pd.read_csv(h3_dirs[0] / "oof_predictions.csv").set_index("key")["y_true"].map(dict(enumerate(H3_CLASSES)))
        keys = p4.index
        y = truth3.loc[keys].to_numpy()
        assert set(y) <= set(COMMON), "H4a exams must be the H3 NORMAL/AMD/DR exams"
        pred = {
            "H3, 6-class prediction": p3.loc[keys].idxmax(axis=1).to_numpy(),
            "H3, restricted to NORMAL/AMD/DR": p3.loc[keys, COMMON].idxmax(axis=1).to_numpy(),
            "H4a (trained on 3 classes)": p4.idxmax(axis=1).to_numpy(),
        }
        idx = rng.integers(0, len(y), size=(2000, len(y)))
        boot = {k: np.array([mf1(y[i], v[i])[0] for i in idx]) for k, v in pred.items()}
        for k, v in pred.items():
            macro, per = mf1(y, v)
            r = {"model": m, "evaluation": k, "macro_f1": macro, **{f"f1_{c}": x for c, x in zip(COMMON, per)},
                 "to_rare_class": int(np.isin(v, ["CNV", "CSC", "RVO"]).sum())}
            if k != "H3, 6-class prediction":
                d = boot[k] - boot["H3, 6-class prediction"]
                r["gain_vs_6class"] = macro - mf1(y, pred["H3, 6-class prediction"])[0]
                r["gain_ci_low"], r["gain_ci_high"] = np.percentile(d, [2.5, 97.5])
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rare_class_effect.csv", index=False)

    L = ["# Effect of the rare classes on NORMAL / AMD / DR", "",
         f"Same {len(y)} exams (6mm NORMAL/AMD/DR), seed ensembles of seeds {args.seeds}. Gain = macro-F1 − "
         "macro-F1 of the H3 6-class prediction (95 % paired bootstrap CI).", "",
         "| Model | Evaluation | Macro-F1 | NORMAL | AMD | DR | → rare class | Gain [95 % CI] |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        g = "—" if pd.isna(r.get("gain_vs_6class")) else f"{r['gain_vs_6class']:+.3f} [{r['gain_ci_low']:+.3f}, {r['gain_ci_high']:+.3f}]"
        L.append(f"| {r['model']} | {r['evaluation']} | {r['macro_f1']:.3f} | {r['f1_NORMAL']:.2f} | {r['f1_AMD']:.2f} | "
                 f"{r['f1_DR']:.2f} | {r['to_rare_class']} | {g} |")
    (out / "rare_class_effect.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
