"""End-to-end smoke test of the modelling pipeline on a synthetic dataset (no real data needed).

    python -m pytest -q
"""

import sys
from pathlib import Path

import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_dummy_data import make  # noqa: E402
from octa500.modelacao.dataset import build_task_table  # noqa: E402
from octa500.modelacao.exp_config import load_config  # noqa: E402
from octa500.modelacao.inference import Predictor  # noqa: E402
from octa500.modelacao.splits import get_or_create_splits  # noqa: E402
from octa500.modelacao.train import run  # noqa: E402

FAST = ["train.epochs=1", "train.pretrained=false", "data.image_size=64", "cv.n_folds=3", "data.exclude_ids=[]"]


def _cfg(tmp_path, task, model, extra=()):
    out = tmp_path / "dummy"
    if not (out / "manifest.csv").exists():
        make(out, n_bscans=6, size=32)
    cfg = load_config(task, model, overrides=FAST + list(extra),
                      data_root=str(out / "dataset"), manifest=str(out / "manifest.csv"))
    cfg["output"]["results_dir"] = str(tmp_path / "results")
    cfg["output"]["splits_dir"] = str(tmp_path / "splits")
    return cfg


def test_task_tables(tmp_path):
    for task, n_classes, n in [("h1_binary", 2, 80), ("h2_grouped", 4, 46), ("h3_multiclass", 6, 46)]:
        table = build_task_table(_cfg(tmp_path, task, "octa_only"))
        assert table["label"].nunique() == n_classes and len(table) == n


def test_exclude_ids(tmp_path):
    table = build_task_table(_cfg(tmp_path, "h1_binary", "octa_only", ["data.exclude_ids=[10001,10301]"]))
    assert not {10001, 10301} & set(table["ID"])


def test_splits_are_disjoint_and_reused(tmp_path):
    cfg = _cfg(tmp_path, "h2_grouped", "octa_only")
    table = build_task_table(cfg)
    folds = get_or_create_splits(table, cfg)
    all_test = []
    for f in folds:
        assert not set(f["train"]) & set(f["test"]) and not set(f["val"]) & set(f["test"])
        all_test += f["test"]
    assert len(all_test) == len(set(all_test)) == len(table)
    assert get_or_create_splits(table, cfg) == folds


def test_train_and_predict(tmp_path):
    cfg = _cfg(tmp_path, "h2_grouped", "late_fusion")
    summary = run(cfg, folds=[0])
    assert 0.0 <= summary["macro_f1_mean"] <= 1.0
    ckpt = Path(cfg["output"]["results_dir"]) / "h2_grouped" / "late_fusion" / "fold_0" / "best.pt"
    pred = Predictor(ckpt)
    img = (np.random.rand(32, 32) * 255).astype(np.uint8)
    res = pred.predict({"octa_proj": [img], "oct_bscan": [img, img, img]})
    assert res["prediction"] in cfg["task"]["class_names"]
    assert abs(sum(res["probabilities"].values()) - 1) < 1e-4
    assert set(res["gradcam"]) == {"octa_proj", "oct_bscan"}


def test_attention_fusion_runs(tmp_path):
    summary = run(_cfg(tmp_path, "h1_binary", "late_fusion", ["model.fusion=attention"]), folds=[0])
    assert 0.0 <= summary["macro_f1_mean"] <= 1.0


# ---------------------------------------------------------------------------
# Preprocessing options
# ---------------------------------------------------------------------------
def test_retina_window_centres_on_bright_band():
    from octa500.modelacao.dataset import retina_window
    img = np.full((640, 400), 10, np.uint8)
    img[300:380] = 200                      # bright retinal band
    top, bottom = retina_window(img, 400)
    assert bottom - top == 400 and top <= 300 and bottom >= 380
    assert abs((top + bottom) / 2 - 340) < 20
    img2 = np.full((640, 400), 10, np.uint8); img2[20:60] = 200   # band near the top -> clipped at 0
    assert retina_window(img2, 400)[0] == 0


def test_stack_slice_indices():
    from octa500.modelacao.dataset import stack_slice_indices
    idx = stack_slice_indices(400, {"n_slices": 7, "span": [0.1, 0.9], "neighbour_offset": 2})
    assert len(idx) == 7 and all(len(t) == 3 for t in idx)
    assert idx[0][1] < idx[-1][1] and min(min(t) for t in idx) >= 0 and max(max(t) for t in idx) <= 399


def test_bscan_stack_model_trains(tmp_path):
    cfg = _cfg(tmp_path, "h3_multiclass", "late_fusion",
               ["model.modalities=[octa_proj, oct_bscan_stack]", "modalities.oct_bscan_stack.n_slices=3",
                "train.batch_size=4", "train.accum_steps=2", "modalities.oct_bscan_stack.crop=retina"])
    summary = run(cfg, folds=[0])
    assert 0.0 <= summary["macro_f1_mean"] <= 1.0


def test_zscore_and_projection_size(tmp_path):
    from octa500.modelacao.dataset import OCTA500Dataset, compute_norm_stats
    cfg = _cfg(tmp_path, "h3_multiclass", "late_fusion",
               ["data.normalization=zscore", "modalities.octa_proj.size=48", "model.modalities=[octa_proj, oct_proj]"])
    table = build_task_table(cfg)
    stats = compute_norm_stats(table.head(10), cfg, ["octa_proj"])
    mean, std = stats["octa_proj"]
    assert len(mean) == 3 and all(0 < s < 1 for s in std)
    ds = OCTA500Dataset(table.head(10), cfg, ["octa_proj"], train=False, norm_stats=stats)
    x = torch.stack([ds[i]["inputs"]["octa_proj"] for i in range(10)])
    assert x.shape[-1] == 48 and abs(float(x.mean())) < 0.2   # ~zero mean after z-score
    summary = run(cfg, folds=[0])
    assert "norm_stats" in json.loads((Path(cfg["output"]["results_dir"]) / "h3_multiclass" / "late_fusion"
                                       / "fold_0" / "metrics.json").read_text())


def test_seed_changes_run_but_not_splits(tmp_path):
    cfg0 = _cfg(tmp_path, "h2_grouped", "octa_only", ["train.seed=0"])
    cfg1 = _cfg(tmp_path, "h2_grouped", "octa_only", ["train.seed=1"])
    t = build_task_table(cfg0)
    assert get_or_create_splits(t, cfg0) == get_or_create_splits(t, cfg1)


def test_preproc_ablation_smoke(tmp_path, monkeypatch):
    """Two-stage mini ablation on the dummy data: runs, reuses identical configs, writes the report."""
    import yaml as _yaml
    from octa500.modelacao import preproc_ablation as pa
    out = tmp_path / "dummy"
    if not (out / "manifest.csv").exists():
        make(out, n_bscans=6, size=32)
    abl = {"task": "h3_multiclass", "model": "late_fusion", "seeds": [0], "primary_metric": "macro_f1",
           "decision_rule": {"min_gain": 0.01}, "base_overrides": [],
           "stages": [{"name": "s1", "options": [{"name": "a", "overrides": []},
                                                 {"name": "b", "overrides": ["data.normalization=zscore"]}]},
                      {"name": "s2", "options": [{"name": "c", "overrides": []},
                                                 {"name": "d", "overrides": ["modalities.octa_proj.size=48"]}]}]}
    cfgp = tmp_path / "abl.yaml"; cfgp.write_text(_yaml.safe_dump(abl))
    extra = FAST + [f"data.manifest={out / 'manifest.csv'}", f"output.splits_dir={tmp_path / 'splits'}"]
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfgp), "--data-root", str(out / "dataset"),
                                      "--out", str(tmp_path / "abl"), "-o", *extra])
    pa.main()
    rep = (tmp_path / "abl" / "preproc_ablation_report.md").read_text()
    assert "s1" in rep and "s2" in rep and "(chosen)" in rep
    chosen = _yaml.safe_load((tmp_path / "abl" / "chosen_preprocessing.yaml").read_text())
    assert set(chosen["stages"]) == {"s1", "s2"}
    # 3 distinct configurations (s2/c == winner of s1) -> 3 run folders
    assert len([p for p in (tmp_path / "abl" / "runs").iterdir() if p.is_dir()]) == 3


def test_experiments_baselines_and_comparison(tmp_path, monkeypatch):
    """Mini version of configs/experiments/h3_baselines.yaml: 3 models x 2 seeds + age baseline + comparison."""
    import yaml as _yaml
    from octa500.modelacao import experiments as ex
    out = tmp_path / "dummy"
    make(out, n_bscans=6, size=32)
    pre = tmp_path / "chosen.yaml"
    pre.write_text(_yaml.safe_dump({"overrides": ["modalities.octa_proj.size=48", "modalities.oct_bscan_stack.n_slices=3"]}))
    exp = {"name": "mini", "task": "h3_multiclass", "seeds": [0, 1], "preprocessing": str(pre),
           "models": {"octa_only": {"overrides": ["model.modalities=[octa_proj]"]},
                      "oct_only": {"overrides": ["model.modalities=[oct_proj, oct_bscan_stack]"]},
                      "late_fusion": {"overrides": ["model.modalities=[octa_proj, oct_proj, oct_bscan_stack]"]}},
           "age_baseline": True, "reference": "oct_only", "delta": "model_minus_reference", "ensemble": True,
           "bootstrap": 200}
    cfgp = tmp_path / "exp.yaml"; cfgp.write_text(_yaml.safe_dump(exp))
    extra = FAST + [f"data.manifest={out / 'manifest.csv'}", f"output.splits_dir={tmp_path / 'splits'}"]
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfgp), "--data-root", str(out / "dataset"),
                                      "--out", str(tmp_path / "res"), "-o", *extra])
    ex.main()
    df = __import__("pandas").read_csv(tmp_path / "res" / "comparison.csv")
    assert set(df["model"]) == {"octa_only", "oct_only", "late_fusion", "age_only"}
    assert (df["ci_low"] <= df["macro_f1_oof"]).all() and (df["macro_f1_oof"] <= df["ci_high"]).all()
    assert set(df["analysis"]) == {"single", "ensemble"}
    rep = (tmp_path / "res" / "comparison_report.md").read_text()
    assert "Seed ensemble" in rep and "model − oct_only" in rep
    # Δ sign convention: model − reference
    r = df[(df["analysis"] == "ensemble") & (df["model"] == "late_fusion")].iloc[0]
    o = df[(df["analysis"] == "ensemble") & (df["model"] == "oct_only")].iloc[0]
    assert abs(r["diff_vs_ref"] - (r["macro_f1_oof"] - o["macro_f1_oof"])) < 1e-9


# ---------------------------------------------------------------------------
# Proposed attention model
# ---------------------------------------------------------------------------
def test_hierarchical_attention_forward_all_variants():
    from octa500.modelacao.models.attention import HierarchicalAttentionModel, sincos_2d
    types = {"octa_proj": "projection", "oct_proj": "projection", "oct_bscan_stack": "bscan_stack"}
    x = {"octa_proj": torch.randn(2, 3, 64, 64), "oct_proj": torch.randn(2, 3, 64, 64),
         "oct_bscan_stack": torch.randn(2, 5, 3, 64, 64)}
    for s in (False, True):
        for c in (False, True):
            for a in (False, True):
                m = HierarchicalAttentionModel(list(types), types, 6, "resnet18", False,
                                               {"slice_attention": s, "cross_attention": c, "modality_gate": a, "dim": 32, "heads": 4})
                out = m(x)
                assert out.shape == (2, 6)
                assert ("slices:oct_bscan_stack" in m.last_attention) == s
                assert (m.last_modality_weights is not None) == a
                if a:
                    assert torch.allclose(m.last_modality_weights.sum(1), torch.ones(2), atol=1e-5)
                if c:
                    assert m.last_attention["cross:octa_proj"].shape == (2, 4, 4 + 5)  # 2x2 OCT tokens + 5 slices
    pe = sincos_2d(3, 3, 32, "cpu")
    assert pe.shape == (9, 32) and not torch.allclose(pe[0], pe[1])


def test_attention_experiment_reuses_baselines(tmp_path, monkeypatch):
    import yaml as _yaml
    import pandas as pd
    from octa500.modelacao import experiments as ex
    out = tmp_path / "dummy"
    make(out, n_bscans=6, size=32)
    pre = tmp_path / "chosen.yaml"
    pre.write_text(_yaml.safe_dump({"overrides": ["modalities.oct_bscan_stack.n_slices=3",
                                                  "model.modalities=[octa_proj, oct_proj, oct_bscan_stack]"]}))
    extra = FAST + [f"data.manifest={out / 'manifest.csv'}", f"output.splits_dir={tmp_path / 'splits'}"]
    base = {"name": "mini_base", "task": "h3_multiclass", "seeds": [0], "preprocessing": str(pre),
            "models": {"late_fusion": {"overrides": []}}, "reference": "late_fusion", "bootstrap": 100}
    basep = tmp_path / "base.yaml"; basep.write_text(_yaml.safe_dump(base))
    # baselines are looked up in PROJECT_ROOT/results/<name>: point PROJECT_ROOT to tmp
    monkeypatch.setattr(ex, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(basep), "--data-root", str(out / "dataset"), "-o", *extra])
    ex.main()
    att = {"name": "mini_att", "task": "h3_multiclass", "seeds": [0], "preprocessing": str(pre),
           "models": {"late_fusion": {"from_experiment": str(basep)},
                      "hier_BCA": {"base_model": "hierarchical", "overrides": ["model.attention.dim=32"]}},
           "reference": "hier_BCA", "bootstrap": 100}
    attp = tmp_path / "att.yaml"; attp.write_text(_yaml.safe_dump(att))
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(attp), "--data-root", str(out / "dataset"), "-o", *extra])
    ex.main()
    df = pd.read_csv(tmp_path / "results" / "mini_att" / "comparison.csv")
    assert set(df["model"]) == {"late_fusion", "hier_BCA"}
    pred = pd.read_csv(next((tmp_path / "results" / "mini_att").glob("hier_BCA/seed_0/*/hier_BCA/fold_0/predictions.csv")))
    assert {"w_octa_proj", "w_oct_proj", "w_oct_bscan_stack", "slice0_oct_bscan_stack"} <= set(pred.columns)


def test_ablation_reuse_only_for_late_fusion(tmp_path, monkeypatch):
    """Regression: a different architecture with identical overrides must NOT reuse the late-fusion runs."""
    from octa500.modelacao import experiments as ex
    import yaml as _yaml
    pre = tmp_path / "chosen.yaml"; pre.write_text(_yaml.safe_dump({"overrides": ["data.align_os_to_od=false"]}))
    exp = {"task": "h3_multiclass", "seeds": [0], "preprocessing": str(pre)}
    fake = tmp_path / "abl"
    monkeypatch.setattr(ex, "reusable_ablation_dir", lambda e, ov, s: fake)
    trained = []
    monkeypatch.setattr(ex, "run", lambda cfg: trained.append(cfg["model"]["name"]))
    monkeypatch.setattr(ex, "load_config", lambda *a, **k: {"model": {"name": k["overrides"][-2].split("=")[1]},
                                                             "output": {}})
    exp["models"] = {"late_fusion": {"overrides": []}, "hier_BCA": {"base_model": "hierarchical", "overrides": []}}
    src = ex.run_models(exp, tmp_path / "out", None, [], report_only=False)
    assert src["late_fusion"] == [fake]          # baseline reused
    assert trained == ["hier_BCA"]               # attention model trained, not reused


def test_two_stage_init_copies_late_fusion_encoders(tmp_path):
    from octa500.modelacao.models.attention import HierarchicalAttentionModel
    from octa500.modelacao.models.classifier import MultimodalClassifier
    from octa500.modelacao.train import init_encoders_from_checkpoint, set_encoders_trainable
    mods = ["octa_proj", "oct_proj", "oct_bscan_stack"]
    types = {"octa_proj": "projection", "oct_proj": "projection", "oct_bscan_stack": "bscan_stack"}
    lf = MultimodalClassifier(mods, 6, "resnet18", False, "concat")
    ck = tmp_path / "best.pt"
    torch.save({"state_dict": lf.state_dict(), "config": {}}, ck)
    hm = HierarchicalAttentionModel(mods, types, 6, "resnet18", False, {"dim": 32})
    n = init_encoders_from_checkpoint(hm, ck)
    assert n == len([k for k in lf.state_dict() if k.startswith("encoders.")])     # every encoder tensor copied
    assert torch.equal(hm.encoders["octa_proj"][0].weight, lf.encoders["octa_proj"].conv1.weight)
    assert torch.equal(hm.encoders["oct_bscan_stack"][7][1].conv2.weight, lf.encoders["oct_bscan_stack"].layer4[1].conv2.weight)
    set_encoders_trainable(hm, False)
    assert not any(p.requires_grad for p in hm.encoders.parameters()) and all(p.requires_grad for p in hm.head.parameters())


def test_training_with_init_freeze_and_label_smoothing(tmp_path):
    cfg0 = _cfg(tmp_path, "h3_multiclass", "late_fusion", ["model.modalities=[octa_proj, oct_proj]"])
    run(cfg0, folds=[0])
    ck = Path(cfg0["output"]["results_dir"]) / "h3_multiclass" / "late_fusion" / "fold_{fold}" / "best.pt"
    cfg = _cfg(tmp_path, "h3_multiclass", "hierarchical",
               ["model.modalities=[octa_proj, oct_proj]", "model.attention.dim=32", f"train.init_checkpoint={ck}",
                "train.freeze_encoders_epochs=1", "train.epochs=2", "train.label_smoothing=0.1"])
    cfg["output"]["results_dir"] = str(tmp_path / "res2")
    s = run(cfg, folds=[0])
    assert 0.0 <= s["macro_f1_mean"] <= 1.0


def test_optuna_tuning_smoke(tmp_path, monkeypatch):
    """Two tiny studies (3 trials each) + final evaluation + comparison, on synthetic data."""
    import yaml as _yaml
    import pandas as pd
    from octa500.modelacao import tuning as tu
    out = tmp_path / "dummy"
    make(out, n_bscans=6, size=32)
    extra = FAST + [f"data.manifest={out / 'manifest.csv'}", f"output.splits_dir={tmp_path / 'splits'}",
                    "modalities.oct_bscan_stack.n_slices=3"]
    # late-fusion checkpoints used by the two-stage option (same folds, seed 0)
    lf = load_config("h3_multiclass", "late_fusion", overrides=extra + ["model.modalities=[octa_proj, oct_proj, oct_bscan_stack]"],
                     data_root=str(out / "dataset"))
    lf["output"]["results_dir"] = str(tmp_path / "lf" / "seed_0")
    run(lf)
    tun = {"name": "mini_tuning", "task": "h3_multiclass", "preprocessing": None, "tuning_seed": 0, "final_seeds": [0],
           "sampler_seed": 1, "n_trials": 3, "fixed_overrides": ["output.save_checkpoints=false"],
           "init_checkpoint": str(tmp_path / "lf" / "seed_{{seed}}" / "h3_multiclass" / "late_fusion" / "fold_{{fold}}" / "best.pt"),
           "studies": {"hier_BCA": {"base_model": "hierarchical", "overrides": ["model.attention.dim=32"]},
                       "hier_none": {"base_model": "hierarchical", "overrides": ["model.attention.dim=32",
                                     "model.attention.slice_attention=false", "model.attention.cross_attention=false",
                                     "model.attention.modality_gate=false"]}},
           "search_space": {"train.lr": {"type": "float", "low": 1e-4, "high": 3e-4, "log": True},
                            "model.attention.dropout": {"type": "float", "low": 0.1, "high": 0.3, "only": ["hier_BCA"]},
                            "init": {"type": "categorical", "choices": ["none", "late_fusion"]},
                            "train.freeze_encoders_epochs": {"type": "categorical", "choices": [0, 1], "only_if": {"init": "late_fusion"}}},
           "reference": "hier_BCA_tuned", "bootstrap": 100}
    monkeypatch.setattr(tu, "preprocessing_overrides", lambda t: ["model.modalities=[octa_proj, oct_proj, oct_bscan_stack]"])
    cfgp = tmp_path / "tun.yaml"; cfgp.write_text(_yaml.safe_dump(tun))
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfgp), "--data-root", str(out / "dataset"),
                                      "--out", str(tmp_path / "res"), "-o", *extra])
    tu.main()
    res = tmp_path / "res"
    for st in ("hier_BCA", "hier_none"):
        best = _yaml.safe_load((res / st / "best_params.yaml").read_text())
        assert best["n_complete"] + best["n_pruned"] == 3
        assert ("model.attention.dropout" in best["params"]) == (st == "hier_BCA")
    df = pd.read_csv(res / "comparison.csv")
    assert set(df["model"]) == {"hier_BCA_tuned", "hier_none_tuned"}
    assert not any(any((res / st / "trials").glob("trial_*")) for st in ("hier_BCA", "hier_none"))   # tuning runs cleaned


def test_rare_class_analysis(tmp_path, monkeypatch):
    """Synthetic H3/H4a out-of-fold predictions on the same exams -> rare-class effect table."""
    import importlib
    import pandas as pd
    sys.path.insert(0, str(ROOT / "scripts"))
    rc = importlib.import_module("analise_classes_raras")
    rng = np.random.default_rng(0)
    keys = [f"6mm_{10001 + i}" for i in range(30)]
    y3 = np.array([0, 1, 3] * 10)                     # NORMAL, AMD, DR in H3 indexing
    def write(d, classes, y, noise):
        d.mkdir(parents=True, exist_ok=True)
        p = rng.random((len(y), len(classes))) * noise
        p[np.arange(len(y)), y] += 1
        p /= p.sum(1, keepdims=True)
        df = pd.DataFrame(p, columns=[f"prob_{c}" for c in classes]); df.insert(0, "key", keys); df.insert(1, "y_true", y)
        df.to_csv(d / "oof_predictions.csv", index=False)
    def fake_run_models(exp, root, data_root, extra, report_only):
        out = {}
        for m in exp["models"]:
            dirs = []
            for s in exp["seeds"]:
                d = tmp_path / exp["name"] / m / f"seed_{s}"
                if exp["task"] == "h4a_common":
                    write(d, ["NORMAL", "AMD", "DR"], np.array([0, 1, 2] * 10), 0.5)
                else:
                    write(d, rc.H3_CLASSES, y3, 1.5)
                dirs.append(d)
            out[m] = dirs
        return out
    monkeypatch.setattr(rc, "run_models", fake_run_models)
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "out")])
    rc.main()
    df = pd.read_csv(tmp_path / "out" / "rare_class_effect.csv")
    assert set(df["model"]) == set(rc.MODELS) and len(df) == 3 * len(rc.MODELS)
    assert (tmp_path / "out" / "rare_class_effect.md").exists()
