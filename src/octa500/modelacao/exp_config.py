
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "configs"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve(name_or_path: str, subdir: str) -> Path:
    p = Path(name_or_path)
    if p.suffix in {".yaml", ".yml"} and p.exists():
        return p
    candidate = CONFIG_DIR / subdir / f"{name_or_path}.yaml"
    if not candidate.exists():
        raise FileNotFoundError(f"Config '{name_or_path}' not found (looked for {candidate})")
    return candidate


def set_by_dotted_key(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = yaml.safe_load(value) if isinstance(value, str) else value


def default_dataset_root() -> Path:
    """Same rule as octa500.config.obter_caminhos: OCTA500_DATASET or ../OCTA-500."""
    return Path(os.environ.get("OCTA500_DATASET", PROJECT_ROOT.parent / "OCTA-500")).resolve()


def load_config(task: str, model: str, base: str | Path | None = None,
                overrides: list[str] | None = None, data_root: str | None = None,
                manifest: str | None = None) -> dict:
    """Build the full experiment config. overrides: ["train.epochs=2", ...]."""
    cfg = load_yaml(base or CONFIG_DIR / "base.yaml")
    cfg = deep_merge(cfg, load_yaml(_resolve(task, "tasks")))
    cfg = deep_merge(cfg, load_yaml(_resolve(model, "models")))

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got '{item}'")
        k, v = item.split("=", 1)
        set_by_dotted_key(cfg, k.strip(), v.strip())

    if data_root:
        cfg["data"]["root"] = data_root
    cfg["data"]["root"] = str(Path(cfg["data"]["root"]).resolve() if cfg["data"]["root"] else default_dataset_root())
    if manifest:
        cfg["data"]["manifest"] = manifest

    def _abs(p: str) -> str:
        p = Path(p)
        return str(p if p.is_absolute() else PROJECT_ROOT / p)

    cfg["data"]["manifest"] = _abs(cfg["data"]["manifest"])
    for key in ("results_dir", "splits_dir"):
        cfg["output"][key] = _abs(cfg["output"][key])
    return cfg
