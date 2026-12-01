"""Loading of configs/eval.yaml and the per-scene split files."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

EVAL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = EVAL_DIR / "configs/eval.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = Path(v)
    return cfg


def scene_ids(cfg: dict, requested: list[str] | None = None) -> list[str]:
    if requested:
        return list(requested)
    if cfg["scenes"] != "all":
        return list(cfg["scenes"])
    raw = cfg["paths"]["raw_root"]
    return sorted(d.name for d in raw.iterdir() if (d / cfg["data"]["source_subdir"]).is_dir())


def load_split(cfg: dict, scene: str) -> dict:
    return json.loads((cfg["paths"]["splits_dir"] / f"{scene}.json").read_text())
