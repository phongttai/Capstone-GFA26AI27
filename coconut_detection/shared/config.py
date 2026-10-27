"""YAML configs with `defaults:` inheritance, `${a.b}` interpolation and `key=value` CLI overrides.

Every path in a config (including the files listed under `defaults:`) is relative to the project folder
coconut_detection/, so detection/, classification/ and cloud/ configs can share shared/configs/*.yaml.
On Kaggle / SageMaker the data and output folders are replaced through the COCONUT_* environment variables.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_OVERRIDES = {
    "COCONUT_UAV_ROOT": "paths.uav_root",
    "COCONUT_UAV_RAW_ROOT": "paths.uav_raw_root",
    "COCONUT_LEAF_ROOT": "paths.leaf_root",
    "COCONUT_OUTPUT_ROOT": "paths.output_root",
    "COCONUT_CONVERTED_ROOT": "paths.converted_root",
}
_REF = re.compile(r"\$\{([a-zA-Z0-9_.]+)\}")


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def get_key(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"config key not found: {dotted}")
        node = node[part]
    return node


def set_key(cfg: dict, dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    node = cfg
    for part in parents:
        node = node.setdefault(part, {})
    node[last] = value


def _load_file(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular defaults: {' -> '.join(map(str, seen + (path,)))}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    merged: dict = {}
    for d in raw.pop("defaults", []) or []:
        merged = deep_merge(merged, _load_file(resolve_path(d), seen + (path,)))
    return deep_merge(merged, raw)


def _interpolate(node: Any, root: dict) -> Any:
    if isinstance(node, dict):
        return {k: _interpolate(v, root) for k, v in node.items()}
    if isinstance(node, list):
        return [_interpolate(v, root) for v in node]
    if isinstance(node, str):
        whole = _REF.fullmatch(node)
        if whole:  # keep the referenced type when the value is only a reference
            return _interpolate(get_key(root, whole.group(1)), root)
        return _REF.sub(lambda m: str(_interpolate(get_key(root, m.group(1)), root)), node)
    return node


def parse_override(text: str) -> tuple[str, Any]:
    """'train.epochs=50' -> ('train.epochs', 50); the value is parsed as YAML."""
    if "=" not in text:
        raise ValueError(f"override must be key=value, got {text!r}")
    key, value = text.split("=", 1)
    return key.strip(), yaml.safe_load(value)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    p = Path(path)
    if not p.exists():
        p = resolve_path(p)
    cfg = _load_file(p)
    for env, key in ENV_OVERRIDES.items():
        if os.environ.get(env):
            set_key(cfg, key, os.environ[env])
    for ov in overrides or []:
        set_key(cfg, *parse_override(ov))
    for k, v in (cfg.get("paths") or {}).items():
        cfg["paths"][k] = resolve_path(v).as_posix()
    cfg = _interpolate(cfg, cfg)
    cfg["_source"] = p.as_posix()
    return cfg
