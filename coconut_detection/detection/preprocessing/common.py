"""Helpers shared by the per-model preprocessing steps: which lists to convert, where a step writes, and the
manifest cache (a step is skipped when its manifest has the same signature; force=True rebuilds)."""
from __future__ import annotations

import json
from pathlib import Path

from shared.config import resolve_path


def split_lists(d: dict) -> list[str]:
    return sorted({d["train_list"], d["val_list"], *d.get("eval_lists", [])})


def step_dir(cfg: dict, name: str) -> Path:
    return resolve_path(cfg["paths"]["converted_root"]) / cfg["data"]["name"] / name


def cached(out: Path, sig: dict, force: bool) -> dict | None:
    p = out / "manifest.json"
    if p.exists() and not force:
        man = json.loads(p.read_text(encoding="utf-8"))
        if man.get("signature") == sig:
            return man
    return None


def save(out: Path, man: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")
    return man
