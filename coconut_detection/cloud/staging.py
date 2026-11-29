from __future__ import annotations

import fnmatch
import os
import shutil
from pathlib import Path

LIGHT = ["*.yaml", "*.json", "*.csv", "*.log", "*.txt", "*.png", "*.jpg", "*.md"]
CHECKPOINTS = ["*.pt", "*.ckpt", "*.onnx"]


def select_files(
    folder: Path, include_checkpoints: bool, extra_patterns: list[str] | None = None
) -> list[Path]:
    pats = LIGHT + (CHECKPOINTS if include_checkpoints else []) + list(extra_patterns or [])
    return sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and any(fnmatch.fnmatch(p.name, q) for q in pats)
    )


def stage(files: list[Path], base: Path, dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    for f in files:
        out = dest / f.relative_to(base)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(f, out)
        except OSError:
            shutil.copy2(f, out)
    return dest


DATASETS = {"uav": ("coconut-uav-v4", "uav_root"), "leaf": ("coconut-leaf-v2-2", "leaf_root")}


def dataset_files(root: Path, what: str) -> list[Path]:
    if what == "uav":
        return sorted(
            p
            for p in root.rglob("*")
            if p.is_file()
            and (p.parent == root or p.relative_to(root).parts[0] in ("images", "labels"))
        )
    return sorted(p for p in root.rglob("*") if p.is_file())
