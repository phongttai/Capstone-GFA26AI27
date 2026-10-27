"""Select which files of a run (or of the whole outputs/runs folder) are uploaded.

Default: configs, logs, metrics, predictions and plots; checkpoints (*.pt, *.ckpt) only when include_checkpoints is
true (they are large). Raw data is never part of a run upload.
"""
from __future__ import annotations

import fnmatch
import os
import shutil
from pathlib import Path

LIGHT = ["*.yaml", "*.json", "*.csv", "*.log", "*.txt", "*.png", "*.jpg", "*.md"]
CHECKPOINTS = ["*.pt", "*.ckpt", "*.onnx"]


def select_files(folder: Path, include_checkpoints: bool, extra_patterns: list[str] | None = None) -> list[Path]:
    pats = LIGHT + (CHECKPOINTS if include_checkpoints else []) + list(extra_patterns or [])
    return sorted(p for p in folder.rglob("*") if p.is_file() and any(fnmatch.fnmatch(p.name, q) for q in pats))


def stage(files: list[Path], base: Path, dest: Path) -> Path:
    """Mirror `files` (relative to base) into dest, using hardlinks when possible (no extra disk), else copies.
    dest is recreated, so it must be a staging folder owned by this code."""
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


DATASETS = {"uav": ("coconut-uav-v4", "uav_root"), "leaf": ("coconut-leaf-v2-1", "leaf_root")}


def dataset_files(root: Path, what: str) -> list[Path]:
    """Files of a dataset upload, exactly as on disk: UAV = images/, labels/ and the root files (lists, manifest,
    split report); leaf = every file of the image-folder split."""
    if what == "uav":
        return sorted(p for p in root.rglob("*") if p.is_file()
                      and (p.parent == root or p.relative_to(root).parts[0] in ("images", "labels")))
    return sorted(p for p in root.rglob("*") if p.is_file())
