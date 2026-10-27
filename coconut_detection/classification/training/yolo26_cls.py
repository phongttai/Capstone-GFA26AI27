"""Training of YOLO26-cls with the Ultralytics trainer on the resized image-folder root (same split, 224 px,
same budget as ConvNeXt-Tiny). Shared with detection: shared/ultralytics_tools.py."""
from __future__ import annotations

from pathlib import Path

from shared.ultralytics_tools import enable_wandb, train_args, train_once


def needs_training(cfg: dict) -> bool:
    return not cfg["train"].get("checkpoint")


def train(cfg: dict, man: dict, run_dir: Path, log, wandb_run) -> dict:
    enable_wandb(wandb_run is not None)
    best = train_once(cfg["model"]["weights"], man["image_root"], train_args(cfg["train"]), run_dir, "ultralytics",
                      cfg["experiment"]["seed"], log=log)
    return {"checkpoint": str(best)}
