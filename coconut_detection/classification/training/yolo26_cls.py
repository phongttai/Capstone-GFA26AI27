from __future__ import annotations

from pathlib import Path

from shared.ultralytics_tools import enable_wandb, extra_callbacks, train_staged


def needs_training(cfg: dict) -> bool:
    return not cfg["train"].get("checkpoint")


def train(cfg: dict, man: dict, run_dir: Path, log, wandb_run) -> dict:
    enable_wandb(wandb_run is not None)
    best = train_staged(
        cfg["model"]["weights"],
        man["image_root"],
        cfg["train"],
        run_dir,
        cfg["experiment"]["seed"],
        extra_callbacks(cfg["train"]),
        log,
    )
    return {"checkpoint": str(best)}
