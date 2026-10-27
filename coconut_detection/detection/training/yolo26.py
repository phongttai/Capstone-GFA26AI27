"""Training of YOLO26 with the Ultralytics trainer on the CLAHE version. Augmentation happens here, on the fly,
through Ultralytics' own train arguments (config train:): mosaic, close_mosaic, mixup, hsv_h/s/v, fliplr, flipud,
degrees, translate, scale, multi_scale; nothing is written to disk."""
from __future__ import annotations

from detection.context import RunContext
from shared.ultralytics_tools import enable_wandb, train_args, train_once


def needs_training(cfg: dict) -> bool:
    return not cfg["train"].get("checkpoint")


def train(ctx: RunContext) -> dict:
    enable_wandb(ctx.wandb_run is not None)
    best = train_once(ctx.cfg["model"]["weights"], ctx.manifest["dataset_yaml"], train_args(ctx.cfg["train"]),
                      ctx.run_dir, "ultralytics", ctx.cfg["experiment"]["seed"], log=ctx.log)
    return {"checkpoint": str(best), "select_metric": "ultralytics fitness (best.pt)"}
