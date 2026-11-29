from __future__ import annotations

from detection.context import RunContext
from shared.ultralytics_tools import enable_wandb, train_staged


def needs_training(cfg: dict) -> bool:
    return not cfg["train"].get("checkpoint")


def train(ctx: RunContext) -> dict:
    enable_wandb(ctx.wandb_run is not None)
    best = train_staged(
        ctx.cfg["model"]["weights"],
        ctx.manifest["dataset_yaml"],
        ctx.cfg["train"],
        ctx.run_dir,
        ctx.cfg["experiment"]["seed"],
        log=ctx.log,
    )
    if ctx.cfg["train"].get("checkpoint_select") == "last":
        return {
            "checkpoint": str(best),
            "select_metric": "last.pt of the last stage (fixed epochs)",
        }
    return {
        "checkpoint": str(best),
        "select_metric": "ultralytics fitness (best.pt of the last stage)",
    }
