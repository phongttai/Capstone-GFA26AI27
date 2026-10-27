"""Weights & Biases for every model (shared/configs/wandb.yaml). One W&B run per run folder; its id is kept in
run_state.json so a resumed training continues the same W&B run.

  - Lightning models: lightning_logger(run) -> WandbLogger bound to this run.
  - Ultralytics (YOLO26, YOLO26-cls): its own wandb callback logs into the active wandb.run.
  - DeepForest: Lightning as well.
The API key is never stored in the repo (`wandb login`, WANDB_API_KEY, Kaggle Secrets, AWS Secrets Manager).
If wandb is missing or init fails, training continues without tracking (returns None).
"""
from __future__ import annotations

import logging
from pathlib import Path

from shared.run import read_state, update_state

log = logging.getLogger("coconut")


def start(cfg: dict, run_dir: Path, job_type: str = "train", group: str | None = None, name: str | None = None,
          extra_config: dict | None = None):
    t = cfg.get("tracking", {}).get("wandb", {})
    if not t.get("enabled") or t.get("mode") == "disabled":
        return None
    try:
        import wandb
        exp = cfg["experiment"]
        run = wandb.init(project=t.get("project", "coconut-uav"), entity=t.get("entity") or None,
                         mode=t.get("mode", "online"), dir=str(run_dir), id=read_state(run_dir).get("wandb_id"),
                         resume="allow", name=name or run_dir.name, group=group or exp["name"], job_type=job_type,
                         tags=list(t.get("tags", [])) + [exp.get("model", ""), exp.get("task", "")],
                         config={**cfg, **(extra_config or {})}, reinit="finish_previous")
    except Exception as e:  # noqa: BLE001 - tracking must never stop training
        log.warning(f"W&B disabled for this run ({e})")
        return None
    update_state(run_dir, wandb_id=run.id, wandb_url=getattr(run, "url", None))
    return run


def lightning_logger(run):
    if run is None:
        return False  # Lightning: no logger
    from pytorch_lightning.loggers import WandbLogger
    return WandbLogger(experiment=run)


def summary(run, metrics: dict, prefix: str = "") -> None:
    if run is None:
        return
    for k, v in metrics.items():
        if isinstance(v, dict):
            summary(run, v, f"{prefix}{k}/")
        elif isinstance(v, (int, float, str, bool)) or v is None:
            run.summary[f"{prefix}{k}"] = v


def finish(run, failed: bool = False) -> None:
    if run is not None:
        run.finish(exit_code=1 if failed else 0)
