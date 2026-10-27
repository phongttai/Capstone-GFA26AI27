"""What the preprocessing, model, training and evaluation layers share about one run (models/ never imports
training/, training/ never imports pipeline.py)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class RunContext:
    cfg: dict
    run_dir: Path
    log: object
    wandb_run: object = None          # shared/tracking.start() result or None
    manifest: dict | None = None      # this model's preprocessing output
    eval_gt: dict | None = None       # shared scoring ground truth
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    def __post_init__(self):
        self.run_dir = Path(self.run_dir)

    def out(self, list_file: str, key: str):
        return self.manifest["outputs"][list_file][key]

    @property
    def train_list(self) -> str:
        return self.cfg["data"]["train_list"]

    @property
    def val_list(self) -> str:
        return self.cfg["data"]["val_list"]

    @property
    def given_checkpoint(self) -> str | None:
        return (self.cfg.get("train") or {}).get("checkpoint")

    @property
    def ckpt_dir(self) -> Path:
        return self.run_dir / "checkpoints"
