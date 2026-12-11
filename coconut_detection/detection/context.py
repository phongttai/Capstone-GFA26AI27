from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class RunContext:
    cfg: dict
    run_dir: Path
    log: object
    wandb_run: object = None
    manifest: dict | None = None
    eval_gt: dict | None = None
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

    @property
    def trained_checkpoint(self) -> str:
        """Checkpoint used for prediction: train.checkpoint if given, else last.ckpt when
        train.checkpoint_select is 'last' (fixed number of epochs), else best.ckpt (monitored metric)."""
        if self.given_checkpoint:
            return self.given_checkpoint
        name = "last.ckpt" if (self.cfg.get("train") or {}).get("checkpoint_select") == "last" else "best.ckpt"
        return str(self.ckpt_dir / name)
