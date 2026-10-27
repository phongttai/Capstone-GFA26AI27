"""PyTorch Lightning plumbing shared by the Lightning-trained models (Faster R-CNN, ConvNeXt-Tiny).
Lightning gives: checkpoint best + last (ModelCheckpoint) and exact resume (ckpt_path), early stopping, mixed
precision (precision="16-mixed"), gradient clipping, LR monitoring and the W&B logger. Optimisers and LR schedules
are torch.optim / torch.optim.lr_scheduler.

train config keys: max_epochs, patience (null = no early stopping), precision, clip_grad, accumulate,
  optimizer {name: sgd|adam|adamw|rmsprop, lr, momentum, weight_decay, ...},
  scheduler {name: none|multistep|cosine, warmup_steps, milestones (fractions of training), gamma, min_lr_ratio}
"""
from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint

from shared.tracking import lightning_logger

OPTIMIZERS = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "rmsprop": torch.optim.RMSprop}


def make_optimizer(params, o: dict) -> torch.optim.Optimizer:
    kw = {k: v for k, v in o.items() if k != "name"}
    return OPTIMIZERS[o["name"]](params, **kw)


def make_scheduler(opt: torch.optim.Optimizer, s: dict | None, total_steps: int) -> dict | None:
    """Per-step schedule: optional linear warm-up, then multistep or cosine (Lightning interval='step')."""
    s = s or {}
    name, warm = s.get("name", "none"), int(s.get("warmup_steps", 0))
    lr_sched = torch.optim.lr_scheduler
    if name == "none" and not warm:
        return None
    rest = max(1, total_steps - warm)
    if name == "multistep":
        main = lr_sched.MultiStepLR(opt, [int(f * rest) for f in s.get("milestones", [0.67, 0.89])], s.get("gamma", 0.1))
    elif name == "cosine":
        main = lr_sched.CosineAnnealingLR(opt, rest, eta_min=opt.param_groups[0]["lr"] * s.get("min_lr_ratio", 0.01))
    else:
        main = lr_sched.ConstantLR(opt, factor=1.0, total_iters=1)
    sched = lr_sched.SequentialLR(opt, [lr_sched.LinearLR(opt, 0.001, 1.0, warm), main], [warm]) if warm else main
    return {"scheduler": sched, "interval": "step"}


def make_trainer(t: dict, ckpt_dir: Path, wandb_run, monitor: str, mode: str, max_epochs: int | None = None,
                 patience: int | None = None) -> tuple[pl.Trainer, ModelCheckpoint]:
    ckpt = ModelCheckpoint(dirpath=str(ckpt_dir), filename="best", monitor=monitor, mode=mode, save_last=True)
    logger = lightning_logger(wandb_run)
    callbacks = [ckpt] + ([LearningRateMonitor(logging_interval="step")] if logger else [])
    patience = t.get("patience") if patience is None else patience
    if patience:
        callbacks.append(EarlyStopping(monitor=monitor, mode=mode, patience=patience))
    trainer = pl.Trainer(max_epochs=max_epochs or t["max_epochs"], precision=t.get("precision", "32-true"),
                         gradient_clip_val=t.get("clip_grad"), accumulate_grad_batches=t.get("accumulate", 1),
                         callbacks=callbacks, logger=logger, default_root_dir=str(ckpt_dir.parent),
                         deterministic=t.get("deterministic", False), log_every_n_steps=t.get("log_every", 20))
    return trainer, ckpt


def fit(trainer: pl.Trainer, module: pl.LightningModule, train_dl, val_dl, ckpt: ModelCheckpoint, log) -> dict:
    """Fit, resuming from <ckpt_dir>/last.ckpt when it exists (optimizer, scheduler, epoch, RNG restored)."""
    last = Path(ckpt.dirpath) / "last.ckpt"
    if last.exists():
        log.info(f"resuming from {last}")
    trainer.fit(module, train_dl, val_dl, ckpt_path=str(last) if last.exists() else None)
    return {"best_checkpoint": ckpt.best_model_path, "monitor": ckpt.monitor,
            "best_score": float(ckpt.best_model_score) if ckpt.best_model_score is not None else None,
            "epochs_run": trainer.current_epoch}
