from __future__ import annotations

import time
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from shared.tracking import lightning_logger

OPTIMIZERS = {
    "sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "rmsprop": torch.optim.RMSprop,
}


def make_optimizer(params, o: dict) -> torch.optim.Optimizer:
    kw = {k: v for k, v in o.items() if k != "name"}
    return OPTIMIZERS[o["name"]](params, **kw)


def make_scheduler(opt: torch.optim.Optimizer, s: dict | None, total_steps: int) -> dict | None:
    s = s or {}
    name, warm = s.get("name", "none"), int(s.get("warmup_steps", 0))
    lr_sched = torch.optim.lr_scheduler
    if name == "none" and not warm:
        return None
    rest = max(1, total_steps - warm)
    if name == "multistep":
        main = lr_sched.MultiStepLR(
            opt, [int(f * rest) for f in s.get("milestones", [0.67, 0.89])], s.get("gamma", 0.1)
        )
    elif name == "cosine":
        main = lr_sched.CosineAnnealingLR(
            opt, rest, eta_min=opt.param_groups[0]["lr"] * s.get("min_lr_ratio", 0.01)
        )
    elif name == "linear":
        main = lr_sched.LinearLR(opt, 1.0, s.get("min_lr_ratio", 0.01), rest)
    else:
        main = lr_sched.ConstantLR(opt, factor=1.0, total_iters=1)
    sched = (
        lr_sched.SequentialLR(opt, [lr_sched.LinearLR(opt, 0.001, 1.0, warm), main], [warm])
        if warm
        else main
    )
    return {"scheduler": sched, "interval": "step"}


class EpochWeights(Callback):
    """Save the network weights (fp16 state_dict) after every training epoch: <dir>/epoch{NN}.pt (epoch 1-based)."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        net = getattr(pl_module, "model", pl_module)
        sd = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
        torch.save(sd, self.out_dir / f"epoch{trainer.current_epoch + 1:02d}.pt")


class SessionTimer(Callback):
    """Stop at the end of an epoch when the next epoch would not fit in `hours` of this process (one Kaggle
    session). Unlike Trainer(max_time) its clock is not stored in the checkpoint, so a resumed run gets a new
    budget. The run is then left unfinished and continued with --auto_resume."""

    def __init__(self, hours: float):
        self.limit, self.t0, self.ep_t0, self.longest = hours * 3600, time.monotonic(), None, 0.0
        self.stopped_early = False

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self.ep_t0 = time.monotonic()

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        now = time.monotonic()
        self.longest = max(self.longest, now - (self.ep_t0 or now))
        if trainer.current_epoch + 1 < trainer.max_epochs and now - self.t0 + 1.15 * self.longest > self.limit:
            trainer.should_stop, self.stopped_early = True, True


def epoch_callbacks(t: dict, ckpt_dir: Path) -> list:
    """last.ckpt written every epoch (independent of the monitored best) + optional per-epoch weights."""
    cbs = [
        ModelCheckpoint(
            dirpath=str(ckpt_dir), filename="last", monitor=None, save_top_k=1, enable_version_counter=False
        )
    ]
    if t.get("save_epoch_weights"):
        cbs.append(EpochWeights(Path(ckpt_dir) / "epoch_weights"))
    if t.get("session_hours"):
        cbs.append(SessionTimer(float(t["session_hours"])))
    return cbs


def loggers(wandb_run, ckpt_dir: Path) -> list:
    """W&B (when on) + a CSV of the per-epoch logged metrics in <run>/lightning_csv/version_N/metrics.csv."""
    lg = lightning_logger(wandb_run)
    return ([lg] if lg else []) + [CSVLogger(str(Path(ckpt_dir).parent), name="lightning_csv")]


def make_trainer(
    t: dict,
    ckpt_dir: Path,
    wandb_run,
    monitor: str,
    mode: str,
    max_epochs: int | None = None,
    patience: int | None = None,
) -> tuple[pl.Trainer, ModelCheckpoint]:
    ckpt = ModelCheckpoint(dirpath=str(ckpt_dir), filename="best", monitor=monitor, mode=mode)
    logger = loggers(wandb_run, ckpt_dir)
    callbacks = [ckpt, *epoch_callbacks(t, ckpt_dir), LearningRateMonitor(logging_interval="epoch")]
    patience = t.get("patience") if patience is None else patience
    if patience:
        callbacks.append(EarlyStopping(monitor=monitor, mode=mode, patience=patience))
    trainer = pl.Trainer(
        max_epochs=max_epochs or t["max_epochs"],
        max_time=t.get("max_time"),
        accelerator="auto",
        devices=t.get("devices", 1),
        precision=t.get("precision", "32-true"),
        gradient_clip_val=t.get("clip_grad"),
        accumulate_grad_batches=t.get("accumulate", 1),
        callbacks=callbacks,
        logger=logger,
        default_root_dir=str(ckpt_dir.parent),
        deterministic=t.get("deterministic", False),
        log_every_n_steps=t.get("log_every", 20),
        limit_train_batches=t.get("limit_train_batches"),
        limit_val_batches=t.get("limit_val_batches"),
    )
    return trainer, ckpt


def fit(
    trainer: pl.Trainer, module: pl.LightningModule, train_dl, val_dl, ckpt: ModelCheckpoint, log
) -> dict:
    last = Path(ckpt.dirpath) / "last.ckpt"
    if last.exists():
        log.info(f"resuming from {last}")
    trainer.fit(module, train_dl, val_dl, ckpt_path=str(last) if last.exists() else None)
    return {
        "best_checkpoint": ckpt.best_model_path,
        "monitor": ckpt.monitor,
        "best_score": float(ckpt.best_model_score) if ckpt.best_model_score is not None else None,
        "epochs_run": trainer.current_epoch,
        "max_epochs": trainer.max_epochs,
    }
