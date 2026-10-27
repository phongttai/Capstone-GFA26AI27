"""Training of D2 DeepForest (fine-tune mode; zero-shot is not trained), DeepForest's own way: its Lightning
module and trainer, starting from the released checkpoint, optimiser SGD as in deepforest, Fu et al. 2026
lr 0.001 / batch 8. Wired to the run folder: best + last checkpoint (resume), early stopping, mixed precision,
W&B through Lightning's WandbLogger."""
from __future__ import annotations

from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from detection.context import RunContext
from detection.models.deepforest import build, config_args
from shared.tracking import lightning_logger


def needs_training(cfg: dict) -> bool:
    return cfg["model"]["mode"] == "finetune" and not cfg["train"].get("checkpoint")


def train(ctx: RunContext) -> dict:
    m, t = ctx.cfg["model"], ctx.cfg["train"]
    root = ctx.manifest["image_root"]
    args = config_args(m, str(ctx.run_dir / "lightning"))
    args.update({"batch_size": t["batch_size"], "workers": t.get("workers", 0),
                 "train": {"csv_file": ctx.out(ctx.train_list, "csv"), "root_dir": root, "lr": t["lr"],
                           "epochs": t["max_epochs"], "augmentations": t.get("augmentations")},
                 "validation": {"csv_file": ctx.out(ctx.val_list, "csv"), "root_dir": root,
                                "iou_threshold": t.get("val_iou", 0.4),
                                "val_accuracy_interval": t.get("val_accuracy_interval", 5)}})
    model = build(m, args)
    monitor = t.get("monitor", "val_loss")
    ckpt = ModelCheckpoint(dirpath=str(ctx.ckpt_dir), filename="best", monitor=monitor, mode="min", save_last=True)
    callbacks = [ckpt] + ([EarlyStopping(monitor=monitor, mode="min", patience=t["patience"])] if t.get("patience") else [])
    model.create_trainer(logger=lightning_logger(ctx.wandb_run), callbacks=callbacks, max_epochs=t["max_epochs"],
                         precision=t.get("precision", "32-true"), default_root_dir=str(ctx.run_dir / "lightning"))
    last = ctx.ckpt_dir / "last.ckpt"
    if last.exists():
        ctx.log.info(f"deepforest: resuming from {last}")
    model.trainer.fit(model, ckpt_path=str(last) if last.exists() else None)
    return {"best_checkpoint": ckpt.best_model_path, "monitor": monitor,
            "best_score": float(ckpt.best_model_score) if ckpt.best_model_score is not None else None}
