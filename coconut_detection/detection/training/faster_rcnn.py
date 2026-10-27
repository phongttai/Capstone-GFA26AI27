"""Training of D1 Faster R-CNN with the recipe of Fu et al. 2026 (SGD lr 0.005, batch 4, up to 1500 epochs,
COCO transfer learning); unstated details (momentum, weight decay, augmentation) follow the torchvision reference
recipe and are listed as such in the config. Lightning: checkpoint/resume, early stopping, AMP, W&B."""
from __future__ import annotations

from torch.utils.data import DataLoader

from detection.context import RunContext
from detection.models.faster_rcnn import build
from detection.training.datasets import CocoBoxes, collate
from detection.training.module import DetectionModule
from shared.lightning import fit, make_trainer


class LitFasterRCNN(DetectionModule):
    def losses(self, images, targets):
        imgs = [i.float().div(255) for i in images]
        return self.model(imgs, [{"boxes": t["boxes"].float(), "labels": t["labels"]} for t in targets])

    def predict_batch(self, images):
        return self.model([i.float().div(255) for i in images])


def needs_training(cfg: dict) -> bool:
    return not cfg["train"].get("checkpoint")


def loaders(ctx: RunContext, t: dict):
    root = ctx.manifest["image_root"]
    tr = CocoBoxes(root, ctx.out(ctx.train_list, "coco"), t.get("augment"))
    va = CocoBoxes(root, ctx.out(ctx.val_list, "coco"))
    w = t.get("workers", 2)
    return (DataLoader(tr, t["batch_size"], shuffle=True, num_workers=w, collate_fn=collate, drop_last=True,
                       persistent_workers=w > 0),
            DataLoader(va, t.get("val_batch_size", 2), num_workers=w, collate_fn=collate))


def train(ctx: RunContext) -> dict:
    t = ctx.cfg["train"]
    module = LitFasterRCNN(build(ctx.cfg["model"], ctx.cfg["model"].get("pretrained", True)), t)
    trainer, ckpt = make_trainer(t, ctx.ckpt_dir, ctx.wandb_run, "val/map50", "max")
    return fit(trainer, module, *loaders(ctx, t), ckpt, ctx.log)
