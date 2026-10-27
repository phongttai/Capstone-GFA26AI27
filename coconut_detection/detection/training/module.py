"""LightningModule base for the detectors trained with Lightning (Faster R-CNN). Subclasses give the loss and the predictions;
validation mAP comes from torchmetrics MeanAveragePrecision (pycocotools backend) on the val split, used for
checkpoint selection and early stopping ("val/map50"). Final scoring is evaluation/metrics.py (maxDets 300,
counting), not this in-training proxy (torchmetrics default maxDets 100)."""
from __future__ import annotations

import pytorch_lightning as pl
import torch
from torchmetrics.detection import MeanAveragePrecision

from shared.lightning import make_optimizer, make_scheduler


class DetectionModule(pl.LightningModule):
    def __init__(self, model: torch.nn.Module, t: dict):
        super().__init__()
        self.model, self.t = model, t
        self.val_map = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

    def losses(self, images, targets) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def predict_batch(self, images) -> list[dict]:
        """[{"boxes": xyxy in input pixels, "scores"}]"""
        raise NotImplementedError

    def training_step(self, batch, _):
        images, targets = batch
        parts = self.losses(images, targets)
        loss = sum(parts.values())
        self.log("train/loss", loss, prog_bar=True, batch_size=len(images))
        self.log_dict({f"train/{k}": v for k, v in parts.items()}, batch_size=len(images))
        return loss

    def validation_step(self, batch, _):
        images, targets = batch
        preds = self.predict_batch(images)
        zeros = lambda n: torch.zeros(n, dtype=torch.int64, device=self.device)  # one class
        self.val_map.update([{"boxes": p["boxes"], "scores": p["scores"], "labels": zeros(len(p["boxes"]))} for p in preds],
                            [{"boxes": t["boxes"].to(self.device), "labels": zeros(len(t["boxes"]))} for t in targets])

    def on_validation_epoch_end(self):
        r = self.val_map.compute()
        self.log_dict({"val/map50": r["map_50"], "val/map": r["map"]}, prog_bar=True)
        self.val_map.reset()

    def param_groups(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def configure_optimizers(self):
        opt = make_optimizer(self.param_groups(), self.t["optimizer"])
        sched = make_scheduler(opt, self.t.get("scheduler"), int(self.trainer.estimated_stepping_batches))
        return {"optimizer": opt, "lr_scheduler": sched} if sched else opt
