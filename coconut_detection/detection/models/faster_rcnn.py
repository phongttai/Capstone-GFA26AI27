"""D1 baseline: Faster R-CNN R50-FPN (torchvision COCO_V1), as re-trained in Fu et al. 2026 (Front. Plant Sci. 17,
doi:10.3389/fpls.2026.1958828). Only the box predictor is replaced (background + coconut); default anchors.
Internal NMS is loose (model.internal_nms_iou); the NMS / fusion IoU is chosen on val after inference."""
from __future__ import annotations

import numpy as np
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from detection.context import RunContext
from detection.inference.predictor import Predictor, lightning_state_dict, with_variant


def build(m: dict, pretrained: bool = True) -> torch.nn.Module:
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None, weights_backbone=None,
        trainable_backbone_layers=m.get("trainable_backbone_layers", 3), min_size=m["min_size"],
        max_size=m["max_size"], box_detections_per_img=m.get("max_det", 300), box_score_thresh=0.0,
        box_nms_thresh=m.get("internal_nms_iou", 0.7))
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


class FasterRCNNPredictor(Predictor):
    name = "faster_rcnn"

    def __init__(self, model: torch.nn.Module, device: str):
        self.model, self.device = model.eval().to(device), device

    def preprocess(self, frame):
        x = self.enhance(frame)
        return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().div(255).to(self.device)

    @torch.no_grad()
    def forward(self, x):
        return self.model([x])[0]

    def postprocess(self, raw, x):
        return raw["boxes"].float().cpu().numpy(), raw["scores"].float().cpu().numpy()


def load_predictor(ctx: RunContext) -> Predictor:
    model = build(ctx.cfg["model"], pretrained=False)
    ckpt = ctx.given_checkpoint or str(ctx.ckpt_dir / "best.ckpt")
    model.load_state_dict(lightning_state_dict(ckpt))
    ctx.log.info(f"faster_rcnn: using {ckpt}")
    return with_variant(FasterRCNNPredictor(model, ctx.device), ctx.cfg)
