"""Proposed detector: YOLO26 (Ultralytics 8.4.190, AGPL-3.0), weights `model.weights` (yolo26{n,s,m,l,x}.pt).
NMS-free end-to-end head. Training: training/yolo26.py; tuning: shared/ultralytics_tools.py (Optuna)."""
from __future__ import annotations

from pathlib import Path

from detection.context import RunContext
from detection.inference.predictor import Predictor, with_variant


def load_yolo(weights: str):
    from ultralytics import YOLO
    return YOLO(weights)


def best_weights(run_dir: Path) -> Path:
    return Path(run_dir) / "ultralytics" / "weights" / "best.pt"


class YoloPredictor(Predictor):
    name = "yolo26"

    def __init__(self, model, imgsz: int, conf: float, max_det: int, device):
        self.model, self.imgsz, self.conf, self.max_det, self.device = model, imgsz, conf, max_det, device

    def preprocess(self, frame):
        return self.enhance(frame)[:, :, ::-1]  # Ultralytics treats numpy input as BGR

    def forward(self, x):
        return self.model.predict(x, imgsz=self.imgsz, conf=self.conf, max_det=self.max_det, device=self.device,
                                  verbose=False)[0]

    def postprocess(self, r, x):
        return r.boxes.xyxy.float().cpu().numpy(), r.boxes.conf.float().cpu().numpy()


def load_predictor(ctx: RunContext) -> Predictor:
    ckpt = ctx.given_checkpoint or str(best_weights(ctx.run_dir))
    ctx.log.info(f"{ctx.cfg['model']['weights']}: using {ckpt}")
    p = YoloPredictor(load_yolo(ckpt), ctx.cfg["train"]["imgsz"], ctx.cfg["inference"]["score_floor"],
                      ctx.cfg["model"].get("max_det", 300), 0 if ctx.device == "cuda" else "cpu")
    return with_variant(p, ctx.cfg)
