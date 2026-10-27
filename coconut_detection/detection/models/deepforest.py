"""D2 baseline: DeepForest (RetinaNet tree-crown model, weecology, MIT; checked against deepforest 2.1.0).
zero_shot = released `weecology/deepforest-tree` checkpoint (NEON, ~10 cm GSD); finetune = trained on our labels
(training/deepforest.py). Inference uses DeepForest's own API: predict_image on the whole frame, or predict_tile
(its own patching + merging) when model.patch_size is set. Internal NMS loose; NMS / fusion chosen on val."""
from __future__ import annotations

import numpy as np

from detection.context import RunContext
from detection.inference.predictor import Predictor, with_variant


def config_args(m: dict, log_root: str) -> dict:
    return {"architecture": "retinanet", "score_thresh": 0.0, "nms_thresh": m.get("internal_nms_iou", 0.7),
            "model": {"name": m.get("checkpoint", "weecology/deepforest-tree"), "revision": m.get("revision", "main")},
            "log_root": log_root}


def build(m: dict, args: dict):
    from deepforest import main
    model = main.deepforest(config_args=args)
    model.load_model(model_name=m.get("checkpoint", "weecology/deepforest-tree"), revision=m.get("revision", "main"))
    return model


class DeepForestPredictor(Predictor):
    def __init__(self, model, name: str, patch_size: int | None, patch_overlap: float, iou: float):
        self.model, self.name = model, name
        self.patch_size, self.patch_overlap, self.iou = patch_size, patch_overlap, iou

    def preprocess(self, frame):
        return self.enhance(frame).astype("float32")

    def forward(self, x):
        if self.patch_size:
            return self.model.predict_tile(image=x, patch_size=self.patch_size, patch_overlap=self.patch_overlap,
                                           iou_threshold=self.iou)
        return self.model.predict_image(image=x)

    def postprocess(self, df, x):
        if df is None or len(df) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        return df[["xmin", "ymin", "xmax", "ymax"]].to_numpy(np.float64), df["score"].to_numpy(np.float64)


def load_predictor(ctx: RunContext) -> Predictor:
    from deepforest import main
    m = ctx.cfg["model"]
    if m["mode"] == "zero_shot" and not ctx.given_checkpoint:
        model = build(m, config_args(m, str(ctx.run_dir / "lightning")))
    else:
        path = ctx.given_checkpoint or str(ctx.ckpt_dir / "best.ckpt")
        model = main.deepforest.load_from_checkpoint(path)
        ctx.log.info(f"deepforest: using {path}")
    iou = m.get("internal_nms_iou", 0.7)
    model.config.score_thresh, model.config.nms_thresh = 0.0, iou
    model.model.score_thresh, model.model.nms_thresh = 0.0, iou
    p = DeepForestPredictor(model, f"deepforest_{m['mode']}", m.get("patch_size"), m.get("patch_overlap", 0.25), iou)
    return with_variant(p, ctx.cfg)
