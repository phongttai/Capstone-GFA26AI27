from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from detection import registry
from detection.context import RunContext
from detection.inference.fusion import fuse_predictions
from detection.inference.predict import predict_frame, tile_specs, tiles_for
from shared.run import get_logger, open_run_dir


PROFILE_GROUP = {"near": "thai_lan", "far": "Images_1"}


class CountingService:
    def __init__(
        self,
        run_dir: str | Path,
        score_thr: float | None = None,
        tiled: bool = False,
        profile: str | None = None,
        metrics: str | Path | None = None,
        device: str | None = None,
        checkpoint: str | Path | None = None,
        postprocess: dict | None = None,
        inference: dict | None = None,
        group: str | None = None,
    ):
        self.run_dir, self.cfg = open_run_dir(run_dir)
        all_tiles = (self.cfg.get("preprocess") or {}).get("tiles")
        self.profile = profile
        self.profile_spec = (
            tiles_for(group or PROFILE_GROUP[profile], all_tiles) if profile else None
        )
        self.tiles = all_tiles if tiled else None
        self.metrics_file = (
            None if postprocess else Path(metrics) if metrics else self.run_dir / "metrics.json"
        )
        pp = (
            postprocess
            or json.loads(self.metrics_file.read_text(encoding="utf-8"))["postprocess"]["best"]
        )
        self.score_thr = pp["score_thr"] if score_thr is None else score_thr
        self.method, self.iou = pp["method"], pp["iou"]
        self.edge_margin, self.frame_rule = pp.get("edge_margin", 0.0), pp.get("frame_rule", False)
        if inference:
            self.cfg.setdefault("inference", {}).update(inference)
        if checkpoint:
            self.cfg.setdefault("train", {})["checkpoint"] = str(checkpoint)
        self.checkpoint = (self.cfg.get("train") or {}).get("checkpoint")
        ctx = RunContext(self.cfg, self.run_dir, get_logger())
        if device:
            ctx.device = device
        self.predictor = registry.model(self.cfg["experiment"]["model"]).load_predictor(ctx)
        self.model_name = self.predictor.name

    def count(self, rgb: np.ndarray, group: str | None = None) -> dict:
        if self.profile:
            spec = self.profile_spec
        else:
            specs = tile_specs(self.tiles)
            spec = tiles_for(group, specs) if group else (specs[0] if len(specs) == 1 else None)
        t0 = time.perf_counter()
        boxes, scores, src, windows = predict_frame(self.predictor, rgb, spec, with_src=True)
        self.predictor.sync()
        t1 = time.perf_counter()
        h, w = rgb.shape[:2]
        im = dict(boxes=boxes, scores=scores, src=src, windows=windows, width=w, height=h)
        im = fuse_predictions(
            {"images": [im]}, self.method, self.iou, self.edge_margin, self.frame_rule
        )["images"][0]
        b, s = (
            np.asarray(im["boxes"], np.float64).reshape(-1, 4),
            np.asarray(im["scores"], np.float64),
        )
        keep = s >= self.score_thr
        n, b, s = int(keep.sum()), b[keep], s[keep]
        return {
            "count": n,
            "boxes": np.round(b, 1).tolist(),
            "scores": np.round(s, 4).tolist(),
            "model": self.model_name,
            "postprocess": {"method": self.method, "iou": self.iou, "score_thr": self.score_thr},
            "profile": self.profile,
            "tiles": spec,
            "ms": {
                "inference": round((t1 - t0) * 1e3, 1),
                "fusion_count": round((time.perf_counter() - t1) * 1e3, 1),
            },
        }
