"""Deployment: one counting service used by the CLI, the video/stream runner and the HTTP API.

A finished run is loaded with its saved config, its checkpoint and the post-processing chosen on val (fusion method,
IoU, confidence from metrics.json), so deployed counts are produced exactly like the evaluated ones:
frame -> model input (CLAHE for the clahe variant) -> model -> fusion -> threshold -> count.
"Real-time" is not claimed: measure FPS on the target device against a threshold agreed in advance.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from detection import registry
from detection.context import RunContext
from detection.inference.fusion import count
from detection.inference.predict import predict_frame
from shared.run import get_logger, open_run_dir


class CountingService:
    def __init__(self, run_dir: str | Path, score_thr: float | None = None, tiled: bool = False):
        """tiled=True: far-view frames (like youtube_1) are predicted as whole frame + tiles, as in evaluation."""
        self.run_dir, self.cfg = open_run_dir(run_dir)
        self.tiles = (self.cfg.get("preprocess") or {}).get("tiles") if tiled else None
        pp = json.loads((self.run_dir / "metrics.json").read_text(encoding="utf-8"))["postprocess"]["best"]
        self.score_thr = pp["score_thr"] if score_thr is None else score_thr
        self.method, self.iou = pp["method"], pp["iou"]
        ctx = RunContext(self.cfg, self.run_dir, get_logger())
        self.predictor = registry.model(self.cfg["experiment"]["model"]).load_predictor(ctx)
        self.model_name = self.predictor.name

    def count(self, rgb: np.ndarray) -> dict:
        t0 = time.perf_counter()
        boxes, scores = predict_frame(self.predictor, rgb, self.tiles)
        self.predictor.sync()
        t1 = time.perf_counter()
        n, b, s = count(boxes, scores, rgb.shape[1], rgb.shape[0], self.score_thr, self.method, self.iou)
        return {"count": n, "boxes": np.round(b, 1).tolist(), "scores": np.round(s, 4).tolist(), "model": self.model_name,
                "postprocess": {"method": self.method, "iou": self.iou, "score_thr": self.score_thr},
                "ms": {"inference": round((t1 - t0) * 1e3, 1), "fusion_count": round((time.perf_counter() - t1) * 1e3, 1)}}
