"""Predictor interface shared by every detector.

A Predictor takes one raw RGB uint8 frame (H x W x 3) and returns boxes (N, 4) x1 y1 x2 y2 in that frame's pixels
and scores (N,). It runs in three timed stages (evaluation/speed.py):
    x = preprocess(frame)   # model-side input: CLAHE for the clahe variant, tensors, ...
    raw = forward(x)
    boxes, scores = postprocess(raw, x)
Merging overlapping boxes and the confidence threshold come afterwards (inference/fusion.py), chosen on val.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from detection.preprocessing.clahe import clahe_rgb


class Predictor:
    name = "predictor"
    clahe: dict | None = None          # set from cfg.preprocess.clahe when data.variant == clahe

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        return clahe_rgb(frame, **self.clahe) if self.clahe is not None else frame

    def preprocess(self, frame: np.ndarray) -> Any:
        return self.enhance(frame)

    def forward(self, x: Any) -> Any:
        raise NotImplementedError

    def postprocess(self, raw: Any, x: Any) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.preprocess(frame)
        return self.postprocess(self.forward(x), x)

    @staticmethod
    def sync() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def with_variant(p: Predictor, cfg: dict) -> Predictor:
    """Apply the training-time image version at inference (same CLAHE as the training images)."""
    if cfg["data"].get("variant", "raw") == "clahe":
        p.clahe = (cfg.get("preprocess") or {}).get("clahe") or {}
    return p


def lightning_state_dict(path: str, prefix: str = "model.") -> dict:
    """Weights of the wrapped nn.Module from a Lightning checkpoint (keys '<prefix>...')."""
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
