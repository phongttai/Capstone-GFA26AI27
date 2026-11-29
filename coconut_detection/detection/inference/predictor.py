from __future__ import annotations

from typing import Any

import numpy as np
import torch

from detection.preprocessing.clahe import clahe_rgb


class Predictor:
    name = "predictor"
    clahe: dict | None = None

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
    if cfg["data"].get("variant", "raw") == "clahe":
        p.clahe = (cfg.get("preprocess") or {}).get("clahe") or {}
    return p


def lightning_state_dict(path: str, prefix: str = "model.") -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    return {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
