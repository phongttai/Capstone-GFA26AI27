"""Model name (config experiment.model) -> its three separate parts: preprocessing step, model (architecture +
checkpoint loading + Predictor), training. Adding a detector = three files + one line here."""
from __future__ import annotations

import importlib

MODELS = {  # name: (preprocessing module, model module, training module)
    "faster_rcnn": ("detection.preprocessing.faster_rcnn", "detection.models.faster_rcnn", "detection.training.faster_rcnn"),
    "deepforest": ("detection.preprocessing.deepforest", "detection.models.deepforest", "detection.training.deepforest"),
    "yolo26": ("detection.preprocessing.yolo26", "detection.models.yolo26", "detection.training.yolo26"),
}


def _part(name: str, k: int):
    if name not in MODELS:
        raise KeyError(f"unknown detection model {name!r}; known: {sorted(MODELS)}")
    return importlib.import_module(MODELS[name][k])


def preprocessing(name: str):
    return _part(name, 0)


def model(name: str):
    return _part(name, 1)


def training(name: str):
    return _part(name, 2)
