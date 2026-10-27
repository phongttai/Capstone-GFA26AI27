"""Proposed classifier: YOLO26-cls (yolo26{n,s,..}-cls.pt, ImageNet-pretrained; ultralytics 8.4.190) on the same
image-folder split, 224 px input and budget as ConvNeXt-Tiny. Training: training/yolo26_cls.py."""
from __future__ import annotations

from pathlib import Path


def best_weights(run_dir: Path) -> Path:
    return Path(run_dir) / "ultralytics" / "weights" / "best.pt"


def load(run_dir: Path, checkpoint: str | None = None):
    from ultralytics import YOLO
    return YOLO(checkpoint or str(best_weights(run_dir)))


def classes_of(model) -> list[str]:
    return [model.names[i] for i in sorted(model.names)]


def predict_split(model, image_root: str, split: str, imgsz: int) -> tuple[list[int], list[int]]:
    """Every image of <image_root>/<split>/<class>/; label index = position in the model's class list."""
    root, ys, ps = Path(image_root) / split, [], []
    for ci, c in enumerate(classes_of(model)):
        files = sorted(str(p) for p in (root / c).iterdir() if p.is_file())
        for k in range(0, len(files), 64):
            for r in model.predict(files[k:k + 64], imgsz=imgsz, verbose=False):
                ys.append(ci)
                ps.append(int(r.probs.top1))
    return ys, ps


def torch_module(model):
    """nn.Module for parameters / FLOPs / latency (Ultralytics stores half-precision weights)."""
    return model.model.float()
