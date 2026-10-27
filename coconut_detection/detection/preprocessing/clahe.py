"""CLAHE (OpenCV) on the L channel of CIE-Lab, so colours are kept; lifts local contrast of shaded crowns.
Applied offline to the YOLO26 data (variants.py) and to every frame at inference for those models."""
from __future__ import annotations

import cv2
import numpy as np


def clahe_rgb(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def clahe_file(src: str, dst: str, clip_limit: float = 2.0, tile_grid: int = 8) -> None:
    bgr = cv2.imread(src, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read {src}")
    out = clahe_rgb(bgr[:, :, ::-1], clip_limit, tile_grid)[:, :, ::-1]
    if not cv2.imwrite(dst, out, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"cannot write {dst}")
