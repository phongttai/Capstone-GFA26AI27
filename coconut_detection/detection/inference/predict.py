"""Inference -> raw predictions in one format for every detector (nothing merged, fusion comes later):

predictions.json = {"model", "list_file", "score_floor", "tiles", "images": [
    {"file_name": path in the raw split, "width", "height", "boxes": [[x1, y1, x2, y2], ...] in raw pixels,
     "scores": [...], "seconds": wall time of the frame, "tiled": bool}]}

Frames of the groups tiled in training (preprocess.tiles.groups, youtube_1) are predicted as the whole frame plus
the tiles (tile windows from SAHI get_slice_bboxes, same size / overlap as training), boxes shifted back to frame
pixels and concatenated; the duplicates in the overlaps are merged by the fusion step chosen on val
(inference/fusion.py), so every crown is counted once. Other frames (thai_lan) are predicted whole.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from detection.data.labels import LabelledImage
from detection.inference.predictor import Predictor


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as f:
        return np.asarray(f.convert("RGB"))


def tile_windows(h: int, w: int, t: dict) -> list[list[int]]:
    from sahi.slicing import get_slice_bboxes
    return get_slice_bboxes(image_height=h, image_width=w, slice_height=t["size"], slice_width=t["size"],
                            overlap_height_ratio=t["overlap"], overlap_width_ratio=t["overlap"],
                            auto_slice_resolution=False)


def predict_frame(p: Predictor, rgb: np.ndarray, tiles: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Whole frame, plus the tiles when `tiles` is given; raw boxes in frame pixels."""
    bs, ss = [], []
    b, s = p(rgb)
    bs.append(np.asarray(b, np.float64).reshape(-1, 4)); ss.append(np.asarray(s, np.float64))
    if tiles:
        for x0, y0, x1, y1 in tile_windows(*rgb.shape[:2], tiles):
            b, s = p(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
            bs.append(np.asarray(b, np.float64).reshape(-1, 4) + [x0, y0, x0, y0]); ss.append(np.asarray(s, np.float64))
    return np.concatenate(bs), np.concatenate(ss)


def tiles_for(group: str, tiles: dict | None) -> dict | None:
    return tiles if tiles and group in set(tiles.get("groups", [])) else None


def predict_split(p: Predictor, images: list[LabelledImage], root: Path, score_floor: float = 0.001,
                  tiles: dict | None = None, log: Callable[[str], None] | None = None) -> dict:
    out = {"model": p.name, "score_floor": score_floor, "clahe": p.clahe, "tiles": tiles, "images": []}
    for k, im in enumerate(images):
        rgb = read_rgb(Path(root) / im.rel_path)
        t = tiles_for(im.group, tiles)
        t0 = time.perf_counter()
        boxes, scores = predict_frame(p, rgb, t)
        p.sync()
        keep = scores >= score_floor
        out["images"].append({"file_name": im.rel_path, "width": im.width, "height": im.height, "tiled": t is not None,
                              "boxes": np.round(boxes[keep], 2).tolist(), "scores": np.round(scores[keep], 5).tolist(),
                              "seconds": round(time.perf_counter() - t0, 4)})
        if log and (k + 1) % 50 == 0:
            log(f"predicted {k + 1}/{len(images)}")
    return out


def save_predictions(pred: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pred), encoding="utf-8")
    return path


def load_predictions(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
