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

    cut = t.get("cut", t["size"])
    return get_slice_bboxes(
        image_height=h,
        image_width=w,
        slice_height=cut,
        slice_width=cut,
        overlap_height_ratio=t["overlap"],
        overlap_width_ratio=t["overlap"],
        auto_slice_resolution=False,
    )


def predict_frame(p: Predictor, rgb: np.ndarray, tiles: dict | None = None, with_src: bool = False):
    if not tiles:
        b, s = p(rgb)
        b, s = np.asarray(b, np.float64).reshape(-1, 4), np.asarray(s, np.float64)
        return (b, s, np.full(len(s), -1), []) if with_src else (b, s)
    rgb, clahe = p.enhance(rgb), p.clahe
    p.clahe = None
    windows = tile_windows(*rgb.shape[:2], tiles)
    try:
        bs, ss, src = [], [], []
        b, s = p(rgb)
        bs.append(np.asarray(b, np.float64).reshape(-1, 4))
        ss.append(np.asarray(s, np.float64))
        src.append(np.full(len(ss[-1]), -1))
        for k, (x0, y0, x1, y1) in enumerate(windows):
            b, s = p(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
            bs.append(np.asarray(b, np.float64).reshape(-1, 4) + [x0, y0, x0, y0])
            ss.append(np.asarray(s, np.float64))
            src.append(np.full(len(ss[-1]), k))
    finally:
        p.clahe = clahe
    b, s = np.concatenate(bs), np.concatenate(ss)
    return (b, s, np.concatenate(src), [list(map(int, w)) for w in windows]) if with_src else (b, s)


def tile_specs(tiles: dict | list | None) -> list[dict]:
    return [] if not tiles else [tiles] if isinstance(tiles, dict) else list(tiles)


def tiles_for(group: str, tiles: dict | list | None) -> dict | None:
    return next((t for t in tile_specs(tiles) if group in set(t.get("groups", []))), None)


def predict_split(
    p: Predictor,
    images: list[LabelledImage],
    root: Path,
    score_floor: float = 0.001,
    tiles: dict | list | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    out = {
        "model": p.name,
        "score_floor": score_floor,
        "clahe": p.clahe,
        "tiles": tiles,
        "images": [],
    }
    for k, im in enumerate(images):
        rgb = read_rgb(Path(root) / im.rel_path)
        t = tiles_for(im.group, tiles)
        t0 = time.perf_counter()
        boxes, scores, src, windows = predict_frame(p, rgb, t, with_src=True)
        p.sync()
        keep = scores >= score_floor
        out["images"].append(
            {
                "file_name": im.rel_path,
                "width": im.width,
                "height": im.height,
                "tiled": t is not None,
                "boxes": np.round(boxes[keep], 2).tolist(),
                "scores": np.round(scores[keep], 5).tolist(),
                "src": src[keep].tolist(),
                "windows": windows,
                "seconds": round(time.perf_counter() - t0, 4),
            }
        )
        if log and (k + 1) % 50 == 0:
            log(f"predicted {k + 1}/{len(images)}")
    return out


def save_predictions(pred: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pred), encoding="utf-8")
    return path


def load_predictions(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
