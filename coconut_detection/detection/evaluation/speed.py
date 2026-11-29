from __future__ import annotations

import time

import numpy as np
import torch

from detection.inference.fusion import fuse_predictions
from detection.inference.predict import predict_frame, read_rgb, tiles_for
from detection.inference.predictor import Predictor
from shared.run import environment


def _stats(v: list[float]) -> dict:
    return {
        "mean_ms": float(np.mean(v) * 1e3),
        "median_ms": float(np.median(v) * 1e3),
        "p90_ms": float(np.percentile(v, 90) * 1e3),
    }


def benchmark(
    pred: Predictor,
    frames: list[tuple],
    postprocess: dict,
    tiles: dict | None = None,
    warmup: int = 10,
    repeats: int = 50,
) -> dict:
    imgs = [(read_rgb(p), tiles_for(g, tiles)) for p, g in frames]
    if not imgs:
        raise ValueError("no images to benchmark")
    for i in range(warmup):
        predict_frame(pred, *imgs[i % len(imgs)])
    pred.sync()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    st = {k: [] for k in ("preprocess", "inference", "postprocess", "total_untiled", "total_tiled")}
    for i in range(repeats):
        img, t = imgs[i % len(imgs)]
        t0 = time.perf_counter()
        if t is None:
            x = pred.preprocess(img)
            pred.sync()
            t1 = time.perf_counter()
            raw = pred.forward(x)
            pred.sync()
            t2 = time.perf_counter()
            b, s = pred.postprocess(raw, x)
            t3 = time.perf_counter()
            for k, v in zip(
                ("preprocess", "inference", "postprocess"), (t1 - t0, t2 - t1, t3 - t2)
            ):
                st[k].append(v)
        else:
            b, s, k, w = predict_frame(pred, img, t, with_src=True)
            pred.sync()
        if t is None:
            k, w = np.full(len(s), -1), []
        r = {
            "width": img.shape[1],
            "height": img.shape[0],
            "boxes": b,
            "scores": s,
            "src": k,
            "windows": w,
        }
        f = fuse_predictions({"images": [r]}, postprocess["method"], postprocess["iou"])["images"][
            0
        ]
        int(
            (np.asarray(f["scores"]) >= postprocess["score_thr"]).sum()
        )
        st["total_tiled" if t else "total_untiled"].append(time.perf_counter() - t0)
    env, total = environment(), st["total_untiled"] + st["total_tiled"]
    return {
        "model": pred.name,
        "device": env.get("gpu", "cpu"),
        "env": env,
        "batch_size": 1,
        "warmup": warmup,
        "repeats": repeats,
        "image_sizes": sorted({tuple(i.shape[:2]) for i, _ in imgs}),
        "clahe": pred.clahe,
        "tiles": tiles,
        "postprocess": postprocess,
        "latency": {k: _stats(v) for k, v in st.items() if v},
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20
        if torch.cuda.is_available()
        else None,
        "fps": 1.0 / float(np.mean(total)),
    }
