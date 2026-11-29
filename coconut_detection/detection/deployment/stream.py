from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from detection.deployment.service import CountingService
from detection.inference.predict import read_rgb
from detection.evaluation.visualize import draw

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def run_folder(svc: CountingService, folder: Path, out_dir: Path, save_images: bool = True) -> dict:
    files = sorted(
        p
        for p in (folder.rglob("*") if folder.is_dir() else [folder])
        if p.suffix.lower() in IMG_EXT
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.perf_counter()
    for f in files:
        rgb = read_rgb(f)
        r = svc.count(rgb)
        rows.append([str(f), r["count"], r["ms"]["inference"], r["ms"]["fusion_count"]])
        if save_images:
            draw(rgb, r["boxes"], r["scores"], None, f.name).save(
                out_dir / f"{f.stem}_count.jpg", quality=90
            )
    total = time.perf_counter() - t0
    with (out_dir / "counts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "count", "inference_ms", "fusion_count_ms"])
        w.writerows(rows)
    return {
        "images": len(rows),
        "total_count": sum(r[1] for r in rows),
        "frames_per_s_incl_io": len(rows) / total if total else None,
        "csv": str(out_dir / "counts.csv"),
    }


def run_video(
    svc: CountingService,
    source: str,
    out_path: Path | None,
    every_n: int = 1,
    max_frames: int | None = None,
) -> dict:
    try:
        import cv2
    except ImportError as e:
        raise ImportError("video input needs OpenCV: pip install opencv-python-headless") from e
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video source {source}")
    writer, counts, k, t0, n_proc = None, [], 0, time.perf_counter(), 0
    while True:
        ok, bgr = cap.read()
        if not ok or (max_frames and n_proc >= max_frames):
            break
        k += 1
        if (k - 1) % every_n:
            continue
        rgb = bgr[:, :, ::-1]
        r = svc.count(np.ascontiguousarray(rgb))
        counts.append(r["count"])
        n_proc += 1
        if out_path:
            frame = np.asarray(
                draw(rgb, r["boxes"], r["scores"], None, f"frame {k}", max_side=10**6)
            )[:, :, ::-1]
            if writer is None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                writer = cv2.VideoWriter(
                    str(out_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps / every_n,
                    (frame.shape[1], frame.shape[0]),
                )
            writer.write(np.ascontiguousarray(frame))
    cap.release()
    if writer:
        writer.release()
    total = time.perf_counter() - t0
    return {
        "frames_processed": n_proc,
        "processed_fps_incl_io": n_proc / total if total else None,
        "count_per_frame_mean": float(np.mean(counts)) if counts else None,
        "note": "per-frame counts; the same tree appears in many frames, so frame counts are not summed",
    }
