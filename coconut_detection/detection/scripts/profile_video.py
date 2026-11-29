import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from shared.config import load_config, resolve_path  # noqa: E402


def timed(fn, n: int) -> float:
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="detection/configs/deployment/video_pipeline.yaml")
    ap.add_argument("--source", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    from ultralytics.trackers.utils.gmc import GMC
    from detection.deployment.video_pipeline import VideoPipeline

    src, res = str(Path(a.source)), {}
    fps = cv2.VideoCapture(src).get(cv2.CAP_PROP_FPS) or 25

    def decode(threads):
        c = (
            cv2.VideoCapture(src, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads])
            if threads
            else cv2.VideoCapture(src)
        )
        c.read()
        return timed(lambda: c.read(), 40)

    res["decode_4k_all_threads"] = decode(0)
    res["decode_4k_2_threads"] = decode(2)

    c = cv2.VideoCapture(src)
    frames = [c.read()[1] for _ in range(30)][5:]
    f = frames[-1]
    gmc = GMC(method=cfg["tracker"]["gmc_method"], downscale=cfg["tracker"]["gmc_downscale"])
    it = iter(frames * 4)
    gmc.apply(next(it))
    res["motion_gmc"] = timed(lambda: gmc.apply(next(it)), 30)
    res["bgr_to_rgb_copy"] = timed(lambda: np.ascontiguousarray(f[:, :, ::-1]), 20)

    near = VideoPipeline(cfg, "near")
    rgb = np.ascontiguousarray(f[:, :, ::-1])
    r = near.detect(rgb)
    boxes, ids = np.asarray(r["boxes"]).reshape(-1, 4), np.arange(len(r["boxes"]))
    from collections import defaultdict

    near.seen, near.p_sum, near.p_n = defaultdict(int), defaultdict(float), defaultdict(int)
    lock = threading.Lock()
    stats = {"frame": 1, "in_frame": len(ids), "trees": 0, "keyframe": False, "labels": {}}
    res["draw_boxes_4k"] = timed(lambda: near._draw(f.copy(), boxes, ids, stats, lock), 10)
    s = cfg["save_max_side"] / max(f.shape[:2])
    small = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    res["resize_for_save"] = timed(
        lambda: cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 10
    )
    out = resolve_path(cfg["out_dir"]) / "_profile.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(
        str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (small.shape[1], small.shape[0])
    )
    res["encode_mp4_1920"] = timed(lambda: w.write(small), 20)
    w.release()
    out.unlink(missing_ok=True)
    g = 1100 / max(f.shape[1], 1100 * f.shape[0] / 650)
    res["resize_for_window"] = timed(
        lambda: cv2.resize(f, None, fx=g, fy=g, interpolation=cv2.INTER_AREA), 10
    )

    res["clahe_4k"] = timed(lambda: near.svc.predictor.enhance(rgb), 5)
    res["detect_near_4k"] = timed(lambda: near.detect(rgb), 3)
    res["classify_per_crop"] = (
        timed(lambda: near.clf.probs(rgb, boxes[:1]), 10) if len(boxes) else None
    )
    far = VideoPipeline(cfg, "far")
    far.detect(rgb)
    res["detect_far_fhd"] = timed(lambda: far.detect(rgb), 3)

    stop = threading.Event()

    def player():
        cap = cv2.VideoCapture(
            src, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, cfg["realtime_threads"]["decode"]]
        )
        t0, k = time.perf_counter(), 0
        while not stop.is_set():
            if not cap.grab():
                cap = cv2.VideoCapture(
                    src, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, cfg["realtime_threads"]["decode"]]
                )
                t0, k = time.perf_counter(), 0
                continue
            k += 1
            gmc.apply(f)
            time.sleep(max(0.0, k / fps - (time.perf_counter() - t0)))

    th = threading.Thread(target=player, daemon=True)
    th.start()
    res["detect_near_4k_while_decoding"] = timed(lambda: near.detect(rgb), 3)
    res["detect_far_fhd_while_decoding"] = timed(lambda: far.detect(rgb), 3)
    stop.set()
    th.join()

    per_frame = [
        "decode_4k_2_threads",
        "motion_gmc",
        "draw_boxes_4k",
        "resize_for_save",
        "encode_mp4_1920",
        "resize_for_window",
    ]
    print(f"\nvideo {fps:.2f} fps -> budget {1e3 / fps:.1f} ms per frame")
    for k, v in res.items():
        load = (
            f"   x{fps:.0f}/s = {v * fps / 1e3:5.2f} s of work per video second"
            if k in per_frame and v
            else ""
        )
        print(f"{k:32s} {v:9.1f} ms{load}" if v is not None else f"{k:32s} n/a")
    res["per_frame_total_ms"] = sum(res[k] for k in per_frame)
    print(
        f"{'per-frame stages total':32s} {res['per_frame_total_ms']:9.1f} ms (budget {1e3 / fps:.1f})"
    )
    p = resolve_path(cfg["out_dir"]) / f"profile_{Path(src).stem}.json"
    p.write_text(
        json.dumps({k: round(v, 1) if v else v for k, v in res.items()}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
