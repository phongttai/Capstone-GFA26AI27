import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project

enter_project()

import cv2
import numpy as np

from shared.config import load_config, resolve_path

T = defaultdict(float)
_depth = defaultdict(int)


def timer(key, fn):

    def wrapped(*a, **k):
        _depth[key] += 1
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            _depth[key] -= 1
            if _depth[key] == 0:
                T[key] += time.perf_counter() - t

    return wrapped


def instrument(p) -> None:
    p.enhance = timer("prep", p.enhance)
    p.preprocess = timer("prep", p.preprocess)
    p.postprocess = timer("post", p.postprocess)
    fwd = p.forward
    if (
        type(p.model).__name__ == "YOLO"
    ):

        def yolo_forward(x):
            t = time.perf_counter()
            r = fwd(x)
            T["fwd"] += time.perf_counter() - t
            T["tf"] += r.speed["preprocess"] / 1e3
            T["inf"] += r.speed["inference"] / 1e3
            T["dec"] += r.speed["postprocess"] / 1e3
            return r

        p.forward = yolo_forward
    else:
        from detection.deployment import ov_torchvision as ovt

        net = p.model if hasattr(p.model, "rpn") else p.model.model
        net.transform.forward = timer("tf", net.transform.forward)
        if not getattr(ovt._Compiled, "_timed", False):
            ovt._Compiled.__call__ = timer("inf", ovt._Compiled.__call__)
            ovt._Compiled._timed = True
        p.forward = timer("fwd", fwd)
    call = type(p).__call__
    p.__class__ = type(type(p).__name__, (type(p),), {"__call__": timer("call", call)})


def split(t_conv, t_det, r) -> dict:
    predict, fusion = r["ms"]["inference"] / 1e3, r["ms"]["fusion_count"] / 1e3
    yolo = "dec" in T
    dec = (
        T["dec"] if yolo else T["fwd"] - T["tf"] - T["inf"]
    )
    other = T["fwd"] - T["tf"] - T["inf"] - T["dec"] if yolo else 0.0
    pre_in_predict = predict - T["inf"] - dec - T["post"] - other
    return {
        "1_preprocessing": t_conv + (t_det - predict - fusion) + pre_in_predict,
        "2_inference": T["inf"],
        "3_postprocessing": dec + T["post"] + fusion,
        "  model_decoding": dec,
        "  fusion_threshold": fusion,
        "ultralytics_overhead": other,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--skip", type=int, default=48, help="frames skipped at the start (fade-in)")
    ap.add_argument("--modes", nargs="+", default=["near", "far"])
    ap.add_argument("--out", default="outputs/deploy/bench_components")
    a = ap.parse_args()
    from ultralytics.trackers.utils.gmc import GMC

    from detection.deployment.video_pipeline import VideoPipeline, _Dets

    cap = cv2.VideoCapture(str(resolve_path(a.video)))
    for _ in range(a.skip):
        cap.grab()
    frames = [cap.read()[1] for _ in range(a.frames + 1)]
    rows = []
    for cp in a.configs:
        cfg = load_config(cp)
        for mode in a.modes:
            pipe = VideoPipeline(cfg, mode)
            p = pipe.svc.predictor
            instrument(p)
            pipe.detect(
                cv2.cvtColor(frames[0], cv2.COLOR_BGR2RGB)
            )
            gmc = GMC(
                method=cfg["tracker"]["gmc_method"], downscale=cfg["tracker"]["gmc_downscale"]
            )
            gmc.apply(frames[0])
            tracker = pipe._tracker()
            per = defaultdict(list)
            for bgr in frames[1:]:
                T.clear()
                t0 = time.perf_counter()
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t_conv = time.perf_counter() - t0
                t1 = time.perf_counter()
                r = pipe.detect(rgb)
                t_det = time.perf_counter() - t1
                t2 = time.perf_counter()
                h = gmc.apply(bgr)
                tracker.gmc.H = h[:2].copy()
                tracker.update(
                    _Dets(np.asarray(r["boxes"]).reshape(-1, 4), np.asarray(r["scores"])), rgb
                )
                t_trk = time.perf_counter() - t2
                for k, v in split(t_conv, t_det, r).items():
                    per[k].append(v)
                per["4_tracking"].append(t_trk)
                per["detect_total"].append(t_det)
                per["boxes"].append(len(r["boxes"]))
            row = dict(model=Path(cp).stem.replace("video_v6_", ""), mode=mode, frames=a.frames)
            for k, v in per.items():
                row[k] = round(float(np.mean(v)) * (1e3 if k != "boxes" else 1), 1)
            rows.append(row)
            print(row, flush=True)
            del pipe, p
    out = resolve_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "components.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"-> {out / 'components.csv'}")


if __name__ == "__main__":
    main()
