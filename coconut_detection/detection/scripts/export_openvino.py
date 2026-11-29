import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from shared.config import load_config, resolve_path  # noqa: E402

CONFIG = "detection/configs/deployment/video_pipeline.yaml"


def export(cfg: dict) -> None:
    from ultralytics import YOLO
    from classification.models.yolo26_cls import best_weights as cls_best
    from detection.models.yolo26 import best_weights, infer_imgsz
    from shared.run import open_run_dir
    from detection.deployment.export import openvino_int8

    run, rcfg = open_run_dir(resolve_path(cfg["detector"]["run"]))
    c = cfg["classifier"]
    print(
        "classifier INT8 ->",
        openvino_int8(
            cls_best(resolve_path(c["run"])),
            c["imgsz"],
            str(resolve_path(c["int8_calib_data"])),
            "train",
        ),
    )
    from detection.scripts.realtime_sweep import int8_weights

    sw = load_config("detection/configs/deployment/realtime_sweep.yaml")
    rcfg["data"]["root"] = sw["image_root"]
    print(
        "detector INT8  ->",
        int8_weights(sw, run, rcfg, __import__("shared.run", fromlist=["get_logger"]).get_logger()),
    )
    del YOLO


def frames(video: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if ok:
            out.append(np.ascontiguousarray(bgr[:, :, ::-1]))
    cap.release()
    return out


def check(cfg: dict, video: Path, n: int) -> dict:
    import torch
    from torchvision.ops import box_iou
    from detection.deployment.video_pipeline import Classifier, VideoPipeline

    rgbs, res = frames(video, n), {"video": str(video), "frames": n, "device": cfg.get("device")}
    for mode in cfg["modes"]:
        ov = cfg["backend"]
        pipes = {
            "pytorch": VideoPipeline(
                {
                    **cfg,
                    "backend": "pytorch",
                    "device": "cpu",
                    "classifier": {**cfg["classifier"], "backend": "pytorch"},
                },
                mode,
            ),
            "openvino": VideoPipeline(cfg, mode),
        }
        res["backend"] = {"detector": ov, "classifier": cfg["classifier"].get("backend", ov)}
        diff, matched, ms = [], [], {b: [] for b in pipes}
        for rgb in rgbs:
            out = {}
            for b, p in pipes.items():
                t0 = time.perf_counter()
                out[b] = p.svc.count(rgb)
                ms[b].append((time.perf_counter() - t0) * 1e3)
            a, o = (
                np.asarray(out["pytorch"]["boxes"]).reshape(-1, 4),
                np.asarray(out["openvino"]["boxes"]).reshape(-1, 4),
            )
            diff.append(abs(len(a) - len(o)))
            if len(a):
                iou = (
                    box_iou(torch.as_tensor(a), torch.as_tensor(o))
                    if len(o)
                    else torch.zeros(len(a), 1)
                )
                matched.append(float((iou.max(1).values >= 0.5).float().mean()))
        res[mode] = {
            "count_abs_diff_mean": float(np.mean(diff)),
            "pytorch_boxes_matched_iou50": float(np.mean(matched)) if matched else None,
            "detect_ms_mean": {b: round(float(np.mean(v)), 1) for b, v in ms.items()},
        }
        if pipes["pytorch"].clf:
            boxes = np.asarray(out["pytorch"]["boxes"]).reshape(-1, 4)
            pp = [p for p in pipes["pytorch"].clf.probs(rgbs[-1], boxes)]
            po = [p for p in pipes["openvino"].clf.probs(rgbs[-1], boxes)]
            d = [abs(x - y) for x, y in zip(pp, po) if x is not None and y is not None]
            res[mode]["classifier_abs_dp_mean"] = float(np.mean(d)) if d else None
            res[mode]["classifier_crops"] = len(d)
        print(mode, json.dumps(res[mode]))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument(
        "--video", default=None, help="mp4 for the parity check (default: first mp4 of video_dir)"
    )
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--skip_export", action="store_true")
    ap.add_argument("--skip_check", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if not a.skip_export:
        export(cfg)
    if not a.skip_check:
        video = (
            Path(a.video) if a.video else sorted(resolve_path(cfg["video_dir"]).glob("*.mp4"))[0]
        )
        res = check(cfg, video, a.frames)
        out = resolve_path(cfg["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "openvino_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("->", out / "openvino_check.json")


if __name__ == "__main__":
    main()
