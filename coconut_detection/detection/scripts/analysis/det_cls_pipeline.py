from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from classification.models import yolo26_cls  # noqa: E402
from detection.deployment.service import CountingService  # noqa: E402
from detection.inference.predict import read_rgb  # noqa: E402
from shared.run import get_logger  # noqa: E402

DET_RUN = "outputs/kaggle/p_yolo26n_sahi_m30_v5_recipe/s42/outputs/runs/20261102-144653_p_yolo26n_sahi_m30_v5_recipe_s42"
DET_METRICS = "outputs/final_evaluation_clahe_once/detection/20261102-144653_p_yolo26n_sahi_m30_v5_recipe_s42/metrics.json"
CLS_RUN = "outputs/sagemaker/coconut-cls-p-yolo26n-20261028-095847/model/runs/20261028-031902_cls_p_yolo26n_optuna_s0"
COLOR = {"healthy": (0, 200, 0), "diseased": (230, 0, 0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det_run", default=DET_RUN)
    ap.add_argument(
        "--det_metrics",
        default=DET_METRICS,
        help="post-processing chosen on val (CLAHE-once re-evaluation)",
    )
    ap.add_argument("--cls_run", default=CLS_RUN)
    ap.add_argument("--gt", default="data/uav_v4/_eval_gt_20261028_original/test.json")
    ap.add_argument("--group", default="thai_lan")
    ap.add_argument("--image_root", default="D:/KLTN/UAV/dataset_v4")
    ap.add_argument("--out", default="outputs/analysis/det_cls_pipeline_thai_test")
    a = ap.parse_args()
    log, out = get_logger(), Path(a.out)
    for d in ("annotated", "crops/healthy", "crops/diseased"):
        (out / d).mkdir(parents=True, exist_ok=True)

    det = CountingService(a.det_run, profile="near", metrics=a.det_metrics)
    clf = yolo26_cls.load(Path(a.cls_run))
    classes = yolo26_cls.classes_of(clf)
    k = classes.index("healthy")
    thr = json.loads((Path(a.cls_run) / "metrics_threshold.json").read_text(encoding="utf-8"))[
        "threshold"
    ]["threshold"]
    log.info(
        f"detector {det.model_name} {det.method} iou {det.iou} conf {det.score_thr} tiles {det.profile_spec}; "
        f"classifier {classes}, healthy if P(healthy) >= {thr}; torch threads {torch.get_num_threads()}"
    )

    coco = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    n_gt = pd.Series([an["image_id"] for an in coco["annotations"]]).value_counts()
    frames = [im for im in coco["images"] if im["group"] == a.group]
    font = ImageFont.load_default(size=28)
    crops_rows, frame_rows = [], []
    for i, im in enumerate(frames):
        rgb = read_rgb(Path(a.image_root) / im["file_name"])
        t0 = time.perf_counter()
        r = det.count(rgb)
        t1 = time.perf_counter()
        boxes = np.asarray(r["boxes"]).reshape(-1, 4)
        h, w = rgb.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes:
            x1, y1, x2, y2 = (
                int(max(0, x1)),
                int(max(0, y1)),
                int(min(w, np.ceil(x2))),
                int(min(h, np.ceil(y2))),
            )
            crops.append(Image.fromarray(rgb[y1:y2, x1:x2]))
        sq = [c.resize((224, 224), Image.Resampling.BILINEAR) for c in crops]
        p_h = (
            [
                float(x.probs.data[k])
                for x in clf.predict(sq, imgsz=224, verbose=False, device="cpu")
            ]
            if sq
            else []
        )
        t2 = time.perf_counter()

        stem = Path(im["file_name"]).stem
        canvas = Image.fromarray(rgb)
        draw = ImageDraw.Draw(canvas)
        labels = ["healthy" if p >= thr else "diseased" for p in p_h]
        for j, (b, s, p, lab, c) in enumerate(zip(boxes, r["scores"], p_h, labels, crops)):
            name = f"{stem}_{j:03d}.jpg"
            c.save(out / "crops" / lab / name, quality=92)
            draw.rectangle(b.tolist(), outline=COLOR[lab], width=6)
            draw.text((b[0] + 6, b[1] + 4), f"{lab[0].upper()} {p:.2f}", fill=COLOR[lab], font=font)
            crops_rows.append(
                {
                    "frame": stem,
                    "crop": name,
                    "x1": b[0],
                    "y1": b[1],
                    "x2": b[2],
                    "y2": b[3],
                    "w": round(b[2] - b[0]),
                    "h": round(b[3] - b[1]),
                    "det_score": s,
                    "p_healthy": round(p, 4),
                    "label": lab,
                }
            )
        canvas.thumbnail((1920, 1920))
        canvas.save(out / "annotated" / f"{stem}.jpg", quality=90)
        frame_rows.append(
            {
                "frame": stem,
                "gt_count": int(n_gt.get(im["id"], 0)),
                "pred_count": r["count"],
                "healthy": labels.count("healthy"),
                "diseased": labels.count("diseased"),
                "ms_detect": round((t1 - t0) * 1e3),
                "ms_crop_classify": round((t2 - t1) * 1e3),
            }
        )
        log.info(
            f"[{i + 1}/{len(frames)}] {stem}: GT {frame_rows[-1]['gt_count']} pred {r['count']} -> "
            f"healthy {frame_rows[-1]['healthy']} diseased {frame_rows[-1]['diseased']} | "
            f"detect {frame_rows[-1]['ms_detect']} ms, classify {frame_rows[-1]['ms_crop_classify']} ms"
        )

    cr, fr = pd.DataFrame(crops_rows), pd.DataFrame(frame_rows)
    cr.to_csv(out / "crops.csv", index=False)
    fr.to_csv(out / "frames.csv", index=False)
    summary = {
        "frames": len(fr),
        "group": a.group,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "detector": {
            "run": a.det_run,
            "postprocess": {"method": det.method, "iou": det.iou, "score_thr": det.score_thr},
            "tiles": det.profile_spec,
            "clahe_on_model_input": True,
        },
        "classifier": {
            "run": a.cls_run,
            "input": "crop of the original frame (no CLAHE), resized to 224 x 224",
            "rule": f"healthy if P(healthy) >= {thr}",
        },
        "crops_from": "predicted boxes",
        "health_ground_truth": "none for UAV crowns (outputs cannot be scored)",
        "counts": {
            "gt": int(fr.gt_count.sum()),
            "pred": int(fr.pred_count.sum()),
            "count_mae": round(float((fr.pred_count - fr.gt_count).abs().mean()), 3),
            "healthy": int(fr.healthy.sum()),
            "diseased": int(fr.diseased.sum()),
        },
        "p_healthy": cr.p_healthy.describe().round(3).to_dict() if len(cr) else {},
        "crop_size_px": cr[["w", "h"]].describe().round(0).to_dict() if len(cr) else {},
        "ms_per_frame_median": {
            "detect": float(fr.ms_detect.median()),
            "crop_classify": float(fr.ms_crop_classify.median()),
        },
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info(json.dumps(summary["counts"]))


if __name__ == "__main__":
    main()
