"""Confidence-threshold + NMS / fusion optimisation on val only (same rule for every model).

Grid: postprocess.methods x iou_grid x score_grid on the raw val predictions; the chosen (method, IoU, score) is
applied unchanged to test. Criterion: count MAE (default) or RMSE with F1 at IoU 0.5 as tie-breaker, or F1."""
from __future__ import annotations

from detection.evaluation.metrics import counting, prf_at
from detection.inference.fusion import fuse_predictions


def candidates(pp: dict) -> list[tuple[str, float]]:
    out = []
    for m in pp["methods"]:
        out += [(m, 0.0)] if m in ("none", "soft_nms") else [(m, float(i)) for i in pp["iou_grid"]]  # Gaussian: no IoU
    return out


def optimise(coco_gt: dict, val_raw: dict, pp: dict) -> dict:
    crit, rows = pp.get("criterion", "mae"), []
    for method, iou in candidates(pp):
        fused = fuse_predictions(val_raw, method, iou)
        for thr in pp["score_grid"]:
            c = counting(coco_gt, fused, thr)
            rows.append({"method": method, "iou": iou, "score_thr": thr, "mae": c["mae"], "rmse": c["rmse"],
                         "f1": prf_at(coco_gt, fused, thr)["f1"]})
    key = (lambda r: (-r["f1"], r["mae"])) if crit == "f1" else (lambda r: (r[crit], -r["f1"], -r["score_thr"]))
    return {"criterion": crit, "best": min(rows, key=key), "grid": rows}
