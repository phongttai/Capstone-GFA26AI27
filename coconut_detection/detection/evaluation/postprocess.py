from __future__ import annotations

from detection.evaluation.metrics import counting, prf_at
from detection.inference.fusion import fuse_predictions


def candidates(pp: dict) -> list[tuple[str, float]]:
    out = []
    for m in pp["methods"]:
        out += (
            [(m, 0.0)]
            if m in ("none", "soft_nms", "core")
            else [(m, float(i)) for i in pp["iou_grid"]]
        )
    return out


def optimise(coco_gt: dict, val_raw: dict, pp: dict) -> dict:
    crit, rows = pp.get("criterion", "mae"), []
    for fr in pp.get("frame_rule_grid", [False]):
        for em in pp.get("edge_margin_grid", [0.0]):
            for method, iou in candidates(pp):
                fused = fuse_predictions(val_raw, method, iou, float(em), bool(fr))
                for thr in pp["score_grid"]:
                    c = counting(coco_gt, fused, thr)
                    rows.append(
                        {
                            "method": method,
                            "iou": iou,
                            "edge_margin": float(em),
                            "frame_rule": bool(fr),
                            "score_thr": thr,
                            "mae": c["mae"],
                            "rmse": c["rmse"],
                            "f1": prf_at(coco_gt, fused, thr)["f1"],
                        }
                    )
    key = (
        (lambda r: (-r["f1"], r["mae"]))
        if crit == "f1"
        else (lambda r: (r[crit], -r["f1"], -r["score_thr"]))
    )
    return {"criterion": crit, "best": min(rows, key=key), "grid": rows}
