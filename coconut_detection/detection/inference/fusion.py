"""Prediction fusion: merge overlapping detections so each crown is counted once, with the ensemble-boxes library
(ZFTurbo, MIT; checked 1.0.9). Overlaps come from loose internal NMS, tiles and several models (ensemble).

  none     - raw boxes
  nms      - ensemble_boxes.nms
  soft_nms - ensemble_boxes.soft_nms (Gaussian, Bodla et al. 2017)
  wbf      - ensemble_boxes.weighted_boxes_fusion (Solovyev et al., Image Vis. Comput. 107:104117, 2021)
ensemble-boxes works on [0, 1] coordinates, so boxes are normalised by the image size and mapped back.
Inference keeps raw boxes; method, IoU and confidence are chosen on val (evaluation/postprocess.py).
"""
from __future__ import annotations

import numpy as np
from ensemble_boxes import nms, soft_nms, weighted_boxes_fusion

METHODS = ("none", "nms", "soft_nms", "wbf")


def fuse(boxes_list, scores_list, width: int, height: int, method: str, iou_thr: float = 0.5,
         sigma: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """boxes_list / scores_list: one entry per source (1 model = 1 source); returns fused boxes (pixels), scores."""
    scale = np.array([width, height, width, height], dtype=np.float64)
    bl = [(np.asarray(b, dtype=np.float64).reshape(-1, 4) / scale).clip(0, 1) for b in boxes_list]
    sl = [np.asarray(s, dtype=np.float64).reshape(-1) for s in scores_list]
    if method == "none" or sum(len(b) for b in bl) == 0:
        return np.concatenate(bl) * scale, np.concatenate(sl)
    ll = [np.zeros(len(s)) for s in sl]
    if method == "nms":
        b, s, _ = nms(bl, sl, ll, iou_thr=iou_thr)
    elif method == "soft_nms":
        b, s, _ = soft_nms(bl, sl, ll, iou_thr=iou_thr, sigma=sigma, thresh=0.0)
    elif method == "wbf":
        b, s, _ = weighted_boxes_fusion(bl, sl, ll, iou_thr=iou_thr, skip_box_thr=0.0)
    else:
        raise ValueError(f"unknown fusion method {method!r}; expected one of {METHODS}")
    return np.asarray(b).reshape(-1, 4) * scale, np.asarray(s)


def fuse_predictions(preds: dict, method: str, iou_thr: float) -> dict:
    """Fusion on every image of a predictions dict (format: inference/predict.py); `sources` = per-model lists."""
    out = {**preds, "fusion": {"method": method, "iou": iou_thr}, "images": []}
    for r in preds["images"]:
        srcs = r.get("sources") or [{"boxes": r["boxes"], "scores": r["scores"]}]
        b, s = fuse([x["boxes"] for x in srcs], [x["scores"] for x in srcs], r["width"], r["height"], method, iou_thr)
        out["images"].append({k: v for k, v in r.items() if k != "sources"} |
                             {"boxes": np.round(b, 2).tolist(), "scores": np.round(s, 5).tolist()})
    return out


def ensemble(pred_list: list[dict]) -> dict:
    """Several models' raw predictions on the same images -> one dict with one source per model (fuse with wbf)."""
    by_file: dict = {}
    for p in pred_list:
        for r in p["images"]:
            e = by_file.setdefault(r["file_name"], {**r, "sources": []})
            e["sources"].append({"boxes": r["boxes"], "scores": r["scores"]})
    return {"model": "+".join(p["model"] for p in pred_list), "images": list(by_file.values())}


def count(boxes, scores, width: int, height: int, score_thr: float, method: str, iou_thr: float):
    """Tree count of one frame = boxes left after fusion and the confidence threshold."""
    b, s = fuse([boxes], [scores], width, height, method, iou_thr)
    keep = s >= score_thr
    return int(keep.sum()), b[keep], s[keep]
