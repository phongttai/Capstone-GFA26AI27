"""Shared detection + counting evaluator for all models, on the raw-resolution ground truth (preprocessing/eval_gt.py).

  mAP@0.5, mAP@0.5:0.95, AP small/medium/large - pycocotools COCOeval, maxDets raised to 300 (far-view frames hold
      > 100 crowns); values read from the accumulated precision array because COCOeval.summarize() hard-codes
      maxDets=100 for several stats.
  P / R / F1 at a score threshold (0.5 as in Fu et al. 2026, plus the one chosen on val) - one-to-one greedy
      matching at IoU 0.5 (torchvision.ops.box_iou); a second box on a matched crown is a FP (double count).
  Counting per image - MAE, RMSE (scikit-learn), bias, MAPE over images with GT > 0, exact-count rate, and the
      total-count difference used by Fu et al. 2026.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torchvision.ops import box_iou

MAX_DETS = 300


def _subset(coco_gt: dict, files: set[str] | None) -> dict:
    imgs = [im for im in coco_gt["images"] if files is None or im["file_name"] in files]
    ids = {im["id"] for im in imgs}
    return {**coco_gt, "images": imgs, "annotations": [a for a in coco_gt["annotations"] if a["image_id"] in ids]}


def gt_boxes(coco_gt: dict) -> dict[str, np.ndarray]:
    by_id = {im["id"]: [] for im in coco_gt["images"]}
    for a in coco_gt["annotations"]:
        x, y, w, h = a["bbox"]
        by_id[a["image_id"]].append([x, y, x + w, y + h])
    return {im["file_name"]: np.asarray(by_id[im["id"]], dtype=np.float64).reshape(-1, 4) for im in coco_gt["images"]}


def coco_map(coco_gt: dict, preds: dict, files: set[str] | None = None) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = _subset(coco_gt, files)
    ids = {im["file_name"]: im["id"] for im in gt["images"]}
    dets = [{"image_id": ids[r["file_name"]], "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)}
            for r in preds["images"] if r["file_name"] in ids for (x1, y1, x2, y2), s in zip(r["boxes"], r["scores"])]
    if not dets:
        return {"map50": 0.0, "map50_95": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        c_gt = COCO()
        c_gt.dataset = gt
        c_gt.createIndex()
        ev = COCOeval(c_gt, c_gt.loadRes(dets), iouType="bbox")
        ev.params.maxDets = [1, 10, MAX_DETS]
        ev.evaluate()
        ev.accumulate()
    prec, ious = ev.eval["precision"], ev.params.iouThrs           # [T, R, K, A, M]
    area = {n: i for i, n in enumerate(ev.params.areaRngLbl)}

    def ap(iou=None, a="all"):
        p = prec[:, :, :, area[a], -1] if iou is None else prec[np.isclose(ious, iou), :, :, area[a], -1]
        p = p[p > -1]
        return float(p.mean()) if p.size else -1.0

    return {"map50_95": ap(), "map50": ap(0.5), "map75": ap(0.75), "ap_small": ap(a="small"),
            "ap_medium": ap(a="medium"), "ap_large": ap(a="large")}


def match(pred: np.ndarray, scores: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5) -> tuple[int, int, int]:
    """Greedy by score: each prediction takes the unmatched GT with the highest IoU >= iou_thr. (TP, FP, FN)."""
    if not len(pred):
        return 0, 0, len(gt)
    if not len(gt):
        return 0, len(pred), 0
    m = box_iou(torch.as_tensor(pred[np.argsort(-scores)]), torch.as_tensor(gt)).numpy()
    used, tp = np.zeros(len(gt), bool), 0
    for row in m:
        row = np.where(used, -1.0, row)
        j = int(row.argmax())
        if row[j] >= iou_thr:
            used[j], tp = True, tp + 1
    return tp, len(pred) - tp, len(gt) - tp


def prf_at(coco_gt: dict, preds: dict, score_thr: float, iou_thr: float = 0.5, files: set[str] | None = None) -> dict:
    gt = gt_boxes(coco_gt)
    tp = fp = fn = 0
    for r in preds["images"]:
        if r["file_name"] not in gt or (files is not None and r["file_name"] not in files):
            continue
        s = np.asarray(r["scores"], dtype=np.float64)
        b = np.asarray(r["boxes"], dtype=np.float64).reshape(-1, 4)
        t, f, n = match(b[s >= score_thr], s[s >= score_thr], gt[r["file_name"]], iou_thr)
        tp, fp, fn = tp + t, fp + f, fn + n
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"score_thr": score_thr, "precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p + rc else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def counting(coco_gt: dict, preds: dict, score_thr: float, files: set[str] | None = None) -> dict:
    gt = {k: len(v) for k, v in gt_boxes(coco_gt).items()}
    rows = [(gt[r["file_name"]], int((np.asarray(r["scores"]) >= score_thr).sum())) for r in preds["images"]
            if r["file_name"] in gt and (files is None or r["file_name"] in files)]
    if not rows:
        return {"n_images": 0}
    g, p = np.array(rows, dtype=np.float64).T
    err, pos = p - g, g > 0
    return {"score_thr": score_thr, "n_images": len(g), "mae": float(mean_absolute_error(g, p)),
            "rmse": float(np.sqrt(mean_squared_error(g, p))), "bias": float(err.mean()),
            "mape": float((np.abs(err[pos]) / g[pos]).mean() * 100) if pos.any() else None,
            "n_gt_zero": int((~pos).sum()), "exact_rate": float((err == 0).mean()),
            "gt_total": int(g.sum()), "pred_total": int(p.sum()), "total_abs_diff": int(abs(p.sum() - g.sum()))}
