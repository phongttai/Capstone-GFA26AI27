from __future__ import annotations

import numpy as np
from ensemble_boxes import nms, soft_nms, weighted_boxes_fusion

METHODS = (
    "none",
    "nms",
    "soft_nms",
    "wbf",
    "nmm_ios",
    "cross_ios",
    "core",
    "core_nms",
)


def fuse(
    boxes_list,
    scores_list,
    width: int,
    height: int,
    method: str,
    iou_thr: float = 0.5,
    sigma: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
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
    elif method == "nmm_ios":
        b, s = greedy_merge(np.concatenate(bl), np.concatenate(sl), iou_thr)
    else:
        raise ValueError(f"unknown fusion method {method!r}; expected one of {METHODS}")
    return np.asarray(b).reshape(-1, 4) * scale, np.asarray(s)


def greedy_merge(
    boxes: np.ndarray, scores: np.ndarray, ios_thr: float
) -> tuple[np.ndarray, np.ndarray]:
    from sahi.postprocess.combine import greedy_nmm

    keep = greedy_nmm(
        np.column_stack([boxes, scores, np.zeros(len(scores))]),
        match_metric="IOS",
        match_threshold=ios_thr,
    )
    out_b = np.array(
        [[*boxes[[k, *m], :2].min(0), *boxes[[k, *m], 2:].max(0)] for k, m in keep.items()]
    ).reshape(-1, 4)
    out_s = np.array([scores[[k, *m]].max() for k, m in keep.items()])
    return out_b, out_s


def tile_edge_mask(
    b: np.ndarray, k: np.ndarray, windows, width: int, height: int, margin: float
) -> np.ndarray:
    if margin <= 0 or not len(windows) or not len(b):
        return np.zeros(len(b), bool)
    w = np.asarray(windows, np.float64)[
        np.clip(k, 0, None)
    ]
    cut = (
        ((w[:, 0] > 0) & (b[:, 0] - w[:, 0] <= margin))
        | ((w[:, 2] < width) & (w[:, 2] - b[:, 2] <= margin))
        | ((w[:, 1] > 0) & (b[:, 1] - w[:, 1] <= margin))
        | ((w[:, 3] < height) & (w[:, 3] - b[:, 3] <= margin))
    )
    return (k >= 0) & cut


def drop_tile_edge(boxes, scores, src, windows, width: int, height: int, margin: float):
    b, s, k = (
        np.asarray(boxes, np.float64).reshape(-1, 4),
        np.asarray(scores, np.float64),
        np.asarray(src),
    )
    keep = ~tile_edge_mask(b, k, windows, width, height, margin)
    return b[keep], s[keep]


def core_owner_mask(b: np.ndarray, k: np.ndarray, windows) -> np.ndarray:
    if not len(windows) or not len(b):
        return np.zeros(len(b), bool)
    w = np.asarray(windows, np.float64)
    wc = np.c_[(w[:, 0] + w[:, 2]) / 2, (w[:, 1] + w[:, 3]) / 2]
    xs, ys = np.unique(wc[:, 0]), np.unique(wc[:, 1])
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    col = xs[np.abs(cx[:, None] - xs).argmin(1)]
    row = ys[np.abs(cy[:, None] - ys).argmin(1)]
    owner = {(x, y): i for i, (x, y) in enumerate(map(tuple, wc))}
    own = np.array([owner.get((c, r), -2) for c, r in zip(col, row)])
    return (k >= 0) & (own == k)


def frame_center_rule(
    b: np.ndarray, s: np.ndarray, width: int, height: int, ref_score: float = 0.25
):
    if not len(b):
        return b, s
    L, T, R, B = b[:, 0] <= 2, b[:, 1] <= 2, b[:, 2] >= width - 2, b[:, 3] >= height - 2
    edge = L | T | R | B
    side = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    ref_pool = (
        side[~edge & (s >= ref_score)] if (~edge & (s >= ref_score)).sum() >= 5 else side[~edge]
    )
    if not len(ref_pool):
        return b, s
    half = 0.5 * np.median(ref_pool)
    ww, hh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    drop = ((L | R) & (ww < half)) | ((T | B) & (hh < half))
    return b[~drop], s[~drop]


EDGE_PX = 4.0


def cross_merge(boxes, scores, src, windows, width: int, height: int, ios_thr: float):
    b, s, k = (
        np.asarray(boxes, np.float64).reshape(-1, 4),
        np.asarray(scores, np.float64),
        np.asarray(src),
    )
    if not len(b):
        return b, s
    edge = tile_edge_mask(b, k, windows, width, height, EDGE_PX)
    area = np.clip((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9, None)
    used, out_b, out_s = np.zeros(len(b), bool), [], []
    for i in np.argsort(-s):
        if used[i]:
            continue
        iw = np.clip(np.minimum(b[i, 2], b[:, 2]) - np.maximum(b[i, 0], b[:, 0]), 0, None)
        ih = np.clip(np.minimum(b[i, 3], b[:, 3]) - np.maximum(b[i, 1], b[:, 1]), 0, None)
        ios = iw * ih / np.minimum(area[i], area)
        cand = np.flatnonzero(~used & (k != k[i]) & (ios >= ios_thr))
        g = [i] + [c[np.argmax(ios[c])] for c in (cand[k[cand] == j] for j in np.unique(k[cand]))]
        g = np.asarray(g)
        used[g] = True
        full = g[~edge[g]] if (~edge[g]).any() else g
        out_b.append(b[full[np.argmax(s[full])]])
        out_s.append(s[g].max())
    return np.asarray(out_b), np.asarray(out_s)


def fuse_predictions(
    preds: dict, method: str, iou_thr: float, edge_margin: float = 0.0, frame_rule: bool = False
) -> dict:
    out = {
        **preds,
        "fusion": {
            "method": method,
            "iou": iou_thr,
            "edge_margin": edge_margin,
            "frame_rule": frame_rule,
        },
        "images": [],
    }
    for r in preds["images"]:
        srcs = r.get("sources") or [{"boxes": r["boxes"], "scores": r["scores"]}]
        if edge_margin > 0 and "src" in r and not r.get("sources"):
            srcs = [
                dict(
                    zip(
                        ("boxes", "scores"),
                        drop_tile_edge(
                            r["boxes"],
                            r["scores"],
                            r["src"],
                            r["windows"],
                            r["width"],
                            r["height"],
                            edge_margin,
                        ),
                    )
                )
            ]
        if method in ("cross_ios", "core", "core_nms"):
            if "src" not in r or r.get("sources"):
                raise ValueError(
                    f"{method} needs single-model predictions with per-box src (saved since 2026-11-26)"
                )
            b, s, k = (
                np.asarray(r[x], np.float64).reshape(-1, 4) if x == "boxes" else np.asarray(r[x])
                for x in ("boxes", "scores", "src")
            )
            keep = ~tile_edge_mask(b, k, r["windows"], r["width"], r["height"], edge_margin)
            b, s, k = b[keep], s[keep], k[keep]
            if method == "cross_ios":
                b, s = cross_merge(b, s, k, r["windows"], r["width"], r["height"], iou_thr)
            elif not r["windows"]:
                b, s = (
                    fuse([b], [s], r["width"], r["height"], "nms", iou_thr)
                    if method == "core_nms"
                    else (b, s)
                )
            else:
                core = core_owner_mask(b, k, r["windows"])
                if method == "core":
                    b, s = b[core], s[core]
                else:
                    keep = core | (k < 0)
                    b, s = fuse([b[keep]], [s[keep]], r["width"], r["height"], "nms", iou_thr)
        else:
            b, s = fuse(
                [x["boxes"] for x in srcs],
                [x["scores"] for x in srcs],
                r["width"],
                r["height"],
                method,
                iou_thr,
            )
        if frame_rule:
            b, s = frame_center_rule(
                np.asarray(b, np.float64).reshape(-1, 4),
                np.asarray(s, np.float64),
                r["width"],
                r["height"],
            )
        out["images"].append(
            {k: v for k, v in r.items() if k not in ("sources", "src", "windows")}
            | {"boxes": np.round(b, 2).tolist(), "scores": np.round(s, 5).tolist()}
        )
    return out


def ensemble(pred_list: list[dict]) -> dict:
    by_file: dict = {}
    for p in pred_list:
        for r in p["images"]:
            e = by_file.setdefault(r["file_name"], {**r, "sources": []})
            e["sources"].append({"boxes": r["boxes"], "scores": r["scores"]})
    return {"model": "+".join(p["model"] for p in pred_list), "images": list(by_file.values())}


def count(boxes, scores, width: int, height: int, score_thr: float, method: str, iou_thr: float):
    b, s = fuse([boxes], [scores], width, height, method, iou_thr)
    keep = s >= score_thr
    return int(keep.sum()), b[keep], s[keep]
