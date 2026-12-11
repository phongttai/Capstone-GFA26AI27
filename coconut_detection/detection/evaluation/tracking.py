"""Multi-object tracking metrics for one sequence: CLEAR MOT (MOTA, IDSW), IDF1, MT/ML and HOTA.

Written here because the usual packages (motmetrics, TrackEval) are not installed in this environment. Definitions:
- CLEAR MOT (Bernardin & Stiefelhagen 2008): per frame, a GT/track pair from the previous frame is kept if IoU >= thr,
  the rest is matched by Hungarian on IoU >= thr. IDSW = a GT matched to a different track than at its last match.
  MOTA = 1 - (FN + FP + IDSW) / GT detections.
- IDF1 (Ristani et al. 2016): one-to-one GT identity <-> track identity assignment maximising the number of frames
  where the pair overlaps with IoU >= thr; IDF1 = 2 IDTP / (GT detections + track detections).
- HOTA (Luiten et al. 2021, as in TrackEval): for alpha = 0.05 ... 0.95, frame matching by Hungarian on
  global-alignment score x IoU, kept if IoU >= alpha; DetA = TP / (TP + FN + FP), AssA = mean over TP of
  |TPA| / (|TPA| + |FNA| + |FPA|); HOTA = mean over alpha of sqrt(DetA x AssA).

Input of every function: per frame, GT ids (n,), GT boxes (n, 4 xyxy), track ids (m,), track boxes (m, 4 xyxy).
"""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.96, 0.05)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 2)
    area_a, area_b = np.prod(a[:, 2:] - a[:, :2], 1), np.prod(b[:, 2:] - b[:, :2], 1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def clear_mot_idf1(frames, thr: float = 0.5) -> dict:
    """frames: iterable of (gt_ids, gt_boxes, trk_ids, trk_boxes)."""
    fp = fn = idsw = tp = 0
    last, pair = {}, defaultdict(int)
    n_gt, n_trk, gt_hit = defaultdict(int), defaultdict(int), defaultdict(int)
    for gi, gb, hi, hb in frames:
        gi, hi = list(gi), list(hi)
        for i in gi:
            n_gt[i] += 1
        for j in hi:
            n_trk[j] += 1
        m = iou(gb, hb)
        match = {}
        for a, g in enumerate(gi):  # keep last frame's correspondences that are still valid
            if g in last and last[g] in hi:
                b = hi.index(last[g])
                if m[a, b] >= thr and b not in match.values():
                    match[a] = b
        ra = [a for a in range(len(gi)) if a not in match]
        rb = [b for b in range(len(hi)) if b not in match.values()]
        if ra and rb:
            sub = m[np.ix_(ra, rb)]
            r, c = linear_sum_assignment(-sub)
            for x, y in zip(r, c):
                if sub[x, y] >= thr:
                    match[ra[x]] = rb[y]
        for a, b in match.items():
            if gi[a] in last and last[gi[a]] != hi[b]:
                idsw += 1
            last[gi[a]] = hi[b]
            gt_hit[gi[a]] += 1
        for x, y in zip(*np.nonzero(m >= thr)):  # IDF1 counts every overlapping pair
            pair[(gi[x], hi[y])] += 1
        tp += len(match)
        fn += len(gi) - len(match)
        fp += len(hi) - len(match)
    G, T = sum(n_gt.values()), sum(n_trk.values())
    gl, tl = sorted(n_gt), sorted(n_trk)
    idtp = 0.0
    if gl and tl:
        W = np.zeros((len(gl), len(tl)))
        gx, tx = {g: k for k, g in enumerate(gl)}, {t: k for k, t in enumerate(tl)}
        for (g, t), v in pair.items():
            W[gx[g], tx[t]] = v
        r, c = linear_sum_assignment(-W)
        idtp = float(W[r, c].sum())
    frac = np.array([gt_hit[g] / n_gt[g] for g in gl])
    return dict(
        gt_dets=G, trk_dets=T, tp=tp, fp=fp, fn=fn, idsw=idsw,
        mota=1 - (fn + fp + idsw) / max(G, 1), idf1=2 * idtp / max(G + T, 1), idp=idtp / max(T, 1), idr=idtp / max(G, 1),
        recall=tp / max(G, 1), precision=tp / max(tp + fp, 1), gt_ids=len(gl), trk_ids=len(tl),
        mt=float((frac >= 0.8).mean()) if len(frac) else 0.0, ml=float((frac <= 0.2).mean()) if len(frac) else 0.0,
    )


def hota(frames) -> dict:
    """HOTA, DetA, AssA, LocA averaged over ALPHAS (TrackEval definition)."""
    frames = [(list(gi), gb, list(hi), hb) for gi, gb, hi, hb in frames]
    gl = sorted({g for f in frames for g in f[0]})
    tl = sorted({t for f in frames for t in f[2]})
    gx, tx = {g: k for k, g in enumerate(gl)}, {t: k for k, t in enumerate(tl)}
    pot = np.zeros((len(gl), len(tl)))
    gcnt, tcnt = np.zeros(len(gl)), np.zeros(len(tl))
    sims = []
    for gi, gb, hi, hb in frames:
        s = iou(gb, hb)
        sims.append(s)
        g_idx, t_idx = [gx[g] for g in gi], [tx[t] for t in hi]
        gcnt[g_idx] += 1
        tcnt[t_idx] += 1
        if s.size:
            denom = s.sum(0)[None] + s.sum(1)[:, None] - s
            pot[np.ix_(g_idx, t_idx)] += np.divide(s, denom, out=np.zeros_like(s), where=denom > 1e-9)
    gas = pot / np.maximum(1e-9, gcnt[:, None] + tcnt[None] - pot) if pot.size else pot
    na = len(ALPHAS)
    TP, FN, FP, LocA = np.zeros(na), np.zeros(na), np.zeros(na), np.zeros(na)
    mc = [np.zeros_like(pot) for _ in range(na)]
    for (gi, gb, hi, hb), s in zip(frames, sims):
        if len(gi) == 0:
            FP += len(hi)
            continue
        if len(hi) == 0:
            FN += len(gi)
            continue
        g_idx, t_idx = [gx[g] for g in gi], [tx[t] for t in hi]
        score = gas[np.ix_(g_idx, t_idx)] * s
        r, c = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = s[r, c] >= alpha - 1e-9
            n = int(ok.sum())
            TP[a] += n
            FN[a] += len(gi) - n
            FP[a] += len(hi) - n
            if n:
                LocA[a] += s[r[ok], c[ok]].sum()
                mc[a][np.array(g_idx)[r[ok]], np.array(t_idx)[c[ok]]] += 1
    AssA = np.zeros(na)
    for a in range(na):
        m = mc[a]
        ass = m / np.maximum(1, gcnt[:, None] + tcnt[None] - m)
        AssA[a] = (m * ass).sum() / max(1, TP[a])
    DetA = TP / np.maximum(1, TP + FN + FP)
    H = np.sqrt(DetA * AssA)
    return dict(hota=float(H.mean()), deta=float(DetA.mean()), assa=float(AssA.mean()),
                loca=float((np.maximum(1e-10, LocA) / np.maximum(1e-10, TP)).mean()), hota50=float(H[9]))


def all_metrics(frames, thr: float = 0.5) -> dict:
    frames = list(frames)
    return {**clear_mot_idf1(frames, thr), **hota(frames)}
