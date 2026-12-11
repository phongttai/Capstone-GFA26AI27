"""Tracking metrics for the video app tracker (BoT-SORT, same settings as detection/deployment) on labelled frame sequences.

There is no video with tree identities, so the ground-truth identities are built here (PSEUDO ground truth):
labelled frames of one video are taken in time order, consecutive frames are aligned with SIFT + RANSAC homography,
each labelled box of frame t is projected into frame t+1 (and t+2, t+3 for a box missing in one frame) and matched
one-to-one (Hungarian, IoU >= --link_iou) with the labelled boxes there. A sequence is cut where the homography fails.
Boxes are human-labelled; only the identity links are computed.

Tracker input = saved detections of the scored runs (no new inference): each labelled frame is one keyframe, the
camera motion given to the tracker is the SIFT partial affine prev -> current (the app gives its sparse optical-flow
affine accumulated between keyframes). Counting follows the app: a track counts if returned on >= min_track_frames
keyframes, or once with side >= min_size_ratio x median side and score >= min_score (edge_single, require_edge false).

Metrics (IoU >= 0.5): CLEAR MOT (MOTA, IDSW, FP, FN; matches kept from the previous frame when still IoU >= 0.5),
IDF1 (one-to-one GT/track identity assignment maximising frames matched), MT/ML (>= 80 % / <= 20 % of a GT
trajectory matched), count error = counted tracks - GT identities.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from shared.entry import enter_project

enter_project()

from detection.deployment.video_pipeline import _Dets, _GivenMotion  # noqa: E402
from detection.evaluation.tracking import all_metrics, iou  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402

DATA = Path("D:/KLTN/UAV/dataset_v6")
THAI_ORDER = Path("D:/KLTN/New folder/New folder/thai_lan/datafull1_2_sorted/sort_order.csv")
# thai_lan is left out: its labelled frames are too far apart (median 1.0-1.1 labelled frames per tree, 55-63 short segments)
SEQS = [("test", "Images_AAA"), ("val", "Images_EEE"), ("val", "Images_4")]


def frames_of(split, group):
    """Labelled frames in time order as (stem, image path, original index); thai_lan is reordered by original id."""
    d = DATA / "images" / split / group
    paths = sorted(d.glob("*.jpg"))
    if group != "thai_lan":
        return [(p.stem, p, int(p.stem.rsplit("_", 1)[1])) for p in paths]
    orig = {r["new_name"]: int(r["original"][4:8]) for r in csv.DictReader(open(THAI_ORDER))}
    out = [(p.stem, p, orig[p.stem.replace("thai_", "") + ".jpg"]) for p in paths]
    return sorted(out, key=lambda r: r[2])


def gt_boxes(split, group, stem, w, h):
    p = DATA / "labels" / split / group / f"{stem}.txt"
    rows = [l.split() for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    b = np.array([[float(v) for v in r[1:5]] for r in rows]).reshape(-1, 4)
    return np.c_[(b[:, 0] - b[:, 2] / 2) * w, (b[:, 1] - b[:, 3] / 2) * h, (b[:, 0] + b[:, 2] / 2) * w, (b[:, 1] + b[:, 3] / 2) * h]


def features(path, sift, width):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    s = width / w
    kp, d = sift.detectAndCompute(cv2.resize(im, (width, round(h * s))), None)
    return np.float32([k.pt for k in kp]) / s, d, (w, h)


def align(fa, fb, bf, min_inl):
    """Homography and partial affine mapping frame a -> frame b (full resolution), or None."""
    if fa[1] is None or fb[1] is None:
        return None
    m = [x for x, y in bf.knnMatch(fa[1], fb[1], k=2) if x.distance < 0.75 * y.distance]
    if len(m) < 8:
        return None
    pa, pb = fa[0][[x.queryIdx for x in m]], fb[0][[x.trainIdx for x in m]]
    H, mk = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0 * fa[2][0] / 1280)
    if H is None or mk.sum() < min_inl:
        return None
    A, _ = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0 * fa[2][0] / 1280)
    return H, A, int(mk.sum())


def project(boxes, H):
    if len(boxes) == 0:
        return boxes
    c = np.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [2, 3]], boxes[:, [0, 3]]], 1).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(c.astype(np.float64), H).reshape(-1, 4, 2)
    return np.c_[q.min(1), q.max(1)]


def link_ids(seg, link_iou, max_gap):
    """Give every GT box an identity: match to boxes of up to max_gap previous frames projected by homography."""
    nid, ids = 0, []
    for t, fr in enumerate(seg):
        cur = np.full(len(fr["gt"]), -1)
        free = np.ones(len(fr["gt"]), bool)
        taken = set()
        for g in range(1, max_gap + 1):
            if t - g < 0 or not free.any():
                break
            H = np.eye(3)
            for k in range(t - g, t):
                H = seg[k + 1]["H_prev"] @ H
            prev, pid = seg[t - g]["gt"], ids[t - g]
            ok = np.array([i not in taken for i in pid], bool)
            if g > 1:  # only identities that were not seen in the frames in between
                seen_between = set(np.concatenate(ids[t - g + 1 : t]).tolist())
                ok &= np.array([i not in seen_between for i in pid], bool)
            if not ok.any():
                continue
            m = iou(project(prev[ok], H), fr["gt"][free])
            r, c = linear_sum_assignment(-m)
            pidx, fidx = np.flatnonzero(ok), np.flatnonzero(free)
            for a, b in zip(r, c):
                if m[a, b] >= link_iou:
                    cur[fidx[b]] = pid[pidx[a]]
                    taken.add(pid[pidx[a]])
            free = cur < 0
        for i in np.flatnonzero(cur < 0):
            cur[i], nid = nid, nid + 1
        ids.append(cur)
    return ids


def make_tracker(tcfg, thr, kind="botsort"):
    """Same construction as VideoPipeline._tracker (botsort with given camera motion, or bytetrack without)."""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    t = {k: v for k, v in tcfg.items() if k not in ("type", "min_track_frames", "gmc_downscale", "edge_single")}
    args = IterableSimpleNamespace(tracker_type=kind, track_high_thresh=thr, new_track_thresh=thr, model="auto", **t)
    if kind == "bytetrack":
        return BYTETracker(args)
    tr = BOTSORT(args)
    tr.gmc = _GivenMotion()
    return tr


def run_tracker(seg, dets, thr, tcfg, kind="botsort"):
    tr, edge = make_tracker(tcfg, thr, kind), tcfg["edge_single"]
    seen, edge_ok, out = defaultdict(int), set(), []
    for t, fr in enumerate(seg):
        b, s = dets.get(fr["stem"], (np.zeros((0, 4)), np.zeros(0)))
        keep = s >= thr
        if hasattr(tr, "gmc"):
            tr.gmc.H = fr["A_prev"] if t else np.eye(2, 3)
        r = tr.update(_Dets(b[keep], s[keep]), np.zeros((8, 8, 3), np.uint8)).reshape(-1, 8)
        boxes, ids, sc = r[:, :4].astype(float), r[:, 4].astype(int), r[:, 5]
        for i in ids:
            seen[i] += 1
        if len(ids):
            side = np.sqrt(np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), 1))
            big = side >= edge["min_size_ratio"] * np.median(side)
            edge_ok.update(ids[big & (sc >= edge["min_score"])].tolist())
        out.append((boxes, ids))
    n2 = sum(v >= tcfg["min_track_frames"] for v in seen.values())
    counted = {i for i, v in seen.items() if v >= tcfg["min_track_frames"] or i in edge_ok}
    return out, n2, counted


def tree_level(gt_ids, gt_boxes_, hyp, counted, thr=0.5):
    """Per tree: a GT identity is found if some counted track overlaps it (IoU >= thr) on at least one frame
    (one-to-one per frame). Counted tracks overlapping no GT are extra; several counted tracks on one GT = double count."""
    g2h, h2g, life = defaultdict(set), defaultdict(set), defaultdict(int)
    for gi, gb, (hb, hi) in zip(gt_ids, gt_boxes_, hyp):
        for i in gi:
            life[i] += 1
        m = iou(gb, hb)
        if m.size:
            r, c = linear_sum_assignment(-m)
            for x, y in zip(r, c):
                if m[x, y] >= thr and hi[y] in counted:
                    g2h[gi[x]].add(hi[y])
                    h2g[hi[y]].add(gi[x])
    found = [g for g in life if g2h[g]]
    short = [g for g in life if life[g] <= 2]
    return dict(trees_found=len(found), trees_missed=len(life) - len(found),
                missed_seen_le2_frames=sum(1 for g in short if not g2h[g]), gt_seen_le2_frames=len(short),
                tracks_extra=sum(1 for h in counted if not h2g[h]), trees_double=sum(1 for g in found if len(g2h[g]) > 1),
                tracks_merged=sum(1 for h in counted if len(h2g[h]) > 1))


def load_dets(pred_json, method, iou_):
    raw = json.loads(Path(pred_json).read_text())
    fused = fuse_predictions(raw, method, iou_, 0.0, False)
    return {Path(im["file_name"]).stem: (np.array(im["boxes"]).reshape(-1, 4), np.array(im["scores"])) for im in fused["images"]}


def settings(args):
    """(name, {split: pred json}, {group kind: conf})."""
    out = []
    v = yaml.safe_load(open("detection/configs/deployment/video_v6_yolo.yaml"))["detector"]["postprocess"]
    p = Path("outputs/cpu_int8_v6/yolo/predictions")
    out.append(("app_int8_s42", {"val": p / "val.json", "test": p / "test.json"}, {"thai_lan": v["near"]["score_thr"], "youtube": v["far"]["score_thr"]}))
    sc = json.loads(Path("outputs/final_protocol_v6/yoloA_3seeds/scores.json").read_text())
    for r in sc["runs"]:
        d = Path("outputs/kaggle/p_yolo26n_v6_A/outputs/runs") / r["run"] / "predictions"
        out.append((f"fp32_{r['run'].rsplit('_', 1)[1]}", {"val": d / "val.json", "test": d / "test.json"},
                    {k: r["chosen"][k]["score_thr"] for k in ("thai_lan", "youtube")}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="outputs/analysis/tracking_eval")
    ap.add_argument("--link_iou", type=float, default=0.3, help="0.3: GT tree count of AAA levels off at <= 0.3 (0.5 splits trees)")
    ap.add_argument("--trackers", default="botsort,bytetrack")
    ap.add_argument("--max_gap", type=int, default=3)
    ap.add_argument("--min_inliers", type=int, default=30)
    ap.add_argument("--sift_width", type=int, default=1280)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tcfg = yaml.safe_load(open("detection/configs/deployment/video_pipeline.yaml"))["tracker"]
    sift, bf = cv2.SIFT_create(4000), cv2.BFMatcher()

    # ---- pseudo-GT identities ----
    segs = []
    for split, group in SEQS:
        fr_list = frames_of(split, group)
        cur, prev = [], None
        for stem, path, idx in fr_list:
            f = features(path, sift, args.sift_width)
            fr = dict(stem=stem, idx=idx, split=split, group=group, gt=gt_boxes(split, group, stem, *f[2]), size=f[2])
            al = align(prev[1], f, bf, args.min_inliers) if prev and idx - prev[0] <= 1 + (group != "thai_lan") * 100 else None
            if prev is None or al is None:
                if cur:
                    segs.append(cur)
                cur = []
                fr.update(H_prev=np.eye(3), A_prev=np.eye(2, 3), inl=0)
            else:
                fr.update(H_prev=al[0], A_prev=al[1], inl=al[2])
            cur.append(fr)
            prev = (idx, f)
        segs.append(cur)
        print(group, split, len(fr_list), "frames ->", sum(1 for s in segs if s[0]["group"] == group and s[0]["split"] == split), "segments", flush=True)

    seq_rows = []
    for k, seg in enumerate(segs):
        ids = link_ids(seg, args.link_iou, args.max_gap)
        for fr, i in zip(seg, ids):
            fr["gt_id"] = i
        sides = np.concatenate([np.sqrt(np.prod(f["gt"][:, 2:] - f["gt"][:, :2], 1)) for f in seg if len(f["gt"])] or [np.zeros(0)])
        shift = [np.linalg.norm(f["A_prev"][:, 2]) for f in seg[1:]]
        seg_name = f"{seg[0]['split']}_{seg[0]['group']}_{seg[0]['stem'].rsplit('_', 1)[1]}"
        for f in seg:
            f["seg"] = seg_name
        n_boxes = sum(len(f["gt"]) for f in seg)
        n_id = len(set(np.concatenate([f["gt_id"] for f in seg]).tolist())) if n_boxes else 0
        seq_rows.append(dict(segment=seg_name, split=seg[0]["split"], group=seg[0]["group"], frames=len(seg), gt_boxes=n_boxes,
                             gt_trees=n_id, boxes_per_tree=round(n_boxes / max(n_id, 1), 2),
                             median_inliers=float(np.median([f["inl"] for f in seg[1:]])) if len(seg) > 1 else 0,
                             median_shift_over_side=round(float(np.median(shift) / np.median(sides)), 2) if shift and len(sides) else None))
    with open(out / "gt_segments.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(seq_rows[0]))
        w.writeheader()
        w.writerows(seq_rows)
    segs = [s for s in segs if len(s) >= 2]

    # ---- tracker on saved detections ----
    rows = []
    for name, preds, thr in settings(args):
        dets = {}
        for split, pj in preds.items():
            dets[split] = load_dets(pj, "core_nms", 0.3)
        for seg, trk in [(sg, k) for sg in segs for k in args.trackers.split(",")]:
            kind = "thai_lan" if seg[0]["group"] == "thai_lan" else "youtube"
            hyp, n2, counted = run_tracker(seg, dets[seg[0]["split"]], thr[kind], tcfg, trk)
            napp = len(counted)
            m = all_metrics((f["gt_id"], f["gt"], h[1], h[0]) for f, h in zip(seg, hyp))
            m.update(tree_level([f["gt_id"] for f in seg], [f["gt"] for f in seg], hyp, counted))
            n_gt = m["gt_ids"]
            rows.append(dict(setting=name, tracker=trk, segment=seg[0]["seg"], split=seg[0]["split"], group=seg[0]["group"], frames=len(seg),
                             conf=thr[kind], gt_trees=n_gt, count_app=napp, count_min2=n2, count_err_app=napp - n_gt,
                             count_err_pct_app=round(100 * (napp - n_gt) / max(n_gt, 1), 1), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}))
            print(name, trk, seg[0]["seg"], f"HOTA {m['hota']:.3f} MOTA {m['mota']:.3f} IDF1 {m['idf1']:.3f} IDSW {m['idsw']} count {napp}/{n_gt}", flush=True)
    with open(out / "tracking_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- visual check of the pseudo-GT identities (first 4 frames of each segment, ids drawn) ----
    for seg in segs:
        tiles = []
        for fr in seg[:4]:
            im = cv2.imread(str(DATA / "images" / fr["split"] / fr["group"] / f"{fr['stem']}.jpg"))
            s = 960 / im.shape[1]
            im = cv2.resize(im, None, fx=s, fy=s)
            for b, i in zip(fr["gt"] * s, fr["gt_id"]):
                col = tuple(int(c) for c in np.random.default_rng(int(i)).integers(60, 255, 3))
                cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), col, 2)
                cv2.putText(im, str(i), (int(b[0]) + 3, int(b[1]) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            cv2.putText(im, fr["stem"], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(im)
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        grid = np.vstack([np.hstack(tiles[i : i + 2]) if i + 1 < len(tiles) else np.hstack([tiles[i], np.zeros_like(tiles[i])]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(out / f"gt_ids_{seg[0]['seg']}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("written", out)


if __name__ == "__main__":
    main()
