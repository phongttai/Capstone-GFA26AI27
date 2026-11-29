import csv
import sys
from pathlib import Path

import cv2
import numpy as np

img_dir, lab_dir, out, weights = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
MIN_VISIBLE, IOU_MAX, IOS_MAX, MODEL_SCORE = 0.5, 0.15, 0.3, 0.3
MIN_INLIERS, MIN_INLIER_RATIO = 200, 0.6
ASPECT, MIN_AREA = (0.5, 2.0), 0.35

sys.path.insert(0, "D:/KLTN_Code/coconut_detection")
from detection.inference.fusion import count                       # noqa: E402
from detection.inference.predict import predict_frame              # noqa: E402
from detection.models.yolo26 import YoloPredictor, load_yolo       # noqa: E402

model = YoloPredictor(load_yolo(weights), 1024, 0.01, 300, 0)
model.clahe = {"clip_limit": 2.0, "tile_grid": 8}
sift, matcher = cv2.SIFT_create(4000), cv2.BFMatcher()
(out / "labels").mkdir(parents=True, exist_ok=True)
(out / "viz").mkdir(parents=True, exist_ok=True)


def read_yolo(path, W, H):
    b = np.loadtxt(path, ndmin=2).reshape(-1, 5)[:, 1:] if path.exists() and path.stat().st_size else np.zeros((0, 4))
    x, y, w, h = b.T * [[W], [H], [W], [H]]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)


def at_edge(b, W, H, px=3):
    return b[0] <= px or b[1] <= px or b[2] >= W - px or b[3] >= H - px


def covered(b, boxes):
    if not len(boxes):
        return False
    ix = np.clip(np.minimum(b[2], boxes[:, 2]) - np.maximum(b[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], boxes[:, 3]) - np.maximum(b[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    a, ab = (b[2] - b[0]) * (b[3] - b[1]), (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return (inter / (a + ab - inter)).max() >= IOU_MAX or (inter / np.minimum(a, ab)).max() >= IOS_MAX


def homography(a, b):
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in matcher.knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None, 0, len(good)
    H, inl = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]),
                                np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 3.0)
    n = int(inl.sum()) if inl is not None else 0
    return (H if n >= MIN_INLIERS and n >= MIN_INLIER_RATIO * len(good) else None), n, len(good)


def warp(boxes, H, W, Hh):
    res = []
    s = np.sqrt(abs(np.linalg.det(H[:2, :2])))
    for x1, y1, x2, y2 in boxes:
        c = cv2.perspectiveTransform(np.float32([[[(x1 + x2) / 2, (y1 + y2) / 2]]]), H)[0, 0]
        w, h = (x2 - x1) * s, (y2 - y1) * s
        b = np.array([c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2])
        if at_edge([x1, y1, x2, y2], W, Hh) and not at_edge(b, W, Hh):
            continue
        cb = np.clip(b, 0, [W, Hh, W, Hh])
        if (cb[2] - cb[0]) * (cb[3] - cb[1]) >= MIN_VISIBLE * w * h:
            res.append(cb)
    return np.array(res).reshape(-1, 4)


def model_boxes(bgr):
    b, s = predict_frame(model, np.ascontiguousarray(bgr[:, :, ::-1]), {"size": 640, "overlap": 0.3})
    return count(b, s, bgr.shape[1], bgr.shape[0], MODEL_SCORE, "wbf", 0.3)[1]


def crown_shaped(boxes, W, H, ref_area):
    keep = []
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        if at_edge([x1, y1, x2, y2], W, H) or (
                ASPECT[0] <= w / h <= ASPECT[1] and w * h >= MIN_AREA * ref_area):
            keep.append([x1, y1, x2, y2])
    return np.array(keep).reshape(-1, 4)


def add_new(cands, existing):
    new = []
    for b in cands:
        if not covered(b, np.concatenate([existing, np.array(new).reshape(-1, 4)])):
            new.append(b)
    return np.array(new).reshape(-1, 4)


rows, prev, done = [], None, None
for f in sorted(img_dir.glob("*.jpg")):
    cur = cv2.imread(str(f))
    Hh, W = cur.shape[:2]
    human = read_yolo(lab_dir / f"{f.stem}.txt", W, Hh)
    ref = np.median((human[:, 2] - human[:, 0]) * (human[:, 3] - human[:, 1])) if len(human) else 0
    carried, inl, matches = np.zeros((0, 4)), 0, 0
    if prev is not None:
        H, inl, matches = homography(prev, cur)
        if H is not None:
            carried = add_new(crown_shaped(warp(done, H, W, Hh), W, Hh, ref), human)
    base = np.concatenate([human, carried])
    found = add_new(crown_shaped(model_boxes(cur), W, Hh, ref), base)
    done = np.concatenate([base, found])
    with open(out / "labels" / f"{f.stem}.txt", "w") as fh:
        for x1, y1, x2, y2 in done:
            fh.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / Hh:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / Hh:.6f}\n")
    viz = cur.copy()
    for bs, col in ((human, (255, 0, 255)), (carried, (255, 255, 0)), (found, (0, 165, 255))):
        for b in bs:
            cv2.rectangle(viz, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), col, max(2, W // 640))
    cv2.imwrite(str(out / "viz" / f"{f.stem}.jpg"), viz, [cv2.IMWRITE_JPEG_QUALITY, 85])
    rows.append(dict(image=f.name, human=len(human), carried=len(carried), model=len(found), total=len(done),
                     inliers=inl, matches=matches))
    print(rows[-1], flush=True)
    prev = cur

with open(out / "summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
