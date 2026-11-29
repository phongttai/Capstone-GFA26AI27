import sys
from pathlib import Path

import cv2
import numpy as np

img_dir, lab_dir, out, weights = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
MIN_VISIBLE, IOU_MAX, IOS_MAX, MODEL_SCORE = 0.5, 0.3, 0.5, 0.25

sys.path.insert(0, "D:/KLTN_Code/coconut_detection")
from detection.inference.fusion import count                       # noqa: E402
from detection.inference.predict import predict_frame              # noqa: E402
from detection.models.yolo26 import YoloPredictor, load_yolo       # noqa: E402

model = YoloPredictor(load_yolo(weights), 1024, 0.01, 300, 0)
model.clahe = {"clip_limit": 2.0, "tile_grid": 8}


def model_boxes(bgr):
    b, s = predict_frame(model, np.ascontiguousarray(bgr[:, :, ::-1]), {"size": 640, "overlap": 0.3})
    _, pb, ps = count(b, s, bgr.shape[1], bgr.shape[0], MODEL_SCORE, "wbf", 0.3)
    return pb
(out / "labels").mkdir(parents=True, exist_ok=True)
(out / "viz").mkdir(parents=True, exist_ok=True)
sift = cv2.SIFT_create(4000)
matcher = cv2.BFMatcher()


def read_yolo(path, W, H):
    b = np.loadtxt(path, ndmin=2).reshape(-1, 5)[:, 1:] if path.stat().st_size else np.zeros((0, 4))
    x, y, w, h = b.T * [[W], [H], [W], [H]]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)


def homography(a, b):
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in matcher.knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
    H, inl = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]),
                                np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 3.0)
    return H, int(inl.sum()), len(good)


def at_edge(b, W, Hh, px=3):
    return b[0] <= px or b[1] <= px or b[2] >= W - px or b[3] >= Hh - px


def warp(boxes, H, W, Hh):
    out = []
    for x1, y1, x2, y2 in boxes:
        c = cv2.perspectiveTransform(np.float32([[[(x1 + x2) / 2, (y1 + y2) / 2]]]), H)[0, 0]
        s = np.sqrt(abs(np.linalg.det(H[:2, :2])))
        w, h = (x2 - x1) * s, (y2 - y1) * s
        b = np.array([c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2])
        cb = np.clip(b, 0, [W, Hh, W, Hh])
        if at_edge([x1, y1, x2, y2], W, Hh) and not at_edge(b, W, Hh):
            continue
        if (cb[2] - cb[0]) * (cb[3] - cb[1]) >= MIN_VISIBLE * w * h:
            out.append(cb)
    return np.array(out).reshape(-1, 4)


def covered(b, gt):
    if not len(gt):
        return False
    ix = np.clip(np.minimum(b[2], gt[:, 2]) - np.maximum(b[0], gt[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], gt[:, 3]) - np.maximum(b[1], gt[:, 1]), 0, None)
    inter = ix * iy
    a, ag = (b[2] - b[0]) * (b[3] - b[1]), (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    return (inter / (a + ag - inter)).max() >= IOU_MAX or (inter / np.minimum(a, ag)).max() >= IOS_MAX


frames = sorted(img_dir.glob("*.jpg"))
prev = cv2.imread(str(frames[0]))
Hh, W = prev.shape[:2]
done = read_yolo(lab_dir / f"{frames[0].stem}.txt", W, Hh)
for f in frames[1:]:
    cur = cv2.imread(str(f))
    H, inliers, matches = homography(prev, cur)
    human = read_yolo(lab_dir / f"{f.stem}.txt", W, Hh)
    added = [b for b in warp(done, H, W, Hh) if not covered(b, human)]
    kept = []
    for b in added:
        if not covered(b, np.array(kept).reshape(-1, 4)):
            kept.append(b)
    added = np.array(kept).reshape(-1, 4)
    found = []
    for b in model_boxes(cur):
        if not covered(b, np.concatenate([human, added, np.array(found).reshape(-1, 4)])):
            found.append(b)
    found = np.array(found).reshape(-1, 4)
    done = np.concatenate([human, added, found])
    with open(out / "labels" / f"{f.stem}.txt", "w") as fh:
        for x1, y1, x2, y2 in done:
            fh.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / Hh:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / Hh:.6f}\n")
    viz = cur.copy()
    for bs, col in ((human, (255, 0, 255)), (added, (255, 255, 0)), (found, (0, 165, 255))):
        for b in bs:
            cv2.rectangle(viz, tuple(int(v) for v in b[:2]), tuple(int(v) for v in b[2:]), col, 3)
    cv2.imwrite(str(out / "viz" / f"{f.stem}.jpg"), viz, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f.stem, f"human={len(human)} carried={len(added)} model={len(found)} total={len(done)} "
          f"inliers={inliers}/{matches}")
    prev = cur
