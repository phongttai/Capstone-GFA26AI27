import sys, csv
from pathlib import Path
import cv2, numpy as np

IMG = Path(r"D:\KLTN\New folder\New folder\youtube_1\images\Images_BBB")
LBL = Path(r"D:\KLTN\New folder\New folder\youtube_1\label\label_images_BBB")
REF = int(sys.argv[1]) if len(sys.argv) > 1 else 39
OUT = Path(__file__).parent / "bbb_fill"
for sub in ("labels", "overlay"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
name = lambda k: f"coconut_{k:05d}"
frames = sorted(int(p.stem.split("_")[1]) for p in IMG.glob("*.jpg"))


def read(p, w, h):
    b = []
    for ln in p.read_text().split("\n"):
        v = ln.split()
        if len(v) == 5:
            _, x, y, bw, bh = map(float, v)
            b.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return np.array(b).reshape(-1, 4)


def iou_ios(a, B):
    if len(B) == 0:
        return np.zeros(1), np.zeros(1)
    ix = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1]); ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (aa + ab - inter), inter / np.minimum(aa, ab)


sift = cv2.SIFT_create(4000); bf = cv2.BFMatcher()
cache = {}
def feats(k):
    if k not in cache:
        im = cv2.imread(str(IMG / f"{name(k)}.jpg"))
        cache[k] = (im,) + sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None)
    return cache[k]

def homog(a, b):
    _, ka, da = feats(a); _, kb, db = feats(b)
    m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
    H, mask = cv2.findHomography(np.float32([ka[x.queryIdx].pt for x in m]),
                                 np.float32([kb[x.trainIdx].pt for x in m]), cv2.RANSAC, 4.0)
    return H, int(mask.sum())

im0 = feats(REF)[0]; h0, w0 = im0.shape[:2]
ref_b = read(LBL / f"{name(REF)}.txt", w0, h0)
H = {REF: np.eye(3)}; inl = {REF: 0}
for step in (1, -1):
    k = REF
    while k + step in frames:
        Hs, n = homog(k, k + step)
        H[k + step] = Hs @ H[k]; inl[k + step] = n
        k += step

rows = []
for k in frames:
    if k == REF:
        continue
    im = feats(k)[0]; h, w = im.shape[:2]
    gt = read(LBL / f"{name(k)}.txt", w, h)
    proj = []
    for bx in ref_b:
        c = np.float32([[bx[0], bx[1]], [bx[2], bx[1]], [bx[2], bx[3]], [bx[0], bx[3]]]).reshape(-1, 1, 2)
        p = cv2.perspectiveTransform(c, H[k]).reshape(-1, 2)
        t = np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
        io, _ = iou_ios(t, gt)
        if io.max() >= 0.3:
            proj.append((t, gt[io.argmax()] - t))
    P = np.array([(t[:2] + t[2:]) / 2 for t, _ in proj]).reshape(-1, 2); D = np.array([d for _, d in proj]).reshape(-1, 4)

    def correct(t, skip=None):
        if len(P) < 5:
            return t
        dist = np.linalg.norm(P - (t[:2] + t[2:]) / 2, axis=1)
        if skip is not None:
            dist[skip] = np.inf
        return t + np.median(D[np.argsort(dist)[:5]], axis=0)

    loo = [(iou_ios(t, (t + d)[None])[0][0], iou_ios(correct(t, i), (t + d)[None])[0][0]) for i, (t, d) in enumerate(proj)]
    add, ious = [], []
    for bx in ref_b:
        c = np.float32([[bx[0], bx[1]], [bx[2], bx[1]], [bx[2], bx[3]], [bx[0], bx[3]]]).reshape(-1, 1, 2)
        p = cv2.perspectiveTransform(c, H[k]).reshape(-1, 2)
        t = correct(np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]))
        cl = np.array([max(t[0], 0), max(t[1], 0), min(t[2], w), min(t[3], h)])
        if cl[2] <= cl[0] or cl[3] <= cl[1]:
            continue
        if (cl[2] - cl[0]) * (cl[3] - cl[1]) < 0.5 * (t[2] - t[0]) * (t[3] - t[1]):
            continue
        io, isf = iou_ios(cl, gt)
        if io.max() >= 0.5:
            ious.append(io.max())
        if io.max() >= 0.15 or isf.max() >= 0.3:
            continue
        if add and iou_ios(cl, np.array(add))[0].max() >= 0.15:
            continue
        add.append(cl)
    old = [l for l in (LBL / f"{name(k)}.txt").read_text().split("\n") if l.strip()]
    new = [f"0 {(b[0]+b[2])/2/w:.6f} {(b[1]+b[3])/2/h:.6f} {(b[2]-b[0])/w:.6f} {(b[3]-b[1])/h:.6f}" for b in add]
    (OUT / "labels" / f"{name(k)}.txt").write_text("\n".join(old + new) + "\n")
    ov = im.copy()
    for b in gt.astype(int): cv2.rectangle(ov, tuple(b[:2]), tuple(b[2:]), (255, 0, 255), 2)
    for b in np.array(add).reshape(-1, 4).astype(int): cv2.rectangle(ov, tuple(b[:2]), tuple(b[2:]), (255, 255, 0), 2)
    cv2.imwrite(str(OUT / "overlay" / f"{name(k)}.jpg"), ov)
    lo = np.array(loo).reshape(-1, 2)
    rows.append([name(k), inl[k], len(gt), len(add), len(gt) + len(add), round(float(np.median(lo[:, 0])), 3), round(float(np.median(lo[:, 1])), 3),
                 round(float(np.median(ious)), 3) if ious else ""])
    print(rows[-1], flush=True)

with open(OUT / "summary.csv", "w", newline="") as f:
    csv.writer(f).writerows([["frame", "inliers_to_neighbour", "gt_before", "added", "gt_after", "loo_iou_raw", "loo_iou_corrected", "median_iou_matched"]] + rows)
print("ref", name(REF), "boxes", len(ref_b), "| added total", sum(r[3] for r in rows))
