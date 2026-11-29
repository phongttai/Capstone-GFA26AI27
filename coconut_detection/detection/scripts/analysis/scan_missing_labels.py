import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.entry import enter_project  # noqa: E402

enter_project()

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from detection.inference.fusion import count  # noqa: E402
from detection.inference.predict import predict_frame, read_rgb  # noqa: E402
from detection.models.yolo26 import YoloPredictor, load_yolo  # noqa: E402

SCORE, IOU_GT, IOS_GT, STRONG_SCORE, STRONG_IOS = 0.3, 0.3, 0.6, 0.5, 0.3
YOUTUBE = {"size": 640, "overlap": 0.3}
TILES = {
    "thai_lan": {"size": 1024, "cut": 2048, "overlap": 0.4},
    "chinese": None,
    **{f"Images_{g}": YOUTUBE for g in ("1", "4", "5", "7", "AAA", "BBB", "CCC", "EEE")},
}


def gt_boxes(lab: Path, W: int, H: int) -> np.ndarray:
    b = (
        np.loadtxt(lab, ndmin=2).reshape(-1, 5)[:, 1:]
        if lab.exists() and lab.stat().st_size
        else np.zeros((0, 4))
    )
    x, y, w, h = b.T * [[W], [H], [W], [H]]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)


def overlap(box: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ix = np.clip(np.minimum(box[2], gt[:, 2]) - np.maximum(box[0], gt[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], gt[:, 3]) - np.maximum(box[1], gt[:, 1]), 0, None)
    inter, a = ix * iy, (box[2] - box[0]) * (box[3] - box[1])
    return inter / (a + (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) - inter), inter / a


def box_problems(gt: np.ndarray, W: int, H: int) -> tuple[int, int, int, set[int]]:
    if not len(gt):
        return 0, 0, 0, set()
    w, h = gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]
    med = np.median(w * h)
    edge = (gt[:, 0] <= 3) | (gt[:, 1] <= 3) | (gt[:, 2] >= W - 3) | (gt[:, 3] >= H - 3)
    thin = ~edge & ((w / h < 0.5) | (w / h > 2))
    tiny = ~edge & (w * h < med / 4)
    bad, dup = set(np.flatnonzero(thin | tiny).tolist()), 0
    for i in range(len(gt) - 1):
        for j in np.flatnonzero(overlap(gt[i], gt[i + 1 :])[0] >= 0.5) + i + 1:
            dup += 1
            bad |= {i, int(j)}
    return dup, int(thin.sum()), int(tiny.sum()), bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", default="D:/KLTN/UAV/dataset_v4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", nargs="*", default=list(TILES))
    ap.add_argument(
        "--limit", type=int, default=None, help="frames per group and split, for a quick try"
    )
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    p = YoloPredictor(load_yolo(a.weights), 1024, 0.01, 300, 0)
    p.clahe = {"clip_limit": 2.0, "tile_grid": 8}
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in a.groups:
        for split in ("val", "test", "train"):
            d = root / "images" / split / g
            for img in sorted(d.iterdir())[: a.limit] if d.exists() else []:
                rgb = read_rgb(img)
                H, W = rgb.shape[:2]
                gt = gt_boxes(root / "labels" / split / g / f"{img.stem}.txt", W, H)
                b, s = predict_frame(p, rgb, TILES[g])
                _, pb, ps = count(b, s, W, H, SCORE, "wbf", 0.3)
                cand, strong = [], 0
                for box, sc in zip(pb, ps):
                    iou, ios = overlap(box, gt) if len(gt) else (np.zeros(1), np.zeros(1))
                    if iou.max() < IOU_GT and ios.max() < IOS_GT:
                        cand.append((box, sc))
                        strong += sc >= STRONG_SCORE and ios.max() < STRONG_IOS
                dup, thin, tiny, bad = box_problems(gt, W, H)
                rows.append(
                    dict(
                        group=g,
                        split=split,
                        image=img.name,
                        gt=len(gt),
                        pred=len(pb),
                        candidates=len(cand),
                        strong=int(strong),
                        duplicates=dup,
                        thin=thin,
                        tiny=tiny,
                        cand_scores=" ".join(f"{c[1]:.2f}" for c in cand),
                    )
                )
                if cand or bad:
                    im = Image.fromarray(rgb)
                    dr, lw = ImageDraw.Draw(im), max(2, W // 640)
                    for i, box in enumerate(gt):
                        dr.rectangle(
                            box.tolist(),
                            outline=(255, 140, 0) if i in bad else (255, 0, 255),
                            width=lw,
                        )
                    for box, _ in cand:
                        dr.rectangle(box.tolist(), outline=(0, 255, 255), width=lw + 1)
                    im.thumbnail((1600, 1600))
                    (out / g / split).mkdir(parents=True, exist_ok=True)
                    im.save(out / g / split / f"{img.stem}.jpg", quality=85)
                if len(rows) % 25 == 0:
                    print(f"{g} {split}: {len(rows)} frames", flush=True)
                    save(rows, out)
    save(rows, out)
    print(f"done: {len(rows)} frames", flush=True)


def save(rows: list[dict], out: Path) -> None:
    with open(out / "label_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
