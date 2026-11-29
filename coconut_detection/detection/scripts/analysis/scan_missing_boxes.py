import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.entry import enter_project  # noqa: E402

enter_project()
from detection.inference.fusion import count
from detection.inference.predict import predict_frame, read_rgb
from detection.models.yolo26 import YoloPredictor, load_yolo

weights, raw, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
SCORE, IOU_GT, IOS_GT = 0.3, 0.3, 0.6
p = YoloPredictor(load_yolo(weights), 1024, 0.01, 300, 0)
p.clahe = {"clip_limit": 2.0, "tile_grid": 8}
tiles = {"size": 640, "overlap": 0.3}


def gt_boxes(lab: Path, W: int, H: int) -> np.ndarray:
    b = np.loadtxt(lab, ndmin=2).reshape(-1, 5)[:, 1:] if lab.stat().st_size else np.zeros((0, 4))
    x, y, w, h = b.T * [[W], [H], [W], [H]]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)


rows = []
for img_dir in sorted((raw / "images").iterdir()):
    g = img_dir.name
    lab_dir = raw / "label" / ("label_images_" + g.split("_", 1)[1])
    (out / g).mkdir(parents=True, exist_ok=True)
    for img in sorted(img_dir.iterdir()):
        rgb = read_rgb(img)
        H, W = rgb.shape[:2]
        gt = gt_boxes(lab_dir / f"{img.stem}.txt", W, H)
        b, s = predict_frame(p, rgb, tiles)
        _, pb, ps = count(b, s, W, H, SCORE, "wbf", 0.3)
        cand = []
        for k, (box, sc) in enumerate(zip(pb, ps)):
            if len(gt):
                ix = np.clip(np.minimum(box[2], gt[:, 2]) - np.maximum(box[0], gt[:, 0]), 0, None)
                iy = np.clip(np.minimum(box[3], gt[:, 3]) - np.maximum(box[1], gt[:, 1]), 0, None)
                inter = ix * iy
                a = (box[2] - box[0]) * (box[3] - box[1])
                iou = inter / (a + (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) - inter)
                if iou.max() >= IOU_GT or (inter / a).max() >= IOS_GT:
                    continue
            cand.append((box, sc))
        rows.append(
            dict(
                group=g,
                image=img.name,
                gt=len(gt),
                pred=len(pb),
                candidates=len(cand),
                cand_scores=" ".join(f"{c[1]:.2f}" for c in cand),
            )
        )
        if cand:
            im = Image.fromarray(rgb)
            d = ImageDraw.Draw(im)
            lw = max(2, W // 640)
            for x1, y1, x2, y2 in gt:
                d.rectangle([x1, y1, x2, y2], outline=(255, 0, 255), width=lw)
            for i, (box, sc) in enumerate(cand):
                d.rectangle(box.tolist(), outline=(0, 255, 255), width=lw + 1)
                d.text((box[0] + 4, box[1] + 4), f"{i}:{sc:.2f}", fill=(0, 255, 255))
            im.save(out / g / f"{img.stem}.jpg", quality=85)
        print(g, img.name, len(gt), len(pb), len(cand), flush=True)

with open(out / "missing_candidates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
