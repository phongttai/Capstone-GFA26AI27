import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rows, imgs = [], []
for split in ("train", "val", "test"):
    for lab in (root / "labels" / split).rglob("*.txt"):
        group = lab.parent.name
        img = next((p for p in (root / "images" / split / group).glob(lab.stem + ".*")), None)
        if img is None:
            continue
        W, H = Image.open(img).size
        b = np.loadtxt(lab, ndmin=2)
        if b.size == 0:
            imgs.append(dict(group=group, n=0, max_iou=0, edge=0))
            continue
        x, y, w, h = b[:, 1] * W, b[:, 2] * H, b[:, 3] * W, b[:, 4] * H
        x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        ix = np.clip(np.minimum(x2[:, None], x2) - np.maximum(x1[:, None], x1), 0, None)
        iy = np.clip(np.minimum(y2[:, None], y2) - np.maximum(y1[:, None], y1), 0, None)
        inter = ix * iy
        iou = inter / (w * h + (w * h)[:, None] - inter)
        np.fill_diagonal(iou, 0)
        edge = (x1 <= 1) | (y1 <= 1) | (x2 >= W - 1) | (y2 >= H - 1)
        for i in range(len(b)):
            rows.append(
                dict(
                    group=group,
                    side_px=np.sqrt(w[i] * h[i]),
                    side_rel=np.sqrt(w[i] * h[i] / (W * H)),
                    aspect=w[i] / h[i],
                    max_iou=iou[i].max(),
                    edge=edge[i],
                )
            )
        imgs.append(dict(group=group, W=W, H=H, n=len(b)))

df, di = pd.DataFrame(rows), pd.DataFrame(imgs)
order = (
    ["thai_lan"]
    + sorted(g for g in df.group.unique() if g not in ("thai_lan", "chinese"))
    + ["chinese"]
)
q = lambda s: f"{s.quantile(0.1):.2f}/{s.median():.2f}/{s.quantile(0.9):.2f}"
tab = pd.DataFrame(
    [
        dict(
            group=g,
            images=int((di.group == g).sum()),
            img_size=f"{int(di[di.group == g].W.median())}x{int(di[di.group == g].H.median())}",
            boxes_per_img=round(di[di.group == g].n.mean(), 1),
            side_px_p10_med_p90=q(df[df.group == g].side_px).replace(".00", ""),
            side_rel_p10_med_p90=q(df[df.group == g].side_rel),
            aspect_p10_med_p90=q(df[df.group == g].aspect),
            pct_overlap_iou_gt_0_3=round(100 * (df[df.group == g].max_iou > 0.3).mean(), 1),
            pct_touch_edge=round(100 * df[df.group == g].edge.mean(), 1),
        )
        for g in order
    ]
)
tab.to_csv(out / "box_stats_by_source.csv", index=False)
print(tab.to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, col, title in zip(
    ax,
    ("side_rel", "aspect", "max_iou"),
    ("box side / image side (sqrt area)", "aspect w/h", "max IoU with another GT box"),
):
    a.boxplot([df[df.group == g][col] for g in order], showfliers=False)
    a.set_xticks(range(1, len(order) + 1), order, rotation=45, ha="right")
    a.set_title(title)
    a.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(out / "box_stats_by_source.png", dpi=150)
