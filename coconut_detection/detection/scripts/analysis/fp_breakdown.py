import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from detection.evaluation.metrics import gt_boxes  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402

KINDS = ("duplicate", "edge", "near_free", "near_tp", "other")
DRAW = {
    "gt": (200, 70, 160),
    "tp": (80, 200, 80),
    "duplicate": (48, 114, 244),
    "edge": (200, 200, 200),
    "near_free": (0, 215, 255),
    "near_tp": (180, 0, 255),
    "other": (255, 255, 0),
}


def iou_ios(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    aa, ab = (a[:, 2:] - a[:, :2]).prod(-1), (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (aa[:, None] + ab[None] - inter), inter / np.minimum(aa[:, None], ab[None])


def match(b: np.ndarray, s: np.ndarray, gt: np.ndarray, thr: float = 0.5):
    order, pm, gm = np.argsort(-s), np.full(len(b), -1), np.zeros(len(gt), bool)
    if len(b) and len(gt):
        iou = iou_ios(b, gt)[0]
        for i in order:
            row = np.where(gm, -1.0, iou[i])
            j = int(row.argmax())
            if row[j] >= thr:
                pm[i], gm[j] = j, True
    return pm, gm


def classify(b, pm, gm, gt, w, h):
    tp = b[pm >= 0]
    kinds = []
    ios_tp = iou_ios(b, tp)[1] if len(tp) else np.zeros((len(b), 0))
    iou_gt = iou_ios(b, gt)[0] if len(gt) else np.zeros((len(b), 0))
    for i, x in enumerate(b):
        if pm[i] >= 0:
            kinds.append("tp")
            continue
        if ios_tp.shape[1] and ios_tp[i].max() > 0.6:
            kinds.append("duplicate")
        elif min(x[0], x[1], w - x[2], h - x[3]) <= 4:
            kinds.append("edge")
        elif iou_gt.shape[1] and (iou_gt[i][~gm] >= 0.1).any():
            kinds.append("near_free")
        elif iou_gt.shape[1] and iou_gt[i].max() >= 0.1:
            kinds.append("near_tp")
        else:
            kinds.append("other")
    return kinds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sets",
        nargs="+",
        required=True,
        help="label=repredict root (with report_rescore_by_view/)",
    )
    ap.add_argument("--gt", required=True)
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--group", default="Images_AAA")
    ap.add_argument("--view", default="far")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    coco = json.loads((Path(a.gt) / f"{a.split}.json").read_text(encoding="utf-8"))
    gts = gt_boxes(coco)
    ims = {im["file_name"]: im for im in coco["images"] if f"/{a.group}/" in im["file_name"]}
    rows, summary = [], []
    for spec in a.sets:
        label, root = spec.split("=", 1)
        root = Path(root)
        rule = [
            r
            for r in csv.DictReader(
                open(root / "report_rescore_by_view" / "rescore_by_view.csv", encoding="utf-8")
            )
            if r["rule"] == "f1/view" and r["split"] == a.split and r["view"] == a.view
        ]
        for r in rule:
            run = next(root.glob(f"*_{r['run']}"))
            st = (r["method"], float(r["iou"]), float(r["edge_margin"]), r["frame_rule"] == "True")
            conf = float(r["conf"])
            fused = fuse_predictions(load_predictions(run / "predictions" / f"{a.split}.json"), *st)
            cnt = {k: 0 for k in (*KINDS, "tp", "fn", "gt")}
            crops, fdir = [], out / f"frames_{label.replace(' ', '')}_{r['run']}"
            fdir.mkdir(exist_ok=True)
            for p in fused["images"]:
                if p["file_name"] not in ims:
                    continue
                im, gt = ims[p["file_name"]], gts[p["file_name"]]
                s = np.asarray(p["scores"], dtype=np.float64)
                b = np.asarray(p["boxes"], dtype=np.float64).reshape(-1, 4)[s >= conf]
                s = s[s >= conf]
                pm, gm = match(b, s, gt)
                kinds = classify(b, pm, gm, gt, im["width"], im["height"])
                cnt["gt"] += len(gt)
                cnt["fn"] += int((~gm).sum())
                for k in kinds:
                    cnt[k] += 1
                stem = Path(p["file_name"]).stem
                for x, sc, k in zip(b, s, kinds):
                    if k != "tp":
                        rows.append(
                            {
                                "set": label,
                                "seed": r["run"],
                                "file": stem,
                                "kind": k,
                                "score": round(float(sc), 3),
                                "x1": round(x[0]),
                                "y1": round(x[1]),
                                "x2": round(x[2]),
                                "y2": round(x[3]),
                            }
                        )
                for x in gt[~gm]:
                    rows.append(
                        {
                            "set": label,
                            "seed": r["run"],
                            "file": stem,
                            "kind": "fn",
                            "score": "",
                            "x1": round(x[0]),
                            "y1": round(x[1]),
                            "x2": round(x[2]),
                            "y2": round(x[3]),
                        }
                    )
                if r["run"] != "s42":
                    continue
                img = cv2.imread(str(Path(a.image_root) / p["file_name"]))
                vis = img.copy()
                for x in gt:
                    cv2.rectangle(
                        vis, tuple(map(int, x[:2])), tuple(map(int, x[2:])), DRAW["gt"], 1
                    )
                for x, sc, k in zip(b, s, kinds):
                    cv2.rectangle(
                        vis,
                        tuple(map(int, x[:2])),
                        tuple(map(int, x[2:])),
                        DRAW[k],
                        3 if k != "tp" else 1,
                    )
                    if k in ("near_tp", "other"):
                        x1, y1, x2, y2 = map(int, x)
                        pw, ph = (x2 - x1) // 2, (y2 - y1) // 2
                        c = vis[max(0, y1 - ph) : y2 + ph, max(0, x1 - pw) : x2 + pw]
                        c = cv2.resize(c, (220, 220))
                        cv2.putText(
                            c,
                            f"{k} {sc:.2f}",
                            (4, 16),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            2,
                        )
                        cv2.putText(
                            c,
                            stem[-5:],
                            (4, 212),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 255, 255),
                            1,
                        )
                        crops.append((sc, c))
                cv2.imwrite(str(fdir / f"{stem}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
            n = len([f for f in ims])
            summary.append(
                {
                    "set": label,
                    "seed": r["run"],
                    "conf": conf,
                    "setting": " ".join(map(str, st)),
                    "images": n,
                    **cnt,
                    **{f"{k}_per_img": round(cnt[k] / n, 2) for k in (*KINDS, "fn")},
                }
            )
            if crops:
                crops = [c for _, c in sorted(crops, key=lambda t: -t[0])][:120]
                cols = 10
                crops += [np.zeros_like(crops[0])] * (-len(crops) % cols)
                sheet = np.vstack(
                    [np.hstack(crops[i : i + cols]) for i in range(0, len(crops), cols)]
                )
                cv2.imwrite(
                    str(out / f"crops_{label.replace(' ', '')}_{r['run']}.jpg"),
                    sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 85],
                )
            print(label, r["run"], {k: cnt[k] for k in cnt})

    for name, data in (("fp_breakdown.csv", rows), ("fp_summary.csv", summary)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    labels = list(dict.fromkeys(s["set"] for s in summary))
    cats = (*KINDS, "fn")
    colors = {
        "duplicate": "#f47230",
        "edge": "#9c9c9c",
        "near_free": "#00b894",
        "near_tp": "#8e44ad",
        "other": "#257de0",
        "fn": "#191919",
    }
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x, wd = np.arange(len(cats)), 0.8 / len(labels)
    for i, lab in enumerate(labels):
        v = [[s[f"{c}_per_img"] for s in summary if s["set"] == lab] for c in cats]
        xs = x + (i - (len(labels) - 1) / 2) * wd
        ax.bar(
            xs,
            [np.mean(q) for q in v],
            wd * 0.92,
            color=[colors[c] for c in cats],
            alpha=1.0 if i else 0.55,
            edgecolor="#191919",
            linewidth=0.6,
            label=lab,
        )
        for xi, q in zip(xs, v):
            ax.plot([xi] * len(q), q, "o", ms=4, color="#191919", mfc="white", mew=1, zorder=3)
            ax.annotate(
                f"{np.mean(q):.1f}",
                (xi, np.mean(q)),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#191919",
            )
    ax.set_xticks(
        x,
        [
            "FP duplicate\n(IoS>0.6 w/ TP)",
            "FP frame edge",
            "FP on missed GT\n(misplaced box)",
            "FP extra box on\ncounted GT",
            "FP other\n(no GT near)",
            "FN (missed GT)",
        ],
        fontsize=8,
    )
    ax.set_ylabel("boxes per image", fontsize=9)
    ax.grid(axis="y", color="#e7e7e7", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(
        fontsize=8,
        frameon=False,
        title="lighter = " + labels[0] + ", solid = " + " / ".join(labels[1:]),
        title_fontsize=8,
    )
    gt_mean = np.mean([s["gt"] / s["images"] for s in summary])
    fig.suptitle(
        f"{a.split} {a.group}: error kinds, rule F1 + conf per view chosen on val; mean of seeds (dots = seeds); "
        f"GT {gt_mean:.1f} trees / image",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "fp_breakdown.png", dpi=110)
    print(out)


if __name__ == "__main__":
    main()
