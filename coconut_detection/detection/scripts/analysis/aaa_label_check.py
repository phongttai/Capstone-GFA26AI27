import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))  # noqa: E402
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
from fp_breakdown import classify, match  # noqa: E402

BANDS = ("top", "middle", "bottom", "all")
VERDICTS = "dua_chua_gan | cay_khac | cay_non | box_lech | trung | khong_phai_cay | khong_chac"


def band(cy: np.ndarray, h: int) -> np.ndarray:
    return np.minimum((cy / (h / 3)).astype(int), 2)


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
    ap.add_argument("--sample_set", required=True)
    ap.add_argument("--sample_seed_run", default="s42")
    ap.add_argument("--n_sample", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    coco = json.loads((Path(a.gt) / f"{a.split}.json").read_text(encoding="utf-8"))
    gts = gt_boxes(coco)
    ims = {im["file_name"]: im for im in coco["images"] if f"/{a.group}/" in im["file_name"]}
    stats, fps = [], []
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
            c = {bd: {"tp_pred": 0, "fp": 0, "tp_gt": 0, "fn": 0} for bd in BANDS}
            for p in fused["images"]:
                if p["file_name"] not in ims:
                    continue
                im, gt = ims[p["file_name"]], gts[p["file_name"]]
                s = np.asarray(p["scores"], dtype=np.float64)
                b = np.asarray(p["boxes"], dtype=np.float64).reshape(-1, 4)[s >= conf]
                s = s[s >= conf]
                pm, gm = match(b, s, gt)
                pb, gb = (
                    band((b[:, 1] + b[:, 3]) / 2, im["height"]),
                    band((gt[:, 1] + gt[:, 3]) / 2, im["height"]),
                )
                for i, bd in enumerate(BANDS[:3]):
                    for k, v in (
                        ("tp_pred", ((pm >= 0) & (pb == i)).sum()),
                        ("fp", ((pm < 0) & (pb == i)).sum()),
                        ("tp_gt", (gm & (gb == i)).sum()),
                        ("fn", (~gm & (gb == i)).sum()),
                    ):
                        c[bd][k] += int(v)
                        c["all"][k] += int(v)
                if label == a.sample_set and r["run"] == a.sample_seed_run:
                    kinds = classify(b, pm, gm, gt, im["width"], im["height"])
                    fps += [
                        {"file": p["file_name"], "box": x, "score": float(sc), "kind": k}
                        for x, sc, k in zip(b, s, kinds)
                        if k != "tp"
                    ]
            for bd in BANDS:
                d = c[bd]
                stats.append(
                    {
                        "set": label,
                        "seed": r["run"],
                        "band": bd,
                        **d,
                        "recall": d["tp_gt"] / max(1, d["tp_gt"] + d["fn"]),
                        "precision": d["tp_pred"] / max(1, d["tp_pred"] + d["fp"]),
                    }
                )
            print(
                label,
                r["run"],
                {
                    bd: (round(stats[-4 + i]["recall"], 3), round(stats[-4 + i]["precision"], 3))
                    for i, bd in enumerate(BANDS)
                },
            )

    with open(out / "band_recall_precision.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)

    labels = list(dict.fromkeys(s["set"] for s in stats))
    cols = {labels[0]: "#9c9c9c", **{lab: "#257de0" for lab in labels[1:]}}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    x, wd = np.arange(len(BANDS)), 0.8 / len(labels)
    for ax, m in zip(axes, ("recall", "precision")):
        for i, lab in enumerate(labels):
            v = [[s[m] for s in stats if s["set"] == lab and s["band"] == bd] for bd in BANDS]
            xs = x + (i - (len(labels) - 1) / 2) * wd
            ax.bar(xs, [np.mean(q) for q in v], wd * 0.92, color=cols[lab], label=lab)
            for xi, q in zip(xs, v):
                ax.plot([xi] * len(q), q, "o", ms=4, color="#191919", mfc="white", mew=1, zorder=3)
                ax.annotate(
                    f"{np.mean(q):.2f}",
                    (xi, np.mean(q)),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="#191919",
                )
        ax.set_xticks(
            x, ["top third\n(far)", "middle", "bottom third\n(near)", "whole frame"], fontsize=8
        )
        ax.set_title(
            m + (" (GT crowns found)" if m == "recall" else " (lowered by unlabelled crowns)"),
            fontsize=9,
        )
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color="#e7e7e7", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(
        f"{a.split} {a.group}: by band of the frame, rule F1 + conf per view chosen on val; bars = mean, "
        "dots = seeds",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "band_recall_precision.png", dpi=110)

    rng = np.random.default_rng(0)
    pick = [fps[i] for i in rng.choice(len(fps), size=min(a.n_sample, len(fps)), replace=False)]
    review, key, tiles = [], [], []
    for n, q in enumerate(pick, 1):
        img = cv2.imread(str(Path(a.image_root) / q["file"]))
        h, w = img.shape[:2]
        x1, y1, x2, y2 = q["box"]
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1, cx2, cy2 = (
            int(max(0, x1 - bw)),
            int(max(0, y1 - bh)),
            int(min(w, x2 + bw)),
            int(min(h, y2 + bh)),
        )
        vis = img.copy()
        for g in gts[q["file"]]:
            cv2.rectangle(vis, tuple(map(int, g[:2])), tuple(map(int, g[2:])), (200, 70, 160), 1)
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 0), 2)
        t = cv2.resize(vis[cy1:cy2, cx1:cx2], (300, 300))
        cv2.rectangle(t, (0, 0), (46, 26), (0, 0, 0), -1)
        cv2.putText(t, str(n), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        tiles.append(t)
        stem = Path(q["file"]).stem
        review.append(
            {
                "id": n,
                "file": stem,
                "x1": round(x1),
                "y1": round(y1),
                "x2": round(x2),
                "y2": round(y2),
                "verdict": "",
                "note": "",
            }
        )
        key.append({"id": n, "score": round(q["score"], 3), "kind": q["kind"]})
    for i in range(0, len(tiles), 25):
        part = tiles[i : i + 25]
        part += [np.zeros_like(part[0])] * (-len(part) % 5)
        sheet = np.vstack([np.hstack(part[j : j + 5]) for j in range(0, len(part), 5)])
        cv2.imwrite(
            str(out / f"fp_sample_{i // 25 + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
    with open(out / "fp_sample_review.csv", "w", newline="", encoding="utf-8-sig") as f:
        f.write(f"# verdict: {VERDICTS}\n")
        w = csv.DictWriter(f, fieldnames=list(review[0]))
        w.writeheader()
        w.writerows(review)
    with open(out / "fp_sample_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    print(out, f"sample {len(pick)} of {len(fps)} FP")


if __name__ == "__main__":
    main()
