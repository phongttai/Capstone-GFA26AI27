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
import numpy as np  # noqa: E402

from detection.evaluation.metrics import gt_boxes  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402
from fp_breakdown import iou_ios, match  # noqa: E402

VERDICTS = "dua_chua_gan | cay_khac | cay_non | box_lech | trung | khong_phai_cay | khong_chac"


def boxes_by_frame(run_name: str, chosen: dict, files: set) -> dict:
    p = next(Path("outputs/kaggle").glob(f"*/outputs/runs/{run_name}/predictions/test.json"))
    fused = fuse_predictions(load_predictions(p), chosen["method"], chosen["iou"])
    out = {}
    for r in fused["images"]:
        if r["file_name"] in files:
            b, s = np.asarray(r["boxes"], float).reshape(-1, 4), np.asarray(r["scores"], float)
            k = s >= chosen["score_thr"]
            out[r["file_name"]] = (b[k], s[k])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", action="append", required=True, help="name=score_protocol out dir (first = YOLO)"
    )
    ap.add_argument("--gt", default="data/uav_v6/_eval")
    ap.add_argument("--image_root", default="D:/KLTN/UAV/dataset_v6")
    ap.add_argument("--group", default="Images_AAA")
    ap.add_argument(
        "--sample_seed", type=int, default=42, help="training seed whose boxes are sampled"
    )
    ap.add_argument("--n", type=int, default=40, help="crops per model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    coco = json.loads((Path(a.gt) / "test.json").read_text(encoding="utf-8"))
    gts = gt_boxes(coco)
    files = {f for f in gts if f"/{a.group}/" in f}

    models = {}
    for spec in a.model:
        name, d = spec.split("=", 1)
        for r in json.loads((Path(d) / "scores.json").read_text(encoding="utf-8"))["runs"]:
            seed = int(r["run"].rsplit("_s", 1)[1])
            models.setdefault(name, {})[seed] = boxes_by_frame(
                r["run"], r["chosen"]["youtube"], files
            )
    names, ref = list(models), list(models)[0]

    counts, cand = [], {n: [] for n in names}
    for name in names:
        others = [ref] if name != ref else [n for n in names if n != ref]
        for seed, frames in sorted(models[name].items()):
            c = {
                "model": name,
                "seed": seed,
                "frames": len(files),
                "pred": 0,
                "fp": 0,
                "fp_no_gt": 0,
                "fp_no_gt_others_no_box": 0,
            }
            for f in sorted(files):
                b, s = frames.get(f, (np.zeros((0, 4)), np.zeros(0)))
                g = gts[f]
                pm, _ = match(b, s, g)
                tp = b[pm >= 0]
                iou_g = iou_ios(b, g)[0] if len(g) else np.zeros((len(b), 0))
                ios_tp = iou_ios(b, tp)[1] if len(tp) else np.zeros((len(b), 0))
                c["pred"] += len(b)
                for i in np.flatnonzero(pm < 0):
                    c["fp"] += 1
                    if (iou_g.shape[1] and iou_g[i].max() >= 0.1) or (
                        ios_tp.shape[1] and ios_tp[i].max() > 0.6
                    ):
                        continue
                    c["fp_no_gt"] += 1
                    seen = False
                    for o in others:
                        ob = models[o][seed].get(f, (np.zeros((0, 4)),))[0]
                        seen |= bool(len(ob) and iou_ios(b[i : i + 1], ob)[0].max() >= 0.3)
                    if not seen:
                        c["fp_no_gt_others_no_box"] += 1
                        if seed == a.sample_seed:
                            cand[name].append({"file": f, "box": b[i], "score": float(s[i])})
            for k in ("pred", "fp", "fp_no_gt", "fp_no_gt_others_no_box"):
                c[k + "_per_frame"] = round(c[k] / len(files), 2)
            counts.append(c)
    with open(out / "counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(counts[0]))
        w.writeheader()
        w.writerows(counts)
    for c in counts:
        print(c)

    rng = np.random.default_rng(0)
    pick = []
    for name in names:
        idx = rng.choice(len(cand[name]), size=min(a.n, len(cand[name])), replace=False)
        pick += [dict(cand[name][i], model=name) for i in idx]
    pick = [pick[i] for i in rng.permutation(len(pick))]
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
        review.append(
            {
                "id": n,
                "file": Path(q["file"]).stem,
                "x1": round(x1),
                "y1": round(y1),
                "x2": round(x2),
                "y2": round(y2),
                "verdict": "",
                "note": "",
            }
        )
        key.append(
            {"id": n, "model": q["model"], "seed": a.sample_seed, "score": round(q["score"], 3)}
        )
    for i in range(0, len(tiles), 25):
        part = tiles[i : i + 25]
        part += [np.zeros_like(part[0])] * (-len(part) % 5)
        sheet = np.vstack([np.hstack(part[j : j + 5]) for j in range(0, len(part), 5)])
        cv2.imwrite(
            str(out / f"review_sheet_{i // 25 + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
    with open(out / "review.csv", "w", newline="", encoding="utf-8-sig") as fh:
        fh.write(f"# verdict: {VERDICTS}\n")
        w = csv.DictWriter(fh, fieldnames=list(review[0]))
        w.writeheader()
        w.writerows(review)
    with open(
        out / "review_key.csv", "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(key)
    print(out, len(pick), "crops")


if __name__ == "__main__":
    main()
