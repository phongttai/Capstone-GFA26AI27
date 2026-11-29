import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # noqa: E402
from gap_analysis import COL, per_image, setting  # noqa: E402  (also enters the project)

import cv2  # noqa: E402
import yaml  # noqa: E402

from detection.evaluation.metrics import gt_boxes  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402
from fp_breakdown import classify  # noqa: E402
from score_protocol import group_files  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--runs_root", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", default="s42")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    sc = json.loads(Path(a.scores).read_text(encoding="utf-8"))
    pr = yaml.safe_load(Path(sc["protocol"]).read_text(encoding="utf-8"))
    coco = json.loads((Path(a.gt) / f"{a.split}.json").read_text(encoding="utf-8"))
    files, gts = group_files(coco, pr["groups"]), gt_boxes(coco)
    hw = {im["file_name"]: (im["height"], im["width"]) for im in coco["images"]}
    r = next(x for x in sc["runs"] if x["run"].endswith(a.seed))
    raw = load_predictions(
        next(Path(a.runs_root).glob(f"*{r['run']}")) / "predictions" / f"{a.split}.json"
    )
    errors, frames = [], []
    for g, ch in r["chosen"].items():
        (out / g).mkdir(parents=True, exist_ok=True)
        fused = fuse_predictions(raw, *setting(ch))
        for fn_, b, s, gt, pm, gm in per_image(fused, gts, files[g], ch["score_thr"]):
            h, w = hw[fn_]
            kinds = classify(b, pm, gm, gt, w, h)
            stem = Path(fn_).stem
            vis = cv2.imread(str(Path(a.image_root) / fn_))
            th = max(2, round(w / 900))
            for x in gt[~gm]:
                cv2.rectangle(
                    vis, tuple(map(int, x[:2])), tuple(map(int, x[2:])), COL["fn"], th + 1
                )
                errors.append(
                    {
                        "group": g,
                        "frame": stem,
                        "type": "FN",
                        "kind": "fn",
                        "score": "",
                        **dict(zip(("x1", "y1", "x2", "y2"), map(round, x))),
                    }
                )
            for x, v, j, k in zip(b, s, pm, kinds):
                cv2.rectangle(
                    vis,
                    tuple(map(int, x[:2])),
                    tuple(map(int, x[2:])),
                    COL["tp" if j >= 0 else "fp"],
                    th if j >= 0 else th + 1,
                )
                if j < 0:
                    errors.append(
                        {
                            "group": g,
                            "frame": stem,
                            "type": "FP",
                            "kind": k,
                            "score": round(float(v), 3),
                            **dict(zip(("x1", "y1", "x2", "y2"), map(round, x))),
                        }
                    )
            tp, fp, fn = int((pm >= 0).sum()), int((pm < 0).sum()), int((~gm).sum())
            cv2.putText(
                vis,
                f"{stem} GT {len(gt)} pred {len(b)} TP {tp} FP {fp} FN {fn} (conf {ch['score_thr']})",
                (10, 20 + 10 * th),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4 * th,
                (255, 255, 255),
                th,
            )
            cv2.imwrite(str(out / g / f"{stem}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frames.append(
                {
                    "group": g,
                    "frame": stem,
                    "gt": len(gt),
                    "pred": len(b),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "count_error": len(b) - len(gt),
                    "conf": ch["score_thr"],
                }
            )
    for name, data in (("errors.csv", errors), ("per_frame.csv", frames)):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    print(out, {g: sum(1 for x in frames if x["group"] == g) for g in r["chosen"]})


if __name__ == "__main__":
    main()
