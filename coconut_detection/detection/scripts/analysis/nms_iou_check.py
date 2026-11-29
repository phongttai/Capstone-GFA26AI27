import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from detection.evaluation.metrics import counting, prf_at  # noqa: E402
from detection.inference.fusion import core_owner_mask, fuse, fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402
from score_protocol import _touches, drop_edge_gt, drop_edge_pred  # noqa: E402

VIDEOS = ("Images_4", "Images_EEE")
IOUS = (0.3, 0.5, 0.7)


def iou(a, b):
    if not len(b):
        return np.zeros(0)
    iw = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = iw * ih
    return inter / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    )


def greedy_match(b, s, g, thr=0.5):
    used = np.zeros(len(g), bool)
    for i in np.argsort(-s):
        o = iou(b[i], g)
        o[used] = -1
        if len(o) and o.max() >= thr:
            used[o.argmax()] = True
    return used


def stages(r, iou_thr, W, H, px=4.0):
    b, s, k = (
        np.asarray(r["boxes"], float).reshape(-1, 4),
        np.asarray(r["scores"], float),
        np.asarray(r["src"]),
    )
    out = {"raw": (b, s)}
    keep = core_owner_mask(b, k, r["windows"]) | (k < 0) if r["windows"] else np.ones(len(b), bool)
    out["core"] = (b[keep], s[keep])
    nb, ns = fuse([b[keep]], [s[keep]], W, H, "nms", iou_thr)
    out["nms"] = (nb, ns)
    e = np.array([not _touches(*x, W, H, px) for x in nb], bool) if len(nb) else np.zeros(0, bool)
    out["edge"] = (nb[e], ns[e])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument(
        "--scores", required=True, help="score_protocol --val_only scores.json of the same run"
    )
    ap.add_argument("--protocol", default="detection/configs/evaluation/protocol_v6.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pr = yaml.safe_load(Path(a.protocol).read_text(encoding="utf-8"))
    px, grid = pr["postprocess"]["edge_touch_px"], pr["postprocess"]["score_grid"]
    coco = drop_edge_gt(json.loads((Path(pr["gt"]) / "val.json").read_text(encoding="utf-8")), px)
    thr = json.loads(Path(a.scores).read_text(encoding="utf-8"))["runs"][0]["chosen"]["youtube"][
        "score_thr"
    ]
    raw = load_predictions(Path(a.run) / "predictions" / "val.json")
    by_id = {im["id"]: im for im in coco["images"]}
    gt = {}
    for an in coco["annotations"]:
        x, y, w, h = an["bbox"]
        gt.setdefault(by_id[an["image_id"]]["file_name"], []).append([x, y, x + w, y + h])
    vid = {v: {im["file_name"] for im in coco["images"] if v in im["file_name"]} for v in VIDEOS}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    loss = {v: Counter() for v in VIDEOS}
    for r in raw["images"]:
        v = next((v for v in VIDEOS if r["file_name"] in vid[v]), None)
        if v is None:
            continue
        g = np.asarray(gt.get(r["file_name"], []), float).reshape(-1, 4)
        st = stages(r, 0.3, r["width"], r["height"], px)
        fb, fs = st["edge"]
        hit = greedy_match(fb[fs >= thr], fs[fs >= thr], g)
        loss[v]["gt"] += len(g)
        for j in np.flatnonzero(~hit):

            def has(name, t=thr):
                b, s = st[name]
                return bool(((iou(g[j], b) >= 0.5) & (s >= t)).any())

            loss[v]["fn"] += 1
            reason = (
                "no_raw"
                if not has("raw", 0.0)
                else "below_thr"
                if not has("raw")
                else "core_filter"
                if not has("core")
                else "nms"
                if not has("nms")
                else "edge_rule"
                if not has("edge")
                else "matching"
            )
            loss[v][reason] += 1
    reasons = ("no_raw", "below_thr", "core_filter", "nms", "edge_rule", "matching")
    with open(out / "fn_reasons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "conf", "gt", "fn", *reasons])
        for v in VIDEOS:
            w.writerow([v, thr, loss[v]["gt"], loss[v]["fn"], *(loss[v][x] for x in reasons)])
    print(f"FN at conf {thr}, fusion IoU 0.3:")
    for v in VIDEOS:
        print(f"  {v}: GT {loss[v]['gt']}, FN {loss[v]['fn']} ->", {x: loss[v][x] for x in reasons})

    groups = {**{v: vid[v] for v in VIDEOS}, "youtube": vid["Images_4"] | vid["Images_EEE"]}
    rows = []
    for io in IOUS:
        fused = drop_edge_pred(fuse_predictions(raw, "core_nms", io), coco, px)
        for t in grid:
            for name, fs in groups.items():
                c, p = counting(coco, fused, t, files=fs), prf_at(coco, fused, t, files=fs)
                rows.append(
                    {
                        "group": name,
                        "iou": io,
                        "conf": t,
                        "mae": c["mae"],
                        "bias": c["bias"],
                        "precision": p["precision"],
                        "recall": p["recall"],
                        "f1": p["f1"],
                    }
                )
    with open(out / "iou_conf_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = []
    for name in groups:
        for io in IOUS:
            q = [r for r in rows if r["group"] == name and r["iou"] == io]
            bf = min(q, key=lambda r: (-r["f1"], r["mae"]))
            bm = min(q, key=lambda r: (r["mae"], -r["f1"]))
            plateau = [r["conf"] for r in q if r["f1"] >= bf["f1"] - 0.005]
            summ.append(
                {
                    "group": name,
                    "iou": io,
                    "best_f1": round(bf["f1"], 4),
                    "conf_at_best_f1": bf["conf"],
                    "P": round(bf["precision"], 3),
                    "R": round(bf["recall"], 3),
                    "mae_at_best_f1": round(bf["mae"], 3),
                    "bias_at_best_f1": round(bf["bias"], 2),
                    "best_mae": round(bm["mae"], 3),
                    "conf_at_best_mae": bm["conf"],
                    "f1_plateau_conf": f"{min(plateau)}-{max(plateau)}",
                }
            )
    with open(out / "iou_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    for s in summ:
        print(s)
    print(out)


if __name__ == "__main__":
    main()
