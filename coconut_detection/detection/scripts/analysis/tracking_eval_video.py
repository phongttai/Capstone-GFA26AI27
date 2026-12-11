"""Score the video app's tracks against a clip labelled with tree identities in CVAT (export format "MOT 1.1").

GT: gt/gt.txt of the CVAT export, rows frame(1-based),id,x,y,w,h,not_ignored,class,visibility; rows with
not_ignored = 0 are dropped. The clip given to CVAT must be the video the app read (the Full HD copy in
outputs/deploy/video_input_cache/ named in summary.json "input.read"), so frame numbers and pixel coordinates agree;
otherwise pass --gt_scale (tracks pixels / GT pixels).
Tracks: tracks.csv of a run of detection/scripts/video_app.py (frame 1-based: video_pipeline counts k before reading, so frame - 1 here; every frame when run with
--no-realtime). Count error = trees counted by the app (summary.json trees_tracked) - GT identities.
Metrics: detection/evaluation/tracking.py (CLEAR MOT, IDF1, HOTA), IoU 0.5.

Example:
  python detection/scripts/analysis/tracking_eval_video.py --gt <cvat export>/gt/gt.txt \
      --runs botsort=outputs/analysis/tracking_video/botsort/<video>_near_det bytetrack=outputs/analysis/tracking_video/bytetrack/<video>_near_det
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from shared.entry import enter_project

enter_project()

from detection.evaluation.tracking import all_metrics  # noqa: E402


def read_gt(path: Path, scale: float):
    g = defaultdict(list)
    for r in csv.reader(open(path)):
        if not r or (len(r) > 6 and float(r[6]) == 0):
            continue
        f, i, x, y, w, h = int(r[0]) - 1, int(r[1]), *map(float, r[2:6])
        g[f].append((i, np.array([x, y, x + w, y + h]) * scale))
    return g


def read_tracks(path: Path):
    t = defaultdict(list)
    for r in csv.DictReader(open(path)):
        t[int(r["frame"]) - 1].append((int(r["track_id"]), np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")])))
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gt", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="name=run folder of video_app.py (has tracks.csv, summary.json)")
    ap.add_argument("--gt_scale", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/analysis/tracking_video/cvat_scores.csv")
    a = ap.parse_args()
    gt = read_gt(Path(a.gt), a.gt_scale)
    rows = []
    for spec in a.runs:
        name, run = spec.split("=", 1)
        run = Path(run)
        trk = read_tracks(run / "tracks.csv")
        s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        frames = range(s["frames_total"])
        fr = []
        for k in frames:
            gi = [i for i, _ in gt.get(k, [])]
            gb = np.array([b for _, b in gt.get(k, [])]).reshape(-1, 4)
            ti = [i for i, _ in trk.get(k, [])]
            tb = np.array([b for _, b in trk.get(k, [])]).reshape(-1, 4)
            fr.append((gi, gb, ti, tb))
        m = all_metrics(fr)
        n_gt = m["gt_ids"]
        rows.append(dict(tracker=name, run=str(run), frames=len(fr), gt_trees=n_gt, count_app=s["trees_tracked"],
                         count_err=s["trees_tracked"] - n_gt, count_err_pct=round(100 * (s["trees_tracked"] - n_gt) / max(n_gt, 1), 1),
                         fps=s.get("processed_fps_incl_io"), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}))
        print(name, {k: rows[-1][k] for k in ("gt_trees", "count_app", "hota", "mota", "idf1", "idsw")})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written", out)


if __name__ == "__main__":
    main()
