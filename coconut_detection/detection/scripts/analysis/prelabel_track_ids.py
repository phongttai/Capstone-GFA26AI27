"""Pre-label tree identities on a video for manual correction in CVAT (import format "MOT 1.1").

Boxes: the app detector (same config/mode as the tracking evaluation) on EVERY frame, at a lower score threshold
(--score_thr) so that fewer trees are missing; the user deletes the wrong ones.
IDs: NOT from the trackers that are evaluated (BoT-SORT / ByteTrack). Boxes of consecutive frames are linked by
SIFT homography + Hungarian (IoU >= --link_iou, up to --max_gap frames back), as link_ids in tracking_eval.py.
The result is a draft: it only becomes ground truth after the user has checked every frame in CVAT
(fix ID switches, merge split IDs, add missed trees, delete false boxes) and exported "MOT 1.1" again.

Outputs in --out: <name>_mot11.zip (gt/gt.txt + gt/labels.txt, upload in CVAT: Actions > Upload annotations > MOT 1.1),
preview_ids.mp4 (IDs drawn), draft_gt.txt, summary.json.

Example:
  python detection/scripts/analysis/prelabel_track_ids.py \
      --video outputs/deploy/video_input_cache/19063469-uhd_3840_2160_24fps_1920x1080_26110068_1794369865.mp4 \
      --src_width 3840 --mode far_det --out outputs/analysis/tracking_video/cvat_kit/19063469_prelabel
"""

import argparse
import importlib.util
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from shared.entry import enter_project

enter_project()

from detection.deployment.video_pipeline import VideoPipeline  # noqa: E402
from shared.config import load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("tracking_eval", Path(__file__).with_name("tracking_eval.py"))
te = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(te)


def sift_features(bgr, sift, width):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    s = width / w
    kp, d = sift.detectAndCompute(cv2.resize(g, (width, round(h * s))), None)
    return np.float32([k.pt for k in kp]) / s, d, (w, h)


def color(i):
    return tuple(int(c) for c in np.random.default_rng(int(i) + 7).integers(60, 256, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", required=True, help="the Full HD copy the app read (summary.json input.read)")
    ap.add_argument("--src_width", type=int, required=True, help="width of the original video (tile windows as in the app)")
    ap.add_argument("--config", default="detection/configs/deployment/video_v6_yolo_trackeval_botsort.yaml")
    ap.add_argument("--mode", default="far_det")
    ap.add_argument("--score_thr", type=float, default=0.3)
    ap.add_argument("--link_iou", type=float, default=0.3)
    ap.add_argument("--max_gap", type=int, default=3)
    ap.add_argument("--min_inliers", type=int, default=30)
    ap.add_argument("--sift_width", type=int, default=1280)
    ap.add_argument("--label", default="coconut_tree")
    ap.add_argument("--boxes", help="draft_gt.txt of an earlier run: re-link its boxes, skip the detector")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit(f"cannot read {a.video}")
    h, w = frames[0].shape[:2]

    given = None
    if a.boxes:  # re-link the boxes of an earlier draft_gt.txt without running the detector again
        given = {t: [] for t in range(len(frames))}
        for r in open(a.boxes):
            v = r.strip().split(",")
            x, y, bw, bh = map(float, v[2:6])
            given[int(v[0]) - 1].append([x, y, x + bw, y + bh])
    else:
        p = VideoPipeline(load_config(a.config), a.mode)
        p.src_scale = w / a.src_width
        p.svc.score_thr = a.score_thr
    sift, bf = cv2.SIFT_create(), cv2.BFMatcher()
    seg, feats, broken = [], [], []
    for t, f in enumerate(frames):
        if given is not None:
            b = np.asarray(given[t], np.float64).reshape(-1, 4)
        else:
            b = np.asarray(p.detect(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))["boxes"], np.float64).reshape(-1, 4)
        feats.append(sift_features(f, sift, a.sift_width))
        H = np.eye(3)
        if t:
            al = te.align(feats[t - 1], feats[t], bf, a.min_inliers)
            if al is None:
                broken.append(t)  # no motion estimate: boxes are compared without warping
            else:
                H = al[0]
        seg.append({"gt": b, "H_prev": H})
        if t % 25 == 0:
            print(f"frame {t}/{len(frames)}: {len(b)} boxes", flush=True)
    ids = te.link_ids(seg, a.link_iou, a.max_gap)

    rows = []
    for t, (fr, idt) in enumerate(zip(seg, ids)):
        for (x1, y1, x2, y2), i in zip(fr["gt"], idt):
            rows.append(f"{t + 1},{i + 1},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},1,1,1.0")
    (out / "draft_gt.txt").write_text("\n".join(rows) + "\n")
    zp = out / f"{Path(a.video).stem.split('_1920x1080')[0]}_mot11.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("gt/gt.txt", "\n".join(rows) + "\n")
        z.writestr("gt/labels.txt", a.label + "\n")

    vw = cv2.VideoWriter(str(out / "preview_ids.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for t, f in enumerate(frames):
        im = f.copy()
        for (x1, y1, x2, y2), i in zip(seg[t]["gt"].astype(int), ids[t]):
            c = color(i)
            cv2.rectangle(im, (x1, y1), (x2, y2), c, 3)
            cv2.putText(im, str(i + 1), (x1 + 6, y1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 7)
            cv2.putText(im, str(i + 1), (x1 + 6, y1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, c, 3)
        cv2.putText(im, f"frame {t + 1}", (20, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        vw.write(im)
    vw.release()

    n_id = len({int(i) for x in ids for i in x})
    s = {
        "video": a.video, "frames": len(frames), "fps": fps, "size": [w, h], "boxes": len(rows), "ids": n_id,
        "score_thr": a.score_thr, "link_iou": a.link_iou, "max_gap": a.max_gap, "homography_failed_frames": broken,
        "detector": a.boxes or p.cfg["detector"]["run"], "mode": a.mode,
        "note": "DRAFT, not ground truth until every frame is checked by a person in CVAT",
    }
    (out / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
