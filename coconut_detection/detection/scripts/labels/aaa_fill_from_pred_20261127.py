import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\KLTN_Code\coconut_detection")
sys.path.insert(0, str(ROOT / "detection/scripts/analysis"))
from gap_analysis import setting  # noqa: E402  (enters the project)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402
from fp_breakdown import iou_ios  # noqa: E402

CONF = 0.1
LBL = Path(r"D:\KLTN\New folder\New folder\youtube_1\label\label_images_AAA")
IMG = Path(r"D:\KLTN\New folder\New folder\youtube_1\images\Images_AAA")
BACKUP = Path(r"D:\KLTN\label_backup_20261127_AAA")
LOG = ROOT / "outputs/analysis/label_convention/fill_scripts/aaa_fill_from_pred_20261127_added.csv"
dry = "--dry" in sys.argv

if "labelImg.exe" in subprocess.run(["tasklist"], capture_output=True, text=True).stdout and not dry:
    sys.exit("labelImg is open: close it first (autosave could overwrite the new boxes)")

ch = json.loads((ROOT / "outputs/final_protocol_v5/yolo_stage1/scores.json").read_text())["runs"][0]
assert ch["run"].endswith("s42")
run = next((ROOT / "outputs/repredict_20261127_stage1_best").glob(f"*{ch['run']}"))
fused = fuse_predictions(load_predictions(run / "predictions/test.json"), *setting(ch["chosen"]["youtube"]))

if not dry:
    if BACKUP.exists():
        sys.exit(f"{BACKUP} exists: not overwriting a backup")
    shutil.copytree(LBL, BACKUP)
    print("backup ->", BACKUP)

log, n_old, n_add = [], 0, 0
for p in fused["images"]:
    if "/Images_AAA/" not in p["file_name"]:
        continue
    stem = Path(p["file_name"]).stem.replace("yt1_Images_AAA_", "")
    lp = LBL / f"{stem}.txt"
    h, w = cv2.imread(str(IMG / f"{stem}.jpg")).shape[:2]
    text = lp.read_text()
    rows = [ln for ln in text.splitlines() if ln.strip()]
    a = np.array([[float(v) for v in ln.split()[1:]] for ln in rows]).reshape(-1, 4)
    g = np.stack([(a[:, 0] - a[:, 2] / 2) * w, (a[:, 1] - a[:, 3] / 2) * h,
                  (a[:, 0] + a[:, 2] / 2) * w, (a[:, 1] + a[:, 3] / 2) * h], 1)
    s = np.asarray(p["scores"])
    b = np.asarray(p["boxes"]).reshape(-1, 4)[s >= CONF]
    s = s[s >= CONF]
    if len(g) and len(b):
        iou, ios = iou_ios(b, g)
        new = ~((iou >= 0.15) | (ios >= 0.3)).any(1)
    else:
        new = np.ones(len(b), bool)
    add = []
    for (x1, y1, x2, y2), sc in zip(b[new], s[new]):
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        add.append(f"1 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        log.append({"frame": stem, "score": round(float(sc), 3), "x1": round(x1), "y1": round(y1),
                    "x2": round(x2), "y2": round(y2)})
    n_old += len(rows)
    n_add += len(add)
    if not dry and add:
        if lp.read_text() != text:
            sys.exit(f"{lp} changed while running: stopped (backup kept)")
        with open(lp, "w", newline="\n") as f:
            f.write("\n".join(rows + add) + "\n")

if not dry:
    with open(LBL / "classes.txt", "w", newline="\n") as f:
        f.write("coconut_tree\nkiem_tra\n")
    with open(LOG, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(log[0]))
        wr.writeheader()
        wr.writerows(log)
print(("DRY " if dry else "") + f"existing boxes {n_old}, added {n_add} (class 1 kiem_tra, conf >= {CONF})")
