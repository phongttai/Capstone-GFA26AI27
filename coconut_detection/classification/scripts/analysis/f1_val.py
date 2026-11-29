import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, f1_score
from ultralytics import YOLO
from classification.evaluation.metrics import select_threshold
run, sz, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
root = Path(f"data/leaf_v4/sq{sz}/val")
files = [(p, c) for c in ("diseased", "healthy") for p in sorted((root / c).iterdir())]
y = np.array([c == "healthy" for _, c in files]).astype(int)
old = pd.read_csv("outputs/analysis/cls_relabel_check/probs.csv").drop_duplicates("file").set_index("file")["old"]
relab = np.array([c == "diseased" and old.get(p.name) == "healthy" for p, c in files])
rows = []
for st in ("stage1_frozen", "ultralytics"):
    for ck in ("best", "last"):
        m = YOLO(str(run / st / "weights" / f"{ck}.pt")); k = [i for i, n in m.names.items() if n == "healthy"][0]
        p = np.array([float(r.probs.data[k]) for i in range(0, len(files), 64)
                      for r in m.predict([str(f) for f, _ in files[i:i + 64]], imgsz=sz, device="cpu", verbose=False)])
        t = select_threshold(y, np.c_[1 - p, p], 1)
        t = t["threshold"]
        for name, thr in (("argmax", 0.5), ("val_thr", float(t))):
            yh = (p >= thr).astype(int)
            rows.append(dict(stage=st[:6], ckpt=ck, rule=name, thr=round(thr, 3), auc=roc_auc_score(y, p),
                             auc_vs_relab=roc_auc_score(y[(y == 1) | relab], p[(y == 1) | relab]),
                             macroF1=f1_score(y, yh, average="macro"), R_h=yh[y == 1].mean(),
                             P_h=(y[yh == 1].mean() if yh.sum() else 0), acc=(yh == y).mean(), med_p_healthy=np.median(p[y == 1])))
t = pd.DataFrame(rows).round(3); print(t.to_string(index=False)); t.to_csv(out, index=False)
