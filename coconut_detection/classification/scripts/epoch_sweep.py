import argparse, re, sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from ultralytics import YOLO
from classification.evaluation.metrics import select_threshold

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--imgsz", type=int, default=512)
ap.add_argument("--out", required=True)
ap.add_argument("--val", default=None, help="val folder (default data/leaf_v4/sq<imgsz>/val)")
ap.add_argument("--chunk", type=int, default=64, help="images per predict call (lower = less RAM)")
a = ap.parse_args()
val = Path(a.val or f"data/leaf_v4/sq{a.imgsz}/val")
files = [(str(p), c) for c in ("diseased", "healthy") for p in sorted((val / c).iterdir())]
y = np.array([c == "healthy" for _, c in files]).astype(int)
w = Path(a.run) / "ultralytics" / "weights"
cks = sorted(w.glob("epoch*.pt"), key=lambda p: int(re.sub(r"\D", "", p.stem))) + [w / "last.pt"]
rows, probs = [], {}
for ck in cks:
    m = YOLO(str(ck))
    h = [i for i, n in m.names.items() if n == "healthy"][0]
    p = np.array(
        [
            float(r.probs.data[h])
            for i in range(0, len(files), a.chunk)
            for r in m.predict(
                [f for f, _ in files[i : i + a.chunk]], imgsz=a.imgsz, device="cpu", verbose=False
            )
        ]
    )
    yh = p >= 0.5
    t = select_threshold(y, np.c_[1 - p, p], 1)
    ep = "last" if ck.stem == "last" else int(re.sub(r"\D", "", ck.stem)) + 1
    rows.append(
        dict(
            epoch=ep,
            macro_f1=f1_score(y, yh, average="macro"),
            auc=roc_auc_score(y, p),
            R_h=yh[y == 1].mean(),
            P_h=(y[yh].mean() if yh.sum() else 0),
            dis_called_h=yh[y == 0].mean(),
            mean_p_h=p.mean(),
            true_h_share=y.mean(),
            best_thr=t["threshold"],
            macro_f1_best_thr=t["val_macro_f1"],
        )
    )
    probs[str(ep)] = p
    del m
    print(rows[-1]["epoch"], f"{rows[-1]['macro_f1']:.3f}", flush=True)
    pd.DataFrame(rows).round(3).to_csv(a.out, index=False)
d = pd.DataFrame(rows).round(3)
d.to_csv(a.out, index=False)
pd.DataFrame(probs, index=[Path(f).name for f, _ in files]).assign(
    label=[c for _, c in files]
).to_csv(Path(a.out).with_name(Path(a.out).stem + "_probs.csv"))
print(d.to_string(index=False))
