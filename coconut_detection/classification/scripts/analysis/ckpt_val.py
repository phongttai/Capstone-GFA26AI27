import sys, re
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from pathlib import Path
from shared.config import load_config
from shared.run import get_logger
from classification.preprocessing import images
from sklearn.metrics import f1_score, roc_auc_score
from ultralytics import YOLO
run, cfgf, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
c = load_config(cfgf, ["data.root=data/leaf_v4/resized_512"])
root = Path(images.prepare(c, get_logger())["image_root"]); sz = c["train"]["imgsz"]
files = [(str(p), cl) for cl in ("diseased", "healthy") for p in sorted((root / "val" / cl).iterdir())]
y = np.array([cl == "healthy" for _, cl in files]).astype(int)
rows = []
for st in ("stage1_frozen", "ultralytics"):
    d = pd.read_csv(run / st / "results.csv"); d.columns = [x.strip() for x in d.columns]
    for w in sorted((run / st / "weights").glob("*.pt"), key=lambda p: (p.stem[:5] != "epoch", int(re.sub(r"\D", "", p.stem) or 0))):
        m = YOLO(str(w)); k = [i for i, n in m.names.items() if n == "healthy"][0]
        p = np.array([float(r.probs.data[k]) for i in range(0, len(files), 32) for r in m.predict([f for f, _ in files[i:i + 32]], imgsz=sz, device="cpu", verbose=False)])
        yh = (p >= 0.5).astype(int)
        rows.append(dict(stage=st[:6], ckpt=w.stem, auc=roc_auc_score(y, p), macroF1=f1_score(y, yh, average="macro"),
                         R_h=yh[y == 1].mean(), P_h=(y[yh == 1].mean() if yh.sum() else 0), acc=(yh == y).mean()))
    v = d["val/loss"]; print(st, "epochs", len(d), "min val loss", round(v.min(), 3), "ep", int(d.epoch[v.idxmin()]), "last", round(v.iloc[-1], 3), "train loss last", round(d["train/loss"].iloc[-1], 3))
t = pd.DataFrame(rows).round(3); print(t.to_string(index=False)); t.to_csv(out, index=False)
