import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
RAW = Path("D:/KLTN/Leaf/data_v4/data_v4/data_v4")
CACHE = Path("data/leaf_v4/resized_512")
K = Path("outputs/kaggle")
RUNS = {"r224": (next(K.glob("cls_p_yolo26n_v4_r224/outputs/runs/*_s0")), 224),
        "r512": (next(K.glob("cls_p_yolo26n_v4_r512/outputs/runs/*_s0")), 512)}
files = [(s, c, p.name) for s in ("train", "val") for c in ("diseased", "healthy")
         for p in sorted((CACHE / s / c).iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
df = pd.DataFrame(files, columns=["split", "label", "file"])
df["source"] = np.where(df.file.str.startswith("rf_"), "roboflow", "old")
sz = []
for s, c, f in files:
    raw = RAW / s / c / f
    with Image.open(raw) as im:
        sz.append((im.width, im.height, raw.stat().st_size))
df[["w", "h", "bytes"]] = sz
old = pd.read_csv("outputs/analysis/cls_relabel_check/probs.csv").drop_duplicates("file").set_index("file")["old"]
df["old_label"] = df.file.map(old)
for name, (run, imgsz) in RUNS.items():
    for st, ck in (("stage1_frozen", "best"), ("ultralytics", "best"), ("ultralytics", "last")):
        m = YOLO(str(run / st / "weights" / f"{ck}.pt")); k = [i for i, n in m.names.items() if n == "healthy"][0]
        paths = [str(Path(f"data/leaf_v4/sq{imgsz}") / s / c / f) for s, c, f in files]
        p = [float(r.probs.data[k]) for i in range(0, len(paths), 64)
             for r in m.predict(paths[i:i + 64], imgsz=imgsz, device="cpu", verbose=False)]
        df[f"{name}_{st[:6]}_{ck}"] = p
        print(name, st, ck, "done", flush=True)
out = Path("outputs/analysis/cls_v4_pilot/perimage_probs.csv"); df.to_csv(out, index=False); print(out)
