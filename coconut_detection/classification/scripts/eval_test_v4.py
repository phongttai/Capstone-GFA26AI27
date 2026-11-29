import re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project

enter_project()
import numpy as np, pandas as pd
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support as prf,
)
from ultralytics import YOLO

OUT = Path("outputs/analysis/cls_v4_test")
ORIG = Path("D:/KLTN/Leaf/data_v4/data_v4/data_v4/test")
RUNS = {
    "1024 lr0.001": (
        "outputs/kaggle/cls_p_yolo26n_v4_r1024_1st_noes_lr001/outputs/runs/20261128-145725_cls_p_yolo26n_v4_r1024_1st_noes_lr001_s0",
        1024,
        "data/leaf_v4/sq1024_from_orig/test",
        0.19,
    ),
    "512 lr0.01": (
        "outputs/kaggle/cls_p_yolo26n_v4_r512_1st_noes/outputs/runs/20261128-124647_cls_p_yolo26n_v4_r512_1st_noes_s0",
        512,
        "data/leaf_v4/sq512/test",
        0.05,
    ),
}
files = [(p.name, c) for c in ("diseased", "healthy") for p in sorted((ORIG / c).iterdir())]
names = [f for f, _ in files]
y = np.array([c == "healthy" for _, c in files]).astype(int)


def ece(p, y):
    conf = np.maximum(p, 1 - p)
    pred = p >= 0.5
    e = 0
    for lo in np.arange(0.5, 1, 0.05):
        s = (conf >= lo) & (conf < lo + 0.05 + (1e-9 if lo >= 0.95 else 0))
        if s.any():
            e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return e


ids = np.array([int(re.findall(r"\d+", f)[0]) for f in names])
o = np.argsort(ids)
cl = np.zeros(len(ids), int)
c = 0
for k in range(1, len(o)):
    if ids[o[k]] - ids[o[k - 1]] > 3 or y[o[k]] != y[o[k - 1]]:
        c += 1
    cl[o[k]] = c
uc = np.unique(cl)


def row(name, p, thr):
    yh = (p >= thr).astype(int)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(1000):
        s = np.concatenate([np.where(cl == k)[0] for k in rng.choice(uc, len(uc))])
        bs.append(f1_score(y[s], yh[s], average="macro", zero_division=0))
    pr, rc, f1, _ = prf(y, yh, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y, yh, labels=[0, 1])
    triv = p.std() == 0
    return {
        "model": name,
        "thr": thr,
        "accuracy": accuracy_score(y, yh),
        "macro_F1": f1_score(y, yh, average="macro", zero_division=0),
        "macroF1_CI95": "%.2f-%.2f" % tuple(np.percentile(bs, [2.5, 97.5])),
        "P_dis": pr[0],
        "R_dis": rc[0],
        "F1_dis": f1[0],
        "P_h": pr[1],
        "R_h": rc[1],
        "F1_h": f1[1],
        "TN": cm[0, 0],
        "FP_dis_as_h": cm[0, 1],
        "FN_h_as_dis": cm[1, 0],
        "TP_h": cm[1, 1],
        "balanced_acc": balanced_accuracy_score(y, yh),
        "MCC": matthews_corrcoef(y, yh),
        "ROC_AUC": 0.5 if triv else roc_auc_score(y, p),
        "PR_AUC_h": y.mean() if triv else average_precision_score(y, p),
        "Brier": np.nan if triv else brier_score_loss(y, p),
        "ECE": np.nan if triv else ece(p, y),
    }


probs, rows = (
    pd.DataFrame({"file": names, "label": [c for _, c in files]}),
    [row("Đoán tất cả diseased", np.zeros(len(y)), 0.5)],
)
for name, (run, sz, sq, vthr) in RUNS.items():
    got = sorted(p.name for c in ("diseased", "healthy") for p in (Path(sq) / c).iterdir())
    assert got == sorted(names), f"{sq} does not hold exactly the data_v4 test images"
    m = YOLO(str(Path(run) / "ultralytics/weights/last.pt"))
    h = [i for i, n in m.names.items() if n == "healthy"][0]
    paths = [str(Path(sq) / c / f) for f, c in files]
    p = np.array(
        [
            float(r.probs.data[h])
            for i in range(0, len(paths), 8)
            for r in m.predict(paths[i : i + 8], imgsz=sz, device="cpu", verbose=False)
        ]
    )
    probs[name] = p
    rows += [row(name, p, 0.5), row(name, p, vthr)]
    del m
probs.to_csv(OUT / "test_probs.csv", index=False)
d = pd.DataFrame(rows).round(3)
d.to_csv(OUT / "test_metrics.csv", index=False)
pd.set_option("display.width", 260)
print("test clusters:", len(uc))
print(d.T.to_string())

from PIL import Image

fmt = {}
for f, c in files:
    with Image.open(ORIG / c / f) as im:
        s = "%dx%d" % im.size
    fmt[f] = s if s in ("4000x3000", "4032x3024", "3264x1840", "1920x1080") else "cropped/other"
old = (
    pd.read_csv("outputs/analysis/cls_relabel_check/probs.csv")
    .query("split=='test'")
    .drop_duplicates("file")
    .set_index("file")["old"]
)
probs["fmt"] = probs.file.map(fmt)
probs["old_label"] = probs.file.map(old).fillna("?")
b = []
for name, (_, _, _, vthr) in RUNS.items():
    for (lab, fm), g in probs.groupby(["label", "fmt"]):
        b.append(
            dict(
                model=name,
                label=lab,
                fmt=fm,
                n=len(g),
                correct_at_0_5=int(((g[name] >= 0.5) == (lab == "healthy")).sum()),
                correct_at_val_thr=int(((g[name] >= vthr) == (lab == "healthy")).sum()),
                median_p_h=round(g[name].median(), 4),
            )
        )
bf = pd.DataFrame(b)
bf.to_csv(OUT / "test_by_format.csv", index=False)
print("\n", bf.to_string(index=False))
hh = probs.label == "healthy"
for name in RUNS:
    for grp, s in (
        ("old diseased", (probs.label == "diseased") & (probs.old_label == "diseased")),
        ("healthy->diseased", (probs.label == "diseased") & (probs.old_label == "healthy")),
    ):
        if s.sum():
            print(
                f"{name}: AUC healthy vs {grp} (n={s.sum()}): {roc_auc_score(np.r_[np.ones(hh.sum()), np.zeros(s.sum())], np.r_[probs.loc[hh, name], probs.loc[s, name]]):.3f}"
            )
