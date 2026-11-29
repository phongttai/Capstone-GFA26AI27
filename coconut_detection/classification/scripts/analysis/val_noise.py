import glob, numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
H = set(p.split("\\")[-1].split("/")[-1] for p in glob.glob("data/leaf_v4/sq1024_from_orig/val/healthy/*"))
runs = {}
for f in sorted(glob.glob("outputs/kaggle/cls_b_*/outputs/runs/*/phase1_full_finetune/val_probs_epochs.csv")):
    d = pd.read_csv(f).set_index("epoch"); n = ("ConvNeXt" if "convnext" in f else "EffNetV2S") + " s" + f.split("_s")[-1][0]
    runs[n] = d
y0 = pd.read_csv("outputs/analysis/cls_v4_fixed_noes/s0_r1024_lr0.001_epochs_val_probs.csv", index_col=0)
runs["YOLO s0"] = y0[[str(e) for e in range(1, 51)]].T.set_axis(range(1, 51))
rng = np.random.default_rng(0); out = []
for n, d in runs.items():
    y = np.array([c in H for c in d.columns]).astype(int); d = d.loc[30:50]
    P = d.values; yh = (P >= .5).astype(int)
    f1 = [f1_score(y, r, average="macro") for r in yh]; auc = [roc_auc_score(y, r) for r in P]
    tp = yh[:, y == 1].sum(1); fp = yh[:, y == 0].sum(1)
    fl_h = (np.diff(yh[:, y == 1], axis=0) != 0).sum(1); fl_d = (np.diff(yh[:, y == 0], axis=0) != 0).sum(1)
    df1 = np.abs(np.diff(f1))
    r = yh[-1]; bs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() > 0: bs.append(f1_score(y[i], r[i], average="macro"))
    near = ((P[:, y == 1] > .2) & (P[:, y == 1] < .8)).mean()
    out.append(dict(run=n, F1_mean=np.mean(f1), F1_std=np.std(f1, ddof=1), F1_range=f"{min(f1):.3f}-{max(f1):.3f}",
                    mean_abs_step=df1.mean(), AUC_std=np.std(auc, ddof=1), TP_h=f"{tp.min()}-{tp.max()}/38", FP_d=f"{fp.min()}-{fp.max()}/207",
                    flips_h=fl_h.mean(), flips_d=fl_d.mean(), healthy_p_0_2_0_8=near, boot_SE_last=np.std(bs)))
t = pd.DataFrame(out).round(3); pd.set_option("display.width", 250); print(t.to_string(index=False))
y = np.r_[np.zeros(207), np.ones(38)].astype(int); p = np.r_[np.zeros(200), np.ones(7), np.zeros(21), np.ones(17)]
q = p.copy(); q[-18] = 1
print("1 healthy fixed (17->18/38 TP):", round(f1_score(y, q, average="macro") - f1_score(y, p, average="macro"), 4))
q = p.copy(); q[0] = 1
print("1 diseased flipped to healthy (FP 7->8):", round(f1_score(y, q, average="macro") - f1_score(y, p, average="macro"), 4))
