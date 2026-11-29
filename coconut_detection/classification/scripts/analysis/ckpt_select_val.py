import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

K = "outputs/kaggle"
BASE = {
    "ConvNeXt": f"{K}/cls_b_convnext_tiny_v4_r1024/outputs/runs/*_s?/phase1_full_finetune/val_probs_epochs.csv",
    "EffNet": f"{K}/cls_b_efficientnetv2s_v4_r1024/outputs/runs/*_s?/phase1_full_finetune/val_probs_epochs.csv",
}
YOLO = {
    0: "outputs/analysis/cls_v4_fixed_noes/s0_r1024_lr0.001_epochs_val_probs.csv",
    1: "outputs/analysis/cls_v4_seeds/ckpt_select/yolo_s1_epochs_val_probs.csv",
    2: "outputs/analysis/cls_v4_seeds/ckpt_select/yolo_s2_epochs_val_probs.csv",
}
VAL = Path("data/leaf_v4/sq1024_from_orig/val")


def load():
    lab = {p.name: int(c == "healthy") for c in ("diseased", "healthy") for p in (VAL / c).iterdir()}
    runs = {}
    for m, g in BASE.items():
        for f in sorted(glob.glob(g)):
            seed = int(Path(f).parents[1].name.rsplit("_s", 1)[1])
            d = pd.read_csv(f).set_index("epoch")
            runs[(m, seed)] = d[~d.index.duplicated(keep="last")].loc[1:50]
    for seed, f in YOLO.items():
        if Path(f).exists():
            d = pd.read_csv(f, index_col=0).drop(columns=["last", "label"])
            d.columns = d.columns.astype(int)
            runs[("YOLO", seed)] = d.T.loc[1:50]
    return runs, lab


def per_epoch(P, y):
    rows = []
    for ep, p in P.iterrows():
        p = p.to_numpy()
        rows.append(
            dict(
                epoch=ep,
                macro_f1=f1_score(y, p >= 0.5, average="macro"),
                roc_auc=roc_auc_score(y, p),
                pr_auc=average_precision_score(y, p),
                log_loss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            )
        )
    return pd.DataFrame(rows).set_index("epoch")


def smooth(s):
    return s.rolling(3, center=True, min_periods=1).mean()


RULES = {
    "last (epoch 50)": lambda m: m.index[-1],
    "max macro-F1": lambda m: m["macro_f1"].idxmax(),
    "max macro-F1 (TB 3 epoch)": lambda m: smooth(m["macro_f1"]).idxmax(),
    "max ROC-AUC": lambda m: m["roc_auc"].idxmax(),
    "max PR-AUC": lambda m: m["pr_auc"].idxmax(),
    "max PR-AUC (TB 3 epoch)": lambda m: smooth(m["pr_auc"]).idxmax(),
    "min val loss": lambda m: m["log_loss"].idxmin(),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_split", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, lab = load()
    rows, curves = [], []
    for (m, seed), P in runs.items():
        y = np.array([lab[c] for c in P.columns])
        full = per_epoch(P, y)
        curves.append(full.assign(model=m, seed=seed).reset_index())
        sss = StratifiedShuffleSplit(n_splits=a.n_split, test_size=0.5, random_state=0)
        for i, (ia, ib) in enumerate(sss.split(y, y)):
            ma, mb = per_epoch(P.iloc[:, ia], y[ia]), per_epoch(P.iloc[:, ib], y[ib])
            for rule, pick in {**RULES, "oracle (best on B)": None}.items():
                ep = mb["macro_f1"].idxmax() if pick is None else pick(ma)
                rows.append(dict(model=m, seed=seed, split=i, rule=rule, epoch=ep, **mb.loc[ep].to_dict()))
        print(f"{m} s{seed} done", flush=True)
    pd.concat(curves).round(4).to_csv(out / "val_metrics_per_epoch.csv", index=False)
    d = pd.DataFrame(rows)
    d.to_csv(out / "split_half_raw.csv", index=False)
    seed_mean = d.groupby(["model", "rule", "seed"]).mean(numeric_only=True).reset_index()
    summ = seed_mean.groupby(["model", "rule"]).agg(
        macro_f1_B=("macro_f1", "mean"),
        macro_f1_B_std_seed=("macro_f1", "std"),
        pr_auc_B=("pr_auc", "mean"),
        roc_auc_B=("roc_auc", "mean"),
        epoch_mean=("epoch", "mean"),
    )
    spread = d.groupby(["model", "rule"])["epoch"].std().rename("epoch_std_split")
    summ = summ.join(spread).round(4)
    summ.to_csv(out / "summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
