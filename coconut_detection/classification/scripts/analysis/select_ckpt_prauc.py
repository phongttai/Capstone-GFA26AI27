"""Secondary analysis: choose the classifier checkpoint by val AP_healthy (3-epoch smoothed) and a threshold on val,
then score test. Rules: outputs/analysis/cls_v4_seeds_e50/prauc_selection/protocol_frozen.json.

Uses the per-epoch probabilities saved on Kaggle (no prediction is run here):
  python classification/scripts/analysis/select_ckpt_prauc.py
Writes val_choices.csv (val only) before any test number, then test_per_run.csv, test_summary.csv, val_curves.png.
"""
import glob
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

OUT = Path("outputs/analysis/cls_v4_seeds_e50/prauc_selection")
RUNS = {
    "ConvNeXt-T": "outputs/kaggle/cls_b_convnext_tiny_v4_r1024_e50/outputs/runs/*_s[0-9]",
    "EfficientNetV2-S": "outputs/kaggle/cls_b_efficientnetv2s_v4_r1024_e50/outputs/runs/*_s[0-9]",
    "YOLO26n-cls": "outputs/kaggle/cls_yolo_r1024_epoch_scores/yolo_epochs/*",
}


def load(run: str, split: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-epoch P(healthy) (rows = epochs, columns = files) and y (1 = healthy) in the same column order."""
    probs = pd.read_csv(glob.glob(f"{run}/phase*/{split}_probs_epochs.csv")[0]).set_index("epoch")
    lab = pd.read_csv(f"{run}/predictions.csv").query("split == @split").set_index("file").label
    return probs, (lab.loc[probs.columns].values == "healthy").astype(int)


def scores(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    tp, fp, fn = ((pred == 1) & (y == 1)).sum(), ((pred == 1) & (y == 0)).sum(), ((pred == 0) & (y == 1)).sum()
    return {"macro_F1": f1_score(y, pred, average="macro"), "F1_h": f1_score(y, pred),
            "P_h": tp / max(tp + fp, 1), "R_h": tp / max(tp + fn, 1), "R_d": ((pred == 0) & (y == 0)).sum() / (y == 0).sum(),
            "ROC_AUC": roc_auc_score(y, p), "AP_h": average_precision_score(y, p), "kappa": cohen_kappa_score(y, pred)}


def pick_thresholds(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    cands = np.unique(np.append(p, 0.5))
    mf1 = np.array([f1_score(y, (p >= t).astype(int), average="macro") for t in cands])
    best = cands[mf1 == mf1.max()]
    t1 = float(best[np.argmin(np.abs(best - 0.5))])
    rd = np.array([((p < t) & (y == 0)).sum() / (y == 0).sum() for t in cands])
    rh = np.array([((p >= t) & (y == 1)).sum() / (y == 1).sum() for t in cands])
    ok = rd >= 0.95
    t2 = float(cands[ok][rh[ok] == rh[ok].max()].max()) if ok.any() else float("nan")
    return t1, t2


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    choices, curves = [], {}
    for model, pat in RUNS.items():                       # 1) VAL ONLY: epoch + thresholds
        for run in sorted(glob.glob(pat)):
            seed = run.rstrip("/")[-2:]
            pv, yv = load(run, "val")
            ap = pd.Series([average_precision_score(yv, pv.loc[e].values) for e in pv.index], index=pv.index)
            sm = ap.rolling(3, center=True, min_periods=1).mean()
            top = sm[np.isclose(sm, sm.max(), atol=1e-9)].index
            ep = int(max(top, key=lambda e: (ap[e], e)))
            t1, t2 = pick_thresholds(yv, pv.loc[ep].values)
            curves[(model, seed)] = (ap, sm)
            choices.append({"model": model, "seed": seed, "run": run, "epoch": ep, "warmup": ep <= 3,
                            "val_AP_h_smoothed": sm[ep], "val_AP_h": ap[ep], "val_AP_h_epoch50": ap[50],
                            "T1_macroF1": t1, "T2_Rd95": t2})
    ch = pd.DataFrame(choices)
    ch.to_csv(OUT / "val_choices.csv", index=False)
    print(ch.drop(columns="run").round(3).to_string(index=False))

    rows = []                                              # 2) TEST, with the frozen choices
    for c in ch.itertuples():
        pt, yt = load(c.run, "test")
        pv, yv = load(c.run, "val")
        for name, ep, thr in (("epoch50@0.5", 50, 0.5), ("AP-epoch@0.5", c.epoch, 0.5),
                              ("AP-epoch@T1", c.epoch, c.T1_macroF1), ("AP-epoch@T2", c.epoch, c.T2_Rd95)):
            for split, p, y in (("val", pv.loc[ep].values, yv), ("test", pt.loc[ep].values, yt)):
                rows.append({"model": c.model, "seed": c.seed, "setting": name, "split": split, "epoch": ep,
                             "threshold": thr, **scores(y, p, thr)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "test_per_run.csv", index=False)
    met = ["macro_F1", "F1_h", "P_h", "R_h", "R_d", "ROC_AUC", "AP_h", "kappa"]
    summ = res.groupby(["model", "setting", "split"])[met].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(OUT / "test_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, model in zip(axes, RUNS):
        for (m, seed), (ap, sm) in curves.items():
            if m == model:
                line, = ax.plot(ap.index, ap.values, alpha=0.3)
                ax.plot(sm.index, sm.values, color=line.get_color(), label=f"s{seed[-1]} (3-epoch mean)")
                ep = int(ch.query("model == @model and seed == @seed").epoch.iloc[0])
                ax.scatter([ep], [sm[ep]], color=line.get_color(), zorder=3)
        ax.set_title(model); ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[0].set_ylabel("val AP (healthy positive)")
    fig.tight_layout(); fig.savefig(OUT / "val_curves.png", dpi=120)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
