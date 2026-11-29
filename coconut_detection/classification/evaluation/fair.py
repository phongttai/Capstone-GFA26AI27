from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.metrics import precision_recall_fscore_support as prf

from classification.evaluation.metrics import select_threshold


def ece(p, y):
    conf = np.maximum(p, 1 - p)
    pred = p >= 0.5
    e = 0
    for lo in np.arange(0.5, 1, 0.05):
        s = (conf >= lo) & (conf < lo + 0.05 + (1e-9 if lo >= 0.95 else 0))
        if s.any():
            e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return e


def metrics(y, p, t):
    yh = (p >= t).astype(int)
    pr, rc, f1, _ = prf(y, yh, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y, yh, labels=[0, 1])
    return dict(
        macro_F1=f1_score(y, yh, average="macro", zero_division=0),
        F1_h=f1[1],
        P_h=pr[1],
        R_h=rc[1],
        F1_d=f1[0],
        P_d=pr[0],
        R_d=rc[0],
        balanced_acc=balanced_accuracy_score(y, yh),
        MCC=matthews_corrcoef(y, yh),
        kappa=cohen_kappa_score(y, yh),
        ROC_AUC=roc_auc_score(y, p),
        PR_AUC_h=average_precision_score(y, p),
        PR_AUC_d=average_precision_score(1 - y, 1 - p),
        Brier=brier_score_loss(y, p),
        ECE=ece(p, y),
        TN=cm[0, 0],
        FP_d_as_h=cm[0, 1],
        FN_h_as_d=cm[1, 0],
        TP_h=cm[1, 1],
    )


def score_run(run_dir: Path, log=None) -> None:
    run_dir = Path(run_dir)
    pred = pd.read_csv(run_dir / "predictions.csv")
    lab = dict(zip(pred.file, (pred.label == "healthy").astype(int)))
    split = {s: g for s, g in pred.groupby("split")}
    yv, pv = (split["val"].label == "healthy").astype(int).to_numpy(), split["val"].p_healthy.to_numpy()
    t = select_threshold(yv, np.c_[1 - pv, pv], 1)["threshold"]
    rows = [
        dict(split=s, rule=rule, thr=round(thr, 3), **metrics((g.label == "healthy").astype(int).to_numpy(),
                                                             g.p_healthy.to_numpy(), thr))
        for s, g in split.items()
        for rule, thr in (("0.5", 0.5), ("val_thr", t))
    ]
    pd.DataFrame(rows).round(4).to_csv(run_dir / "fair_metrics.csv", index=False)
    ep_rows = []
    for f in sorted(run_dir.glob("phase*/*_probs_epochs.csv")):
        s = f.name.split("_probs_epochs")[0]
        d = pd.read_csv(f)
        d = d.drop_duplicates("epoch", keep="last")
        y = np.array([lab[c] for c in d.columns[1:]])
        for _, r in d.iterrows():
            ep_rows.append(dict(phase=f.parent.name, epoch=int(r.epoch), split=s,
                                **metrics(y, r.iloc[1:].to_numpy(float), 0.5)))
    if ep_rows:
        pd.DataFrame(ep_rows).round(4).to_csv(run_dir / "epoch_metrics.csv", index=False)
    if log:
        for r in rows:
            log.info(f"fair {r['split']} @{r['rule']} ({r['thr']}): macro-F1 {r['macro_F1']:.4f} F1_h {r['F1_h']:.4f} "
                     f"ROC-AUC {r['ROC_AUC']:.4f} PR-AUC {r['PR_AUC_h']:.4f} MCC {r['MCC']:.4f}")
