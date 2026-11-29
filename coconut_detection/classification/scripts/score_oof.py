import argparse, sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
)
from ultralytics import YOLO
from classification.evaluation.metrics import select_threshold
from classification.preprocessing.images import _square


def scores(y, p, t):
    yh = (p >= t).astype(int)
    pr, rc, f1, n = precision_recall_fscore_support(y, yh, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(
        thr=t,
        n=len(y),
        n_healthy=int(y.sum()),
        auc=roc_auc_score(y, p),
        ap_healthy=average_precision_score(y, p),
        macro_f1=f1_score(y, yh, average="macro"),
        acc=(yh == y).mean(),
        P_dis=pr[0],
        R_dis=rc[0],
        F1_dis=f1[0],
        P_h=pr[1],
        R_h=rc[1],
        F1_h=f1[1],
        TN_dis_ok=tn,
        FP_dis_as_h=fp,
        FN_h_as_dis=fn,
        TP_h_ok=tp,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument(
        "--only", type=int, nargs="*", help="score these folds only (partial, preliminary)"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool, out = Path(a.pool), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(pool / "folds.csv")
    if a.only:
        folds = folds[folds.fold.isin(a.only) | (folds.fold < 0)]
    sq = Path(f"{pool}_sq{a.imgsz}")
    for r in folds.itertuples():
        d = sq / r.orig_split / r.label / r.file
        if not d.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            _square(pool / r.orig_split / r.label / r.file, d, a.imgsz)
    rows = []
    for k in sorted(folds.fold[folds.fold >= 0].unique()):
        run = next(Path(a.runs).glob(f"{a.exp.format(k=k)}/**/runs/*_s0"))
        v = folds[folds.fold == k]
        for ck in ("best", "last"):
            m = YOLO(str(run / "ultralytics" / "weights" / f"{ck}.pt"))
            h = [i for i, n in m.names.items() if n == "healthy"][0]
            paths = [str(sq / r.orig_split / r.label / r.file) for r in v.itertuples()]
            p = [
                float(x.probs.data[h])
                for i in range(0, len(paths), 64)
                for x in m.predict(paths[i : i + 64], imgsz=a.imgsz, device="cpu", verbose=False)
            ]
            rows.append(v.assign(ckpt=ck, model_fold=k, run=run.name, p_healthy=p))
    oof = pd.concat(rows, ignore_index=True)
    assert (oof.model_fold == oof.fold).all() and not oof.duplicated(["file", "ckpt"]).any()
    assert len(oof) == 2 * (folds.fold >= 0).sum()
    oof.to_csv(out / "oof_probs.csv", index=False)
    res = []
    for ck, g in oof.groupby("ckpt"):
        y, p = (g.label == "healthy").to_numpy().astype(int), g.p_healthy.to_numpy()
        t = select_threshold(y, np.c_[1 - p, p], 1)["threshold"]
        for name, thr in (("0.5", 0.5), ("oof_thr", t)):
            res.append(dict(ckpt=ck, subset="all OOF", rule=name, **scores(y, p, thr)))
            old = (
                g.source == "old"
            ).to_numpy()
            res.append(
                dict(ckpt=ck, subset="old photos only", rule=name, **scores(y[old], p[old], thr))
            )
            for k, gk in g.groupby(
                "fold"
            ):
                yk = (gk.label == "healthy").to_numpy().astype(int)
                res.append(
                    dict(
                        ckpt=ck,
                        subset=f"fold {k}",
                        rule=name,
                        **scores(yk, gk.p_healthy.to_numpy(), thr),
                    )
                )
        pr, rc, _ = precision_recall_curve(y, p)
        plt.plot(rc, pr, label=f"{ck}.pt (AP {average_precision_score(y, p):.3f})")
    plt.xlabel("recall healthy")
    plt.ylabel("precision healthy")
    plt.title("OOF precision-recall, class healthy")
    plt.axhline(y.mean(), ls="--", c="grey", lw=1, label=f"chance ({y.mean():.3f})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(out / "oof_pr_healthy.png", dpi=130, bbox_inches="tight")
    r = pd.DataFrame(res).round(3)
    r.to_csv(out / "oof_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.to_string(index=False))


if __name__ == "__main__":
    main()
