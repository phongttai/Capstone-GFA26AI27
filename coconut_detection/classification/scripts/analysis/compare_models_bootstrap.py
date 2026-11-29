import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MODELS = {"YOLO": "yolo26n_r1024", "ConvNeXt": "convnext_tiny_r1024", "EffNet": "efficientnetv2s_r1024"}
PAIRS = (("ConvNeXt", "YOLO"), ("EffNet", "YOLO"), ("ConvNeXt", "EffNet"))


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp, fp = (pred & y).sum(), (pred & ~y).sum()
    fn, tn = (~pred & y).sum(), (~pred & ~y).sum()
    f1 = lambda a, b, c: 2 * a / (2 * a + b + c) if a + b + c else 0.0
    return (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/analysis/cls_v4_seeds")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    root = Path(args.dir)

    probs = {}
    for name, folder in MODELS.items():
        p = pd.read_csv(root / folder / "probs.csv").query("split == 'test'")
        probs[name] = p.pivot_table(index="file", columns="seed", values="p_healthy")
        labels = p.drop_duplicates("file").set_index("file").label
    files = probs["YOLO"].index
    y = (labels.loc[files] == "healthy").values
    scores = {name: t.loc[files].values for name, t in probs.items()}
    n_seeds = scores["YOLO"].shape[1]

    rng = np.random.default_rng(0)
    rows = []
    for a, b in PAIRS:
        d_f1, d_auc = [], []
        for _ in range(args.n_boot):
            i = rng.integers(0, len(y), len(y))
            if y[i].sum() == 0:
                continue
            f1 = {m: np.mean([macro_f1(y[i], scores[m][i, s] >= 0.5) for s in range(n_seeds)]) for m in (a, b)}
            auc = {m: np.mean([roc_auc_score(y[i], scores[m][i, s]) for s in range(n_seeds)]) for m in (a, b)}
            d_f1.append(f1[a] - f1[b])
            d_auc.append(auc[a] - auc[b])
        for metric, v in (("macro_F1", d_f1), ("ROC_AUC", d_auc)):
            v = np.array(v)
            rows.append(dict(model_a=a, model_b=b, metric=metric, diff_mean=v.mean(), ci95_low=np.percentile(v, 2.5),
                             ci95_high=np.percentile(v, 97.5), p_diff_le_0=np.mean(v <= 0)))
    out = pd.DataFrame(rows).round(3)
    (root / "comparison").mkdir(exist_ok=True)
    out.to_csv(root / "comparison" / "bootstrap_test.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
