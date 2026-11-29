import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: E402

from classification.evaluation.metrics import apply_threshold, select_threshold  # noqa: E402
from classification.preprocessing import images  # noqa: E402
from error_analysis import MODEL_CFG, test_probs  # noqa: E402
from shared.config import load_config  # noqa: E402
from shared.run import get_logger  # noqa: E402


def labels(root: Path, split: str) -> dict:
    return {p.name: c for p, c in images.list_images(root, split)}


def scores(y, yhat) -> dict:
    return {
        "macro_f1": f1_score(y, yhat, average="macro"),
        "acc": float((y == yhat).mean()),
        "R_healthy": recall_score(y, yhat, pos_label=1, zero_division=0),
        "P_healthy": precision_score(y, yhat, pos_label=1, zero_division=0),
        "R_diseased": recall_score(y, yhat, pos_label=0, zero_division=0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--eval_config", default="detection/configs/evaluation/final_eval_clahe_once.yaml"
    )
    ap.add_argument("--new_root", required=True)
    ap.add_argument("--out", default="outputs/analysis/cls_relabel_check")
    a = ap.parse_args()
    log, out = get_logger(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = yaml.safe_load(Path(a.eval_config).read_text(encoding="utf-8"))["classification"]["runs"]

    pf = out / "probs.csv"
    if pf.exists():
        probs = pd.read_csv(pf)
    else:
        rows = []
        for r in map(Path, runs):
            m = json.loads((r / "metrics.json").read_text(encoding="utf-8"))
            name, cfgf = MODEL_CFG[m["experiment"]]
            cfg = load_config(cfgf, [])
            thr = json.loads((r / "metrics_threshold.json").read_text(encoding="utf-8"))[
                "threshold"
            ]["threshold"]
            for split in ("val", "test"):
                for f, p in test_probs(cfg, r, log, split).items():
                    rows.append(
                        {
                            "model": name,
                            "seed": m["seed"],
                            "split": split,
                            "file": f,
                            "p_healthy": p,
                            "old_thr": thr,
                        }
                    )
            old_root = Path(cfg["data"]["root"])
        probs = pd.DataFrame(rows)
        for split in ("val", "test"):
            k = probs.split == split
            probs.loc[k, "old"] = probs.loc[k, "file"].map(labels(old_root, split))
        probs.to_csv(pf, index=False)
    for split in ("val", "test"):
        k = probs.split == split
        probs.loc[k, "new"] = (
            probs.loc[k, "file"].map(labels(Path(a.new_root), split)).fillna("skip")
        )

    met = []
    for (model, seed), g in probs.groupby(["model", "seed"]):
        v, t = g[g.split == "val"], g[g.split == "test"]
        vn = v[v.new != "skip"]
        new_thr = select_threshold(
            (vn.new == "healthy").astype(int).to_numpy(), np.c_[1 - vn.p_healthy, vn.p_healthy], 1
        )["threshold"]
        for lab in ("old", "new"):
            tt = t[t[lab] != "skip"]
            y = (tt[lab] == "healthy").astype(int).to_numpy()
            for rule, thr in (
                ("argmax", 0.5),
                ("old_val_thr", g.old_thr.iloc[0]),
                ("new_val_thr", new_thr),
            ):
                if lab == "old" and rule == "new_val_thr":
                    continue
                yhat = np.asarray(apply_threshold(tt.p_healthy.to_numpy(), thr, 1))
                met.append(
                    {
                        "model": model,
                        "seed": seed,
                        "labels": lab,
                        "rule": rule,
                        "thr": round(float(thr), 3),
                        "n": len(tt),
                        "n_healthy": int(y.sum()),
                        **scores(y, yhat),
                    }
                )
    met = pd.DataFrame(met)
    met.round(4).to_csv(out / "metrics.csv", index=False)
    summ = (
        met.groupby(["model", "labels", "rule"])
        .agg(["mean", "std"])
        .drop(columns=["seed", "n", "n_healthy"], level=0)
    )
    summ.round(3).to_csv(out / "metrics_summary.csv")
    print(summ.round(3).to_string())

    t = probs[probs.split == "test"].copy()
    t["pred_healthy_argmax"] = (t.p_healthy >= 0.5).astype(int)
    tr = (
        t.groupby(["old", "new", "model"])
        .agg(
            n=("file", "nunique"),
            mean_p_healthy=("p_healthy", "mean"),
            share_pred_healthy=("pred_healthy_argmax", "mean"),
        )
        .reset_index()
    )
    tr.round(3).to_csv(out / "transitions.csv", index=False)
    print(tr.round(3).to_string())


if __name__ == "__main__":
    main()
