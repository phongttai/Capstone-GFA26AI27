import argparse, glob, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project

enter_project()
import numpy as np, pandas as pd
from classification.evaluation.metrics import select_threshold
from classification.scripts.eval_seeds_v4 import metrics


def stop_epoch(f1: pd.Series, patience: int) -> tuple[int, int]:
    best, best_ep = -1.0, 0
    for ep, v in f1.items():
        if v >= best:
            best, best_ep = v, ep
        if ep - best_ep >= patience:
            return best_ep, ep
    return best_ep, int(f1.index[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--patience", nargs="+", type=int, default=[5])
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--data", default="data/leaf_v4/sq1024_from_orig")
    ap.add_argument("--out", default="outputs/analysis/cls_v4_seeds/yolo26n_r1024_earlystop")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    items = {
        s: [
            (str(p), c)
            for c in ("diseased", "healthy")
            for p in sorted((Path(a.data) / s / c).iterdir())
        ]
        for s in ("val", "test")
    }
    y = {s: np.array([c == "healthy" for _, c in items[s]]).astype(int) for s in items}
    cache, rows, plan = {}, [], []
    for run in sorted(r for g in a.runs for r in glob.glob(g)):
        seed = int(Path(run).name.rsplit("_s", 1)[1])
        w = Path(run) / "ultralytics" / "weights"
        res = pd.read_csv(Path(run) / "ultralytics" / "results.csv")
        res.columns = [c.strip() for c in res.columns]
        f1 = res.set_index("epoch")["metrics/macro_f1"]
        for P in a.patience:
            b, s_ep = stop_epoch(f1, P)
            plan.append(
                dict(
                    seed=seed,
                    patience=P,
                    best_epoch=b,
                    best_val_f1_log=round(f1[b], 4),
                    stop_epoch=s_ep,
                    val_f1_log_at_stop=round(f1[s_ep], 4),
                )
            )
            for kind, ep in (("stop (last.pt)", s_ep), ("best (best.pt)", b)):
                key = (seed, ep)
                if key not in cache:
                    ck = w / ("last.pt" if ep == int(f1.index[-1]) else f"epoch{ep - 1}.pt")
                    m = YOLO(str(ck))
                    h = [i for i, n in m.names.items() if n == "healthy"][0]
                    cache[key] = {
                        s: np.array(
                            [
                                float(r.probs.data[h])
                                for i in range(0, len(items[s]), 8)
                                for r in m.predict(
                                    [f for f, _ in items[s][i : i + 8]],
                                    imgsz=a.imgsz,
                                    device="cpu",
                                    verbose=False,
                                )
                            ]
                        )
                        for s in items
                    }
                    print(f"s{seed} epoch {ep} scored", flush=True)
                    del m
                p = cache[key]
                t = select_threshold(y["val"], np.c_[1 - p["val"], p["val"]], 1)["threshold"]
                for s in ("val", "test"):
                    for rule, thr in (("0.5", 0.5), ("val_thr", t)):
                        rows.append(
                            dict(
                                seed=seed,
                                patience=P,
                                ckpt=kind,
                                epoch=ep,
                                split=s,
                                rule=rule,
                                thr=round(thr, 3),
                                **metrics(y[s], p[s], thr),
                            )
                        )
    pl = pd.DataFrame(plan)
    pl.to_csv(out / "stop_epochs.csv", index=False)
    d = pd.DataFrame(rows)
    d.round(4).to_csv(out / "per_seed.csv", index=False)
    num = [c for c in d.columns if c not in ("seed", "patience", "ckpt", "split", "rule", "epoch")]
    g = d.groupby(["patience", "ckpt", "split", "rule"])[num]
    summ = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    summ.to_csv(out / "summary.csv")
    pd.set_option("display.width", 250)
    print(pl.to_string(index=False))
    print(
        d[d.rule == "0.5"][
            [
                "seed",
                "patience",
                "ckpt",
                "epoch",
                "split",
                "macro_F1",
                "F1_h",
                "P_h",
                "R_h",
                "P_d",
                "R_d",
                "kappa",
                "ROC_AUC",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        summ[
            ["macro_F1", "F1_h", "P_h", "R_h", "P_d", "R_d", "kappa", "MCC", "ROC_AUC", "PR_AUC_h"]
        ].to_string()
    )


if __name__ == "__main__":
    main()
