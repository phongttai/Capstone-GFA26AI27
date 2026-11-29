import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.entry import enter_project  # noqa: E402

enter_project()
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from classification.evaluation.fair import score_run  # noqa: E402

METRICS = ["macro_F1", "ROC_AUC", "PR_AUC_h", "PR_AUC_d", "F1_h", "F1_d", "R_h", "R_d"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in sorted(r for g in a.runs for r in glob.glob(g)):
        run = Path(run)
        score_run(run)
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        kind = cfg["experiment"]["model"]
        model = cfg["model"].get("arch") or ("convnext_tiny" if kind == "convnext" else kind)
        seed = cfg["experiment"]["seed"]
        rows.append(pd.read_csv(run / "epoch_metrics.csv").assign(model=model, seed=seed))
        rows.append(pd.read_csv(run / "fair_metrics.csv").assign(model=model, seed=seed, epoch="final"))
    d = pd.concat(rows)
    final = d[d.epoch == "final"].drop(columns=["epoch", "phase"], errors="ignore")
    g = final.groupby(["model", "split", "rule"])
    summ = g[METRICS + ["MCC", "kappa", "balanced_acc"]].agg(["mean", "std"]).round(4)
    summ.insert(0, ("n_seeds", ""), g.size())
    summ.to_csv(out / "final_mean_std.csv")
    ep = d[d.epoch != "final"].assign(epoch=lambda x: x.epoch.astype(int))
    curve = ep.groupby(["model", "split", "epoch"])[METRICS].agg(["mean", "std"]).round(4)
    curve.to_csv(out / "epoch_mean_std.csv")
    show = ["macro_F1", "ROC_AUC", "PR_AUC_h", "PR_AUC_d"]
    fig, ax = plt.subplots(len(show), 2, figsize=(10, 2.6 * len(show)), sharex=True, sharey="row")
    for j, s in enumerate(["val", "test"]):
        for i, m in enumerate(show):
            for k, (model, c) in enumerate(curve.loc[(slice(None), s), m].groupby(level="model")):
                x = c.index.get_level_values("epoch")
                ax[i, j].plot(x, c["mean"], color=COLORS[k], lw=2, label=model)
                ax[i, j].fill_between(x, c["mean"] - c["std"], c["mean"] + c["std"], color=COLORS[k], alpha=0.15, lw=0)
            ax[i, j].set_title(f"{s}: {m}" + (" (test: recorded only)" if s == "test" and i == 0 else ""), fontsize=9)
            ax[i, j].grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    for j in range(2):
        ax[-1, j].set_xlabel("epoch")
    fig.suptitle("mean ± std over seeds; ROC-AUC is the same for both classes, PR-AUC per class", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "epoch_curves.png", dpi=130)
    print(summ.to_string())


if __name__ == "__main__":
    main()
