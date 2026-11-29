import csv, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = {"stage 2 best.pt (current)": ("outputs/repredict_20261126_tile_src/report_rescore_by_view/rescore_by_view.csv", "#9c9c9c"),
     "stage 1 best.pt (frozen backbone)": ("outputs/repredict_20261127_stage1_best/report_rescore_by_view/rescore_by_view.csv", "#257de0")}
G = [("val", "far", "val CCC"), ("val", "near", "val thai_lan"), ("val", "all", "val all"),
     ("test", "far", "test AAA"), ("test", "near", "test thai_lan"), ("test", "all", "test all")]
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
x, wd = np.arange(len(G)), 0.36
for i, (lab, (f, col)) in enumerate(A.items()):
    R = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["rule"] == "f1/view"]
    for ax, m in zip(axes, ("mae", "bias", "f1")):
        v = [[float(r[m]) for r in R if r["split"] == sp and r["view"] == vw] for sp, vw, _ in G]
        xs = x + (i - 0.5) * wd
        ax.bar(xs, [np.mean(q) for q in v], wd * 0.92, color=col, label=lab)
        for xi, q in zip(xs, v):
            ax.plot([xi] * len(q), q, "o", ms=4, color="#191919", mfc="white", mew=1, zorder=3)
for ax, lab in zip(axes, ("count MAE (trees / image)", "bias = pred - GT", "F1 (IoU 0.5)")):
    ax.set_ylabel(lab, fontsize=9); ax.grid(axis="y", color="#e7e7e7", lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[1].axhline(0, color="#191919", lw=0.8); axes[2].set_ylim(0.6, 1)
axes[0].axvline(2.5, color="#666666", lw=0.8, ls=":"); axes[-1].set_xticks(x, [g[2] for g in G], fontsize=9)
axes[0].legend(fontsize=8, frameon=False, loc="upper right")
fig.suptitle("YOLO26n m30 split v5: stage 1 vs stage 2 checkpoint, rule F1 + conf per view chosen on val\n"
             "bar = mean of 3 seeds, dots = each seed; test = diagnosis only", fontsize=10)
fig.tight_layout(); out = "outputs/repredict_20261127_stage1_best/report_rescore_by_view/stage1_vs_stage2.png"
fig.savefig(out, dpi=110); print(out)
