"""Hình 21 của Capstone report, vẽ lại cho bảng chính 11/12 (baseline tiền xử lý YOLO).

Trái: test MAE từng seed (vạch ngang = trung bình). Phải: MAE theo nguồn (thai_lan / AAA), mean ± std 3 seed.
Đọc: outputs/final_protocol_v6/{yoloA_3seeds,frcnn_yp_3seeds,df_yp_3seeds}/scores.csv (split test).
Ghi: outputs/final_protocol_v6/comparison_yoloprep/fig21_seed_domain.png
Chạy từ bất kỳ đâu: python coconut_detection/tools/charts/capstone_fig21_yoloprep.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "final_protocol_v6"
MODELS = {
    "YOLO26n (A)": ("yoloA_3seeds", "#2B7BE4"),
    "Faster R-CNN\n(YOLO-style pre-proc.)": ("frcnn_yp_3seeds", "#F07530"),
    "DeepForest\n(YOLO-style pre-proc.)": ("df_yp_3seeds", "#12B886"),
}
MARK = {42: "o", 43: "s", 44: "^"}


def load(folder):
    d = pd.read_csv(ROOT / folder / "scores.csv")
    d = d[d.split == "test"].copy()
    d["seed"] = d.run.str.extract(r"_s(\d+)$")[0].astype(int)
    assert sorted(d.seed.unique()) == [42, 43, 44], folder
    return d


def main():
    data = {n: load(f) for n, (f, _) in MODELS.items()}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))

    for i, (n, d) in enumerate(data.items()):
        c = MODELS[n][1]
        v = d[d.group == "all"].set_index("seed").mae
        for s, m in MARK.items():
            a1.scatter(i + (s - 43) * 0.12, v[s], marker=m, s=38, color=c, zorder=3,
                       label=f"seed {s}" if i == 0 else None)
            a1.annotate(f"{v[s]:.2f}", (i + (s - 43) * 0.12, v[s]), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7, color="#444")
        a1.hlines(v.mean(), i - 0.3, i + 0.3, color="black", lw=1.2, zorder=2)
        a1.text(i + 0.32, v.mean(), f"mean {v.mean():.2f}", va="center", fontsize=7.5)
    a1.set_xticks(range(len(data)), list(data))
    a1.set_xlim(-0.5, len(data) - 0.3)
    a1.set_ylabel("Test MAE (trees/image)")
    a1.set_title("Test MAE of each seed (line = mean)")
    leg = a1.legend(loc="upper left", fontsize=7.5, frameon=False)
    for h in leg.legend_handles:
        h.set_color("#555")

    w = 0.36
    for j, (g, lab, col) in enumerate([("thai_lan", "thai_lan (100 images)", "#2B7BE4"),
                                       ("youtube", "Images_AAA (38 frames)", "#F07530")]):
        m = [d[d.group == g].mae.mean() for d in data.values()]
        s = [d[d.group == g].mae.std(ddof=1) for d in data.values()]
        x = np.arange(len(data)) + (j - 0.5) * w
        a2.bar(x, m, w, yerr=s, capsize=4, color=col, label=lab, zorder=2)
        for xi, mi, si in zip(x, m, s):
            a2.text(xi, mi + si + 0.2, f"{mi:.2f}", ha="center", fontsize=7.5)
    a2.set_xticks(range(len(data)), list(data))
    a2.set_ylabel("Test MAE (trees/image)")
    a2.set_title("MAE per domain (mean ± std, 3 seeds)")
    a2.legend(loc="upper left", fontsize=7.5, frameon=False)

    for a in (a1, a2):
        a.grid(axis="y", color="#e5e5e5", zorder=0)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = ROOT / "comparison_yoloprep" / "fig21_seed_domain.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print("written", out)


if __name__ == "__main__":
    main()
