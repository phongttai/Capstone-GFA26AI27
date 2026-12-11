"""Hình 20, 22, 25 của Capstone report, vẽ lại cho bảng chính 11/12 (baseline tiền xử lý YOLO). Hình 21: capstone_fig21_yoloprep.py.

Hình 20: test MAE / F1 / mAP50, mean ± std 3 seed   ← final_protocol_v6/{yoloA,frcnn_yp,df_yp}_3seeds/scores.csv
Hình 22: throughput + bộ nhớ GPU đỉnh trên T4      ← final_protocol_v6/comparison_yoloprep/comparison.csv
         (Faster R-CNN tiền xử lý YOLO train trên AWS, chưa đo T4 → ghi "not measured", không vẽ cột)
Hình 25: test MAE / F1 FP32 (GPU) và INT8 (CPU), seed 42
         ← FP32: *_3seeds/scores.csv (run _s42); INT8: cpu_int8_v6/score_yolo, cpu_int8_v6_yoloprep/score_{frcnn,df}
Ghi: outputs/final_protocol_v6/comparison_yoloprep/fig{20,22,25}_*.png
Chạy: python coconut_detection/tools/charts/capstone_figs_yoloprep.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[2] / "outputs"
P6 = O / "final_protocol_v6"
OUT = P6 / "comparison_yoloprep"
NAMES = ["YOLO26n", "F. R-CNN\n(YOLO-style)", "DeepForest\n(YOLO-style)"]
COL = ["#2B7BE4", "#F07530", "#12B886"]
FP32 = ["yoloA_3seeds", "frcnn_yp_3seeds", "df_yp_3seeds"]
INT8 = [O / "cpu_int8_v6/score_yolo", O / "cpu_int8_v6_yoloprep/score_frcnn", O / "cpu_int8_v6_yoloprep/score_df"]
FP, I8 = "#2B7BE4", "#F07530"


def test_all(path):
    d = pd.read_csv(Path(path) / "scores.csv")
    return d[(d.split == "test") & (d.group == "all")]


def style(a, title):
    a.set_title(title, fontsize=9.5)
    a.grid(axis="y", color="#e5e5e5", zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(labelsize=8)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("written", OUT / name)


def fig20():
    d = [test_all(P6 / f) for f in FP32]
    assert all(len(x) == 3 for x in d)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, (m, t, lo, fmt) in zip(axs, [("mae", "MAE (trees/image) ↓", 0, "{:.2f}"), ("f1", "F1 ↑", 0.75, "{:.3f}"),
                                        ("map50", "mAP50 ↑", 0.75, "{:.3f}")]):
        mu = [x[m].mean() for x in d]
        sd = [x[m].std(ddof=1) for x in d]
        a.bar(range(3), mu, 0.62, yerr=sd, capsize=4, color=COL, zorder=2)
        for i, (u, s) in enumerate(zip(mu, sd)):
            a.text(i, u + s + (0.06 if m == "mae" else 0.003), fmt.format(u), ha="center", fontsize=7.5)
        a.set_xticks(range(3), NAMES)
        a.set_ylim(lo, max(np.add(mu, sd)) * (1.18 if m == "mae" else 1.03))
        style(a, t)
    save(fig, "fig20_final_detection.png")


def fig22():
    c = pd.read_csv(OUT / "comparison.csv")
    assert len(c) == 3
    fps, mem = c["FPS"].to_numpy(), c["peak GPU MB"].to_numpy()
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.2))
    for a, v, t, fmt in [(axs[0], fps, "Throughput on Tesla T4 (images/s) ↑", "{:.2f}"),
                         (axs[1], mem, "Peak GPU memory (MB) ↓", "{:.0f}")]:
        top = np.nanmax(v)
        for i, x in enumerate(v):
            if np.isnan(x):
                a.text(i, top * 0.08, "not measured\non T4\n(trained on AWS)", ha="center", fontsize=7, color="#666")
            else:
                a.bar(i, x, 0.62, color=COL[i], zorder=2)
                a.text(i, x + top * 0.02, fmt.format(x), ha="center", fontsize=7.5)
        a.set_xticks(range(3), NAMES)
        a.set_ylim(0, top * 1.15)
        style(a, t)
    save(fig, "fig22_t4_throughput_memory.png")


def fig25():
    fp = []
    for f in FP32:
        d = test_all(P6 / f)
        fp.append(d[d.run.str.endswith("_s42")].iloc[0])
    i8 = [test_all(p).iloc[0] for p in INT8]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    w = 0.36
    for a, m, t, lo, fmt in [(axs[0], "mae", "Test MAE (trees/image) ↓", 0, "{:.2f}"),
                             (axs[1], "f1", "Test F1 ↑", 0.75, "{:.3f}")]:
        for j, (rows, col, lab) in enumerate([(fp, FP, "FP32 (GPU)"), (i8, I8, "INT8 (CPU)")]):
            v = [r[m] for r in rows]
            x = np.arange(3) + (j - 0.5) * w
            a.bar(x, v, w, color=col, label=lab, zorder=2)
            for xi, vi in zip(x, v):
                a.text(xi, vi + (0.06 if m == "mae" else 0.002), fmt.format(vi), ha="center", fontsize=7)
        a.set_xticks(range(3), NAMES)
        a.set_ylim(lo, max(max(r[m] for r in fp), max(r[m] for r in i8)) * (1.2 if m == "mae" else 1.04))
        style(a, t)
    axs[0].legend(loc="upper left", fontsize=7.5, frameon=False)
    save(fig, "fig25_int8_seed42.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig20()
    fig22()
    fig25()
