import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "outputs"
OUT = O / "charts_20261129"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": TXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})

DET = {"YOLO26n": ("yoloA_3seeds", BLUE), "Faster R-CNN": ("frcnn_3seeds", ORANGE), "DeepForest": ("df_3seeds", AQUA)}
CLS = {"YOLO26n-cls": ("yolo26n_r1024", BLUE), "ConvNeXt-Tiny": ("convnext_tiny_r1024", ORANGE),
       "EfficientNetV2-S": ("efficientnetv2s_r1024", AQUA)}


def save(fig, name, title):
    fig.suptitle(title, x=0.01, y=1 + 0.45 / fig.get_figheight(), ha="left", fontsize=12, fontweight="bold",
                 color=TXT)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("->", OUT / name)


def bars_with_seeds(ax, names, colors, per_seed, title, lower_better, fmt="{:.3f}"):
    x = np.arange(len(names))
    means = [np.mean(v) for v in per_seed]
    stds = [np.std(v, ddof=1) if len(v) > 1 else 0 for v in per_seed]
    ax.bar(x, means, width=0.55, color=colors, edgecolor="white", linewidth=2)
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor=TXT, elinewidth=1, capsize=3)
    for i, v in enumerate(per_seed):
        ax.scatter(np.full(len(v), x[i]) + np.linspace(-0.12, 0.12, len(v)), v, s=14, color="white",
                   edgecolor=TXT, linewidth=0.8, zorder=3)
    hi = [max(m + s, np.max(v)) for m, s, v in zip(means, stds, per_seed)]
    top = max(hi)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(x[i], hi[i] + top * 0.03, fmt.format(m) + (f"\n± {fmt.format(s)}" if s else ""), ha="center",
                va="bottom", fontsize=7.5, color=TXT)
    ax.set_xticks(x, names, rotation=0, fontsize=7.5)
    ax.set_ylim(0, top * 1.28)
    ax.set_title(title + ("  (↓ tốt hơn)" if lower_better else "  (↑ tốt hơn)"), fontsize=9)
    ax.grid(axis="x", visible=False)


def det_seeds(folder):
    d = pd.read_csv(O / "final_protocol_v6" / folder / "scores.csv")
    return d[d.split == "test"]


def chart_det_final():
    metrics = [("mae", "all", "MAE đếm, toàn test", True), ("f1", "all", "F1 (IoU 0,5)", False),
               ("map50", "all", "mAP50", False), ("mae", "thai_lan", "MAE thai_lan (bay gần)", True),
               ("mae", "youtube", "MAE AAA (bay xa)", True)]
    fig, axs = plt.subplots(1, 5, figsize=(16, 3.8))
    for ax, (m, g, t, low) in zip(axs, metrics):
        vals = [(lambda d: d[d.group == g][m].to_numpy())(det_seeds(f)) for f, _ in DET.values()]
        bars_with_seeds(ax, list(DET), [c for _, c in DET.values()], vals, t, low,
                        "{:.2f}" if m == "mae" else "{:.3f}")
    fig.text(0.01, -0.04, "Split v6, giao thức protocol_v6 (ngưỡng chọn trên val), 3 seed (42/43/44). Cột = trung bình, "
             "vạch = ± độ lệch chuẩn, chấm = từng seed. Nguồn: outputs/final_protocol_v6/*_3seeds/scores.csv",
             fontsize=7.5, color=TXT2)
    save(fig, "01_detection_v6_final.png", "Detection v6: chất lượng đếm và phát hiện trên tập test")


def chart_det_speed():
    cmp_ = pd.read_csv(O / "final_protocol_v6/comparison/comparison.csv")
    comp = pd.concat([pd.read_csv(O / f"deploy/bench_components_{k}_cvt/components.csv") for k in ("yolo", "tv")])
    comp["total_s"] = comp[["1_preprocessing", "2_inference", "3_postprocessing", "4_tracking"]].sum(axis=1) / 1e3
    key = {"YOLO26n": "yolo", "Faster R-CNN": "frcnn", "DeepForest": "df"}
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    fps = [cmp_.loc[cmp_.model.str.startswith(n.split()[0]), "FPS"].iloc[0] for n in DET]
    names, cols = list(DET), [c for _, c in DET.values()]
    axs[0].bar(names, fps, width=0.55, color=cols, edgecolor="white", linewidth=2)
    for i, v in enumerate(fps):
        axs[0].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=8, color=TXT)
    axs[0].set_title("GPU T4: khung/giây (↑ tốt hơn)", fontsize=9)
    axs[0].grid(axis="x", visible=False)
    mae = [cmp_.loc[cmp_.model.str.startswith(n.split()[0]), ["Test MAE", "Test MAE std"]].iloc[0] for n in DET]
    for ax, mode, t in ((axs[1], "near", "CPU INT8, bay gần"), (axs[2], "far", "CPU INT8, bay xa")):
        for (n, (_, c)), mm in zip(DET.items(), mae):
            s = comp.query("model == @key[@n] and mode == @mode").total_s.iloc[0]
            ax.errorbar(s, mm["Test MAE"], yerr=mm["Test MAE std"], fmt="o", ms=8, color=c, mec="white",
                        mew=1.5, ecolor=c, elinewidth=1.2, capsize=3)
            off, ha = {"YOLO26n": ((10, 0), "left"), "Faster R-CNN": ((10, -24), "left"),
                       "DeepForest": ((-10, 10), "right")}[n]
            ax.annotate(f"{n}\n{s:.2f} s/khung", (s, mm["Test MAE"]), textcoords="offset points", xytext=off,
                        ha=ha, fontsize=7.5, color=TXT)
        ax.set_xscale("log")
        ax.set_xlabel("giây mỗi khung có detect (log, ← nhanh hơn)")
        ax.set_ylabel("Test MAE, 3 seed (↓ tốt hơn)")
        ax.set_title(t + ": tốc độ – độ chính xác", fontsize=9)
        ax.set_xlim(0.2, 20)
    fig.text(0.01, -0.06, "T4: pipeline đầy đủ trên Kaggle, batch 1. CPU: Intel i7-1260P, OpenVINO INT8, 4 luồng, video 4K, "
             "tổng 4 thành phần (tiền xử lý + suy luận + hậu xử lý + tracking), 12 khung. Mỗi mô hình cắt tile theo cấu hình "
             "train của nó.", fontsize=7.5, color=TXT2)
    save(fig, "02_detection_speed_vs_accuracy.png", "Detection: tốc độ so với độ chính xác đếm")


def chart_det_int8():
    fp = {n: det_seeds(f) for n, (f, _) in DET.items()}
    lab = {"YOLO26n": "yolo", "Faster R-CNN": "frcnn", "DeepForest": "df"}
    panels = [("mae", "all", "Test MAE toàn bộ (↓)"), ("mae", "youtube", "Test MAE AAA (↓)"),
              ("f1", "all", "Test F1 (↑)"), ("map50", "all", "Test mAP50 (↑)")]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (m, g, t) in zip(axs, panels):
        for i, (n, (_, c)) in enumerate(DET.items()):
            a = fp[n][fp[n].run.str.endswith("_s42") & (fp[n].group == g)][m].iloc[0]
            q = pd.read_csv(O / f"cpu_int8_v6/score_{lab[n]}/summary.csv").query("split == 'test' and group == @g")[m].iloc[0]
            for j, (v, h) in enumerate(((a, "////"), (q, None))):
                ax.bar(i + (j - 0.5) * 0.36, v, width=0.34, color="white" if h else c, edgecolor=c, hatch=h,
                       linewidth=1.2)
                ax.text(i + (j - 0.5) * 0.36, v, f"{v:.2f}" if m == "mae" else f"{v:.3f}", ha="center",
                        va="bottom", fontsize=7, color=TXT)
        ax.set_xticks(range(3), list(DET), fontsize=7.5)
        ax.set_title(t, fontsize=9)
        ax.grid(axis="x", visible=False)
        if m != "mae":
            ax.set_ylim(0.7, 0.92)
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor="white", edgecolor=TXT2, hatch="////"), Patch(facecolor=TXT2)],
               ["FP32 (GPU Kaggle)", "INT8 (OpenVINO, CPU)"], loc="upper right", ncol=2, fontsize=8)
    fig.text(0.01, -0.05, "Seed 42, protocol_v6, ngưỡng chọn lại trên val cho bản INT8. AAA của YOLO tăng do ngưỡng YouTube "
             "chọn lại (0,46 → 0,57), F1/mAP50 lệch ≤ 0,005. Nguồn: outputs/cpu_int8_v6/score_*/.", fontsize=7.5, color=TXT2)
    save(fig, "03_detection_fp32_vs_int8.png", "Lượng tử hóa INT8: chất lượng trước và sau")


def chart_components():
    comp = pd.concat([pd.read_csv(O / f"deploy/bench_components_{k}_cvt/components.csv") for k in ("yolo", "tv")])
    parts = [("1_preprocessing", "Tiền xử lý", BLUE), ("2_inference", "Suy luận", ORANGE),
             ("3_postprocessing", "Hậu xử lý", AQUA), ("4_tracking", "Tracking", YELLOW)]
    names = {"yolo": "YOLO26n", "frcnn": "Faster R-CNN", "df": "DeepForest"}
    fig, axs = plt.subplots(1, 2, figsize=(14, 3.4))
    for ax, mode, t in ((axs[0], "near", "Bay gần"), (axs[1], "far", "Bay xa")):
        sub = comp[comp["mode"] == mode].set_index("model").loc[["df", "frcnn", "yolo"]]
        left = np.zeros(len(sub))
        for col, lab, c in parts:
            v = sub[col].to_numpy()
            ax.barh([names[m] for m in sub.index], v, left=left, color=c, edgecolor="white", linewidth=2, height=0.55,
                    label=lab)
            for y, (l, w) in enumerate(zip(left, v)):
                if w > 0.07 * sub[[p[0] for p in parts]].sum(axis=1).max():
                    ax.text(l + w / 2, y, f"{w:,.0f}".replace(",", "."), ha="center", va="center", fontsize=7.5,
                            color="white" if c in (BLUE,) else TXT)
            left += v
        for y, tot in enumerate(left):
            ax.text(tot, y, f"  {tot:,.0f} ms".replace(",", "."), va="center", fontsize=8, color=TXT)
        ax.set_xlim(0, left.max() * 1.18)
        ax.set_xlabel("ms mỗi khung có detect")
        ax.set_title(t, fontsize=9)
        ax.grid(axis="y", visible=False)
    h, lab_ = axs[0].get_legend_handles_labels()
    fig.legend(h, lab_, loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=8)
    fig.text(0.01, -0.19, "Intel i7-1260P, OpenVINO INT8 (detector 4 luồng), video 4K 3840×2160, trung bình 12 khung. Nguồn: "
             "outputs/deploy/bench_components_{yolo,tv}_cvt/components.csv", fontsize=7.5, color=TXT2)
    save(fig, "04_cpu_4_components.png", "Thời gian theo 4 thành phần trên CPU (mỗi khung có detect)")


def chart_threads():
    b = pd.read_csv(O / "cpu_int8_v6/bench.csv")
    names = {"yolo": "YOLO26n", "frcnn": "Faster R-CNN", "df": "DeepForest"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for ax, (k, n) in zip(axs, names.items()):
        for src, c, lab in (("thai_lan", BLUE, "thai_lan"), ("youtube", ORANGE, "YouTube")):
            d = b.query("model == @k and source == @src").sort_values("threads")
            rel = d.median_s.to_numpy() / d.median_s.iloc[0] * 100
            ax.plot(d.threads, rel, "-o", color=c, lw=2, ms=6, mec="white", mew=1.5, label=lab)
            o = b.query("model == @k and source != @src").sort_values("threads")
            up = rel[-1] >= o.median_s.iloc[-1] / o.median_s.iloc[0] * 100
            ax.text(d.threads.iloc[-1] + 0.4, rel[-1], f"{lab}\n({d.median_s.iloc[0]:.2f} s ở 4 luồng)", fontsize=7,
                    va="bottom" if up else "top", color=TXT)
        ax.axhline(100, color=TXT2, lw=0.8, ls="--")
        ax.set_xticks([4, 6, 8, 12, 16])
        ax.set_xlim(3, 21)
        ax.set_title(n, fontsize=9)
        ax.set_xlabel("số luồng OpenVINO")
    axs[0].set_ylabel("độ trễ so với 4 luồng (%)\n(↓ nhanh hơn)")
    axs[0].legend(loc="upper left", fontsize=8)
    fig.text(0.01, -0.08, "Median giây/khung, 6 khung val mỗi nguồn, i7-1260P, INT8. Trên 4 luồng không nhanh hơn. "
             "Nguồn: outputs/cpu_int8_v6/bench.csv", fontsize=7.5, color=TXT2)
    save(fig, "05_cpu_threads.png", "Số luồng CPU: thêm luồng không làm nhanh hơn")


def chart_cls_final():
    per = {n: pd.read_csv(O / f"analysis/cls_v4_seeds_e50/{f}/per_seed.csv") for n, (f, _) in CLS.items()}
    panels = [("test", "macro_F1", "Test macro-F1"), ("test", "F1_h", "Test F1 lớp healthy"),
              ("test", "ROC_AUC", "Test ROC-AUC"), ("test", "PR_AUC_h", "Test PR-AUC healthy"),
              ("val", "macro_F1", "Val macro-F1"), ("val", "ROC_AUC", "Val ROC-AUC")]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (s, m, t) in zip(axs.flat, panels):
        vals = [per[n][(per[n].split == s) & (per[n].rule.astype(str) == "0.5")][m].to_numpy() for n in CLS]
        bars_with_seeds(ax, list(CLS), [c for _, c in CLS.values()], vals, t, False)
    fig.text(0.01, -0.02, "data_v4, ảnh 1024 px, 50 epoch, checkpoint epoch 50, ngưỡng 0,5, 3 seed (0/1/2). Test: 202 diseased / "
             "21 healthy. Nguồn: outputs/analysis/cls_v4_seeds_e50/*/per_seed.csv", fontsize=7.5, color=TXT2)
    fig.tight_layout()
    save(fig, "06_classification_final.png", "Classification: 3 mô hình × 3 seed")


def chart_cls_bootstrap():
    b = pd.read_csv(O / "analysis/cls_v4_seeds_e50/comparison/bootstrap_test.csv")
    lab = {"ConvNeXt": "ConvNeXt-Tiny", "YOLO": "YOLO26n-cls", "EffNet": "EfficientNetV2-S"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.2), sharey=True)
    for ax, m, t in ((axs[0], "macro_F1", "Chênh macro-F1"), (axs[1], "ROC_AUC", "Chênh ROC-AUC")):
        d = b[b.metric == m].reset_index(drop=True)
        for i, r in d.iterrows():
            sig = r.ci95_low > 0 or r.ci95_high < 0
            c = TXT if sig else TXT2
            ax.plot([r.ci95_low, r.ci95_high], [i, i], color=c, lw=2)
            ax.plot(r.diff_mean, i, "o", color="white" if not sig else TXT, mec=c, mew=1.5, ms=8)
            ax.text(r.ci95_high + 0.01, i, f"{r.diff_mean:+.3f}  [{r.ci95_low:+.3f}; {r.ci95_high:+.3f}]"
                    + ("" if sig else "  (chứa 0)"), va="center", fontsize=7.5, color=TXT)
        ax.axvline(0, color=TXT2, lw=0.8, ls="--")
        ax.set_yticks(range(len(d)), [f"{lab[a]} − {lab[z]}" for a, z in zip(d.model_a, d.model_b)])
        ax.set_xlim(-0.15, 0.4)
        ax.set_title(t + " (trung bình, KTC 95%)", fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    fig.text(0.01, -0.1, "Bootstrap ghép cặp 2.000 lần trên tập test (cùng ảnh cho 2 mô hình), mỗi mô hình = trung bình xác suất "
             "3 seed, ngưỡng 0,5. Chấm đậm = khoảng tin cậy không chứa 0. Nguồn: outputs/analysis/cls_v4_seeds_e50/comparison/",
             fontsize=7.5, color=TXT2)
    save(fig, "07_classification_bootstrap.png", "Classification: khác biệt có vượt nhiễu thống kê không?")


def chart_cls_int8():
    d = pd.read_csv(O / "deploy/cls_v4_int8/int8_check.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    ms = d.drop_duplicates("model").set_index("model").ms_per_image
    for j, (k, h, lab) in enumerate((("pytorch_fp32", "////", "PyTorch FP32"), ("openvino_int8", None, "OpenVINO INT8"))):
        axs[0].bar(j, ms[k], width=0.5, color="white" if h else BLUE, edgecolor=BLUE, hatch=h, linewidth=1.2)
        axs[0].text(j, ms[k] + 1, f"{ms[k]:.0f} ms", ha="center", fontsize=8, color=TXT)
        for i, s in enumerate(("val", "test")):
            v = d.query("split == @s and model == @k").macro_F1.iloc[0]
            axs[1].bar(i + (j - 0.5) * 0.36, v, width=0.34, color="white" if h else BLUE, edgecolor=BLUE, hatch=h,
                       linewidth=1.2, label=lab if i == 0 else None)
            axs[1].text(i + (j - 0.5) * 0.36, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5, color=TXT)
    axs[0].set_xticks([0, 1], ["PyTorch FP32", "OpenVINO INT8"])
    axs[0].set_title("ms mỗi ảnh lá 1024 px (↓ nhanh hơn)", fontsize=9)
    axs[1].set_xticks([0, 1], ["val", "test"])
    axs[1].set_ylim(0, 0.9)
    axs[1].set_title("macro-F1 @0,5 (↑)", fontsize=9)
    axs[1].legend(fontsize=8, loc="upper right")
    for ax in axs:
        ax.grid(axis="x", visible=False)
    fig.text(0.01, -0.08, "YOLO26n-cls seed 0, last.pt, CPU i7-1260P, từng ảnh một (đọc file + resize + mạng). "
             "Nguồn: outputs/deploy/cls_v4_int8/int8_check.csv", fontsize=7.5, color=TXT2)
    save(fig, "08_classifier_int8.png", "YOLO26n-cls: INT8 nhanh gấp 2, chất lượng gần như giữ nguyên")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (chart_det_final, chart_det_speed, chart_det_int8, chart_components, chart_threads, chart_cls_final,
              chart_cls_bootstrap, chart_cls_int8):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            print("FAILED", f.__name__, repr(e), file=sys.stderr)
