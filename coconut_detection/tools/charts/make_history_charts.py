import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from make_charts import AQUA, BLUE, GRID, O, ORANGE, OUT, TXT, TXT2, YELLOW, save  # noqa: E402

MAGENTA, GRAY = "#ee7fac", "#9a9a9a"
MODEL_C = {"YOLO26n": BLUE, "Faster R-CNN": ORANGE, "DeepForest": AQUA}
CLS_C = {"YOLO26n-cls": BLUE, "ConvNeXt-Tiny": ORANGE, "EfficientNetV2-S": AQUA}


def phase_bg(ax, n):
    for i in range(n):
        if i % 2:
            ax.axvspan(i - 0.5, i + 0.5, color="#f5f5f5", zorder=0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.grid(axis="x", visible=False)


def note(fig, text, y=-0.06):
    fig.text(0.01, y, text, fontsize=7.5, color=TXT2)


def dot(ax, x, y, c, err=None, hollow=False, label=None, ms=8, marker="o"):
    ax.errorbar(x, y, yerr=err, fmt=marker, ms=ms, color=c, mfc="white" if hollow else c, mec=c, mew=1.6,
                ecolor=c, elinewidth=1.1, capsize=3, zorder=3, label=label)


def chart_det_history():
    phases = ["v4 nhãn cũ\ntrước sửa CLAHE\n(28/10)", "v4 nhãn cũ\nsau sửa CLAHE\n(10/11)",
              "Split v5\ngiao thức đóng băng\n(27/11)", "Split v6\nbảng cuối\n(28/11)"]
    data = {
        "YOLO26n": [(0, 2.557, 0.152, 0.804, 0.007, 0.828), (1, 2.555, 0.215, 0.808, 0.011, 0.833),
                    (2, 5.74, 0.93, 0.810, None, 0.845), (3, 2.039, 0.086, 0.850, 0.002, 0.867)],
        "Faster R-CNN": [(0, 2.651, 0.218, 0.782, 0.079, 0.819), (1, 2.651, 0.218, 0.782, 0.079, 0.819),
                         (3, 2.638, 1.345, 0.863, 0.013, 0.892)],
        "DeepForest": [(0, 3.347, 0.359, 0.827, 0.005, 0.867), (1, 3.347, 0.359, 0.827, 0.005, 0.867),
                       (3, 2.754, 0.550, 0.813, 0.012, 0.821)],
    }
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, (k, t) in zip(axs, ((1, "Test MAE đếm (↓)"), (3, "Test F1 (↑)"), (5, "Test mAP50 (↑)"))):
        phase_bg(ax, len(phases))
        for j, (m, rows) in enumerate(data.items()):
            for r in rows:
                x = r[0] + (j - 1) * 0.26
                e = r[k + 1] if k in (1, 3) else None
                dot(ax, x, r[k], MODEL_C[m], e, label=m if r is rows[0] else None)
                ax.text(x + (-0.05 if j == 0 else 0.05), r[k], f"{r[k]:.2f}" if k == 1 else f"{r[k]:.3f}", fontsize=6.5,
                        color=TXT, va="center", ha="right" if j == 0 else "left")
        ax.set_xticks(range(len(phases)), phases, fontsize=7)
        ax.set_title(t, fontsize=9)
    axs[0].text(2.18, 1.0, "baseline chưa\ntrain trên v5", fontsize=7, color=TXT2, ha="left")
    axs[0].legend(loc="upper left", fontsize=8)
    note(fig, "Mỗi giai đoạn có tập test khác nhau (v4: 284 ảnh, nhãn cũ; v5/v6: split chống rò rỉ, nhãn đã sửa) → chỉ so các "
              "mô hình TRONG cùng một giai đoạn. YOLO v4 = SAHI m30 3 seed; v5 = gđ 1, tiêu chí MAE; v6 = A, 40 epoch.\n"
              "Nguồn: outputs/final_evaluation*/detection_summary_test.csv, outputs/final_protocol_v5/, outputs/final_protocol_v6/.",
         y=-0.1)
    save(fig, "09_detection_history.png", "Detection qua các giai đoạn (mean ± std 3 seed)")


def chart_det_v5_postprocess():
    s1 = pd.read_csv(O / "final_protocol_v5/yolo_stage1/summary.csv").query("group == 'all'").set_index("split")
    s2 = pd.read_csv(O / "final_protocol_v5/yolo_stage2/summary.csv").query("group == 'all'").set_index("split")
    rows = [
        ("Hậu xử lý cũ: WBF 0,3 (gđ 2)", 5.33, None, 11.77, 3.24, "CHẨN ĐOÁN"),
        ("Lọc mép tile 4 px + quy tắc mép (gđ 2)", 3.26, 0.16, 6.03, 0.77, "CHẨN ĐOÁN"),
        ("F1 + conf riêng gần/xa (gđ 2)", 3.03, 0.30, 4.55, 0.54, "CHẨN ĐOÁN"),
        ("F1 + conf riêng gần/xa (gđ 1)", 2.09, 0.32, 4.96, 1.16, "CHẨN ĐOÁN"),
        ("Giao thức đóng băng, MAE (gđ 1)", s1.loc["val", "mae"], s1.loc["val", "mae_std"], s1.loc["test", "mae"],
         s1.loc["test", "mae_std"], "LỊCH SỬ"),
        ("Giao thức đóng băng, MAE (gđ 2)", s2.loc["val", "mae"], s2.loc["val", "mae_std"], s2.loc["test", "mae"],
         s2.loc["test", "mae_std"], "PHỤ"),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(14, 3.8), sharey=True)
    y = np.arange(len(rows))
    for ax, (vi, ei, t) in zip(axs, ((1, 2, "Val MAE (↓)"), (3, 4, "Test MAE (↓)"))):
        v = [r[vi] for r in rows]
        e = [r[ei] if r[ei] is not None else 0 for r in rows]
        ax.barh(y, v, xerr=e, height=0.55, color=BLUE, edgecolor="white", linewidth=2, ecolor=TXT, capsize=3)
        for i, (a, b) in enumerate(zip(v, e)):
            ax.text(a + b + max(v) * 0.02, i, f"{a:.2f}", va="center", fontsize=7.5, color=TXT)
        ax.set_title(t, fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(np.add(v, e)) * 1.18)
    axs[0].set_yticks(y, [f"{r[0]}  [{r[5]}]" for r in rows], fontsize=7.5)
    axs[0].invert_yaxis()
    note(fig, "YOLO26n trên split v5, 3 seed. Hậu xử lý mới giảm MAE val 5,33 → ~3,2 (val ủng hộ). AAA (test) vẫn đếm thừa → "
              "dẫn tới split v6. Nguồn: outputs/repredict_20261126_tile_src/, repredict_20261127_stage1_best/, final_protocol_v5/.")
    save(fig, "10_detection_v5_postprocessing.png", "Split v5: tác động của hậu xử lý và giai đoạn train")


def chart_det_val_test():
    folders = {"YOLO26n": "yoloA_3seeds", "Faster R-CNN": "frcnn_3seeds", "DeepForest": "df_3seeds"}
    groups = [("thai_lan", "thai_lan (bay gần)"), ("youtube", "YouTube: val Images_4/EEE → test AAA"), ("all", "Toàn bộ")]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (g, t) in zip(axs, groups):
        for i, (m, f) in enumerate(folders.items()):
            s = pd.read_csv(O / "final_protocol_v6" / f / "summary.csv").query("group == @g").set_index("split")
            for j, sp in enumerate(("val", "test")):
                v, e = s.loc[sp, "mae"], s.loc[sp, "mae_std"]
                ax.bar(i + (j - 0.5) * 0.36, v, width=0.34, yerr=e, color="white" if sp == "val" else MODEL_C[m],
                       edgecolor=MODEL_C[m], hatch="////" if sp == "val" else None, linewidth=1.2, ecolor=TXT,
                       capsize=2)
                ax.text(i + (j - 0.5) * 0.36, v + e + 0.1, f"{v:.2f}", ha="center", fontsize=7, color=TXT)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.set_xticks(range(3), list(folders), fontsize=7.5)
        ax.set_title(t + " — MAE (↓)", fontsize=9)
        ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor="white", edgecolor=TXT2, hatch="////"), Patch(facecolor=TXT2)], ["val", "test"],
               loc="upper right", ncol=2, fontsize=8)
    note(fig, "Split v6, 3 seed, protocol_v6. Val YouTube (31 khung) không dự báo được test AAA (38 khung, cảnh dày hơn) → "
              "khoảng cách lớn ở nhóm YouTube. Nguồn: outputs/final_protocol_v6/*_3seeds/summary.csv")
    save(fig, "11_detection_v6_val_vs_test.png", "Detection v6: khoảng cách val → test theo nguồn ảnh")


def chart_aaa_fp():
    d = pd.read_csv(O / "analysis/fp_breakdown_AAA/fp_summary.csv")
    cats = [("duplicate_per_img", "Trùng box", BLUE), ("edge_per_img", "Chạm mép ảnh", ORANGE),
            ("near_free_per_img", "Lệch trên cây bị sót", AQUA), ("near_tp_per_img", "Thêm cạnh cây đã đếm", YELLOW),
            ("other_per_img", "Không có GT gần", MAGENTA)]
    g = d.groupby("set")[[c for c, *_ in cats] + ["fn_per_img"]].mean()
    fig, ax = plt.subplots(figsize=(11, 3))
    left = np.zeros(len(g))
    for c, lab, col in cats:
        ax.barh(g.index, g[c], left=left, color=col, edgecolor="white", linewidth=2, height=0.5, label=lab)
        for y, (l, w) in enumerate(zip(left, g[c])):
            ax.text(l + w / 2, y, f"{w:.1f}", ha="center", va="center", fontsize=7.5, color="white" if col == BLUE else TXT)
        left += g[c].to_numpy()
    for y, (tot, fn) in enumerate(zip(left, g["fn_per_img"])):
        ax.text(tot + 0.2, y, f"FP {tot:.1f} / ảnh   ·   FN {fn:.1f} / ảnh", va="center", fontsize=8, color=TXT)
    ax.set_xlim(0, left.max() * 1.45)
    ax.set_xlabel("số box dương tính giả (FP) mỗi khung")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.62), ncol=5, fontsize=7.5)
    ax.grid(axis="y", visible=False)
    note(fig, "Test AAA, split v5, YOLO26n, trung bình 3 seed, GT 57,7 cây/khung. Chỉ \"không có GT gần\" mới có thể là cây "
              "thiếu nhãn; mẫu ngẫu nhiên cho thấy nhiều cây chuối. Nguồn: outputs/analysis/fp_breakdown_AAA/", y=-0.38)
    save(fig, "12_detection_AAA_fp_breakdown.png", "Chẩn đoán: dương tính giả ở AAA thuộc loại nào?")


def chart_cls_history():
    phases = ["Nhãn cũ v2_2\n224 px (test)", "Mô hình cũ\nchấm nhãn mới\n(test)", "Thử 224/512\n1 seed (val)",
              "512 vs 1024\n1 seed (val)", "Test 1 seed\n512 vs 1024", "Baseline bản đầu\n(sai checkpoint)",
              "Bảng cuối\n1024, epoch 50"]
    pts = [
        (0, "ConvNeXt-Tiny", 0.780, 0.010, False), (0, "EfficientNetV2-S", 0.802, 0.018, False),
        (0, "YOLO26n-cls", 0.782, 0.022, False),
        (1, "ConvNeXt-Tiny", 0.559, 0.020, False), (1, "EfficientNetV2-S", 0.554, 0.024, False),
        (1, "YOLO26n-cls", 0.554, 0.041, False),
        (2, "YOLO26n-cls", 0.651, None, True, "224"), (2, "YOLO26n-cls", 0.650, None, True, "512"),
        (2, "YOLO26n-cls", 0.697, None, True, "224 f1"),
        (3, "YOLO26n-cls", 0.617, None, True, "512"), (3, "YOLO26n-cls", 0.741, None, True, "1024"),
        (4, "YOLO26n-cls", 0.603, None, False, "512"), (4, "YOLO26n-cls", 0.635, None, False, "1024"),
        (5, "ConvNeXt-Tiny", 0.666, 0.007, False), (5, "EfficientNetV2-S", 0.643, 0.055, False),
        (6, "ConvNeXt-Tiny", 0.728, 0.019, True), (6, "EfficientNetV2-S", 0.761, 0.009, True),
        (6, "YOLO26n-cls", 0.695, 0.040, True),
        (6, "ConvNeXt-Tiny", 0.755, 0.025, False), (6, "EfficientNetV2-S", 0.628, 0.007, False),
        (6, "YOLO26n-cls", 0.644, 0.010, False),
    ]
    fig, ax = plt.subplots(figsize=(15, 4.6))
    phase_bg(ax, len(phases))
    order = list(CLS_C)
    seen = {}
    for p in pts:
        x0, m, v, e, val = p[:5]
        k = seen.get((x0, m), 0)
        seen[(x0, m)] = k + 1
        x = x0 + (order.index(m) - 1) * 0.2 + (0.14 * k if x0 in (2, 3, 4) else 0) + (0.1 if (x0 == 6 and not val) else 0) - (0.1 if (x0 == 6 and val) else 0)
        dot(ax, x, v, CLS_C[m], e, hollow=val)
        lab = (p[5] + " " if len(p) > 5 else "") + f"{v:.3f}"
        left = (x0 == 6 and val) or (x0 == 2 and k == 0)
        ax.text(x + (-0.05 if left else 0.05), v + (-0.008 if (x0 == 2 and k == 1) else 0), lab, fontsize=6.3,
                color=TXT, va="center", ha="right" if left else "left")
    ax.set_xticks(range(len(phases)), phases, fontsize=7.5)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0.5, 0.85)
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=7, label=m) for m, c in CLS_C.items()]
    handles += [Line2D([], [], marker="o", ls="", color=TXT2, mfc="white", ms=7, label="val (rỗng)"),
                Line2D([], [], marker="o", ls="", color=TXT2, ms=7, label="test (đặc)")]
    ax.legend(handles=handles, loc="upper right", fontsize=7.5, ncol=5)
    note(fig, "Nhãn cũ (v2_2) và nhãn mới (data_v4, healthy = lá xanh không tổn thương) là hai bài toán khác nhau → số cũ không so "
              "được với số mới. Thử nghiệm 1 seed chỉ trên val; baseline \"bản đầu\" lấy nhầm checkpoint (đã thay). "
              "Nguồn: phần D3 báo cáo, outputs/analysis/cls_*", y=-0.08)
    save(fig, "13_classification_history.png", "Classification qua các giai đoạn (macro-F1)")


def chart_cls_epochs():
    a = pd.read_csv(O / "analysis/cls_v4_fixed_noes/s0_lr0.01_epochs_val.csv")
    b = pd.read_csv(O / "analysis/cls_v4_fixed_noes/s0_r1024_lr0.001_epochs_val.csv")
    a, b = [x[pd.to_numeric(x.epoch, errors="coerce").notna()].astype({"epoch": int}) for x in (a, b)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, (col, t) in zip(axs, (("macro_f1", "Val macro-F1 @0,5"), ("auc", "Val ROC-AUC"), ("R_h", "Val recall lớp healthy"))):
        ax.plot(a.epoch, a[col], color=GRAY, lw=1.6, ls="--", label="512 px, lr 0,01")
        ax.plot(b.epoch, b[col], color=BLUE, lw=2, label="1024 px, lr 0,001")
        for d, c in ((a, GRAY), (b, BLUE)):
            ax.text(d.epoch.iloc[-1] + 0.8, d[col].iloc[-1], f"{d[col].iloc[-1]:.2f}", fontsize=7.5, color=TXT, va="center")
        ax.set_title(t, fontsize=9)
        ax.set_xlabel("epoch")
        ax.set_xlim(0, 55)
    axs[0].legend(fontsize=8, loc="lower right")
    note(fig, "YOLO26n-cls seed 0, data_v4, 1 giai đoạn, 50 epoch, chỉ val. Hai đường đổi CÙNG LÚC độ phân giải và lr → chưa tách được "
              "đóng góp riêng. Nguồn: outputs/analysis/cls_v4_fixed_noes/")
    save(fig, "14_classification_512_vs_1024_epochs.png", "Classification: 512 px so với 1024 px theo từng epoch")


def chart_early_stop():
    s = pd.read_csv(O / "analysis/cls_v4_seeds/yolo26n_r1024_earlystop/summary.csv")
    s = s[(s.split == "test") & (s.rule.astype(str) == "0.5")]
    rows = [(f"patience {r.patience}\n{r.ckpt.split(' ')[0]}", r.macro_F1, r.ROC_AUC) for r in s.itertuples()]
    rows.append(("50 epoch\nlast (chính)", "0.644 ± 0.010", "0.793 ± 0.020"))
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.6))
    for ax, k, t in ((axs[0], 1, "Test macro-F1 @0,5"), (axs[1], 2, "Test ROC-AUC")):
        m = [float(str(r[k]).split("±")[0]) for r in rows]
        e = [float(str(r[k]).split("±")[1]) for r in rows]
        cols = [BLUE if "chính" in r[0] else "#84b9f3" for r in rows]
        ax.bar(range(len(rows)), m, yerr=e, color=cols, edgecolor="white", linewidth=2, ecolor=TXT, capsize=3)
        for i, (v, er) in enumerate(zip(m, e)):
            ax.text(i, v + er + 0.01, f"{v:.3f}", ha="center", fontsize=7.5, color=TXT)
        ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
        ax.set_ylim(0.5 if k == 1 else 0.6, 0.9)
        ax.set_title(t + " (↑)", fontsize=9)
        ax.grid(axis="x", visible=False)
    note(fig, "YOLO26n-cls 1024, 3 seed, mô phỏng dừng sớm theo val macro-F1 (quy tắc Ultralytics) trên checkpoint từng epoch. "
              "Dừng sớm không cải thiện test (chênh < độ lệch seed), chỉ rẻ hơn ~5×. Nguồn: outputs/analysis/cls_v4_seeds/yolo26n_r1024_earlystop/")
    save(fig, "15_classification_early_stopping.png", "Dừng sớm so với train cố định 50 epoch")


def chart_speed_history():
    det = [
        ("28/10\nPyTorch CPU\nsplit v4", {"Faster R-CNN": (4.09, 29.9), "DeepForest": (2.16, 22.6),
                                          "YOLO26n": (0.27, 0.97), "YOLO26n SAHI": (1.61, 1.89)}),
        ("11/11\nYOLO v5\nPyTorch", {"YOLO26n SAHI": (2.18, 2.47)}),
        ("11/11\nYOLO v5\nINT8", {"YOLO26n SAHI": (0.61, 0.50)}),
        ("11/11\nINT8 + 4K→Full HD", {"YOLO26n SAHI": (0.39, 0.52)}),
        ("29/11\nINT8 v6\n4 thành phần", {"Faster R-CNN": (0.67, 8.09), "DeepForest": (0.54, 5.05),
                                         "YOLO26n SAHI": (0.37, 0.46)}),
    ]
    col = {"Faster R-CNN": ORANGE, "DeepForest": AQUA, "YOLO26n SAHI": BLUE, "YOLO26n": BLUE}
    mk = {"YOLO26n": "s"}
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.2), sharey=True)
    for ax, j, t in ((axs[0], 0, "Bay gần (thai_lan)"), (axs[1], 1, "Bay xa (YouTube)")):
        phase_bg(ax, len(det))
        for i, (_, d) in enumerate(det):
            for k, (m, v) in enumerate(d.items()):
                x = i + (k - (len(d) - 1) / 2) * 0.16
                dot(ax, x, v[j], col[m], marker=mk.get(m, "o"), hollow=m == "YOLO26n")
                ax.text(x + 0.05, v[j], f"{v[j]:.2f}", fontsize=6.5, color=TXT, va="center")
        ax.set_yscale("log")
        ax.set_xticks(range(len(det)), [p for p, _ in det], fontsize=7)
        ax.set_title(t, fontsize=9)
    axs[0].set_ylabel("giây mỗi khung (log, ↓ nhanh hơn)")
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=7, label=m) for m, c in
               (("YOLO26n SAHI (tile)", BLUE), ("Faster R-CNN", ORANGE), ("DeepForest", AQUA))]
    handles.append(Line2D([], [], marker="s", ls="", color=BLUE, mfc="white", ms=7, label="YOLO26n không tile (v4)"))
    axs[1].legend(handles=handles, fontsize=7.5, loc="upper right")
    note(fig, "Cùng máy i7-1260P nhưng KHÁC video/khung, phiên bản mô hình và cách đo giữa các mốc → xem xu hướng, không so tuyệt đối. "
              "Nguồn: outputs/report/cpu_speed.csv, outputs/realtime_sweep/summary.csv, outputs/deploy/bench_components_*_cvt/")
    save(fig, "16_cpu_speed_history.png", "Tốc độ detection trên CPU qua các giai đoạn")


def chart_cls_speed():
    rows = [
        ("28/10 · 224 px · PyTorch", {"ConvNeXt-Tiny": 63, "EfficientNetV2-S": 99, "YOLO26n-cls": 23}),
        ("28/11 · 512 px · PyTorch", {"YOLO26n-cls": 30}),
        ("28/11 · 512 px · OpenVINO FP32", {"YOLO26n-cls": 20.5}),
        ("28/11 · 512 px · OpenVINO INT8", {"YOLO26n-cls": 13.9}),
        ("28/11 · 1024 px · PyTorch", {"YOLO26n-cls": 80}),
        ("28/11 · 1024 px · OpenVINO INT8", {"YOLO26n-cls": 57}),
        ("29/11 · 1024 px · PyTorch (+ đọc file)", {"YOLO26n-cls": 88}),
        ("29/11 · 1024 px · INT8 (+ đọc file)", {"YOLO26n-cls": 44}),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    y, labels, ticks = 0, [], []
    for lab, d in rows:
        for m, v in d.items():
            ax.barh(y, v, height=0.7, color=CLS_C[m], edgecolor="white", linewidth=2)
            ax.text(v + 1, y, f"{v:g} ms  {m}", va="center", fontsize=7.5, color=TXT)
            ticks.append(y)
            labels.append(lab if m == list(d)[0] else "")
            y += 1
        y += 0.4
    ax.set_yticks(ticks, labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("ms mỗi ảnh (↓ nhanh hơn)")
    ax.set_xlim(0, 125)
    ax.grid(axis="y", visible=False)
    note(fig, "CPU i7-1260P, batch 1. Bản 28/11 đo riêng mạng; bản 29/11 tính cả đọc file + resize. Độ phân giải 1024 được chọn vì "
              "đốm bệnh nhỏ mất ở 512. Chưa đo ConvNeXt/EfficientNet INT8 ở 1024. Nguồn: outputs/report/cpu_speed.csv, "
              "outputs/deploy/cls_openvino_test/, outputs/deploy/cls_v4_int8/", y=-0.08)
    save(fig, "17_classifier_cpu_speed_history.png", "Tốc độ classifier trên CPU qua các giai đoạn")


def chart_why_convnext():
    d = pd.read_csv(O / "analysis/cls_v4_seeds_e50/why_convnext/why_convnext_perimage.csv")
    from sklearn.metrics import roc_auc_score
    keys = [("YOLO", "YOLO26n-cls"), ("ConvNeXt", "ConvNeXt-Tiny"), ("EffNet", "EfficientNetV2-S")]
    t = d[d.split == "test"]
    h, easy, hard = t[t.label == "healthy"], t[(t.label == "diseased") & (t.old == "diseased")], t[(t.label == "diseased") & (t.old == "healthy")]
    auc = lambda k, neg: roc_auc_score(np.r_[np.ones(len(h)), np.zeros(len(neg))], np.r_[h[k], neg[k]])
    panels = [
        ("Lá bệnh bị gọi là khỏe (↓)", [int((t[t.label == "diseased"][k] >= 0.5).sum()) for k, _ in keys], "{:d} / 202"),
        ("Lá khỏe đoán đúng (↑)", [int((h[k] >= 0.5).sum()) for k, _ in keys], "{:d} / 21"),
        ("AUC: khỏe vs bệnh rõ (↑)", [auc(k, easy) for k, _ in keys], "{:.3f}"),
        ("AUC: khỏe vs bệnh đốm nhỏ (↑)", [auc(k, hard) for k, _ in keys], "{:.3f}"),
        ("Độ lệch P giữa 3 seed (↓)", [t[k + "_sd"].mean() for k, _ in keys], "{:.3f}"),
    ]
    fig, axs = plt.subplots(1, 5, figsize=(17, 3.6))
    for ax, (title, vals, fmt) in zip(axs, panels):
        cols = [CLS_C[n] for _, n in keys]
        ax.bar(range(3), vals, width=0.55, color=cols, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, fmt.format(v), ha="center", va="bottom", fontsize=7.5, color=TXT)
        ax.set_xticks(range(3), [n for _, n in keys], fontsize=7)
        ax.set_ylim(0.5 if "AUC" in title else 0, max(vals) * 1.25 if "AUC" not in title else 1.02)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", visible=False)
    note(fig, "Test, xác suất trung bình 3 seed, epoch 50, ngưỡng 0,5. \"Bệnh rõ\" = nhãn cũ cũng là bệnh (142 lá); \"đốm nhỏ\" = "
              "nhãn cũ healthy, gán lại thành bệnh (60 lá). Nguồn: outputs/analysis/cls_v4_seeds_e50/why_convnext/")
    save(fig, "18_why_convnext_better.png", "Vì sao ConvNeXt-Tiny tốt hơn: lợi thế nằm ở đâu")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (chart_det_history, chart_det_v5_postprocess, chart_det_val_test, chart_aaa_fp, chart_cls_history,
              chart_cls_epochs, chart_early_stop, chart_speed_history, chart_cls_speed, chart_why_convnext):
        try:
            f()
        except Exception as e:
            print("FAILED", f.__name__, repr(e), file=sys.stderr)
    src = O / "analysis/cls_v4_seeds_e50/epoch_curves/epoch_curves.png"
    if src.exists():
        shutil.copy2(src, OUT / "19_classification_epoch_curves.png")
        print("->", OUT / "19_classification_epoch_curves.png")
