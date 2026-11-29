from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path("outputs/report/slides")
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold"})
C = {
    "near": "#1F6E43",
    "far": "#E3A72F",
    "chinese": "#7A8C99",
    "diseased": "#B5442B",
    "healthy": "#1F6E43",
}


def bars(ax, labels, series: dict, ylabel: str, title: str):
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    for k, (name, vals) in enumerate(series.items()):
        b = ax.bar(
            x + (k - (len(series) - 1) / 2) * w,
            vals,
            w,
            label=name,
            color=C.get(name) or [C.get(l, "#7A8C99") for l in labels],
        )
        ax.bar_label(b, fmt="%d", fontsize=10, padding=2)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.18)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def main() -> None:
    st = json.loads(Path("outputs/report/data_stats.json").read_text(encoding="utf-8"))
    det, leaf = st["detection"], st["leaf"]
    view = lambda g: "near" if g == "thai_lan" else "chinese" if g == "chinese" else "far"
    fr = {
        sp: {
            v: sum(n for g, n in det[sp]["frames"].items() if view(g) == v)
            for v in ("near", "far", "chinese")
        }
        for sp in det
    }
    sp = ["train", "val", "test"]

    fig, ax = plt.subplots(figsize=(6.3, 4.5))
    bars(
        ax,
        sp,
        {v: [fr[s][v] for s in sp] for v in ("near", "far", "chinese")},
        "frames",
        "UAV dataset_v4: frames per split and view",
    )
    save(fig, "det_split.png")

    fig, ax = plt.subplots(figsize=(6.3, 4.7))
    bars(
        ax,
        sp,
        {c: [leaf[s][c] for s in sp] for c in ("diseased", "healthy")},
        "images",
        "Coconut leaf v2_2: images per split and class",
    )
    save(fig, "leaf_split.png")

    fig, ax = plt.subplots(1, 2, figsize=(5.45 * 1.5, 2.62 * 1.5))
    bars(
        ax[0],
        ["near", "far", "chinese"],
        {"frame": [fr["train"]["near"], fr["train"]["far"], fr["train"]["chinese"]]},
        "train images",
        "Detection train (4.18 : 1)",
    )
    bars(
        ax[1],
        ["diseased", "healthy"],
        {"images": [leaf["train"]["diseased"], leaf["train"]["healthy"]]},
        "images",
        "Leaf train (1.41 : 1)",
    )
    for a in ax:
        a.get_legend().remove()
    save(fig, "before.png")
    fig, ax = plt.subplots(1, 2, figsize=(5.45 * 1.5, 2.62 * 1.5))
    bars(
        ax[0],
        ["near", "far", "chinese"],
        {"entry": [5292, 4624, 300]},
        "train entries after balancing",
        "SAHI tiles + far ×2 (1.14 : 1)",
    )
    n = leaf["train"]["diseased"] + leaf["train"]["healthy"]
    bars(
        ax[1],
        ["diseased", "healthy"],
        {"effective": [n / 2, n / 2]},
        "effective weight",
        "Class weights (1 : 1)",
    )
    for a in ax:
        a.get_legend().remove()
    save(fig, "after.png")

    det_res = json.loads(Path("outputs/detection_summary_test.json").read_text(encoding="utf-8"))
    names = {
        "d1_frcnn_r50fpn_v4": "Faster R-CNN",
        "d2_deepforest_finetune_v4": "DeepForest",
        "p_yolo26n_clahe_v4": "YOLO26n V1",
        "p_yolo26n_sahi_m30_v4_optuna": "YOLO26n V2-A",
    }
    fig, ax = plt.subplots(1, 2, figsize=(4.05 * 2.2, 1.82 * 2.4))
    k = [e for e in names if e in det_res]
    m = [det_res[e]["MAE"]["mean"] for e in k]
    s = [det_res[e]["MAE"]["std"] for e in k]
    b = ax[0].bar(
        [names[e] for e in k],
        m,
        yerr=s,
        capsize=4,
        color=["#7A8C99", "#7A8C99", "#E3A72F", "#1F6E43"],
    )
    ax[0].bar_label(
        b,
        labels=[f"{v:.2f}\n(n={det_res[e]['MAE']['n']})" for v, e in zip(m, k)],
        fontsize=9,
        padding=2,
    )
    ax[0].set_ylabel("MAE (trees/image, lower is better)")
    ax[0].set_title("Tree counting on test")
    ax[0].margins(y=0.3)
    ax[0].tick_params(axis="x", labelsize=9, rotation=12)
    acc = {
        "ConvNeXt-T": (0.785, 0.006),
        "EffNetV2-S": (0.808, 0.034),
        "YOLO26n-cls": (0.804, 0.009),
    }
    b = ax[1].bar(
        list(acc),
        [v[0] for v in acc.values()],
        yerr=[v[1] for v in acc.values()],
        capsize=4,
        color=["#7A8C99", "#7A8C99", "#1F6E43"],
    )
    ax[1].bar_label(b, labels=[f"{v[0]:.3f}" for v in acc.values()], fontsize=9, padding=2)
    ax[1].set_ylim(0.6, 0.9)
    ax[1].set_ylabel("Accuracy (n=3)")
    ax[1].set_title("Leaf classification on test")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    save(fig, "results.png")

    from detection.evaluation.metrics import gt_boxes
    from detection.evaluation.visualize import draw
    from detection.inference.fusion import fuse_predictions
    from detection.inference.predict import load_predictions, read_rgb
    from detection.preprocessing import eval_gt
    from shared.config import load_config
    from shared.run import get_logger

    run = Path(
        "outputs/sagemaker/coconut-p-yolo26n-sahi-m30-v4-20261028-095753/model/runs/"
        "20261028-043837_p_yolo26n_sahi_m30_v4_optuna_s42"
    )
    cfg = load_config("detection/configs/models/p_yolo26n_sahi_m30_final.yaml", [])
    pp = json.loads((run / "metrics_rescored.json").read_text(encoding="utf-8"))["postprocess"][
        "best"
    ]
    coco = json.loads(
        Path(eval_gt.prepare(cfg, get_logger())["outputs"]["test.txt"]["coco"]).read_text(
            encoding="utf-8"
        )
    )
    gtb = gt_boxes(coco)
    grp = {i["file_name"]: i.get("group") for i in coco["images"]}
    fused = fuse_predictions(
        load_predictions(run / "predictions" / "test.json"), pp["method"], pp["iou"]
    )
    rows = []
    for r in fused["images"]:
        keep = [i for i, sc in enumerate(r["scores"]) if sc >= pp["score_thr"]]
        rows.append((abs(len(keep) - len(gtb[r["file_name"]])), r, keep))
    rows.sort(key=lambda x: -x[0])
    picks, seen = [], set()
    for err, r, keep in rows:
        g = grp[r["file_name"]]
        if (g == "thai_lan" and "near" not in seen) or (
            g != "thai_lan" and g not in seen and len([p for p in picks if p[3] != "thai_lan"]) < 2
        ):
            seen.add("near" if g == "thai_lan" else g)
            picks.append((err, r, keep, g))
        if len(picks) == 3:
            break
    cases = []
    for k, (err, r, keep, g) in enumerate(picks, 1):
        img = draw(
            read_rgb(Path(cfg["data"]["root"]) / r["file_name"]),
            [r["boxes"][i] for i in keep],
            [r["scores"][i] for i in keep],
            gtb[r["file_name"]],
            "",
            max_side=1200,
        )
        img.save(OUT / f"case{k}.jpg", quality=88)
        cases.append(
            {
                "group": g,
                "gt": len(gtb[r["file_name"]]),
                "pred": len(keep),
                "file": Path(r["file_name"]).name,
            }
        )
    (OUT / "cases.json").write_text(json.dumps(cases, indent=1), encoding="utf-8")
    print(cases)


if __name__ == "__main__":
    main()
