from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from torchvision.ops import box_iou  # noqa: E402

from detection.evaluation.metrics import gt_boxes  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions, read_rgb  # noqa: E402

COLORS = {"tp": (40, 200, 70), "fp": (230, 60, 50), "fn": (255, 200, 0), "pred": (40, 160, 255)}


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def draw(rgb: np.ndarray, boxes, scores, gt=None, title: str = "", iou_thr: float = 0.5, max_side: int = 1600) -> Image.Image:
    img = Image.fromarray(rgb).convert("RGB")
    d, w = ImageDraw.Draw(img), max(2, round(max(img.size) / 600))
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    if gt is None:
        for box in b:
            d.rectangle(box.tolist(), outline=COLORS["pred"], width=w)
        d.text((8, 8), f"{title}  count {len(b)}", fill=(255, 255, 255))
        return img
    g = np.asarray(gt, np.float64).reshape(-1, 4)
    used, status = np.zeros(len(g), bool), []
    m = box_iou(torch.as_tensor(b), torch.as_tensor(g)).numpy() if len(b) and len(g) else np.zeros((len(b), len(g)))
    for i in np.argsort(-np.asarray(scores)):
        ok = False
        if len(g):
            row = np.where(used, -1.0, m[i])
            j = int(row.argmax())
            ok = row[j] >= iou_thr
            used[j] |= ok
        status.append((i, "tp" if ok else "fp"))
    for box in g[~used]:
        d.rectangle(box.tolist(), outline=COLORS["fn"], width=w)
    for i, st in status:
        d.rectangle(b[i].tolist(), outline=COLORS[st], width=w)
    tp = sum(st == "tp" for _, st in status)
    d.text((8, 8), f"{title}  count {len(b)}  GT {len(g)}  TP {tp}  FP {len(b) - tp}  FN {len(g) - tp}", fill=(255, 255, 255))
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)))
    return img


def confusion_figure(m: dict, lf: str, out: Path) -> Path:
    det = m["splits"][lf]["detection"]
    fig, axes = plt.subplots(1, len(det), figsize=(3.6 * len(det), 3.4), squeeze=False)
    for ax, (g, r) in zip(axes[0], det.items()):
        a = r["at_selected"]
        cm = np.array([[a["tp"], a["fn"]], [a["fp"], 0]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, "-" if (i, j) == (1, 1) else f"{v}", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["coconut", "background"]); ax.set_yticks([0, 1], ["coconut", "background"])
        ax.set_xlabel("predicted"); ax.set_ylabel("ground truth")
        ax.set_title(f"{g}: P {a['precision']:.3f} R {a['recall']:.3f} F1 {a['f1']:.3f}", fontsize=9)
    fig.suptitle(f"{m['model']} {Path(lf).stem} @ conf {det['all']['at_selected']['score_thr']:g}, IoU 0.5", fontsize=10)
    return _save(fig, out)


def threshold_curves(coco: dict, fused: dict, title: str, out: Path, selected: float) -> Path:
    from detection.evaluation.metrics import counting, prf_at
    thrs = np.round(np.arange(0.05, 0.96, 0.025), 3)
    prf = [prf_at(coco, fused, t) for t in thrs]
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in ("precision", "recall", "f1"):
        ax.plot(thrs, [np.nan if k == "precision" and r["tp"] + r["fp"] == 0 else r[k] for r in prf], label=k)
    ax.set_xlabel("confidence threshold"); ax.set_ylabel("P / R / F1 (IoU 0.5)"); ax.set_ylim(0, 1)
    ax2 = ax.twinx()
    ax2.plot(thrs, [counting(coco, fused, t)["mae"] for t in thrs], "k--", label="count MAE")
    ax2.set_ylabel("count MAE")
    ax.axvline(selected, color="grey", lw=1)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left"); ax.set_title(title, fontsize=9)
    return _save(fig, out)


def detection_figures(run_dir: Path, cfg: dict, eval_gt: dict, n_examples: int = 12, wandb_run=None,
                      m: dict | None = None, fig_dir: Path | None = None) -> list[Path]:
    m = m or json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    pp, fig_dir, out = m["postprocess"]["best"], fig_dir or run_dir / "figures", []
    grid, crit = m["postprocess"]["grid"], "mae" if m["postprocess"]["criterion"] == "f1" else m["postprocess"]["criterion"]
    if grid:
        fig, ax = plt.subplots(figsize=(7, 4))
        for meth, iou in sorted({(r["method"], r["iou"]) for r in grid}):
            rs = sorted((r for r in grid if r["method"] == meth and r["iou"] == iou), key=lambda r: r["score_thr"])
            ax.plot([r["score_thr"] for r in rs], [r[crit] for r in rs], label=f"{meth} {iou:g}" if iou else meth)
        ax.set_xlabel("confidence threshold"); ax.set_ylabel(f"val {crit}"); ax.legend(fontsize=7, ncol=2)
        out.append(_save(fig, fig_dir / "val_postprocess_search.png"))
    root = Path(cfg["data"]["root"])
    for lf in cfg["data"]["eval_lists"]:
        raw = run_dir / "predictions" / f"{Path(lf).stem}.json"
        if not raw.exists():
            continue
        fused = fuse_predictions(load_predictions(raw), pp["method"], pp["iou"])
        coco = json.loads(Path(eval_gt["outputs"][lf]["coco"]).read_text(encoding="utf-8"))
        gtb, group = gt_boxes(coco), {im["file_name"]: im.get("group", "") for im in coco["images"]}
        recs = [r for r in fused["images"] if r["file_name"] in gtb]
        pred = np.array([sum(s >= pp["score_thr"] for s in r["scores"]) for r in recs])
        gt = np.array([len(gtb[r["file_name"]]) for r in recs])
        stem = Path(lf).stem
        out.append(confusion_figure(m, lf, fig_dir / f"{stem}_confusion.png"))
        out.append(threshold_curves(coco, fused, f"{m['model']} {stem}: {pp['method']} IoU {pp['iou']:g}",
                                    fig_dir / f"{stem}_threshold_curves.png", pp["score_thr"]))
        fig, ax = plt.subplots(figsize=(5, 5))
        groups = [group[r["file_name"]] for r in recs]
        for gname in sorted(set(groups)):
            idx = [i for i, x in enumerate(groups) if x == gname]
            ax.scatter(gt[idx], pred[idx], s=14, alpha=0.7, label=gname)
        lim = max(gt.max(initial=1), pred.max(initial=1)) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        ax.set_xlabel("ground-truth count"); ax.set_ylabel("predicted count"); ax.set_title(f"{m['model']} {stem}"); ax.legend()
        out.append(_save(fig, fig_dir / f"{stem}_count_scatter.png"))
        fig, ax = plt.subplots(figsize=(6, 3.5))
        err = pred - gt
        ax.hist(err, bins=range(int(err.min(initial=0)) - 1, int(err.max(initial=0)) + 2))
        ax.axvline(0, color="k", lw=1); ax.set_xlabel("predicted - ground truth"); ax.set_ylabel("images")
        out.append(_save(fig, fig_dir / f"{stem}_count_error.png"))
        gal = fig_dir / f"{stem}_largest_count_errors"
        gal.mkdir(parents=True, exist_ok=True)
        for k in np.argsort(-np.abs(err))[:n_examples]:
            r = recs[k]
            keep = [i for i, s in enumerate(r["scores"]) if s >= pp["score_thr"]]
            img = draw(read_rgb(root / r["file_name"]), [r["boxes"][i] for i in keep], [r["scores"][i] for i in keep],
                       gtb[r["file_name"]], Path(r["file_name"]).name)
            p = gal / f"{len(out):03d}_{Path(r['file_name']).stem}.jpg"
            img.save(p, quality=90)
            out.append(p)
    if wandb_run is not None:
        import wandb
        wandb_run.log({f"figures/{p.stem}": wandb.Image(str(p)) for p in out})
    return out
