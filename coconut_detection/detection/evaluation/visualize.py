"""Figures of a finished detection run -> <run>/figures/ (+ W&B): predicted vs GT count per image (near / far
coloured), count-error histogram, the val search of confidence x fusion, and the frames with the largest count
error drawn with TP (green) / FP (red) / missed GT (yellow). Training curves are in W&B (and Ultralytics' results.png)."""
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
    """gt=None (deployment): boxes in one colour and the count only."""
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


def detection_figures(run_dir: Path, cfg: dict, eval_gt: dict, n_examples: int = 12, wandb_run=None) -> list[Path]:
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    pp, fig_dir, out = m["postprocess"]["best"], run_dir / "figures", []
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
