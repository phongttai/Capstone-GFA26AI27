import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from detection.evaluation.aggregate import aggregate, save_table  # noqa: E402
from detection.evaluation.metrics import gt_boxes, match  # noqa: E402
from detection.evaluation.postprocess import optimise  # noqa: E402
from detection.evaluation.visualize import detection_figures  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402
from detection.pipeline import score_split  # noqa: E402
from shared.run import get_logger, write_json  # noqa: E402

SPLITS = ("val.txt", "test.txt")


def per_image_csv(coco: dict, fused: dict, thr: float, out: Path) -> None:
    gtb = gt_boxes(coco)
    group = {im["file_name"]: im.get("group", "") for im in coco["images"]}
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "group", "gt", "predicted", "error", "tp", "fp", "fn"])
        for r in fused["images"]:
            if r["file_name"] not in gtb:
                continue
            s = np.asarray(r["scores"], np.float64)
            keep = s >= thr
            b = np.asarray(r["boxes"], np.float64).reshape(-1, 4)[keep]
            g = gtb[r["file_name"]]
            tp, fp, fn = match(b, s[keep], g)
            w.writerow(
                [r["file_name"], group[r["file_name"]], len(g), len(b), len(b) - len(g), tp, fp, fn]
            )


def evaluate_detection(c: dict, out: Path, log) -> list[Path]:
    gt_dir = ROOT / c["gt"]
    coco = {
        lf: json.loads((gt_dir / f"{Path(lf).stem}.json").read_text(encoding="utf-8"))
        for lf in SPLITS
    }
    eval_gt = {"outputs": {lf: {"coco": str(gt_dir / f"{Path(lf).stem}.json")} for lf in SPLITS}}
    dirs = []
    for r in c["runs"]:
        run = ROOT / r
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        cfg["postprocess"].update(c["postprocess"])
        cfg["data"]["root"] = c["image_root"]
        old = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        raw = {lf: load_predictions(run / "predictions" / f"{Path(lf).stem}.json") for lf in SPLITS}
        pp = optimise(coco["val.txt"], raw["val.txt"], cfg["postprocess"])
        b = pp["best"]
        m = {
            "experiment": old["experiment"],
            "seed": old["seed"],
            "model": old.get("model", old["experiment"]),
            "run": r,
            "gt": c["gt"],
            "postprocess": pp,
            "splits": {},
        }
        d = out / "detection" / run.name
        d.mkdir(parents=True, exist_ok=True)
        for lf in SPLITS:
            fused = fuse_predictions(
                raw[lf],
                b["method"],
                b["iou"],
                b.get("edge_margin", 0.0),
                b.get("frame_rule", False),
            )
            m["splits"][lf] = score_split(cfg, coco[lf], fused, b["score_thr"])
            per_image_csv(coco[lf], fused, b["score_thr"], d / f"{Path(lf).stem}_per_image.csv")
        write_json(d / "metrics.json", m)
        detection_figures(run, cfg, eval_gt, c.get("n_examples", 12), m=m, fig_dir=d)
        t = m["splits"]["test.txt"]
        log.info(
            f"{run.name}: {b['method']} IoU {b['iou']:g} conf {b['score_thr']:g} | val MAE {b['mae']:.3f} | "
            f"test MAE {t['counting']['all']['mae']:.3f} F1 {t['detection']['all']['at_selected']['f1']:.3f}"
        )
        dirs.append(d)
    for lf in SPLITS:
        save_table(aggregate(dirs, lf), lf, out / f"detection_summary_{Path(lf).stem}")
    return dirs


def binary(cm: list, names: list, positive: str) -> dict:
    p = names.index(positive)
    n = 1 - p
    tp, fn, fp, tn = cm[p][p], cm[p][n], cm[n][p], cm[n][n]
    return {
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


def cls_figure(res: dict, names: list, positive: str, title: str, out: Path) -> None:
    fig, axes = plt.subplots(1, len(res), figsize=(3.8 * len(res), 3.6), squeeze=False)
    neg = [n for n in names if n != positive][0]
    for ax, (label, r) in zip(axes[0], res.items()):
        b = binary(r["confusion_matrix"], r["class_names"], positive)
        cm = np.array([[b["TP"], b["FN"]], [b["FP"], b["TN"]]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                f"{['TP', 'FN', 'FP', 'TN'][2 * i + j]}\n{v}",
                ha="center",
                va="center",
                color="white" if v > cm.max() / 2 else "black",
            )
        ax.set_xticks([0, 1], [positive, neg])
        ax.set_yticks([0, 1], [positive, neg])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{label}: acc {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def evaluate_classification(c: dict, out: Path, log) -> list[dict]:
    pos, rows = c["positive"], []
    d = out / "classification"
    d.mkdir(parents=True, exist_ok=True)
    for r in c["runs"]:
        run = ROOT / r
        m = json.loads((run / "metrics_threshold.json").read_text(encoding="utf-8"))
        names = m["test"]["class_names"]
        res = {
            "val @ argmax": m["val"],
            "val @ val threshold": m["val"]["at_val_threshold"],
            "test @ argmax": m["test"],
            "test @ val threshold": m["test"]["at_val_threshold"],
        }
        thr = m["threshold"]
        cls_figure(
            res,
            names,
            pos,
            f"{run.name}  (threshold {thr['threshold']:g} on P({thr['class']}), chosen by "
            f"{thr['criterion']})",
            d / f"{run.name}_confusion.png",
        )
        for label, x in res.items():
            rows.append(
                {
                    "model": m["experiment"],
                    "seed": run.name.rsplit("_s", 1)[1],
                    "evaluation": label,
                    "accuracy": x["accuracy"],
                    "macro_F1": x["macro_f1"],
                    **{
                        k: v
                        for k, v in binary(x["confusion_matrix"], x["class_names"], pos).items()
                    },
                    "params_M": m["cost"]["params_m"],
                    "GFLOPs": m["cost"]["gflops"],
                    "run": run.name,
                }
            )
        log.info(
            f"{run.name}: test @ val threshold macro-F1 {m['test']['at_val_threshold']['macro_f1']:.3f}"
        )
    with open(d / "per_run.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def cls_summary(rows: list[dict], out: Path) -> list[list]:
    keys = [
        "accuracy",
        "macro_F1",
        "precision",
        "recall",
        "specificity",
        "f1",
        "TP",
        "FN",
        "FP",
        "TN",
    ]
    table = [["model", "evaluation", "seeds"] + keys]
    for model in dict.fromkeys(r["model"] for r in rows):
        for ev in ("test @ argmax", "test @ val threshold"):
            rs = [r for r in rows if r["model"] == model and r["evaluation"] == ev]
            table.append(
                [model, ev, len(rs)]
                + [
                    f"{np.mean([r[k] for r in rs]):.3f} ± {np.std([r[k] for r in rs], ddof=1):.3f}"
                    if len(rs) > 1
                    else f"{rs[0][k]:.3f}"
                    for k in keys
                ]
            )
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(table)
    fig, ax = plt.subplots(figsize=(20, 0.45 * len(table) + 0.8))
    ax.axis("off")
    tb = ax.table(cellText=table[1:], colLabels=table[0], loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.4)
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return table


def html_table(rows: list[list]) -> str:
    head = "".join(f"<th>{h}</th>" for h in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows[1:])
    return (
        f'<div class="tw"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    )


def read_csv(p: Path) -> list[list]:
    with open(p, encoding="utf-8") as f:
        return list(csv.reader(f))


def run_section(d: Path) -> str:
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    b = m["postprocess"]["best"]
    rows = [
        [
            "split",
            "group",
            "P",
            "R",
            "F1",
            "TP",
            "FP",
            "FN",
            "mAP50",
            "mAP50-95",
            "MAE",
            "RMSE",
            "MAPE %",
            "bias",
            "exact",
        ]
    ]
    for lf, s in m["splits"].items():
        for g in s["detection"]:
            a, cnt = s["detection"][g]["at_selected"], s["counting"][g]
            rows.append(
                [Path(lf).stem, g]
                + [f"{a[k]:.3f}" for k in ("precision", "recall", "f1")]
                + [
                    a["tp"],
                    a["fp"],
                    a["fn"],
                    f"{s['detection'][g]['map50']:.3f}",
                    f"{s['detection'][g]['map50_95']:.3f}",
                ]
                + [
                    f"{cnt[k]:.3f}" if cnt.get(k) is not None else "-"
                    for k in ("mae", "rmse", "mape", "bias", "exact_rate")
                ]
            )
    imgs = []
    for name in (
        "val_postprocess_search",
        "val_threshold_curves",
        "test_threshold_curves",
        "val_confusion",
        "test_confusion",
        "val_count_scatter",
        "test_count_scatter",
        "val_count_error",
        "test_count_error",
    ):
        if (d / f"{name}.png").exists():
            imgs.append(
                f'<figure><img src="detection/{d.name}/{name}.png" loading="lazy"><figcaption>{name}</figcaption></figure>'
            )
    gal = []
    for split in ("val", "test"):
        for p in sorted((d / f"{split}_largest_count_errors").glob("*.jpg")):
            gal.append(
                f'<a href="detection/{d.name}/{p.parent.name}/{p.name}"><img src="detection/{d.name}/{p.parent.name}/{p.name}" loading="lazy" title="{split}: {p.name}"></a>'
            )
    return (
        f'<section id="{d.name}"><h3>{d.name}</h3><p class="meta">Chosen on val: <b>{b["method"].upper()}</b>, fusion IoU '
        f"<b>{b['iou']:g}</b>, confidence <b>{b['score_thr']:g}</b> (val MAE {b['mae']:.3f}, F1 {b['f1']:.3f}). "
        f'TP / FP / FN matched at IoU 0.5. Per image: <a href="detection/{d.name}/val_per_image.csv">val CSV</a>, '
        f'<a href="detection/{d.name}/test_per_image.csv">test CSV</a>.</p>{html_table(rows)}'
        f'<div class="figs">{"".join(imgs)}</div><h4>Largest count errors (green TP, red FP, yellow FN)</h4>'
        f'<div class="gal">{"".join(gal)}</div></section>'
    )


CSS = """:root{--bg:#f7f8f6;--fg:#1c2320;--muted:#5b6862;--card:#fff;--line:#dde3df;--accent:#0a7f4c}
@media (prefers-color-scheme:dark){:root{--bg:#121614;--fg:#e5ebe7;--muted:#9aa7a0;--card:#1b211e;--line:#2d3732;--accent:#46d39a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}
main{max-width:1400px;margin:0 auto;padding:24px 16px 64px}h1{font-size:24px;margin:0 0 6px}h2{margin-top:36px}
.meta,.note{color:var(--muted)}a{color:var(--accent)}section{background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:14px 16px;margin:18px 0}.tw{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{border:1px solid var(--line);padding:4px 8px;text-align:center;white-space:nowrap}th{background:var(--bg)}
.figs{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px;margin-top:12px}
figure{margin:0}figure img,.gal img{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
figcaption{color:var(--muted);font-size:12px}.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:8px}
nav a{margin-right:10px;white-space:nowrap}"""


def write_report(out: Path, det_dirs: list[Path], cls_table: list[list] | None, cfg: dict) -> Path:
    p = cfg["detection"]["postprocess"]
    parts = [
        f"<!doctype html><html lang='vi'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Final evaluation</title><style>{CSS}</style></head><body><main><h1>Final evaluation of all trained models</h1>",
        f"<p class='meta'>Detection: each model scored on the GT it was trained on (<code>{cfg['detection']['gt']}</code>). "
        f"Fusion {', '.join(p['methods']).upper()}, IoU grid {p['iou_grid']}, confidence {p['score_grid'][0]}–{p['score_grid'][-1]}, "
        f"chosen on <b>val</b> by count {p['criterion'].upper()} (F1 breaks ties), then applied unchanged to <b>test</b>. "
        "Detection has no TN (background is not a countable object). FPS is not compared: the runs used different GPUs.</p>",
        "<nav>" + "".join(f'<a href="#{d.name}">{d.name[16:]}</a>' for d in det_dirs) + "</nav>",
    ]
    for split in ("test", "val"):
        parts.append(
            f"<h2>Detection summary — {split} (mean ± std over seeds)</h2>"
            f'<img src="detection_summary_{split}.png" style="max-width:100%">'
            + html_table(read_csv(out / f"detection_summary_{split}.csv"))
        )
    parts.append("<h2>Detection — every run</h2>" + "".join(run_section(d) for d in det_dirs))
    if cls_table:
        figs = "".join(
            f'<figure><img src="classification/{p.name}" loading="lazy"><figcaption>{p.stem}</figcaption></figure>'
            for p in sorted((out / "classification").glob("*_confusion.png"))
        )
        parts.append(
            f"<h2>Classification (healthy / diseased, positive = {cfg['classification']['positive']})</h2>"
            "<p class='note'>Threshold on the probability chosen on val by macro-F1, applied to test. "
            "Per-run numbers: <a href='classification/per_run.csv'>classification/per_run.csv</a>.</p>"
            + html_table(cls_table)
            + f'<div class="figs">{figs}</div>'
        )
    parts.append("</main></body></html>")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8")
    return out / "report.html"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "detection/configs/evaluation/final_eval.yaml"))
    ap.add_argument("--skip", nargs="*", default=[], choices=["detection", "classification"])
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    out, log = ROOT / cfg["out"], get_logger()
    out.mkdir(parents=True, exist_ok=True)
    det = (
        evaluate_detection(cfg["detection"], out, log)
        if "detection" not in a.skip
        else [out / "detection" / Path(r).name for r in cfg["detection"]["runs"]]
    )
    cls = None
    if "classification" not in a.skip:
        cls = cls_summary(
            evaluate_classification(cfg["classification"], out, log),
            out / "classification_summary_test",
        )
    log.info(f"report: {write_report(out, det, cls, cfg)}")


if __name__ == "__main__":
    main()
