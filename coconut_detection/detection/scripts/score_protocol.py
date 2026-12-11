import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from detection.evaluation.metrics import coco_map, counting, prf_at  # noqa: E402
from detection.evaluation.postprocess import candidates  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402

METRICS = (
    "mae",
    "rmse",
    "bias",
    "mape",
    "exact_rate",
    "precision",
    "recall",
    "f1",
    "map50",
    "map50_95",
)


def group_files(coco: dict, groups: dict) -> dict[str, set]:
    out = {g: set() for g in groups}
    for im in coco["images"]:
        g = next((g for g, pats in groups.items() if any(p in im["file_name"] for p in pats)), None)
        if g is None:
            raise ValueError(f"{im['file_name']}: no group")
        out[g].add(im["file_name"])
    return out


def score(coco, preds, thr, files, full=None):
    c, p = counting(coco, preds, thr, files=files), prf_at(coco, preds, thr, files=files)
    d = {
        "n_images": c["n_images"],
        "mae": c["mae"],
        "rmse": c["rmse"],
        "bias": c["bias"],
        "mape": c["mape"],
        "exact_rate": c["exact_rate"],
        "precision": p["precision"],
        "recall": p["recall"],
        "f1": p["f1"],
        "tp": p["tp"],
        "fp": p["fp"],
        "fn": p["fn"],
        "gt_total": c["gt_total"],
        "pred_total": c["pred_total"],
    }
    if full is not None:
        d.update(coco_map(coco, full, files))
    return d


def _touches(x1, y1, x2, y2, w, h, px):
    return min(x1, y1, w - x2, h - y2) <= px


def drop_edge_gt(coco: dict, px: float) -> dict:
    wh = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    keep = [
        a
        for a in coco["annotations"]
        if not _touches(
            a["bbox"][0],
            a["bbox"][1],
            a["bbox"][0] + a["bbox"][2],
            a["bbox"][1] + a["bbox"][3],
            *wh[a["image_id"]],
            px,
        )
    ]
    return {**coco, "annotations": keep}


def drop_edge_pred(preds: dict, coco: dict, px: float) -> dict:
    wh = {im["file_name"]: (im["width"], im["height"]) for im in coco["images"]}
    out = []
    for r in preds["images"]:
        b, s = np.asarray(r["boxes"]).reshape(-1, 4), np.asarray(r["scores"])
        k = (
            np.array([not _touches(*x, *wh[r["file_name"]], px) for x in b], bool)
            if len(b)
            else np.zeros(0, bool)
        )
        out.append({**r, "boxes": b[k].tolist(), "scores": s[k].tolist()})
    return {**preds, "images": out}


def _keep(r, thr):
    s = np.asarray(r["scores"])
    return {
        "boxes": np.asarray(r["boxes"]).reshape(-1, 4)[s >= thr].tolist(),
        "scores": s[s >= thr].tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument(
        "--criterion", default=None, help="override the protocol's criterion (secondary analysis)"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt", default=None, help="folder with val.json/test.json; overrides the protocol's gt")
    ap.add_argument(
        "--val_only",
        action="store_true",
        help="choose and score on val only, test is not read (v6: config / epoch choice before test)",
    )
    a = ap.parse_args()
    splits = ("val",) if a.val_only else ("val", "test")
    pr = yaml.safe_load(Path(a.protocol).read_text(encoding="utf-8"))
    pp, crit = pr["postprocess"], a.criterion or pr["postprocess"]["criterion"]
    crit_of = {
        g: (crit[g] if isinstance(crit, dict) else crit) for g in pr["groups"]
    }
    keys = {
        g: (lambda r: (-r["f1"], r["mae"]))
        if c == "f1"
        else (lambda r: (r["mae"], -r["f1"], -r["thr"]))
        for g, c in crit_of.items()
    }
    coco = {
        sp: json.loads((Path(a.gt or pr["gt"]) / f"{sp}.json").read_text(encoding="utf-8")) for sp in splits
    }
    edge_px = pp.get("edge_touch_px")
    if edge_px is not None:
        coco = {sp: drop_edge_gt(c, edge_px) for sp, c in coco.items()}
    files = {sp: group_files(coco[sp], pr["groups"]) for sp in coco}
    settings = [
        (m, iou, float(em), bool(fr))
        for fr in pp["frame_rule_grid"]
        for em in pp["edge_margin_grid"]
        for m, iou in candidates(pp)
    ]

    def fuse(raw_sp, st, sp):
        f = fuse_predictions(raw_sp, *st)
        return drop_edge_pred(f, coco[sp], edge_px) if edge_px is not None else f

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for r in a.runs:
        run = Path(r)
        raw = {sp: load_predictions(run / "predictions" / f"{sp}.json") for sp in coco}
        best = {g: None for g in pr["groups"]}
        for st in settings:
            fused = fuse(raw["val"], st, "val")
            for t in pp["score_grid"]:
                for g in pr["groups"]:
                    c = counting(coco["val"], fused, t, files=files["val"][g])
                    row = {
                        "setting": st,
                        "thr": t,
                        "mae": c["mae"],
                        "f1": prf_at(coco["val"], fused, t, files=files["val"][g])["f1"],
                    }
                    if best[g] is None or keys[g](row) < keys[g](best[g]):
                        best[g] = row
        res = {"run": run.name, "criterion": crit_of, "chosen": {}, **{sp: {} for sp in splits}}
        for g, b in best.items():
            res["chosen"][g] = {
                "method": b["setting"][0],
                "iou": b["setting"][1],
                "edge_margin": b["setting"][2],
                "frame_rule": b["setting"][3],
                "score_thr": b["thr"],
                "score_thr_on_grid_edge": b["thr"] in (pp["score_grid"][0], pp["score_grid"][-1]),
            }
        for sp in coco:
            merged, full = [], []
            for g, b in best.items():
                fused = [
                    x
                    for x in fuse(raw[sp], b["setting"], sp)["images"]
                    if x["file_name"] in files[sp][g]
                ]
                full += [
                    {"file_name": x["file_name"], "boxes": x["boxes"], "scores": x["scores"]}
                    for x in fused
                ]
                merged += [{**_keep(x, b["thr"]), "file_name": x["file_name"]} for x in fused]
                res[sp][g] = score(
                    coco[sp], {"images": merged}, b["thr"], files[sp][g], {"images": full}
                )
            res[sp]["all"] = score(coco[sp], {"images": merged}, 0.0, None, {"images": full})
        results.append(res)
        print(
            run.name,
            {g: (res["chosen"][g]["method"], res["chosen"][g]["score_thr"]) for g in best},
            "| val MAE",
            round(res["val"]["all"]["mae"], 3),
            "F1",
            round(res["val"]["all"]["f1"], 4),
            *(("| test MAE", round(res["test"]["all"]["mae"], 3)) if "test" in res else ()),
        )

    (out / "scores.json").write_text(
        json.dumps(
            {"label": a.label, "protocol": a.protocol, "criterion": crit, "runs": results}, indent=1
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "label": a.label,
            "run": x["run"],
            "split": sp,
            "group": g,
            **{m: x[sp][g].get(m) for m in METRICS},
        }
        for x in results
        for sp in splits
        for g in [*pr["groups"], "all"]
    ]
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = []
    for sp in splits:
        for g in [*pr["groups"], "all"]:
            q = [r for r in rows if r["split"] == sp and r["group"] == g]
            d = {"label": a.label, "criterion": crit, "n_runs": len(q), "split": sp, "group": g}
            for m in METRICS:
                v = [r[m] for r in q if r[m] is not None]
                d[m] = round(float(np.mean(v)), 4) if v else None
                d[m + "_std"] = round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None
            summ.append(d)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    print(out)


if __name__ == "__main__":
    main()
