import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import yaml  # noqa: E402

from detection import registry  # noqa: E402
from detection.context import RunContext  # noqa: E402
from detection.inference.predict import (
    predict_split,
    read_rgb,
    save_predictions,
    tile_windows,
    tiles_for,
)  # noqa: E402
from detection.models.yolo26 import best_weights  # noqa: E402
from shared.config import load_config, resolve_path  # noqa: E402
from shared.run import get_logger  # noqa: E402

SPLITS = ("val.txt", "test.txt")


def predictor(run: Path, cfg: dict, weights: Path | None, device: str, log):
    cfg = json.loads(json.dumps(cfg))
    if weights:
        cfg["train"]["checkpoint"] = str(weights)
    ctx = RunContext(cfg, run, log)
    ctx.device = "cpu"
    p = registry.model(cfg["experiment"]["model"]).load_predictor(ctx)
    p.device = device
    return p


def int8_weights(c: dict, run: Path, cfg: dict, log) -> Path:
    pt = best_weights(run)
    out = pt.parent / f"{pt.stem}_int8_openvino_model"
    if out.is_dir():
        return out
    calib = resolve_path(c["out"]) / "int8_calib"
    img_dir = calib / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)
    root = Path(c["image_root"])
    lines = [
        x.strip()
        for x in (root / "train.txt").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    rng = random.Random(c["int8"]["seed"])
    p = predictor(run, cfg, None, "cpu", log)
    tiles = (cfg.get("preprocess") or {}).get("tiles")
    from PIL import Image

    for i, rel in enumerate(rng.sample(lines, min(c["int8"]["calib_images"], len(lines)))):
        rgb = p.enhance(read_rgb(root / rel))
        spec = tiles_for(Path(rel).parts[-2], tiles)
        wins = [None] + (
            tile_windows(*rgb.shape[:2], spec) if spec else []
        )
        w = rng.choice(wins)
        crop = rgb if w is None else rgb[w[1] : w[3], w[0] : w[2]]
        Image.fromarray(np.ascontiguousarray(crop)).save(img_dir / f"{i:04d}.jpg", quality=95)
    data = calib / "calib.yaml"
    data.write_text(
        yaml.safe_dump(
            {"path": str(calib), "train": "images", "val": "images", "names": {0: "coconut_tree"}}
        ),
        encoding="utf-8",
    )
    from ultralytics import YOLO
    from detection.models.yolo26 import infer_imgsz

    res = Path(
        YOLO(str(pt)).export(
            format="openvino", int8=True, data=str(data), imgsz=infer_imgsz(cfg["train"])
        )
    )
    log.info(f"INT8 export -> {res}")
    return res


def int8v2_weights(c: dict, run: Path, cfg: dict, log) -> Path:
    import cv2
    import nncf
    import openvino as ov
    from detection.models.yolo26 import infer_imgsz

    pt = best_weights(run)
    out = pt.parent / f"{pt.stem}_int8v2_openvino_model"
    if out.is_dir():
        return out
    fp32 = pt.parent / f"{pt.stem}_openvino_model"
    s, root, tiles = (
        infer_imgsz(cfg["train"]),
        Path(c["image_root"]),
        (cfg.get("preprocess") or {}).get("tiles"),
    )
    lines = [
        x.strip()
        for x in (root / "train.txt").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    rng, p = random.Random(c["int8v2"]["seed"]), predictor(run, cfg, None, "cpu", log)
    near = [x for x in lines if Path(x).parts[-2] in c["views"]["near"]]
    far = [x for x in lines if Path(x).parts[-2] in c["views"]["far"]]
    n = c["int8v2"]["per_view"]
    picks = [(rng.choice(near), rng.randrange(10**6)) for _ in range(n)] + [
        (rng.choice(far), rng.randrange(10**6)) for _ in range(n)
    ]

    def model_input(pick) -> np.ndarray:
        rel, k = pick
        rgb = p.enhance(
            read_rgb(root / rel)
        )
        spec = tiles_for(Path(rel).parts[-2], tiles)
        wins = [None] + (tile_windows(*rgb.shape[:2], spec) if spec else [])
        w = wins[k % len(wins)]
        im = rgb if w is None else rgb[w[1] : w[3], w[0] : w[2]]
        r = s / max(im.shape[:2])
        im = cv2.resize(
            im, (round(im.shape[1] * r), round(im.shape[0] * r)), interpolation=cv2.INTER_LINEAR
        )
        canvas = np.full((s, s, 3), 114, np.uint8)
        y0, x0 = (s - im.shape[0]) // 2, (s - im.shape[1]) // 2
        canvas[y0 : y0 + im.shape[0], x0 : x0 + im.shape[1]] = im
        return canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255

    data = picks
    model = ov.Core().read_model(str(next(fp32.glob("*.xml"))))
    ops = model.get_ordered_ops()
    head = [o.get_friendly_name() for o in ops if o.get_type_name() == "Sigmoid"][-1].split("/", 1)[
        0
    ]
    ignored = nncf.IgnoredScope(
        names=[
            o.get_friendly_name()
            for o in ops
            if o.get_type_name() == "Sigmoid"
            or o.get_friendly_name().startswith((f"{head}/", f"{head}.dfl"))
        ]
    )
    q = nncf.quantize(
        model,
        nncf.Dataset(data, model_input),
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(data),
        fast_bias_correction=False,
        ignored_scope=ignored,
    )
    out.mkdir()
    ov.save_model(q, str(out / f"{pt.stem}.xml"))
    shutil.copy2(fp32 / "metadata.yaml", out / "metadata.yaml")
    log.info(f"INT8 v2 -> {out}")
    return out


def predict_scaled(p, imgs, root: Path, floor: float, tiles, scale_groups: dict, log) -> dict:
    import time
    import cv2
    from detection.inference.predict import predict_frame

    out = {
        "model": p.name,
        "score_floor": floor,
        "clahe": p.clahe,
        "tiles": tiles,
        "scale_groups": scale_groups,
        "images": [],
    }
    for k, im in enumerate(imgs):
        rgb = read_rgb(root / im.rel_path)
        t, s = tiles_for(im.group, tiles), scale_groups.get(im.group, 1.0)
        t0 = time.perf_counter()
        if s != 1.0:
            rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            t = {**t, "cut": round(t.get("cut", t["size"]) * s)} if t else None
        boxes, scores = predict_frame(p, rgb, t)
        p.sync()
        boxes, keep = boxes / s, scores >= floor
        out["images"].append(
            {
                "file_name": im.rel_path,
                "width": im.width,
                "height": im.height,
                "tiled": t is not None,
                "boxes": np.round(boxes[keep], 2).tolist(),
                "scores": np.round(scores[keep], 5).tolist(),
                "seconds": round(time.perf_counter() - t0, 4),
            }
        )
        if (k + 1) % 50 == 0:
            log(f"predicted {k + 1}/{len(imgs)}")
    return out


def predict_variant(c: dict, v: dict, run: Path, cfg: dict, log) -> Path:
    from detection.scripts.repredict import gt_images

    dst = resolve_path(c["out"]) / v["name"]
    if all((dst / "predictions" / f"{Path(lf).stem}.json").exists() for lf in SPLITS):
        log.info(f"{v['name']}: predictions exist, skipped")
        return dst
    pt = best_weights(run)
    weights = {"pt": None, "openvino": pt.parent / f"{pt.stem}_openvino_model"}.get(v["weights"])
    if v["weights"] == "openvino_int8":
        weights = int8_weights(c, run, cfg, log)
    if v["weights"] == "openvino_int8v2":
        weights = int8v2_weights(c, run, cfg, log)
    if v["weights"] == "openvino_fp16":
        from detection.deployment.export import openvino_fp16
        from detection.models.yolo26 import infer_imgsz

        weights = openvino_fp16(pt, infer_imgsz(cfg["train"]))
    p = predictor(run, cfg, weights, v["device"], log)
    tiles = (cfg.get("preprocess") or {}).get("tiles")
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("config.yaml", "metrics.json"):
        shutil.copy2(run / f, dst / f)
    for lf in SPLITS:
        imgs = gt_images(resolve_path(c["gt"]) / f"{Path(lf).stem}.json")
        x = read_rgb(
            Path(c["image_root"]) / imgs[0].rel_path
        )
        if (
            weights and v.get("threads") and lf == SPLITS[0]
        ):
            from detection.deployment.video_pipeline import limit_openvino_threads
            from detection.models.yolo26 import infer_imgsz

            limit_openvino_threads(p.model, weights, v["threads"], infer_imgsz(cfg["train"]))
        p(x)
        root, floor = Path(c["image_root"]), cfg["inference"]["score_floor"]
        pred = {
            **(
                predict_scaled(p, imgs, root, floor, tiles, v["scale_groups"], log.info)
                if v.get("scale_groups")
                else predict_split(p, imgs, root, floor, tiles, log.info)
            ),
            "list_file": lf,
            "variant": v,
            "weights": str(weights or pt),
        }
        save_predictions(pred, dst / "predictions" / f"{Path(lf).stem}.json")
        log.info(f"{v['name']} {lf}: {len(imgs)} frames")
    return dst


def latency(dst: Path, views: dict) -> dict:
    sec = {k: [] for k in views}
    for lf in SPLITS:
        for im in json.loads(
            (dst / "predictions" / f"{Path(lf).stem}.json").read_text(encoding="utf-8")
        )["images"]:
            parts = set(Path(im["file_name"]).parts)
            for k, groups in views.items():
                if parts & set(groups):
                    sec[k].append(im["seconds"])
    return {
        k: {
            "median_s": round(float(np.median(v)), 3),
            "p90_s": round(float(np.percentile(v, 90)), 3),
            "frames": len(v),
        }
        for k, v in sec.items()
        if v
    }


def classifier_check(cc: dict, log) -> list[dict]:
    import time
    from ultralytics import YOLO
    from classification.evaluation.metrics import apply_threshold, report, select_threshold
    from classification.models.yolo26_cls import (
        best_weights as cls_best,
        classes_of,
        predict_split as cls_predict,
    )
    from detection.deployment.video_pipeline import weights_for

    rows = []
    for b in cc["backends"]:
        w = weights_for(cls_best(resolve_path(cc["run"])), b)
        m = YOLO(str(w), task="classify")
        m.overrides["device"] = "intel:cpu" if b.startswith("openvino") else "cpu"
        classes, t0 = classes_of(m), time.perf_counter()
        preds = {
            s: cls_predict(m, str(resolve_path(cc["data"])), s, cc["imgsz"])
            for s in ("val", "test")
        }
        n = sum(len(p[0]) for p in preds.values())
        k = classes.index(cc["threshold_class"])
        thr = select_threshold(*preds["val"], k)
        test = report(
            preds["test"][0],
            apply_threshold([p[k] for p in preds["test"][1]], thr["threshold"], k),
            classes,
        )
        rows.append(
            {
                "classifier": b,
                "val_threshold": thr["threshold"],
                "test_macro_f1": round(test["macro_f1"], 4),
                "test_accuracy": round(test["accuracy"], 4),
                "ms_per_image": round((time.perf_counter() - t0) / n * 1e3, 1),
            }
        )
        log.info(json.dumps(rows[-1]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="detection/configs/deployment/realtime_sweep.yaml")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    c, log = load_config(a.config), get_logger()
    run = resolve_path(c["run"])
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    cfg["data"]["root"] = c["image_root"]
    variants = [v for v in c["variants"] if not a.only or v["name"] in a.only]
    out = resolve_path(c["out"])
    for v in variants:
        try:
            predict_variant(c, v, run, cfg, log)
        except Exception as e:  # noqa: BLE001 - one failing device must not stop the others
            log.warning(f"{v['name']} failed: {e}")
    from detection.scripts.evaluate_all import evaluate_detection

    final = load_config("detection/configs/evaluation/final_eval.yaml")[
        "detection"
    ]
    done = [v for v in variants if (out / v["name"] / "predictions" / "test.json").exists()]
    ev = {
        "gt": c["gt"],
        "image_root": c["image_root"],
        "postprocess": final["postprocess"],
        "n_examples": 0,
        "runs": [str((out / v["name"]).relative_to(ROOT)) for v in done],
    }
    evaluate_detection(ev, out / "eval", log)
    rows = []
    for v in done:
        m = json.loads(
            (out / "eval" / "detection" / v["name"] / "metrics.json").read_text(encoding="utf-8")
        )
        b, t = m["postprocess"]["best"], m["splits"]["test.txt"]
        lat = latency(out / v["name"], c["views"])
        rows.append(
            {
                "variant": v["name"],
                "device": v["device"],
                "weights": v["weights"],
                "postprocess": f"{b['method']} IoU {b['iou']:g} conf {b['score_thr']:g}",
                "val_mae": round(b["mae"], 3),
                "test_mae": round(t["counting"]["all"]["mae"], 3),
                "test_f1": round(t["detection"]["all"]["at_selected"]["f1"], 3),
                **{f"{k}_{s}": x[s] for k, x in lat.items() for s in ("median_s", "p90_s")},
                "realtime": all(x["p90_s"] <= c["budget_s"] for x in lat.values()),
            }
        )
        log.info(json.dumps(rows[-1]))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cls_rows = classifier_check(c["classifier"], log) if c.get("classifier") else []
    (out / "summary.json").write_text(
        json.dumps({"budget_s": c["budget_s"], "rows": rows, "classifier": cls_rows}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"detector": rows, "classifier": cls_rows}, indent=1))


if __name__ == "__main__":
    main()
