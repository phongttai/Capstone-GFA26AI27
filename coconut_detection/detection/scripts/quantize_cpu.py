import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from detection import registry  # noqa: E402
from detection.context import RunContext  # noqa: E402
from detection.inference.predict import (  # noqa: E402
    predict_frame,
    predict_split,
    read_rgb,
    save_predictions,
    tile_windows,
    tiles_for,
)
from shared.config import load_config, resolve_path  # noqa: E402
from shared.run import get_logger, open_run_dir  # noqa: E402

CONFIG = "detection/configs/deployment/cpu_int8_v6.yaml"
SPLITS = ("val", "test")


def calib_items(c: dict, cfg: dict) -> list[tuple[str, int]]:
    root = Path(c["image_root"])
    lines = [
        x.strip()
        for x in (root / "train.txt").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    rng = random.Random(c["int8"]["seed"])
    return [
        (rel, rng.randrange(10**6))
        for rel in rng.sample(lines, min(c["int8"]["calib_images"], len(lines)))
    ]


def torchvision_int8(label: str, c: dict, run: Path, cfg: dict, log) -> Path:
    from detection.deployment import ov_torchvision as ovt

    out = resolve_path(c["out"]) / label / "openvino_int8"
    if (out / "dense.xml").exists():
        return out
    ctx = RunContext(cfg, run, log)
    ctx.device = "cpu"
    p = registry.model(cfg["experiment"]["model"]).load_predictor(ctx)
    net = (p.model if label == "frcnn" else p.model.model).eval().cpu()
    root, tiles = Path(c["image_root"]), (cfg.get("preprocess") or {}).get("tiles")

    def to_input(item):
        rel, k = item
        rgb = p.enhance(read_rgb(root / rel))
        spec = tiles_for(Path(rel).parts[-2], tiles)
        wins = [None] + (tile_windows(*rgb.shape[:2], spec) if spec else [])
        w = wins[k % len(wins)]
        return ovt.dense_input(net, rgb if w is None else rgb[w[1] : w[3], w[0] : w[2]])

    items = calib_items(c, cfg)
    box = items[: c["box_head_calib"]] if label == "frcnn" else None
    log.info(f"{label}: INT8 calibration on {len(items)} training frames/tiles")
    return ovt.export(net, out, items, to_input, box)


def load(label: str, c: dict, threads: int, log):
    run, cfg = open_run_dir(resolve_path(c["models"][label]))
    if label == "yolo":
        from detection.deployment.video_pipeline import limit_openvino_threads
        from detection.models.yolo26 import infer_imgsz
        from detection.scripts.realtime_sweep import int8_weights, predictor

        w = int8_weights({**c, "out": str(Path(c["out"]) / label)}, run, cfg, log)
        p = predictor(run, cfg, w, "intel:cpu", log)
        limit_openvino_threads(p.model, w, threads, infer_imgsz(cfg["train"]))
        return p, cfg, w
    w = torchvision_int8(label, c, run, cfg, log)
    cfg = json.loads(json.dumps(cfg))
    cfg.setdefault("inference", {}).update(openvino=str(w), openvino_threads=threads)
    ctx = RunContext(cfg, run, log)
    ctx.device = "cpu"
    return registry.model(cfg["experiment"]["model"]).load_predictor(ctx), cfg, w


def predict(label: str, c: dict, log) -> None:
    from detection.scripts.repredict import gt_images

    dst = resolve_path(c["out"]) / label
    if all((dst / "predictions" / f"{s}.json").exists() for s in SPLITS):
        log.info(f"{label}: predictions exist, skipped")
        return
    p, cfg, w = load(label, c, c["threads"], log)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    root, tiles = Path(c["image_root"]), (cfg.get("preprocess") or {}).get("tiles")
    for s in SPLITS:
        imgs = gt_images(resolve_path(c["gt"]) / f"{s}.json")
        p(read_rgb(root / imgs[0].rel_path))
        pred = predict_split(p, imgs, root, cfg["inference"]["score_floor"], tiles, log.info)
        pred.update(list_file=f"{s}.txt", weights=str(w), device="cpu", threads=c["threads"])
        save_predictions(pred, dst / "predictions" / f"{s}.json")
        log.info(f"{label} {s}: {len(imgs)} frames")


def bench(labels: list[str], c: dict, log) -> None:
    from detection.scripts.repredict import gt_images

    root = Path(c["image_root"])
    imgs = gt_images(resolve_path(c["gt"]) / "val.json")
    if "groups" in c["bench"]:  # one row per source folder; val + test frames (speed only, nothing is chosen)
        imgs += gt_images(resolve_path(c["gt"]) / "test.json")
        n = c["bench"]["frames_per_group"]
        pick = {g: [i for i in imgs if g in Path(i.rel_path).parts][:n] for g in c["bench"]["groups"]}
    else:
        pick = {
            "thai_lan": [i for i in imgs if "thai_lan" in Path(i.rel_path).parts][
                : c["bench"]["frames"]["thai_lan"]
            ],
            "youtube": [i for i in imgs if "thai_lan" not in Path(i.rel_path).parts][
                : c["bench"]["frames"]["youtube"]
            ],
        }
    frames = {
        k: [(Path(i.rel_path).parts[-2], read_rgb(root / i.rel_path)) for i in v]
        for k, v in pick.items()
    }
    path = resolve_path(c["out"]) / "bench.csv"
    rows = []
    for label in labels:
        for t in c["bench"]["threads"]:
            p, cfg, _ = load(label, c, t, log)
            tiles = (cfg.get("preprocess") or {}).get("tiles")
            for src, fr in frames.items():
                predict_frame(
                    p, fr[0][1], tiles_for(fr[0][0], tiles)
                )
                sec, n_tiles = [], []
                for g, rgb in fr:
                    spec = tiles_for(g, tiles)
                    t0 = time.perf_counter()
                    predict_frame(p, rgb, spec)
                    p.sync()
                    sec.append(time.perf_counter() - t0)
                    n_tiles.append(len(tile_windows(*rgb.shape[:2], spec)) if spec else 0)
                rows.append(
                    dict(
                        model=label,
                        threads=t,
                        source=src,
                        frames=len(sec),
                        tiles_per_frame=float(np.mean(n_tiles)),
                        median_s=round(float(np.median(sec)), 3),
                        mean_s=round(float(np.mean(sec)), 3),
                        min_s=round(float(np.min(sec)), 3),
                    )
                )
                log.info(f"bench {rows[-1]}")
            del p
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    log.info(f"-> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--only", nargs="+", default=None, help="yolo frcnn df")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    c, log = load_config(a.config), get_logger()
    labels = a.only or list(c["models"])
    if a.bench:
        bench(labels, c, log)
        return
    for label in labels:
        predict(label, c, log)
    shutil.copy2(resolve_path(a.config), resolve_path(c["out"]) / "cpu_int8_v6.yaml")


if __name__ == "__main__":
    main()
