"""Detection + counting experiment, the same chain for every model:

  data      split v4 (detection/scripts/build_split.py, done once)
  -> preprocessing: this model's image version + format step; shared scoring GT (raw resolution)
  -> training (resumable, W&B)          -> models: the selected checkpoint as a Predictor
  -> inference on val / test (raw boxes saved)
  -> evaluation: fusion method, IoU and confidence chosen on val, applied unchanged to test; P/R/F1, mAP50,
     mAP50:95, AP by size, MAE, RMSE, exact-count rate, bias, total difference (all / near / far); speed; figures
  -> metrics.json + W&B summary.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from detection import registry
from detection.context import RunContext
from detection.data.labels import load_split
from detection.evaluation.metrics import coco_map, counting, prf_at
from detection.evaluation.postprocess import optimise
from detection.inference.fusion import fuse_predictions
from detection.inference.predict import predict_split, save_predictions
from detection.preprocessing import eval_gt
from shared import tracking
from shared.run import mark_done, write_json


def groups(coco: dict, cfg_groups: dict | None) -> dict:
    out: dict = {"all": None}
    for name, members in (cfg_groups or {}).items():
        files = {i["file_name"] for i in coco["images"] if i.get("group") in set(members)}
        if files:
            out[name] = files
    return out


def score_split(cfg: dict, coco: dict, fused: dict, thr: float) -> dict:
    res = {"detection": {}, "counting": {}}
    for g, files in groups(coco, cfg["data"].get("groups")).items():
        res["detection"][g] = {**coco_map(coco, fused, files),
                               "at_fixed": [prf_at(coco, fused, t, files=files) for t in cfg["eval"]["score_thrs"]],
                               "at_selected": prf_at(coco, fused, thr, files=files)}
        res["counting"][g] = counting(coco, fused, thr, files)
    return res


def prepare(ctx: RunContext) -> RunContext:
    ctx.eval_gt = eval_gt.prepare(ctx.cfg, ctx.log)
    ctx.manifest = registry.preprocessing(ctx.cfg["experiment"]["model"]).prepare(ctx.cfg, ctx.log)
    return ctx


def run_detection(cfg: dict, run_dir: Path, log, wandb_run) -> dict:
    name, d = cfg["experiment"]["model"], cfg["data"]
    ctx = prepare(RunContext(cfg, run_dir, log, wandb_run))
    trainer = registry.training(name)
    train_res = trainer.train(ctx) if trainer.needs_training(cfg) else {"skipped": "zero-shot or train.checkpoint given"}
    predictor = registry.model(name).load_predictor(ctx)

    raw, root = {}, Path(d["root"])                              # inference always on the raw frames
    tiles = (cfg.get("preprocess") or {}).get("tiles")           # youtube_1 frames: whole frame + tiles
    for lf in d["eval_lists"]:
        raw[lf] = {**predict_split(predictor, load_split(root, lf), root, cfg["inference"]["score_floor"], tiles,
                                   log.info), "list_file": lf}
        save_predictions(raw[lf], run_dir / "predictions" / f"{Path(lf).stem}.json")
    coco = {lf: json.loads(Path(ctx.eval_gt["outputs"][lf]["coco"]).read_text(encoding="utf-8")) for lf in raw}

    pp_cfg = cfg["postprocess"]
    pp = optimise(coco[d["val_list"]], raw[d["val_list"]], pp_cfg) if pp_cfg.get("search", True) \
        else {"criterion": "fixed", "best": {**pp_cfg["default"], "score_thr": pp_cfg["default"]["score"]}, "grid": []}
    best = pp["best"]
    log.info(f"post-processing chosen on {d['val_list']}: {best['method']} IoU {best['iou']} conf {best['score_thr']}")
    metrics = {"experiment": cfg["experiment"]["name"], "seed": cfg["experiment"]["seed"], "model": predictor.name,
               "variant": d.get("variant", "raw"), "train": train_res, "postprocess": pp, "splits": {}}
    for lf, r in raw.items():
        s = score_split(cfg, coco[lf], fuse_predictions(r, best["method"], best["iou"]), best["score_thr"])
        metrics["splits"][lf] = s
        a, c = s["detection"]["all"], s["counting"]["all"]
        log.info(f"{lf}: MAE {c['mae']:.2f} RMSE {c['rmse']:.2f} F1 {a['at_selected']['f1']:.3f} | "
                 f"mAP50 {a['map50']:.4f} mAP50:95 {a['map50_95']:.4f}")

    sp = cfg["eval"].get("speed", {})
    if sp.get("enabled", True):
        from detection.evaluation.speed import benchmark
        imgs = load_split(root, d.get("test_list") or d["val_list"])
        imgs = [imgs[i] for i in np.linspace(0, len(imgs) - 1, min(sp.get("n_images", 20), len(imgs))).astype(int)]
        metrics["speed"] = benchmark(predictor, [(root / i.rel_path, i.group) for i in imgs], best, tiles,
                                     sp.get("warmup", 10), sp.get("repeats", 50))
        log.info(f"speed on {metrics['speed']['device']}: {metrics['speed']['fps']:.2f} frames/s (batch 1, full pipeline)")
    write_json(run_dir / "metrics.json", metrics)
    if cfg.get("visualization", {}).get("enabled", True):
        from detection.evaluation.visualize import detection_figures
        detection_figures(run_dir, cfg, ctx.eval_gt, cfg["visualization"].get("n_examples", 12), wandb_run)
    tracking.summary(wandb_run, {"postprocess": best, "splits": metrics["splits"], "fps": metrics.get("speed", {}).get("fps")})
    mark_done(run_dir)
    return metrics
