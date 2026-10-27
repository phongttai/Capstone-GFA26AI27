"""Leaf classification experiment: preprocessing (layout check + one-off resize) -> training (ConvNeXt-Tiny:
two-phase Richter & Kim protocol; YOLO26-cls: Ultralytics) -> final weights -> val and test once (accuracy, macro
P/R/F1, confusion matrix) -> parameters / FLOPs / FPS -> figures -> metrics.json + W&B."""
from __future__ import annotations

import importlib
from pathlib import Path

import torch

from classification.evaluation.cost import classifier_cost
from classification.evaluation.metrics import confusion_figure, report
from classification.preprocessing import images
from shared import tracking
from shared.run import mark_done, write_json

TRAINING = {"convnext": "classification.training.convnext", "yolo26_cls": "classification.training.yolo26_cls"}


@torch.no_grad()
def _predict_torch(model, dl, device) -> tuple[list[int], list[int]]:
    model.eval().to(device)
    ys, ps = [], []
    for x, y in dl:
        ps += model(x.to(device)).argmax(1).cpu().tolist()
        ys += y.tolist()
    return ys, ps


def evaluate(cfg: dict, man: dict, run_dir: Path, device: str) -> tuple[dict, dict]:
    """(results per split, cost) with the final weights of this run."""
    name, ck = cfg["experiment"]["model"], cfg["train"].get("checkpoint")
    if name == "convnext":
        from classification.models import convnext
        from classification.training.convnext import loader
        model, classes = convnext.load(run_dir, len(man["classes"]), ck), man["classes"]
        preds = {s: _predict_torch(model, loader(man["image_root"], s, cfg["data"], cfg["train"]), device) for s in ("val", "test")}
        module = model
    else:
        from classification.models import yolo26_cls
        model = yolo26_cls.load(run_dir, ck)
        classes = yolo26_cls.classes_of(model)
        preds = {s: yolo26_cls.predict_split(model, man["image_root"], s, cfg["train"]["imgsz"]) for s in ("val", "test")}
        module = yolo26_cls.torch_module(model)
    res = {s: report(*preds[s], classes) for s in preds}
    return res, classifier_cost(module, cfg["data"]["image_size"], device)


def run_classification(cfg: dict, run_dir: Path, log, wandb_run) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = images.prepare(cfg, log)
    trainer = importlib.import_module(TRAINING[cfg["experiment"]["model"]])
    train_res = trainer.train(cfg, man, run_dir, log, wandb_run) if trainer.needs_training(cfg) else {"skipped": "train.checkpoint given"}
    res, cost = evaluate(cfg, man, run_dir, device)
    metrics = {"experiment": cfg["experiment"]["name"], "seed": cfg["experiment"]["seed"], "train": train_res,
               "data_counts": man["counts"], **res, "cost": cost}
    write_json(run_dir / "metrics.json", metrics)
    log.info(f"test acc {res['test']['accuracy']:.4f} macro-F1 {res['test']['macro_f1']:.4f} | {cost['params_m']:.1f} M params, "
             f"{cost['gflops']:.2f} GFLOPs, {cost['fps']:.1f} img/s on {cost['device']}")
    figs = [confusion_figure(res[s], run_dir / "figures" / f"{s}_confusion.png", f"{cfg['experiment']['name']} {s}")
            for s in res]
    if wandb_run is not None:
        import wandb
        wandb_run.log({f"figures/{p.stem}": wandb.Image(str(p)) for p in figs})
    tracking.summary(wandb_run, {"val": res["val"], "test": res["test"], "cost": cost})
    mark_done(run_dir)
    return metrics
