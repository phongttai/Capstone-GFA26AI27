from __future__ import annotations

import importlib
from pathlib import Path

import torch

from classification.evaluation.cost import classifier_cost
from classification.evaluation.metrics import (
    apply_threshold,
    confusion_figure,
    report,
    select_threshold,
)
from classification.preprocessing import images
from shared import tracking
from shared.run import mark_done, write_json

TRAINING = {
    "convnext": "classification.training.convnext",
    "yolo26_cls": "classification.training.yolo26_cls",
}


@torch.no_grad()
def _predict_torch(model, dl, device) -> tuple[list[int], list[list[float]]]:
    model.eval().to(device)
    ys, ps = [], []
    for x, y in dl:
        ps += model(x.to(device)).softmax(1).cpu().tolist()
        ys += y.tolist()
    return ys, ps


def _write_predictions(path: Path, dls: dict, preds: dict, classes: list[str]) -> None:
    import csv

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "file", "label", *[f"p_{c}" for c in classes]])
        for s, dl in dls.items():
            for (f, _), y, p in zip(dl.dataset.samples, *preds[s]):
                w.writerow([s, Path(f).name, classes[y], *[f"{v:.6g}" for v in p]])


def evaluate(cfg: dict, man: dict, run_dir: Path, device: str) -> tuple[dict, dict]:
    name, ck = cfg["experiment"]["model"], cfg["train"].get("checkpoint")
    splits = [s for s in ("val", "test") if s in man["counts"]]
    if name == "convnext":
        from classification.models import convnext
        from classification.training.convnext import loader

        model, classes = (
            convnext.load(
                run_dir, len(man["classes"]), ck, cfg["model"].get("arch", "convnext_tiny")
            ),
            man["classes"],
        )
        dls = {s: loader(man["image_root"], s, cfg["data"], cfg["train"]) for s in splits}
        preds = {s: _predict_torch(model, dls[s], device) for s in splits}
        _write_predictions(run_dir / "predictions.csv", dls, preds, classes)
        module = model
    else:
        from classification.models import yolo26_cls

        if (
            not ck and cfg["train"].get("checkpoint_select") == "last"
        ):
            ck = str(Path(run_dir) / "ultralytics" / "weights" / "last.pt")
        model = yolo26_cls.load(run_dir, ck)
        classes = yolo26_cls.classes_of(model)
        preds = {
            s: yolo26_cls.predict_split(model, man["image_root"], s, cfg["train"]["imgsz"])
            for s in splits
        }
        module = yolo26_cls.torch_module(model)
    res = {
        s: report(
            preds[s][0], [int(max(range(len(p)), key=p.__getitem__)) for p in preds[s][1]], classes
        )
        for s in preds
    }
    pos = (cfg.get("eval") or {}).get("threshold_class")
    if pos in classes and len(classes) == 2:
        k = classes.index(pos)
        thr = select_threshold(*preds["val"], k)
        res["threshold"] = {**thr, "class": pos}
        for s in preds:
            res[s]["at_val_threshold"] = report(
                preds[s][0],
                apply_threshold([p[k] for p in preds[s][1]], thr["threshold"], k),
                classes,
            )
    size = cfg["data"]["image_size"] if name == "convnext" else cfg["train"]["imgsz"]
    return res, classifier_cost(module, size, device)


def run_classification(cfg: dict, run_dir: Path, log, wandb_run) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = images.prepare(cfg, log)
    trainer = importlib.import_module(TRAINING[cfg["experiment"]["model"]])
    train_res = (
        trainer.train(cfg, man, run_dir, log, wandb_run)
        if trainer.needs_training(cfg)
        else {"skipped": "train.checkpoint given"}
    )
    res, cost = evaluate(cfg, man, run_dir, device)
    if (run_dir / "predictions.csv").exists():
        from classification.evaluation.fair import score_run

        score_run(run_dir, log)
    metrics = {
        "experiment": cfg["experiment"]["name"],
        "seed": cfg["experiment"]["seed"],
        "train": train_res,
        "data_counts": man["counts"],
        **res,
        "cost": cost,
    }
    write_json(run_dir / "metrics.json", metrics)
    last = "test" if "test" in res else "val"
    log.info(
        f"{last} acc {res[last]['accuracy']:.4f} macro-F1 {res[last]['macro_f1']:.4f} | {cost['params_m']:.1f} M params, "
        f"{cost['gflops']:.2f} GFLOPs, {cost['fps']:.1f} img/s on {cost['device']}"
    )
    figs = [
        confusion_figure(
            res[s], run_dir / "figures" / f"{s}_confusion.png", f"{cfg['experiment']['name']} {s}"
        )
        for s in ("val", "test")
        if s in res
    ]
    if "threshold" in res:
        t = res["threshold"]["threshold"]
        figs += [
            confusion_figure(
                res[s]["at_val_threshold"],
                run_dir / "figures" / f"{s}_confusion_valthr.png",
                f"{cfg['experiment']['name']} {s}, P({res['threshold']['class']}) >= {t:g}",
            )
            for s in ("val", "test")
            if s in res
        ]
    if wandb_run is not None:
        import wandb

        wandb_run.log({f"figures/{p.stem}": wandb.Image(str(p)) for p in figs})
    tracking.summary(wandb_run, {**{s: res[s] for s in ("val", "test") if s in res}, "cost": cost})
    mark_done(run_dir)
    return metrics
