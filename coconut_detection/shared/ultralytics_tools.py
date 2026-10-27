"""Ultralytics training + Optuna hyper-parameter search, shared by YOLO26 detection and YOLO26-cls.

Training (train_once): keys under `train:` are Ultralytics train arguments - transfer learning from the pretrained
weights, early stopping (patience), LR schedule (cos_lr, lrf), mixed precision (amp), multi-scale (multi_scale) and
the on-the-fly augmentation (mosaic, mixup, hsv_*, fliplr, flipud, degrees, translate, scale, ...). Checkpoints:
weights/last.pt every epoch; an interrupted run resumes with resume=True. W&B: Ultralytics' wandb callback logs
into the active wandb.run.

Optuna (run_study; optuna 5.0.0):
  1. each trial samples `search_space` (TPE) and fine-tunes for `trial_epochs`, reporting the val metric per epoch;
  2. not good enough -> other hyper-parameters: MedianPruner / Hyperband stops weak trials early; failures (OOM,
     NaN) do not stop the study (OOM retries once with half the batch);
  3. stop when converged: `stop.target`, or `stop.patience_trials` finished trials without improvement
     > `stop.min_delta`, or n_trials / timeout;
  4. SQLite storage (load_if_exists) + RetryHeartbeatStaleTrialCallback -> an interrupted study continues;
  5. one W&B run per trial (group = study); best params -> best_params.yaml. Test data is never used.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Callable

import yaml

from shared.config import resolve_path
from shared.run import write_json
from shared import tracking

NOT_TRAIN_ARGS = ("extra", "checkpoint")


def enable_wandb(on: bool) -> None:
    from ultralytics import settings
    settings.update({"wandb": bool(on)})


def train_args(t: dict) -> dict:
    args = {k: v for k, v in t.items() if k not in NOT_TRAIN_ARGS}
    args.update(t.get("extra") or {})
    return args


def _finished(last: Path) -> bool:
    """Ultralytics strips the optimizer from last.pt when a training completes."""
    import torch
    ck = torch.load(last, map_location="cpu", weights_only=False)
    return ck.get("optimizer") is None or ck.get("epoch", -1) == -1


def train_once(weights: str, data: str, args: dict, project: Path, name: str, seed: int,
               callbacks: dict[str, Callable] | None = None, log=None) -> Path:
    """Train (or resume) one Ultralytics run in project/name; returns weights/best.pt."""
    from ultralytics import YOLO
    last, best = project / name / "weights" / "last.pt", project / name / "weights" / "best.pt"
    if last.exists() and best.exists() and _finished(last):
        return best
    model = YOLO(str(last) if last.exists() else weights)
    for ev, fn in (callbacks or {}).items():
        model.add_callback(ev, fn)
    if last.exists():
        if log:
            log.info(f"Ultralytics: resuming {last}")
        model.train(resume=True)
    else:
        model.train(data=data, project=str(project), name=name, exist_ok=True, seed=seed, **args)
    if not best.exists():
        raise FileNotFoundError(f"Ultralytics did not write {best}")
    return best


# ---------------------------------------------------------------- Optuna
def sample(trial, space: dict) -> dict:
    out = {}
    for name, s in space.items():
        if s["type"] == "float":
            out[name] = trial.suggest_float(name, s["low"], s["high"], log=s.get("log", False), step=s.get("step"))
        elif s["type"] == "int":
            out[name] = trial.suggest_int(name, s["low"], s["high"], log=s.get("log", False), step=s.get("step", 1))
        elif s["type"] == "categorical":
            out[name] = trial.suggest_categorical(name, s["choices"])
        else:
            raise ValueError(f"unknown search-space type {s['type']!r} for {name}")
    return out


def make_pruner(optuna, p: dict):
    kind = p.get("type", "median")
    if kind == "median":
        return optuna.pruners.MedianPruner(n_startup_trials=p.get("n_startup_trials", 5), n_warmup_steps=p.get("n_warmup_steps", 5))
    if kind == "hyperband":
        return optuna.pruners.HyperbandPruner(min_resource=p.get("min_resource", 5), reduction_factor=p.get("reduction_factor", 3))
    return optuna.pruners.NopPruner()


class ConvergenceStop:
    """Study callback: stop at the target score or after `patience` finished trials without improvement."""

    def __init__(self, direction: str, target: float | None, patience: int, min_delta: float, log):
        self.sign = 1 if direction == "maximize" else -1
        self.target, self.patience, self.min_delta, self.log = target, patience, min_delta, log

    def __call__(self, study, trial):
        import optuna
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not done:
            return
        if self.target is not None and self.sign * (study.best_value - self.target) >= 0:
            self.log.info(f"target {self.target} reached ({study.best_value:.4f}): stopping")
            study.stop()
            return
        best, last_improved = -math.inf, 0
        for k, t in enumerate(done):
            if self.sign * t.value > best + self.min_delta:
                best, last_improved = self.sign * t.value, k
        if self.patience and len(done) - 1 - last_improved >= self.patience:
            self.log.info(f"no improvement > {self.min_delta} in {self.patience} finished trials: stopping")
            study.stop()


def run_study(cfg: dict, data: str, log) -> dict:
    import optuna
    from optuna.storages import RDBStorage, RetryHeartbeatStaleTrialCallback
    tc = cfg["tuning"]
    study_dir = resolve_path(cfg["paths"]["output_root"]) / "tuning" / tc["study_name"]
    study_dir.mkdir(parents=True, exist_ok=True)
    storage = RDBStorage(f"sqlite:///{(study_dir / 'optuna.db').as_posix()}", heartbeat_interval=60, grace_period=180,
                         failed_trial_callback=RetryHeartbeatStaleTrialCallback(max_retry=tc.get("retry_failed", 1)))
    s = tc.get("sampler", {})
    study = optuna.create_study(study_name=tc["study_name"], storage=storage, load_if_exists=True,
                                direction=tc.get("direction", "maximize"), pruner=make_pruner(optuna, tc.get("pruner", {})),
                                sampler=optuna.samplers.TPESampler(seed=s.get("seed"), n_startup_trials=s.get("n_startup_trials", 10)))
    for params in tc.get("enqueue") or []:
        study.enqueue_trial(params, skip_if_exists=True)
    metric, base, sign = tc["metric"], train_args(cfg["train"]), 1 if tc.get("direction", "maximize") == "maximize" else -1

    def objective(trial):
        params = sample(trial, tc["search_space"])
        args = {**base, **params, "epochs": tc["trial_epochs"], "patience": tc.get("trial_patience", 10),
                "save_period": -1, "plots": False}
        name = f"trial_{trial.number:03d}"
        trial_dir = study_dir / "trials" / name
        trial_dir.mkdir(parents=True, exist_ok=True)
        run = tracking.start(cfg, trial_dir, "tune", tc["study_name"], f"{tc['study_name']}-{name}",
                             {"trial_params": params, "trial_number": trial.number})
        enable_wandb(run is not None)
        state = {"best": None, "pruned": False}

        def on_fit_epoch_end(trainer):
            v = trainer.metrics.get(metric)
            if v is None:
                return
            v = float(v)
            state["best"] = v if state["best"] is None else (max if sign > 0 else min)(state["best"], v)
            trial.report(v, trainer.epoch)
            if trial.should_prune():
                state["pruned"], trainer.stop = True, True

        failed = True
        try:
            for attempt in range(2):
                try:
                    train_once(cfg["model"]["weights"], data, args, trial_dir, f"run{attempt}", cfg["experiment"]["seed"],
                               {"on_fit_epoch_end": on_fit_epoch_end}, log)
                    break
                except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError
                    if "out of memory" in str(e).lower() and attempt == 0 and tc.get("oom_retry_halve_batch", True) \
                            and args.get("batch", 16) > 2:
                        args["batch"] = max(2, int(args["batch"]) // 2)
                        log.warning(f"{name}: CUDA OOM, retrying with batch {args['batch']}")
                        continue
                    raise
            failed = False
        finally:
            tracking.summary(run, {"trial_best": state["best"], "pruned": state["pruned"]})
            tracking.finish(run, failed)
        if state["pruned"]:
            raise optuna.TrialPruned()
        if state["best"] is None:
            raise RuntimeError(f"{name}: metric {metric!r} was never reported by Ultralytics")
        log.info(f"{name}: {metric} = {state['best']:.4f} with {params}")
        return state["best"]

    st, timeout = tc.get("stop", {}), tc.get("timeout_hours")
    study.optimize(objective, n_trials=tc.get("n_trials"), timeout=timeout * 3600 if timeout else None,
                   catch=(RuntimeError, FloatingPointError, ValueError),
                   callbacks=[ConvergenceStop(tc.get("direction", "maximize"), st.get("target"),
                                              st.get("patience_trials", 10), st.get("min_delta", 0.0), log)])
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError("no trial finished; check the trial logs")
    summary = {"study": tc["study_name"], "metric": metric, "best_value": study.best_value,
               "best_params": study.best_params, "best_trial": study.best_trial.number, "n_trials": len(study.trials)}
    (study_dir / "best_params.yaml").write_text(yaml.safe_dump(study.best_params, sort_keys=True), encoding="utf-8")
    study.trials_dataframe().to_csv(study_dir / "trials.csv", index=False)
    write_json(study_dir / "summary.json", summary)
    log.info(f"best {metric} {study.best_value:.4f} (trial {study.best_trial.number}): {study.best_params}")
    return summary


def best_config(cfg: dict, summary: dict) -> dict:
    """Config for the final retrain: best params merged into train, full epoch budget, new experiment name."""
    final = copy.deepcopy(cfg)
    f = cfg["tuning"].get("final", {})
    final["train"].update(summary["best_params"])
    if f.get("epochs"):
        final["train"]["epochs"] = f["epochs"]
    final["experiment"]["name"] = f"{cfg['experiment']['name']}_optuna"
    final.pop("tuning", None)
    return final
