from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Callable

import yaml

from shared.config import resolve_path
from shared.run import write_json
from shared import tracking

NOT_TRAIN_ARGS = (
    "extra",
    "checkpoint",
    "checkpoint_select",
    "checkpoint_metric",
    "class_weight",
    "stages",
    "albumentations",
)


def balanced_loss(trainer) -> None:
    import torch
    import torch.nn.functional as F
    from ultralytics.utils.torch_utils import unwrap_model

    labels = torch.tensor([s[1] for s in trainer.train_loader.dataset.samples])
    counts = torch.bincount(labels, minlength=len(trainer.data["names"])).float()
    weight = counts.sum() / (len(counts) * counts.clamp(min=1))

    def loss(preds, batch):
        preds = preds[1] if isinstance(preds, (list, tuple)) else preds
        value = F.cross_entropy(preds, batch["cls"], weight=weight.to(preds.device))
        return value, {"loss": value.detach()}

    unwrap_model(trainer.model).criterion = loss
    print(
        f"class_weight balanced: counts {counts.tolist()} -> weights {[round(w, 3) for w in weight.tolist()]}",
        flush=True,
    )


def macro_f1_fitness(trainer) -> None:
    import torch
    from sklearn.metrics import f1_score

    v = trainer.validator
    get_stats = v.get_stats

    def stats():
        out = dict(get_stats())
        y, p = torch.cat(v.targets).numpy(), torch.cat(v.pred)[:, 0].numpy()
        out["metrics/macro_f1"] = out["fitness"] = float(f1_score(y, p, average="macro"))
        return out

    v.get_stats = stats


def extra_callbacks(t: dict) -> dict[str, Callable]:
    cw, cm = t.get("class_weight"), t.get("checkpoint_metric")
    if cw not in (None, "balanced"):
        raise ValueError(f"train.class_weight must be null or balanced, got {cw!r}")
    if cm not in (None, "macro_f1"):
        raise ValueError(f"train.checkpoint_metric must be null or macro_f1, got {cm!r}")
    fns = ([balanced_loss] if cw == "balanced" else []) + (
        [macro_f1_fitness] if cm == "macro_f1" else []
    )
    return {"on_train_start": lambda trainer: [f(trainer) for f in fns]} if fns else {}


def enable_wandb(on: bool) -> None:
    from ultralytics import settings

    settings.update({"wandb": bool(on)})


def albumentations(specs: list[dict]) -> list:
    import albumentations as A

    return [getattr(A, x["name"])(**{k: v for k, v in x.items() if k != "name"}) for x in specs]


def train_args(t: dict) -> dict:
    args = {k: v for k, v in t.items() if k not in NOT_TRAIN_ARGS}
    args.update(t.get("extra") or {})
    if t.get("albumentations"):
        args["augmentations"] = albumentations(t["albumentations"])
    return args


def _finished(last: Path) -> bool:
    import torch

    ck = torch.load(last, map_location="cpu", weights_only=False)
    return ck.get("optimizer") is None or ck.get("epoch", -1) == -1


def train_once(
    weights: str,
    data: str,
    args: dict,
    project: Path,
    name: str,
    seed: int,
    callbacks: dict[str, Callable] | None = None,
    log=None,
    select: str = "best",
) -> Path:
    from ultralytics import YOLO

    last, best = project / name / "weights" / "last.pt", project / name / "weights" / "best.pt"
    if last.exists() and best.exists() and _finished(last):
        return last if select == "last" else best
    model = YOLO(str(last) if last.exists() else weights)
    for ev, fn in (callbacks or {}).items():
        model.add_callback(ev, fn)
    if last.exists():
        if log:
            log.info(f"Ultralytics: resuming {last}")
        model.train(resume=True)
    else:
        model.train(data=data, project=str(project), name=name, exist_ok=True, seed=seed, **args)
    out = last if select == "last" else best
    if not out.exists():
        raise FileNotFoundError(f"Ultralytics did not write {out}")
    return out


def stage_args(t: dict, stage: dict) -> dict:
    args = {**train_args(t), **{k: v for k, v in stage.items() if k not in ("name", "lr0_scale")}}
    if stage.get("lr0_scale") is not None and "lr0" not in stage:
        args["lr0"] = args["lr0"] * stage["lr0_scale"]
    return args


def stage_dir(i: int, stage: dict) -> str:
    return f"stage{i + 1}_{stage.get('name', 'run')}"


def train_staged(
    weights: str,
    data: str,
    t: dict,
    project: Path,
    seed: int,
    callbacks: dict[str, Callable] | None = None,
    log=None,
) -> Path:
    stages, select = t.get("stages") or [{}], t.get("checkpoint_select", "best")
    for i, st in enumerate(stages):
        name = "ultralytics" if i == len(stages) - 1 else stage_dir(i, st)
        if log:
            log.info(
                f"Ultralytics stage {i + 1}/{len(stages)} {st.get('name', '')}: freeze={st.get('freeze')} "
                f"from {weights} -> {name}"
            )
        weights = str(
            train_once(
                weights, data, stage_args(t, st), project, name, seed, callbacks, log, select
            )
        )
    return Path(weights)


def sample(trial, space: dict) -> dict:
    out = {}
    for name, s in space.items():
        if s["type"] == "float":
            out[name] = trial.suggest_float(
                name, s["low"], s["high"], log=s.get("log", False), step=s.get("step")
            )
        elif s["type"] == "int":
            out[name] = trial.suggest_int(
                name, s["low"], s["high"], log=s.get("log", False), step=s.get("step", 1)
            )
        elif s["type"] == "categorical":
            out[name] = trial.suggest_categorical(name, s["choices"])
        else:
            raise ValueError(f"unknown search-space type {s['type']!r} for {name}")
    return out


def make_pruner(optuna, p: dict):
    kind = p.get("type", "median")
    if kind == "median":
        return optuna.pruners.MedianPruner(
            n_startup_trials=p.get("n_startup_trials", 5), n_warmup_steps=p.get("n_warmup_steps", 5)
        )
    if kind == "hyperband":
        return optuna.pruners.HyperbandPruner(
            min_resource=p.get("min_resource", 5), reduction_factor=p.get("reduction_factor", 3)
        )
    return optuna.pruners.NopPruner()


class ConvergenceStop:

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
            self.log.info(
                f"no improvement > {self.min_delta} in {self.patience} finished trials: stopping"
            )
            study.stop()


def run_study(
    cfg: dict,
    data: str,
    log,
    data_fn: Callable[[dict], str] | None = None,
    evaluate_fn: Callable[[Path, dict], tuple[float, dict]] | None = None,
) -> dict:
    import optuna
    from optuna.storages import RDBStorage, RetryHeartbeatStaleTrialCallback

    tc = cfg["tuning"]
    study_dir = resolve_path(cfg["paths"]["output_root"]) / "tuning" / tc["study_name"]
    study_dir.mkdir(parents=True, exist_ok=True)
    storage = RDBStorage(
        f"sqlite:///{(study_dir / 'optuna.db').as_posix()}",
        heartbeat_interval=60,
        grace_period=180,
        failed_trial_callback=RetryHeartbeatStaleTrialCallback(max_retry=tc.get("retry_failed", 1)),
    )
    s = tc.get("sampler", {})
    study = optuna.create_study(
        study_name=tc["study_name"],
        storage=storage,
        load_if_exists=True,
        direction=tc.get("direction", "maximize"),
        pruner=make_pruner(optuna, tc.get("pruner", {})),
        sampler=optuna.samplers.TPESampler(
            seed=s.get("seed"),
            n_startup_trials=s.get("n_startup_trials", 10),
            multivariate=s.get("multivariate", False),
        ),
    )
    for params in tc.get("enqueue") or []:
        study.enqueue_trial(params, skip_if_exists=True)
    stages, start, seed = (
        cfg["train"].get("stages") or [{}],
        cfg["model"]["weights"],
        cfg["experiment"]["seed"],
    )
    for i, st in enumerate(stages[:-1]):
        start = str(
            train_once(
                start,
                data,
                stage_args(cfg["train"], st),
                study_dir,
                stage_dir(i, st),
                seed,
                extra_callbacks(cfg["train"]),
                log,
            )
        )
        log.info(f"tuning starts every trial from {start}")
    base, sign = (
        stage_args(cfg["train"], stages[-1]),
        1 if tc.get("direction", "maximize") == "maximize" else -1,
    )
    metric = tc.get("prune_metric", tc["metric"]) if evaluate_fn else tc["metric"]
    rsign = (
        sign
        * (1 if tc.get("prune_direction", tc.get("direction", "maximize")) == "maximize" else -1)
        if evaluate_fn
        else 1
    )

    def objective(trial):
        params = sample(trial, tc["search_space"])
        cfg_params = {k: v for k, v in params.items() if "." in k}
        args = {
            **base,
            **{k: v for k, v in params.items() if k not in cfg_params},
            "epochs": tc["trial_epochs"],
            "patience": tc.get("trial_patience", 10),
            "save_period": -1,
            "plots": False,
        }
        trial_data = data_fn(cfg_params) if data_fn else data
        name = f"trial_{trial.number:03d}"
        trial_dir = study_dir / "trials" / name
        trial_dir.mkdir(parents=True, exist_ok=True)
        run = tracking.start(
            cfg,
            trial_dir,
            "tune",
            tc["study_name"],
            f"{tc['study_name']}-{name}",
            {"trial_params": params, "trial_number": trial.number},
        )
        enable_wandb(run is not None)
        state = {"best": None, "pruned": False}

        def on_fit_epoch_end(trainer):
            v = trainer.metrics.get(metric)
            if v is None:
                return
            v = float(v) * rsign
            state["best"] = (
                v if state["best"] is None else (max if sign > 0 else min)(state["best"], v)
            )
            trial.report(v, trainer.epoch)
            if trial.should_prune():
                state["pruned"], trainer.stop = True, True

        failed = True
        try:
            for attempt in range(2):
                try:
                    best_pt = train_once(
                        start,
                        trial_data,
                        args,
                        trial_dir,
                        f"run{attempt}",
                        seed,
                        {"on_fit_epoch_end": on_fit_epoch_end, **extra_callbacks(cfg["train"])},
                        log,
                    )
                    break
                except RuntimeError as e:
                    if (
                        "out of memory" in str(e).lower()
                        and attempt == 0
                        and tc.get("oom_retry_halve_batch", True)
                        and args.get("batch", 16) > 2
                    ):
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
        if evaluate_fn:
            value, extra = evaluate_fn(best_pt, args)
            for k, v in extra.items():
                trial.set_user_attr(k, v)
            log.info(f"{name}: {tc['metric']} = {value:.4f} {extra} with {params}")
            return value
        if state["best"] is None:
            raise RuntimeError(f"{name}: metric {metric!r} was never reported by Ultralytics")
        log.info(f"{name}: {metric} = {state['best']:.4f} with {params}")
        return state["best"]

    st, timeout = tc.get("stop", {}), tc.get("timeout_hours")
    study.optimize(
        objective,
        n_trials=tc.get("n_trials"),
        timeout=timeout * 3600 if timeout else None,
        catch=(RuntimeError, FloatingPointError, ValueError),
        callbacks=[
            ConvergenceStop(
                tc.get("direction", "maximize"),
                st.get("target"),
                st.get("patience_trials", 10),
                st.get("min_delta", 0.0),
                log,
            )
        ],
    )
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError("no trial finished; check the trial logs")
    summary = {
        "study": tc["study_name"],
        "metric": tc["metric"],
        "best_value": study.best_value,
        "best_params": study.best_params,
        "best_trial": study.best_trial.number,
        "n_trials": len(study.trials),
    }
    (study_dir / "best_params.yaml").write_text(
        yaml.safe_dump(study.best_params, sort_keys=True), encoding="utf-8"
    )
    study.trials_dataframe().to_csv(study_dir / "trials.csv", index=False)
    write_json(study_dir / "summary.json", summary)
    log.info(
        f"best {tc['metric']} {study.best_value:.4f} (trial {study.best_trial.number}): {study.best_params}"
    )
    return summary


def best_config(cfg: dict, summary: dict) -> dict:
    final = copy.deepcopy(cfg)
    f = cfg["tuning"].get("final", {})
    for k, v in summary["best_params"].items():
        if "." in k:
            node, *path, leaf = [final, *k.split(".")]
            for part in path:
                node = node.setdefault(part, {})
            node[leaf] = v
        else:
            (final["train"]["stages"][-1] if final["train"].get("stages") else final["train"])[
                k
            ] = v
    if f.get("epochs"):
        final["train"]["epochs"] = f["epochs"]
    final["experiment"]["name"] = f"{cfg['experiment']['name']}_optuna"
    final.pop("tuning", None)
    return final
