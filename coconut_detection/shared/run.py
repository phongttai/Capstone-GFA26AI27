"""Run folders, seeding, logging and environment capture.

outputs/runs/<YYYYmmdd-HHMMSS>_<experiment>_s<seed>/ holds config.yaml, env.json, train.log, run_state.json
(W&B id, phase status), the framework's checkpoints and metrics.json. Resuming re-opens the same folder.
"""
from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import yaml

from shared.config import resolve_path

TRACKED_PACKAGES = ("torch", "torchvision", "pytorch-lightning", "torchmetrics", "ultralytics", "deepforest",
                    "transformers", "sahi", "ensemble-boxes", "pycocotools", "scikit-learn", "opencv-python",
                    "optuna", "wandb", "numpy", "kaggle", "boto3")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    from pytorch_lightning import seed_everything as pl_seed  # seeds python, numpy, torch (+ workers)
    pl_seed(seed, workers=True)
    if deterministic:
        import torch
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": {}}
    for name in TRACKED_PACKAGES:
        try:
            env["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
    except ImportError:
        pass
    return env


def runs_root(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["output_root"]) / "runs"


def _pattern(cfg: dict) -> str:
    return f"*_{cfg['experiment']['name']}_s{cfg['experiment']['seed']}"


def create_run_dir(cfg: dict) -> Path:
    run = runs_root(cfg) / f"{datetime.now():%Y%m%d-%H%M%S}_{cfg['experiment']['name']}_s{cfg['experiment']['seed']}"
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    write_json(run / "env.json", environment())
    return run


def open_run_dir(run: str | Path) -> tuple[Path, dict]:
    """Existing run folder + its saved config (the saved config wins on resume)."""
    run = Path(run).resolve()
    if not (run / "config.yaml").exists():
        raise FileNotFoundError(f"{run} is not a run folder (config.yaml missing)")
    write_json(run / f"env_resume_{datetime.now():%Y%m%d-%H%M%S}.json", environment())
    return run, yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))


def latest_unfinished_run(cfg: dict) -> Path | None:
    root = runs_root(cfg)
    cands = sorted((p for p in root.glob(_pattern(cfg)) if not (p / "DONE").exists()), reverse=True) if root.exists() else []
    return cands[0] if cands else None


def finished_run(cfg: dict) -> Path | None:
    root = runs_root(cfg)
    done = sorted((p for p in root.glob(_pattern(cfg)) if (p / "DONE").exists()), reverse=True) if root.exists() else []
    return done[0] if done else None


def mark_done(run: Path) -> None:
    (run / "DONE").write_text(datetime.now().isoformat(), encoding="utf-8")


def read_state(run: Path) -> dict:
    p = run / "run_state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def update_state(run: Path, **kv) -> dict:
    st = {**read_state(run), **kv}
    write_json(run / "run_state.json", st)
    return st


def get_logger(run_dir: Path | None = None, name: str = "coconut") -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    if not any(type(h) is logging.StreamHandler for h in log.handlers):
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        log.addHandler(h)
    if run_dir is not None:
        target = str((run_dir / "train.log").resolve())
        if not any(isinstance(h, logging.FileHandler) and h.baseFilename == target for h in log.handlers):
            fh = logging.FileHandler(target, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            log.addHandler(fh)
    return log


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path
