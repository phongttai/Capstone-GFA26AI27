"""Command-line runner shared by detection/scripts/train.py and classification/scripts/train.py:
one run per seed, resume (--resume <run folder> or --auto_resume), W&B start/finish, optional push to Kaggle / S3.

  --config <yaml> [--seeds 0 1 2] [--set key=value ...]
  --resume outputs/runs/<run>        continue an interrupted run with its saved config
  --auto_resume                      continue the newest unfinished run of each seed, skip finished seeds
"""
from __future__ import annotations

import argparse
import copy
import json
import traceback
from pathlib import Path
from typing import Callable

from shared import tracking
from shared.config import load_config, set_key
from shared.run import create_run_dir, finished_run, get_logger, latest_unfinished_run, open_run_dir, seed_everything

RunFn = Callable[[dict, Path, object, object], dict]


def run_one(run_fn: RunFn, cfg: dict, run_dir: Path, log) -> None:
    seed_everything(cfg["experiment"]["seed"], cfg.get("train", {}).get("deterministic", False))
    run = tracking.start(cfg, run_dir)
    failed = True
    try:
        run_fn(cfg, run_dir, log, run)
        failed = False
    except Exception:
        log.error(traceback.format_exc())
        raise
    finally:
        tracking.finish(run, failed)
    from cloud.sync import sync_run
    pushed = sync_run(cfg, run_dir, log)
    if pushed:
        log.info(f"pushed: {pushed}")


def main(run_fn: RunFn, adapt_seed_cfg: Callable[[dict, dict | None], dict] | None = None) -> None:
    """adapt_seed_cfg(cfg, first_run_metrics) lets a task change runs 2..N from run 1 (Richter & Kim protocol)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--auto_resume", action="store_true")
    a = ap.parse_args()
    if a.resume:
        run_dir, cfg = open_run_dir(a.resume)
        log = get_logger(run_dir)
        log.info(f"resuming {run_dir}")
        run_one(run_fn, cfg, run_dir, log)
        return
    if not a.config:
        ap.error("--config or --resume is required")
    base, first = load_config(a.config, a.set), None
    for k, seed in enumerate(a.seeds or [base["experiment"]["seed"]]):
        cfg = copy.deepcopy(base)
        set_key(cfg, "experiment.seed", seed)
        if k > 0 and adapt_seed_cfg:
            cfg = adapt_seed_cfg(cfg, first)
        done = finished_run(cfg) if a.auto_resume else None
        if done is not None:
            get_logger().info(f"seed {seed}: finished run {done} exists, skipping")
        else:
            run_dir = latest_unfinished_run(cfg) if a.auto_resume else None
            run_dir, cfg = open_run_dir(run_dir) if run_dir else (create_run_dir(cfg), cfg)
            log = get_logger(run_dir)
            log.info(f"run folder: {run_dir} (seed {seed})")
            run_one(run_fn, cfg, run_dir, log)
            done = run_dir
        if k == 0 and (done / "metrics.json").exists():
            first = json.loads((done / "metrics.json").read_text(encoding="utf-8"))
