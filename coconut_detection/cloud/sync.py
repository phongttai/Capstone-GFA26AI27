"""Automatic push of a finished run to Kaggle and/or S3, driven by the `sync:` section of the config
(cloud/configs/sync.yaml; everything is off by default). A failed upload is logged and never fails the run:
results always stay in outputs/runs/ locally and can be pushed again with cloud/scripts/kaggle_push.py or cloud/scripts/s3_push.py.
"""
from __future__ import annotations

from pathlib import Path

from cloud.aws import s3
from cloud.kaggle import api as kaggle
from cloud.staging import select_files, stage
from shared.config import resolve_path


def push_runs_to_kaggle(cfg: dict, message: str, log) -> None:
    k = cfg["sync"]["kaggle"]
    runs_root = resolve_path(cfg["paths"]["output_root"]) / "runs"
    files = select_files(runs_root, k.get("include_checkpoints", False))
    staging = stage(files, runs_root, resolve_path(cfg["paths"]["output_root"]) / "_staging" / "kaggle_runs")
    kaggle.push_dataset(staging, k["results_dataset"], k.get("results_title", "coconut-runs"), message, log)


def push_run_to_s3(cfg: dict, run_dir: Path, log) -> None:
    a = cfg["sync"]["s3"]
    if kaggle.inside_kaggle():
        s3.load_kaggle_secrets()
    files = select_files(run_dir, a.get("include_checkpoints", False))
    s3.upload_files(files, run_dir, a["bucket"], f"{a.get('prefix', 'runs')}/{run_dir.name}", log)


def sync_run(cfg: dict, run_dir: Path, log) -> dict:
    s, done = cfg.get("sync", {}), {}
    if s.get("kaggle", {}).get("enabled"):
        try:
            if kaggle.inside_kaggle() and not s["kaggle"].get("push_from_kaggle", False):
                log.info("inside a Kaggle kernel: /kaggle/working is saved as the kernel output; no dataset push")
            elif not kaggle.has_credentials():
                log.warning("Kaggle sync enabled but no credentials found (see README, section Kaggle)")
            else:
                push_runs_to_kaggle(cfg, f"run {run_dir.name}", log)
                done["kaggle"] = s["kaggle"]["results_dataset"]
        except Exception as e:  # noqa: BLE001 - upload must not lose a finished run
            log.error(f"Kaggle sync failed: {e}")
    if s.get("s3", {}).get("enabled"):
        try:
            push_run_to_s3(cfg, run_dir, log)
            done["s3"] = f"s3://{s['s3']['bucket']}/{s['s3'].get('prefix', 'runs')}/{run_dir.name}/"
        except Exception as e:  # noqa: BLE001
            log.error(f"S3 sync failed: {e}")
    return done
