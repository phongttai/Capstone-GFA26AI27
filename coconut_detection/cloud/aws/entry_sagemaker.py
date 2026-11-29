import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
CKPT, MODEL = Path("/opt/ml/checkpoints"), Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
CHANNELS = {"uav": "COCONUT_UAV_ROOT", "leaf": "COCONUT_LEAF_ROOT"}


def load_wandb_key() -> None:
    secret = os.environ.get("WANDB_SECRET_NAME")
    if not secret or os.environ.get("WANDB_API_KEY"):
        return
    import boto3
    try:
        value = boto3.client("secretsmanager").get_secret_value(SecretId=secret)["SecretString"]
    except Exception as e:  # noqa: BLE001 - tracking must never stop training (shared/tracking.py)
        print(f"W&B key not loaded from secret {secret!r} ({e}); training continues without W&B", flush=True)
        return
    try:
        value = json.loads(value).get("WANDB_API_KEY", value)
    except (json.JSONDecodeError, AttributeError):
        pass
    os.environ["WANDB_API_KEY"] = value


def memory_monitor(period_s: int = 120) -> None:
    import psutil
    peak = 0.0
    while True:
        vm = psutil.virtual_memory()
        peak = max(peak, vm.percent)
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        warn = " WARNING RAM > 90 %" if vm.percent > 90 else ""
        print(f"[mem] RAM {vm.used / 2**30:.1f}/{vm.total / 2**30:.1f} GB ({vm.percent:.0f} %, peak {peak:.0f} %) "
              f"GPU MiB used,total {gpu}{warn}", flush=True)
        time.sleep(period_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="train", choices=["train", "tune"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", default="[]", help="JSON list of key=value overrides")
    ap.add_argument("--seeds", default="null", help="JSON list of seeds or null")
    a, _ = ap.parse_known_args()
    env = dict(os.environ)
    for ch, var in CHANNELS.items():
        d = os.environ.get(f"SM_CHANNEL_{ch.upper()}")
        if d:
            env[var] = d
    env["COCONUT_OUTPUT_ROOT"] = str(CKPT)
    env["COCONUT_CONVERTED_ROOT"] = "/tmp/coconut_converted"
    os.environ.update(env)
    load_wandb_key()
    env["WANDB_API_KEY"] = os.environ.get("WANDB_API_KEY", "")
    overrides = json.loads(a.set) if a.set.startswith("[") else [a.set]
    seeds = json.loads(a.seeds)
    task = a.config.replace("\\", "/").split("/")[0]
    if a.mode == "tune":
        tune = "detection/scripts/tune_yolo.py" if task == "detection" else "classification/scripts/tune_yolo_cls.py"
        cmd = [sys.executable, tune, "--config", a.config]
    else:
        cmd = [sys.executable, f"{task}/scripts/train.py", "--config", a.config, "--auto_resume"]
        if seeds:
            cmd += ["--seeds", *map(str, seeds)]
    if overrides:
        cmd += ["--set", *overrides]
    print("running:", " ".join(cmd), flush=True)
    threading.Thread(target=memory_monitor, daemon=True).start()
    rc = subprocess.run(cmd, cwd=CODE, env=env).returncode
    MODEL.mkdir(parents=True, exist_ok=True)
    for pat in ("runs/*/metrics.json", "runs/*/config.yaml", "runs/*/env.json", "runs/*/history.csv", "runs/*/train.log",
                "runs/*/checkpoints/best.pt", "runs/*/ultralytics/weights/best.pt", "runs/*/checkpoints/best.ckpt",
                "runs/*/final.pt", "runs/*/figures/*.png", "runs/*/predictions/*.json",
                "tuning/*/summary.json", "tuning/*/best_params.yaml", "tuning/*/trials.csv"):
        for f in CKPT.glob(pat):
            dst = MODEL / f.relative_to(CKPT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
    sys.exit(rc)


if __name__ == "__main__":
    main()
