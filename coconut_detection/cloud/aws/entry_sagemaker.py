"""Entry point inside the SageMaker training container (copied as sm_entry.py to the root of sourcedir.tar.gz).

SageMaker passes hyperparameters as command-line arguments (--mode train|tune --config ... --set [...]) and data
channels as /opt/ml/input/data/<channel> (env SM_CHANNEL_<NAME>). This script:
  1. maps channels to the COCONUT_* paths (uav, leaf) and writes all outputs to
     /opt/ml/checkpoints (synced to S3 continuously -> resume after a stop or spot interruption);
  2. reads the W&B API key from AWS Secrets Manager (env WANDB_SECRET_NAME) when given;
  3. resumes the newest unfinished run of this experiment if one is in /opt/ml/checkpoints, else starts one;
  4. copies metrics, configs and best weights to /opt/ml/model (-> model.tar.gz in the S3 output path).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
CKPT, MODEL = Path("/opt/ml/checkpoints"), Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
CHANNELS = {"uav": "COCONUT_UAV_ROOT", "leaf": "COCONUT_LEAF_ROOT"}


def load_wandb_key() -> None:
    secret = os.environ.get("WANDB_SECRET_NAME")
    if not secret or os.environ.get("WANDB_API_KEY"):
        return
    import boto3
    value = boto3.client("secretsmanager").get_secret_value(SecretId=secret)["SecretString"]
    try:
        value = json.loads(value).get("WANDB_API_KEY", value)
    except (json.JSONDecodeError, AttributeError):
        pass
    os.environ["WANDB_API_KEY"] = value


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
    task = a.config.replace("\\", "/").split("/")[0]   # detection | classification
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
    rc = subprocess.run(cmd, cwd=CODE, env=env).returncode
    MODEL.mkdir(parents=True, exist_ok=True)
    for pat in ("runs/*/metrics.json", "runs/*/config.yaml", "runs/*/env.json", "runs/*/history.csv", "runs/*/train.log",
                "runs/*/checkpoints/best.pt", "runs/*/ultralytics/weights/best.pt", "runs/*/checkpoints/best.ckpt",
                "runs/*/final.pt", "runs/*/figures/*.png",
                "tuning/*/summary.json", "tuning/*/best_params.yaml", "tuning/*/trials.csv"):
        for f in CKPT.glob(pat):
            dst = MODEL / f.relative_to(CKPT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
    sys.exit(rc)


if __name__ == "__main__":
    main()
