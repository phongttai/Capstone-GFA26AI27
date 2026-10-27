"""Launch and control training on AWS SageMaker (cloud/configs/sagemaker.yaml).

  python cloud/scripts/sagemaker_job.py launch --config detection/configs/models/p_yolo26n.yaml [--seeds 0 1 2] [--set train.epochs=80]
  python cloud/scripts/sagemaker_job.py launch --mode tune --config detection/configs/tuning/yolo26n_optuna.yaml
  python cloud/scripts/sagemaker_job.py status   --job <job name>
  python cloud/scripts/sagemaker_job.py logs     --job <job name>          # follows CloudWatch logs until the job ends
  python cloud/scripts/sagemaker_job.py stop     --job <job name>
  python cloud/scripts/sagemaker_job.py download --job <job name>          # -> outputs/sagemaker/<job>/model/
Data must be in S3 first: python cloud/scripts/s3_push.py data --target s3 --bucket <bucket> --what uav (and leaf).
Re-launching with the same --checkpoint_key continues from the S3 checkpoints of an earlier job.
"""
import argparse
import json

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402

from cloud.aws import sagemaker
from shared.config import load_config, resolve_path
from shared.run import get_logger

DATA_CHANNELS = {"detection": ["uav"], "classification": ["leaf"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "status", "logs", "stop", "download"])
    ap.add_argument("--config")
    ap.add_argument("--mode", default="train", choices=["train", "tune"])
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--sm_config", default="cloud/sagemaker.yaml")
    ap.add_argument("--sm_set", nargs="*", default=[], help="overrides of the SageMaker config, e.g. sagemaker.spot=false")
    ap.add_argument("--checkpoint_key", default=None, help="reuse the S3 checkpoint folder of an earlier job")
    ap.add_argument("--job")
    a = ap.parse_args()
    log = get_logger()
    sm = load_config(a.sm_config, a.sm_set)["sagemaker"]
    if a.action != "launch":
        if not a.job:
            ap.error("--job is required")
        if a.action == "status":
            print(json.dumps(sagemaker.describe(a.job, sm["region"]), indent=2, default=str))
        elif a.action == "logs":
            sagemaker.stream_logs(a.job, sm["region"])
        elif a.action == "stop":
            sagemaker.stop(a.job, sm["region"]); log.info(f"stop requested for {a.job}")
        else:
            out = sagemaker.download_output(a.job, sm["region"], resolve_path("outputs") / "sagemaker" / a.job)
            log.info(f"downloaded to {out}")
        return
    if not a.config:
        ap.error("--config is required for launch")
    cfg = load_config(a.config, a.set)
    task = cfg["experiment"]["task"]
    channels = {ch: sm["channels"][ch] for ch in DATA_CHANNELS[task]}
    name = sagemaker.job_name(sm.get("job_prefix", "coconut"), cfg["experiment"]["name"])
    if a.checkpoint_key:
        sm["checkpoint_key"] = a.checkpoint_key
    hp = {"mode": a.mode, "config": a.config, "set": json.dumps(a.set), "seeds": json.dumps(a.seeds)}
    req = sagemaker.launch(sm, name, hp, channels, log)
    log.info(f"job: {name}\n  follow: python cloud/scripts/sagemaker_job.py logs --job {name}\n"
             f"  resume later from the same checkpoints: --checkpoint_key {req['CheckpointConfig']['S3Uri'].rstrip('/').split('/')[-1]}")


if __name__ == "__main__":
    main()
