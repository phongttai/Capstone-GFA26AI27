import argparse
import json

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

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
    ap.add_argument("--sm_config", default="cloud/configs/sagemaker.yaml")
    ap.add_argument(
        "--sm_set",
        nargs="*",
        default=[],
        action="extend",
        help="overrides of the SageMaker config, e.g. sagemaker.spot=false (repeatable)",
    )
    ap.add_argument(
        "--checkpoint_key", default=None, help="reuse the S3 checkpoint folder of an earlier job"
    )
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
            sagemaker.stop(a.job, sm["region"])
            log.info(f"stop requested for {a.job}")
        else:
            out = sagemaker.download_output(
                a.job, sm["region"], resolve_path("outputs") / "sagemaker" / a.job
            )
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
    hp = {
        "mode": a.mode,
        "config": a.config,
        "set": json.dumps(a.set),
        "seeds": json.dumps(a.seeds),
    }
    req = sagemaker.launch(sm, name, hp, channels, log)
    log.info(
        f"job: {name}\n  follow: python cloud/scripts/sagemaker_job.py logs --job {name}\n"
        f"  resume later from the same checkpoints: --checkpoint_key {req['CheckpointConfig']['S3Uri'].rstrip('/').split('/')[-1]}"
    )


if __name__ == "__main__":
    main()
