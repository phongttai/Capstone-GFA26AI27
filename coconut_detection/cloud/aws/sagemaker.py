"""AWS SageMaker training jobs, driven with boto3 (stable CreateTrainingJob API; the SageMaker Python SDK v3
changed its training API, so it is not required here).

A job = AWS PyTorch training container (cloud/configs/sagemaker.yaml: image, verified tag list at
github.com/aws/deep-learning-containers/tree/main/docs/src/data/pytorch-training) + our code as sourcedir.tar.gz
(script mode: the container installs requirements.txt from it and runs sm_entry.py, a copy of
cloud/aws/entry_sagemaker.py) + S3 data channels.

Control of the training process:
  - CheckpointConfig: /opt/ml/checkpoints <-> S3 continuously; outputs/runs and tuning studies are written there,
    so a stopped or spot-interrupted job restarts and resumes from the last checkpoint (Managed Spot Training).
  - MetricDefinitions: regexes on our log lines -> loss / val metrics as CloudWatch metrics in the console.
  - status / logs (CloudWatch) / stop / download through cloud/scripts/sagemaker_job.py; W&B for live curves.
Secrets: W&B key from AWS Secrets Manager inside the job (WANDB_SECRET_NAME); nothing secret in the job definition.
"""
from __future__ import annotations

import io
import json
import tarfile
import time
from datetime import datetime
from pathlib import Path

from shared.config import PROJECT_ROOT

CODE_PARTS = ["shared", "cloud", "detection", "classification"]
LOG_GROUP = "/aws/sagemaker/TrainingJobs"
METRIC_DEFINITIONS = [  # matched against the log lines written by engine/trainer.py and pipeline/*.py
    {"Name": "train:loss", "Regex": r"epoch \d+/\d+ loss ([0-9.eE+-]+)"},
    {"Name": "val:select_metric", "Regex": r"val \S+ ([0-9.eE+-]+) \(best"},
    {"Name": "val:mae", "Regex": r"val\.txt: MAE ([0-9.]+)"},
    {"Name": "test:mae", "Regex": r"test\.txt: MAE ([0-9.]+)"},
    {"Name": "test:map50", "Regex": r"test\.txt: .*mAP50 ([0-9.]+)"},
    {"Name": "tune:best", "Regex": r"best \S+ ([0-9.]+) \(trial"},
]


def _boto(service: str, region: str):
    try:
        import boto3
    except ImportError as e:
        raise ImportError("boto3 is not installed: pip install -r requirements-cloud.txt") from e
    return boto3.client(service, region_name=region)


def build_sourcedir(requirements: Path) -> bytes:
    """tar.gz of the code (no data, no outputs) + requirements.txt for the container + sm_entry.py at the root."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for part in CODE_PARTS:
            p = PROJECT_ROOT / part
            for f in sorted(p.rglob("*")) if p.is_dir() else []:
                if f.is_file() and "__pycache__" not in f.parts:
                    tar.add(f, arcname=f.relative_to(PROJECT_ROOT).as_posix())
        tar.add(requirements, arcname="requirements.txt")
        tar.add(Path(__file__).with_name("entry_sagemaker.py"), arcname="sm_entry.py")
    return buf.getvalue()


def job_name(prefix: str, experiment: str) -> str:
    raw = f"{prefix}-{experiment}-{datetime.now().strftime('%Y%m%d-%H%M%S')}".lower()
    return "".join(c if c.isalnum() or c == "-" else "-" for c in raw)[:63].strip("-")


def launch(sm_cfg: dict, name: str, hyperparameters: dict, channels: dict[str, str], log) -> dict:
    region, bucket, prefix = sm_cfg["region"], sm_cfg["bucket"], sm_cfg.get("prefix", "coconut").strip("/")
    s3 = _boto("s3", region)
    key = f"{prefix}/code/{name}/sourcedir.tar.gz"
    s3.put_object(Bucket=bucket, Key=key, Body=build_sourcedir(PROJECT_ROOT / sm_cfg.get("requirements", "requirements-sagemaker.txt")))
    hp = {"sagemaker_program": "sm_entry.py", "sagemaker_submit_directory": f"s3://{bucket}/{key}",
          "sagemaker_region": region, "sagemaker_container_log_level": "20"}
    hp.update({k: json.dumps(v) for k, v in hyperparameters.items()})  # script mode: JSON-encoded values
    spot = bool(sm_cfg.get("spot", True))
    req = {
        "TrainingJobName": name,
        "AlgorithmSpecification": {"TrainingImage": sm_cfg["image"], "TrainingInputMode": sm_cfg.get("input_mode", "File"),
                                   "MetricDefinitions": METRIC_DEFINITIONS, "EnableSageMakerMetricsTimeSeries": True},
        "RoleArn": sm_cfg["role_arn"],
        "HyperParameters": hp,
        "InputDataConfig": [{"ChannelName": ch, "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": uri, "S3DataDistributionType": "FullyReplicated"}}}
            for ch, uri in channels.items()],
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/{prefix}/sagemaker-output/"},
        "CheckpointConfig": {"S3Uri": f"s3://{bucket}/{prefix}/checkpoints/{sm_cfg.get('checkpoint_key') or name}/",
                             "LocalPath": "/opt/ml/checkpoints"},
        "ResourceConfig": {"InstanceType": sm_cfg["instance_type"], "InstanceCount": 1,
                           "VolumeSizeInGB": sm_cfg.get("volume_gb", 100)},
        "StoppingCondition": {"MaxRuntimeInSeconds": int(sm_cfg.get("max_run_hours", 24) * 3600),
                              **({"MaxWaitTimeInSeconds": int(sm_cfg.get("max_wait_hours", 48) * 3600)} if spot else {})},
        "EnableManagedSpotTraining": spot,
        "Environment": {k: str(v) for k, v in (sm_cfg.get("environment") or {}).items()},
        "Tags": [{"Key": "project", "Value": "coconut-uav"}],
    }
    _boto("sagemaker", region).create_training_job(**req)
    log.info(f"launched SageMaker job {name} on {sm_cfg['instance_type']} (spot={spot}); checkpoints -> "
             f"{req['CheckpointConfig']['S3Uri']}")
    return req


def describe(name: str, region: str) -> dict:
    d = _boto("sagemaker", region).describe_training_job(TrainingJobName=name)
    keep = ("TrainingJobStatus", "SecondaryStatus", "FailureReason", "TrainingStartTime", "TrainingEndTime",
            "BillableTimeInSeconds", "TrainingTimeInSeconds", "FinalMetricDataList", "ModelArtifacts")
    return {k: d.get(k) for k in keep if d.get(k) is not None}


def stop(name: str, region: str) -> None:
    _boto("sagemaker", region).stop_training_job(TrainingJobName=name)


def stream_logs(name: str, region: str, follow: bool = True, poll_s: int = 15) -> None:
    logs = _boto("logs", region)
    tokens: dict[str, str] = {}
    while True:
        streams = logs.describe_log_streams(logGroupName=LOG_GROUP, logStreamNamePrefix=name).get("logStreams", [])
        for s in streams:
            kw = {"logGroupName": LOG_GROUP, "logStreamName": s["logStreamName"], "startFromHead": True}
            if s["logStreamName"] in tokens:
                kw["nextToken"] = tokens[s["logStreamName"]]
            r = logs.get_log_events(**kw)
            for e in r["events"]:
                print(e["message"])
            tokens[s["logStreamName"]] = r["nextForwardToken"]
        status = describe(name, region)["TrainingJobStatus"]
        if not follow or status in ("Completed", "Failed", "Stopped"):
            print(f"[job status: {status}]")
            return
        time.sleep(poll_s)


def download_output(name: str, region: str, dest: Path) -> Path:
    art = describe(name, region).get("ModelArtifacts", {}).get("S3ModelArtifacts")
    if not art:
        raise RuntimeError(f"{name} has no model artifact yet")
    bucket, key = art.replace("s3://", "").split("/", 1)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "model.tar.gz"
    _boto("s3", region).download_file(bucket, key, str(out))
    with tarfile.open(out) as tar:
        tar.extractall(dest / "model", filter="data")
    return dest / "model"
