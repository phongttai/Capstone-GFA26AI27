"""AWS S3: upload data (for SageMaker channels) or run results (cloud/aws/s3.py).

  python cloud/scripts/s3_push.py data --bucket <bucket> --what uav --dry_run
  python cloud/scripts/s3_push.py data --bucket <bucket> --what leaf
  python cloud/scripts/s3_push.py runs --bucket <bucket> --run outputs/runs/<run>
Keys go to s3://<bucket>/<prefix>/data/<dataset>/ (the channels of cloud/configs/sagemaker.yaml) or .../runs/.
Credentials: `aws configure`, environment variables or an IAM role (never in this repo).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402

from cloud.aws import s3  # noqa: E402
from cloud.staging import DATASETS, dataset_files, select_files  # noqa: E402
from shared.config import load_config, resolve_path  # noqa: E402
from shared.run import get_logger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["data", "runs"])
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", default="coconut")
    ap.add_argument("--what", choices=list(DATASETS))
    ap.add_argument("--run", help="one run folder (default: the whole outputs/runs)")
    ap.add_argument("--include_checkpoints", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    log, paths = get_logger(), load_config("shared/configs/paths.yaml")["paths"]
    if a.kind == "data":
        if not a.what:
            ap.error("--what is required for data")
        name, key = DATASETS[a.what]
        base = Path(paths[key]); files = dataset_files(base, a.what); prefix = f"{a.prefix}/data/{name}"
    else:
        base = Path(a.run).resolve() if a.run else resolve_path(paths["output_root"]) / "runs"
        files = select_files(base, a.include_checkpoints)
        prefix = f"{a.prefix}/runs/{base.name}" if a.run else f"{a.prefix}/runs"
    log.info(f"{len(files)} files, {sum(f.stat().st_size for f in files) / 2 ** 30:.2f} GB -> s3://{a.bucket}/{prefix}/")
    if a.dry_run:
        print("\n".join(str(f.relative_to(base)) for f in files[:20])); return
    s3.upload_files(files, base, a.bucket, prefix, log)


if __name__ == "__main__":
    main()
