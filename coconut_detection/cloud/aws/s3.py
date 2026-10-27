"""AWS S3: upload run results (or data) with boto3. Credentials come from the standard AWS chain, never from this
repo: `aws configure` (~/.aws/credentials), AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY env vars, or the IAM role of an
EC2/SageMaker machine. On Kaggle, store the keys as Kaggle Secrets and call load_kaggle_secrets() first.
The bucket should be private (S3 default: Block Public Access on)."""
from __future__ import annotations

import os
from pathlib import Path


def load_kaggle_secrets(names=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION")) -> list[str]:
    """Copy Kaggle Secrets into env vars (only inside a Kaggle kernel); returns the names that were found."""
    try:
        from kaggle_secrets import UserSecretsClient  # available only on Kaggle
    except ImportError:
        return []
    client, found = UserSecretsClient(), []
    for n in names:
        try:
            os.environ[n] = client.get_secret(n)
            found.append(n)
        except Exception:  # secret not attached to this notebook
            pass
    return found


def upload_files(files: list[Path], base: Path, bucket: str, prefix: str, log=None) -> int:
    try:
        import boto3
    except ImportError as e:
        raise ImportError("boto3 is not installed: pip install boto3 (see requirements-cloud.txt)") from e
    s3 = boto3.client("s3")
    prefix = prefix.strip("/")
    for f in files:
        key = f"{prefix}/{f.relative_to(base).as_posix()}" if prefix else f.relative_to(base).as_posix()
        s3.upload_file(str(f), bucket, key)
    if log:
        log.info(f"uploaded {len(files)} files to s3://{bucket}/{prefix}/")
    return len(files)
