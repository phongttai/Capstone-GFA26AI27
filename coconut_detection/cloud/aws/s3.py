from __future__ import annotations

import os
from pathlib import Path


def load_kaggle_secrets(
    names=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION"),
) -> list[str]:
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        return []
    client, found = UserSecretsClient(), []
    for n in names:
        try:
            os.environ[n] = client.get_secret(n)
            found.append(n)
        except Exception:
            pass
    return found


def upload_files(files: list[Path], base: Path, bucket: str, prefix: str, log=None) -> int:
    try:
        import boto3
    except ImportError as e:
        raise ImportError(
            "boto3 is not installed: pip install boto3 (see requirements-cloud.txt)"
        ) from e
    s3 = boto3.client("s3")
    prefix = prefix.strip("/")
    for f in files:
        key = (
            f"{prefix}/{f.relative_to(base).as_posix()}"
            if prefix
            else f.relative_to(base).as_posix()
        )
        s3.upload_file(str(f), bucket, key)
    if log:
        log.info(f"uploaded {len(files)} files to s3://{bucket}/{prefix}/")
    return len(files)
