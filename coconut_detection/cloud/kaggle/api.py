from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


def inside_kaggle() -> bool:
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/working").is_dir()


def has_credentials() -> bool:
    home = Path.home() / ".kaggle"
    return bool(
        os.environ.get("KAGGLE_API_TOKEN")
        or os.environ.get("KAGGLE_KEY")
        or any((home / f).exists() for f in ("access_token", "kaggle.json", "credentials.json"))
    )


def _cli() -> str:
    exe = shutil.which("kaggle")
    if not exe:
        raise RuntimeError("kaggle CLI not found: pip install kaggle (see requirements-cloud.txt)")
    return exe


def run(args: list[str], log=None) -> str:
    cmd = [_cli(), *args]
    if log:
        log.info("$ " + " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"kaggle {' '.join(args)} failed ({p.returncode}): {p.stderr.strip() or p.stdout.strip()}"
        )
    return p.stdout


def write_dataset_metadata(folder: Path, dataset_id: str, title: str) -> None:
    meta = {"title": title, "id": dataset_id, "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def dataset_exists(dataset_id: str) -> bool:
    try:
        run(["datasets", "status", dataset_id])
        return True
    except RuntimeError:
        return False


def push_dataset(folder: Path, dataset_id: str, title: str, message: str, log=None) -> str:
    write_dataset_metadata(folder, dataset_id, title)
    if dataset_exists(dataset_id):
        return run(
            ["datasets", "version", "-p", str(folder), "-m", message, "--dir-mode", "zip"], log
        )
    return run(["datasets", "create", "-p", str(folder), "--dir-mode", "zip"], log)


def write_kernel_metadata(
    folder: Path,
    kernel_id: str,
    title: str,
    code_file: str,
    dataset_sources: list[str],
    enable_gpu: bool = True,
    enable_internet: bool = True,
    kernel_sources: list[str] | None = None,
) -> Path:
    meta = {
        "id": kernel_id,
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": str(enable_gpu).lower(),
        "enable_tpu": "false",
        "enable_internet": str(enable_internet).lower(),
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": kernel_sources or [],
        "model_sources": [],
    }
    p = folder / "kernel-metadata.json"
    p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return p


def push_kernel(folder: Path, accelerator: str | None = None, log=None) -> str:
    args = ["kernels", "push", "-p", str(folder)]
    if accelerator:
        args += ["--accelerator", accelerator]
    return run(args, log)


def kernel_status(kernel_id: str) -> str:
    return run(["kernels", "status", kernel_id])


def pull_kernel_output(kernel_id: str, dest: Path, log=None, file_pattern: str | None = None) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    extra = ["--file-pattern", file_pattern] if file_pattern else []
    return run(["kernels", "output", kernel_id, "-p", str(dest), *extra], log)
