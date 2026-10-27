"""Kaggle kernel entry point (template). cloud/scripts/kaggle_kernel.py fills CONFIG / OVERRIDES and pushes it.

Inside the kernel: finds the code and data datasets under /kaggle/input, copies the code to /kaggle/working
(input is read-only), installs the extra packages, points the configs at the mounted data through the
COCONUT_* environment variables and runs <task>/scripts/train.py (task = first folder of the config path). Everything written to /kaggle/working/outputs is kept
by Kaggle as the kernel output (download it with: python cloud/scripts/kaggle_kernel.py pull).
"""
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

CONFIG = "__CONFIG__"
OVERRIDES = __OVERRIDES__  # noqa: F821 (filled in by cloud/scripts/kaggle_kernel.py)

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")


def find_dir(marker: str) -> Path | None:
    """Folder that directly contains `marker`; unzips archives once if the dataset was uploaded zipped."""
    for p in INPUT.rglob(marker):
        return p.parent
    for z in INPUT.rglob("*.zip"):
        dest = WORK / "unzipped" / z.stem
        if not dest.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(dest)
    for p in (WORK / "unzipped").rglob(marker) if (WORK / "unzipped").exists() else []:
        return p.parent
    return None


def main() -> None:
    code_cfg = find_dir("paths.yaml")  # <code>/shared/configs/paths.yaml
    if code_cfg is None:
        raise FileNotFoundError("code dataset not attached (shared/configs/paths.yaml not found)")
    code = WORK / "coconut_detection"
    if not code.exists():
        shutil.copytree(code_cfg.parent.parent, code)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(code / "requirements-kaggle.txt")],
                   check=True)
    env = dict(os.environ, COCONUT_OUTPUT_ROOT=str(WORK / "outputs"))
    uav, leaf = find_dir("split_report.json"), find_dir("split_config.json")
    if uav:
        env["COCONUT_UAV_ROOT"] = str(uav)
    if leaf:
        env["COCONUT_LEAF_ROOT"] = str(leaf)
    print(f"code={code} uav={uav} leaf={leaf}", flush=True)
    cmd = [sys.executable, f"{CONFIG.split('/')[0]}/scripts/train.py", "--config", CONFIG]
    if OVERRIDES:
        cmd += ["--set", *OVERRIDES]
    subprocess.run(cmd, check=True, cwd=code, env=env)


if __name__ == "__main__":
    main()
