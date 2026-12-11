import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

CONFIG = "__CONFIG__"
OVERRIDES = __OVERRIDES__  # noqa: F821 (filled in by cloud/scripts/kaggle_kernel.py)
SEEDS = __SEEDS__  # noqa: F821 (list of seeds run one after the other, or None = the config's seed)
DATASETS = __DATASETS__    # noqa: F821 {"code": slug, "uav": slug, "leaf": slug}
RESUME_FROM = __RESUME_FROM__  # noqa: F821 slug of an attached earlier kernel whose outputs/runs hold an unfinished run

INPUT, WORK, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/coconut")


def find_dataset(slug: str) -> Path | None:
    for p in INPUT.rglob(slug):
        if p.is_dir():
            return p
    return None


def materialize(src: Path, dest: Path, needed: list[str]) -> Path:
    if all((src / n).is_dir() for n in needed):
        return src
    if not dest.exists():
        for child in src.iterdir():
            if child.suffix == ".zip" and not (src / child.stem).is_dir():
                with zipfile.ZipFile(child) as z:
                    z.extractall(dest / child.stem)
            elif child.is_dir():
                shutil.copytree(child, dest / child.name)
            else:
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(child, dest / child.name)
    missing = [n for n in needed if not (dest / n).is_dir()]
    if missing:
        raise FileNotFoundError(f"{src}: folders {missing} not found (also not as .zip)")
    return dest


def main() -> None:
    code_src = find_dataset(DATASETS["code"])
    if code_src is None:
        raise FileNotFoundError(f"code dataset {DATASETS['code']} not attached")
    code = TMP / "code"
    if not code.exists():
        shutil.copytree(materialize(code_src, TMP / "code_unzipped", ["shared", "detection", "classification"]), code)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(code / "requirements-kaggle.txt")], check=True)
    env = dict(os.environ, COCONUT_OUTPUT_ROOT=str(WORK / "outputs"), COCONUT_CONVERTED_ROOT=str(TMP / "converted"),
               WANDB_MODE="offline")
    for key, var, needed in (("uav", "COCONUT_UAV_ROOT", ["images", "labels"]),
                             ("leaf", "COCONUT_LEAF_ROOT", ["train", "val"])):
        src = find_dataset(DATASETS[key]) if DATASETS.get(key) else None
        if src:
            env[var] = str(materialize(src, TMP / key, needed))
    print(f"code={code} uav={env.get('COCONUT_UAV_ROOT')} leaf={env.get('COCONUT_LEAF_ROOT')}", flush=True)
    if RESUME_FROM:
        # previous session's output (stopped by train.max_time): copy its runs so --auto_resume continues them
        src = next((p for p in INPUT.rglob("runs") if p.is_dir() and p.parent.name == "outputs"
                    and RESUME_FROM in p.as_posix()), None)
        if src is None:
            raise FileNotFoundError(f"no outputs/runs in the attached kernel {RESUME_FROM}")
        shutil.copytree(src, WORK / "outputs" / "runs", dirs_exist_ok=True)
        print(f"resuming runs from {src}: {sorted(p.name for p in src.iterdir())}", flush=True)
    cmd = [sys.executable, f"{CONFIG.split('/')[0]}/scripts/train.py", "--config", CONFIG,
           *(["--seeds", *map(str, SEEDS)] if SEEDS else []), "--auto_resume", "--set", "tracking.wandb.mode=offline", *OVERRIDES]
    subprocess.run(cmd, check=True, cwd=code, env=env)


if __name__ == "__main__":
    main()
