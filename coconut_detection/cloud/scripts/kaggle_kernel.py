import argparse
import json
import re
import time
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

from cloud.kaggle import api as kaggle
from cloud.staging import stage
from shared.config import PROJECT_ROOT, load_config, resolve_path
from shared.run import get_logger

CODE_PARTS = [
    "shared",
    "cloud",
    "detection",
    "classification",
    "requirements.txt",
    "requirements-kaggle.txt",
    "pyproject.toml",
    "README.md",
]
DATASETS = {"uav": "coconut-uav-v4", "leaf": "coconut-leaf-v2-2"}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", text.lower()).strip("-")[:50]


def code_files() -> list[Path]:
    out = []
    for part in CODE_PARTS:
        p = PROJECT_ROOT / part
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out += [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
    return out


def wait_ready(dataset_id: str, log, timeout_s: int = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        status = kaggle.run(["datasets", "status", dataset_id]).strip().lower()
        if "ready" in status:
            return
        log.info(f"{dataset_id}: {status or 'processing'}; waiting")
        time.sleep(15)
    raise TimeoutError(f"{dataset_id} not ready after {timeout_s} s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "status", "pull"])
    ap.add_argument("--user", required=True, help="your Kaggle username")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=None,
        help="seeds run one after the other in the kernel",
    )
    ap.add_argument(
        "--accelerator",
        default=None,
        help="optional Kaggle machine shape; default lets Kaggle choose a GPU",
    )
    ap.add_argument(
        "--uav_dataset", default=DATASETS["uav"], help="UAV data dataset slug (e.g. coconut-uav-v5)"
    )
    ap.add_argument(
        "--leaf_dataset",
        default=DATASETS["leaf"],
        help="leaf data dataset slug (e.g. coconut-leaf-v4)",
    )
    ap.add_argument(
        "--file_pattern",
        default=None,
        help="pull: regex, download only matching output files; e.g. '^(?!.*(epoch_weights/|\.ckpt$))' "
        "skips per-epoch weights and Lightning checkpoints (they stay in the Kaggle output)",
    )
    ap.add_argument(
        "--resume_kernel",
        default=None,
        help="push: owner/slug of an earlier kernel whose output holds an unfinished run (stopped by "
        "train.session_hours); it is attached as input and training continues from its last.ckpt",
    )
    ap.add_argument(
        "--slug_suffix", default="", help="kernel slug suffix, e.g. -s42 or -cont (one kernel per seed / session)"
    )
    a = ap.parse_args()
    DATASETS["uav"], DATASETS["leaf"] = a.uav_dataset, a.leaf_dataset
    log = get_logger()
    cfg = load_config(a.config, a.set)
    kernel_id = f"{a.user}/{slug('coconut-' + cfg['experiment']['name'])[: 50 - len(a.slug_suffix)]}{a.slug_suffix}"
    if a.action == "status":
        print(kaggle.kernel_status(kernel_id))
        return
    if a.action == "pull":
        dest = resolve_path(cfg["paths"]["output_root"]) / "kaggle" / cfg["experiment"]["name"]
        kaggle.pull_kernel_output(kernel_id, dest, log, a.file_pattern)
        log.info(f"kernel output in {dest}")
        return

    if not kaggle.has_credentials():
        raise SystemExit(
            "no Kaggle credentials: run `kaggle auth login` or save a token (README, Kaggle section)"
        )
    staging = resolve_path(cfg["paths"]["output_root"]) / "_staging"
    code_id = f"{a.user}/coconut-code"
    code_dir = stage(code_files(), PROJECT_ROOT, staging / "kaggle_code")
    kaggle.push_dataset(
        code_dir, code_id, "coconut-code", f"code for {cfg['experiment']['name']}", log
    )
    wait_ready(code_id, log)

    kdir = staging / "kaggle_kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    template = (PROJECT_ROOT / "cloud/kaggle/entry_kernel.py").read_text(encoding="utf-8")
    need = "leaf" if cfg["experiment"]["task"] == "classification" else "uav"
    slugs = {"code": "coconut-code", need: DATASETS[need]}
    script = (
        template.replace('"__CONFIG__"', json.dumps(a.config))
        .replace("__OVERRIDES__", json.dumps(a.set), 1)
        .replace("__SEEDS__", repr(a.seeds), 1)
        .replace("__DATASETS__", json.dumps(slugs), 1)
        .replace("__RESUME_FROM__", repr(a.resume_kernel.split("/")[1] if a.resume_kernel else None), 1)
    )
    (kdir / "run_on_kaggle.py").write_text(script, encoding="utf-8")
    sources = [code_id, f"{a.user}/{DATASETS[need]}"]
    kaggle.write_kernel_metadata(
        kdir,
        kernel_id,
        f"coconut {kernel_id.split('/')[1].removeprefix('coconut-')}",
        "run_on_kaggle.py",
        sources,
        kernel_sources=[a.resume_kernel] if a.resume_kernel else None,
    )
    print(kaggle.push_kernel(kdir, a.accelerator, log))
    log.info(
        f"pushed kernel {kernel_id}; check with: python cloud/scripts/kaggle_kernel.py status --user {a.user} --config {a.config}"
    )


if __name__ == "__main__":
    main()
