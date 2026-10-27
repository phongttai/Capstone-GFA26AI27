"""Kaggle: upload data or run results as private Kaggle Datasets (cloud/kaggle/api.py).

  python cloud/scripts/kaggle_push.py data --user <kaggle-username> --what uav --dry_run
  python cloud/scripts/kaggle_push.py data --user <kaggle-username> --what leaf
  python cloud/scripts/kaggle_push.py runs --user <kaggle-username> [--include_checkpoints]
Credentials: `kaggle auth login`, or a token in ~/.kaggle/access_token / KAGGLE_API_TOKEN (never in this repo).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402

from cloud.kaggle import api as kaggle  # noqa: E402
from cloud.staging import DATASETS, dataset_files, select_files, stage  # noqa: E402
from shared.config import load_config, resolve_path  # noqa: E402
from shared.run import get_logger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["data", "runs"])
    ap.add_argument("--user", required=True)
    ap.add_argument("--what", choices=list(DATASETS))
    ap.add_argument("--include_checkpoints", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    log, paths = get_logger(), load_config("shared/configs/paths.yaml")["paths"]
    out_root = resolve_path(paths["output_root"])
    if a.kind == "data":
        if not a.what:
            ap.error("--what is required for data")
        name, key = DATASETS[a.what]
        base = Path(paths[key]); files = dataset_files(base, a.what)
    else:
        name, base = "coconut-runs", out_root / "runs"
        files = select_files(base, a.include_checkpoints)
    log.info(f"{len(files)} files, {sum(f.stat().st_size for f in files) / 2 ** 30:.2f} GB from {base}")
    if a.dry_run:
        print("\n".join(str(f.relative_to(base)) for f in files[:20])); return
    staging = stage(files, base, out_root / "_staging" / f"kaggle_{name}")
    print(kaggle.push_dataset(staging, f"{a.user}/{name}", name, f"upload {a.kind}", log))


if __name__ == "__main__":
    main()
