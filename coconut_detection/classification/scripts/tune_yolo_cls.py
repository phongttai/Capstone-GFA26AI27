"""Optuna search for YOLO26-cls on the leaf split (val only), then an optional final retrain through the normal
pipeline. Re-running continues the study (SQLite under outputs/tuning/<study>/).

  python classification/scripts/tune_yolo_cls.py --config classification/configs/tuning/yolo26n_cls_optuna.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402

from classification.pipeline import run_classification  # noqa: E402
from classification.preprocessing.images import prepare  # noqa: E402
from shared.config import load_config  # noqa: E402
from shared.run import create_run_dir, get_logger, latest_unfinished_run, open_run_dir  # noqa: E402
from shared.runner import run_one  # noqa: E402
from shared.ultralytics_tools import best_config, run_study  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--no_final", action="store_true")
    a = ap.parse_args()
    cfg, log = load_config(a.config, a.set), get_logger()
    summary = run_study(cfg, prepare(cfg, log)["image_root"], log)
    if a.no_final or not cfg["tuning"].get("final", {}).get("retrain", True):
        return
    final = best_config(cfg, summary)
    run_dir = latest_unfinished_run(final)
    run_dir, final = open_run_dir(run_dir) if run_dir else (create_run_dir(final), final)
    run_one(run_classification, final, run_dir, get_logger(run_dir))


if __name__ == "__main__":
    main()
