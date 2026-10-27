"""Optuna search for YOLO26 detection (shared/ultralytics_tools.py), then an optional final retrain with the best
parameters through the normal pipeline (same evaluator as every model). Re-running continues the study.

  python detection/scripts/tune_yolo.py --config detection/configs/tuning/yolo26n_optuna.yaml
  python detection/scripts/tune_yolo.py --config detection/configs/tuning/yolo26n_optuna.yaml --set tuning.n_trials=20
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402

from detection.pipeline import run_detection  # noqa: E402
from detection.preprocessing import yolo26  # noqa: E402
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
    summary = run_study(cfg, yolo26.prepare(cfg, log)["dataset_yaml"], log)
    if a.no_final or not cfg["tuning"].get("final", {}).get("retrain", True):
        return
    final = best_config(cfg, summary)
    run_dir = latest_unfinished_run(final)
    run_dir, final = open_run_dir(run_dir) if run_dir else (create_run_dir(final), final)
    run_one(run_detection, final, run_dir, get_logger(run_dir))


if __name__ == "__main__":
    main()
