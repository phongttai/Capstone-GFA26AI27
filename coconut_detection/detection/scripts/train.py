"""Detection experiments end to end: preprocessing -> train -> evaluate on val/test -> metrics.json -> W&B ->
optional push to Kaggle / S3.

  python detection/scripts/train.py --config detection/configs/models/d1_faster_rcnn_r50fpn.yaml --seeds 0 1 2
  python detection/scripts/train.py --config detection/configs/models/p_yolo26n.yaml --set train.epochs=50
  python detection/scripts/train.py --resume outputs/runs/<run folder>
  python detection/scripts/train.py --config <yaml> --auto_resume
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402

from detection.pipeline import run_detection  # noqa: E402
from shared.runner import main  # noqa: E402

if __name__ == "__main__":
    main(run_detection)
