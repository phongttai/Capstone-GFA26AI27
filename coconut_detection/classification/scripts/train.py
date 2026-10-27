"""Leaf classification experiments end to end (preprocessing -> train -> val/test -> metrics.json -> W&B).

  python classification/scripts/train.py --config classification/configs/models/convnext_tiny_richter.yaml --seeds 0 1 2 3 4
      # runs 2-5 use epochs = run 1 convergence epoch + 50 (Richter & Kim protocol)
  python classification/scripts/train.py --config classification/configs/models/p_yolo26n_cls.yaml --seeds 0 1 2 3 4
  python classification/scripts/train.py --resume outputs/runs/<run folder>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402

from classification.pipeline import run_classification  # noqa: E402
from classification.training.convnext import followup_phases  # noqa: E402
from shared.runner import main  # noqa: E402


def richter_followup(cfg: dict, first_metrics: dict | None) -> dict:
    phases = ((first_metrics or {}).get("train") or {}).get("phases")
    if cfg.get("train", {}).get("followup") and phases:
        cfg["train"]["phases"] = followup_phases(cfg["train"], phases)
    return cfg


if __name__ == "__main__":
    main(run_classification, richter_followup)
