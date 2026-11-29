import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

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
