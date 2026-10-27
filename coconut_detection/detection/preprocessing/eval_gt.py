"""Scoring ground truth shared by every model: COCO boxes (category 1) from the raw split at full resolution.
Predictions are always in raw-image pixels (CLAHE does not move pixels), so every model is scored on the same file."""
from pathlib import Path

from detection.preprocessing.formats import run_step, write_coco


def prepare(cfg: dict, log, force: bool = False) -> dict:
    root = Path(cfg["data"]["root"])
    return run_step(cfg, "_eval", root, lambda lf, ims, out: write_coco(
        ims, 1, {"dataset_root": root.as_posix(), "list_file": lf}, out / f"{Path(lf).stem}.json"), log, force)
