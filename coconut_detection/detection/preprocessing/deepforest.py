from pathlib import Path

from detection.preprocessing.formats import run_step, write_box_csv
from detection.preprocessing.variants import prepare_variant


def prepare(cfg: dict, log, force: bool = False) -> dict:
    root = prepare_variant(cfg, log, force)
    name = f"deepforest_{root.name}"
    return run_step(
        cfg,
        name,
        root,
        lambda lf, ims, out: write_box_csv(ims, out / f"{Path(lf).stem}.csv"),
        log,
        force,
    )
