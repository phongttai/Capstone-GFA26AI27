from pathlib import Path

from detection.preprocessing.formats import run_step, write_coco
from detection.preprocessing.variants import prepare_variant


def prepare(cfg: dict, log, force: bool = False) -> dict:
    root = prepare_variant(cfg, log, force)
    name = f"faster_rcnn_{root.name}"
    return run_step(
        cfg,
        name,
        root,
        lambda lf, ims, out: write_coco(
            ims,
            1,
            {"dataset_root": root.as_posix(), "list_file": lf},
            out / f"{Path(lf).stem}.json",
        ),
        log,
        force,
    )
