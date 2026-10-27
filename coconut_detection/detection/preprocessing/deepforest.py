"""D2 DeepForest: csv (image_path, xmin, ymin, xmax, ymax, label='Tree'), paths relative to the raw split.
Patching into tiles is DeepForest's own (deepforest.preprocess.split_raster / predict_tile, config model.patch_*),
not this step."""
from pathlib import Path

from detection.preprocessing.formats import run_step, write_box_csv
from detection.preprocessing.variants import prepare_variant


def prepare(cfg: dict, log, force: bool = False) -> dict:
    root = prepare_variant(cfg, log, force)
    name = f"deepforest_{root.name}"
    return run_step(cfg, name, root, lambda lf, ims, out: write_box_csv(ims, out / f"{Path(lf).stem}.csv"), log, force)
