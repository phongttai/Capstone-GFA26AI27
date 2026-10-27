"""YOLO26 (Ultralytics): the CLAHE version is already in YOLO layout, so this step only writes dataset.yaml pointing
at its list files. Letterbox resize (imgsz), /255 and all augmentation happen inside Ultralytics during training."""
import yaml

from detection.preprocessing.common import step_dir
from detection.preprocessing.variants import prepare_variant


def prepare(cfg: dict, log, force: bool = False) -> dict:
    root, d = prepare_variant(cfg, log, force), cfg["data"]
    out = step_dir(cfg, f"yolo26_{root.name}")
    out.mkdir(parents=True, exist_ok=True)
    yml = {"path": root.as_posix(), "train": d["train_list"], "val": d["val_list"], "test": d.get("test_list"),
           "names": {0: "coconut"}}
    (out / "dataset.yaml").write_text(yaml.safe_dump(yml, sort_keys=False), encoding="utf-8")
    log.info(f"[yolo26] {out / 'dataset.yaml'} -> {root}")
    return {"image_root": root.as_posix(), "dataset_yaml": (out / "dataset.yaml").as_posix()}
