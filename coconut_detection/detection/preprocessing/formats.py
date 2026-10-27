"""File formats the detectors read (COCO json, DeepForest csv) and the runner shared by the per-model steps
(faster_rcnn.py, deepforest.py, yolo26.py, eval_gt.py). A step reads the image version of its config
(variants.py), writes only under data/uav_v4/<step>/ and is skipped when its manifest matches."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from detection.data.labels import LabelledImage, load_split
from detection.preprocessing.common import cached, save, split_lists, step_dir


def coco_dict(images: list[LabelledImage], category_id: int, info: dict) -> dict:
    coco = {"info": info, "images": [], "annotations": [], "categories": [{"id": category_id, "name": "coconut"}]}
    for img_id, im in enumerate(images, start=1):
        coco["images"].append({"id": img_id, "file_name": im.rel_path, "width": im.width, "height": im.height,
                               "group": im.group})
        for x1, y1, x2, y2 in im.boxes.tolist():
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": img_id,
                                        "category_id": category_id, "bbox": [x1, y1, x2 - x1, y2 - y1],
                                        "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    return coco


def write_coco(images: list[LabelledImage], category_id: int, info: dict, out: Path) -> dict:
    out.write_text(json.dumps(coco_dict(images, category_id, info)), encoding="utf-8")
    return {"coco": out.as_posix()}


def write_box_csv(images: list[LabelledImage], out: Path, label: str = "Tree") -> dict:
    """Images without boxes are left out (DeepForest's training csv needs >= 1 row per image)."""
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "xmin", "ymin", "xmax", "ymax", "label"])
        for im in images:
            w.writerows([im.rel_path, *map(round, b), label] for b in im.boxes.tolist())
    return {"csv": out.as_posix(), "images_without_boxes": sum(len(im.boxes) == 0 for im in images)}


def run_step(cfg: dict, name: str, root: Path, build, log, force: bool = False) -> dict:
    """build(list_file, images, out_dir) -> dict of written files, called once per split list."""
    out = step_dir(cfg, name)
    sig = {"step": name, "version": 4, "root": root.as_posix(), "lists": split_lists(cfg["data"])}
    man = cached(out, sig, force)
    if man:
        return man
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for lf in split_lists(cfg["data"]):
        images = load_split(root, lf)
        outputs[lf] = build(lf, images, out)
        log.info(f"[{name}] {lf}: {len(images)} images, {sum(len(i.boxes) for i in images)} boxes")
    return save(out, {"signature": sig, "image_root": root.as_posix(), "out_dir": out.as_posix(), "outputs": outputs})
