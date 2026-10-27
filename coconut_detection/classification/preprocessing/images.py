"""Leaf classification preprocessing.

  1. layout check + class map (data/image_folder.check_folder);
  2. offline resize of the long side to `preprocess.resize_long_side` (leaf photos are up to 108 MP; decoding them
     every epoch is too slow) -> data/leaf_v2_1/resized_<n>/ in the same <split>/<class>/ layout (PIL, aspect kept).
     Done once: an existing folder with the same image counts is reused;
  3. model input: resize to 224 x 224 (Richter & Kim 2025) + normalisation -> input_transform() for torchvision
     (Ultralytics does both itself for YOLO26-cls).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps
from torchvision import transforms

from classification.data.image_folder import check_folder, list_images
from shared.config import resolve_path

SPLITS = ("train", "val", "test")
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def input_transform(d: dict, augment: list[dict] | None = None) -> transforms.Compose:
    """Resize to data.image_size, [train-only torchvision augmentation], tensor, ImageNet normalisation."""
    s = d["image_size"]
    aug = [getattr(transforms, n)(**(kw or {})) for item in (augment or []) for n, kw in item.items()]
    return transforms.Compose([transforms.Resize((s, s)), *aug, transforms.ToTensor(), transforms.Normalize(*IMAGENET)])


def _resize(src: Path, dst: Path, long_side: int) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
        im.save(dst.with_suffix(".jpg"), quality=95)


def prepare(cfg: dict, log, force: bool = False) -> dict:
    root, d = Path(cfg["data"]["root"]), cfg["data"]
    counts = check_folder(root, SPLITS)
    classes = sorted(next(iter(counts.values())))
    n = (cfg.get("preprocess") or {}).get("resize_long_side")
    image_root = root
    if n:
        image_root = resolve_path(cfg["paths"]["converted_root"]) / d["name"] / f"resized_{n}"
        man = image_root / "manifest.json"
        reuse = image_root.exists() and not force and check_folder(image_root, SPLITS) == counts
        if not reuse:
            todo = []
            for s in SPLITS:
                for p, c in list_images(root, s):
                    (image_root / s / c).mkdir(parents=True, exist_ok=True)
                    todo.append((p, image_root / s / c / p.name))
            with ThreadPoolExecutor() as ex:
                list(ex.map(lambda a: _resize(*a, n), todo))
            log.info(f"[resize] {len(todo)} images -> long side {n} px in {image_root}")
        else:
            log.info(f"[resize] reusing {image_root} (same image counts as {root})")
        man.write_text(json.dumps({"source": root.as_posix(), "resize_long_side": n, "counts": counts}, indent=2), encoding="utf-8")
    return {"image_root": image_root.as_posix(), "classes": classes, "counts": counts}
