"""Image versions a detector is trained on (data.variant + preprocess.tiles), in the user's order:

  raw   - UAV/dataset_v4 exactly as labelled (baselines: their own recipe).
  clahe - proposed models:
            1. CLAHE on every image of the split  -> data/uav_v4/clahe/_all/<group>/<file>
            2. split into train / val / test       -> data/uav_v4/clahe/images/<split>/<group>/<file> (hardlinks
               to step 1; labels hardlinked from the split, unchanged: CLAHE does not move boxes)
  3. tiling (preprocess.tiles, either variant): only the TRAIN images of the listed youtube_1 groups are cut into
     tiles (SAHI slice_image; a box is kept if >= min_area_ratio of it lies in the tile, clipped to the tile).
     chinese / thai_lan are close-range and never tiled; val / test stay whole frames (scored at full resolution,
     tiled at inference by inference/predict.py, so nothing is counted twice).
     -> data/uav_v4/<variant>_tiles<size>o<overlap%>/ (untiled files are hardlinks)
Augmentation for YOLO26 is done during training by Ultralytics, never written to disk.
"""
from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from detection.data.labels import group_of, label_path, read_list, yolo_to_xyxy
from detection.preprocessing.clahe import clahe_file
from detection.preprocessing.common import cached, save, step_dir

SPLIT_LISTS = ("train.txt", "val.txt", "test.txt")


def tiles_name(variant: str, t: dict) -> str:
    return f"{variant}_tiles{t['size']}o{round(t['overlap'] * 100)}"


def data_root(cfg: dict) -> Path:
    v, t = cfg["data"].get("variant", "raw"), (cfg.get("preprocess") or {}).get("tiles")
    if v not in ("raw", "clahe"):
        raise ValueError(f"data.variant must be raw or clahe, got {v!r}")
    if t:
        return step_dir(cfg, tiles_name(v, t))
    return Path(cfg["data"]["root"]) if v == "raw" else step_dir(cfg, "clahe")


def prepare_variant(cfg: dict, log, force: bool = False) -> Path:
    v = cfg["data"].get("variant", "raw")
    base = Path(cfg["data"]["root"]) if v == "raw" else build_clahe(cfg, log, force)
    t = (cfg.get("preprocess") or {}).get("tiles")
    return build_tiles(cfg, base, step_dir(cfg, tiles_name(v, t)), t, log, force) if t else base


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dst)


def build_clahe(cfg: dict, log, force: bool = False) -> Path:
    src, out = Path(cfg["data"]["root"]), step_dir(cfg, "clahe")
    params = (cfg.get("preprocess") or {}).get("clahe") or {}
    sig = {"step": "clahe", "params": params, "source_root": src.as_posix()}
    if cached(out, sig, force):
        return out
    rels = [r for lf in SPLIT_LISTS for r in read_list(src, lf)]          # images/<split>/<group>/<file>

    def staged(rel: str) -> Path:
        _, _, group, name = Path(rel).parts
        return out / "_all" / group / name

    # 1. CLAHE on every image
    todo = [r for r in rels if force or not staged(r).exists()]
    for r in todo:
        staged(r).parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:          # OpenCV releases the GIL
        list(ex.map(lambda r: clahe_file(str(src / r), str(staged(r)), **params), todo))
    log.info(f"[clahe] step 1: {len(todo)} images enhanced ({len(rels) - len(todo)} already done) {params}")

    # 2. split: hardlinks into the same layout as the source split
    for r in rels:
        _link(staged(r), out / r)
        _link(label_path(src, r), label_path(out, r))
    for f in list(src.glob("*.txt")) + [src / "split_report.json"]:
        shutil.copy2(f, out / f.name)
    log.info(f"[clahe] step 2: split {', '.join(f'{lf} {len(read_list(out, lf))}' for lf in SPLIT_LISTS)}")
    save(out, {"signature": sig, "root": out.as_posix(), "images": len(rels)})
    return out


def slice_one(src_img: Path, src_lab: Path, out_img_dir: Path, out_lab_dir: Path, t: dict) -> list[str]:
    """Tiles of one image (SAHI); returns the tile image paths. Labels: YOLO, normalised by the tile size."""
    from sahi.slicing import slice_image
    from sahi.utils.coco import CocoAnnotation
    with Image.open(src_img) as im:
        w, h = im.size
    boxes = yolo_to_xyxy(src_lab.read_text(encoding="utf-8"), w, h)
    anns = [CocoAnnotation(bbox=[x1, y1, x2 - x1, y2 - y1], category_id=0, category_name="coconut")
            for x1, y1, x2, y2 in boxes.tolist()]
    res = slice_image(image=str(src_img), coco_annotation_list=anns, slice_height=t["size"], slice_width=t["size"],
                      overlap_height_ratio=t["overlap"], overlap_width_ratio=t["overlap"],
                      min_area_ratio=t.get("min_area_ratio", 0.5), auto_slice_resolution=False)
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lab_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for sl in res.sliced_image_list:
        x0, y0 = sl.starting_pixel
        tile = Image.fromarray(sl.image)
        tw, th = tile.size
        name = f"{src_img.stem}_x{x0}_y{y0}"
        tile.save(out_img_dir / f"{name}.jpg", quality=95)
        lines = []
        for a in sl.coco_image.annotations:
            bx, by, bw, bh = a.bbox
            lines.append(f"0 {(bx + bw / 2) / tw:.6f} {(by + bh / 2) / th:.6f} {bw / tw:.6f} {bh / th:.6f}")
        (out_lab_dir / f"{name}.txt").write_text("".join(f"{ln}\n" for ln in lines), encoding="utf-8")
        paths.append(out_img_dir / f"{name}.jpg")
    return [p.as_posix() for p in paths]


def build_tiles(cfg: dict, base: Path, out: Path, t: dict, log, force: bool = False) -> Path:
    sig = {"step": "tiles", "base_root": base.as_posix(), "tiles": t}
    if cached(out, sig, force):
        return out
    groups, n_tiled, n_tiles = set(t["groups"]), 0, 0
    lists = {f.name: read_list(base, f.name) for f in base.glob("*.txt")}
    new_rel: dict[str, list[str]] = {}
    for rel in sorted({r for v in lists.values() for r in v}):
        if Path(rel).parts[1] == "train" and group_of(rel) in groups:      # 3. tile youtube_1 train images only
            d = Path(rel).parent
            tiles = slice_one(base / rel, label_path(base, rel), out / d, out / d.as_posix().replace("images/", "labels/", 1), t)
            new_rel[rel] = [Path(p).relative_to(out).as_posix() for p in tiles]
            n_tiled, n_tiles = n_tiled + 1, n_tiles + len(tiles)
        else:
            _link(base / rel, out / rel)
            _link(label_path(base, rel), label_path(out, rel))
            new_rel[rel] = [rel]
    for name, rels in lists.items():
        (out / name).write_text("".join(f"./{x}\n" for r in rels for x in new_rel[r]), encoding="utf-8")
    if (base / "split_report.json").exists():
        shutil.copy2(base / "split_report.json", out / "split_report.json")
    log.info(f"[tiles] {n_tiled} train images of {sorted(groups)} -> {n_tiles} tiles "
             f"({t['size']} px, overlap {t['overlap']}); other images unchanged -> {out}")
    save(out, {"signature": sig, "root": out.as_posix(), "tiled_images": n_tiled, "tiles": n_tiles})
    return out
