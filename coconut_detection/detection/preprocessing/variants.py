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


def tiles_name(variant: str, t: dict | list) -> str:
    if isinstance(t, dict):
        return f"{variant}_tiles{t['size']}o{round(t['overlap'] * 100)}"
    return f"{variant}_tiles" + "-".join(
        f"{x['size']}c{x.get('cut', x['size'])}o{round(x['overlap'] * 100)}m{round(x.get('min_area_ratio', 0.5) * 100)}"
        + ("w" if x.get("keep_whole") else "")
        for x in t
    )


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
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(Path(src).resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)


def build_clahe(cfg: dict, log, force: bool = False) -> Path:
    src, out = Path(cfg["data"]["root"]), step_dir(cfg, "clahe")
    params = (cfg.get("preprocess") or {}).get("clahe") or {}
    sig = {"step": "clahe", "params": params, "source_root": src.as_posix()}
    if cached(out, sig, force):
        return out
    rels = [r for lf in SPLIT_LISTS for r in read_list(src, lf)]

    def staged(rel: str) -> Path:
        _, _, group, name = Path(rel).parts
        return out / "_all" / group / name

    todo = [r for r in rels if force or not staged(r).exists()]
    for r in todo:
        staged(r).parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        list(ex.map(lambda r: clahe_file(str(src / r), str(staged(r)), **params), todo))
    log.info(
        f"[clahe] step 1: {len(todo)} images enhanced ({len(rels) - len(todo)} already done) {params}"
    )

    for r in rels:
        _link(staged(r), out / r)
        _link(label_path(src, r), label_path(out, r))
    for f in list(src.glob("*.txt")) + [src / "split_report.json"]:
        shutil.copy2(f, out / f.name)
    log.info(
        f"[clahe] step 2: split {', '.join(f'{lf} {len(read_list(out, lf))}' for lf in SPLIT_LISTS)}"
    )
    save(out, {"signature": sig, "root": out.as_posix(), "images": len(rels)})
    return out


def slice_one(
    src_img: Path, src_lab: Path, out_img_dir: Path, out_lab_dir: Path, t: dict
) -> list[str]:
    from sahi.slicing import slice_image
    from sahi.utils.coco import CocoAnnotation

    with Image.open(src_img) as im:
        w, h = im.size
    boxes = yolo_to_xyxy(src_lab.read_text(encoding="utf-8"), w, h)
    anns = [
        CocoAnnotation(bbox=[x1, y1, x2 - x1, y2 - y1], category_id=0, category_name="coconut")
        for x1, y1, x2, y2 in boxes.tolist()
    ]
    cut = t.get("cut", t["size"])
    res = slice_image(
        image=str(src_img),
        coco_annotation_list=anns,
        slice_height=cut,
        slice_width=cut,
        overlap_height_ratio=t["overlap"],
        overlap_width_ratio=t["overlap"],
        min_area_ratio=t.get("min_area_ratio", 0.5),
        auto_slice_resolution=False,
    )
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lab_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for sl in res.sliced_image_list:
        x0, y0 = sl.starting_pixel
        tile = Image.fromarray(sl.image)
        tw, th = tile.size
        if cut != t["size"]:
            tile = tile.resize(
                (round(tw * t["size"] / cut), round(th * t["size"] / cut)), Image.LANCZOS
            )
        name = f"{src_img.stem}_x{x0}_y{y0}"
        tile.save(out_img_dir / f"{name}.jpg", quality=95)
        lines = []
        for a in sl.coco_image.annotations:
            bx, by, bw, bh = a.bbox
            lines.append(
                f"0 {(bx + bw / 2) / tw:.6f} {(by + bh / 2) / th:.6f} {bw / tw:.6f} {bh / th:.6f}"
            )
        (out_lab_dir / f"{name}.txt").write_text(
            "".join(f"{ln}\n" for ln in lines), encoding="utf-8"
        )
        paths.append(out_img_dir / f"{name}.jpg")
    return [p.as_posix() for p in paths]


def resize_one(src: Path, dst: Path, max_side: int) -> None:
    with Image.open(src) as im:
        im, r = im.convert("RGB"), max_side / max(im.size)
        if r < 1:
            im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst)


def build_tiles(cfg: dict, base: Path, out: Path, t: dict | list, log, force: bool = False) -> Path:
    rs, tile_val = (
        (cfg.get("preprocess") or {}).get("resize"),
        bool((cfg.get("preprocess") or {}).get("tile_val")),
    )
    # baselines (FRCNN / DeepForest): repeat = extra hardlinked copies with new names (a DeepForest csv would merge
    # duplicate rows of one file); YOLO repeats through its list file instead (preprocessing/yolo26.py, key repeat)
    rep = (cfg.get("preprocess") or {}).get("repeat_copies")
    sig = {
        "step": "tiles",
        "base_root": base.as_posix(),
        "tiles": t,
        "resize": rs,
        "tile_val": tile_val,
        **({"repeat_copies": rep} if rep else {}),
    }
    if cached(out, sig, force):
        return out
    spec_of = {g: sp for sp in ([t] if isinstance(t, dict) else t) for g in sp["groups"]}
    resize_groups = set((rs or {}).get("groups", []))
    lists = {f.name: read_list(base, f.name) for f in base.glob("*.txt")}

    rep_groups, rep_times = set((rep or {}).get("groups", [])), int((rep or {}).get("times", 1))

    def one(rel: str) -> list[str]:
        entries = one_entries(rel)
        if Path(rel).parts[1] != "train" or group_of(rel) not in rep_groups or rep_times < 2:
            return entries
        out_e = list(entries)
        for r in range(1, rep_times):
            for e in entries:
                new = Path(e).with_name(f"{Path(e).stem}_rep{r}{Path(e).suffix}").as_posix()
                _link(out / e, out / new)
                _link(label_path(out, e), label_path(out, new))
                out_e.append(new)
        return out_e

    def one_entries(rel: str) -> list[str]:
        g, d, train = group_of(rel), Path(rel).parent, Path(rel).parts[1] == "train"
        tiles = []
        if train and g in spec_of:
            sp = spec_of[g]
            tiles = slice_one(
                base / rel,
                label_path(base, rel),
                out / d,
                out / d.as_posix().replace("images/", "labels/", 1),
                sp,
            )
            tiles = [Path(p).relative_to(out).as_posix() for p in tiles]
            if not sp.get("keep_whole"):
                return tiles
        if train and g in resize_groups:
            resize_one(base / rel, out / rel, rs["max_side"])
        else:
            _link(base / rel, out / rel)
        _link(label_path(base, rel), label_path(out, rel))
        return [rel] + tiles

    rels = sorted({r for v in lists.values() for r in v})
    with ThreadPoolExecutor(
        max_workers=os.cpu_count() or 4
    ) as ex:
        new_rel = dict(zip(rels, ex.map(one, rels)))
    for name, rl in lists.items():
        (out / name).write_text(
            "".join(f"./{x}\n" for r in rl for x in new_rel[r]), encoding="utf-8"
        )
    if (
        tile_val
    ):
        vl = cfg["data"]["val_list"]

        def val_one(rel: str) -> list[str]:
            g, d = group_of(rel), Path(rel).parent
            if g not in spec_of:
                return [rel]
            tiles = slice_one(
                base / rel,
                label_path(base, rel),
                out / d,
                out / d.as_posix().replace("images/", "labels/", 1),
                spec_of[g],
            )
            return [Path(p).relative_to(out).as_posix() for p in tiles]

        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
            vt = [x for xs in ex.map(val_one, lists[vl]) for x in xs]
        (out / f"{Path(vl).stem}_tiles.txt").write_text(
            "".join(f"./{x}\n" for x in vt), encoding="utf-8"
        )
        log.info(
            f"[tiles] {vl}: {len(lists[vl])} frames -> {len(vt)} entries in {Path(vl).stem}_tiles.txt"
        )
    if (base / "split_report.json").exists():
        shutil.copy2(base / "split_report.json", out / "split_report.json")
    stats: dict[str, list[int]] = {}
    for rel, res in new_rel.items():
        if Path(rel).parts[1] == "train":
            n = stats.setdefault(group_of(rel), [0, 0])
            n[0], n[1] = n[0] + 1, n[1] + len(res)
    log.info(f"[tiles] train frames -> entries per group {stats}; tiles {t}; resize {rs} -> {out}")
    save(out, {"signature": sig, "root": out.as_posix(), "train_entries": stats})
    return out
