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
    s = d["image_size"]
    aug = [
        (n, getattr(transforms, n)(**(kw or {})))
        for item in (augment or [])
        for n, kw in item.items()
    ]
    pre = [
        t for n, t in aug if n != "RandomErasing"
    ]
    post = [t for n, t in aug if n == "RandomErasing"]
    return transforms.Compose(
        [
            transforms.Resize((s, s)),
            *pre,
            transforms.ToTensor(),
            transforms.Normalize(*IMAGENET),
            *post,
        ]
    )


def _resize(src: Path, dst: Path, long_side: int) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
        im.save(dst.with_suffix(".jpg"), quality=95)


def _square(src: Path, dst: Path, size: int) -> None:
    with Image.open(src) as im:
        ImageOps.exif_transpose(im).convert("RGB").resize(
            (size, size), Image.Resampling.BILINEAR
        ).save(dst.with_suffix(".jpg"), quality=95)


def cv_view(root: Path, fold: int, dest: Path, log) -> Path:
    import csv, os, shutil

    rows = list(csv.DictReader(open(root / "folds.csv", encoding="utf-8")))
    if dest.exists():
        shutil.rmtree(dest)
    for r in rows:
        s = "val" if int(r["fold"]) == fold else "train"
        (dest / s / r["label"]).mkdir(parents=True, exist_ok=True)
        src, dst = (
            root / r["orig_split"] / r["label"] / r["file"],
            dest / s / r["label"] / r["file"],
        )
        try:
            os.symlink(src.resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)
    if (root / "test").is_dir():
        for c in sorted(x for x in (root / "test").iterdir() if x.is_dir()):
            (dest / "test" / c.name).mkdir(parents=True, exist_ok=True)
            for f in c.iterdir():
                try:
                    os.symlink(f.resolve(), dest / "test" / c.name / f.name)
                except OSError:
                    shutil.copy2(f, dest / "test" / c.name / f.name)
    splits = ("train", "val", "test") if (dest / "test").is_dir() else ("train", "val")
    log.info(f"[cv] fold {fold}: {check_folder(dest, splits)} in {dest}")
    return dest


def prepare(cfg: dict, log, force: bool = False) -> dict:
    root, d = Path(cfg["data"]["root"]), cfg["data"]
    SPLITS = ("train", "val", "test")
    if d.get("cv_fold") is not None:
        d = {**d, "name": f"{d['name']}_cv{d['cv_fold']}"}
        root = cv_view(
            root,
            int(d["cv_fold"]),
            resolve_path(cfg["paths"]["converted_root"]) / d["name"] / "view",
            log,
        )
        SPLITS = ("train", "val", "test") if (root / "test").is_dir() else ("train", "val")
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
        man.write_text(
            json.dumps(
                {"source": root.as_posix(), "resize_long_side": n, "counts": counts}, indent=2
            ),
            encoding="utf-8",
        )
    sq = (cfg.get("preprocess") or {}).get("square_size")
    if sq:
        src, image_root = (
            image_root,
            Path(f"{image_root}_sq{sq}")
            if n
            else resolve_path(cfg["paths"]["converted_root"]) / d["name"] / f"sq{sq}",
        )
        if force or not image_root.exists() or check_folder(image_root, SPLITS) != counts:
            todo = []
            for s in SPLITS:
                for p, c in list_images(src, s):
                    (image_root / s / c).mkdir(parents=True, exist_ok=True)
                    todo.append((p, image_root / s / c / p.name))
            with ThreadPoolExecutor() as ex:
                list(ex.map(lambda a: _square(*a, sq), todo))
            log.info(f"[square] {len(todo)} images -> {sq} x {sq} in {image_root}")
    return {"image_root": image_root.as_posix(), "classes": classes, "counts": counts}
