from __future__ import annotations

from pathlib import Path

import yaml

from detection.data.labels import group_of, read_list
from detection.preprocessing.common import step_dir
from detection.preprocessing.variants import prepare_variant


def write_dataset(
    root: Path, d: dict, out: Path, repeat: dict | None = None, subsample: int = 1, log=None
) -> Path:
    train_list = d["train_list"]
    if (repeat and repeat.get("times", 1) > 1) or subsample > 1:
        rels = read_list(root, d["train_list"])[::subsample]
        groups, times = set((repeat or {}).get("groups", [])), int((repeat or {}).get("times", 1))
        lines = [
            (root / r).as_posix()
            for r in rels
            for _ in range(times if group_of(r) in groups else 1)
        ]
        name = f"train_rep{times}_sub{subsample}.txt"
        (out / name).write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")
        train_list = (out / name).as_posix()
        if log:
            n = {}
            for r in rels:
                n[group_of(r)] = n.get(group_of(r), 0) + (times if group_of(r) in groups else 1)
            log.info(f"[yolo26] train list {name}: {len(lines)} entries {n}")
    fit_val = (
        d.get("fit_val_list")
        if d.get("fit_val_list") and (root / d["fit_val_list"]).exists()
        else d["val_list"]
    )
    yml = {
        "path": root.as_posix(),
        "train": train_list,
        "val": fit_val,
        "test": d.get("test_list"),
        "names": {0: "coconut"},
    }
    path = out / (
        f"dataset_{Path(train_list).stem}.yaml" if train_list != d["train_list"] else "dataset.yaml"
    )
    path.write_text(yaml.safe_dump(yml, sort_keys=False), encoding="utf-8")
    return path


def prepare(cfg: dict, log, force: bool = False) -> dict:
    root, d = prepare_variant(cfg, log, force), cfg["data"]
    out = step_dir(cfg, f"yolo26_{root.name}")
    out.mkdir(parents=True, exist_ok=True)
    yml = write_dataset(root, d, out, (cfg.get("preprocess") or {}).get("repeat"), log=log)
    log.info(f"[yolo26] {yml} -> {root}")
    return {
        "image_root": root.as_posix(),
        "dataset_yaml": yml.as_posix(),
        "out_dir": out.as_posix(),
    }
