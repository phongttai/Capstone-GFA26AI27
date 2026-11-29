import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import torch  # noqa: E402
import yaml  # noqa: E402

from detection import registry  # noqa: E402
from detection.context import RunContext  # noqa: E402
from detection.data.labels import LabelledImage  # noqa: E402
from detection.inference.predict import predict_split, save_predictions  # noqa: E402
from shared.run import get_logger  # noqa: E402

SPLITS = ("val.txt", "test.txt")


def gt_images(gt_json: Path) -> list[LabelledImage]:
    coco = json.loads(gt_json.read_text(encoding="utf-8"))
    return [
        LabelledImage(im["file_name"], im["group"], im["width"], im["height"], np.zeros((0, 4)))
        for im in coco["images"]
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument(
        "--gt", required=True, help="folder with the frozen val.json / test.json (COCO)"
    )
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--note", default="re-predicted 2026-11-10: CLAHE once per frame, tiles cut after"
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        default=list(SPLITS),
        help="list names; <gt>/<stem>.json must exist (e.g. train_sample.txt for an overfit check)",
    )
    ap.add_argument(
        "--weights",
        default=None,
        help="checkpoint inside each run dir, e.g. stage1_frozen/weights/best.pt (default: the model's own)",
    )
    a = ap.parse_args()
    log = get_logger()
    for r in a.runs:
        run = ROOT / r
        dst = ROOT / a.out / run.name
        if all((dst / "predictions" / f"{Path(lf).stem}.json").exists() for lf in a.splits):
            log.info(f"{run.name}: already done, skipped")
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        cfg["data"]["root"] = a.image_root
        if a.weights:
            cfg.setdefault("train", {})["checkpoint"] = str(run / a.weights)
        ctx = RunContext(cfg, run, log)
        p = registry.model(cfg["experiment"]["model"]).load_predictor(ctx)
        tiles = (cfg.get("preprocess") or {}).get("tiles")
        log.info(
            f"{run.name}: device {ctx.device}, clahe {p.clahe}, score_floor {cfg['inference']['score_floor']}"
        )
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("config.yaml", "metrics.json"):
            if (
                run / f
            ).exists():
                shutil.copy2(run / f, dst / f)
        for lf in a.splits:
            imgs = gt_images(ROOT / a.gt / f"{Path(lf).stem}.json")
            pred = {
                **predict_split(
                    p, imgs, Path(a.image_root), cfg["inference"]["score_floor"], tiles, log.info
                ),
                "list_file": lf,
                "source_run": r,
                "note": a.note,
                "weights": a.weights or "model default",
                "device": ctx.device,
                "torch_threads": torch.get_num_threads(),
            }
            save_predictions(pred, dst / "predictions" / f"{Path(lf).stem}.json")
            log.info(f"{run.name} {lf}: {len(imgs)} frames -> {dst / 'predictions'}")
        del p


if __name__ == "__main__":
    main()
