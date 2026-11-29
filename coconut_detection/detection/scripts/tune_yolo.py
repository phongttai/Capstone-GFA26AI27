import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

from detection.data.labels import load_split  # noqa: E402
from detection.evaluation.metrics import coco_map, counting  # noqa: E402
from detection.evaluation.postprocess import optimise  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import predict_split  # noqa: E402
from detection.inference.predictor import with_variant  # noqa: E402
from detection.models.yolo26 import YoloPredictor, load_yolo  # noqa: E402
from detection.pipeline import groups, run_detection  # noqa: E402
from detection.preprocessing import eval_gt, yolo26  # noqa: E402
from shared.config import load_config, resolve_path  # noqa: E402
from shared.run import create_run_dir, get_logger, latest_unfinished_run, open_run_dir  # noqa: E402
from shared.runner import run_one  # noqa: E402
from shared.ultralytics_tools import best_config, run_study, stage_dir  # noqa: E402


def hooks(cfg: dict, man: dict, log):
    tc, d = cfg["tuning"], cfg["data"]
    root_tiles, out = Path(man["image_root"]), Path(man["out_dir"])
    rep = (cfg.get("preprocess") or {}).get("repeat") or {}

    def data_fn(params: dict) -> str:
        r = {**rep, "times": params.get("preprocess.repeat.times", rep.get("times", 1))}
        return yolo26.write_dataset(
            root_tiles, d, out, r, tc.get("train_subsample", 1), log
        ).as_posix()

    if tc["metric"] != "val_mae":
        return data_fn, None
    root, val = Path(d["root"]), d["val_list"]
    coco = json.loads(
        Path(eval_gt.prepare(cfg, log)["outputs"][val]["coco"]).read_text(encoding="utf-8")
    )
    images, tiles = load_split(root, val), (cfg.get("preprocess") or {}).get("tiles")
    floor = tc.get("score_floor", cfg["inference"]["score_floor"])
    pp_cfg = {**cfg["postprocess"], **(tc.get("postprocess") or {})}

    def evaluate_fn(best_pt: Path, args: dict) -> tuple[float, dict]:
        p = with_variant(
            YoloPredictor(
                load_yolo(str(best_pt)),
                int(args["imgsz"]),
                floor,
                cfg["model"].get("max_det", 300),
                0,
            ),
            cfg,
        )
        raw = {**predict_split(p, images, root, floor, tiles), "list_file": val}
        b = optimise(coco, raw, pp_cfg)["best"]
        fused = fuse_predictions(
            raw, b["method"], b["iou"], b.get("edge_margin", 0.0), b.get("frame_rule", False)
        )
        c = counting(coco, fused, b["score_thr"])
        extra = {
            "val_mae": round(b["mae"], 4),
            "val_rmse": round(b["rmse"], 4),
            "val_f1": round(b["f1"], 4),
            "val_bias": round(c.get("bias", 0.0), 4),
            "val_map50": round(coco_map(coco, fused)["map50"], 4),
            "fusion": b["method"],
            "fusion_iou": b["iou"],
            "score_thr": b["score_thr"],
        }
        for g, files in groups(coco, d.get("groups")).items():
            if files:
                cg = counting(coco, fused, b["score_thr"], files)
                extra[f"val_mae_{g}"], extra[f"val_bias_{g}"] = (
                    round(cg["mae"], 4),
                    round(cg["bias"], 4),
                )
        return float(b["mae"]), extra

    return data_fn, evaluate_fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--no_final", action="store_true")
    a = ap.parse_args()
    cfg, log = load_config(a.config, a.set), get_logger()
    man = yolo26.prepare(cfg, log)
    data_fn, evaluate_fn = hooks(cfg, man, log)
    summary = run_study(cfg, man["dataset_yaml"], log, data_fn, evaluate_fn)
    if a.no_final or not cfg["tuning"].get("final", {}).get("retrain", True):
        return
    final = best_config(cfg, summary)
    run_dir = latest_unfinished_run(final)
    run_dir, final = open_run_dir(run_dir) if run_dir else (create_run_dir(final), final)
    study_dir = resolve_path(cfg["paths"]["output_root"]) / "tuning" / cfg["tuning"]["study_name"]
    for i, st in enumerate(
        (final["train"].get("stages") or [{}])[:-1]
    ):
        src, dst = (
            study_dir / stage_dir(i, st),
            run_dir / stage_dir(i, st),
        )
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)
            log.info(f"final retrain reuses {src}")
    run_one(run_detection, final, run_dir, get_logger(run_dir))


if __name__ == "__main__":
    main()
