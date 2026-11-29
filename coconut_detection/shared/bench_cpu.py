from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from shared.config import load_config  # noqa: E402
from shared.run import get_logger  # noqa: E402

O = Path("outputs")
DET = {
    "Faster R-CNN (s42)": (
        "detection/configs/models/d1_faster_rcnn_r50fpn.yaml",
        O / "kaggle/d1_frcnn_r50fpn_v4/outputs/runs/20261027-125509_d1_frcnn_r50fpn_v4_s42",
        "checkpoints/best.ckpt",
    ),
    "DeepForest (s42)": (
        "detection/configs/models/d2_deepforest_finetune.yaml",
        O / "runs/20261028-033602_d2_deepforest_finetune_v4_s42",
        "../../kaggle/d2_deepforest_finetune_v4/outputs/runs/20261027-163143_d2_deepforest_finetune_v4_s42/checkpoints/best.ckpt",
    ),
    "YOLO26n V1 (s42)": (
        "detection/configs/models/p_yolo26n.yaml",
        O
        / "sagemaker/coconut-p-yolo26n-clahe-v4-20261028-032057/checkpoints/runs/20261027-202712_p_yolo26n_clahe_v4_s42",
        "ultralytics/weights/best.pt",
    ),
    "YOLO26n V2-A (s42)": (
        "detection/configs/models/p_yolo26n_sahi_m30_final.yaml",
        O
        / "sagemaker/coconut-p-yolo26n-sahi-m30-v4-20261028-095753/model/runs/20261028-043837_p_yolo26n_sahi_m30_v4_optuna_s42",
        "ultralytics/weights/best.pt",
    ),
    "YOLO26n SAHI m20 (s42)": (
        "detection/configs/models/p_yolo26n_sahi.yaml",
        O
        / "sagemaker/coconut-p-yolo26n-sahi-v4-20261028-095751/model/runs/20261028-041946_p_yolo26n_sahi_v4_optuna_s42",
        "ultralytics/weights/best.pt",
    ),
    "YOLO26n V2-B recipe (s42)": (
        "detection/configs/models/p_yolo26n_sahi_m30_recipe.yaml",
        O
        / "kaggle/p_yolo26n_sahi_m30_v5_recipe/s42/outputs/runs/20261102-144653_p_yolo26n_sahi_m30_v5_recipe_s42",
        "ultralytics/weights/best.pt",
    ),
}
CLS = {
    "ConvNeXt-Tiny": (
        "classification/configs/models/convnext_tiny_richter.yaml",
        O
        / "kaggle/cls_convnext_tiny_richter/outputs/runs/20261028-033526_cls_convnext_tiny_richter_s0",
    ),
    "EfficientNetV2-S": (
        "classification/configs/models/efficientnetv2s_richter.yaml",
        next((O / "kaggle/cls_efficientnetv2s_richter/outputs/runs").glob("*_s0")),
    ),
    "YOLO26n-cls": (
        "classification/configs/models/p_yolo26n_cls_optuna.yaml",
        O
        / "sagemaker/coconut-cls-p-yolo26n-20261028-095847/model/runs/20261028-031902_cls_p_yolo26n_optuna_s0",
    ),
}


def cpu_name() -> str:
    try:
        import subprocess

        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        return out or platform.processor()
    except Exception:  # noqa: BLE001
        return platform.processor()


def bench_detection(
    log, n_near: int = 4, n_far: int = 4, warmup: int = 2, repeats: int = 8
) -> list[dict]:
    from detection import registry
    from detection.context import RunContext
    from detection.data.labels import load_split
    from detection.evaluation.speed import benchmark

    rows = []
    for name, (cfgf, run, ck) in DET.items():
        cfg = load_config(cfgf, [f"train.checkpoint={(run / ck).as_posix()}"])
        m = json.loads(
            (
                (run / "metrics_rescored.json")
                if (run / "metrics_rescored.json").exists()
                else run / "metrics.json"
            ).read_text(encoding="utf-8")
        )
        ctx = RunContext(cfg, run, log, device="cpu")
        pred = registry.model(cfg["experiment"]["model"]).load_predictor(ctx)
        root = Path(cfg["data"]["root"])
        imgs = load_split(root, cfg["data"]["test_list"])
        near = [i for i in imgs if i.group == "thai_lan"][
            :: max(1, len([i for i in imgs if i.group == "thai_lan"]) // n_near)
        ][:n_near]
        far = [i for i in imgs if i.group != "thai_lan"][
            :: max(1, len([i for i in imgs if i.group != "thai_lan"]) // n_far)
        ][:n_far]
        tiles = (cfg.get("preprocess") or {}).get("tiles")
        for view, sel in (("near (thai_lan 3840x2160)", near), ("far (youtube_1)", far)):
            r = benchmark(
                pred,
                [(root / i.rel_path, i.group) for i in sel],
                m["postprocess"]["best"],
                tiles,
                warmup,
                repeats,
            )
            lat = r["latency"]
            tot = lat.get("total_tiled") or lat.get("total_untiled")
            rows.append(
                {
                    "task": "detection",
                    "model": name,
                    "input": view,
                    "frames": len(sel),
                    "median_ms_per_frame": round(tot["median_ms"], 1),
                    "fps": round(1000 / tot["median_ms"], 3),
                    "params_M": round(
                        sum(
                            p.numel()
                            for p in getattr(
                                getattr(pred, "model", None), "parameters", lambda: []
                            )()
                        )
                        / 1e6,
                        2,
                    )
                    or None,
                }
            )
            log.info(
                f"{name} {view}: {tot['median_ms']:.0f} ms / frame ({1000 / tot['median_ms']:.2f} FPS) on CPU"
            )
    return rows


def bench_classification(log) -> list[dict]:
    from classification.evaluation.cost import classifier_cost

    rows = []
    for name, (cfgf, run) in CLS.items():
        cfg = load_config(cfgf, [])
        if cfg["experiment"]["model"] == "convnext":
            from classification.models import convnext

            module = convnext.load(run, 2, None, cfg["model"].get("arch", "convnext_tiny"))
        else:
            from classification.models import yolo26_cls

            module = yolo26_cls.torch_module(yolo26_cls.load(run, None))
        c = classifier_cost(module, 224, "cpu", warmup=5, repeats=30)
        rows.append(
            {
                "task": "classification",
                "model": name,
                "input": "224x224",
                "frames": 1,
                "median_ms_per_frame": round(c["latency_ms"]["median"], 2),
                "fps": round(c["fps"], 1),
                "params_M": round(c["params_m"], 2),
                "GFLOPs": round(c["gflops"], 2),
            }
        )
        log.info(
            f"{name}: {c['latency_ms']['median']:.1f} ms / image ({c['fps']:.1f} img/s) on CPU"
        )
    return rows


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/report/cpu_speed", help="output stem (.csv / .json)")
    ap.add_argument("--skip_classification", action="store_true")
    a = ap.parse_args()
    log = get_logger()
    env = {
        "cpu": cpu_name(),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "detection_timing": "batch 1, 4 near + 4 far test frames per model, warm-up 2, 8 timed passes per view "
        "(each frame twice), median; preprocess (CLAHE once per frame) + whole frame + tiles + fusion",
    }
    log.info(f"CPU benchmark on {env}")
    rows = ([] if a.skip_classification else bench_classification(log)) + bench_detection(log)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".json").write_text(
        json.dumps({"env": env, "rows": rows}, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
