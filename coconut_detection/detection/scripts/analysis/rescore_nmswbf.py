import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from shared.entry import enter_project  # noqa: E402

enter_project()
from detection.evaluation.aggregate import aggregate, save_table  # noqa: E402
from detection.evaluation.postprocess import optimise  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402
from detection.pipeline import score_split  # noqa: E402
from shared.run import write_json  # noqa: E402

O, GT = ROOT / "outputs", ROOT / "data/uav_v4/_eval_gt_20261028_original"
RUNS = """kaggle/d1_frcnn_r50fpn_v4/outputs/runs/20261027-125509_d1_frcnn_r50fpn_v4_s42
sagemaker/coconut-d1-frcnn-r50fpn-v4-20261028-141546/model/runs/20261028-064343_d1_frcnn_r50fpn_v4_s43
sagemaker/coconut-d1-frcnn-r50fpn-v4-20261028-142819/model/runs/20261028-073156_d1_frcnn_r50fpn_v4_s44
runs/20261028-033602_d2_deepforest_finetune_v4_s42
sagemaker/coconut-d2-deepforest-finetune-v4-20261028-134044/model/runs/20261028-064423_d2_deepforest_finetune_v4_s43
kaggle/d2_deepforest_finetune_v4/outputs/runs/20261029-032322_d2_deepforest_finetune_v4_s44
sagemaker/coconut-p-yolo26n-clahe-v4-20261028-032057/checkpoints/runs/20261027-202712_p_yolo26n_clahe_v4_s42
sagemaker/coconut-p-yolo26n-sahi-v4-20261028-095751/model/runs/20261028-041946_p_yolo26n_sahi_v4_optuna_s42
sagemaker/coconut-p-yolo26n-sahi-m30-v4-20261028-095753/model/runs/20261028-043837_p_yolo26n_sahi_m30_v4_optuna_s42
sagemaker/coconut-p-yolo26n-sahi-m30-v4-optuna-20261028-123801/model/runs/20261028-053109_p_yolo26n_sahi_m30_v4_optuna_s43
sagemaker/coconut-p-yolo26n-sahi-m30-v4-optuna-20261028-123803/model/runs/20261028-053113_p_yolo26n_sahi_m30_v4_optuna_s44
kaggle/p_yolo26n_sahi_m30_v5_recipe/s42/outputs/runs/20261102-144653_p_yolo26n_sahi_m30_v5_recipe_s42
kaggle/p_yolo26n_sahi_m30_v5_recipe/s43/outputs/runs/20261102-145449_p_yolo26n_sahi_m30_v5_recipe_s43
kaggle/p_yolo26n_sahi_m30_v5_recipe/s44/outputs/runs/20261103-011101_p_yolo26n_sahi_m30_v5_recipe_s44""".split()

coco = {
    lf: json.loads((GT / f"{Path(lf).stem}.json").read_text(encoding="utf-8"))
    for lf in ("val.txt", "test.txt")
}
runs = []
for r in RUNS:
    run = O / r
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    cfg["postprocess"]["methods"] = ["nms", "wbf"]
    old = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    raw = {lf: load_predictions(run / "predictions" / f"{Path(lf).stem}.json") for lf in coco}
    pp = optimise(coco["val.txt"], raw["val.txt"], cfg["postprocess"])
    b = pp["best"]
    m = {
        **{k: v for k, v in old.items() if k not in ("postprocess", "splits")},
        "gt": GT.as_posix(),
        "rescored_from": old["postprocess"]["best"],
        "postprocess": pp,
        "splits": {},
    }
    for lf in coco:
        m["splits"][lf] = score_split(
            cfg, coco[lf], fuse_predictions(raw[lf], b["method"], b["iou"]), b["score_thr"]
        )
    write_json(run / "metrics_nmswbf.json", m)
    v, t = (
        m["splits"]["val.txt"]["counting"]["all"]["mae"],
        m["splits"]["test.txt"]["counting"]["all"]["mae"],
    )
    print(
        f"{run.name}: {old['postprocess']['best']['method']} -> {b['method']} IoU {b['iou']} conf {b['score_thr']} "
        f"| val MAE {v:.3f} test MAE {t:.3f}",
        flush=True,
    )
    runs.append(run)

for s in ("val.txt", "test.txt"):
    table = aggregate(runs, s, "metrics_nmswbf.json")
    out = O / f"detection_summary_{Path(s).stem}_nmswbf"
    write_json(out.with_suffix(".json"), table)
    save_table(table, s, out)
