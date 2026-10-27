"""Evaluation over finished runs (no training):

  aggregate - mean +- std over seeds per experiment:
      python detection/scripts/evaluate_runs.py aggregate --split test.txt [--runs outputs/runs/*]
  ensemble  - fuse several runs' saved raw predictions (WBF / NMS, ensemble-boxes); fusion IoU and confidence chosen
              on val, then applied to test, scored with the same evaluator:
      python detection/scripts/evaluate_runs.py ensemble --runs <run A> <run B> --out outputs/ensembles/x
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # noqa: E402

from detection.evaluation.aggregate import aggregate  # noqa: E402
from detection.evaluation.postprocess import optimise  # noqa: E402
from detection.inference.fusion import ensemble, fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402
from detection.pipeline import score_split  # noqa: E402
from detection.preprocessing import eval_gt  # noqa: E402
from shared.run import get_logger, open_run_dir, write_json  # noqa: E402


def run_ensemble(runs: list[str], method: str, iou_grid: list[float], out: Path, log) -> dict:
    loaded = [open_run_dir(r) for r in runs]
    cfg = loaded[0][1]
    gt, d = eval_gt.prepare(cfg, log), cfg["data"]
    preds = {lf: ensemble([load_predictions(rd / "predictions" / f"{Path(lf).stem}.json") for rd, _ in loaded])
             for lf in d["eval_lists"]}
    coco = {lf: json.loads(Path(gt["outputs"][lf]["coco"]).read_text(encoding="utf-8")) for lf in d["eval_lists"]}
    rows = []
    for iou in iou_grid:   # fuse the models at this IoU, then pick the confidence on val
        r = optimise(coco[d["val_list"]], fuse_predictions(preds[d["val_list"]], method, iou),
                     {**cfg["postprocess"], "methods": ["none"]})["best"]
        rows.append({**r, "ensemble_iou": iou})
    best = min(rows, key=lambda r: (r["mae"], -r["f1"]))
    res = {"runs": runs, "method": method, "selected_on_val": best, "grid": rows, "splits": {}}
    for lf in d["eval_lists"]:
        res["splits"][lf] = score_split(cfg, coco[lf], fuse_predictions(preds[lf], method, best["ensemble_iou"]), best["score_thr"])
        log.info(f"{lf}: ensemble MAE {res['splits'][lf]['counting']['all']['mae']:.2f}")
    write_json(out / "metrics.json", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["aggregate", "ensemble"])
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--split", default="test.txt")
    ap.add_argument("--method", default="wbf", choices=["wbf", "nms"])
    ap.add_argument("--iou_grid", nargs="*", type=float, default=[0.4, 0.5, 0.55, 0.6, 0.7])
    ap.add_argument("--out", default="outputs/ensembles/ensemble")
    a = ap.parse_args()
    log = get_logger()
    if a.action == "aggregate":
        runs = a.runs or [str(p.parent) for p in (ROOT / "outputs/runs").glob("*/metrics.json")]
        runs = [r for r in runs if "splits" in json.loads((Path(r) / "metrics.json").read_text(encoding="utf-8"))]
        table = aggregate([Path(r) for r in runs], a.split)
        write_json(ROOT / "outputs" / f"detection_summary_{Path(a.split).stem}.json", table)
        print(json.dumps(table, indent=2))
    else:
        run_ensemble(a.runs, a.method, a.iou_grid, ROOT / a.out, log)


if __name__ == "__main__":
    main()
