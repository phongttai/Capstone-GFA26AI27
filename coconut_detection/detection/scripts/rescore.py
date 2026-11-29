import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

from detection.evaluation.postprocess import optimise  # noqa: E402
from detection.evaluation.visualize import confusion_figure  # noqa: E402
from detection.inference.fusion import fuse_predictions  # noqa: E402
from detection.inference.predict import load_predictions  # noqa: E402
from detection.pipeline import score_split  # noqa: E402
from detection.preprocessing import eval_gt  # noqa: E402
from shared.config import load_config  # noqa: E402
from shared.run import get_logger, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    run, log = Path(a.run), get_logger()
    cfg, d = load_config(a.config, a.set), None
    d = cfg["data"]
    old = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    gt = eval_gt.prepare(cfg, log)["outputs"]
    coco = {
        lf: json.loads(Path(gt[lf]["coco"]).read_text(encoding="utf-8")) for lf in d["eval_lists"]
    }
    raw = {
        lf: load_predictions(run / "predictions" / f"{Path(lf).stem}.json")
        for lf in d["eval_lists"]
    }
    pp = optimise(coco[d["val_list"]], raw[d["val_list"]], cfg["postprocess"])
    b = pp["best"]
    log.info(
        f"rescored on {d['val_list']} with methods {cfg['postprocess']['methods']}: {b['method']} IoU {b['iou']} "
        f"edge {b.get('edge_margin', 0.0)} conf {b['score_thr']} (before: {old['postprocess']['best']})"
    )
    m = {
        **{k: v for k, v in old.items() if k not in ("postprocess", "splits")},
        "rescored_from": old["postprocess"]["best"],
        "postprocess": pp,
        "splits": {},
    }
    for lf in d["eval_lists"]:
        m["splits"][lf] = score_split(
            cfg,
            coco[lf],
            fuse_predictions(
                raw[lf],
                b["method"],
                b["iou"],
                b.get("edge_margin", 0.0),
                b.get("frame_rule", False),
            ),
            b["score_thr"],
        )
        s, c = m["splits"][lf]["detection"]["all"], m["splits"][lf]["counting"]["all"]
        log.info(
            f"{lf}: MAE {c['mae']:.2f} RMSE {c['rmse']:.2f} F1 {s['at_selected']['f1']:.3f} | mAP50 {s['map50']:.4f} "
            f"mAP50:95 {s['map50_95']:.4f}"
        )
        confusion_figure(m, lf, run / "figures" / f"{Path(lf).stem}_confusion_rescored.png")
    write_json(run / "metrics_rescored.json", m)


if __name__ == "__main__":
    main()
