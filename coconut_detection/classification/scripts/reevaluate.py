import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

import torch  # noqa: E402

from classification.evaluation.metrics import confusion_figure  # noqa: E402
from classification.pipeline import evaluate  # noqa: E402
from classification.preprocessing import images  # noqa: E402
from shared.config import load_config  # noqa: E402
from shared.run import get_logger, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True, help="the run's model config (local data paths)")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    run, log = Path(a.run), get_logger()
    cfg = load_config(a.config, a.set)
    cfg["experiment"]["name"] = json.loads((run / "metrics.json").read_text(encoding="utf-8"))[
        "experiment"
    ]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res, cost = evaluate(cfg, images.prepare(cfg, log), run, device)
    out = {"experiment": cfg["experiment"]["name"], **res, "cost": cost}
    write_json(run / "metrics_threshold.json", out)
    for s in ("val", "test"):
        if "at_val_threshold" in res[s]:
            confusion_figure(
                res[s]["at_val_threshold"],
                run / "figures" / f"{s}_confusion_valthr.png",
                f"{out['experiment']} {s}, P({res['threshold']['class']}) >= {res['threshold']['threshold']:g}",
            )
    t = res.get("threshold", {})
    log.info(
        f"{out['experiment']}: test argmax acc {res['test']['accuracy']:.4f} macro-F1 {res['test']['macro_f1']:.4f}"
        + (
            f" | threshold {t['threshold']} (val macro-F1 {t['val_macro_f1']:.4f}): test acc "
            f"{res['test']['at_val_threshold']['accuracy']:.4f} macro-F1 {res['test']['at_val_threshold']['macro_f1']:.4f}"
            if t
            else ""
        )
        + f" | {cost['fps']:.1f} img/s on {cost['device']}"
    )


if __name__ == "__main__":
    main()
