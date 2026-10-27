"""Run the preprocessing of one or more detection configs without training (image version + format step +
shared scoring GT). Writes only under data/uav_v4/; the split is read, never modified.

  python detection/scripts/prepare_data.py --config detection/configs/models/p_yolo26n.yaml
  python detection/scripts/prepare_data.py --all
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # noqa: E402

from detection import registry  # noqa: E402
from detection.preprocessing import eval_gt  # noqa: E402
from shared.config import load_config  # noqa: E402
from shared.run import get_logger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    configs = list(a.config) + ([str(p) for p in sorted((ROOT / "detection/configs/models").glob("*.yaml"))] if a.all else [])
    if not configs:
        ap.error("give --config ... or --all")
    log = get_logger()
    for c in configs:
        cfg = load_config(c, a.set)
        log.info(f"== {c} ({cfg['experiment']['model']}, variant {cfg['data'].get('variant', 'raw')})")
        eval_gt.prepare(cfg, log, a.force)
        man = registry.preprocessing(cfg["experiment"]["model"]).prepare(cfg, log, a.force)
        log.info(f"data: {man.get('out_dir', man.get('dataset_yaml'))}")


if __name__ == "__main__":
    main()
