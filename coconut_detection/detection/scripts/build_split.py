"""Build the UAV detection split v4 (rules: detection/configs/data/split_v4.yaml; code: detection/data/split.py).

  python detection/scripts/build_split.py
  python detection/scripts/build_split.py --set split.gap=8 split.out=../UAV/dataset_v4b

Writes hardlinks only; refuses to overwrite an existing output folder. split_report.json = counts per sequence.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402

from detection.data.split import build  # noqa: E402
from shared.config import load_config  # noqa: E402
from shared.run import get_logger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="detection/configs/data/split_v4.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    build(load_config(a.config, a.set)["split"], get_logger())


if __name__ == "__main__":
    main()
