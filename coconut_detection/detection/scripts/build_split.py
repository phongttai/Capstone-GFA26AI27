import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

from detection.data.split import build, build_explicit  # noqa: E402
from shared.config import load_config  # noqa: E402
from shared.run import get_logger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="detection/configs/data/split_v4.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)["split"]
    (build_explicit if cfg.get("mode") == "explicit" else build)(cfg, get_logger())


if __name__ == "__main__":
    main()
