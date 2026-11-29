import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

from classification.preprocessing.images import prepare  # noqa: E402
from shared.config import load_config  # noqa: E402
from shared.run import get_logger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    man = prepare(load_config(a.config, a.set), get_logger(), a.force)
    print(man)


if __name__ == "__main__":
    main()
