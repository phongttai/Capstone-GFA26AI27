import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

from detection.pipeline import run_detection  # noqa: E402
from shared.runner import main  # noqa: E402

if __name__ == "__main__":
    main(run_detection)
