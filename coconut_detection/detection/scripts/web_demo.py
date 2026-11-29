import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

from shared.config import resolve_path  # noqa: E402

CONFIG = "detection/configs/deployment/video_pipeline.yaml"
LEAF_RUN = (
    "outputs/kaggle/cls_p_yolo26n_v4_r1024_1st_noes_lr001/outputs/runs/"
    "20261128-145725_cls_p_yolo26n_v4_r1024_1st_noes_lr001_s0"
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument(
        "--videos",
        default="outputs/deploy/videos",
        help="folder with the mp4 files (created if missing)",
    )
    ap.add_argument(
        "--leaf_run",
        default=LEAF_RUN,
        help="leaf classifier run (<run>/ultralytics/weights/last.pt)",
    )
    ap.add_argument("--leaf_imgsz", type=int, default=1024)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    import uvicorn
    from detection.deployment.web_app import create_web_app

    videos = resolve_path(a.videos)
    videos.mkdir(parents=True, exist_ok=True)
    app = create_web_app(a.config, videos, a.leaf_run, a.leaf_imgsz)
    print(f"Mở http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
