import argparse
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["count", "video", "serve", "export"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--source")
    ap.add_argument("--out", default="outputs/deploy")
    ap.add_argument(
        "--threshold", type=float, default=None, help="override the val-chosen confidence threshold"
    )
    ap.add_argument("--every_n", type=int, default=1, help="video: process every n-th frame")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--no_images", action="store_true")
    ap.add_argument(
        "--tiled", action="store_true", help="far-view frames: whole frame + training tiles"
    )
    ap.add_argument(
        "--profile",
        choices=["near", "far"],
        default=None,
        help="tile profile for every frame: near = the thai_lan spec, far = the youtube_1 spec of the run",
    )
    ap.add_argument(
        "--metrics", default=None, help="post-processing file (default <run>/metrics.json)"
    )
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--format", default="onnx")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--half", action="store_true")
    a = ap.parse_args()
    if a.action == "export":
        from detection.deployment.export import export_run

        print(export_run(a.run, a.format, a.imgsz, a.half))
        return
    from detection.deployment.service import CountingService

    svc = CountingService(
        a.run, score_thr=a.threshold, tiled=a.tiled, profile=a.profile, metrics=a.metrics
    )
    if a.action == "count":
        from detection.deployment.stream import run_folder

        print(json.dumps(run_folder(svc, Path(a.source), Path(a.out), not a.no_images), indent=2))
    elif a.action == "video":
        from detection.deployment.stream import run_video

        out = Path(a.out) if a.out.endswith((".mp4", ".avi")) else Path(a.out) / "annotated.mp4"
        print(
            json.dumps(
                run_video(svc, a.source, None if a.no_images else out, a.every_n, a.max_frames),
                indent=2,
            )
        )
    else:
        import uvicorn
        from detection.deployment.api import create_app

        uvicorn.run(create_app(svc), host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
