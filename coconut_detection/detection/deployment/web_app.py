from __future__ import annotations

import base64
import io
import json
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from shared.config import load_config, resolve_path

WEB_DIR = Path(__file__).resolve().parent / "web"
OUT_ROOT = "outputs/deploy/web"
RESULT_FILES = ["annotated.mp4", "trees.csv", "tracks.csv", "classifications.csv", "summary.json"]
STREAM_MAX_SIDE, STREAM_JPEG_QUALITY, STREAM_FPS = (
    1280,
    80,
    25,
)
CROWN_NOTE = (
    "Phân loại tán trên ảnh UAV chưa được kiểm chứng: bộ phân loại học trên ảnh lá chụp cận, "
    "không có nhãn thật cho crop tán."
)
LEAF_THR = 0.5
SCAN_MAX_WINDOWS, SCAN_WIN_RANGE, SCAN_OVERLAP_MAX = 150, (256, 4096), 0.75
CAM_MAX_SIDE, CAM_JPEG_QUALITY = 1280, 85


class StartRequest(BaseModel):
    video: str
    mode: str = "far"
    every_n: int = 1
    realtime: bool | None = None


def to_data_url(rgb: np.ndarray, max_side: int = CAM_MAX_SIDE) -> str:
    f = max_side / max(rgb.shape[:2])
    if f < 1:
        rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(
        ".jpg", np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, CAM_JPEG_QUALITY]
    )
    if not ok:
        raise HTTPException(500, "Không mã hóa được ảnh kết quả")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def read_rgb(data: bytes) -> np.ndarray:
    try:
        return np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
    except Exception as e:  # noqa: BLE001 - report a bad file as 400
        raise HTTPException(400, f"Không đọc được ảnh: {e}") from e


class VideoJob:
    def __init__(self, video: Path, mode: str, out_dir: Path):
        self.id = time.time()
        self.video, self.mode, self.out_dir = video, mode, out_dir
        self.phase, self.error, self.summary, self.stats = "loading", None, None, {}
        self.stop_ev, self.pause_ev = threading.Event(), threading.Event()
        self.frame: np.ndarray | None = None
        self.frame_no = 0
        self.lock = threading.Lock()

    @property
    def finished(self) -> bool:
        return self.phase in ("done", "error")

    def publish(self, frame_bgr: np.ndarray, stats: dict) -> None:
        f = STREAM_MAX_SIDE / max(frame_bgr.shape[:2])
        small = (
            cv2.resize(frame_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_LINEAR)
            if f < 1
            else frame_bgr.copy()
        )
        with self.lock:
            self.frame, self.stats, self.frame_no = small, dict(stats), self.frame_no + 1


class DemoState:
    def __init__(
        self, cfg_path: str | Path, videos_dir: str | Path, leaf_run: str | Path, leaf_imgsz: int
    ):
        self.cfg = load_config(cfg_path)
        self.videos_dir = Path(videos_dir).resolve()
        (self.videos_dir / "uploads").mkdir(parents=True, exist_ok=True)
        self.leaf_run, self.leaf_imgsz = resolve_path(leaf_run), int(leaf_imgsz)
        self.pipes: dict = {}
        self.pipe_locks: dict[str, threading.Lock] = {}
        self.load_lock = threading.Lock()
        self.crown_clf = None
        self.leaf_model, self.leaf_lock = None, threading.Lock()
        self.cam, self.cam_lock = None, threading.Lock()
        self.job: VideoJob | None = None

    def pipeline(self, mode: str):
        if mode not in self.cfg["modes"]:
            raise HTTPException(400, f"Chế độ không hợp lệ: {mode}")
        with self.load_lock:
            if mode not in self.pipes:
                from detection.deployment.video_pipeline import VideoPipeline

                self.pipes[mode] = VideoPipeline(self.cfg, mode)
                self.pipe_locks[mode] = threading.Lock()
        return self.pipes[mode]

    def crown_classifier(self, pipe):
        if pipe.clf:
            return pipe.clf
        with self.load_lock:
            if self.crown_clf is None:
                from detection.deployment.video_pipeline import Classifier

                c, dev = self.cfg["classifier"], self.cfg.get("device")
                backend = c.get("backend", self.cfg.get("backend", "pytorch"))
                device = "intel:cpu" if backend.startswith("openvino") and dev == "cpu" else dev
                self.crown_clf = Classifier(c, device, backend)
        return self.crown_clf

    def leaf(self):
        with self.leaf_lock:
            if self.leaf_model is None:
                from ultralytics import YOLO

                from detection.deployment.video_pipeline import weights_for

                weights = self.leaf_run / "ultralytics" / "weights" / "last.pt"
                if not weights.is_file():
                    raise HTTPException(500, f"Không thấy trọng số lá: {weights}")
                backend = self.cfg["classifier"].get("backend", self.cfg.get("backend", "pytorch"))
                dev = self.cfg.get("device")
                self.leaf_device = (
                    "intel:cpu" if backend.startswith("openvino") and dev == "cpu" else dev
                )
                self.leaf_model = YOLO(str(weights_for(weights, backend)), task="classify")
        return self.leaf_model

    def leaf_cam(self):
        """PyTorch copy of the leaf weights: Grad-CAM needs gradients, OpenVINO has none."""
        if self.cam is None:
            from classification.evaluation.gradcam import YoloClsGradCAM

            weights = self.leaf_run / "ultralytics" / "weights" / "last.pt"
            if not weights.is_file():
                raise HTTPException(500, f"Không thấy trọng số lá: {weights}")
            self.cam = YoloClsGradCAM(weights)
        return self.cam

    def list_videos(self) -> list[str]:
        files = list(self.videos_dir.glob("*.mp4")) + list(
            (self.videos_dir / "uploads").glob("*.mp4")
        )
        return sorted(f.relative_to(self.videos_dir).as_posix() for f in files)

    def video_path(self, name: str) -> Path:
        p = (self.videos_dir / name).resolve()
        if self.videos_dir not in p.parents or p.suffix.lower() != ".mp4" or not p.is_file():
            raise HTTPException(404, f"Không thấy video: {name}")
        return p

    def start_job(self, req: StartRequest) -> VideoJob:
        if self.job and not self.job.finished:
            raise HTTPException(409, "Đang có một video chạy. Hãy dừng hoặc chờ xong.")
        video = self.video_path(req.video)
        if req.mode not in self.cfg["modes"]:
            raise HTTPException(400, f"Chế độ không hợp lệ: {req.mode}")
        out_dir = (
            resolve_path(OUT_ROOT) / f"{video.stem}_{req.mode}_{time.strftime('%Y%m%d-%H%M%S')}"
        )
        job = self.job = VideoJob(video, req.mode, out_dir)
        realtime = self.cfg["realtime"] if req.realtime is None else req.realtime
        threading.Thread(
            target=self._work, args=(job, max(1, req.every_n), realtime), daemon=True
        ).start()
        return job

    def _work(self, job: VideoJob, every_n: int, realtime: bool) -> None:
        try:
            pipe = self.pipeline(job.mode)
            from detection.deployment.video_pipeline import prepare_input

            job.phase = "preparing"
            prepare_input(job.video, self.cfg)  # first run of a 4K video: cached Full HD copy
            with self.pipe_locks[job.mode]:
                job.phase = "running"
                job.summary = pipe.run(
                    job.video,
                    job.out_dir,
                    every_n,
                    True,
                    job.publish,
                    job.stop_ev.is_set,
                    realtime=realtime,
                    pause=job.pause_ev.is_set,
                )
            job.phase = "done"
        except Exception as e:  # noqa: BLE001 - shown in the page
            job.error, job.phase = str(getattr(e, "detail", e)), "error"

    def status(self) -> dict:
        job = self.job
        if job is None:
            return {"state": "idle"}
        with job.lock:
            stats = dict(job.stats)
        state = job.phase
        if state == "running" and job.pause_ev.is_set():
            state = "paused"
        files = [n for n in RESULT_FILES if (job.out_dir / n).is_file()] if job.finished else []
        return {
            "state": state,
            "stopping": job.stop_ev.is_set() and not job.finished,
            "video": job.video.name,
            "mode": job.mode,
            "stats": stats,
            "summary": job.summary,
            "error": job.error,
            "out_dir": str(job.out_dir),
            "files": {n: f"/api/video/file/{n}" for n in files},
        }


def create_web_app(
    cfg_path: str | Path, videos_dir: str | Path, leaf_run: str | Path, leaf_imgsz: int = 1024
) -> FastAPI:
    st = DemoState(cfg_path, videos_dir, leaf_run, leaf_imgsz)
    app = FastAPI(title="Coconut palm demo", version="0.1")
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.middleware("http")
    async def no_stale_page(request, call_next):
        # the browser must re-check the page and app.js after a code change (a cached old app.js stopped polling)
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/info")
    def info():
        cfg = st.cfg
        return {
            "detector": {
                "run": Path(cfg["detector"]["run"]).name,
                "backend": cfg.get("backend", "pytorch"),
            },
            "device": cfg.get("device") or "auto",
            "classifier": {
                "run": Path(cfg["classifier"]["run"]).name,
                "imgsz": cfg["classifier"]["imgsz"],
                "backend": cfg["classifier"].get("backend", cfg.get("backend", "pytorch")),
                "validated_on_uav": False,
            },
            "modes": [
                {"name": k, "label": m["label"], "classify": m["classify"]}
                for k, m in cfg["modes"].items()
            ],
            "leaf": {"run": st.leaf_run.name, "imgsz": st.leaf_imgsz},
            "realtime_default": cfg["realtime"],
            "every_n_default": cfg["every_n"],
        }

    @app.post("/api/count")
    def count(
        file: UploadFile = File(...), profile: str = Form("far"), classify: bool = Form(False)
    ):
        rgb = read_rgb(file.file.read())
        pipe = st.pipeline(profile)
        lock = st.pipe_locks[profile]
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Bộ phát hiện đang chạy video, thử lại sau khi video xong.")
        try:
            r = pipe.svc.count(rgb)
            out = {
                "file": file.filename,
                "width": rgb.shape[1],
                "height": rgb.shape[0],
                "profile": profile,
                **r,
            }
            if classify:
                clf = st.crown_classifier(pipe)
                boxes = np.asarray(r["boxes"], np.float64).reshape(-1, 4)
                probs = clf.probs(rgb, boxes)
                out["crowns"] = [
                    {
                        "p": None if p is None else round(p, 4),
                        "label": None if p is None else clf.label(p),
                        "kind": None
                        if p is None
                        else clf.classes[clf.pos if p >= clf.thr else 1 - clf.pos],
                    }
                    for p in probs
                ]
                out["crown_threshold"] = clf.thr
                out["crown_positive_class"] = clf.classes[clf.pos]
                out["crown_note"] = CROWN_NOTE
        finally:
            lock.release()
        return out

    @app.post("/api/leaf")
    def leaf(
        file: UploadFile = File(...),
        cam: bool = Form(True),
        scan: bool = Form(False),
        win: int = Form(1024),
        overlap: float = Form(0.25),
    ):
        from classification.evaluation import gradcam

        rgb = read_rgb(file.file.read())
        size = st.leaf_imgsz
        img = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
        model = st.leaf()
        t0 = time.perf_counter()
        with st.leaf_lock:
            res = model.predict(img, imgsz=size, device=st.leaf_device, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1e3
        probs = {res.names[i]: float(p) for i, p in enumerate(res.probs.data.cpu().numpy())}
        p_healthy = probs["healthy"]
        healthy = p_healthy >= LEAF_THR
        label = "healthy" if healthy else "diseased"
        names = st.cfg["classifier"].get("display", {})
        vi = {
            k: names.get(k, d) for k, d in (("healthy", "Bình thường"), ("diseased", "Có dấu hiệu"))
        }
        out = {
            "file": file.filename,
            "width": rgb.shape[1],
            "height": rgb.shape[0],
            "p_healthy": round(p_healthy, 4),
            "p_diseased": round(probs["diseased"], 4),
            "threshold": LEAF_THR,
            "label": label,
            "label_vi": vi[label],
            "ms": round(ms, 1),
            "imgsz": size,
            "note": "Nhãn của dataset, không phải chẩn đoán bệnh.",
        }
        if not (cam or scan):
            return out
        if scan and not (
            SCAN_WIN_RANGE[0] <= win <= SCAN_WIN_RANGE[1] and 0 <= overlap <= SCAN_OVERLAP_MAX
        ):
            raise HTTPException(
                400,
                f"Cửa sổ {SCAN_WIN_RANGE[0]}–{SCAN_WIN_RANGE[1]} px, chồng 0–{SCAN_OVERLAP_MAX}",
            )
        with st.cam_lock:
            explainer = st.leaf_cam()
            if cam:
                t0 = time.perf_counter()
                sq = np.asarray(img)
                heat, _ = explainer(sq, label)
                heat = heat / heat.max() if heat.max() > 0 else heat
                heat = cv2.resize(heat, (rgb.shape[1], rgb.shape[0]))
                out["cam"] = {
                    "target": label,
                    "target_vi": vi[label],
                    "image": to_data_url(gradcam.overlay(rgb, heat)),
                    "ms": round((time.perf_counter() - t0) * 1e3, 1),
                }
            if scan:
                ws, xs, ys = gradcam.scan_grid(*rgb.shape[:2], win, overlap)
                n = len(xs) * len(ys)
                if n > SCAN_MAX_WINDOWS:
                    raise HTTPException(
                        400, f"{n} cửa sổ, vượt giới hạn {SCAN_MAX_WINDOWS}: tăng kích thước cửa sổ"
                    )
                t0 = time.perf_counter()
                heat, windows = gradcam.scan(explainer, rgb, win, overlap, size, "diseased")
                flagged = [wd for wd in windows if wd["p_healthy"] < LEAF_THR]
                out["scan"] = {
                    "target": "diseased",
                    "target_vi": vi["diseased"],
                    "win": ws,
                    "overlap": overlap,
                    "windows": len(windows),
                    "flagged": len(flagged),
                    "max_p_diseased": round(max(wd["p_diseased"] for wd in windows), 4),
                    "image": to_data_url(gradcam.overlay(rgb, heat)),
                    "ms": round((time.perf_counter() - t0) * 1e3, 1),
                    "cells": [
                        {k: round(v, 4) if isinstance(v, float) else v for k, v in wd.items()}
                        for wd in windows
                    ],
                }
        return out

    @app.get("/api/videos")
    def videos():
        return {"dir": str(st.videos_dir), "videos": st.list_videos()}

    @app.post("/api/video/upload")
    def upload(file: UploadFile = File(...)):
        name = Path(file.filename or "").name
        if Path(name).suffix.lower() != ".mp4":
            raise HTTPException(400, "Chỉ nhận tệp .mp4")
        dest = st.videos_dir / "uploads" / name
        if dest.exists():
            dest = dest.with_name(f"{dest.stem}_{time.strftime('%H%M%S')}.mp4")
        with dest.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        return {"video": dest.relative_to(st.videos_dir).as_posix()}

    @app.post("/api/video/start")
    def start(req: StartRequest):
        job = st.start_job(req)
        return {"started": True, "out_dir": str(job.out_dir)}

    def current_job() -> VideoJob:
        if st.job is None or st.job.finished:
            raise HTTPException(409, "Không có video đang chạy.")
        return st.job

    @app.post("/api/video/pause")
    def pause():
        current_job().pause_ev.set()
        return {"ok": True}

    @app.post("/api/video/resume")
    def resume():
        current_job().pause_ev.clear()
        return {"ok": True}

    @app.post("/api/video/stop")
    def stop():
        job = current_job()
        job.pause_ev.clear()
        job.stop_ev.set()
        return {"ok": True}

    @app.get("/api/video/status")
    def video_status():
        return st.status()

    @app.get("/api/video/stream")
    def stream():
        job = st.job
        if job is None:
            raise HTTPException(404, "Chưa có video.")

        def frames():
            sent, last = 0, 0.0
            while True:
                with job.lock:
                    frame, n = job.frame, job.frame_no
                now = time.monotonic()
                if frame is not None and n != sent and now - last >= 1 / STREAM_FPS:
                    sent, last = n, now
                    ok, buf = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY]
                    )
                    if ok:
                        jpeg = buf.tobytes()
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                            % len(jpeg)
                            + jpeg
                            + b"\r\n"
                        )
                elif job.finished and n == sent:
                    return
                else:
                    time.sleep(0.01)

        return StreamingResponse(
            frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/video/file/{name}")
    def video_file(name: str):
        if st.job is None or name not in RESULT_FILES:
            raise HTTPException(404, "Không có tệp.")
        path = st.job.out_dir / name
        if not path.is_file():
            raise HTTPException(404, "Không có tệp.")
        return FileResponse(path, filename=name)

    return app
