from __future__ import annotations

import csv
import json
import queue
import threading
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from detection.deployment.service import CountingService
from shared.config import resolve_path

COLORS = {
    "track": (255, 200, 0),
    "healthy": (0, 200, 0),
    "diseased": (0, 0, 255),
    "none": (0, 255, 255),
}
_END = object()


def _ascii(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def weights_for(pt: Path, backend: str) -> Path:
    if backend == "pytorch":
        return pt
    tag = {
        "openvino": "",
        "openvino_fp16": "_fp16",
        "openvino_int8": "_int8",
        "openvino_int8v2": "_int8v2",
    }[backend]
    ov = pt.parent / f"{pt.stem}{tag}_openvino_model"
    if not ov.is_dir():
        raise FileNotFoundError(
            f"{ov} missing: run python detection/scripts/export_openvino.py first"
        )
    return ov


def limit_openvino_threads(yolo, weights_dir: Path, threads: int, imgsz: int) -> None:
    import openvino as ov

    yolo.predict(
        np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, device="intel:cpu", verbose=False
    )
    core = ov.Core()
    model = core.read_model(str(next(Path(weights_dir).glob("*.xml"))))
    yolo.predictor.model.ov_compiled_model = core.compile_model(
        model,
        "CPU",
        {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": int(threads),
            "INFERENCE_PRECISION_HINT": ov.Type.f32,
        },
    )


def warp_boxes(boxes: np.ndarray, m: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return boxes
    x1, y1, x2, y2 = boxes.T
    pts = np.stack([np.c_[x1, y1], np.c_[x2, y1], np.c_[x1, y2], np.c_[x2, y2]], 1)
    w = pts @ m[:, :2].T + m[:, 2]
    return np.c_[w.min(1), w.max(1)]


def prepare_input(video: Path, cfg: dict) -> tuple[Path, float]:
    """Return (video to read, its width / source width). Videos larger than cfg['input_max_side'] are re-encoded
    once (H.264 via Windows Media Foundation, mp4v if unavailable) to a cached copy so every later step decodes
    and processes ~4x fewer pixels; the source file is never changed."""
    max_side = cfg.get("input_max_side")
    cap = cv2.VideoCapture(str(video))
    w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
    if not max_side or max(w, h) <= max_side:
        cap.release()
        return Path(video), 1.0
    f = max_side / max(w, h)
    size = (round(w * f / 2) * 2, round(h * f / 2) * 2)
    st = Path(video).stat()
    out = resolve_path(cfg.get("input_cache_dir", "outputs/deploy/video_input_cache")) / (
        f"{Path(video).stem}_{size[0]}x{size[1]}_{st.st_size}_{int(st.st_mtime)}.mp4"
    )
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part.mp4")
        wr = cv2.VideoWriter(str(tmp), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, size)
        if not wr.isOpened():
            wr = cv2.VideoWriter(str(tmp), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            wr.write(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA))
        wr.release()
        tmp.replace(out)
    cap.release()
    return out, size[0] / w


class _Dets:

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray):
        self.xyxy, self.conf = xyxy.reshape(-1, 4).astype(np.float32), conf.astype(np.float32)
        self.cls = np.zeros(len(self.conf), np.float32)
        self.xywh = np.c_[
            (self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2, self.xyxy[:, 2:] - self.xyxy[:, :2]
        ]

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, i):
        return _Dets(self.xyxy[i], self.conf[i])


class _GivenMotion:

    method = "given"

    def __init__(self):
        self.H = np.eye(2, 3)

    def apply(self, img, detections=None) -> np.ndarray:
        return self.H

    def reset_params(self) -> None:
        self.H = np.eye(2, 3)


class Classifier:

    def __init__(self, c: dict, device: str | None = None, backend: str = "pytorch"):
        from ultralytics import YOLO
        from classification.models.yolo26_cls import best_weights

        run = resolve_path(c["run"])
        self.run, self.imgsz, self.pad, self.min_side = run, c["imgsz"], c["pad"], c["min_side"]
        w = (
            run / "ultralytics" / "weights" / c["weights"]
            if c.get("weights")
            else best_weights(run)
        )
        self.weights = weights_for(
            w, backend
        )
        self.model = YOLO(str(self.weights), task="classify")
        self.classes = [self.model.names[i] for i in sorted(self.model.names)]
        self.device = device
        self.names = {
            k: (c.get("display") or {}).get(k, k) for k in self.classes
        }
        self.colors = {self.names[k]: COLORS.get(k, COLORS["none"]) for k in self.classes}
        if c.get("threshold"):
            thr = dict(
                c["threshold"], positive_class_index=self.classes.index(c["threshold"]["class"])
            )
        else:
            thr = json.loads((run / "metrics_threshold.json").read_text(encoding="utf-8"))[
                "threshold"
            ]
        self.pos, self.thr = thr["positive_class_index"], thr["threshold"]
        assert self.classes[self.pos] == thr["class"], (
            "class order of weights and threshold file differ"
        )

    def probs(self, rgb: np.ndarray, boxes: np.ndarray) -> list[float | None]:
        h, w = rgb.shape[:2]
        crops, keep = [], []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            px, py = (x2 - x1) * self.pad, (y2 - y1) * self.pad
            a, b = int(max(0, x1 - px)), int(max(0, y1 - py))
            c, d = int(min(w, x2 + px)), int(min(h, y2 + py))
            if min(c - a, d - b) >= self.min_side:
                crops.append(Image.fromarray(rgb[b:d, a:c]).resize((self.imgsz, self.imgsz)))
                keep.append(i)
        out: list[float | None] = [None] * len(boxes)
        for i, crop in zip(keep, crops):
            r = self.model.predict(crop, imgsz=self.imgsz, device=self.device, verbose=False)[0]
            out[i] = float(r.probs.data[self.pos])
        return out

    def label(self, p_pos: float) -> str:
        return self.names[
            self.classes[self.pos] if p_pos >= self.thr else self.classes[1 - self.pos]
        ]


class VideoPipeline:
    def __init__(self, cfg: dict, mode: str):
        from detection.models.yolo26 import best_weights

        self.cfg, self.mode, m = cfg, mode, cfg["modes"][mode]
        self.src_scale = 1.0  # width of the video read / width of the source video (prepare_input)
        d, dev, backend = cfg["detector"], cfg.get("device"), cfg.get("backend", "pytorch")
        run = resolve_path(d["run"])
        th = cfg.get("openvino_threads") or {}
        ov_tv = d.get(
            "openvino"
        )
        self.svc = CountingService(
            run,
            profile=m["profile"],
            device=dev,
            metrics=resolve_path(d["metrics"]) if d.get("metrics") else None,
            checkpoint=None if ov_tv else weights_for(best_weights(run), backend),
            postprocess=(d.get("postprocess") or {}).get(
                m["profile"]
            ),
            inference={"openvino": str(resolve_path(ov_tv)), "openvino_threads": th.get("detector")}
            if ov_tv
            else None,
            group=m.get("group"),
        )
        ov_dev = lambda b: "intel:cpu" if b.startswith("openvino") and dev == "cpu" else dev  # noqa: E731
        if ov_tv:
            backend = f"openvino ({Path(ov_tv).name}, torchvision post-processing)"
        elif ov_dev(backend) == "intel:cpu":
            from detection.models.yolo26 import infer_imgsz

            self.svc.predictor.device = "intel:cpu"
            if th.get("detector"):
                limit_openvino_threads(
                    self.svc.predictor.model,
                    Path(self.svc.checkpoint),
                    th["detector"],
                    infer_imgsz(self.svc.cfg["train"]),
                )
        cb = cfg["classifier"].get("backend", backend)
        self.clf = Classifier(cfg["classifier"], ov_dev(cb), cb) if m["classify"] else None
        if self.clf and ov_dev(cb) == "intel:cpu" and th.get("classifier"):
            limit_openvino_threads(
                self.clf.model, self.clf.weights, th["classifier"], self.clf.imgsz
            )
        self.backend = {"detector": backend, "classifier": cb if self.clf else None}
        # warm-up (2026-12-08): the first detection in a process took ~4 s (numba compiling ensemble_boxes nms on
        # the first non-empty fusion), which left the first video with almost no keyframes (tree count stuck at 0);
        # pay it here while the page shows "loading"
        from detection.inference.fusion import fuse

        self.detect(np.random.default_rng(0).integers(0, 256, (1080, 1920, 3), dtype=np.uint8))
        fuse([[[0, 0, 10, 10], [1, 1, 11, 11]]], [[0.9, 0.8]], 100, 100, "nms", 0.3)

    def detect(self, rgb: np.ndarray) -> dict:
        m = self.cfg["modes"][self.mode]
        dw = m.get("detect_width")
        s = dw / rgb.shape[1] if dw and dw < rgb.shape[1] else 1.0
        s_win = s * self.src_scale  # tile window relative to the source video (Full HD copy = same tiles as 4K)
        if s == 1.0 and s_win == 1.0:
            return self.svc.count(rgb)
        spec = self.svc.profile_spec
        if (
            m.get("scale_window") and spec
        ):
            self.svc.profile_spec = {
                **spec,
                "cut": round(spec.get("cut", spec["size"]) * s_win),
            }
        try:
            r = self.svc.count(
                rgb if s == 1.0 else cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            )
        finally:
            self.svc.profile_spec = spec
        r["boxes"] = (np.asarray(r["boxes"], np.float64).reshape(-1, 4) / s).tolist()
        return r

    def _tracker(self):
        """tracker.type: botsort (default; camera motion from the pipeline GMC is given to the tracker) or
        bytetrack (same association without camera-motion compensation; used to compare trackers)."""
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace

        kind = self.cfg["tracker"].get("type", "botsort")
        t = {
            k: v
            for k, v in self.cfg["tracker"].items()
            if k not in ("type", "min_track_frames", "gmc_downscale", "edge_single")
        }
        thr = self.svc.score_thr
        args = IterableSimpleNamespace(
            tracker_type=kind, track_high_thresh=thr, new_track_thresh=thr, model="auto", **t
        )
        if kind == "bytetrack":
            return BYTETracker(args)
        if kind != "botsort":
            raise ValueError(f"tracker.type must be botsort or bytetrack, got {kind}")
        tr = BOTSORT(args)
        tr.gmc = _GivenMotion()
        return tr

    def run(
        self,
        video: Path,
        out_dir: Path,
        every_n: int = 1,
        save_video: bool = True,
        on_frame: Callable[[np.ndarray, dict], None] | None = None,
        stop: Callable[[], bool] | None = None,
        max_frames: int | None = None,
        realtime: bool = False,
        pause: Callable[[], bool] | None = None,
    ) -> dict:
        from ultralytics.trackers.utils.gmc import GMC

        source = Path(video)
        t_prep = time.perf_counter()
        video, self.src_scale = prepare_input(source, self.cfg)
        prep_s = time.perf_counter() - t_prep
        if self.clf:  # minimum crop side is in source pixels
            self.clf.min_side = self.cfg["classifier"]["min_side"] * self.src_scale
        th_cfg = self.cfg.get("realtime_threads") or {}
        if realtime:
            cv2.setNumThreads(th_cfg.get("opencv", 2))
            cap = cv2.VideoCapture(
                str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, th_cfg.get("decode", 2)]
            )
        else:
            cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open {video}")
        fps_in, n_total = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        every_n = 1 if realtime else every_n
        out_dir.mkdir(parents=True, exist_ok=True)
        kf, tc = self.cfg["keyframes"], self.cfg["tracker"]
        min_frames, cap_crops = (
            tc["min_track_frames"],
            (self.cfg["classifier"]["max_crops_per_track"] if self.clf else 0),
        )
        tracker, gmc = (
            self._tracker(),
            GMC(method=tc["gmc_method"], downscale=max(1, round(tc.get("gmc_downscale", 4) * self.src_scale))),
        )
        stop, pause, paused_s = stop or (lambda: False), pause or (lambda: False), [0.0]
        lock = threading.Lock()
        self.seen, self.p_sum, self.p_n, asked = (
            defaultdict(int),
            defaultdict(float),
            defaultdict(int),
            defaultdict(int),
        )
        rows, cls_rows, timing = [], [], defaultdict(list)
        self.edge_ok, edge_cfg = set(), tc.get("edge_single")

        frames_q: queue.Queue = queue.Queue(maxsize=1 if realtime else 8)
        draw_q: queue.Queue = queue.Queue(maxsize=8)
        cls_q: queue.Queue = queue.Queue(maxsize=4)
        det_in: queue.Queue = queue.Queue(maxsize=1)
        det_out: queue.Queue = queue.Queue(maxsize=1)

        def put_latest(item):
            while True:
                try:
                    frames_q.put_nowait(item)
                    return
                except queue.Full:
                    try:
                        frames_q.get_nowait()
                    except queue.Empty:
                        pass

        def reader():
            k, n_read, t0 = 0, 0, time.perf_counter()
            while not stop() and not (max_frames and n_read >= max_frames):
                if pause():
                    t = time.perf_counter()
                    time.sleep(0.05)
                    dt = time.perf_counter() - t
                    t0 += dt
                    paused_s[0] += dt
                    continue
                if realtime:
                    late = int((time.perf_counter() - t0) * fps_in) - k
                    if late > 0:
                        # drop the frames already late, then still read the next one, so a video whose decoding
                        # is slower than its frame rate keeps moving instead of only grabbing
                        if not all(cap.grab() for _ in range(late)):
                            break
                        k += late
                    else:
                        time.sleep(max(0.0, k / fps_in - (time.perf_counter() - t0)))
                k += 1
                if (k - 1) % every_n:
                    if not cap.grab():
                        break
                    continue
                ok, bgr = cap.read()
                if not ok:
                    break
                n_read += 1
                put_latest((k, bgr)) if realtime else frames_q.put((k, bgr))
            frames_q.put(_END)

        def detector():
            while (job := det_in.get()) is not _END:
                k, rgb = job
                t0 = time.perf_counter()
                r = self.detect(rgb)
                timing["detect_ms"].append((time.perf_counter() - t0) * 1e3)
                det_out.put((k, rgb, r))

        def classifier():
            while (job := cls_q.get()) is not _END:
                k, rgb, boxes, tids = job
                t0 = time.perf_counter()
                for tid, p in zip(tids, self.clf.probs(rgb, boxes)):
                    if p is not None:
                        with lock:
                            self.p_sum[tid] += p
                            self.p_n[tid] += 1
                        cls_rows.append([k, tid, round(p, 4)])
                timing["classify_ms_per_job"].append((time.perf_counter() - t0) * 1e3)

        writer_box = {}

        def writer():
            last_k = None
            while (item := draw_q.get()) is not _END:
                k, bgr, boxes, ids, stats, confs = item
                f = (self.cfg.get("save_max_side") or 10**9) / max(bgr.shape[:2])
                if f < 1:
                    bgr, boxes = (
                        cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA),
                        np.asarray(boxes) * f,
                    )
                frame = self._draw(bgr, boxes, ids, stats, lock, confs)
                if save_video:
                    if "w" not in writer_box:
                        writer_box["w"] = cv2.VideoWriter(
                            str(out_dir / "annotated.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps_in / every_n,
                            (frame.shape[1], frame.shape[0]),
                        )
                    for _ in range(1 if last_k is None else max(1, (k - last_k) // every_n)):
                        writer_box["w"].write(frame)
                last_k = k
                if on_frame:
                    on_frame(frame, stats)

        workers = [reader, writer, detector] + ([classifier] if self.clf else [])
        threads = [threading.Thread(target=f, daemon=True) for f in workers]
        for th in threads:
            th.start()

        acc, kf_boxes, ids, scores = np.eye(3), np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
        k, k_kf, pending, n_proc, n_kf, t_start, fallback_side = (
            0,
            None,
            None,
            0,
            0,
            time.perf_counter(),
            None,
        )

        def track(got):
            nonlocal kf_boxes, ids, scores, acc, k_kf, pending, n_kf
            k_det, rgb, r = got
            if hasattr(tracker, "gmc"):  # BoT-SORT only; ByteTrack has no camera-motion step
                tracker.gmc.H = pending["M"][:2].copy()
            tr = tracker.update(
                _Dets(np.asarray(r["boxes"]), np.asarray(r["scores"])), rgb
            ).reshape(-1, 8)
            kf_boxes, ids, scores = tr[:, :4].astype(np.float64), tr[:, 4].astype(int), tr[:, 5]
            acc, k_kf, pending, n_kf = pending["acc"], k_det, None, n_kf + 1
            if edge_cfg and len(ids):
                # rule for trees leaving the frame before the next keyframe: a track seen on one keyframe
                # only is still counted if its box touches the frame edge, is not small and has a high score
                h, w = rgb.shape[:2]
                side = np.sqrt(np.prod(np.clip(kf_boxes[:, 2:] - kf_boxes[:, :2], 0, None), 1))
                m = edge_cfg["edge_px"]
                at_edge = (kf_boxes[:, 0] <= m) | (kf_boxes[:, 1] <= m) | (kf_boxes[:, 2] >= w - m) | (
                    kf_boxes[:, 3] >= h - m
                )
                if not edge_cfg.get("require_edge", True):
                    at_edge[:] = True  # user 2026-12-08: every shown box counts, edge or not
                big = side >= edge_cfg["min_size_ratio"] * np.median(side)
                with lock:
                    self.edge_ok.update(ids[at_edge & big & (scores >= edge_cfg["min_score"])].tolist())
            todo = []
            for i, tid in enumerate(ids):
                self.seen[tid] += 1
                if asked[tid] < cap_crops:
                    asked[tid] += 1
                    todo.append(i)
            if todo:
                cls_q.put((k_det, rgb, kf_boxes[todo], ids[todo]))

        def frame_item(k, bgr, got):
            boxes = warp_boxes(kf_boxes, acc[:2])
            for (x1, y1, x2, y2), tid, sc in zip(boxes, ids, scores):
                rows.append(
                    [k, tid, *np.round([x1, y1, x2, y2], 1), round(float(sc), 4), int(bool(got))]
                )
            stats = {
                "frame": k,
                "frames_total": n_total,
                "in_frame": len(ids),
                "keyframes": n_kf,
                "trees": sum(self._counted(t, min_frames) for t in list(self.seen)),
                "fps": n_proc / max(1e-6, time.perf_counter() - t_start - paused_s[0]),
                "keyframe": bool(got),
                "skipped": k - n_proc * every_n,
            }
            if self.clf:
                stats["labels"] = self._label_counts(min_frames, lock)
            return k, bgr, boxes, ids, stats, scores.copy()

        held = None
        while (item := frames_q.get()) is not _END:
            k, bgr = item
            t0 = time.perf_counter()
            h3 = np.vstack(
                [gmc.apply(bgr), [0, 0, 1]]
            )
            acc = h3 @ acc
            if pending:
                pending["acc"] = h3 @ pending["acc"]
            timing["gmc_ms"].append((time.perf_counter() - t0) * 1e3)
            if fallback_side is None:
                fallback_side = 0.1 * min(bgr.shape[:2])
            if (
                pending is None and bgr[::16, ::16].std() > 2
            ):
                side = (
                    float(np.median(np.sqrt(np.prod(kf_boxes[:, 2:] - kf_boxes[:, :2], 1))))
                    if len(kf_boxes)
                    else fallback_side
                )
                ctr = (
                    (kf_boxes[:, :2] + kf_boxes[:, 2:]) / 2
                    if len(kf_boxes)
                    else np.array([[bgr.shape[1] / 2, bgr.shape[0] / 2]])
                )
                shift = float(
                    np.mean(np.linalg.norm(ctr @ acc[:2, :2].T + acc[:2, 2] - ctr, axis=1))
                )
                since = 10**9 if k_kf is None else k - k_kf
                if since >= kf["min_interval"] and (
                    since >= kf["max_interval"] or shift >= kf["max_shift"] * side
                ):
                    det_in.put(
                        (k, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    )
                    pending = {"M": acc.copy(), "acc": np.eye(3)}
            got = None
            if pending:
                try:
                    got = det_out.get(block=not realtime)
                except queue.Empty:
                    pass
            if got:
                track(got)
            n_proc += 1
            if held:
                draw_q.put(held)
            held = frame_item(k, bgr, got)

        if pending:
            track(det_out.get())
        if held and k_kf != held[0] and not stop() and held[1][::16, ::16].std() > 2:
            # last frame: one more detection so trees first seen at the previous keyframe are confirmed
            k, bgr = held[0], held[1]
            pending = {"M": acc.copy(), "acc": np.eye(3)}
            det_in.put((k, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            track(det_out.get())
            while rows and rows[-1][0] == k:
                rows.pop()
            held = frame_item(k, bgr, True)
        if held:
            draw_q.put(held)
        det_in.put(_END)
        if self.clf:
            cls_q.put(_END)
        draw_q.put(_END)
        for th in threads:
            th.join()
        cap.release()
        if "w" in writer_box:
            writer_box["w"].release()
        secs = time.perf_counter() - t_start - paused_s[0]
        s = self._save(
            video,
            out_dir,
            rows,
            cls_rows,
            timing,
            min_frames,
            n_total,
            n_proc,
            n_kf,
            secs,
            every_n,
            lock,
        )
        s["realtime"] = realtime
        s["input"] = {"source": str(source), "read": str(video), "scale": round(self.src_scale, 4),
                      "prepare_s": round(prep_s, 1)}
        s["frames_skipped_realtime"] = (k - n_proc) if realtime and n_proc else 0
        (out_dir / "summary.json").write_text(
            json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return s

    def _label_of(self, tid) -> str:
        return self.clf.label(self.p_sum[tid] / self.p_n[tid]) if self.clf and self.p_n[tid] else ""

    def _counted(self, tid, min_frames) -> bool:
        """A track counts as a tree if seen on >= min_frames keyframes, or on one keyframe at the frame edge
        (tracker.edge_single)."""
        v = self.seen[tid]
        return v >= min_frames or (v >= 1 and tid in getattr(self, "edge_ok", ()))

    def _label_counts(self, min_frames, lock) -> dict:
        c = defaultdict(int)
        with lock:
            for tid in list(self.seen):
                if self._counted(tid, min_frames):
                    c[self._label_of(tid) or "Chưa phân loại"] += 1
        return dict(c)

    def _draw(self, bgr, boxes, ids, stats, lock, confs=None) -> np.ndarray:
        """confs: detector score of each track at its last keyframe (shown after the track id)."""
        lw = max(2, round(max(bgr.shape[:2]) / 600))
        confs = [None] * len(ids) if confs is None else confs
        for (x1, y1, x2, y2), tid, conf in zip(np.asarray(boxes).astype(int), ids, confs):
            with lock:
                lab = self._label_of(tid)
            col = self.clf.colors.get(lab, COLORS["none"]) if self.clf else COLORS["track"]
            cv2.rectangle(bgr, (x1, y1), (x2, y2), col, lw)
            cv2.putText(
                bgr,
                _ascii(f"{tid}{'' if conf is None else f' {conf:.2f}'} {lab}".strip()),
                (x1, max(0, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                lw / 3,
                col,
                lw,
            )
        text = (
            f"{self.mode} | frame {stats['frame']} | {'DETECT' if stats['keyframe'] else 'track'} | "
            f"in frame {stats['in_frame']} | trees (tracks) {stats['trees']}"
        )
        if "labels" in stats:
            text += " | " + ", ".join(f"{a} {b}" for a, b in sorted(stats["labels"].items()))
        cv2.putText(
            bgr,
            _ascii(text),
            (10, 20 * lw),
            cv2.FONT_HERSHEY_SIMPLEX,
            lw / 2.5,
            (255, 255, 255),
            lw,
        )
        return bgr

    def _save(
        self,
        video,
        out_dir,
        rows,
        cls_rows,
        timing,
        min_frames,
        n_total,
        n_proc,
        n_kf,
        secs,
        every_n,
        lock,
    ) -> dict:
        def write(name, header, data):
            with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(header)
                w.writerows(data)

        write(
            "tracks.csv", ["frame", "track_id", "x1", "y1", "x2", "y2", "score", "keyframe"], rows
        )
        per_track = [
            [
                tid,
                v,
                self.p_n[tid],
                round(self.p_sum[tid] / self.p_n[tid], 4) if self.p_n[tid] else "",
                self._label_of(tid),
                int(tid in self.edge_ok),
                int(self._counted(tid, min_frames)),
            ]
            for tid, v in sorted(self.seen.items())
        ]
        pos = self.clf.classes[self.clf.pos] if self.clf else "pos"
        write(
            "trees.csv",
            ["track_id", "keyframes_seen", "crops_classified", f"p_{pos}_mean", "label", "edge_single", "counted"],
            per_track,
        )
        if self.clf:
            write("classifications.csv", ["frame", "track_id", f"p_{pos}"], cls_rows)
        mean = lambda v: round(float(np.mean(v)), 1) if v else None
        s = {
            "video": str(video),
            "mode": self.mode,
            "backend": self.backend,
            "device": self.cfg.get("device") or "auto",
            "frames_total": n_total,
            "frames_processed": n_proc,
            "every_n": every_n,
            "keyframes_detected": n_kf,
            "keyframe_ratio": round(n_kf / n_proc, 3) if n_proc else None,
            "seconds": round(secs, 1),
            "processed_fps_incl_io": round(n_proc / secs, 3) if secs else None,
            "ms_mean": {k: mean(v) for k, v in timing.items()},
            "detector": {
                "run": str(self.svc.run_dir),
                "weights": str(self.svc.checkpoint),
                "profile": self.svc.profile,
                "metrics": str(self.svc.metrics_file),
                "postprocess": {
                    "method": self.svc.method,
                    "iou": self.svc.iou,
                    "score_thr": self.svc.score_thr,
                },
            },
            "keyframes": self.cfg["keyframes"],
            "tracker": {"type": "botsort", **self.cfg["tracker"]},
            "trees_tracked": sum(self._counted(t, min_frames) for t in self.seen),
            "trees_counted_by_edge_rule": sum(
                self.seen[t] < min_frames and self._counted(t, min_frames) for t in self.seen
            ),
            "tracks_all": len(self.seen),
            "note": "tree count = BoT-SORT tracks seen on >= min_track_frames keyframes, plus tracks seen once "
            "at the frame edge (tracker.edge_single); not validated (no tracking GT)",
        }
        if self.clf:
            s["classifier"] = {
                "run": str(self.clf.run),
                "weights": str(self.clf.weights),
                "positive": self.clf.classes[self.clf.pos],
                "display": self.clf.names,
                "threshold": self.clf.thr,
                "max_crops_per_track": self.cfg["classifier"]["max_crops_per_track"],
                "crops": "predicted boxes",
                "note": "trained on leaf photos; crown-crop labels not validated",
            }
            s["labels"] = self._label_counts(min_frames, lock)
        (out_dir / "summary.json").write_text(
            json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return s
