import argparse
import json
import queue
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # noqa: E402
from shared.entry import enter_project  # noqa: E402

enter_project()

from shared.config import load_config, resolve_path  # noqa: E402

CONFIG = "detection/configs/deployment/video_pipeline.yaml"


def out_dir_for(cfg: dict, video: Path, mode: str) -> Path:
    return resolve_path(cfg["out_dir"]) / f"{video.stem}_{mode}"


def run_cli(cfg: dict, a) -> None:
    from detection.deployment.video_pipeline import VideoPipeline

    video = Path(a.source)

    def on_frame(_, s):
        print(
            f"\rframe {s['frame']}/{s['frames_total']}  detections {s['keyframes']}  in frame {s['in_frame']}  trees {s['trees']}  "
            f"{s['fps']:.2f} fps",
            end="",
            flush=True,
        )

    s = VideoPipeline(cfg, a.mode).run(
        video,
        out_dir_for(cfg, video, a.mode),
        a.every_n,
        not a.no_video,
        on_frame,
        max_frames=a.max_frames,
        realtime=cfg["realtime"],
    )
    print("\n" + json.dumps(s, indent=2, ensure_ascii=False))


class App:
    def __init__(self, cfg: dict):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.cfg, self.pipes, self.q = tk, cfg, {}, queue.Queue(maxsize=1)
        self.stop_flag, self.pause_flag, self.worker = threading.Event(), threading.Event(), None
        self.root = root = tk.Tk()
        root.title("Coconut UAV - detect / track / classify")
        bar = ttk.Frame(root, padding=6)
        bar.pack(fill="x")
        self.folder = tk.StringVar(value=str(resolve_path(cfg["video_dir"])))
        ttk.Button(bar, text="Chon thu muc...", command=self.pick_folder).pack(side="left")
        ttk.Label(bar, textvariable=self.folder).pack(side="left", padx=6)

        mid = ttk.Frame(root, padding=6)
        mid.pack(fill="x")
        self.videos = tk.Listbox(mid, height=6, width=60, exportselection=False)
        self.videos.pack(side="left")
        opts = ttk.Frame(mid, padding=(12, 0))
        opts.pack(side="left", fill="y")
        self.mode = tk.StringVar(value="far")
        ttk.Label(opts, text="Che do:").pack(anchor="w")
        for key, m in cfg["modes"].items():
            ttk.Radiobutton(opts, text=m["label"], value=key, variable=self.mode).pack(anchor="w")
        row = ttk.Frame(opts)
        row.pack(anchor="w", pady=4)
        ttk.Label(row, text="Xu ly 1 / n khung, n =").pack(side="left")
        self.every_n = tk.IntVar(value=cfg["every_n"])
        ttk.Spinbox(row, from_=1, to=100, width=5, textvariable=self.every_n).pack(side="left")
        self.save_video = tk.BooleanVar(value=cfg["save_video"])
        ttk.Checkbutton(opts, text="Luu video ket qua", variable=self.save_video).pack(anchor="w")
        self.realtime = tk.BooleanVar(value=cfg["realtime"])
        ttk.Checkbutton(opts, text="Chay theo toc do video", variable=self.realtime).pack(
            anchor="w"
        )
        btns = ttk.Frame(opts)
        btns.pack(anchor="w", pady=4)
        ttk.Button(btns, text="Chay / Tiep tuc", command=self.start).pack(side="left")
        ttk.Button(btns, text="Tam dung", command=self.pause).pack(side="left", padx=4)
        ttk.Button(btns, text="Dung han (luu ket qua)", command=self.stop).pack(side="left")

        self.status = tk.StringVar(value="Chon video va che do, roi bam Chay.")
        ttk.Label(root, textvariable=self.status, padding=6).pack(fill="x")
        self.view = ttk.Label(root)
        self.view.pack()
        self.list_videos()
        root.after(50, self.poll)

    def pick_folder(self):
        from tkinter import filedialog

        d = filedialog.askdirectory(initialdir=self.folder.get())
        if d:
            self.folder.set(d)
            self.list_videos()

    def list_videos(self):
        self.files = sorted(Path(self.folder.get()).glob("*.mp4"))
        self.videos.delete(0, "end")
        for f in self.files:
            self.videos.insert("end", f.name)
        if self.files:
            self.videos.selection_set(0)

    def pause(self):
        if self.worker and self.worker.is_alive():
            self.pause_flag.set()
            self.status.set(self.status.get() + " | TAM DUNG - bam Chay / Tiep tuc")

    def stop(self):
        self.pause_flag.clear()
        self.stop_flag.set()

    def start(self):
        if self.worker and self.worker.is_alive():
            self.pause_flag.clear()
            return
        sel = self.videos.curselection()
        if not sel:
            self.status.set("Chua chon video.")
            return
        video, mode = self.files[sel[0]], self.mode.get()
        self.stop_flag.clear()
        self.pause_flag.clear()
        self.status.set(f"Dang nap mo hinh ({mode})...")
        self.worker = threading.Thread(
            target=self.work,
            args=(
                video,
                mode,
                max(1, self.every_n.get()),
                self.save_video.get(),
                self.realtime.get(),
            ),
            daemon=True,
        )
        self.worker.start()

    def work(self, video: Path, mode: str, every_n: int, save_video: bool, realtime: bool):
        try:
            from detection.deployment.video_pipeline import VideoPipeline

            if mode not in self.pipes:
                self.pipes[mode] = VideoPipeline(self.cfg, mode)
            out = out_dir_for(self.cfg, video, mode)
            s = self.pipes[mode].run(
                video,
                out,
                every_n,
                save_video,
                self.push,
                self.stop_flag.is_set,
                realtime=realtime,
                pause=self.pause_flag.is_set,
            )
            msg = (
                f"Xong: {s['trees_tracked']} cay (track)"
                + (f", nhan {s['labels']}" if "labels" in s else "")
                + f". Ket qua: {out}"
            )
        except Exception as e:  # noqa: BLE001 - show the error in the window
            msg = f"Loi: {e}"
        self.q.put(("done", msg))

    def push(self, frame, stats):
        import cv2

        f = 1100 / max(frame.shape[1], 1100 * frame.shape[0] / 650)
        frame = (
            cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_LINEAR) if f < 1 else frame
        )
        try:
            self.q.get_nowait()
        except queue.Empty:
            pass
        self.q.put(("frame", (frame, stats)))

    def poll(self):
        try:
            kind, data = self.q.get_nowait()
        except queue.Empty:
            kind = None
        if kind == "frame":
            from PIL import Image, ImageTk

            frame, s = data
            img = Image.fromarray(frame[:, :, ::-1])
            self.photo = ImageTk.PhotoImage(img)
            self.view.configure(image=self.photo)
            txt = (
                f"Khung {s['frame']}/{s['frames_total']} | detect {s['keyframes']} lan | trong khung {s['in_frame']} | "
                f"so cay (track) {s['trees']} | {s['fps']:.2f} fps"
            )
            if "labels" in s:
                txt += f" | {s['labels']}"
            self.status.set(txt)
        elif kind == "done":
            self.status.set(data)
        self.root.after(30, self.poll)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--source", help="mp4 file; without it the window opens")
    ap.add_argument("--mode", default="far", help="key of modes in the config (far / near)")
    ap.add_argument("--every_n", type=int, default=None)
    ap.add_argument(
        "--max_frames", type=int, default=None, help="stop after this many processed frames"
    )
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--device", default=None, help="cpu | cuda (default: device in the config)")
    ap.add_argument(
        "--realtime",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="--realtime: play at the video's frame rate; --no-realtime: every frame (default: config)",
    )
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["device"] = a.device or cfg.get("device")
    if a.realtime is not None:
        cfg["realtime"] = a.realtime
    if a.source:
        a.every_n = a.every_n or cfg["every_n"]
        a.no_video = a.no_video or not cfg["save_video"]
        run_cli(cfg, a)
    else:
        App(cfg).root.mainloop()


if __name__ == "__main__":
    main()
