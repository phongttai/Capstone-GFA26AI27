import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project  # noqa: E402

enter_project()
import csv  # noqa: E402

from ultralytics import YOLO  # noqa: E402

from classification.evaluation.fair import score_run  # noqa: E402


def probs(model, files, imgsz, device, batch=32):
    h = [i for i, n in model.names.items() if n == "healthy"][0]
    return [
        float(r.probs.data[h])
        for i in range(0, len(files), batch)
        for r in model.predict(files[i : i + batch], imgsz=imgsz, device=device, verbose=False)
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folders with ultralytics/weights/epoch*.pt")
    ap.add_argument("--data", required=True, help="leaf root with val/ and test/ (<split>/<class>/<image>)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    items = {
        s: [(str(p), c) for c in ("diseased", "healthy") for p in sorted((Path(a.data) / s / c).iterdir())]
        for s in ("val", "test")
    }
    for run in map(Path, a.runs):
        w = run / "ultralytics" / "weights"
        eps = sorted(int(p.stem[5:]) for p in w.glob("epoch*.pt"))
        od = Path(a.out) / run.name
        pd_ = od / "phase1_full_finetune"
        pd_.mkdir(parents=True, exist_ok=True)
        if (run / "config.yaml").exists():
            shutil.copy(run / "config.yaml", od / "config.yaml")
        rows = {s: [] for s in items}
        for k in eps:
            m = YOLO(str(w / f"epoch{k}.pt"))
            for s, it in items.items():
                rows[s].append([k + 1, *probs(m, [f for f, _ in it], a.imgsz, a.device)])
            print(f"{run.name} epoch {k + 1} done", flush=True)
        for s, it in items.items():
            with open(pd_ / f"{s}_probs_epochs.csv", "w", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh)
                wr.writerow(["epoch", *[Path(f).name for f, _ in it]])
                wr.writerows([[r[0], *[f"{v:.6g}" for v in r[1:]]] for r in rows[s]])
        m = YOLO(str(w / "last.pt"))
        with open(od / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["split", "file", "label", "p_diseased", "p_healthy"])
            for s, it in items.items():
                for (f, c), p in zip(it, probs(m, [f for f, _ in it], a.imgsz, a.device)):
                    wr.writerow([s, Path(f).name, c, f"{1 - p:.6g}", f"{p:.6g}"])
        score_run(od)
        print(f"{run.name}: scored {len(eps)} epochs + last.pt -> {od}", flush=True)


if __name__ == "__main__":
    main()
