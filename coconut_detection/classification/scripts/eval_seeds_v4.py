import argparse, glob, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project

enter_project()
import numpy as np, pandas as pd, yaml
from classification.evaluation.fair import ece, metrics  # noqa: F401  (shared with the Kaggle-side scoring)
from classification.evaluation.metrics import select_threshold

SPLITS = ("val", "test")


def predict_yolo(run, files, imgsz):
    from ultralytics import YOLO

    m = YOLO(str(Path(run) / "ultralytics" / "weights" / "last.pt"))
    h = [i for i, n in m.names.items() if n == "healthy"][0]
    return np.array(
        [
            float(r.probs.data[h])
            for i in range(0, len(files), 8)
            for r in m.predict(files[i : i + 8], imgsz=imgsz, device="cpu", verbose=False)
        ]
    )


def predict_tv(run, files, imgsz, chunk=4):
    import torch
    from PIL import Image
    from classification.models.convnext import build
    from classification.preprocessing.images import input_transform

    cfg = yaml.safe_load(open(Path(run) / "config.yaml", encoding="utf-8"))
    ck = torch.load(Path(run) / "final.pt", map_location="cpu", weights_only=False)
    classes = ck["classes"]
    m = build(len(classes), False, cfg["model"].get("arch", "convnext_tiny"))
    m.load_state_dict(ck["model"])
    m.eval()
    tf = input_transform({"image_size": imgsz})
    h = classes.index("healthy")
    out = []
    with torch.no_grad():
        for i in range(0, len(files), chunk):
            x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[i : i + chunk]])
            out += m(x).float().softmax(1)[:, h].tolist()
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--data", default="data/leaf_v4/sq1024_from_orig")
    ap.add_argument("--out", default="outputs/analysis/cls_v4_seeds")
    ap.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        help="add train to check over-fitting (threshold still from val)",
    )
    ap.add_argument(
        "--chunk",
        type=int,
        default=4,
        help="images per forward pass of a torchvision model (lower = less RAM)",
    )
    a = ap.parse_args()
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    global SPLITS
    SPLITS = tuple(a.splits)
    runs = sorted(r for g in a.runs for r in glob.glob(g))
    items = {
        s: [
            (str(p), c)
            for c in ("diseased", "healthy")
            for p in sorted((Path(a.data) / s / c).iterdir())
        ]
        for s in SPLITS
    }
    pf = out / "probs.csv"
    old = pd.read_csv(pf) if pf.exists() else pd.DataFrame()
    rows, probs = [], [old] if len(old) else []
    for run in runs:
        seed = int(Path(run).name.rsplit("_s", 1)[1])
        yolo = (Path(run) / "ultralytics").is_dir()
        P = {}
        for s in SPLITS:
            have = old[(old.seed == seed) & (old.split == s)] if len(old) else old
            if len(have) == len(items[s]):
                P[s] = have.p_healthy.values
                continue
            fl = [f for f, _ in items[s]]
            pc = Path(run) / "predictions.csv"
            if pc.exists():
                g = pd.read_csv(pc).query("split == @s").set_index("file")
                P[s] = g.loc[[Path(f).name for f in fl], "p_healthy"].to_numpy()
                if list(g.loc[[Path(f).name for f in fl], "label"]) != [c for _, c in items[s]]:
                    raise SystemExit(f"{pc}: labels differ from {a.data}/{s}")
            else:
                P[s] = predict_yolo(run, fl, a.imgsz) if yolo else predict_tv(run, fl, a.imgsz, a.chunk)
            probs.append(
                pd.DataFrame(
                    dict(
                        seed=seed,
                        split=s,
                        file=[Path(f).name for f in fl],
                        label=[c for _, c in items[s]],
                        p_healthy=P[s],
                    )
                )
            )
            print(f"{a.name} s{seed} {s} predicted", flush=True)
        yv = np.array([c == "healthy" for _, c in items["val"]]).astype(int)
        t = select_threshold(yv, np.c_[1 - P["val"], P["val"]], 1)["threshold"]
        for s in SPLITS:
            y = np.array([c == "healthy" for _, c in items[s]]).astype(int)
            for rule, thr in (("0.5", 0.5), ("val_thr", t)):
                rows.append(
                    dict(
                        model=a.name,
                        seed=seed,
                        split=s,
                        rule=rule,
                        thr=round(thr, 3),
                        **metrics(y, P[s], thr),
                    )
                )
    pd.concat(probs).drop_duplicates(["seed", "split", "file"], keep="last").to_csv(pf, index=False)
    d = pd.DataFrame(rows)
    d.round(4).to_csv(out / "per_seed.csv", index=False)
    num = [c for c in d.columns if c not in ("model", "seed", "split", "rule")]
    g = d.groupby(["model", "split", "rule"])[num]
    summ = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    summ.insert(0, "n_seeds", d.groupby(["model", "split", "rule"]).size())
    summ.to_csv(out / "summary.csv")
    pd.set_option("display.width", 250)
    print(
        d[
            [
                "seed",
                "split",
                "rule",
                "thr",
                "macro_F1",
                "F1_h",
                "P_h",
                "R_h",
                "F1_d",
                "kappa",
                "MCC",
                "ROC_AUC",
                "PR_AUC_h", "PR_AUC_d",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        summ[
            [
                "n_seeds",
                "thr",
                "macro_F1",
                "F1_h",
                "P_h",
                "R_h",
                "F1_d",
                "kappa",
                "MCC",
                "ROC_AUC",
                "PR_AUC_h", "PR_AUC_d",
                "Brier",
            ]
        ].to_string()
    )


if __name__ == "__main__":
    main()
