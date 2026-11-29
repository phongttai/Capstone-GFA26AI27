import argparse, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.entry import enter_project

enter_project()
import numpy as np, pandas as pd

RUN = Path(
    "outputs/kaggle/cls_p_yolo26n_v4_r1024_1st_noes_lr001/outputs/runs/20261128-145725_cls_p_yolo26n_v4_r1024_1st_noes_lr001_s0"
)
SQ = Path("data/leaf_v4/sq1024_from_orig")
ORIG = Path("D:/KLTN/Leaf/data_v4/data_v4/data_v4")
VALP = Path("outputs/analysis/cls_v4_fixed_noes/s0_r1024_lr0.001_epochs_val_probs.csv")
EPOCHS = [1, 3, 5, 10, 20, 30, 40, 50]
W = RUN / "ultralytics" / "weights"


def files(split):
    return [(p, c) for c in ("diseased", "healthy") for p in sorted((SQ / split / c).iterdir())]


def ckpt(ep):
    return W / ("last.pt" if ep == 50 else f"epoch{ep - 1}.pt")


def trainprobs(out, chunk):
    from ultralytics import YOLO

    fs = files("train")
    for ep in EPOCHS:
        f = out / f"train_probs_ep{ep}.csv"
        if f.exists():
            continue
        m = YOLO(str(ckpt(ep)))
        h = [i for i, n in m.names.items() if n == "healthy"][0]
        p = [
            float(r.probs.data[h])
            for i in range(0, len(fs), chunk)
            for r in m.predict(
                [str(x) for x, _ in fs[i : i + chunk]], imgsz=1024, device="cpu", verbose=False
            )
        ]
        pd.DataFrame(
            {"file": [x.name for x, _ in fs], "label": [c for _, c in fs], "p_healthy": p}
        ).to_csv(f, index=False)
        print("train epoch", ep, "done", flush=True)
        del m


def feats(out, chunk):
    import torch
    from PIL import Image
    from ultralytics import YOLO

    f = out / "feats_last.npz"
    if f.exists():
        return
    m = YOLO(str(W / "last.pt")).model.float().eval()
    head = m.model[-1]
    store = {}
    head.linear.register_forward_hook(lambda mod, i, o: store.update(z=i[0].detach()))
    names, F = [], []
    for split in ("train", "val"):
        fs = files(split)
        for i in range(0, len(fs), chunk):
            x = (
                torch.stack(
                    [
                        torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1)
                        for p, _ in fs[i : i + chunk]
                    ]
                ).float()
                / 255
            )
            with torch.no_grad():
                m(x)
            F.append(store["z"].numpy())
            names += [f"{split}/{c}/{p.name}" for p, c in fs[i : i + chunk]]
    np.savez(f, F=np.concatenate(F), names=np.array(names))
    print("feats done", flush=True)


def meta(out):
    from PIL import Image, ExifTags

    f = out / "meta.csv"
    if f.exists():
        return
    tag = {v: k for k, v in ExifTags.TAGS.items()}
    rows = []
    for split in ("train", "val"):
        for c in ("diseased", "healthy"):
            for p in sorted((ORIG / split / c).iterdir()):
                with Image.open(p) as im:
                    ex = im.getexif()
                    W_, H_ = im.size
                    o = ex.get(tag["Orientation"], 1)
                    if o in (6, 8):
                        W_, H_ = H_, W_
                    rows.append(
                        dict(
                            split=split,
                            label=c,
                            file=p.name,
                            W=W_,
                            H=H_,
                            aspect=round(W_ / H_, 3),
                            make=str(ex.get(tag["Make"], "")).strip(),
                            model=str(ex.get(tag["Model"], "")).strip(),
                            source="rf" if p.name.startswith("rf_") else "old",
                            id=int(re.findall(r"\d+", p.stem)[0])
                            if not p.name.startswith("rf_")
                            else -1,
                        )
                    )
    pd.DataFrame(rows).to_csv(f, index=False)
    print("meta done", flush=True)


def fmt(r):
    s = f"{r.W}x{r.H}"
    return s if s in ("4000x3000", "4032x3024", "3264x1840", "1920x1080") else "cropped/other"


def gradcam(out):
    import cv2, torch
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from ultralytics import YOLO

    m = YOLO(str(W / "last.pt")).model.float().eval()
    head = m.model[-1]
    st = {}
    head.conv.register_forward_hook(lambda mod, i, o: st.update(act=o))
    head.linear.register_forward_hook(lambda mod, i, o: st.update(logit=o))
    hi = [i for i, n in m.names.items() if n == "healthy"][0]
    md = pd.read_csv(out / "meta.csv")
    md["fmt"] = md.apply(fmt, axis=1)
    md = md.set_index(["split", "file"])
    vp = pd.read_csv(VALP, index_col=0)["last"]
    vh = [f for f in vp.index if (SQ / "val" / "healthy" / f).exists()]
    wrong_conf = [f for f in vh if vp[f] < 0.05]
    right = [f for f in vh if vp[f] >= 0.5]
    vd4000 = [
        f
        for f in vp.index
        if (SQ / "val" / "diseased" / f).exists() and md.loc[("val", f), "fmt"] == "4000x3000"
    ][:6]
    groups = [
        ("val healthy, SAI tự tin (P<0.05)", "healthy", wrong_conf),
        ("val healthy, ĐÚNG (P>=0.5)", "healthy", right[:12]),
        ("val diseased 4000x3000", "diseased", vd4000),
    ]
    for title, c, fl in groups:
        n = len(fl)
        cols = 6
        rows = (n + cols - 1) // cols
        fig, ax = plt.subplots(rows * 2, cols, figsize=(cols * 2.4, rows * 5))
        ax = np.atleast_2d(ax)
        for k, f in enumerate(fl):
            rgb = np.array(Image.open(SQ / "val" / c / f).convert("RGB"))
            x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255)
            m.zero_grad()
            m(x)
            a, lg = st["act"], st["logit"]
            p = float(lg.softmax(1)[0, hi])
            cls = hi if p >= 0.5 else 1 - hi
            (g,) = torch.autograd.grad(lg[0, cls], a)
            cam = torch.relu((g.mean((2, 3), keepdim=True) * a).sum(1))[0].detach().numpy()
            cam = cv2.resize(cam / (cam.max() + 1e-9), rgb.shape[1::-1])
            heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
            r, cc = (k // cols) * 2, k % cols
            ax[r, cc].imshow(rgb)
            ax[r + 1, cc].imshow(np.uint8(0.55 * rgb + 0.45 * heat))
            ax[r, cc].set_title(f"{f}\n{md.loc[('val', f), 'fmt']}\nP(h)={p:.3f}", fontsize=7)
        for a_ in ax.ravel():
            a_.axis("off")
        fig.suptitle(
            title + " - trên: ảnh vào 1024, dưới: Grad-CAM của lớp được dự đoán", fontsize=10
        )
        fig.tight_layout()
        fig.savefig(
            out
            / f"gradcam_{c}_{'wrongconf' if 'SAI' in title else ('right' if 'ĐÚNG' in title else '4000')}.jpg",
            dpi=110,
        )
        plt.close(fig)
    print("gradcam done", flush=True)


def report(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, f1_score, precision_recall_fscore_support as prf
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    vp = pd.read_csv(VALP, index_col=0)
    yv = (vp.label == "healthy").astype(int).values
    res = pd.read_csv(RUN / "ultralytics" / "results.csv")
    res.columns = [c.strip() for c in res.columns]
    md = pd.read_csv(out / "meta.csv")
    md["fmt"] = md.apply(fmt, axis=1)

    rows = []
    for ep in EPOCHS:
        t = pd.read_csv(out / f"train_probs_ep{ep}.csv")
        yt = (t.label == "healthy").astype(int).values
        for nm, p, y in (("train", t.p_healthy.values, yt), ("val", vp[str(ep)].values, yv)):
            pt = np.where(y == 1, p, 1 - p)
            for k, c in enumerate(("diseased", "healthy")):
                s = y == k
                rows.append(
                    dict(
                        epoch=ep,
                        split=nm,
                        cls=c,
                        median_p_true=np.median(pt[s]),
                        recall=np.mean(pt[s] >= 0.5),
                        mean_conf_when_wrong=(
                            np.mean(np.maximum(p, 1 - p)[s & (pt < 0.5)])
                            if (s & (pt < 0.5)).any()
                            else np.nan
                        ),
                    )
                )
    h1 = pd.DataFrame(rows)
    h1.round(4).to_csv(out / "H1_train_vs_val_per_class.csv", index=False)

    rows = []
    for ep in range(1, 51):
        p = vp[str(ep)].values
        yh = (p >= 0.5).astype(int)
        conf = np.maximum(p, 1 - p)
        pr, rc, f1, _ = prf(yv, yh, labels=[0, 1], zero_division=0)
        rows.append(
            dict(
                epoch=ep,
                train_loss=res.loc[res.epoch == ep, "train/loss"].values[0],
                auc=roc_auc_score(yv, p),
                mean_conf=conf.mean(),
                acc=(yh == yv).mean(),
                f1_diseased=f1[0],
                f1_healthy=f1[1],
                P_dis=pr[0],
                R_dis=rc[0],
                conf_pred_dis=conf[yh == 0].mean(),
                P_dis_actual=pr[0],
            )
        )
    h2 = pd.DataFrame(rows)
    h2.round(4).to_csv(out / "H2_epoch_conf_vs_discrimination.csv", index=False)
    base = dict(P_dis=(yv == 0).mean(), R_dis=1.0)
    base["F1_dis"] = 2 * base["P_dis"] / (1 + base["P_dis"])

    t50 = pd.read_csv(out / "train_probs_ep50.csv")
    vv = (
        vp[["last", "label"]]
        .rename(columns={"last": "p_healthy"})
        .reset_index()
        .rename(columns={"index": "file"})
    )
    vv = vv.rename(columns={vv.columns[0]: "file"})
    vv["split"] = "val"
    t50["split"] = "train"
    allp = pd.concat([t50, vv]).merge(
        md[["split", "file", "fmt", "make", "model", "aspect", "source"]], on=["split", "file"]
    )
    h3 = (
        allp.groupby(["split", "label", "fmt"])
        .agg(
            n=("file", "size"),
            median_p_healthy=("p_healthy", "median"),
            share_called_healthy=("p_healthy", lambda x: (x >= 0.5).mean()),
        )
        .reset_index()
    )
    h3.round(4).to_csv(out / "H3_p_healthy_by_format.csv", index=False)
    cam = md.groupby(["split", "label", "fmt", "make", "model"]).size().rename("n").reset_index()
    cam.to_csv(out / "H3_camera_by_format.csv", index=False)

    z = np.load(out / "feats_last.npz", allow_pickle=True)
    F, nm = z["F"], z["names"]
    key = pd.DataFrame(
        {"split": [n.split("/")[0] for n in nm], "file": [n.split("/")[2] for n in nm]}
    )
    kk = key.merge(md, on=["split", "file"], how="left")
    probe = {}
    sel = (kk.source == "old").values & kk.fmt.isin(["4000x3000", "4032x3024"]).values
    for lab in ("diseased", "healthy", "both"):
        s = sel & ((kk.label == lab).values if lab != "both" else True)
        yfmt = (kk.fmt[s] == "4000x3000").astype(int).values
        if yfmt.sum() >= 5 and (1 - yfmt).sum() >= 5:
            pp = cross_val_predict(
                LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"),
                F[s] / np.linalg.norm(F[s], axis=1, keepdims=True),
                yfmt,
                cv=StratifiedKFold(5, shuffle=True, random_state=0),
                method="predict_proba",
            )[:, 1]
            probe[lab] = dict(
                n_4000=int(yfmt.sum()),
                n_4032=int((1 - yfmt).sum()),
                auc_format_from_features=roc_auc_score(yfmt, pp),
            )
    pd.DataFrame(probe).T.round(3).to_csv(out / "H3_format_probe.csv")

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for c, ls in (("diseased", "-"), ("healthy", "--")):
        for sp, col in (("train", "#1f77b4"), ("val", "#d62728")):
            d = h1[(h1.cls == c) & (h1.split == sp)]
            ax[0].plot(d.epoch, d.recall, ls, color=col, marker="o", ms=4, label=f"{sp} {c}")
    ax[0].set(
        title="H1: recall theo lớp, train vs val (ngưỡng 0.5)",
        xlabel="epoch",
        ylabel="recall",
        ylim=(0, 1.03),
    )
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(h2.epoch, h2.mean_conf, label="độ tự tin TB (val)")
    ax[1].plot(h2.epoch, h2.acc, label="accuracy (val)")
    ax[1].plot(h2.epoch, h2.auc, label="AUC (val, không phụ thuộc ngưỡng)")
    ax[1].plot(h2.epoch, h2.f1_diseased, label="F1 diseased (val)")
    ax[1].axhline(
        base["F1_dis"],
        color="gray",
        ls=":",
        label=f"F1 diseased nếu đoán TẤT CẢ diseased = {base['F1_dis']:.3f}",
    )
    ax[1].set(title="H2: độ tự tin vs khả năng phân biệt", xlabel="epoch", ylim=(0.6, 1.0))
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    vh = allp[allp.split == "val"]
    groups = [
        (l, f)
        for l in ("diseased", "healthy")
        for f in ("4032x3024", "4000x3000", "cropped/other", "1920x1080", "3264x1840")
    ]
    data = [vh[(vh.label == l) & (vh.fmt == f)].p_healthy.values for l, f in groups]
    keep = [i for i, d in enumerate(data) if len(d)]
    for j, i in enumerate(keep):
        d = data[i]
        ax[2].scatter(
            np.full(len(d), j) + np.random.default_rng(0).uniform(-0.18, 0.18, len(d)),
            np.clip(d, 1e-6, 1),
            s=10,
            color="#d62728" if groups[i][0] == "healthy" else "#1f77b4",
            alpha=0.6,
        )
    ax[2].set_yscale("log")
    ax[2].axhline(0.5, color="k", lw=0.8)
    ax[2].set_xticks(range(len(keep)))
    ax[2].set_xticklabels(
        [f"{groups[i][0][:3]}\n{groups[i][1]}\nn={len(data[i])}" for i in keep], fontsize=7
    )
    ax[2].set(
        title="H3: P(healthy) val (last.pt) theo định dạng ảnh gốc", ylabel="P(healthy) (log)"
    )
    fig.tight_layout()
    fig.savefig(out / "diag_H1_H2_H3.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for a_, ep in zip(ax, ("1", "50")):
        p = vp[ep].values
        yh = (p >= 0.5).astype(int)
        conf = np.maximum(p, 1 - p)
        for k, c, col in ((0, "dự đoán diseased", "#1f77b4"), (1, "dự đoán healthy", "#d62728")):
            s = yh == k
            bins = np.array([0.5, 0.7, 0.9, 0.99, 0.999, 1.0001])
            xs, ys, ns = [], [], []
            for lo, hi_ in zip(bins[:-1], bins[1:]):
                b = s & (conf >= lo) & (conf < hi_)
                if b.sum():
                    xs.append(conf[b].mean())
                    ys.append((yh[b] == yv[b]).mean())
                    ns.append(b.sum())
            a_.plot(xs, ys, "o-", color=col, label=c)
            for x_, y_, n_ in zip(xs, ys, ns):
                a_.annotate(
                    str(n_), (x_, y_), fontsize=7, xytext=(3, 3), textcoords="offset points"
                )
        a_.plot([0.5, 1], [0.5, 1], "k:", lw=0.8)
        a_.set(
            title=f"Reliability val, epoch {ep} (số = số ảnh)",
            xlabel="độ tự tin",
            ylabel="tỉ lệ đúng",
            xlim=(0.5, 1.01),
            ylim=(0, 1.03),
        )
        a_.legend(fontsize=8)
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "diag_reliability.png", dpi=120)
    plt.close(fig)

    pd.set_option("display.width", 220)
    print("H1\n", h1[h1.epoch.isin([1, 10, 50])].round(3).to_string(index=False))
    print(
        "\nH2 (selected epochs)\n",
        h2[h2.epoch.isin([1, 3, 10, 25, 50])][
            [
                "epoch",
                "train_loss",
                "auc",
                "mean_conf",
                "acc",
                "f1_diseased",
                "f1_healthy",
                "P_dis",
                "R_dis",
            ]
        ]
        .round(3)
        .to_string(index=False),
    )
    print("trivial all-diseased:", {k: round(v, 3) for k, v in base.items()})
    print("\nH3 by format\n", h3.round(3).to_string(index=False))
    print("\nH3 camera\n", cam.to_string(index=False))
    print("\nH3 probe\n", pd.DataFrame(probe).T.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--out", default="outputs/analysis/cls_v4_diag")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {
        "trainprobs": lambda: trainprobs(out, a.chunk),
        "feats": lambda: feats(out, a.chunk),
        "meta": lambda: meta(out),
        "gradcam": lambda: gradcam(out),
        "report": lambda: report(out),
    }[a.step]()
