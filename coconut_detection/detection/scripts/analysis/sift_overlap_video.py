import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"


def load(img_dir: Path, lbl_dir: Path, width: int):
    sift = cv2.SIFT_create(2000)
    frames = []
    for p in sorted(img_dir.glob("*.jpg")):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        h, w = im.shape
        s = width / w
        g = cv2.resize(im, (width, round(h * s)))
        kp, d = sift.detectAndCompute(g, None)
        lp = lbl_dir / (p.stem + ".txt")
        rows = [l.split() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
        c = np.float32(
            [[float(r[1]) * g.shape[1], float(r[2]) * g.shape[0]] for r in rows]
        ).reshape(-1, 2)
        frames.append(
            dict(
                name=p.stem,
                kp=np.float32([k.pt for k in kp]),
                d=d,
                c=c,
                wh=g.shape[::-1],
                orig=(w, h),
            )
        )
    return frames


def match(fa, fb, bf, min_inl):
    if fa["d"] is None or fb["d"] is None:
        return 0, 0.0
    m = [x for x, y in bf.knnMatch(fb["d"], fa["d"], k=2) if x.distance < 0.75 * y.distance]
    if len(m) < 8:
        return 0, 0.0
    H, mk = cv2.findHomography(
        fb["kp"][[x.queryIdx for x in m]], fa["kp"][[x.trainIdx for x in m]], cv2.RANSAC, 4.0
    )
    inl = int(mk.sum()) if mk is not None else 0
    if inl < min_inl or H is None or len(fb["c"]) == 0:
        return inl, 0.0
    w, h = fb["wh"]
    quad = cv2.perspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H
    ).reshape(-1, 2)
    area = cv2.contourArea(quad)
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)) or not (0.2 * w * h < area < 5 * w * h):
        return inl, 0.0
    pc = cv2.perspectiveTransform(fb["c"].reshape(-1, 1, 2), H).reshape(-1, 2)
    wa, ha = fa["wh"]
    inside = (pc[:, 0] >= 0) & (pc[:, 0] < wa) & (pc[:, 1] >= 0) & (pc[:, 1] < ha)
    return inl, float(inside.mean())


def simulate(n, shared, n_blocks, val_blocks, test_blocks, buffer):
    edges = np.linspace(0, n, n_blocks + 1).round().astype(int)
    block = np.searchsorted(edges, np.arange(n), side="right") - 1
    keep = np.ones(n, bool)
    for e in edges[1:-1]:
        keep[max(0, e - buffer) : e + buffer] = False
    role = np.where(
        np.isin(block, val_blocks), "val", np.where(np.isin(block, test_blocks), "test", "train")
    )
    tr = np.where(keep & (role == "train"))[0]
    out = {"buffer": buffer}
    for r in ("train", "val", "test"):
        idx = np.where(keep & (role == r))[0]
        out[f"n_{r}"] = len(idx)
        if r != "train":
            out[f"max_shared_{r}_vs_train"] = (
                round(float(shared[np.ix_(idx, tr)].max()), 3) if len(idx) and len(tr) else ""
            )
            out[f"frames_{r}"] = ",".join(map(str, idx))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=r"D:\KLTN\UAV\dataset_v5")
    ap.add_argument("--videos", nargs="+", default=["train/Images_4", "train/Images_EEE"])
    ap.add_argument("--out", default="outputs/analysis/split_v6_sift")
    ap.add_argument("--width", type=int, default=1360)
    ap.add_argument("--min-inliers", type=int, default=30)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument(
        "--val-blocks", type=int, nargs="+", default=[2], help="0-based; plan's block 3 = 2"
    )
    ap.add_argument(
        "--test-blocks", type=int, nargs="+", default=[6, 8], help="0-based; plan's blocks 7, 9"
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bf = cv2.BFMatcher()
    curves, sims = {}, []
    for v in a.videos:
        name = Path(v).name
        fr = load(Path(a.root) / "images" / v, Path(a.root) / "labels" / v, a.width)
        n = len(fr)
        inl = np.zeros((n, n), int)
        sh = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                x1, s1 = match(fr[i], fr[j], bf, a.min_inliers)
                x2, s2 = match(fr[j], fr[i], bf, a.min_inliers)
                inl[i, j] = inl[j, i] = max(x1, x2)
                sh[i, j] = sh[j, i] = max(s1, s2)
        with open(out / f"{name}_pairs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame_a", "frame_b", "gap", "inliers", "shared_trees_frac"])
            for i in range(n):
                for j in range(i + 1, n):
                    w.writerow([fr[i]["name"], fr[j]["name"], j - i, inl[i, j], round(sh[i, j], 3)])
        gaps = np.arange(1, n)
        mx = np.array([max(sh[i, i + g] for i in range(n - g)) for g in gaps])
        curves[name] = (gaps, mx)
        with open(out / f"{name}_by_gap.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["gap", "max_shared", "mean_shared", "pairs_matched"])
            for g in gaps:
                vals = [sh[i, i + g] for i in range(n - g)]
                w.writerow(
                    [
                        g,
                        round(max(vals), 3),
                        round(float(np.mean(vals)), 3),
                        sum(x > 0 for x in vals),
                    ]
                )
        for b in range(0, n // 2):
            sims.append(
                {
                    "video": name,
                    "n_frames": n,
                    **simulate(n, sh, a.blocks, a.val_blocks, a.test_blocks, b),
                }
            )
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(sh, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{name}: fraction of labelled trees shared", fontsize=10)
        ax.set_xlabel("frame index")
        ax.set_ylabel("frame index")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / f"{name}_shared_heatmap.png", dpi=150)
        plt.close(fig)
        print(f"{name}: {n} frames, orig size {fr[0]['orig']}, done", flush=True)
    with open(out / "block_split_simulation.csv", "w", newline="") as f:
        keys = list(sims[0].keys())
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(sims)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for (name, (g, m)), c in zip(curves.items(), (BLUE, ORANGE)):
        ax.plot(g, m, color=c, lw=2, label=name)
        ax.annotate(
            name,
            (g[-1], m[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            color="#191919",
            fontsize=8,
            va="center",
        )
    ax.set_xlabel("frame gap |i - j|")
    ax.set_ylabel("max shared-tree fraction")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("How far apart frames still show the same trees", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "shared_vs_gap.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
