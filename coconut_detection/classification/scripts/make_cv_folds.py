import argparse, json, re
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold


def rf_time(name: str):
    m = re.search(r"(\d{8})_(\d{6})", name)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--max-eval-group", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--search", type=int, default=500)
    ap.add_argument(
        "--train-only-source",
        nargs="*",
        default=[],
        help="sources never validated (fold -1), e.g. roboflow",
    )
    a = ap.parse_args()
    rows = [
        (s, c, p.name)
        for s in ("train", "val")
        for c in ("diseased", "healthy")
        for p in sorted((Path(a.data) / s / c).iterdir())
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    df = pd.DataFrame(rows, columns=["orig_split", "label", "file"])
    df["source"] = np.where(df.file.str.startswith("rf_"), "roboflow", "old")
    df["res"] = [("%dx%d" % Image.open(Path(a.data) / s / c / f).size) for s, c, f in rows]
    n = len(df)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    old = df[df.source == "old"].copy()
    old["id"] = old.file.str.extract(r"(\d+)").astype(int)
    names = json.load(open(Path(a.emb) / "emb_dinov2_base.names.json"))["names"]
    emb = np.load(Path(a.emb) / "emb_dinov2_base.npy")
    pos = {Path(k).name: i for i, k in enumerate(names)}
    miss = [f for f in old.file if f not in pos]
    if miss:
        raise SystemExit(f"{len(miss)} images without an embedding, e.g. {miss[:3]}")
    e = emb[[pos[f] for f in old.file]]
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    idx, ids, res = old.index.to_numpy(), old.id.to_numpy(), old.res.to_numpy()
    sim = e @ e.T
    for i in range(len(old)):
        for j in range(i + 1, len(old)):
            gap = abs(ids[i] - ids[j])
            same_res = res[i] == res[j]
            if same_res and (gap <= 3 or (gap <= 10 and sim[i, j] >= 0.87)):
                union(idx[i], idx[j])
            elif (
                max(ids[i], ids[j]) <= 2273
                and min(abs(gap - 758), abs(gap - 1516)) <= 10
                and sim[i, j] >= 0.90
            ):
                union(idx[i], idx[j])
    rf = df[df.source == "roboflow"].copy()
    rf["t"] = rf.file.map(rf_time)
    rf = rf.sort_values("t")
    for (i, ti), (j, tj) in zip(rf.t.items(), list(rf.t.items())[1:]):
        if ti.date() == tj.date() and (tj - ti).total_seconds() <= 120:
            union(i, j)
    df["group"] = [find(i) for i in range(n)]
    df["group"] = df.group.rank(method="dense").astype(int)
    size = df.group.map(df.group.value_counts())
    ev = df[
        (size <= a.max_eval_group) & ~df.source.isin(a.train_only_source)
    ]
    cls = ev.label + "_" + ev.source

    def assign(seed):
        f = pd.Series(-1, index=ev.index)
        for k, (_, va) in enumerate(
            StratifiedGroupKFold(a.folds, shuffle=True, random_state=seed).split(ev, cls, ev.group)
        ):
            f.iloc[va] = k
        tab = pd.crosstab(f, cls)
        return float(((tab - tab.mean()).abs() / tab.mean()).to_numpy().sum()), f

    score, best = min((assign(s)[0], s) for s in range(a.seed, a.seed + a.search))
    print(f"split seed {best} (imbalance {score:.3f}, searched {a.search})")
    df["fold"] = -1
    df.loc[ev.index, "fold"] = assign(best)[1]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "folds.csv", index=False)
    assert (df.groupby("group").fold.nunique() == 1).all(), "a group spans two folds"
    print("groups:", df.group.nunique(), "| largest:", df.group.value_counts().head(5).tolist())
    print(pd.crosstab(df.fold, [df.label, df.source]).to_string())
    print("groups per fold:", df.groupby("fold").group.nunique().to_dict())
    print(
        "healthy groups per fold:",
        df[df.label == "healthy"].groupby("fold").group.nunique().to_dict(),
    )


if __name__ == "__main__":
    main()
