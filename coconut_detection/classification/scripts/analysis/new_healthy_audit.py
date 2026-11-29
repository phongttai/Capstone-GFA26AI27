import hashlib, re, collections
from pathlib import Path
import numpy as np
from PIL import Image

NEW = Path("D:/KLTN/Leaf/Healthy.v1i.yolo26")
OLD = {"v4": Path("D:/KLTN/Leaf/data_v4/data_v4/data_v4"), "v2_2": Path("D:/KLTN/Leaf/dataset_split_v2_2")}


def dhash(p, n=16):
    im = Image.open(p).convert("L").resize((n + 1, n), Image.BILINEAR)
    a = np.asarray(im, np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def ham(a, B):
    return np.unpackbits(np.bitwise_xor(B, a), axis=1).sum(1)


new = []
for s in ("train", "valid", "test"):
    for p in sorted((NEW / s / "images").glob("*")):
        im = Image.open(p)
        m = re.match(r"(\d{8})_(\d{6})", p.name)
        new.append(dict(split=s, p=p, size=im.size, mode=im.mode, md5=hashlib.md5(p.read_bytes()).hexdigest(),
                        t=int(m.group(2)[:2]) * 3600 + int(m.group(2)[2:4]) * 60 + int(m.group(2)[4:]) if m else None,
                        day=m.group(1) if m else None, orig=p.name.split("_jpg.rf.")[0]))
print("n", len(new), collections.Counter(r["split"] for r in new))
print("sizes", collections.Counter(r["size"] for r in new).most_common(5), collections.Counter(r["mode"] for r in new))
print("days", collections.Counter(r["day"] for r in new))
print("md5 dup", sum(c - 1 for c in collections.Counter(r["md5"] for r in new).values() if c > 1),
      "orig-name dup", sum(c - 1 for c in collections.Counter(r["orig"] for r in new).values() if c > 1))

H = np.stack([dhash(r["p"]) for r in new])
pairs = []
for i in range(len(new)):
    d = ham(H[i], H[i + 1:])
    for j in np.flatnonzero(d <= 40):
        pairs.append((int(d[j]), new[i]["split"], new[i + 1 + j]["split"], new[i]["orig"], new[i + 1 + j]["orig"]))
cross = [q for q in pairs if q[1] != q[2]]
print("near-dup pairs inside (dhash<=40/256):", len(pairs), "cross-split:", len(cross))
for q in sorted(cross)[:15]:
    print("  ", q)

rs = sorted([r for r in new if r["t"] is not None], key=lambda r: (r["day"], r["t"]))
burst = [(a["orig"], a["split"], b["orig"], b["split"], b["t"] - a["t"]) for a, b in zip(rs, rs[1:])
         if a["day"] == b["day"] and b["t"] - a["t"] <= 60 and a["split"] != b["split"]]
print("consecutive shots <=60s split apart:", len(burst))
for q in burst[:10]:
    print("  ", q)

for name, root in OLD.items():
    olds = [p for p in root.glob("*/*/*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    OH = np.stack([dhash(p) for p in olds])
    md5s = {hashlib.md5(p.read_bytes()).hexdigest(): p for p in olds}
    hits = []
    for i, r in enumerate(new):
        d = ham(H[i], OH)
        j = int(d.argmin())
        if d[j] <= 40:
            hits.append((int(d[j]), r["split"], r["orig"], str(olds[j].relative_to(root))))
    print(f"vs {name} ({len(olds)} imgs): md5 same {sum(r['md5'] in md5s for r in new)}, near-dup {len(hits)}")
    print("   by new split/old split-class:", collections.Counter((h[1], h[3].split('\\')[0] + '/' + h[3].split('\\')[1]) for h in hits))
    for h in sorted(hits)[:8]:
        print("  ", h)
