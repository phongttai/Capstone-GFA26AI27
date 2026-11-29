import sys, numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image, ImageOps
from scipy.stats import spearmanr
from transformers import AutoModel
import torchvision.transforms as T
TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
R = Path("D:/KLTN/Leaf/data_v4/data_v4/data_v4"); OUT = Path("outputs/analysis/cls_v4_fixed_noes")
cache = OUT / "dinov2_base_trainval.npz"
items = [(s, c, p) for s in ("train", "val") for c in ("diseased", "healthy") for p in sorted((R / s / c).iterdir())]
if cache.exists():
    z = np.load(cache, allow_pickle=True); E = z["E"]
else:
    m = AutoModel.from_pretrained("facebook/dinov2-base").eval()
    E = []
    for i in range(0, len(items), 16):
        ims = []
        for _, _, p in items[i:i + 16]:
            im = Image.open(p); im.draft("RGB", (512, 512)); ims.append(ImageOps.exif_transpose(im).convert("RGB"))
        with torch.no_grad():
            E.append(m(pixel_values=torch.stack([TF(x) for x in ims])).last_hidden_state[:, 0].numpy())
        if i % 320 == 0: print(i, flush=True)
    E = np.concatenate(E); E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.savez(cache, E=E, names=np.array([f"{s}/{c}/{p.name}" for s, c, p in items]))
d = pd.DataFrame([dict(split=s, label=c, file=p.name) for s, c, p in items])
th = np.where((d.split == "train") & (d.label == "healthy"))[0]; td = np.where((d.split == "train") & (d.label == "diseased"))[0]
rng = np.random.default_rng(0)
def nn(q, ref): return (E[q] @ E[ref].T).max(1)
rows = []
for lab in ("healthy", "diseased"):
    q = np.where((d.split == "val") & (d.label == lab))[0]
    to_h = nn(q, th); to_d = np.mean([nn(q, rng.choice(td, len(th), replace=False)) for _ in range(20)], 0)
    to_same = to_h if lab == "healthy" else to_d
    rows.append(dict(val_class=lab, n=len(q), nearest_train_healthy_med=np.median(to_h), nearest_train_diseased140_med=np.median(to_d),
                     share_same_class_nn_lt_0_80=(to_same < .80).mean(), share_same_class_nn_ge_0_90=(to_same >= .90).mean()))
    if lab == "healthy":
        sims = E[q] @ E[th].T; j = sims.argmax(1)
        vh = pd.DataFrame(dict(file=d.file.values[q], nn_train_healthy=d.file.values[th][j], cos=sims.max(1), nn_rf=[d.file.values[th][k].startswith("rf_") for k in j],
                               cos_dis140=to_d))
print(pd.DataFrame(rows).round(3).to_string(index=False))
P = pd.read_csv(OUT / "s0_r1024_lr0.001_epochs_val_probs.csv", index_col=0)
P5 = pd.read_csv(OUT / "s0_lr0.01_epochs_val_probs.csv", index_col=0)
vh["p1024_last"] = P.loc[vh.file, "last"].values; vh["p512_last"] = P5.loc[vh.file, "last"].values
print("\nspearman(cos to nearest train healthy, P(healthy) 1024 last):", round(spearmanr(vh.cos, vh.p1024_last)[0], 2),
      "| 512 last:", round(spearmanr(vh.cos, vh.p512_last)[0], 2))
vh = vh.round(3).sort_values("cos"); vh.to_csv(OUT / "val_healthy_train_coverage.csv", index=False)
print(vh.to_string(index=False))
