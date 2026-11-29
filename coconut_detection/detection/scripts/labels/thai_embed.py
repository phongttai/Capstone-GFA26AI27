import glob, numpy as np, torch, torchvision
from PIL import Image
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
paths = sorted(glob.glob(r"D:\KLTN\New folder\New folder\thai_lan\datafull1_2\images\*.jpg"))
w = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
m = convnext_tiny(weights=w); m.classifier[2] = torch.nn.Identity(); m.eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"; m.to(dev)
tf = w.transforms(crop_size=224, resize_size=224)
tf = torchvision.transforms.Compose([torchvision.transforms.Resize((224, 384)), torchvision.transforms.ToTensor(),
                                     torchvision.transforms.Normalize(w.transforms().mean, w.transforms().std)])
feats, thumbs = [], []
with torch.no_grad():
    for i in range(0, len(paths), 16):
        ims = []
        for p in paths[i:i+16]:
            im = Image.open(p); im.draft("RGB", (480, 270)); im = im.convert("RGB")
            ims.append(tf(im)); thumbs.append(np.asarray(im.resize((96, 54))))
        f = m(torch.stack(ims).to(dev)).cpu().numpy()
        feats.append(f / np.linalg.norm(f, axis=1, keepdims=True))
np.save("thai_feats.npy", np.concatenate(feats)); np.save("thai_thumbs.npy", np.stack(thumbs))
print(len(paths), dev)
