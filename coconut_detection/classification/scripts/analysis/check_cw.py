import sys; sys.path.insert(0, ".")
import torch, torch.nn.functional as F
from ultralytics import YOLO
from shared.ultralytics_tools import extra_callbacks
calls = {"weighted": 0, "plain": 0, "w": None}
orig = F.cross_entropy
def spy(input, target, weight=None, *a, **k):
    if torch.is_grad_enabled():
        calls["weighted" if weight is not None else "plain"] += 1
        if weight is not None: calls["w"] = weight.tolist()
    return orig(input, target, weight, *a, **k)
F.cross_entropy = spy
m = YOLO("yolo26n-cls.pt")
for ev, fn in extra_callbacks({"class_weight": "balanced"}).items(): m.add_callback(ev, fn)
def check_batch(trainer):
    c = trainer.model.criterion
    print("criterion:", getattr(c, "__qualname__", type(c).__name__))
m.add_callback("on_train_epoch_end", check_batch)
m.train(data="data/leaf_v4/sq224", imgsz=32, epochs=1, batch=64, workers=0, device="cpu", project="outputs/analysis/check_cw_run", name="t", exist_ok=True, plots=False, val=False, verbose=False)
print("train CE calls:", calls)
crit = m.trainer.model.criterion
x = torch.randn(8, 2); y = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1])
print("ours:", float(crit(x, {"cls": y})[0]), "| manual weighted:", float(orig(x, y, weight=torch.tensor(calls["w"]))), "| plain:", float(orig(x, y)))
