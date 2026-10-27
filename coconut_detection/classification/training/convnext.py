"""Training of ConvNeXt-Tiny with the protocol of Richter & Kim 2025 (Sci. Rep. 15:18973,
doi:10.1038/s41598-025-03235-w), with PyTorch Lightning:
  phase 1 - backbone frozen, new head trained: Adam lr 1e-4, batch 64, cross-entropy, early stopping on val loss
            (patience 50, max 200 epochs), best epoch's weights restored;
  phase 2 - whole network unfrozen: RMSprop lr 1e-5, otherwise as phase 1;
  runs 2-5 - epochs = epoch where run 1 converged + 50, no early stopping, each run from ImageNet again
            (followup_phases, applied by classification/scripts/train.py --seeds ...).
Frozen parts stay in eval mode (BatchNorm/LayerNorm statistics fixed), as with Keras trainable=False.
Each phase has its own checkpoint folder (phase<k>_<name>/): an interrupted run resumes inside its phase."""
from __future__ import annotations

import json
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from torchvision import datasets

from classification.models.convnext import backbone, build, final_weights
from classification.preprocessing.images import input_transform
from shared.lightning import fit, make_optimizer, make_trainer


class LitClassifier(pl.LightningModule):
    def __init__(self, model: nn.Module, phase: dict, n_classes: int):
        super().__init__()
        self.model, self.phase, self.loss = model, phase, nn.CrossEntropyLoss()
        self.acc, self.f1 = MulticlassAccuracy(n_classes), MulticlassF1Score(n_classes, average="macro")
        frozen = phase["trainable"] == "head"
        for p in backbone(model).parameters():
            p.requires_grad_(not frozen)

    def training_step(self, batch, _):
        if self.phase["trainable"] == "head":
            backbone(self.model).eval()
        x, y = batch
        loss = self.loss(self.model(x), y)
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        out = self.model(x)
        self.log("val/loss", self.loss(out, y), prog_bar=True, on_epoch=True)
        self.acc.update(out, y)
        self.f1.update(out, y)

    def on_validation_epoch_end(self):
        self.log_dict({"val/accuracy": self.acc.compute(), "val/macro_f1": self.f1.compute()})
        self.acc.reset()
        self.f1.reset()

    def configure_optimizers(self):
        o = {"name": self.phase["optimizer"], "lr": self.phase["lr"], **(self.phase.get("optimizer_kwargs") or {})}
        return make_optimizer([p for p in self.model.parameters() if p.requires_grad], o)


def loader(image_root: str, split: str, d: dict, t: dict, augment=None, shuffle=False) -> DataLoader:
    ds = datasets.ImageFolder(str(Path(image_root) / split), input_transform(d, augment))
    return DataLoader(ds, batch_size=t["batch_size"], shuffle=shuffle, num_workers=t.get("workers", 2),
                      persistent_workers=t.get("workers", 2) > 0)


def needs_training(cfg: dict) -> bool:
    return not cfg["train"].get("checkpoint")


def train(cfg: dict, man: dict, run_dir: Path, log, wandb_run) -> dict:
    t, d, classes = cfg["train"], cfg["data"], man["classes"]
    tr = loader(man["image_root"], "train", d, t, d.get("augment"), shuffle=True)
    va = loader(man["image_root"], "val", d, t)
    model, results = build(len(classes), cfg["model"].get("pretrained", True)), []
    for k, ph in enumerate(t["phases"], start=1):
        pdir = run_dir / f"phase{k}_{ph['name']}"
        done = pdir / "PHASE_DONE.json"
        if done.exists():
            res = json.loads(done.read_text(encoding="utf-8"))
        else:
            log.info(f"phase {k} ({ph['name']}): trainable={ph['trainable']} {ph['optimizer']} lr={ph['lr']} "
                     f"max {ph['max_epochs']} epochs, patience {ph.get('patience')}")
            trainer, ckpt = make_trainer({**t, "patience": ph.get("patience")}, pdir, wandb_run, "val/loss", "min",
                                         max_epochs=ph["max_epochs"])
            r = fit(trainer, LitClassifier(model, ph, len(classes)), tr, va, ckpt, log)
            best = torch.load(r["best_checkpoint"], map_location="cpu", weights_only=False)
            res = {"phase": ph["name"], "best_epoch": int(best["epoch"]) + 1, "best_val_loss": r["best_score"],
                   "checkpoint": r["best_checkpoint"]}
            done.write_text(json.dumps(res), encoding="utf-8")
        sd = torch.load(res["checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict({k2[len("model."):]: v for k2, v in sd.items() if k2.startswith("model.")})
        results.append(res)
    torch.save({"model": model.state_dict(), "classes": classes}, final_weights(run_dir))
    return {"phases": results, "checkpoint": str(final_weights(run_dir))}


def followup_phases(train_cfg: dict, first_run_phases: list[dict]) -> list[dict]:
    """Runs 2..N of Richter & Kim: epochs = first run's convergence epoch + extra, no early stopping."""
    extra = (train_cfg.get("followup") or {}).get("extra_epochs", 50)
    return [{**ph, "max_epochs": int(done["best_epoch"]) + extra, "patience": None}
            for ph, done in zip(train_cfg["phases"], first_run_phases)]
