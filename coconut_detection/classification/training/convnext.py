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
from shared.lightning import fit, make_optimizer, make_scheduler, make_trainer


class LitClassifier(pl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        phase: dict,
        n_classes: int,
        class_weight: torch.Tensor | None = None,
    ):
        super().__init__()
        self.model, self.phase, self.loss = model, phase, nn.CrossEntropyLoss()
        self.train_loss = nn.CrossEntropyLoss(
            weight=class_weight
        )
        self.acc, self.f1 = (
            MulticlassAccuracy(n_classes),
            MulticlassF1Score(n_classes, average="macro"),
        )
        frozen = phase["trainable"] == "head"
        for p in backbone(model).parameters():
            p.requires_grad_(not frozen)
        self.log_dir, self._p, self._tl, self.test_dl = None, [], [], None

    def training_step(self, batch, _):
        if self.phase["trainable"] == "head":
            backbone(self.model).eval()
        x, y = batch
        loss = self.train_loss(self.model(x), y)
        self.log("train/loss", loss, prog_bar=True)
        self._tl.append(float(loss.detach()))
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        out = self.model(x)
        self.log("val/loss", self.loss(out, y), prog_bar=True, on_epoch=True)
        self._p.append(out.float().softmax(1).detach().cpu())
        self.acc.update(out, y)
        self.f1.update(out, y)

    def on_validation_epoch_end(self):
        acc, f1 = self.acc.compute(), self.f1.compute()
        self.log_dict({"val/accuracy": acc, "val/macro_f1": f1})
        self.acc.reset()
        self.f1.reset()
        p, self._p = torch.cat(self._p) if self._p else None, []
        if self.trainer.sanity_checking or self.log_dir is None or p is None:
            return
        ep = self.current_epoch + 1
        self._write_probs("val", self.trainer.val_dataloaders.dataset, p, ep)
        if self.test_dl is not None:
            self._write_probs("test", self.test_dl.dataset, self._predict(self.test_dl), ep)
        if self.phase.get("save_epoch_weights"):
            w = self.log_dir / "epoch_weights"
            w.mkdir(exist_ok=True)
            sd = self.model.state_dict()
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in sd.items()}, w / f"epoch{ep:02d}.pt")
        e = self.log_dir / "epochs.csv"
        if not e.exists():
            e.write_text(
                "epoch,train_loss,val_loss,val_accuracy,val_macro_f1,lr\n", encoding="utf-8"
            )
        tl, self._tl = (sum(self._tl) / len(self._tl) if self._tl else float("nan")), []
        vl = float(self.trainer.callback_metrics.get("val/loss", float("nan")))
        lr = (
            self.trainer.optimizers[0].param_groups[0]["lr"]
            if self.trainer.optimizers
            else float("nan")
        )
        with open(e, "a", encoding="utf-8") as fh:
            fh.write(
                f"{self.current_epoch + 1},{tl:.5f},{vl:.5f},{float(acc):.4f},{float(f1):.4f},{lr:.3e}\n"
            )

    @torch.no_grad()
    def _predict(self, dl) -> torch.Tensor:
        out = []
        for x, _ in dl:
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                out.append(self.model(x.to(self.device)).float().softmax(1).cpu())
        return torch.cat(out)

    def _write_probs(self, split: str, ds, p: torch.Tensor, ep: int) -> None:
        h = ds.class_to_idx.get("healthy", 1)
        f = self.log_dir / f"{split}_probs_epochs.csv"
        if not f.exists():
            f.write_text("epoch," + ",".join(Path(s).name for s, _ in ds.samples) + "\n", encoding="utf-8")
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(f"{ep}," + ",".join(f"{v:.6g}" for v in p[:, h].tolist()) + "\n")

    def configure_optimizers(self):
        o = {
            "name": self.phase["optimizer"],
            "lr": self.phase["lr"],
            **(self.phase.get("optimizer_kwargs") or {}),
        }
        opt = make_optimizer([p for p in self.model.parameters() if p.requires_grad], o)
        sc = dict(self.phase.get("scheduler") or {})
        if not sc:
            return opt
        total = int(self.trainer.estimated_stepping_batches)
        if "warmup_epochs" in sc:
            sc["warmup_steps"] = round(
                sc.pop("warmup_epochs") * total / max(1, self.trainer.max_epochs)
            )
        return {"optimizer": opt, "lr_scheduler": make_scheduler(opt, sc, total)}


def loader(
    image_root: str, split: str, d: dict, t: dict, augment=None, shuffle=False
) -> DataLoader:
    ds = datasets.ImageFolder(str(Path(image_root) / split), input_transform(d, augment))
    return DataLoader(
        ds,
        batch_size=t["batch_size"],
        shuffle=shuffle,
        num_workers=t.get("workers", 2),
        persistent_workers=t.get("workers", 2) > 0,
    )


def needs_training(cfg: dict) -> bool:
    return not cfg["train"].get("checkpoint")


def train(cfg: dict, man: dict, run_dir: Path, log, wandb_run) -> dict:
    t, d, classes = cfg["train"], cfg["data"], man["classes"]
    tr = loader(man["image_root"], "train", d, t, d.get("augment"), shuffle=True)
    va = loader(man["image_root"], "val", d, t)
    model, results = (
        build(
            len(classes),
            cfg["model"].get("pretrained", True),
            cfg["model"].get("arch", "convnext_tiny"),
        ),
        [],
    )
    weight = None
    if (
        t.get("class_weight") == "balanced"
    ):
        counts = torch.bincount(torch.tensor(tr.dataset.targets), minlength=len(classes)).float()
        weight = counts.sum() / (len(counts) * counts.clamp(min=1))
        log.info(
            f"class_weight balanced: counts {counts.tolist()} -> weights {[round(w, 3) for w in weight.tolist()]}"
        )
    for k, ph in enumerate(t["phases"], start=1):
        pdir = run_dir / f"phase{k}_{ph['name']}"
        done = pdir / "PHASE_DONE.json"
        if done.exists():
            res = json.loads(done.read_text(encoding="utf-8"))
        else:
            log.info(
                f"phase {k} ({ph['name']}): trainable={ph['trainable']} {ph['optimizer']} lr={ph['lr']} "
                f"max {ph['max_epochs']} epochs, patience {ph.get('patience')}"
            )
            trainer, ckpt = make_trainer(
                {**t, "patience": ph.get("patience")},
                pdir,
                wandb_run,
                "val/loss",
                "min",
                max_epochs=ph["max_epochs"],
            )
            lit = LitClassifier(model, ph, len(classes), weight)
            lit.log_dir = pdir
            if ph.get("test_probs_epochs") and (Path(man["image_root"]) / "test").is_dir():
                lit.test_dl = loader(man["image_root"], "test", d, t)
            pdir.mkdir(parents=True, exist_ok=True)
            r = fit(trainer, lit, tr, va, ckpt, log)
            best = torch.load(r["best_checkpoint"], map_location="cpu", weights_only=False)
            res = {
                "phase": ph["name"],
                "best_epoch": int(best["epoch"]) + 1,
                "best_val_loss": r["best_score"],
                "checkpoint": r["best_checkpoint"],
                "select": ph.get("select", "best"),
            }
            if ph.get("select") == "last":
                last = pdir / "last.ckpt"
                ep_last = int(torch.load(last, map_location="cpu", weights_only=False)["epoch"]) + 1
                if ep_last != trainer.current_epoch:
                    raise RuntimeError(f"{last} holds epoch {ep_last}, training ended at {trainer.current_epoch}")
                res.update(checkpoint=str(last), epochs_run=trainer.current_epoch, last_epoch=ep_last)
            done.write_text(json.dumps(res), encoding="utf-8")
        sd = torch.load(res["checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(
            {k2[len("model.") :]: v for k2, v in sd.items() if k2.startswith("model.")}
        )
        results.append(res)
    torch.save({"model": model.state_dict(), "classes": classes}, final_weights(run_dir))
    return {"phases": results, "checkpoint": str(final_weights(run_dir))}


def followup_phases(train_cfg: dict, first_run_phases: list[dict]) -> list[dict]:
    extra = (train_cfg.get("followup") or {}).get("extra_epochs", 50)
    return [
        {**ph, "max_epochs": int(done["best_epoch"]) + extra, "patience": None}
        for ph, done in zip(train_cfg["phases"], first_run_phases)
    ]
