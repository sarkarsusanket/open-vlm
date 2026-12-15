"""Train ST-CLIP: 12-epoch CLIP (last-50% towers unfrozen) + 3D-RoPE spatio-temporal
encoder, SigLIP multi-positive contrastive loss on the unified change-detect captions.

Launch (2 GPUs, pinned):  see scripts/train_ste_clip.sh
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1,2")
os.environ.setdefault("NCCL_NVLS_ENABLE", "0")          # NVLS multicast fails on this fabric
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import math
from datetime import timedelta
from pathlib import Path

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint

from loss import build_pair_loss
from ste_data import STCLIPDataModule
from ste_clip import STCLIP, load_base_clip, trainable_param_report
from ste import SpatioTemporalEncoder

torch.set_float32_matmul_precision("high")   # TF32 on the H100s

CKPT = "/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt"
DATA_ROOT = "/data/susanket/change-detect"
OUT_DIR = Path("/data/susanket/vlm/checkpoints/open-vlm/STE-CLIP-b32-50pct-3drope")


class STECLIPLightning(pl.LightningModule):
    """ST-CLIP forward/loss/optimizer wiring (model construction in ste_clip.py)."""

    def __init__(
        self,
        ckpt_path: str = CKPT,
        ste_layers: int = 4,
        ste_heads: int = 8,
        ste_mlp_mult: int = 4,
        train_frac: float = 0.5,
        loss_type: str = "siglip",
        lr_tower: float = 1e-5,
        lr_ste: float = 1e-4,
        lr_scale: float = 1e-5,
        weight_decay: float = 0.1,
        warmup_steps: int = 300,
        min_ratio: float = 0.02,
    ):
        super().__init__()
        self.save_hyperparameters()
        base = load_base_clip(ckpt_path)
        joint_dim = base.visual.proj.shape[1]
        ste = SpatioTemporalEncoder(width=joint_dim, layers=ste_layers,
                                    heads=ste_heads, mlp_mult=ste_mlp_mult)
        self.model = STCLIP(base, ste, train_frac=train_frac)
        self.pair_loss = build_pair_loss(loss_type)
        print("[STCLIP]", trainable_param_report(self.model))

    # ------------------------------------------------------------------ steps
    def _forward(self, batch):
        img = F.normalize(self.model.encode_image_pair(batch["pre"], batch["post"]), dim=-1)
        txt = F.normalize(self.model.encode_text(batch["tokens"], batch["mask"]), dim=-1)
        return img, txt

    def training_step(self, batch, batch_idx):
        img, txt = self._forward(batch)
        logits = self.model.logits(img, txt)
        loss = self.pair_loss(logits, batch["pos"])
        bs = batch["pre"].shape[0]
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, batch_size=bs)
        if self.trainer.is_global_zero and self.global_step % 100 == 0:
            self._log_recall(logits, batch["pos"], "train", bs)
        return loss

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            img, txt = self._forward(batch)
            logits = self.model.logits(img, txt)
            loss = self.pair_loss(logits, batch["pos"])
        bs = batch["pre"].shape[0]
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, batch_size=bs)
        self._log_recall(logits, batch["pos"], "val", bs)
        return loss

    def _log_recall(self, logits: torch.Tensor, pos: torch.Tensor, stage: str, bs: int):
        for k in (1, 5):
            i2t = pos.gather(1, logits.topk(min(k, logits.shape[1]), dim=1).indices).any(1)
            t2i = pos.t().gather(1, logits.t().topk(min(k, logits.shape[0]), dim=1).indices).any(1)
            self.log(f"{stage}_recall@{k}_i2t", i2t.float().mean().detach(), on_epoch=True, batch_size=bs)
            self.log(f"{stage}_recall@{k}_t2i", t2i.float().mean().detach(), on_epoch=True, batch_size=bs)

    def on_train_start(self):
        self.model.train()

    # --------------------------------------------------------------- optimizer
    def configure_optimizers(self):
        h = self.hparams

        def no_decay(n: str) -> bool:
            return "bias" in n or "ln" in n or n == "readout"

        ste_nd, ste_d, tow_nd, tow_d, scales = [], [], [], [], []
        for n, p in self.model.ste.named_parameters():
            (ste_nd if no_decay(n) else ste_d).append(p)
        for n, p in self.model.base.named_parameters():
            if not p.requires_grad:
                continue
            if n in ("logit_scale", "logit_bias"):
                scales.append(p)
            elif no_decay(n):
                tow_nd.append(p)
            else:
                tow_d.append(p)

        opt = torch.optim.AdamW(
            [
                {"params": ste_d, "lr": h.lr_ste, "weight_decay": h.weight_decay},
                {"params": ste_nd, "lr": h.lr_ste, "weight_decay": 0.0},
                {"params": tow_d, "lr": h.lr_tower, "weight_decay": h.weight_decay},
                {"params": tow_nd, "lr": h.lr_tower, "weight_decay": 0.0},
                {"params": scales, "lr": h.lr_scale, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.98), eps=1e-6,
        )
        total = self.trainer.estimated_stepping_batches
        if not isinstance(total, (int, float)) or not math.isfinite(total) or total <= 0:
            total = h.warmup_steps + 10_000
        total = int(total)

        def lr_lambda(step: int) -> float:
            if step < h.warmup_steps:
                return max(step, 1) / max(1, h.warmup_steps)
            p = min(1.0, (step - h.warmup_steps) / max(1, total - h.warmup_steps))
            return h.min_ratio + (1 - h.min_ratio) * 0.5 * (1 + math.cos(math.pi * p))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        print(f"[STCLIP] optimizer: warmup={h.warmup_steps}, total_steps~{total}, "
              f"lr ste={h.lr_ste} tower={h.lr_tower} scale={h.lr_scale}")
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


def main():
    pl.seed_everything(0, workers=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = STECLIPLightning()
    dm = STCLIPDataModule(
        data_root=DATA_ROOT,
        batch_size=384,
        num_workers=10,
        image_resolution=224,
        context_length=77,
        tokenizer_name="openai/clip-vit-base-patch16",
        max_captions_per_row=5,
    )

    checkpoint_cb = ModelCheckpoint(
        dirpath=OUT_DIR / "checkpoints",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
        filename="epoch={epoch:02d}-step={step}-valloss={val_loss:.4f}",
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=2,
        strategy="ddp",
        precision="bf16-mixed",
        max_epochs=40,
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        num_sanity_val_steps=2,
        callbacks=[checkpoint_cb, LearningRateMonitor(logging_interval="step")],
        default_root_dir=str(OUT_DIR),
    )
    if isinstance(trainer.strategy, pl.strategies.DDPStrategy):
        trainer.strategy._timeout = timedelta(minutes=5)

    trainer.fit(model, dm)

    # ---------------------------------------------------------------- final save
    if trainer.is_global_zero:
        final = OUT_DIR / "final"
        final.mkdir(parents=True, exist_ok=True)
        m = model.model
        state = {
            "base": m.base.state_dict(),
            "ste": m.ste.state_dict(),
            "meta": {
                "grid": m.grid,
                "joint_dim": m.base.visual.proj.shape[1],
                "train_frac": m.train_frac,
                "cut_vis": m.cut_vis,
                "cut_txt": m.cut_txt,
                "ste_layers": len(m.ste.blocks),
                "ste_heads": m.ste.blocks[0].heads,
                "ste_width": m.base.visual.proj.shape[1],
                "base_ckpt": CKPT,
            },
        }
        torch.save(state, final / "ste_clip_state.pt")
        print(f"[STCLIP] final state saved to {final / 'ste_clip_state.pt'}")


if __name__ == "__main__":
    main()
