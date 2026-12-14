"""Reasoning-caption fine-tuning of a trained CLIP.

Freezes the image tower, unfreezes only the last fraction (default 50%) of the text
tower (+ its head), and trains the weighted contrastive recipe on
(image I, global caption g, reasoning captions c_j, targets t_j) tuples::

    total = w_global * L(I, g)          # anti-drift regulariser, "global <-> image"
          + w_cap    * L(I, {c_j})      # every c_j of I is a positive of I, all other c's negative
          + w_tgt    * L(I, {t_j})      # every t_j of I is a positive of I, all other t's negative
          + w_ct     * L({c_j}, {t_j})  # c_j <-> t_j positive, every other c-t pairing negative

Each L is a (multi-positive) sigmoid contrastive loss over the in-batch bank, i.e. the
existing ``MultiPositiveSigLIPLoss``. The sigmoid (pairwise) form makes the decomposition
exact: a pair's loss depends only on its own logit and label, so splitting the unified
"everything else is negative" objective into the four banks above changes nothing except
the per-positive normalisation, and the weights set the relative pull of each positive
group.

Run (from src/):  python reasoning_main.py   (defaults from config-reasoning.yaml)
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', "0,1,2,3")
# NCCL 2.30.x on this driver/fabric setup cannot bind NVLink SHARP (NVLS) multicast
# memory ("Failed to bind NVLS ... CUDA error 401"); fall back to regular P2P/SHM rings
os.environ.setdefault('NCCL_NVLS_ENABLE', '0')
# Reduce CUDA allocator fragmentation (the OOM message itself suggests it); harmless otherwise
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import csv
import math
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.callbacks import Callback, ModelCheckpoint

from loss import MultiPositiveCLIPLoss, MultiPositiveSigLIPLoss
from model import OpenAICLIP, build_model_from_state_dict, load_clip_checkpoint_state_dict
from reasoning_data import ReasoningDataModule

torch.set_float32_matmul_precision("high")


def clip_frozen_state(model: OpenAICLIP, text_unfreeze_fraction: float = 0.5) -> int:
    """Freeze the image tower and all but the last ``text_unfreeze_fraction`` of the text
    tower's transformer blocks.

    Frozen:  visual.*, token_embedding, positional_embedding, text resblocks [0, N-f)
    Kept:    text resblocks [N-f, N), ln_final, text_projection, logit_scale, logit_bias
    (the head stays trainable: it is the adaptation layer of the fine-tune).

    Returns the number of unfrozen text blocks.
    """
    n_blocks = len(model.transformer.resblocks)
    n_unf = max(1, min(n_blocks, round(n_blocks * text_unfreeze_fraction)))

    def freeze(module) -> None:
        for p in module.parameters():
            p.requires_grad_(False)

    freeze(model.visual)
    freeze(model.token_embedding)
    model.positional_embedding.requires_grad_(False)
    for blk in model.transformer.resblocks[:n_blocks - n_unf]:
        freeze(blk)
    return n_unf


class ReasoningLightningModule(pl.LightningModule):
    def __init__(
        self,
        # checkpoint to fine-tune from (a Lightning .ckpt or a CLIP .pt)
        init_ckpt_path: Optional[str] = None,
        # last fraction of the text tower's blocks that stay trainable (0.5 = last 6 of 12)
        text_unfreeze_fraction: float = 0.5,
        loss_type: str = "siglip",  # siglip (sigmoid) | clip (softmax)
        # weights of the four positive groups ("everything else" is a full negative)
        w_global: float = 0.1,  # I <-> global caption (anti-drift regulariser)
        w_cap: float = 0.5,     # I <-> c_j (reasoning caption)
        w_tgt: float = 0.5,     # I <-> t_j (target)
        w_ct: float = 1.0,      # c_j <-> t_j
        # training
        learning_rate: float = 1e-5,
        weight_decay: float = 0.1,
        warmup_steps: int = 2000,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        if not init_ckpt_path:
            raise ValueError("init_ckpt_path is required (the checkpoint to fine-tune from)")
        sd = load_clip_checkpoint_state_dict(init_ckpt_path)
        has_bias = "logit_bias" in sd
        if loss_type == "siglip":
            logit_kwargs = dict(logit_scale_init=math.log(10.0), logit_bias_init=-10.0)
        else:
            logit_kwargs = dict(logit_bias_init=None)
            sd = {k: v for k, v in sd.items() if k != "logit_bias"}  # CLIP layout: no bias
        self.model = build_model_from_state_dict(sd, **logit_kwargs)
        # get_clip()/build_model_from_state_dict() return the model in eval mode (its
        # inference default); flip to train at construction so Lightning's "modules in eval
        # mode" check (which runs before on_train_start) sees train mode. Numerically a
        # no-op for CLIP (no dropout / BN); Lightning still switches to eval in validation.
        self.model.train()

        n_unf = clip_frozen_state(self.model, text_unfreeze_fraction)
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.model.parameters())
        n_blocks = len(self.model.transformer.resblocks)
        print(f"[freeze] text tower: last {n_unf} of {n_blocks} blocks trainable; "
              f"image tower frozen; {n_train:,} / {n_total:,} params trainable "
              f"(bias in layout: {has_bias})")

        self.pair_loss = MultiPositiveSigLIPLoss() if loss_type == "siglip" else MultiPositiveCLIPLoss()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps

    # ------------------------------------------------------------------ forward
    def enc_text(self, tokens) -> torch.Tensor:
        """L2-normalised EOS-pooled text embeddings for a tokenised group."""
        return F.normalize(self.model.encode_text(tokens), dim=-1)

    def common_step(self, batch) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.hparams
        dev = self.device
        images = batch["images"]
        B = images.shape[0]
        ar = torch.arange(B, device=dev)

        # the image tower is frozen: img requires no grad, so backward never flows through
        # the ViT — the per-step cost and memory of the vision forward are the only price.
        img = F.normalize(self.model.encode_image(images), dim=-1)          # (B, D)
        g = self.enc_text(batch["global_tokens"])                            # (B, D)
        c = self.enc_text(batch["caps_tokens"])                              # (U, D)
        t = self.enc_text(batch["tgt_tokens"])                               # (U, D)

        # positive masks (a bank column is a positive exactly for the image it belongs to)
        pos_gc = torch.eye(B, dtype=torch.bool, device=dev)
        pos_ic = batch["caps_img"].view(1, -1).eq(ar.view(-1, 1))           # (B, U)
        pos_it = batch["tgt_img"].view(1, -1).eq(ar.view(-1, 1))            # (B, U)
        pos_ct = (batch["caps_img"].view(-1, 1).eq(batch["tgt_img"].view(1, -1))
                  & batch["caps_slot"].view(-1, 1).eq(batch["tgt_slot"].view(1, -1)))  # (U, U)

        l_global = self.pair_loss(self.model.logits(img, g), pos_gc)
        l_img_cap = self.pair_loss(self.model.logits(img, c), pos_ic)
        l_img_tgt = self.pair_loss(self.model.logits(img, t), pos_it)
        l_cap_tgt = self.pair_loss(self.model.logits(c, t), pos_ct)

        total = (h.w_global * l_global + h.w_cap * l_img_cap
                 + h.w_tgt * l_img_tgt + h.w_ct * l_cap_tgt)
        if not total.requires_grad:
            total = total + self._zero_loss()
        losses = {
            "global": l_global,
            "img_cap": l_img_cap,
            "img_tgt": l_img_tgt,
            "cap_tgt": l_cap_tgt,
        }
        return total, losses

    def _zero_loss(self) -> torch.Tensor:
        """Graph-connected 0 so a skipped batch still runs a full backward pass on every rank."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        if not params:
            return torch.zeros((), device=self.device)
        return sum(p.sum() for p in params) * 0.0

    def on_after_backward(self):
        """Surface trainable parameters that did not participate in this step (DDP raises later)."""
        missing = [
            name
            for name, p in self.model.named_parameters()
            if p.requires_grad and p.grad is None
        ]
        if missing:
            warnings.warn(
                "trainable parameters received no gradient in this step: " + ", ".join(missing)
            )

    def _shared_step(self, batch, batch_idx, stage: str):
        total, losses = self.common_step(batch)
        if torch.is_tensor(total) and not torch.isfinite(total):
            # a bad sample slipped through the data-side checks: skip the batch instead of
            # backpropagating NaN/Inf and permanently poisoning the weights. Keeping a
            # graph-connected zero (instead of returning None) makes every DDP rank run the
            # same backward pass, so one poisoned rank cannot deadlock the others.
            warnings.warn(f"non-finite {stage} loss at batch {batch_idx}; skipping batch")
            total, losses = self._zero_loss(), {}
        bs = batch["images"].shape[0]
        self.log(f"{stage}_loss", total, prog_bar=True, on_epoch=True, batch_size=bs)
        for name, value in losses.items():
            self.log(f"{stage}_loss_{name}", value.detach(), on_epoch=True, batch_size=bs)
        return total

    def on_train_start(self):
        self.model.train()

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "val")

    def configure_optimizers(self):
        # same grouping as main.py: no weight decay on 1-d params, norms, biases, logit_scale
        exclude = (
            lambda n, p: p.ndim < 2
            or "bn" in n
            or "ln" in n
            or "bias" in n
            or "logit_scale" in n
        )
        include = lambda n, p: not exclude(n, p)

        named_parameters = list(self.model.named_parameters())
        gain_or_bias_params = [
            p for n, p in named_parameters if exclude(n, p) and p.requires_grad
        ]
        rest_params = [
            p for n, p in named_parameters if include(n, p) and p.requires_grad
        ]

        optimizer = torch.optim.AdamW(
            [
                {"params": gain_or_bias_params, "weight_decay": 0.0},
                {"params": rest_params, "weight_decay": self.weight_decay},
            ],
            lr=self.learning_rate,
            betas=(0.9, 0.98),
            eps=1e-6,
        )

        total = self.trainer.estimated_stepping_batches
        if not isinstance(total, (int, float)) or not math.isfinite(total) or total <= 0:
            total = self.warmup_steps + 100_000
        total = int(total)
        min_ratio = 0.02

        def lr_lambda(step):
            if step < self.warmup_steps:
                return step / max(1, self.warmup_steps)
            p = min(1.0, (step - self.warmup_steps) / max(1, total - self.warmup_steps))
            return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


class MyLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_argument("--ckpt_path", type=str, default=None,
                            help="Exact resume: restore weights, optimizer, scheduler, epoch and "
                                 "global_step from this Lightning checkpoint (e.g. last.ckpt). "
                                 "This Lightning version does NOT accept --trainer.ckpt_path.")
        # Weights & Biases tracking (see `use_wandb` in config-reasoning.yaml)
        parser.add_argument("--use_wandb", action="store_true",
                            help="Log losses, metrics, lr and hparams to W&B")
        parser.add_argument("--wandb_project", type=str, default="open-vlm")
        parser.add_argument("--wandb_entity", type=str, default=None)
        parser.add_argument("--wandb_offline", action="store_true",
                            help="Run W&B offline (sync later with `wandb sync`)")


class MetricsCSVCallback(Callback):
    """Writes epoch-level train/val losses to metrics.csv in the log directory.

    One row per epoch: `epoch`, the total train/val loss, then every loss component
    (the values Lightning aggregates over the epoch via ``self.log(..., on_epoch=True)``).
    """

    def __init__(self, components: Optional[List[str]] = None, log_dir: Optional[str] = None):
        super().__init__()
        self._components = components or []
        self._fixed_log_dir = log_dir
        self.metrics_path = None
        self._writer = None
        self._file = None

    def _init_writer(self, log_dir, components):
        self.metrics_path = Path(log_dir) / "metrics.csv"
        self._file = open(self.metrics_path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._keys = ["train_loss", "val_loss"] + [
            f"{st}_loss_{n}" for n in components for st in ("train", "val")
        ]
        self._writer.writerow(["epoch"] + self._keys)

    def on_fit_start(self, trainer, pl_module):
        # Resolve the log dir BEFORE the rank gate: with an attached logger, `trainer.log_dir`
        # is a collective (it broadcasts rank 0's dirpath). Calling it on rank 0 alone
        # desyncs the NCCL sequence and deadlocks the group at the next barrier.
        log_dir = self._fixed_log_dir or trainer.log_dir or trainer.default_root_dir
        if not trainer.is_global_zero:
            return
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self._init_writer(log_dir, self._components)

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero or self._writer is None:
            return
        if trainer.sanity_checking:
            # Lightning's pre-training sanity validation also fires this hook; keep the
            # CSV strictly one row per trained epoch.
            return
        epoch = trainer.current_epoch
        row = []
        for k in self._keys:
            v = trainer.callback_metrics.get(k)
            row.append(v.item() if v is not None else "")
        self._writer.writerow([epoch] + row)
        self._file.flush()


def _config_get(config, key: str, default=None):
    """Read a top-level CLI option from either a dict or a jsonargparse Namespace."""
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _resolve_no_wandb_log_dir(trainer) -> Path:
    """Fixed log directory for no-W&B runs (deterministic name, so every DDP rank agrees)."""
    d = Path(trainer.default_root_dir) / "lightning_logs" / "no_wandb"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cli_main(default_config_filename="./config-reasoning.yaml"):
    save_config_fn = default_config_filename.replace(".yaml", "-latest.yaml")

    cli = MyLightningCLI(
        model_class=ReasoningLightningModule,
        datamodule_class=ReasoningDataModule,
        save_config_kwargs=dict(
            config_filename=save_config_fn,
            overwrite=True,
        ),
        trainer_defaults=dict(
            accumulate_grad_batches=1,
            log_every_n_steps=10,
        ),
        parser_kwargs={"default_config_files": [default_config_filename]},
        seed_everything_default=0,
        run=False,
    )

    # Fail fast on a stuck rank: Lightning's default NCCL watchdog timeout is 30 minutes.
    # The loss graph here is FIXED (every trainable parameter is used on every rank on
    # every step), so find_unused_parameters stays off and steps cannot desync.
    if isinstance(cli.trainer.strategy, pl.strategies.DDPStrategy):
        cli.trainer.strategy._timeout = timedelta(minutes=5)

    ts = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    run_name = f"ReasoningFT_{ts}"

    try:
        config = dict(cli.config)
    except Exception:
        config = {}

    use_wandb = bool(config.get("use_wandb", False))
    if use_wandb:
        try:
            from lightning.pytorch.loggers import WandbLogger
        except ImportError as exc:
            raise ImportError("use_wandb=true but `wandb` is not installed (`pip install wandb`)") from exc
        wandb_logger = WandbLogger(
            project=config.get("wandb_project") or "open-vlm",
            entity=config.get("wandb_entity") or None,
            name=run_name,
            tags="reasoning-captions,text-tower-finetune,siglip",
            offline=bool(config.get("wandb_offline", False)),
            save_dir=cli.trainer.default_root_dir,
            log_model=False,
        )
        cli.trainer.logger = wandb_logger
        hparams = {f"model/{k}": v for k, v in dict(cli.model.hparams).items()}
        hparams.update({f"data/{k}": v for k, v in dict(cli.datamodule.hparams).items()})
        hparams["trainer/precision"] = str(cli.trainer.precision)
        wandb_logger.log_hyperparams(hparams)
    else:
        # Drop the default CSVLogger: it would fight MetricsCSVCallback over metrics.csv
        # (two writers, different headers) and its header-rewrite crashes on the other's rows.
        from lightning.pytorch.loggers import CSVLogger
        if isinstance(cli.trainer.logger, CSVLogger):
            cli.trainer.logger = False

    if cli.trainer.logger is not None:
        try:
            cli.trainer.logger.experiment.name = run_name
        except Exception:
            pass
        if not use_wandb:
            cli.trainer.logger.log_hyperparams(cli.datamodule.hparams)

    # With no active logger, pin the run directory so the CSV, checkpoints and saved
    # config all land in one place (deterministic name, so every DDP rank agrees).
    no_wandb_log_dir = None
    if cli.trainer.logger is None:
        no_wandb_log_dir = Path(
            _config_get(cli.config, "no_wandb_log_dir") or _resolve_no_wandb_log_dir(cli.trainer)
        )
        for cb in cli.trainer.callbacks:
            if isinstance(cb, ModelCheckpoint) and cb.dirpath is None:
                cb.dirpath = str(no_wandb_log_dir / "checkpoints")

    cli.trainer.callbacks.append(ModelCheckpoint(
        monitor="val_loss", mode="min", save_top_k=2, save_last=True, every_n_epochs=1,
    ))
    cli.trainer.callbacks.append(
        MetricsCSVCallback(components=["global", "img_cap", "img_tgt", "cap_tgt"],
                           log_dir=None if cli.trainer.logger is not None else str(no_wandb_log_dir))
    )

    dirname_cfg = Path(default_config_filename).parent
    log_root = Path(cli.trainer.log_dir) if cli.trainer.logger is not None else no_wandb_log_dir
    dir_log_cfg = log_root / dirname_cfg
    dir_log_cfg.mkdir(parents=True, exist_ok=True)

    cli.trainer.fit(
        model=cli.model,
        datamodule=cli.datamodule,
        # Lightning 2.6: resume is a fit() argument; Trainer(ckpt_path=...) raises TypeError
        ckpt_path=_config_get(cli.config, "ckpt_path") or None,
    )


if __name__ == "__main__":
    # config lives next to this script (src/config-reasoning.yaml); resolve it from __file__
    # so the entry point works from any checkout/user instead of a hardcoded home directory
    _cfg = Path(__file__).resolve().parent / "config-reasoning.yaml"
    config_fn = str(_cfg) if _cfg.is_file() else "./config-reasoning.yaml"

    if torch.cuda.is_available() and torch.cuda.get_device_name(device=0) == "NVIDIA A100 80GB PCIe":
        torch.set_float32_matmul_precision("highest")
        print("Superfast mode enabled (TF32)")
    else:
        torch.set_float32_matmul_precision("high")

    cli_main(config_fn)
