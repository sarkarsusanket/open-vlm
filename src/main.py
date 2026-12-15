import os
os.environ['CUDA_VISIBLE_DEVICES'] = "5"
# NCCL 2.30.x on this driver/fabric setup cannot bind NVLink SHARP (NVLS) multicast
# memory ("Failed to bind NVLS ... CUDA error 401"); fall back to regular P2P/SHM rings
os.environ.setdefault('NCCL_NVLS_ENABLE', '0')
# Reduce CUDA allocator fragmentation (the OOM message itself suggests it); harmless otherwise
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import csv
import math
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.callbacks import Callback, ModelCheckpoint

from model import get_model
from loss import (
    build_pair_loss,
    CounterfactualMarginLoss,
    ThresholdLoss,
    UniformityLoss,
    SilhouetteLoss,
    CrossLingualConsistencyLoss,
)
from data import CLIPDataModule

torch.set_float32_matmul_precision("high")


class CLIPLightningModule(pl.LightningModule):
    """End-to-end vision-language backbone (OpenAI CLIP ViT-B/16 | ViT-B/32, or
    SigLIP2 google/siglip2-*) on the raw aerial data.

    Both towers are unfrozen; the shared embedding space is ``embed_dim``: the native
    512-d joint space for OpenAI CLIP, and the 256-d space produced by SigLIP2's shared
    joint head (768 -> 256) for SigLIP2. The image summary (CLS / pooled head) is used
    for every text<->image loss and the patch tokens feed the region loss wherever masks
    are given. The OpenAI text tower pools at the EOS token (right padding, pad == EOS);
    the SigLIP2 text tower is bidirectional and pools at the last position.
    """

    def __init__(
        self,
        # vision-language backbone (one source of truth; linked to the datamodule)
        image_model_name: str = "ViT-B/16",  # ViT-B/16 | ViT-B/32 | google/siglip2-base-patch32-256
        weights_dir: str = "/data/ssarkar/vlm/weights/openai-clip",  # OpenAI CLIP .pt (SigLIP2 loads from HF)
        embed_dim: int = 512,  # shared joint space: 512 = OpenAI CLIP native; 256 = SigLIP2 shared head
        image_resolution: int = 224,
        context_length: int = 77,
        tokenizer_name: str = "openai/clip-vit-base-patch16",
        # training
        learning_rate: float = 1e-5,
        weight_decay: float = 0.1,
        warmup_steps: int = 2000,
        # losses
        loss_type: Literal["clip", "siglip"] = "clip",
        use_mrl: bool = True,  # Matryoshka: apply contrastive losses on the nested prefixes in
                               # mrl_dims (geometry losses run only at full width)
        mrl_dims: List[int] = [64, 128, 256],  # nested widths (full embed_dim is always added last)
        use_masks: bool = True,  # True -> load masks and add the region-level loss
        use_hard_negatives: bool = True,  # dense cf hard negatives (data side)
        use_keywords: bool = True,  # keyword positive/negative groups (data side)
        w_global: float = 1.0,  # summary caption <-> image CLS
        w_translated: float = 0.1,  # translated summary <-> image CLS (only rows that have one)
        w_translated_consistency: float = 0.0,  # translated summary <-> English summary
        w_dense: float = 1.0,  # individual dense sentences <-> image (multi-positive contrastive)
        w_dense_cap: float = 1.0,  # whole dense caption <-> image (GCL)
        w_dense_cap_cf: float = 0.5,  # whole dense caption (pos) vs. whole counterfactual
                                      # paragraph (neg) <-> image
        w_region: float = 1.0,  # only used when use_masks is True
        # counterfactual margin loss (applied to the dense sentences and the keywords)
        w_counter: float = 1.0,
        counter_margin: float = 0.5,
        counter_tau: float = 0.1,
        # threshold (hinge-squared) loss on positive / negative similarities
        w_threshold: float = 0.3,
        threshold_pos: float = 0.5,
        threshold_neg: float = 0.1,
        # geometry regularisers
        w_uniform: float = 0.2,
        w_silhouette: float = 0.0,
        region_min_coverage: float = 0.1,  # a patch belongs to a region if >= this fraction is masked
    ) -> None:
        super().__init__()

        self.save_hyperparameters()

        # SigLIP: scale = log(10), learnable bias = -10 (paper init); CLIP: scale = log(1/0.07), no bias
        if loss_type == "siglip":
            logit_kwargs = dict(logit_scale_init=math.log(10.0), logit_bias_init=-10.0)
        else:
            logit_kwargs = {}

        self.model = get_model(
            image_model_name=image_model_name,
            weights_dir=weights_dir,
            joint_dim=embed_dim,  # SigLIP2: shared joint space (768 -> embed_dim head); CLIP: native 512
            **logit_kwargs,
        )
        # get_model() returns the model in eval mode (its inference default); flip to train
        # at construction so Lightning's "modules in eval mode" check (which runs before
        # on_train_start) sees train mode. No numerical effect for CLIP (no dropout / BN);
        # Lightning still switches to eval around each validation round.
        self.model.train()

        self.pair_loss = build_pair_loss(loss_type)  # SigLIP or CLIP multi-positive contrastive
        self.counter_loss = CounterfactualMarginLoss(margin=counter_margin, tau=counter_tau)
        self.threshold_loss = ThresholdLoss(t_pos=threshold_pos, t_neg=threshold_neg)
        self.uniform_loss = UniformityLoss()
        self.silhouette_loss = SilhouetteLoss()
        self.consistency_loss = CrossLingualConsistencyLoss()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps

    def _region_embeddings(self, patches: torch.Tensor, cov: torch.Tensor):
        """Pool patch tokens inside every mask.

        patches (B, P, D), cov (B, K, g, g) with P == g*g. Returns L2-normalised region
        embeddings (B, K, D) and a (B, K) bool telling which regions are still visible in the crop.
        Weights are the masked fraction of every patch, ignoring patches below
        `region_min_coverage`; if that leaves nothing (small object) the single most covered patch is used.
        """
        c = cov.flatten(2).to(patches.dtype)  # (B, K, P)
        visible = c.amax(-1) > 0
        w = c * (c >= self.hparams.region_min_coverage)
        tiny = visible & (w.sum(-1) == 0)
        if tiny.any():
            top = F.one_hot(c.argmax(-1), c.shape[-1]).to(c.dtype)
            w = torch.where(tiny.unsqueeze(-1), top, w)
        p = F.normalize(patches, dim=-1)  # unit patches: no single high-norm token can dominate
        emb = torch.bmm(w, p) / w.sum(-1, keepdim=True).clamp_min(1e-6)
        return F.normalize(emb, dim=-1), visible

    def enc_text(self, tokens) -> torch.Tensor:
        """L2-normalised EOS-pooled text embeddings for a tokenised group (input_ids/attention_mask)."""
        return F.normalize(self.model.encode_text(tokens), dim=-1)

    @staticmethod
    def _positive_points(img: torch.Tensor, groups):
        """(z, labels) over the image CLS tokens plus every positive text embedding.

        Each positive text column is assigned to the first image it is a positive for, so all
        points of one image form a cluster (used by the silhouette loss). Returns (None, None)
        when there is nothing to cluster.
        """
        zs = [img]
        labels = [torch.arange(img.shape[0], device=img.device)]
        for text_emb, pos in groups:
            if text_emb.shape[0] == 0 or not bool(pos.any()):
                continue
            has = pos.any(0)
            owner = pos.to(torch.long).argmax(0)
            zs.append(text_emb[has])
            labels.append(owner[has])
        z, lab = torch.cat(zs, 0), torch.cat(labels, 0)
        if z.shape[0] < 3 or int(lab.max()) < 1:
            return None, None
        return z, lab

    @staticmethod
    def _mrl_dims(h, full_dim: int) -> List[int]:
        """Nested prefix widths for Matryoshka training (full width always included, ascending)."""
        if not getattr(h, "use_mrl", False):
            return [full_dim]
        dims = {int(d) for d in (h.mrl_dims or []) if 0 < int(d) <= full_dim}
        dims.add(full_dim)
        return sorted(dims)

    def calculate_losses(self, batch, img, patches, h, B, use_regions) -> Tuple:
        full_dim = img.shape[-1]
        dims = self._mrl_dims(h, full_dim)
        mrl = bool(getattr(h, "use_mrl", False)) and len(dims) > 1

        eye = torch.eye(B, dtype=torch.bool, device=img.device)
        dev = img.device
        ar = torch.arange(B, device=dev)

        # ---- embeddings, computed once at full width and re-sliced for every MRL prefix ----
        # Every text group is tokenised on the data side (batch["*_tokens"] = input_ids/attention_mask).
        emb: Dict[str, torch.Tensor] = {}
        if ((h.w_global > 0 or h.w_translated_consistency > 0) and "global_tokens" in batch):
            emb["global"] = self.enc_text(batch["global_tokens"])
        if (h.w_translated > 0 or h.w_translated_consistency > 0) and "translated_tokens" in batch:
            emb["translated"] = self.enc_text(batch["translated_tokens"])
        if (h.w_dense_cap > 0 or h.w_dense_cap_cf > 0) and "cap_tokens" in batch:
            emb["cap"] = self.enc_text(batch["cap_tokens"])
        if h.w_dense_cap_cf > 0 and "cf_cap_tokens" in batch and "cap_tokens" in batch:
            emb["cf_cap"] = self.enc_text(batch["cf_cap_tokens"])
        if h.w_dense > 0 and "dense_tokens" in batch:
            emb["dense"] = self.enc_text(batch["dense_tokens"])
        if h.use_keywords and "kw_tokens" in batch:
            emb["kw"] = self.enc_text(batch["kw_tokens"])
        region_txt = region_valid = region_pos = None
        if use_regions:
            r_emb, visible = self._region_embeddings(patches, batch["region_cov"])
            emb["region"] = r_emb
            region_txt = self.enc_text(batch["region_tokens"])
            # a region is a valid query only if it is visible in the crop and has a text target
            region_valid = visible & (batch["region_txt"] >= 0)
            region_pos = (F.one_hot(batch["region_txt"][region_valid], region_txt.shape[0]).bool()
                          if region_valid.any() else None)

        def sl(x: torch.Tensor, d: int) -> torch.Tensor:
            # Matryoshka prefix: keep the first d dims and re-normalise (identity at full width)
            return x if d >= x.shape[-1] else F.normalize(x[..., :d], dim=-1)

        def loss_at(d: int, is_full: bool) -> Dict[str, torch.Tensor]:
            se = {k: sl(v, d) for k, v in emb.items()}
            i = sl(img, d)
            out: Dict[str, torch.Tensor] = {}
            uni: List[torch.Tensor] = []   # text embeddings fed to the uniformity loss
            pg: List[Tuple[torch.Tensor, torch.Tensor]] = []  # (text, pos) fed to the silhouette loss

            # 1) GCL: global contrastive loss (summary caption <-> image CLS)
            if "global" in se and h.w_global > 0:
                out["global"] = self.pair_loss(self.model.logits(i, se["global"]), eye)

            # 1b) multilingual GCL: translated summary <-> image CLS. Only the rows that actually
            # have a translation are positives (translated_img maps each translation to its image);
            # images without one still act as negatives, and translations of other images are
            # negatives too, so this stays a normal in-batch contrastive loss.
            # 1c) cross-lingual consistency: each translated summary should match its English
            # source; averaged over translations so the scale does not depend on coverage.
            if "translated" in se:
                tr = se["translated"]
                tr_img = batch["translated_img"].to(dev)
                if h.w_translated > 0:
                    pos = torch.zeros(B, tr.shape[0], dtype=torch.bool, device=dev)
                    pos[tr_img, torch.arange(tr.shape[0], device=dev)] = True
                    out["translated"] = self.pair_loss(self.model.logits(i, tr), pos)
                if "global" in se and h.w_translated_consistency > 0:
                    out["translated_consistency"] = self.consistency_loss(
                        se["global"][tr_img], tr)

            # 2a) whole dense caption <-> image (GCL over the full caption)
            if "cap" in se and h.w_dense_cap > 0:
                out["dense_cap"] = self.pair_loss(self.model.logits(i, se["cap"]), eye)

            # 2c) whole-paragraph contrastive: the dense paragraph is the positive, the whole
            # counterfactual paragraph (a pure negative bank) and the other in-batch paragraphs
            # are negatives. cf_cap_tokens is already a compact bank of the non-empty paragraphs.
            if "cap" in se and "cf_cap" in se and h.w_dense_cap_cf > 0:
                bank = torch.cat([se["cap"], se["cf_cap"]], 0)  # (B + C, d); cols 0..B-1 positive
                pos = torch.zeros(B, bank.shape[0], dtype=torch.bool, device=dev)
                pos[ar, ar] = True
                out["dense_cap_cf"] = self.pair_loss(self.model.logits(i, bank), pos)
                uni.append(bank)

            # 2b) dense sentences: multi-positive contrastive + counterfactual margin + threshold
            if "dense" in se:
                dt = se["dense"]
                out["dense"] = self.pair_loss(self.model.logits(i, dt), batch["dense_pos"])
                uni.append(dt)
                pg.append((dt, batch["dense_pos"]))
                if h.w_counter > 0:
                    out["dense_counter"] = self.counter_loss(i, dt, batch["dense_pos"], batch["dense_neg"])
                if h.w_threshold > 0:
                    out["dense_threshold"] = self.threshold_loss(i, dt, batch["dense_pos"], batch["dense_neg"])

            # 3) keywords: positive combinations vs. absent / swapped-keyword negatives
            if "kw" in se:
                kt = se["kw"]
                uni.append(kt)
                pg.append((kt, batch["kw_pos"]))
                if h.w_counter > 0:
                    out["kw_counter"] = self.counter_loss(i, kt, batch["kw_pos"], batch["kw_neg"])
                if h.w_threshold > 0:
                    out["kw_threshold"] = self.threshold_loss(i, kt, batch["kw_pos"], batch["kw_neg"])

            # 4) region: masked patches <-> keyword text (only with masks)
            if "region" in se and region_pos is not None:
                rt = sl(region_txt, d)
                out["region"] = self.pair_loss(self.model.logits(se["region"][region_valid], rt), region_pos)

            # 5) uniformity (images and texts averaged). Geometry terms are full-width only:
            # running them for every Matryoshka prefix repeats O(N^2) work with little benefit.
            if is_full and h.w_uniform > 0:
                u = self.uniform_loss(i)
                if uni:
                    u = 0.5 * (u + self.uniform_loss(torch.cat(uni, 0)))
                out["uniform"] = u

            # 6) silhouette (image CLS + positive texts, clustered per image)
            if is_full and h.w_silhouette > 0:
                z, lab = self._positive_points(i, pg)
                if z is not None:
                    out["silhouette"] = self.silhouette_loss(z, lab)

            return out

        weights = {
            "global": h.w_global, "translated": h.w_translated,
            "translated_consistency": h.w_translated_consistency,
            "dense_cap": h.w_dense_cap, "dense_cap_cf": h.w_dense_cap_cf,
            "dense": h.w_dense, "dense_counter": h.w_counter, "dense_threshold": h.w_threshold,
            "kw_counter": h.w_counter, "kw_threshold": h.w_threshold,
            "region": h.w_region, "uniform": h.w_uniform, "silhouette": h.w_silhouette,
        }

        # final loss = plain sum when MRL is off; when it is on, the same weighted losses are
        # summed across every nested prefix (Matryoshka sum-of-losses). Per-dim losses are logged
        # with a `_d<dim>` suffix so metrics.csv shows every granularity.
        total = torch.zeros((), device=dev)
        flat: Dict[str, torch.Tensor] = {}
        for d in dims:
            is_full = d >= full_dim
            for name, value in loss_at(d, is_full).items():
                total = total + weights[name] * value
                flat[f"{name}_d{d}" if mrl else name] = value
        if not total.requires_grad:
            total = total + self._zero_loss()
        return total, flat

    def common_step(self, batch, batch_idx) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.hparams
        images = batch["images"]
        B = images.shape[0]
        use_regions = h.use_masks and h.w_region > 0 and "region_cov" in batch

        patches = None
        if use_regions:
            cls, patches = self.model.encode_image(images, return_patches=True)
        else:
            cls = self.model.encode_image(images)
        img = F.normalize(cls, dim=-1)

        return self.calculate_losses(batch, img, patches, h, B, use_regions)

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
        total, losses = self.common_step(batch, batch_idx)
        if torch.is_tensor(total) and not torch.isfinite(total):
            # a bad sample slipped through the data-side checks: skip the batch instead of
            # backpropagating NaN/Inf and permanently poisoning the weights. Keeping a
            # graph-connected zero (instead of returning None) makes every DDP rank run the same
            # backward pass, so one poisoned rank cannot deadlock the others.
            warnings.warn(f"non-finite {stage} loss at batch {batch_idx}; skipping batch")
            total, losses = self._zero_loss(), {}
        bs = batch["images"].shape[0]
        self.log(f"{stage}_loss", total, prog_bar=True, on_epoch=True, batch_size=bs)
        for name, value in losses.items():
            self.log(f"{stage}_loss_{name}", value.detach(), on_epoch=True, batch_size=bs)
        return total

    def on_train_start(self):
        # get_model() hands the model back in eval mode (its inference default); put it in
        # train mode for fitting. Numerically a no-op for CLIP (no dropout / BatchNorm),
        # but it clears Lightning's "N module(s) in eval mode" warning. Lightning restores
        # this mode after every validation round. (LightningModule hook: no arguments,
        # unlike the Callback hook of the same name.)
        self.model.train()

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "val")

    def configure_optimizers(self):
        # "ln" matches the OpenAI CLIP layernorms (ln_pre/ln_post); "norm" the SigLIP2 ones
        # (post_layernorm / final_layer_norm / layer_norm1 / head.layernorm)
        exclude = (
            lambda n, p: p.ndim < 2
            or "bn" in n
            or "ln" in n
            or "norm" in n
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
        parser.add_argument("--watchmodel", action="store_true")
        parser.add_argument("--ckpt_path", type=str, default=None,
                            help="Exact resume: restore weights, optimizer, scheduler, epoch and "
                                 "global_step from this Lightning checkpoint (e.g. last.ckpt)")
        parser.add_argument("--init_ckpt_path", type=str, default=None,
                            help="Warm start: load only the model weights from this checkpoint and "
                                 "start a fresh optimizer/scheduler/epoch (fine-tune from a ckpt)")
        # Weights & Biases tracking (see `use_wandb` in config.yaml)
        parser.add_argument("--use_wandb", action="store_true",
                            help="Log losses, metrics, GPU utilisation, lr and hparams to W&B")
        parser.add_argument("--wandb_project", type=str, default="esri-vlm")
        parser.add_argument("--wandb_entity", type=str, default=None)
        parser.add_argument("--wandb_tags", type=str, default=None,
                            help="Comma-separated W&B tags")
        parser.add_argument("--wandb_offline", action="store_true",
                            help="Run W&B offline (sync later with `wandb sync`)")
        parser.add_argument("--wandb_every_n_steps", type=int, default=50,
                            help="How often to sample GPU/CPU/RAM metrics")
        # one source of truth: these are set under `model:` and forwarded to the datamodule
        parser.link_arguments("model.image_model_name", "data.image_model_name")
        parser.link_arguments("model.image_resolution", "data.image_resolution")
        parser.link_arguments("model.context_length", "data.context_length")
        parser.link_arguments("model.tokenizer_name", "data.tokenizer_name")
        parser.link_arguments("model.use_masks", "data.use_masks")
        parser.link_arguments("model.use_hard_negatives", "data.use_hard_negatives")
        parser.link_arguments("model.use_keywords", "data.use_keywords")
        # a loss with weight 0 is switched off on the data side too (no tokenizing / negatives)
        parser.link_arguments("model.w_dense", "data.use_dense", compute_fn=lambda w: w > 0)
        parser.link_arguments(
            ("model.w_translated", "model.w_translated_consistency"), "data.use_translated",
            compute_fn=lambda gcl, consistency: gcl > 0 or consistency > 0)
        parser.link_arguments("model.w_dense_cap_cf", "data.use_cf_cap",
                              compute_fn=lambda w: w > 0)


class MetricsCSVCallback(Callback):
    """Writes epoch-level train/val losses to metrics.csv in the log directory.

    One row per epoch: `epoch`, the total train/val loss, then every enabled loss component
    (the values Lightning aggregates over the epoch via ``self.log(..., on_epoch=True)``).
    """

    def __init__(self, log_dir: Optional[str] = None):
        super().__init__()
        self._fixed_log_dir = log_dir
        self.metrics_path = None
        self._writer = None
        self._file = None

    def _init_writer(self, log_dir, components):
        self._components = components
        self.metrics_path = Path(log_dir) / "metrics.csv"
        self._file = open(self.metrics_path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._keys = ["train_loss", "val_loss"] + [
            f"{st}_loss_{n}" for n in self._components for st in ("train", "val")
        ]
        self._writer.writerow(["epoch"] + self._keys)

    def on_fit_start(self, trainer, pl_module):
        # Resolve the log dir BEFORE the rank gate. With an attached logger, `trainer.log_dir`
        # is a *collective*: it broadcasts rank 0's dirpath to the whole group
        # (Trainer.log_dir -> strategy.broadcast -> broadcast_object_list). Calling it on
        # rank 0 alone while the other ranks skip it desyncs the NCCL sequence and deadlocks
        # the process group at the next barrier (the 5-GPU startup hang). Lightning's own
        # docstring: "You must call this on all processes. Failing to do so will cause your
        # program to stall forever." The CSV write below stays rank-0 only.
        log_dir = self._fixed_log_dir or trainer.log_dir or trainer.default_root_dir
        if not trainer.is_global_zero:
            return
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        hp = pl_module.hparams
        components = [
            n for n, on in (
                ("global", hp.w_global > 0),
                ("translated", hp.w_translated > 0),
                ("translated_consistency", hp.w_translated_consistency > 0),
                ("dense_cap", hp.w_dense_cap > 0),
                ("dense_cap_cf", hp.w_dense_cap_cf > 0),
                ("dense", hp.w_dense > 0),
                ("dense_counter", hp.w_dense > 0 and hp.w_counter > 0),
                ("dense_threshold", hp.w_dense > 0 and hp.w_threshold > 0),
                ("kw_counter", hp.use_keywords and hp.w_counter > 0),
                ("kw_threshold", hp.use_keywords and hp.w_threshold > 0),
                ("region", hp.use_masks and hp.w_region > 0),
                ("uniform", hp.w_uniform > 0),
                ("silhouette", hp.w_silhouette > 0),
            ) if on
        ]
        # Matryoshka: one column per (prefix width, component), matching the `_d<dim>` log keys.
        # Geometry terms only run at full width, so they get a single `_d<full>` column.
        dims = CLIPLightningModule._mrl_dims(hp, hp.embed_dim)
        if getattr(hp, "use_mrl", False) and len(dims) > 1:
            full_only = {"uniform", "silhouette"}
            per_dim = [n for n in components if n not in full_only]
            components = ([f"{n}_d{d}" for d in dims for n in per_dim]
                          + [f"{n}_d{dims[-1]}" for n in components if n in full_only])
        self._init_writer(log_dir, components)

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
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


class SystemMetricsCallback(Callback):
    """Logs GPU utilisation / memory, host CPU+RAM, throughput and learning rates.

    Everything goes through ``pl_module.log_dict`` so it reaches whatever logger Lightning
    has attached (W&B, TensorBoard, ...). GPU numbers are sampled from NVML through torch,
    i.e. they cover every process on the device, not just this rank.
    """

    def __init__(self, every_n_steps: int = 50):
        super().__init__()
        self.every_n_steps = max(1, int(every_n_steps))
        self._batch_start = None
        self._epoch_start = None

    def on_fit_start(self, trainer, pl_module):
        if not trainer.is_global_zero or pl_module.logger is None:
            return
        total = sum(p.numel() for p in pl_module.parameters())
        trainable = sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        pl_module.logger.log_metrics(
            {"model/total_params": total, "model/trainable_params": trainable}, step=0
        )

    def on_train_epoch_start(self, trainer, pl_module):
        self._epoch_start = time.perf_counter()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._batch_start = time.perf_counter()

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        if not trainer.is_global_zero or trainer.global_step % self.every_n_steps != 0:
            return
        total = 0.0
        for p in pl_module.parameters():
            if p.grad is not None:
                total += p.grad.detach().float().pow(2).sum().item()
        pl_module.log("grad_norm", total ** 0.5, on_step=True, on_epoch=False)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero or trainer.global_step % self.every_n_steps != 0:
            return
        logs: Dict[str, float] = {}
        if self._batch_start is not None:
            dt = time.perf_counter() - self._batch_start
            bs = batch["images"].shape[0]
            logs["perf/step_time_s"] = dt
            logs["perf/samples_per_s"] = bs / max(dt, 1e-9)
        for i, opt in enumerate(trainer.optimizers):
            for j, pg in enumerate(opt.param_groups):
                key = f"lr/group_{i}_{j}" if len(trainer.optimizers) > 1 else f"lr/group_{j}"
                logs[key] = pg["lr"]
        if torch.cuda.is_available():
            utils = []
            for i in range(torch.cuda.device_count()):
                try:
                    u = float(torch.cuda.utilization(i))
                    logs[f"gpu/{i}_util_percent"] = u
                    utils.append(u)
                except Exception:
                    pass
                try:
                    free, total = torch.cuda.mem_get_info(i)
                    logs[f"gpu/{i}_mem_used_gb"] = (total - free) / 2**30
                    logs[f"gpu/{i}_mem_total_gb"] = total / 2**30
                    logs[f"gpu/{i}_mem_used_percent"] = 100.0 * (total - free) / max(total, 1)
                except Exception:
                    pass
                try:
                    logs[f"gpu/{i}_proc_alloc_gb"] = torch.cuda.memory_allocated(i) / 2**30
                    logs[f"gpu/{i}_proc_reserved_gb"] = torch.cuda.memory_reserved(i) / 2**30
                except Exception:
                    pass
            if utils:
                logs["gpu/util_mean"] = sum(utils) / len(utils)
                logs["gpu/util_max"] = max(utils)
        try:
            import psutil

            logs["system/cpu_percent"] = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            logs["system/ram_used_gb"] = (vm.total - vm.available) / 2**30
            logs["system/ram_total_gb"] = vm.total / 2**30
        except Exception:
            pass
        if logs:
            pl_module.log_dict(logs, on_step=True, on_epoch=False)

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero or self._epoch_start is None:
            return
        pl_module.log("perf/epoch_time_s", time.perf_counter() - self._epoch_start,
                      on_step=False, on_epoch=True)


def _config_get(config, key: str, default=None):
    """Read a top-level CLI option from either a dict or a jsonargparse Namespace."""
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _load_weights_into_model(model: torch.nn.Module, ckpt_path: str) -> None:
    """Load model weights from a Lightning checkpoint (or a plain CLIP/state-dict file).

    Only parameters are copied; optimizer / scheduler / loop state are intentionally not restored,
    so this is a warm start rather than an exact resume.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{ckpt_path}: no model weights (state_dict) found in checkpoint")
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}

    if not any(k.startswith("model.") for k in state):
        # a raw CLIP state dict uses the same keys without the leading "model." that
        # Lightning wrappers add
        state = {f"model.{k}": v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def _resolve_no_wandb_log_dir(trainer) -> Path:
    """Fixed log directory for no-W&B runs.

    With ``trainer.logger = False`` nothing else creates ``lightning_logs/version_N``
    directories, so a single fixed name keeps every DDP rank on the same path with no
    version-number race.  The MetricsCSVCallback only ever opens ``metrics.csv`` from
    rank 0, so a new no-W&B run truncates the previous one; point ``default_root_dir``
    (or ``no_wandb_log_dir``) at a fresh directory per run if you need to keep them.
    """
    d = Path(trainer.default_root_dir) / "lightning_logs" / "no_wandb"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cli_main(default_config_filename="./configs/default.yaml"):
    save_config_fn = default_config_filename.replace(".yaml", "-latest.yaml")

    cli = MyLightningCLI(
        model_class=CLIPLightningModule,
        datamodule_class=CLIPDataModule,
        save_config_kwargs=dict(
            config_filename=save_config_fn,
            overwrite=True,
        ),
        trainer_defaults={
            "accumulate_grad_batches": 16,
            "log_every_n_steps": 10,
        },
        parser_kwargs={"default_config_files": [default_config_filename]},
        seed_everything_default=0,
        run=False,
    )

    # Fail fast on a stuck rank: Lightning's default NCCL watchdog timeout is 30 minutes,
    # so a rank that dies mid-step (e.g. a CUDA OOM) makes its peers stall for half an
    # hour before aborting. 5 minutes is plenty for any legitimate collective here.
    # Override with CLIP_NCCL_TIMEOUT_MIN (e.g. 30 while diagnosing dataloader starvation,
    # so a transient I/O stall no longer kills the whole job).
    if isinstance(cli.trainer.strategy, pl.strategies.DDPStrategy):
        cli.trainer.strategy._timeout = timedelta(
            minutes=int(os.environ.get("CLIP_NCCL_TIMEOUT_MIN", "5")))
        # TEMP-DIAG (epoch-1 hang): the loss graph is data-dependent (region/text branches),
        # so a rank can end a step with fewer gradient-bearing params than its peers -> the
        # DDP reducer's allreduce sequence desyncs and the first training step deadlocks.
        # find_unused_parameters=True makes DDP reconcile the used-param set every step.
        # Remove once the step-1 hang is confirmed fixed and a 90-min soak passes.
        cli.trainer.strategy._ddp_kwargs["find_unused_parameters"] = True

    ts = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    run_name = f"CLIP_{ts}"

    try:
        config = dict(cli.config)
    except Exception:
        config = {}

    use_wandb = bool(config.get("use_wandb", False))
    if use_wandb:
        try:
            from lightning.pytorch.loggers import WandbLogger
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("use_wandb=true but `wandb` is not installed (`pip install wandb`)") from exc
        tags = config.get("wandb_tags")
        tags = [t.strip() for t in tags.split(",") if t.strip()] if isinstance(tags, str) and tags else None
        wandb_logger = WandbLogger(
            project=config.get("wandb_project") or "esri-vlm",
            entity=config.get("wandb_entity") or None,
            name=run_name,
            tags=tags,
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
        # No W&B. By this point Lightning has already attached its default logger (a
        # CSVLogger here, since tensorboard is not installed — created in Trainer.__init__,
        # so `logger is None` never holds). It would fight MetricsCSVCallback over the
        # same metrics.csv (two writers, different headers) and its header-rewrite crashes
        # on the other's rows. Drop the default CSVLogger; keep a user-provided logger.
        from lightning.pytorch.loggers import CSVLogger
        if isinstance(cli.trainer.logger, CSVLogger):
            cli.trainer.logger = False

    if cli.trainer.logger is not None:
        try:
            cli.trainer.logger.experiment.name = run_name
        except Exception:
            pass
        if not use_wandb:  # W&B already received the full merged hparams above
            cli.trainer.logger.log_hyperparams(cli.datamodule.hparams)

    # With no active logger, pin the run directory so the CSV, checkpoints and saved
    # config all land in one place instead of the project root (deterministic name, so
    # every DDP rank agrees without a handshake).
    no_wandb_log_dir = None
    if cli.trainer.logger is None:
        no_wandb_log_dir = Path(
            config.get("no_wandb_log_dir") or _resolve_no_wandb_log_dir(cli.trainer)
        )
        for cb in cli.trainer.callbacks:
            if isinstance(cb, ModelCheckpoint) and cb.dirpath is None:
                cb.dirpath = str(no_wandb_log_dir / "checkpoints")

    cli.trainer.callbacks.append(
        MetricsCSVCallback(log_dir=None if cli.trainer.logger is not None else str(no_wandb_log_dir))
    )
    cli.trainer.callbacks.append(
        SystemMetricsCallback(every_n_steps=config.get("wandb_every_n_steps", 50))
    )

    dirname_cfg = Path(default_config_filename).parent
    log_root = Path(cli.trainer.log_dir) if cli.trainer.logger is not None else no_wandb_log_dir
    dir_log_cfg = log_root / dirname_cfg
    dir_log_cfg.mkdir(parents=True, exist_ok=True)

    ckpt_path = _config_get(cli.config, "ckpt_path") or None
    init_ckpt_path = _config_get(cli.config, "init_ckpt_path") or None
    if ckpt_path and init_ckpt_path:
        raise ValueError("use either ckpt_path (exact resume) or init_ckpt_path (weights-only warm "
                         "start), not both")
    for label, path in (("ckpt_path", ckpt_path), ("init_ckpt_path", init_ckpt_path)):
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(f"{label}={path!r} does not exist (is it a checkpoint file?)")

    if init_ckpt_path is not None:
        _load_weights_into_model(cli.model, init_ckpt_path)
        print(f"[checkpoint] warm-started model weights from {init_ckpt_path} "
              f"(optimizer/scheduler/epoch reset)")

    cli.trainer.fit(
        model=cli.model,
        datamodule=cli.datamodule,
        ckpt_path=ckpt_path,
    )


if __name__ == "__main__":
    # config lives next to this script (src/config.yaml); resolve it from __file__ so the
    # entry point works from any checkout/user instead of a hardcoded home directory
    _cfg = Path(__file__).resolve().parent / "config.yaml"
    config_fn = str(_cfg) if _cfg.is_file() else "./configs/default.yaml"

    if torch.cuda.is_available() and torch.cuda.get_device_name(device=0) == "NVIDIA A100 80GB PCIe":
        torch.set_float32_matmul_precision("highest")
        print("Superfast mode enabled (TF32)")
    else:
        torch.set_float32_matmul_precision("high")

    cli_main(config_fn)
