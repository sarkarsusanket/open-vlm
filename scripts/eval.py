"""
Image-Text Cross-Modal Evaluation Script (Class folders + Parquet captions + Segmentation, with MRL)

Supports the TWO checkpoint families trained by `src/main.py` (auto-detected from the
Lightning checkpoint's state-dict layout):

1. **OpenAI CLIP full fine-tune** (e.g. `open-vlm/op4kjuv7/.../epoch=18-step=19836.ckpt`):
    state_dict keys carry the `model.` prefix (Lightning LightningModule wrapper) over
    the official flat CLIP layout: `model.visual.*`, `model.token_embedding.*`,
    `model.text_projection`, `model.transformer.resblocks.*`, `model.logit_scale`,
    `model.logit_bias` (the latter present because the run uses the SigLIP loss).
    Variants: ViT-B/16 (224px, 14x14 patches) | ViT-B/32 (224px, 7x7 patches).
    512-d L2-normalised joint space; text pooled at the EOS token.

2. **SigLIP2 full fine-tune** (e.g. `open-vlm/1a597ynh/.../epoch=3-step=8356.ckpt`):
    state_dict keys carry the `model.` prefix over `model.vision_tower.*` (HF
    SiglipVisionModel), `model.text_tower.*` (HF SiglipTextModel), `model.joint_head.*`
    (the shared 768 -> embed_dim head) and `model.logit_scale` / `model.logit_bias`.
    e.g. google/siglip2-base-patch32-256 (256px, 8x8 patches), Gemma tokenizer,
    bidirectional text tower pooled at the last position.

Both are evaluated through the SAME interface (L2-normalised `encode_image` /
`encode_text`), so all similarities below are plain cosines (the learned
logit_scale/logit_bias are not applied — they only shaped the training loss).

Evaluation categories (all under BENCHMARK_ROOT=/data/ssarkar/vlm/eval):
  1. image-class/   class subfolders           -> Acc@1/5, T2I/I2T retrieval
  2. image-cap/     *.parquet (image+caption)  -> 1:1 T2I/I2T retrieval
  3. image-seg/     *.parquet (image+mask+caption)
                    -> patch-level segmentation via patch-token similarity:
                       threshold sweep (top-k% patches, per-image midpoint) scored with
                       IoU -> mIoU / mIoU@threshold / F1, plus hallucination metrics for
                       negative queries.

MRL: models are trained Matryoshka (losses on nested prefixes, mrl_dims in the
checkpoint hparams). The full embedding dimension is always evaluated, plus each
requested MRL dimension (embedding truncated to the prefix and re-normalised, exactly
as done in `src/main.py` during training).

Usage:
    # one or more checkpoints in a single run (each auto-detected)
    python scripts/eval.py --ckpt_path open-vlm/1a597ynh/checkpoints/epoch=3-step=8356.ckpt \
                           open-vlm/op4kjuv7/checkpoints/epoch=18-step=19836.ckpt
    python scripts/eval.py --ckpt_path <ckpt> --skip_class --skip_cap            # segmentation only
    python scripts/eval.py --ckpt_path <ckpt> --seg_percentiles 2 5 10 20 40     # threshold sweep
    python scripts/eval.py --ckpt_path <ckpt> --mrl_dims 64 128 256              # MRL prefixes

Outputs (under --output_dir, default eval_results/):
    <ckpt_stem>.html / <ckpt_stem>.json   per-checkpoint report + machine-readable results
    comparison.csv / comparison.html      side-by-side numbers when >1 checkpoint is given
"""
import os
# Stay offline (all backbones / tokenizers are in the local HF cache). An explicit
# HF_HUB_OFFLINE env var wins. HF_HOME is intentionally left at its default: the cache
# under ~/.cache/huggingface holds every model this script needs.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import io
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(_REPO_ROOT / "src"))
from model import clip_variant_info, get_model    # noqa: E402  (src/model.py)

BENCHMARK_ROOT = "/data/ssarkar/vlm/eval"


# ==========================================
# Model wrapper + checkpoint loading
# ==========================================

class VLM:
    """One trained VLM (OpenAI CLIP or SigLIP2, full fine-tune) behind the shared eval interface.

    `encode_image(pixels, return_patches=...)` / `encode_text(texts)` return L2-normalised
    vectors computed exactly as at training time (src/main.py + src/data.py conventions):
      * image: model.encode_image (CLS, or CLS + patch tokens in the joint space)
      * text : the training tokenizer call (padding=True, truncation at context_length,
               right padding) + model.encode_text, pooled at EOS (CLIP) or the last
               position (SigLIP2), then L2-normalised.
    """

    def __init__(self, model: nn.Module, tokenizer, *, family: str, model_name: str,
                 image_resolution: int, grid: int, patch_size: int, context_length: int,
                 image_mean: Tuple[float, ...], image_std: Tuple[float, ...],
                 embed_dim: int, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.family = family
        self.model_name = model_name
        self.image_resolution = image_resolution
        self.grid = grid
        self.patch_size = patch_size
        self.context_length = context_length
        self.image_mean = tuple(image_mean)
        self.image_std = tuple(image_std)
        self.embed_dim = int(embed_dim)
        self.device = device
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # ------------------------------------------------------------------ image
    @torch.inference_mode()
    def encode_image(self, pixels: torch.Tensor, return_patches: bool = False):
        """pixels (B,3,H,W) -> cls (B,D) [and patches (B,P,D) when return_patches], normalised."""
        pixels = pixels.to(self.device)
        if return_patches:
            cls, patches = self.model.encode_image(pixels, return_patches=True)
            return F.normalize(cls, dim=-1).float(), F.normalize(patches, dim=-1).float()
        return F.normalize(self.model.encode_image(pixels), dim=-1).float()

    # ------------------------------------------------------------------- text
    @torch.inference_mode()
    def encode_text(self, texts: List[str], batch_size: int = 256) -> torch.Tensor:
        """list[str] -> (N, D) normalised embeddings.

        Tokenisation matches the training collator (src/data.py ClipCollator.tokenize):
        ``tokenizer(texts, padding=True, truncation=True, max_length=context_length)`` —
        right-padded, no truncation surprises — and the model pools at EOS (CLIP) or its
        last (possibly padding) position (SigLIP2), exactly as during training.
        """
        outs: List[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i:i + batch_size]]
            enc = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=self.context_length, return_tensors="pt",
            )
            input_ids = enc["input_ids"]
            attention_mask = enc.get("attention_mask")
            if attention_mask is None:
                # Gemma-style tokenizers may emit ids only; right-padding means
                # "not pad" IS the mask (same fallback as the training collator).
                attention_mask = (input_ids != self.pad_id).to(torch.long)
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            emb = self.model.encode_text(input_ids, attention_mask)
            outs.append(F.normalize(emb, dim=-1).float())
        return torch.cat(outs, dim=0)


def _detect_family(state: Dict[str, torch.Tensor]) -> str:
    """Identify the checkpoint family from its state-dict keys."""
    keys = state.keys()
    if any(k.startswith("model.vision_tower.") for k in keys) \
            or any(k.startswith("model.joint_head.") for k in keys):
        return "siglip2"
    if any(k.startswith("model.visual.") for k in keys) \
            and any(k.startswith("model.token_embedding.") for k in keys):
        return "clip"
    raise ValueError(
        "unrecognised checkpoint family; first keys: "
        f"{sorted(state.keys())[:8]}  (expected 'model.visual.*' OpenAI CLIP or "
        f"'model.vision_tower.*' SigLIP2)")


def load_vlm(ckpt_path: str, device: torch.device) -> VLM:
    """Load a src/main.py Lightning checkpoint (OpenAI CLIP or SigLIP2 fine-tune) into a VLM."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"{ckpt_path}: not a Lightning checkpoint (got {type(ckpt)})")

    state = ckpt.get("state_dict")
    if not isinstance(state, dict) or not state:
        state = ckpt.get("model") if isinstance(ckpt.get("model"), dict) else None
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{ckpt_path}: no model weights (state_dict) found")
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}

    family = _detect_family(state)
    hp = dict(ckpt.get("hyper_parameters", {}))
    model_name = hp.get("image_model_name")
    if not model_name:
        raise ValueError(f"{ckpt_path}: hyper_parameters.image_model_name is missing; cannot build the backbone")

    loss_type = hp.get("loss_type", "clip")
    embed_dim = int(hp.get("embed_dim") or 512)
    weights_dir = hp.get("weights_dir") or None
    print(f"  family={family} | model={model_name} | embed_dim={embed_dim} | loss_type={loss_type}")

    # Mirror src/main.py: SigLIP loss initialises logit_scale=log(10) and adds a learnable
    # logit_bias; the checkpoint values are loaded on top (and used for nothing at eval —
    # everything below is plain cosine).
    logit_kwargs = dict(logit_scale_init=math.log(10.0), logit_bias_init=-10.0) if loss_type == "siglip" else {}
    print(f"  building {model_name} ...")
    model = get_model(model_name, weights_dir=weights_dir, joint_dim=embed_dim, **logit_kwargs)

    # The Lightning checkpoint stores the backbone under the LightningModule attribute
    # "model"; wrap once so the exact same keys load.
    class _Wrap(nn.Module):
        def __init__(self, m: nn.Module):
            super().__init__()
            self.model = m

    missing, unexpected = _Wrap(model).load_state_dict(state, strict=False)
    if missing:
        raise ValueError(f"missing keys in {Path(ckpt_path).name}: {missing[:8]}")
    if unexpected:
        raise ValueError(f"unexpected keys in {Path(ckpt_path).name}: {unexpected[:8]}")
    print(f"  loaded {len(state)} tensors (strict) from {Path(ckpt_path).name}")

    # Everything that depends on the trained variant (same sources as src/data.py).
    info = clip_variant_info(model_name)
    tokenizer_name = hp.get("tokenizer_name") or info["tokenizer_name"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_resolution = int(hp.get("image_resolution") or info["image_resolution"])
    grid = int(info["grid"])
    context_length = int(hp.get("context_length") or info["context_length"])
    image_mean = tuple(info.get("image_mean", (0.48145466, 0.4578275, 0.40821073)))
    image_std = tuple(info.get("image_std", (0.26862954, 0.26130258, 0.27577711)))
    # full embedding width: SigLIP2 stores it; OpenAI CLIP exposes it via the projection.
    full_dim = int(getattr(model, "embed_dim", 0) or model.text_projection.shape[1])

    model = model.to(device).eval()
    vlm = VLM(model, tokenizer,
              family=family, model_name=model_name, image_resolution=image_resolution,
              grid=grid, patch_size=int(info["patch_size"]), context_length=context_length,
              image_mean=image_mean, image_std=image_std, embed_dim=full_dim, device=device)
    print(f"  VLM ready | {family} | {model_name} | full_dim={full_dim} | "
          f"image={image_resolution}px | grid={grid}x{grid} | ctx={context_length}")
    return vlm


# ==========================================
# Datasets
# ==========================================

def _image_transform(image_size: int, mean: Tuple[float, ...], std: Tuple[float, ...]):
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=list(mean), std=list(std)),
    ])


class ImageFolderFlat(Dataset):
    """Loads images from class subfolders in an image-class/ directory."""

    def __init__(self, root: str, image_size: int, mean, std):
        self.root = Path(root)
        self.image_size = image_size
        self.transform = _image_transform(image_size, mean, std)

        self.samples: List[Tuple[Path, str]] = []
        self.class_names: List[str] = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        for cls_name in self.class_names:
            cls_dir = self.root / cls_name
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}:
                    self.samples.append((img_path, cls_name))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, cls_name = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.image_size, self.image_size))
        image = self.transform(image)
        return image, self.class_to_idx[cls_name]


class ParquetCaptionDataset(Dataset):
    """Loads image-caption pairs directly from a Parquet file containing image bytes and text."""

    def __init__(self, parquet_path: str, image_size: int, mean, std):
        self.df = pd.read_parquet(parquet_path)
        self.image_size = image_size
        self.transform = _image_transform(image_size, mean, std)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        caption = str(row["caption"])
        img_bytes = row["image"]
        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.image_size, self.image_size))
        image = self.transform(image)
        return image, caption


class ParquetSegDataset(Dataset):
    """Loads (image, mask, caption) rows from a segmentation Parquet (see prepare_seg_data.py).

    The ground-truth mask is transformed with exactly the same geometry as the image
    (Resize(image_size) + CenterCrop(image_size)) so that patch cells line up with the
    mask pixels at evaluation time.
    """

    def __init__(self, parquet_path: str, image_size: int, mean, std):
        self.df = pd.read_parquet(parquet_path)
        self.image_size = image_size
        self.transform = _image_transform(image_size, mean, std)

    def __len__(self):
        return len(self.df)

    def _transform_mask(self, mask: np.ndarray) -> np.ndarray:
        """Applies the image transform geometry (Resize + CenterCrop) to a (H, W) binary mask."""
        S = self.image_size
        h, w = mask.shape
        # torchvision Resize(int size): short edge -> exactly `size`, long edge rounded
        if h > w:
            new_w, new_h = int(round(w * S / h)), S
        else:
            new_h, new_w = int(round(h * S / w)), S
        mimg = Image.fromarray((mask > 0).astype(np.uint8) * 255)
        mimg = mimg.resize((new_w, new_h), Image.NEAREST)
        # torchvision CenterCrop
        left = (new_w - S) // 2
        top = (new_h - S) // 2
        mimg = mimg.crop((left, top, left + S, top + S))
        return np.asarray(mimg, dtype=np.float32) > 127

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            image = Image.open(io.BytesIO(row["image"])).convert("RGB")
        except Exception:
            image = Image.new("RGB", (self.image_size, self.image_size))
        mask = np.asarray(Image.open(io.BytesIO(row["mask"])))
        return (
            self.transform(image),
            self._transform_mask(mask),
            str(row["caption"]),
            bool(row["negative"]) if "negative" in row.index else False,
        )


# ==========================================
# Feature Extraction Helpers
# ==========================================

def _make_loader(dataset: Dataset, batch_size: int, device: torch.device):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4,
                      pin_memory=(device.type == "cuda"))


def encode_images_in_batches(vlm: VLM, dataloader: DataLoader, device: torch.device) -> Tuple[np.ndarray, list]:
    """Computes normalised image (CLS) embeddings for a (image, target) dataloader."""
    all_embeddings, all_targets = [], []
    with torch.inference_mode():
        for images, targets in dataloader:
            embeddings = vlm.encode_image(images.to(device))    # (B, D), already L2-normalised
            all_embeddings.append(embeddings.cpu().numpy())
            if isinstance(targets, torch.Tensor):
                all_targets.append(targets.numpy())
            else:
                all_targets.extend(targets)
    if len(all_targets) > 0 and isinstance(all_targets[0], np.ndarray):
        all_targets = np.concatenate(all_targets, axis=0)
    return np.concatenate(all_embeddings, axis=0), all_targets


def encode_prompts(vlm: VLM, prompts: List[str], batch_size: int = 256) -> np.ndarray:
    """Computes normalised text embeddings for a list of prompt strings."""
    return vlm.encode_text(prompts, batch_size=batch_size).cpu().numpy()


def encode_seg_in_batches(vlm: VLM, dataloader: DataLoader, device: torch.device,
                          dims: List[int]) -> Tuple[Dict[int, np.ndarray], np.ndarray, List[str], np.ndarray]:
    """Per-patch cosine similarity between image patch tokens and the prompt, for each dim.

    Returns ``sims`` (dim -> (N, P) array of patch similarities), the (N, S, S) masks,
    the captions and the negative flags.
    """
    all_sims = {dim: [] for dim in dims}
    all_masks, all_captions, all_negatives = [], [], []

    with torch.inference_mode():
        for images, masks, captions, negatives in dataloader:
            _, patches = vlm.encode_image(images.to(device), return_patches=True)   # (B, P, D)
            text = vlm.encode_text(list(captions))                                  # (B, D)

            for dim in dims:
                p = F.normalize(patches[..., :dim], dim=-1)
                t = F.normalize(text[..., :dim], dim=-1)
                all_sims[dim].append((p * t.unsqueeze(1)).sum(-1).cpu().numpy())

            all_masks.append(masks.numpy() if isinstance(masks, torch.Tensor) else np.stack(masks))
            all_captions.extend(captions)
            if not isinstance(negatives, torch.Tensor):
                negatives = torch.tensor(negatives, dtype=torch.bool)
            all_negatives.append(negatives.cpu().numpy())

    sims = {dim: np.concatenate(v, axis=0) for dim, v in all_sims.items()}
    return sims, np.concatenate(all_masks, axis=0), all_captions, np.concatenate(all_negatives, axis=0)


# ==========================================
# Metrics Computation
# ==========================================

def compute_retrieval_metrics(sim_matrix: np.ndarray, is_1to1: bool = False, img_labels: np.ndarray = None):
    n_text, n_img = sim_matrix.shape

    # 1. Text-to-Image (T2I)
    t2i_r1, t2i_r5, t2i_r10 = 0.0, 0.0, 0.0
    for i in range(n_text):
        ranks = np.argsort(-sim_matrix[i, :])
        matched = (ranks == i) if is_1to1 else (img_labels[ranks] == i)
        hit_ranks = np.where(matched)[0]
        if len(hit_ranks) > 0:
            first_hit = hit_ranks[0]
            if first_hit < 1: t2i_r1 += 1.0
            if first_hit < 5: t2i_r5 += 1.0
            if first_hit < 10: t2i_r10 += 1.0

    t2i_res = {
        "T2I_R@1": t2i_r1 / n_text,
        "T2I_R@5": t2i_r5 / n_text,
        "T2I_R@10": t2i_r10 / n_text,
    }

    # 2. Image-to-Text (I2T)
    i2t_r1, i2t_r5, i2t_r10 = 0.0, 0.0, 0.0
    for j in range(n_img):
        ranks = np.argsort(-sim_matrix[:, j])
        matched = (ranks == j) if is_1to1 else (ranks == img_labels[j])
        hit_ranks = np.where(matched)[0]
        if len(hit_ranks) > 0:
            first_hit = hit_ranks[0]
            if first_hit < 1: i2t_r1 += 1.0
            if first_hit < 5: i2t_r5 += 1.0
            if first_hit < 10: i2t_r10 += 1.0

    i2t_res = {
        "I2T_R@1": i2t_r1 / n_img,
        "I2T_R@5": i2t_r5 / n_img,
        "I2T_R@10": i2t_r10 / n_img,
    }

    return {**t2i_res, **i2t_res}


def compute_classification_accuracy(sim_matrix: np.ndarray, img_labels: np.ndarray) -> Dict[str, float]:
    logits = sim_matrix.T
    probs = F.softmax(torch.tensor(logits), dim=-1).numpy()

    top1_correct = 0
    top5_correct = 0
    n_samples = len(img_labels)

    for i in range(n_samples):
        ranking = np.argsort(-probs[i])
        target = img_labels[i]
        if target == ranking[0]:
            top1_correct += 1
        if target in ranking[:5]:
            top5_correct += 1

    return {
        "Acc@1": top1_correct / n_samples,
        "Acc@5": top5_correct / min(5, probs.shape[1]) if probs.shape[1] >= 5 else top1_correct / n_samples
    }


def compute_seg_metrics(sims: np.ndarray, masks: np.ndarray, negatives: np.ndarray,
                        percentiles: List[int], image_size: int, grid: int) -> Dict:
    """Threshold-sweep segmentation metrics from patch-token similarities.

    Two thresholding schemes are evaluated (the patch similarities are cosine values in a
    margin-trained space, so no absolute scale is calibrated):

      top-k% sweep   : the top-k% most similar patches of each image are predicted as
                       foreground -> mIoU@p{k} / F1@p{k}
      per-image mid  : threshold = (min + max) / 2 of the image's own similarity
                       distribution -> mIoU@mid / F1@mid (adaptive to object size)

    Headline metrics:
      mIoU / F1@best : best value across all thresholds (the "IoU@threshold")
      best_threshold : which threshold won ("p{k}" or "mid")

    Negatives (no target present) are scored via their confidence:
      Pos_maxSim / Neg_maxSim : mean best patch similarity (lower Neg = better)
      Neg_Halluc_Rate         : fraction of negatives as confident as the 75th percentile
                                of positives (lower = better hallucination suppression)
    """
    N, P = sims.shape
    G = grid  # patch grid side of the trained model
    cell = image_size // G
    assert G * G == P, f"expected {G * G} patches for image_size={image_size} grid={G}, got {P}"

    pos = ~negatives
    max_sim = sims.max(axis=1)
    res: Dict = {}
    res["num_negative"] = float((~pos).sum())

    if pos.any():
        gt = (masks > 0.5)[pos]
        gt_area = gt.sum(axis=(1, 2))
        s_pos = sims[pos]
        best_iou, best_f1, best_name = -1.0, -1.0, None

        def rasterize(patch_pred: np.ndarray) -> np.ndarray:
            pred = patch_pred.reshape(-1, G, G)
            return np.repeat(np.repeat(pred, cell, axis=2), cell, axis=1) > 0.5

        def score(pred: np.ndarray):
            inter = np.logical_and(pred, gt).sum(axis=(1, 2))
            union = np.logical_or(pred, gt).sum(axis=(1, 2))
            iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
            f1 = 2.0 * inter / np.maximum(pred.sum(axis=(1, 2)) + gt_area, 1)
            return float(iou.mean()), float(f1.mean())

        def update(name: str, iou_m: float, f1_m: float):
            nonlocal best_iou, best_f1, best_name
            if iou_m > best_iou:
                best_iou, best_f1, best_name = iou_m, f1_m, name

        # 1) global top-k% threshold sweep
        for k in percentiles:
            thr = np.percentile(s_pos, 100.0 - k, axis=1, keepdims=True)
            iou_m, f1_m = score(rasterize(s_pos >= thr))
            res[f"mIoU@p{k}"] = iou_m
            res[f"F1@p{k}"] = f1_m
            update(f"p{k}", iou_m, f1_m)

        # 2) per-image adaptive threshold: midpoint of the similarity range
        mid = (s_pos.max(axis=1, keepdims=True) + s_pos.min(axis=1, keepdims=True)) / 2.0
        iou_m, f1_m = score(rasterize(s_pos >= mid))
        res["mIoU@mid"] = iou_m
        res["F1@mid"] = f1_m
        update("mid", iou_m, f1_m)

        res["mIoU"] = max(best_iou, 0.0)
        res["best_threshold"] = best_name
        res["F1@best"] = max(best_f1, 0.0)
        res["Pos_maxSim"] = float(max_sim[pos].mean())

    if (~pos).any():
        res["Neg_maxSim"] = float(max_sim[~pos].mean())
        if pos.any():
            thr = np.percentile(max_sim[pos], 75)
            res["Neg_Halluc_Rate"] = float((max_sim[~pos] > thr).mean())

    return res


# ==========================================
# Evaluation Processors (with MRL breakdown)
# ==========================================

def evaluate_mrl_metrics(txt_emb_full: np.ndarray, img_emb_full: np.ndarray, mrl_dims: List[int],
                         is_1to1: bool, img_labels: np.ndarray = None, evaluate_cls: bool = False) -> Dict[int, Dict]:
    mrl_results = {}
    max_dim = txt_emb_full.shape[1]

    for dim in mrl_dims:
        if dim > max_dim:
            continue

        txt_sub = txt_emb_full[:, :dim]
        img_sub = img_emb_full[:, :dim]

        txt_sub = txt_sub / np.linalg.norm(txt_sub, axis=-1, keepdims=True)
        img_sub = img_sub / np.linalg.norm(img_sub, axis=-1, keepdims=True)

        sim_matrix = txt_sub @ img_sub.T
        retrieval_metrics = compute_retrieval_metrics(sim_matrix, is_1to1=is_1to1, img_labels=img_labels)

        dim_res = {**retrieval_metrics}
        if evaluate_cls and img_labels is not None:
            cls_metrics = compute_classification_accuracy(sim_matrix, img_labels)
            dim_res.update(cls_metrics)

        mrl_results[dim] = dim_res

    return mrl_results


def evaluate_image_class(vlm: VLM, dataset_dir: Path, device: torch.device,
                         batch_size: int, mrl_dims: List[int]) -> Dict:
    dataset = ImageFolderFlat(str(dataset_dir), image_size=vlm.image_resolution,
                              mean=vlm.image_mean, std=vlm.image_std)
    loader = _make_loader(dataset, batch_size, device)

    img_emb, img_labels = encode_images_in_batches(vlm, loader, device)

    prompts = [f"{cls.replace('_', ' ')}" for cls in dataset.class_names]
    txt_emb = encode_prompts(vlm, prompts)

    sim_matrix_full = txt_emb @ img_emb.T
    retrieval_metrics_full = compute_retrieval_metrics(sim_matrix_full, is_1to1=False, img_labels=img_labels)
    cls_metrics_full = compute_classification_accuracy(sim_matrix_full, img_labels)

    mrl_metrics = evaluate_mrl_metrics(txt_emb, img_emb, mrl_dims, is_1to1=False,
                                       img_labels=img_labels, evaluate_cls=True)

    return {
        "num_images": len(dataset),
        "num_classes": len(dataset.class_names),
        **retrieval_metrics_full,
        **cls_metrics_full,
        "mrl_metrics": mrl_metrics
    }


def evaluate_image_cap(vlm: VLM, parquet_path: Path, device: torch.device,
                       batch_size: int, mrl_dims: List[int]) -> Dict:
    dataset = ParquetCaptionDataset(str(parquet_path), image_size=vlm.image_resolution,
                                    mean=vlm.image_mean, std=vlm.image_std)
    loader = _make_loader(dataset, batch_size, device)

    img_emb, captions = encode_images_in_batches(vlm, loader, device)
    txt_emb = encode_prompts(vlm, list(captions))

    sim_matrix_full = txt_emb @ img_emb.T
    retrieval_metrics_full = compute_retrieval_metrics(sim_matrix_full, is_1to1=True)

    mrl_metrics = evaluate_mrl_metrics(txt_emb, img_emb, mrl_dims, is_1to1=True, evaluate_cls=False)

    return {
        "num_images": len(dataset),
        **{k: retrieval_metrics_full[k] for k in ("T2I_R@1", "I2T_R@1")},
        "T2I_R@5": retrieval_metrics_full["T2I_R@5"],
        "I2T_R@5": retrieval_metrics_full["I2T_R@5"],
        "T2I_R@10": retrieval_metrics_full["T2I_R@10"],
        "I2T_R@10": retrieval_metrics_full["I2T_R@10"],
        "mrl_metrics": mrl_metrics
    }


def evaluate_image_seg(vlm: VLM, parquet_path: Path, device: torch.device,
                       batch_size: int, mrl_dims: List[int], percentiles: List[int]) -> Dict:
    dataset = ParquetSegDataset(str(parquet_path), image_size=vlm.image_resolution,
                                mean=vlm.image_mean, std=vlm.image_std)
    loader = _make_loader(dataset, batch_size, device)

    # the full embedding dimension is known directly from the model
    full_dim = int(vlm.embed_dim)
    dims = sorted({full_dim} | {int(d) for d in mrl_dims if int(d) <= full_dim})

    sims, masks, captions, negatives = encode_seg_in_batches(vlm, loader, device, dims)

    full_metrics = compute_seg_metrics(sims[full_dim], masks, negatives, percentiles,
                                       vlm.image_resolution, vlm.grid)
    mrl_metrics = {
        dim: compute_seg_metrics(sims[dim], masks, negatives, percentiles,
                                 vlm.image_resolution, vlm.grid)
        for dim in dims
    }

    return {
        "num_samples": len(dataset),
        **full_metrics,
        "mrl_metrics": mrl_metrics
    }


# ==========================================
# Report Generation
# ==========================================

def generate_html_report(
    checkpoint_path: str,
    vlm: VLM,
    benchmark_root: str,
    class_results: Dict[str, Dict],
    cap_results: Dict[str, Dict],
    seg_results: Dict[str, Dict],
    seg_percentiles: List[int],
    mrl_dims: List[int],
    output_path: str,
):
    ckpt_name = Path(checkpoint_path).name

    # Helper function to build rows for a given dataset results dict and dimension type (full or MRL dim)
    def build_class_rows(get_metrics_fn):
        rows_html = ""
        for ds_name, r in sorted(class_results.items()):
            m = get_metrics_fn(r)
            if not m: continue
            rows_html += f"""
            <tr>
                <td class="ds-name">{ds_name}</td>
                <td>{r['num_images']:,}</td>
                <td>{r['num_classes']}</td>
                <td class="metric-highlight">{m.get('Acc@1', 0)*100:.2f}%</td>
                <td>{m.get('Acc@5', 0)*100:.2f}%</td>
                <td>{m.get('T2I_R@1', 0)*100:.2f}%</td>
                <td>{m.get('T2I_R@5', 0)*100:.2f}%</td>
                <td>{m.get('T2I_R@10', 0)*100:.2f}%</td>
                <td>{m.get('I2T_R@1', 0)*100:.2f}%</td>
                <td>{m.get('I2T_R@5', 0)*100:.2f}%</td>
                <td>{m.get('I2T_R@10', 0)*100:.2f}%</td>
            </tr>"""
        return rows_html

    def build_cap_rows(get_metrics_fn):
        rows_html = ""
        for ds_name, r in sorted(cap_results.items()):
            m = get_metrics_fn(r)
            if not m: continue
            rows_html += f"""
            <tr>
                <td class="ds-name">{ds_name}</td>
                <td>{r['num_images']:,}</td>
                <td class="metric-highlight">{m.get('T2I_R@1', 0)*100:.2f}%</td>
                <td>{m.get('T2I_R@5', 0)*100:.2f}%</td>
                <td>{m.get('T2I_R@10', 0)*100:.2f}%</td>
                <td class="metric-highlight">{m.get('I2T_R@1', 0)*100:.2f}%</td>
                <td>{m.get('I2T_R@5', 0)*100:.2f}%</td>
                <td>{m.get('I2T_R@10', 0)*100:.2f}%</td>
            </tr>"""
        return rows_html

    def build_seg_rows(get_metrics_fn):
        pcols = " ".join(f"<th>mIoU@top{p}%</th>" for p in seg_percentiles)
        rows_html = ""
        for ds_name, r in sorted(seg_results.items()):
            m = get_metrics_fn(r)
            if not m: continue

            def fmt(key, pct=True, dec=2):
                v = m.get(key)
                if v is None:
                    return "-"
                return f"{v * 100:.{dec}f}%" if pct else f"{v:.{dec}f}"

            pcells = "".join(f"<td>{fmt(f'mIoU@p{p}')}</td>" for p in seg_percentiles)
            rows_html += f"""
            <tr>
                <td class="ds-name">{ds_name}</td>
                <td>{r['num_samples']:,}</td>
                <td>{m.get('num_negative', 0):.0f}</td>
                <td class="metric-highlight">{fmt('mIoU')}</td>
                <td>{m.get('best_threshold', '-')}</td>
                {pcells}
                <td>{fmt('mIoU@mid')}</td>
                <td>{fmt('F1@best')}</td>
                <td>{fmt('Pos_maxSim', pct=False, dec=3)}</td>
                <td>{fmt('Neg_maxSim', pct=False, dec=3)}</td>
                <td>{fmt('Neg_Halluc_Rate')}</td>
            </tr>"""
        return pcols, rows_html

    def seg_avg_cells(get_metrics_fn):
        keys = (["mIoU", "mIoU@mid", "F1@best", "Pos_maxSim", "Neg_maxSim", "Neg_Halluc_Rate"]
                + [f"mIoU@p{p}" for p in seg_percentiles])
        sums: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for r in seg_results.values():
            m = get_metrics_fn(r)
            if not m: continue
            for k in keys:
                if k in m:
                    sums[k] = sums.get(k, 0.0) + m[k]
                    counts[k] = counts.get(k, 0) + 1
        avg = {k: sums[k] / counts[k] for k in sums}

        def fmt(key, pct=True, dec=2):
            if key not in avg:
                return "-"
            v = avg[key]
            return f"{v * 100:.{dec}f}%" if pct else f"{v:.{dec}f}"

        pcells = "".join(f"<td>{fmt(f'mIoU@p{p}')}</td>" for p in seg_percentiles)
        return (f'<tr class="avg-row"><td>Average</td><td>-</td><td>-</td>'
                f'<td>{fmt("mIoU")}</td><td>-</td>{pcells}'
                f'<td>{fmt("mIoU@mid")}</td><td>{fmt("F1@best")}</td>'
                f'<td>{fmt("Pos_maxSim", pct=False, dec=3)}</td><td>{fmt("Neg_maxSim", pct=False, dec=3)}</td>'
                f'<td>{fmt("Neg_Halluc_Rate")}</td></tr>')

    def seg_table(title: str, get_metrics_fn):
        pcols, rows = build_seg_rows(get_metrics_fn)
        avg_row = seg_avg_cells(get_metrics_fn) if seg_results else ""
        return f"""
    <div class="card">
        <h3>{title}</h3>
        <table>
            <thead>
                <tr><th>Dataset</th><th>Samples</th><th>Negatives</th><th>mIoU (best)</th><th>@thresh</th>{pcols}<th>mIoU@mid</th><th>F1@best</th><th>PosMaxSim</th><th>NegMaxSim</th><th>Halluc</th></tr>
            </thead>
            <tbody>
                {rows}
                {avg_row}
            </tbody>
        </table>
    </div>
    """

    def compute_class_avg(get_metrics_fn, keys):
        avg = defaultdict(float)
        count = len(class_results)
        if count == 0: return avg
        for r in class_results.values():
            m = get_metrics_fn(r)
            for k in keys:
                avg[k] += m.get(k, 0)
        for k in avg: avg[k] /= count
        return avg

    def compute_cap_avg(get_metrics_fn, keys):
        avg = defaultdict(float)
        count = len(cap_results)
        if count == 0: return avg
        for r in cap_results.values():
            m = get_metrics_fn(r)
            for k in keys:
                avg[k] += m.get(k, 0)
        for k in avg: avg[k] /= count
        return avg

    class_keys = ["Acc@1", "Acc@5", "T2I_R@1", "T2I_R@5", "T2I_R@10", "I2T_R@1", "I2T_R@5", "I2T_R@10"]
    cap_keys = ["T2I_R@1", "T2I_R@5", "T2I_R@10", "I2T_R@1", "I2T_R@5", "I2T_R@10"]

    # Generate Full Dimension Section
    full_class_rows = build_class_rows(lambda r: r)
    full_class_avg = compute_class_avg(lambda r: r, class_keys)
    full_cap_rows = build_cap_rows(lambda r: r)
    full_cap_avg = compute_cap_avg(lambda r: r, cap_keys)
    full_seg_html = seg_table("Image-Segmentation Benchmarks", lambda r: r) if seg_results else ""

    sections_html = f"""
    <div class="section-title"><span>Full Dimension Evaluation</span> <span class="badge">Base Embeddings (dim {vlm.embed_dim})</span></div>
    
    <div class="card">
        <h3>Image-Class Benchmarks</h3>
        <table>
            <thead>
                <tr><th>Dataset</th><th>Images</th><th>Classes</th><th>Acc@1</th><th>Acc@5</th><th>T2I R@1</th><th>T2I R@5</th><th>T2I R@10</th><th>I2T R@1</th><th>I2T R@5</th><th>I2T R@10</th></tr>
            </thead>
            <tbody>
                {full_class_rows}
                {f'<tr class="avg-row"><td>Average</td><td>-</td><td>-</td><td>{full_class_avg["Acc@1"]*100:.2f}%</td><td>{full_class_avg["Acc@5"]*100:.2f}%</td><td>{full_class_avg["T2I_R@1"]*100:.2f}%</td><td>{full_class_avg["T2I_R@5"]*100:.2f}%</td><td>{full_class_avg["T2I_R@10"]*100:.2f}%</td><td>{full_class_avg["I2T_R@1"]*100:.2f}%</td><td>{full_class_avg["I2T_R@5"]*100:.2f}%</td><td>{full_class_avg["I2T_R@10"]*100:.2f}%</td></tr>' if class_results else ''}
            </tbody>
        </table>
    </div>

    <div class="card">
        <h3>Image-Caption Benchmarks</h3>
        <table>
            <thead>
                <tr><th>Dataset</th><th>Images</th><th>T2I R@1</th><th>T2I R@5</th><th>T2I R@10</th><th>I2T R@1</th><th>I2T R@5</th><th>I2T R@10</th></tr>
            </thead>
            <tbody>
                {full_cap_rows}
                {f'<tr class="avg-row"><td>Average</td><td>-</td><td>{full_cap_avg["T2I_R@1"]*100:.2f}%</td><td>{full_cap_avg["T2I_R@5"]*100:.2f}%</td><td>{full_cap_avg["T2I_R@10"]*100:.2f}%</td><td>{full_cap_avg["I2T_R@1"]*100:.2f}%</td><td>{full_cap_avg["I2T_R@5"]*100:.2f}%</td><td>{full_cap_avg["I2T_R@10"]*100:.2f}%</td></tr>' if cap_results else ''}
            </tbody>
        </table>
    </div>

    {full_seg_html}
    """

    # Generate Separate Tables for each MRL Dimension
    for dim in mrl_dims:
        dim_class_rows = build_class_rows(lambda r: r.get("mrl_metrics", {}).get(dim, {}))
        dim_class_avg = compute_class_avg(lambda r: r.get("mrl_metrics", {}).get(dim, {}), class_keys)

        dim_cap_rows = build_cap_rows(lambda r: r.get("mrl_metrics", {}).get(dim, {}))
        dim_cap_avg = compute_cap_avg(lambda r: r.get("mrl_metrics", {}).get(dim, {}), cap_keys)

        dim_seg_html = seg_table(f"Image-Segmentation Benchmarks (Dim {dim})",
                                lambda r, dim=dim: r.get("mrl_metrics", {}).get(dim, {})) if seg_results else ""

        sections_html += f"""
        <div class="section-title" style="margin-top: 48px;"><span>MRL Dimension: {dim}</span> <span class="badge">Truncated Embeddings</span></div>
        
        <div class="card">
            <h3>Image-Class Benchmarks (Dim {dim})</h3>
            <table>
                <thead>
                    <tr><th>Dataset</th><th>Images</th><th>Classes</th><th>Acc@1</th><th>Acc@5</th><th>T2I R@1</th><th>T2I R@5</th><th>T2I R@10</th><th>I2T R@1</th><th>I2T R@5</th><th>I2T R@10</th></tr>
                </thead>
                <tbody>
                    {dim_class_rows}
                    {f'<tr class="avg-row"><td>Average</td><td>-</td><td>-</td><td>{dim_class_avg["Acc@1"]*100:.2f}%</td><td>{dim_class_avg["Acc@5"]*100:.2f}%</td><td>{dim_class_avg["T2I_R@1"]*100:.2f}%</td><td>{dim_class_avg["T2I_R@5"]*100:.2f}%</td><td>{dim_class_avg["T2I_R@10"]*100:.2f}%</td><td>{dim_class_avg["I2T_R@1"]*100:.2f}%</td><td>{dim_class_avg["I2T_R@5"]*100:.2f}%</td><td>{dim_class_avg["I2T_R@10"]*100:.2f}%</td></tr>' if class_results else ''}
                </tbody>
            </table>
        </div>

        <div class="card">
            <h3>Image-Caption Benchmarks (Dim {dim})</h3>
            <table>
                <thead>
                    <tr><th>Dataset</th><th>Images</th><th>T2I R@1</th><th>T2I R@5</th><th>T2I R@10</th><th>I2T R@1</th><th>I2T R@5</th><th>I2T R@10</th></tr>
                </thead>
                <tbody>
                    {dim_cap_rows}
                    {f'<tr class="avg-row"><td>Average</td><td>-</td><td>{dim_cap_avg["T2I_R@1"]*100:.2f}%</td><td>{dim_cap_avg["T2I_R@5"]*100:.2f}%</td><td>{dim_cap_avg["T2I_R@10"]*100:.2f}%</td><td>{dim_cap_avg["I2T_R@1"]*100:.2f}%</td><td>{dim_cap_avg["I2T_R@5"]*100:.2f}%</td><td>{dim_cap_avg["I2T_R@10"]*100:.2f}%</td></tr>' if cap_results else ''}
                </tbody>
            </table>
        </div>

        {dim_seg_html}
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VLM MRL Evaluation Report - {ckpt_name}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
    :root {{
        --bg-main: #f8fafc;
        --card-bg: #ffffff;
        --text-primary: #0f172a;
        --text-secondary: #64748b;
        --accent: #2563eb;
        --border: #e2e8f0;
    }}
    body {{
        font-family: 'Inter', sans-serif;
        background-color: var(--bg-main);
        color: var(--text-primary);
        margin: 0;
        padding: 40px 20px;
    }}
    .container {{
        max-width: 1200px;
        margin: 0 auto;
    }}
    .header {{
        background: var(--card-bg);
        padding: 24px 32px;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        border: 1px solid var(--border);
        margin-bottom: 24px;
    }}
    .header h1 {{
        margin: 0 0 8px 0;
        font-size: 24px;
        font-weight: 700;
    }}
    .header .meta {{
        font-size: 14px;
        color: var(--text-secondary);
    }}
    .section-title {{
        font-size: 18px;
        font-weight: 600;
        margin: 32px 0 16px 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    .card {{
        background: var(--card-bg);
        border-radius: 12px;
        border: 1px solid var(--border);
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        overflow: hidden;
        margin-bottom: 24px;
        padding: 16px 24px;
    }}
    .card h3 {{
        margin-top: 8px;
        font-size: 15px;
        color: var(--text-secondary);
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        text-align: left;
        font-size: 14px;
        margin-top: 10px;
    }}
    th {{
        background: #f1f5f9;
        padding: 12px 16px;
        font-weight: 600;
        color: #475569;
        border-bottom: 1px solid var(--border);
    }}
    td {{
        padding: 14px 16px;
        border-bottom: 1px solid var(--border);
    }}
    tr:hover td {{ background: #f8fafc; }}
    .ds-name {{ font-weight: 500; color: var(--text-primary); }}
    .metric-highlight {{ font-weight: 600; color: var(--accent); }}
    .avg-row td {{
        background: #eff6ff;
        font-weight: 700;
        color: #1e40af;
        border-top: 2px solid #bfdbfe;
    }}
    .badge {{
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 12px;
        font-weight: 600;
        background: #e0e7ff;
        color: #3730a3;
    }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>VLM MRL Evaluation Dashboard</h1>
        <div class="meta">
            <strong>Checkpoint:</strong> {ckpt_name} &nbsp;|&nbsp;
            <strong>Model:</strong> {vlm.family} ({vlm.model_name}) &nbsp;|&nbsp;
            <strong>Full dim:</strong> {vlm.embed_dim} &nbsp;|&nbsp;
            <strong>Image:</strong> {vlm.image_resolution}px, {vlm.grid}x{vlm.grid} patches &nbsp;|&nbsp;
            <strong>Benchmark Root:</strong> {benchmark_root} &nbsp;|&nbsp;
            <strong>Evaluated MRL Dimensions:</strong> {mrl_dims}
        </div>
    </div>

    {sections_html}
</div>
</body>
</html>"""

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nReport successfully saved to {output_path}")


def save_results_json(path: str, vlm: VLM, checkpoint_path: str,
                      class_results: Dict[str, Dict], cap_results: Dict[str, Dict],
                      seg_results: Dict[str, Dict]):
    """Machine-readable results (full dim + MRL dims) for one checkpoint."""
    out = {
        "checkpoint": checkpoint_path,
        "family": vlm.family,
        "model_name": vlm.model_name,
        "full_dim": vlm.embed_dim,
        "image_resolution": vlm.image_resolution,
        "grid": vlm.grid,
        "image_class": class_results,
        "image_cap": cap_results,
        "image_seg": seg_results,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Results JSON saved to {path}")


def _flatten_results(vlm: VLM, checkpoint_path: str,
                     class_results: Dict[str, Dict], cap_results: Dict[str, Dict],
                     seg_results: Dict[str, Dict]) -> List[Dict]:
    """Long-format rows: (checkpoint, family, benchmark, dataset, dim, metric, value)."""
    rows: List[Dict] = []

    def add(benchmark: str, dataset: str, results: Dict):
        base = dict(checkpoint=checkpoint_path, family=vlm.family,
                    benchmark=benchmark, dataset=dataset)
        for dim_label, m in [("full", results)] + \
                [(str(d), mm) for d, mm in sorted(results.get("mrl_metrics", {}).items())]:
            for k, v in m.items():
                if k in ("num_images", "num_classes", "num_samples", "num_negative", "best_threshold"):
                    continue
                if not isinstance(v, (int, float, np.floating)):
                    continue
                rows.append({**base, "dim": dim_label, "metric": k, "value": float(v)})

    for name, r in class_results.items():
        add("class", name, r)
    for name, r in cap_results.items():
        add("cap", name, r)
    for name, r in seg_results.items():
        add("seg", name, r)
    return rows


def generate_comparison(output_dir: str, all_results: Dict[str, Dict],
                        vlm_by_ckpt: Dict[str, VLM], seg_percentiles: List[int], mrl_dims: List[int]):
    """Side-by-side comparison (CSV + HTML) across the evaluated checkpoints."""
    if len(all_results) < 2:
        return None
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    ckpts = list(all_results.keys())

    # ---- CSV (long format)
    rows: List[Dict] = []
    for ckpt, res in all_results.items():
        rows.extend(_flatten_results(vlm_by_ckpt[ckpt], ckpt,
                                     res["class"], res["cap"], res["seg"]))
    df = pd.DataFrame(rows)
    if len(df):
        cols = ["checkpoint", "family", "benchmark", "dataset", "dim", "metric", "value"]
        df = df[cols].sort_values(["benchmark", "dataset", "dim", "metric", "checkpoint"])
        csv_path = str(outdir / "comparison.csv")
        df.to_csv(csv_path, index=False)
        print(f"Comparison CSV saved to {csv_path}")

    # ---- HTML (one table per benchmark: rows = dataset x metric, columns = checkpoints)
    def fmt_value(metric: str, v: float) -> str:
        if metric in ("Pos_maxSim", "Neg_maxSim"):
            return f"{v:.3f}"
        return f"{v * 100:.2f}%"

    class_metrics = ["Acc@1", "Acc@5", "T2I_R@1", "T2I_R@5", "T2I_R@10", "I2T_R@1", "I2T_R@5", "I2T_R@10"]
    cap_metrics = ["T2I_R@1", "T2I_R@5", "T2I_R@10", "I2T_R@1", "I2T_R@5", "I2T_R@10"]
    seg_metrics = (["mIoU", "F1@best", "mIoU@mid", "Pos_maxSim", "Neg_maxSim", "Neg_Halluc_Rate"]
                   + [f"mIoU@p{p}" for p in seg_percentiles])

    def bench_table(benchmark: str, datasets, metric_names: List[str], get_m) -> str:
        head = "".join(f"<th>{Path(c).name}</th>" for c in ckpts)
        body = ""
        for ds in sorted(datasets):
            first = True
            for metric in metric_names:
                cells = ""
                for c in ckpts:
                    m = get_m(all_results[c], ds, metric)
                    cells += f"<td>{fmt_value(metric, m) if m is not None else '-'}</td>"
                ds_cell = f'<td class="ds-name" rowspan="{len(metric_names)}">{ds}</td>' if first else ""
                first = False
                body += f"<tr>{ds_cell}<td>{metric}</td>{cells}</tr>"
        return f"""
    <div class="card">
        <h3>{benchmark} (full dimension)</h3>
        <table>
            <thead><tr><th>Dataset</th><th>Metric</th>{head}</tr></thead>
            <tbody>{body}</tbody>
        </table>
    </div>"""

    def get_m(res: Dict, ds: str, metric: str):
        r = (res.get("class") or res.get("cap") or res.get("seg") or {}).get(ds)
        if not r:
            return None
        return r.get(metric)

    dim_labels = ["full"] + [str(d) for d in mrl_dims]
    dims_html = ""
    for dim in mrl_dims:
        def get_m_dim(res: Dict, ds: str, metric: str, dim=dim):
            r = (res.get("class") or res.get("cap") or res.get("seg") or {}).get(ds)
            if not r:
                return None
            return (r.get("mrl_metrics") or {}).get(str(dim), r.get("mrl_metrics", {}).get(dim, {})).get(metric)

        for benchmark, datasets, metric_names in (
            ("class", list({ds for c in all_results.values() for ds in c["class"].keys()}), class_metrics),
            ("cap", list({ds for c in all_results.values() for ds in c["cap"].keys()}), cap_metrics),
            ("seg", list({ds for c in all_results.values() for ds in c["seg"].keys()}), seg_metrics),
        ):
            if not datasets:
                continue
            head = "".join(f"<th>{Path(c).name}</th>" for c in ckpts)
            body = ""
            for ds in sorted(datasets):
                for metric in metric_names:
                    cells = "".join(
                        f"<td>{fmt_value(metric, get_m_dim(c, ds, metric)) if get_m_dim(c, ds, metric) is not None else '-'}</td>"
                        for c in ckpts)
                    body += f"<tr><td class='ds-name'>{ds}</td><td>{metric}</td>{cells}</tr>"
            dims_html += f"""
    <div class="card">
        <h3>{benchmark} (MRL dim {dim})</h3>
        <table>
            <thead><tr><th>Dataset</th><th>Metric</th>{head}</tr></thead>
            <tbody>{body}</tbody>
        </table>
    </div>"""

    class_datasets = sorted({ds for r in all_results.values() for ds in r["class"].keys()})
    cap_datasets = sorted({ds for r in all_results.values() for ds in r["cap"].keys()})
    seg_datasets = sorted({ds for r in all_results.values() for ds in r["seg"].keys()})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VLM Evaluation Comparison</title>
<style>
    body {{ font-family: 'Inter', sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 40px 20px; }}
    .container {{ max-width: 1400px; margin: 0 auto; }}
    .header {{ background: #fff; padding: 24px 32px; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 24px; }}
    .header h1 {{ margin: 0 0 8px 0; font-size: 24px; font-weight: 700; }}
    .header .meta {{ font-size: 14px; color: #64748b; }}
    .card {{ background: #fff; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 24px; padding: 16px 24px; overflow-x: auto; }}
    .card h3 {{ margin-top: 8px; font-size: 15px; color: #64748b; }}
    table {{ width: 100%; border-collapse: collapse; text-align: left; font-size: 14px; margin-top: 10px; }}
    th {{ background: #f1f5f9; padding: 10px 14px; font-weight: 600; color: #475569; border-bottom: 1px solid #e2e8f0; white-space: nowrap; }}
    td {{ padding: 10px 14px; border-bottom: 1px solid #e2e8f0; }}
    tr:hover td {{ background: #f8fafc; }}
    .ds-name {{ font-weight: 500; }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>VLM Evaluation — Checkpoint Comparison</h1>
        <div class="meta">{' &nbsp;|&nbsp; '.join(f"{Path(c).name} ({vlm_by_ckpt[c].family}: {vlm_by_ckpt[c].model_name})" for c in ckpts)}</div>
    </div>
    {bench_table("class", class_datasets, class_metrics, get_m) if class_datasets else ""}
    {bench_table("cap", cap_datasets, cap_metrics, get_m) if cap_datasets else ""}
    {bench_table("seg", seg_datasets, seg_metrics, get_m) if seg_datasets else ""}
    <div class="section-title" style="font-size:18px;font-weight:600;margin:32px 0 16px 0;">MRL prefixes</div>
    {dims_html}
</div>
</body>
</html>"""
    html_path = str(outdir / "comparison.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Comparison report saved to {html_path}")
    return html_path


def print_summary(vlm: VLM, checkpoint_path: str,
                  class_results: Dict[str, Dict], cap_results: Dict[str, Dict],
                  seg_results: Dict[str, Dict]):
    """Compact console summary of the full-dimension numbers for one checkpoint."""
    print(f"\n{'=' * 78}\nSUMMARY: {Path(checkpoint_path).name}  ({vlm.family}: {vlm.model_name})\n{'=' * 78}")
    if class_results:
        print(f"  [class]  " + "  |  ".join(
            f"{ds}: Acc@1 {r['Acc@1'] * 100:.1f}%  T2I@1 {r['T2I_R@1'] * 100:.1f}%"
            for ds, r in sorted(class_results.items())))
    if cap_results:
        print(f"  [cap]    " + "  |  ".join(
            f"{ds}: T2I@1 {r['T2I_R@1'] * 100:.1f}%  I2T@1 {r['I2T_R@1'] * 100:.1f}%"
            for ds, r in sorted(cap_results.items())))
    if seg_results:
        print(f"  [seg]    " + "  |  ".join(
            f"{ds}: mIoU {r.get('mIoU', 0) * 100:.1f}% ({r.get('best_threshold', '-')})"
            for ds, r in sorted(seg_results.items())))
    print(f"{'=' * 78}")


# ==========================================
# Main Execution Pipeline
# ==========================================

def evaluate_checkpoint(vlm: VLM, ckpt_path: str, args, device: torch.device,
                        benchmark_root: Path) -> Dict[str, Dict]:
    """Run every enabled benchmark for one checkpoint."""
    class_dir = benchmark_root / "image-class"
    cap_dir = benchmark_root / "image-cap"
    seg_dir = benchmark_root / "image-seg"

    class_results: Dict[str, Dict] = {}
    cap_results: Dict[str, Dict] = {}
    seg_results: Dict[str, Dict] = {}

    # 1. Evaluate image-class/
    if not args.skip_class and class_dir.exists():
        for ds in sorted([d for d in class_dir.iterdir() if d.is_dir()]):
            print(f"\n[Image-Class] Evaluating {ds.name}...", end=" ", flush=True)
            t0 = time.time()
            res = evaluate_image_class(vlm, ds, device, args.batch_size, args.mrl_dims)
            print(f"done ({time.time() - t0:.1f}s) | Acc@1: {res['Acc@1'] * 100:.2f}% | T2I R@1: {res['T2I_R@1'] * 100:.2f}%")
            for dim, mrl_res in sorted(res["mrl_metrics"].items()):
                print(f"   -> Dim {dim}: Acc@1: {mrl_res.get('Acc@1', 0) * 100:.2f}% | T2I R@1: {mrl_res['T2I_R@1'] * 100:.2f}%")
            class_results[ds.name] = res

    # 2. Evaluate image-cap/
    if not args.skip_cap and cap_dir.exists():
        for p_file in sorted(cap_dir.glob("*.parquet")):
            ds_name = p_file.stem
            print(f"\n[Image-Cap] Evaluating {ds_name}...", end=" ", flush=True)
            t0 = time.time()
            res = evaluate_image_cap(vlm, p_file, device, args.batch_size, args.mrl_dims)
            print(f"done ({time.time() - t0:.1f}s) | T2I R@1: {res['T2I_R@1'] * 100:.2f}% | I2T R@1: {res['I2T_R@1'] * 100:.2f}%")
            for dim, mrl_res in sorted(res["mrl_metrics"].items()):
                print(f"   -> Dim {dim}: T2I R@1: {mrl_res['T2I_R@1'] * 100:.2f}% | I2T R@1: {mrl_res['I2T_R@1'] * 100:.2f}%")
            cap_results[ds_name] = res

    # 3. Evaluate image-seg/ (patch-level segmentation from text prompts)
    if not args.skip_seg and seg_dir.exists():
        for p_file in sorted(seg_dir.glob("*.parquet")):
            ds_name = p_file.stem
            print(f"\n[Image-Seg] Evaluating {ds_name}...", end=" ", flush=True)
            t0 = time.time()
            res = evaluate_image_seg(vlm, p_file, device, args.batch_size,
                                     args.mrl_dims, args.seg_percentiles)
            print(f"done ({time.time() - t0:.1f}s) | mIoU@best: {res.get('mIoU', 0) * 100:.2f}% "
                  f"(threshold: {res.get('best_threshold', '-')})")
            for dim, mrl_res in sorted(res["mrl_metrics"].items()):
                print(f"   -> Dim {dim}: mIoU@best: {mrl_res.get('mIoU', 0) * 100:.2f}%")
            seg_results[ds_name] = res

    return {"class": class_results, "cap": cap_results, "seg": seg_results}


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned CLIP / SigLIP2 checkpoints "
                                                 "on class, caption and segmentation suites with MRL support.")
    parser.add_argument("--ckpt_path", type=str, nargs="+", required=True,
                        help="One or more Lightning .ckpt paths (src/main.py runs: OpenAI CLIP "
                             "ViT-B/16|B/32 or SigLIP2 google/siglip2-*); family auto-detected")
    parser.add_argument("--benchmark_root", type=str, default=BENCHMARK_ROOT,
                        help=f"Benchmark root containing image-class/ image-cap/ image-seg/ (default: {BENCHMARK_ROOT})")
    parser.add_argument("--output_dir", type=str, default="eval_results",
                        help="Directory for HTML/JSON/CSV outputs (default: eval_results/)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--mrl_dims", type=int, nargs="+", default=[64, 128, 256],
                        help="MRL prefix dimensions to evaluate (full dim is always evaluated)")
    parser.add_argument("--seg_percentiles", type=int, nargs="+", default=[2, 5, 10, 20, 40],
                        help="Top-k%% of patches predicted foreground for the segmentation threshold sweep")
    parser.add_argument("--skip_class", action="store_true", help="Skip the image-class benchmarks")
    parser.add_argument("--skip_cap", action="store_true", help="Skip the image-caption benchmarks")
    parser.add_argument("--skip_seg", action="store_true", help="Skip the image-segmentation benchmarks")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else (
        torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    benchmark_root = Path(args.benchmark_root)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, Dict] = {}
    vlm_by_ckpt: Dict[str, VLM] = {}

    for ckpt_path in args.ckpt_path:
        print(f"\n{'#' * 78}\n# CHECKPOINT: {ckpt_path}\n# Evaluating MRL dimensions: {args.mrl_dims}\n{'#' * 78}")
        t0 = time.time()
        vlm = load_vlm(ckpt_path, device)
        vlm_by_ckpt[ckpt_path] = vlm
        res = evaluate_checkpoint(vlm, ckpt_path, args, device, benchmark_root)
        all_results[ckpt_path] = res

        stem = Path(ckpt_path).stem
        generate_html_report(ckpt_path, vlm, str(benchmark_root),
                             res["class"], res["cap"], res["seg"],
                             args.seg_percentiles, args.mrl_dims,
                             str(outdir / f"{stem}.html"))
        save_results_json(str(outdir / f"{stem}.json"), vlm, ckpt_path,
                          res["class"], res["cap"], res["seg"])
        print_summary(vlm, ckpt_path, res["class"], res["cap"], res["seg"])
        print(f"Total wall time for {stem}: {time.time() - t0:.1f}s")
        # free the previous backbone before loading the next one
        del vlm
        torch.cuda.empty_cache()

    if len(all_results) > 1:
        print(f"\n{'#' * 78}\n# COMPARISON across {len(all_results)} checkpoints\n{'#' * 78}")
        generate_comparison(str(outdir), all_results, vlm_by_ckpt, args.seg_percentiles, args.mrl_dims)


if __name__ == "__main__":
    main()
