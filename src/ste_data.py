"""Data for ST-CLIP training: bi-temporal image pairs + captions from the unified
change-detect corpus (/data/susanket/change-detect/unified/*.jsonl).

Rows are the task=captioning records: (pre_image, post_image) relative to the corpus
root plus ``answer`` / ``answers`` (1-5 captions). All captions of a row are used as
multi-positives for the contrastive loss (shared captions are de-duplicated across the
batch, so they are positives for every row that carries them instead of false negatives).
"""
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoTokenizer

import lightning.pytorch as pl

# official CLIP image statistics (the vision tower is the official OpenAI CLIP ViT)
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def load_captioning_rows(root: Path, split: str,
                         max_captions_per_row: Optional[int] = None) -> List[Dict[str, Any]]:
    """All task=captioning rows of a split whose pair + text are present and readable."""
    path = root / "unified" / f"{split}.jsonl"
    rows: List[Dict[str, Any]] = []
    for line in open(path):
        r = json.loads(line)
        if r.get("task") != "captioning":
            continue
        pre, post = r.get("pre_image"), r.get("post_image")
        caps = [c.strip() for c in (r.get("answers") or ([r["answer"]] if r.get("answer") else []))
                if isinstance(c, str) and c.strip()]
        if not (pre and post and caps):
            continue
        if not (root / pre).is_file() or not (root / post).is_file():
            continue
        if max_captions_per_row:
            caps = caps[:max_captions_per_row]
        rows.append({"id": r["id"], "dataset": r["dataset"], "pre": pre, "post": post,
                     "captions": caps})
    return rows


class ChangeCaptionDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], root: Path, resolution: int = 224):
        self.rows = rows
        self.root = root
        self.resolution = resolution

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        r = self.rows[i]
        return {
            "pre": _load_image(self.root / r["pre"], self.resolution),
            "post": _load_image(self.root / r["post"], self.resolution),
            "captions": r["captions"],
            "id": r["id"],
        }


def _load_image(path: Path, resolution: int) -> np.ndarray:
    img = Image.open(io.BytesIO(path.read_bytes())).convert("RGB")
    if img.size != (resolution, resolution):
        img = img.resize((resolution, resolution), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


class PairCollator:
    """Batch of pairs + one tokenised bank of the batch's UNIQUE captions.

    Layout: pre (B,3,H,W), post (B,3,H,W), tokens (T,77), mask (T,77), pos (B,T) bool.
    """

    def __init__(self, tokenizer, context_length: int = 77):
        self.tokenizer = tokenizer
        self.context_length = context_length

    def __call__(self, samples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        B = len(samples)
        uniq: List[str] = []
        table = {}
        for s in samples:
            for c in s["captions"]:
                if c not in table:
                    table[c] = len(uniq)
                    uniq.append(c)
        pos = torch.zeros(B, len(uniq), dtype=torch.bool)
        for i, s in enumerate(samples):
            for c in s["captions"]:
                pos[i, table[c]] = True

        enc = self.tokenizer(uniq, padding=True, truncation=True,
                             max_length=self.context_length, return_tensors="pt")
        return {
            "pre": torch.stack([torch.as_tensor(s["pre"], dtype=torch.float32) for s in samples]),
            "post": torch.stack([torch.as_tensor(s["post"], dtype=torch.float32) for s in samples]),
            "tokens": enc["input_ids"],
            "mask": enc["attention_mask"],
            "pos": pos,
            "ids": [s["id"] for s in samples],
        }


class STCLIPDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_root: str,
        batch_size: int = 256,
        num_workers: int = 12,
        image_resolution: int = 224,
        context_length: int = 77,
        tokenizer_name: str = "openai/clip-vit-base-patch16",
        max_captions_per_row: int = 5,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.train_dataset: Optional[ChangeCaptionDataset] = None
        self.val_dataset: Optional[ChangeCaptionDataset] = None
        self.collator: Optional[PairCollator] = None

    def setup(self, stage: str = "fit"):
        if self.train_dataset is not None:
            return
        h = self.hparams
        root = Path(h.data_root)
        self.train_dataset = ChangeCaptionDataset(
            load_captioning_rows(root, "train", h.max_captions_per_row), root, h.image_resolution)
        self.val_dataset = ChangeCaptionDataset(
            load_captioning_rows(root, "val", h.max_captions_per_row), root, h.image_resolution)
        print(f"[STCLIPDataModule] train={len(self.train_dataset):,}  val={len(self.val_dataset):,} "
              f"(pairs with captions, {h.data_root})")

        tok = AutoTokenizer.from_pretrained(h.tokenizer_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.collator = PairCollator(tok, h.context_length)

    @staticmethod
    def _sampler(dataset, shuffle: bool):
        if torch.distributed.is_initialized():
            return DistributedSampler(dataset, shuffle=shuffle, seed=0)
        return DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=shuffle, seed=0)

    def train_dataloader(self) -> DataLoader:
        h = self.hparams
        return DataLoader(self.train_dataset, batch_size=h.batch_size,
                          num_workers=h.num_workers, pin_memory=True, drop_last=True,
                          sampler=self._sampler(self.train_dataset, shuffle=True),
                          collate_fn=self.collator, prefetch_factor=4,
                          persistent_workers=h.num_workers > 0)

    def val_dataloader(self) -> DataLoader:
        h = self.hparams
        return DataLoader(self.val_dataset, batch_size=h.batch_size,
                          num_workers=h.num_workers, pin_memory=True, drop_last=False,
                          sampler=self._sampler(self.val_dataset, shuffle=False),
                          collate_fn=self.collator, prefetch_factor=4,
                          persistent_workers=h.num_workers > 0)
