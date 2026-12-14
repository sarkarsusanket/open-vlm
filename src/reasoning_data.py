"""Data pipeline for the reasoning-caption fine-tuning experiment.

One row of a ``reasoning_pair_*.parquet`` file is one training record::

    img_name, image (binary), global_caption (str),
    reasoning_captions (list[str], ~3),   c_j
    targets            (list[str], ~3),   t_j   -- positionally paired with c_j

The batch serves the weighted contrastive loss of reasoning_main.py:
image <-> global (weak, anti-drift), image <-> c_j, image <-> t_j, c_j <-> t_j.
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import io
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

import lightning.pytorch as pl

from data import RowGroupSampler
from utils.crops import center_square_box, sample_resized_crop_box

# CLIP official image statistics (the image tower is the official OpenAI CLIP ViT)
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# the only parquet columns the pipeline reads
NEED_COLS = ("image", "global_caption", "reasoning_captions", "targets")


class SkipSample(Exception):
    """Raised when a record cannot be materialised (missing caption, corrupt image)."""


@dataclass
class FileBlock:
    name: str
    path: Path
    num_row_groups: int
    cum_rows: np.ndarray        # cumulative row count at the end of every row group (int64)
    global_start: int           # first global row id of this file


class ReasoningIndex:
    """Lazy, row-group-level reader over the reasoning_pair_*.parquet files.

    Same scheme as shards.BlockIndex: a global row id resolves to (file, row) with a
    searchsorted, and the owning row group's columns are read once and LRU-cached per
    worker. No per-record python objects are kept.
    """

    def __init__(self, root: Union[str, Path], file_glob: str = "reasoning_pair_*.parquet",
                 row_group_cache: int = 4, verbose: bool = True):
        self.root = Path(root)
        self.row_group_cache = row_group_cache
        self._pf: Dict[int, pq.ParquetFile] = {}
        self._cache: "OrderedDict[Tuple[int, int], Dict[str, object]]" = OrderedDict()

        files = sorted(self.root.glob(file_glob))
        if not files:
            raise FileNotFoundError(f"no {file_glob} found in {self.root}")

        self.blocks: List[FileBlock] = []
        offset = 0
        for p in files:
            meta = pq.ParquetFile(p).metadata
            rows_per_group = np.array(
                [meta.row_group(i).num_rows for i in range(meta.num_row_groups)], dtype=np.int64)
            self.blocks.append(FileBlock(p.stem, p, meta.num_row_groups,
                                         np.cumsum(rows_per_group), offset))
            offset += int(rows_per_group.sum())
        self.total_rows = offset
        self.block_ends = np.array(
            [b.global_start + int(b.cum_rows[-1]) for b in self.blocks], dtype=np.int64)

        if verbose:
            print(f"[ReasoningIndex] {len(self.blocks)} files, {offset:,} rows, "
                  f"{sum(b.num_row_groups for b in self.blocks)} row groups")

    def __len__(self) -> int:
        return self.total_rows

    # --------------------------------------------------------------- pickling
    def __getstate__(self):
        d = self.__dict__.copy()
        d["_pf"], d["_cache"] = {}, OrderedDict()
        return d

    # ------------------------------------------------------------------ access
    def block_of(self, global_idx: int) -> int:
        return int(np.searchsorted(self.block_ends, int(global_idx), side="right"))

    def _read_row_group(self, b: int, rg: int) -> Dict[str, "pyarrow.Array"]:
        key = (b, rg)
        cols = self._cache.get(key)
        if cols is not None:
            self._cache.move_to_end(key)
            return cols
        pf = self._pf.get(b)
        if pf is None:
            pf = self._pf[b] = pq.ParquetFile(self.blocks[b].path)
        table = pf.read_row_group(rg, columns=list(NEED_COLS))
        cols = {name: table.column(name).combine_chunks() for name in NEED_COLS}
        self._cache[key] = cols
        while len(self._cache) > self.row_group_cache:
            self._cache.popitem(last=False)
        return cols

    def row(self, global_idx: int) -> Dict[str, object]:
        """Python values of NEED_COLS for one global row (row group read, cached)."""
        b = self.block_of(global_idx)
        blk = self.blocks[b]
        row_in_blk = int(global_idx) - blk.global_start
        rg = int(np.searchsorted(blk.cum_rows, row_in_blk, side="right"))
        local = row_in_blk - (0 if rg == 0 else int(blk.cum_rows[rg - 1]))
        cols = self._read_row_group(b, rg)
        return {name: cols[name][local].as_py() for name in NEED_COLS}


class ReasoningDataset(Dataset):
    """One split (a set of global row ids) served lazily from the reasoning parquets."""

    def __init__(self, index: ReasoningIndex, indices: np.ndarray,
                 image_resolution: int = 224, train: bool = True,
                 crop_scale: Tuple[float, float] = (0.5, 1.0), hflip_prob: float = 0.0):
        self.index = index
        self.indices = np.ascontiguousarray(indices, dtype=np.int64)
        self.image_resolution = image_resolution
        self.train = train
        self.crop_scale = crop_scale
        self.hflip_prob = hflip_prob

    def __len__(self) -> int:
        return len(self.indices)

    def groups(self) -> List[Tuple[int, int, np.ndarray]]:
        """(file, row_group, rows-in-this-group) for every row group, in file order.

        ``rows`` is the (sorted) slice of the dataset's global row ids that live in the
        group, so a split that only owns part of a file's rows still serves whole groups:
        each group is read once and its owned rows are drawn out of it.
        """
        idx = self.indices
        out: List[Tuple[int, int, np.ndarray]] = []
        for b, blk in enumerate(self.index.blocks):
            start = blk.global_start
            prev = 0
            for rg in range(blk.num_row_groups):
                g0 = start + prev
                g1 = start + int(blk.cum_rows[rg])
                prev = int(blk.cum_rows[rg])
                lo = int(np.searchsorted(idx, g0, side="left"))
                hi = int(np.searchsorted(idx, g1, side="left"))
                if hi > lo:
                    out.append((b, rg, idx[lo:hi].copy()))
        return out

    def build(self, global_idx: int) -> Dict[str, Any]:
        rec = self.index.row(global_idx)
        g = rec.get("global_caption")
        caps = rec.get("reasoning_captions") or []
        tgts = rec.get("targets") or []
        caps = [c.strip() for c in caps if isinstance(c, str) and c.strip()]
        tgts = [t.strip() for t in tgts if isinstance(t, str) and t.strip()]
        if not isinstance(g, str) or not g.strip() or not caps or len(caps) != len(tgts):
            raise SkipSample("missing global caption or unpaired reasoning/targets")

        # train: fresh randomness every call; val: deterministic per row
        rng = random.Random(random.getrandbits(64) if self.train else 7919 * int(global_idx) + 17)

        try:
            img = Image.open(io.BytesIO(rec["image"])).convert("RGB")
        except Exception as e:  # corrupt / truncated / null image bytes
            raise SkipSample(f"unreadable image for {global_idx!r}") from e
        iw, ih = img.size
        if self.train:
            box = sample_resized_crop_box(iw, ih, self.crop_scale, rng=rng)
            flip = rng.random() < self.hflip_prob
        else:
            box, flip = center_square_box(iw, ih), False
        l, t, cw, ch = box
        res = self.image_resolution
        img = img.crop((l, t, l + cw, t + ch)).resize((res, res), Image.Resampling.BICUBIC)
        if flip:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
        return {
            "image": np.ascontiguousarray(arr.transpose(2, 0, 1)),
            "global": g.strip(),
            "caps": caps,
            "targets": tgts,
        }

    def __getitem__(self, i: int) -> Dict[str, Any]:
        n = len(self.indices)
        for attempt in range(min(n, 64)):
            j = int(self.indices[(i + attempt) % n])
            try:
                sample = self.build(j)
                break
            except SkipSample:
                continue  # unreadable row: ignore it and try the next record
        else:
            raise RuntimeError(f"no readable sample found among {n} records (all corrupt?)")
        sample["image"] = torch.from_numpy(sample["image"])
        return sample


class ReasoningCollator:
    """Turns a list of raw samples into ONE batch of tokenised tensors (no python strings).

    Batch layout (B images; K_i = number of (c_j, t_j) pairs of image i;
    U = sum_i K_i, the flattened pair bank — c and t banks are aligned positionally)::

        images        (B, 3, H, W)      decoded + cropped pixels
        global_tokens (B, L)            the original captions
        caps_tokens   (U, L)            reasoning captions c_{i,j}
        caps_img      (U,) long         image row each caption belongs to
        caps_slot     (U,) long         pair index j inside its image (c_j <-> t_j pairing)
        tgt_tokens    (U, L)            targets t_{i,j}, in the same order as caps_tokens
        tgt_img       (U,) long
        tgt_slot      (U,) long
    """

    def __init__(self, tokenizer, context_length: int):
        self.tokenizer = tokenizer
        self.context_length = context_length

    def tokenize(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.context_length,
                             return_tensors="pt")
        return {k: enc[k] for k in ("input_ids", "attention_mask")}

    def __call__(self, samples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            "images": torch.stack([s["image"] for s in samples]),
            "global_tokens": self.tokenize([s["global"] for s in samples]),
        }
        caps_t, caps_i, caps_s = [], [], []
        tgt_t, tgt_i, tgt_s = [], [], []
        for i, s in enumerate(samples):
            for j, (c, t) in enumerate(zip(s["caps"], s["targets"])):
                caps_t.append(c)
                caps_i.append(i)
                caps_s.append(j)
                tgt_t.append(t)
                tgt_i.append(i)
                tgt_s.append(j)
        out["caps_tokens"] = self.tokenize(caps_t)
        out["caps_img"] = torch.tensor(caps_i, dtype=torch.long)
        out["caps_slot"] = torch.tensor(caps_s, dtype=torch.long)
        out["tgt_tokens"] = self.tokenize(tgt_t)
        out["tgt_img"] = torch.tensor(tgt_i, dtype=torch.long)
        out["tgt_slot"] = torch.tensor(tgt_s, dtype=torch.long)
        return out


class ReasoningDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        batch_size: int = 256,
        num_workers: int = 12,
        val_fraction: float = 0.1,
        split_seed: int = 0,
        # train on a random subset of the train split (1.0 = every row); the subset is drawn
        # once per run with `sample_seed`, so every epoch sees the same sampled rows
        sample_fraction: float = 1.0,
        sample_seed: int = 0,
        file_glob: str = "reasoning_pair_*.parquet",
        # linked from the model section in reasoning_main.py (do not set them under `data:`)
        image_model_name: str = "ViT-B/32",
        image_resolution: int = 224,
        context_length: int = 77,
        tokenizer_name: str = "openai/clip-vit-base-patch16",
        # augmentation
        crop_scale: Tuple[float, float] = (0.5, 1.0),
        hflip_prob: float = 0.0,
        # io
        row_group_cache: int = 4,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.index: Optional[ReasoningIndex] = None
        self.train_dataset = None
        self.val_dataset = None
        self.collator = None

    def setup(self, stage: str = "fit"):
        if self.index is not None:
            return
        h = self.hparams
        self.index = ReasoningIndex(h.data_dir, file_glob=h.file_glob,
                                    row_group_cache=h.row_group_cache)

        perm = np.random.RandomState(h.split_seed).permutation(len(self.index))
        n_val = int(len(perm) * h.val_fraction)
        val_idx, train_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])

        if h.sample_fraction < 1.0:
            n_train = max(1, int(len(train_idx) * h.sample_fraction))
            sel = np.random.RandomState(h.sample_seed).choice(len(train_idx), size=n_train,
                                                              replace=False)
            train_idx = np.sort(train_idx[sel])

        self.train_dataset = ReasoningDataset(
            self.index, train_idx, h.image_resolution, train=True,
            crop_scale=tuple(h.crop_scale), hflip_prob=h.hflip_prob)
        self.val_dataset = ReasoningDataset(
            self.index, val_idx, h.image_resolution, train=False,
            crop_scale=tuple(h.crop_scale), hflip_prob=0.0)

        tokenizer = AutoTokenizer.from_pretrained(h.tokenizer_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.collator = ReasoningCollator(tokenizer, h.context_length)

    @staticmethod
    def _sampler(dataset: ReasoningDataset, shuffle: bool) -> RowGroupSampler:
        # With DDP the process group is up (Lightning initialises it before building the
        # dataloaders) and the base DistributedSampler resolves num_replicas/rank from it.
        # Without one (single device), resolve them explicitly so the base __init__ does not
        # try to query an uninitialised default group.
        if torch.distributed.is_initialized():
            return RowGroupSampler(dataset, shuffle=shuffle)
        return RowGroupSampler(dataset, num_replicas=1, rank=0, shuffle=shuffle)

    def train_dataloader(self) -> DataLoader:
        h = self.hparams
        # forkserver: same rationale as data.CLIPDataModule — workers must not fork from a
        # rank that holds an NCCL communicator, a CUDA context and C++ (pyarrow/glibc) threads.
        return DataLoader(self.train_dataset, batch_size=h.batch_size,
                          num_workers=h.num_workers,
                          multiprocessing_context="forkserver",
                          sampler=self._sampler(self.train_dataset, shuffle=True),
                          pin_memory=True, drop_last=True, collate_fn=self.collator)

    def val_dataloader(self) -> DataLoader:
        h = self.hparams
        return DataLoader(self.val_dataset, batch_size=h.batch_size,
                          num_workers=h.num_workers,
                          multiprocessing_context="forkserver",
                          sampler=self._sampler(self.val_dataset, shuffle=False),
                          pin_memory=True, collate_fn=self.collator)
