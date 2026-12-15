import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # tokenizing happens inside dataloader workers

import hashlib
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoTokenizer

import lightning.pytorch as pl

from model import clip_variant_info
from shards import BlockIndex, SampleBuilder, SampleConfig, SkipSample
from utils.text import build_unique


class AerialClipDataset(Dataset):
    """One split (a set of global row ids) served lazily from the block parquets."""

    def __init__(self, index: BlockIndex, indices: np.ndarray, cfg: SampleConfig):
        self.index = index
        self.indices = np.ascontiguousarray(indices, dtype=np.int64)
        self.builder = SampleBuilder(index, cfg)

    def __len__(self) -> int:
        return len(self.indices)

    def groups(self) -> List[Tuple[int, int, np.ndarray]]:
        """(block, row_group, rows-in-this-group) for every row group, in file order.

        ``rows`` is the (sorted) slice of the dataset's global row ids that live in the
        group, so a split that only owns part of a block's rows still serves whole groups:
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

    def __getitem__(self, i: int) -> Dict[str, Any]:
        n = len(self.indices)
        for attempt in range(min(n, 64)):
            j = int(self.indices[(i + attempt) % n])
            try:
                sample = self.builder.build(j)
                break
            except SkipSample:
                continue  # unreadable row: ignore it and try the next record
        else:
            raise RuntimeError(f"no readable sample found among {n} records (all corrupt?)")
        sample["image"] = torch.from_numpy(sample["image"])
        return sample


class RowGroupSampler(DistributedSampler):
    """Yields the dataset's global row ids row-group by row-group (locality-preserving).

    Per epoch: the groups are shuffled, then every group's rows are shuffled before being
    yielded, so consecutive batches come from the same ~10k-row group (one ~157MB parquet
    read serves ~30 batches at bs 1024) instead of random-accessing one group per row.

    It subclasses ``DistributedSampler`` on purpose: Lightning's DDP pass-through check is
    ``isinstance(sampler, DistributedSampler)``, and anything else in the training stage gets
    wrapped by a DistributedSamplerWrapper that materialises ``list(sampler)`` and indexes it
    at random positions — which would destroy the group locality. DDP partitioning is done
    here, base-sampler style: the whole (group-shuffled) index list is padded to the shared
    ``total_size`` and rank r takes every ``num_replicas``-th position. That keeps the DDP
    invariants — every row is served by exactly one rank per epoch and every rank yields the
    same count (``num_samples``) — while each rank's picks inside a group stay contiguous in
    its own sequence, so its batches still come from whole groups.

    ``set_epoch`` (inherited) drives the per-epoch group/row shuffle, so it is called by
    Lightning for both the fit and the validation loop.
    """

    def __init__(self, dataset: AerialClipDataset, num_replicas: Optional[int] = None,
                 rank: Optional[int] = None, shuffle: bool = True, seed: int = 0,
                 drop_last: bool = False):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle,
                         seed=seed, drop_last=drop_last)
        self._groups = dataset.groups()

    def __iter__(self):
        groups = list(self._groups)  # a copy: rng.shuffle below mutates the list
        indices: List[int] = []
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(groups)
        for _, _, g in groups:
            if self.shuffle:
                g = g[rng.sample(range(len(g)), len(g))]
            indices.extend(int(r) for r in g)

        # base DistributedSampler split: pad to the shared total_size, then stride by rank.
        # Every row lands with exactly one rank and all ranks yield num_samples entries.
        if not self.drop_last:
            pad = self.total_size - len(indices)
            if pad > 0:
                if pad <= len(indices):
                    indices += indices[:pad]
                else:
                    indices += (indices * math.ceil(pad / len(indices)))[:pad]
        else:
            indices = indices[: self.total_size]
        return iter(indices[self.rank:: self.num_replicas])


class ClipCollator:
    """Turns a list of raw samples into ONE batch of tokenised tensors (no python strings).

    Batch layout (B images; every text group runs through the CLIP text tower)::

        images              (B, 3, H, W)              decoded + cropped pixels
        global_tokens       (B, L)                    summary caption
        translated_tokens   (T, L)                    compact bank of the non-empty translated
        translated_img      (T,) long                 summaries (T <= B); translated_img[t] is the
                                                      image row the translation belongs to
        cap_tokens          (B, L)                    whole dense caption (summary stands in)
        cf_cap_tokens       (C, L)                    compact bank of the non-empty whole
                                                      counterfactual paragraphs (C <= B); pure
                                                      negatives for the dense_cap_cf loss
        dense_tokens        (Ud, L)                   UNIQUE dense sentences, followed by the
        dense_pos           (B, Ud) bool              cf hard-negative sentences; pos[i, u] =
        dense_neg           (B, Ud) bool              sentence u is one of image i's sentences /
                                                      image i owns column u as a negative
        kw_tokens           (Uk, L)                   unique keyword sets: positive combinations,
        kw_pos              (B, Uk) bool              absent single keywords and swapped-keyword
        kw_neg              (B, Uk) bool              hard negatives
        region_tokens       (Ur, L)                   unique region keywords (templated)
        region_cov          (B, K, g, g) float        per-region fraction of every patch cell covered
        region_txt          (B, K) long               index into region_tokens, -1 = padding

    A group is left out of the dict when the batch has nothing for it (the matching loss is
    then skipped). Positives are de-duplicated by content, so a sentence / keyword shared by
    several images is a positive for all of them instead of a false negative; a hard negative
    identical to a real positive is dropped. Keyword sampling is seeded from the batch's
    keyword content, so it is deterministic for a fixed batch but varies across batches.
    """

    def __init__(self, tokenizer, context_length: int, grid: int,
                 keyword_subsets: int = 2, keyword_negs: int = 2,
                 keyword_hard_negs: int = 1, keyword_hard_neg_swap: int = 1,
                 region_template: str = "{}"):
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.grid = grid
        self.keyword_subsets = keyword_subsets
        self.keyword_negs = keyword_negs
        self.keyword_hard_negs = keyword_hard_negs
        self.keyword_hard_neg_swap = keyword_hard_neg_swap
        self.region_template = region_template

    def tokenize(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.context_length,
                             return_tensors="pt")
        if "attention_mask" not in enc:
            # The SigLIP2 (Gemma-style) tokenizer emits input_ids only. Padding is always
            # right padding with a reserved pad id, so "not pad" IS the attention mask.
            enc["attention_mask"] = (enc["input_ids"] != self.tokenizer.pad_token_id).to(torch.long)
        return {k: enc[k] for k in ("input_ids", "attention_mask")}

    def _keyword_batch(self, keywords: List[List[str]], rng: random.Random):
        """Build the batch's unique keyword sets with content-based positive / owned-negative masks.

        Returns (uniq_sets, pos (B,U) bool, neg (B,U) bool). ``keywords[i]`` are the keywords that
        are present in image i. A set is a positive for every image whose keyword set contains all
        of its keywords (so shared combinations never become false negatives); it is a negative
        only for the images that actually generated it as one.
        """
        B = len(keywords)
        present = [frozenset(ks) for ks in keywords]
        union = sorted({k for ks in keywords for k in ks})
        sets: Dict[frozenset, Tuple[str, ...]] = {}
        generated: List[Set[frozenset]] = [set() for _ in range(B)]

        for i, Kset in enumerate(present):
            K = sorted(Kset)
            absent = [k for k in union if k not in Kset]

            combos: List[Tuple[str, ...]] = []
            if K:
                for _ in range(self.keyword_subsets):
                    size = rng.randint(1, len(K))
                    sub = tuple(rng.sample(K, size))
                    key = frozenset(sub)
                    sets[key] = tuple(sorted(key))
                    generated[i].add(key)
                    combos.append(sub)

            if absent:
                for k in rng.sample(absent, min(self.keyword_negs, len(absent))):
                    key = frozenset((k,))
                    sets.setdefault(key, (k,))
                    generated[i].add(key)

            for _ in range(self.keyword_hard_negs):
                if not combos or not absent:
                    break
                base = list(rng.choice(combos))
                for _ in range(self.keyword_hard_neg_swap):
                    if absent:
                        base[rng.randrange(len(base))] = rng.choice(absent)
                key = frozenset(base)
                sets[key] = tuple(sorted(key))
                generated[i].add(key)

        uniq = sorted(sets, key=lambda key: tuple(sorted(key)))
        col = {key: j for j, key in enumerate(uniq)}
        pos = torch.zeros(B, len(uniq), dtype=torch.bool)
        neg = torch.zeros(B, len(uniq), dtype=torch.bool)

        postings: Dict[str, Set[int]] = {}
        for i, Kset in enumerate(present):
            for k in Kset:
                postings.setdefault(k, set()).add(i)
        for j, key in enumerate(uniq):
            if not key:
                continue
            owners = set.intersection(*(postings.get(k, set()) for k in key))
            for i in owners:
                pos[i, j] = True
        for i in range(B):
            for key in generated[i]:
                neg[i, col[key]] = True
        neg &= ~pos
        return [sets[k] for k in uniq], pos, neg

    def __call__(self, samples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        B = len(samples)
        out: Dict[str, torch.Tensor] = {}

        out["images"] = torch.stack([s["image"] for s in samples])
        out["global_tokens"] = self.tokenize([s["summary"] for s in samples])

        # ---- translated summaries: compact bank + row -> image mapping
        tr = [(i, s["translated"]) for i, s in enumerate(samples) if s.get("translated")]
        if tr:
            out["translated_tokens"] = self.tokenize([t for _, t in tr])
            out["translated_img"] = torch.tensor([i for i, _ in tr], dtype=torch.long)

        # ---- whole captions + whole counterfactual paragraphs
        out["cap_tokens"] = self.tokenize([s.get("dense_text") or s["summary"] for s in samples])
        cf = [s["cf_cap"] for s in samples if s.get("cf_cap")]
        if cf:
            out["cf_cap_tokens"] = self.tokenize(cf)

        # ---- dense sentences + cf hard negatives (sentence j of the cf paragraph negates j)
        if any(s["dense"] for s in samples):
            uniq, idx = build_unique([s["dense"] for s in samples])
            positives = set(uniq)
            texts = list(uniq)
            hard_col: Dict[str, int] = {}
            owners: Dict[int, set] = {}
            for i, s in enumerate(samples):
                for h in s["hard_negs"]:
                    if h in positives:  # a cf twin identical to a real one stays a real one
                        continue
                    if h not in hard_col:
                        hard_col[h] = len(texts)
                        texts.append(h)
                    owners.setdefault(hard_col[h], set()).add(i)
            pos = torch.zeros(B, len(texts), dtype=torch.bool)
            for i, ix in enumerate(idx):
                for j in ix:
                    pos[i, j] = True
            neg = torch.zeros(B, len(texts), dtype=torch.bool)
            for u, imgs in owners.items():
                for i in imgs:
                    neg[i, u] = True
            out["dense_tokens"] = self.tokenize(texts)
            out["dense_pos"] = pos
            out["dense_neg"] = neg

        # ---- keywords: positive combinations, absent-keyword negatives, swapped hard negatives
        if any(s["keywords"] for s in samples):
            key = "|".join(sorted({k for s in samples for k in s["keywords"]}))
            rng = random.Random(int.from_bytes(hashlib.md5(key.encode()).digest()[:8], "little"))
            uniq, pos, neg = self._keyword_batch([s["keywords"] for s in samples], rng)
            out["kw_tokens"] = self.tokenize([" ".join(kws) for kws in uniq])
            out["kw_pos"] = pos
            out["kw_neg"] = neg

        # ---- masked regions: one slot per region, coverage-weighted pooling happens in the model
        if any(s["region_kws"] for s in samples):
            fmt = [[self.region_template.format(k) for k in s["region_kws"]] for s in samples]
            uniq, _ = build_unique(fmt)
            table = {t: j for j, t in enumerate(uniq)}
            K = max(len(f) for f in fmt)
            cov = torch.zeros(B, K, self.grid, self.grid)
            txt = torch.full((B, K), -1, dtype=torch.long)
            for i, (s, f) in enumerate(zip(samples, fmt)):
                n = len(f)  # one slot per region, even if a keyword repeats inside one image
                if n:
                    cov[i, :n] = torch.from_numpy(np.asarray(s["region_cov"], dtype=np.float32))
                    txt[i, :n] = torch.tensor([table[t] for t in f])
            out["region_tokens"] = self.tokenize(uniq)
            out["region_cov"] = cov
            out["region_txt"] = txt
        return out


class CLIPDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        image_col: str = "image",
        batch_size: int = 1024,
        num_workers: int = 30,
        val_fraction: float = 0.1,
        split_seed: int = 0,
        # train on a random subset of the train split (1.0 = every row); the subset is drawn
        # once per run with `sample_seed`, so every epoch sees the same sampled rows. Val is
        # always the full val split.
        sample_fraction: float = 1.0,
        sample_seed: int = 0,
        # restrict to specific blocks (e.g. ["01"] -> only block_01.parquet); None/[] = all
        block_names: Optional[List[str]] = None,
        # linked from the model section in main.py (do not set them under `data:`)
        image_model_name: str = "ViT-B/16",
        image_resolution: int = 224,
        context_length: int = 77,
        tokenizer_name: str = "openai/clip-vit-base-patch16",
        use_masks: bool = False,
        use_dense: bool = True,
        use_cf_cap: bool = True,
        use_translated: bool = True,
        use_keywords: bool = True,
        use_hard_negatives: bool = True,
        # dense captions / hard negatives
        dense_max_sentences: int = 5,
        hard_neg_per_image: int = 4,
        # keyword groups (positive combinations / absent-keyword negatives / swapped hard negatives)
        keyword_subsets: int = 2,
        keyword_negs: int = 2,
        keyword_hard_negs: int = 1,
        keyword_hard_neg_swap: int = 1,
        # regions
        mask_subdir: str = "masks",
        max_regions_per_image: int = 8,
        region_template: str = "{}",
        # augmentation (dense captions mention north/east/left/right: no flips)
        crop_scale: Tuple[float, float] = (0.5, 1.0),
        hflip_prob: float = 0.0,
        # io
        row_group_cache: int = 4,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.index: Optional[BlockIndex] = None
        self.train_dataset = None
        self.val_dataset = None
        self.collator = None

    def setup(self, stage: str = "fit"):
        if self.index is not None:
            return
        h = self.hparams
        info = clip_variant_info(h.image_model_name)  # grid + tokenizer of the trained variant
        self.index = BlockIndex(h.data_dir, image_col=h.image_col, use_masks=h.use_masks,
                                mask_subdir=h.mask_subdir, row_group_cache=h.row_group_cache,
                                block_names=list(h.block_names) if h.block_names else None)

        perm = np.random.RandomState(h.split_seed).permutation(len(self.index))
        n_val = int(len(perm) * h.val_fraction)
        val_idx, train_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])

        if h.sample_fraction < 1.0:
            n_train = max(1, int(len(train_idx) * h.sample_fraction))
            sel = np.random.RandomState(h.sample_seed).choice(len(train_idx), size=n_train,
                                                              replace=False)
            train_idx = np.sort(train_idx[sel])

        def cfg(train: bool) -> SampleConfig:
            return SampleConfig(
                image_resolution=h.image_resolution, grid=info["grid"], train=train,
                crop_scale=tuple(h.crop_scale), hflip_prob=h.hflip_prob,
                use_dense=h.use_dense, use_cf_cap=h.use_cf_cap,
                use_hard_negatives=h.use_hard_negatives and h.use_dense,
                hard_neg_per_image=h.hard_neg_per_image,
                dense_max_sentences=h.dense_max_sentences,
                use_translated=h.use_translated, use_keywords=h.use_keywords,
                use_masks=h.use_masks, max_regions_per_image=h.max_regions_per_image,
                image_mean=tuple(info.get("image_mean", (0.48145466, 0.4578275, 0.40821073))),
                image_std=tuple(info.get("image_std", (0.26862954, 0.26130258, 0.27577711))))

        self.train_dataset = AerialClipDataset(self.index, train_idx, cfg(True))
        self.val_dataset = AerialClipDataset(self.index, val_idx, cfg(False))

        tokenizer = AutoTokenizer.from_pretrained(h.tokenizer_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.collator = ClipCollator(
            tokenizer, h.context_length, info["grid"],
            h.keyword_subsets, h.keyword_negs, h.keyword_hard_negs, h.keyword_hard_neg_swap,
            h.region_template)

    @staticmethod
    def _sampler(dataset: AerialClipDataset, shuffle: bool) -> RowGroupSampler:
        # With DDP the process group is up (Lightning initialises it before building the
        # dataloaders) and the base DistributedSampler resolves num_replicas/rank from it.
        # Without one (single device), resolve them explicitly so the base __init__ does not
        # try to query an uninitialised default group.
        if torch.distributed.is_initialized():
            return RowGroupSampler(dataset, shuffle=shuffle)
        return RowGroupSampler(dataset, num_replicas=1, rank=0, shuffle=shuffle)

    def train_dataloader(self) -> DataLoader:
        h = self.hparams
        # forkserver: workers fork from a clean, single-threaded server process
        # instead of from this rank, which by then has an active NCCL
        # communicator, a live CUDA context, and dozens of C++ (pyarrow/glibc)
        # threads. Forking from that multi-threaded C++-active state is
        # intermittently unsafe: the parent can hang inside Process.start()
        # (os.fork / stdio-flush), and a child can inherit a held C++ lock and
        # livelock at 100% CPU. A stalled rank then blocks its peers in the
        # next allreduce until the 5-minute NCCL watchdog aborts the job
        # (the silent code -6 crashes). Verified: dataset + collator pickle
        # cleanly and main.py's top level (re-imported in every forkserver
        # worker) is side-effect-free.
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
