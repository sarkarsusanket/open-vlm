"""Torch-free access to the raw block-parquet + mask repo (decoded images, raw text).

Layout (xx = block id)::

    block_XX.parquet          image (binary), img_name, summary, dense_caption,
                              cf_dense_caption, objects_list, translated_col (+ unused cols);
                              one row group every ~10k rows
                              (scripts/rewrite_parquet_rowgroups.py)
    masks/block_XX/<stem>.npy (K, H, W) uint8 object masks, one channel per detected object,
                              stem = img_name stem (only some blocks have a masks/ dir)
    masks/block_XX/<stem>_map.csv
                              layer,object,num_instances,max_score,mean_score,pixels — one row
                              per mask channel; `object` is the channel's keyword. Channels
                              whose name contains `mask_block` are unnamed placeholders and
                              are never used as region keywords.

The index holds NO per-record python objects: a global row id (0..N-1 across the blocks, in
file order) resolves to (block, row) with a searchsorted, and the owning row group's columns
are read once and LRU-cached. A 10M-row corpus therefore costs a few offset arrays plus
~`row_group_cache` decoded row groups (~157MB image column each) per worker.

Sentence alignment: sentence j of ``cf_dense_caption`` negates sentence j of
``dense_caption`` (the cf generator preserves sentence boundaries), so hard negatives are
paired by position with the exact splitter from utils.text.
"""
from __future__ import annotations

import io
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from utils.crops import center_square_box, masks_to_grid, sample_resized_crop_box
from utils.text import parse_key_elements, split_sentences_exact

# CLIP official image statistics (the image tower is the official OpenAI CLIP ViT).
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# mask channels named like `mask_block_...` are unnamed placeholders, not keywords
MASK_PLACEHOLDER = "mask_block"

# the only parquet columns the pipeline ever reads (image bytes + the raw caption text)
NEED_COLS = ("image", "img_name", "summary", "dense_caption",
             "cf_dense_caption", "objects_list", "translated_col")


class SkipSample(Exception):
    """Raised when a record cannot be materialised (empty summary, corrupt image).

    The dataset catches this and moves on to another index instead of crashing the worker.
    """


@dataclass
class BlockInfo:
    name: str
    path: Path
    num_row_groups: int
    cum_rows: np.ndarray        # cumulative row count at the end of every row group (int64)
    global_start: int           # first global row id of this block
    mask_dir: Optional[Path]    # masks/block_XX/, None when the block has no usable masks


class BlockIndex:
    """Lazy, row-group-level reader over the block_XX.parquet files."""

    def __init__(self, root: Union[str, Path], image_col: str = "image",
                 use_masks: bool = False, mask_subdir: str = "masks",
                 row_group_cache: int = 4, block_names: Optional[List[str]] = None,
                 verbose: bool = True):
        self.root = Path(root)
        self.image_col = image_col
        self.use_masks = use_masks
        self.mask_subdir = mask_subdir
        self.row_group_cache = row_group_cache
        self._pf: Dict[int, pq.ParquetFile] = {}
        self._cache: "OrderedDict[Tuple[int, int], Dict[str, object]]" = OrderedDict()

        files = sorted(self.root.glob("block_*.parquet"))
        if not files:
            raise FileNotFoundError(f"no block_*.parquet found in {self.root}")
        if block_names:
            # accept bare names ("01"), stems ("block_01") or full names ("block_01.parquet")
            wanted = {str(n).removesuffix(".parquet").removeprefix("block_") for n in block_names}
            files = [p for p in files if p.stem.removeprefix("block_") in wanted]
            if not files:
                raise FileNotFoundError(
                    f"block_names={list(block_names)} matched no block_*.parquet in {self.root}")

        self.blocks: List[BlockInfo] = []
        offset = 0
        n_masked_blocks = 0
        for p in files:
            meta = pq.ParquetFile(p).metadata
            rows_per_group = np.array([meta.row_group(i).num_rows for i in range(meta.num_row_groups)],
                                     dtype=np.int64)
            mask_dir = self.root / mask_subdir / p.stem
            has_masks = use_masks and mask_dir.is_dir()
            if has_masks:
                n_masked_blocks += 1
            self.blocks.append(BlockInfo(
                p.stem, p, meta.num_row_groups, np.cumsum(rows_per_group), offset,
                mask_dir if has_masks else None))
            offset += int(rows_per_group.sum())
        self.total_rows = offset
        self.block_ends = np.array(
            [b.global_start + int(b.cum_rows[-1]) for b in self.blocks], dtype=np.int64)

        if verbose:
            print(f"[BlockIndex] {len(self.blocks)} blocks, {offset:,} rows, "
                  f"{sum(b.num_row_groups for b in self.blocks)} row groups"
                  + (f", masks in {n_masked_blocks} block(s)" if use_masks else ""))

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
        """Python values of the NEED_COLS for one global row (row group read, cached)."""
        b = self.block_of(global_idx)
        blk = self.blocks[b]
        row_in_blk = int(global_idx) - blk.global_start
        rg = int(np.searchsorted(blk.cum_rows, row_in_blk, side="right"))
        local = row_in_blk - (0 if rg == 0 else int(blk.cum_rows[rg - 1]))
        cols = self._read_row_group(b, rg)
        return {name: cols[name][local].as_py() for name in NEED_COLS}

    # ------------------------------------------------------------------- masks
    def load_masks(self, block: int, stem: str):
        """(K,H,W) uint8 masks (memory-mapped) + per-channel `object` names, or (None, None).

        The map csv is authoritative for the channel order; a channel count mismatch (or a
        missing/unreadable file) means the record simply has no usable regions.
        """
        blk = self.blocks[block]
        d = blk.mask_dir
        if d is None:
            return None, None
        p = d / f"{stem}.npy"
        if not p.exists():
            return None, None
        try:
            arr = np.load(p, mmap_mode="r")
        except (EOFError, ValueError, OSError):
            return None, None
        if arr.ndim == 2:
            arr = arr[None]
        if arr.ndim != 3:
            return None, None
        try:
            df = pd.read_csv(d / f"{stem}_map.csv")
            objects = [str(o).strip() for o in df["object"].tolist()]
        except (OSError, KeyError, ValueError):
            return None, None
        if len(objects) != arr.shape[0]:
            return None, None
        return arr, objects


@dataclass
class SampleConfig:
    image_resolution: int = 224
    grid: int = 14              # patch grid of the trained variant (14 for B/16, 7 for B/32,
                                # 8 for siglip2 patch32 @ 256px)
    train: bool = True
    crop_scale: Tuple[float, float] = (0.5, 1.0)
    hflip_prob: float = 0.0
    use_dense: bool = True
    use_cf_cap: bool = True     # whole counterfactual paragraph (dense_cap_cf loss)
    use_hard_negatives: bool = True
    hard_neg_per_image: int = 4
    dense_max_sentences: int = 5    # cap on the positive sentences (and their cf twins)
    use_translated: bool = True
    use_keywords: bool = True
    use_masks: bool = False
    max_regions_per_image: int = 8
    # per-variant image normalisation (OpenAI CLIP statistics by default; SigLIP2 uses 0.5/0.5)
    image_mean: Tuple[float, ...] = (0.48145466, 0.4578275, 0.40821073)
    image_std: Tuple[float, ...] = (0.26862954, 0.26130258, 0.27577711)


class SampleBuilder:
    """Builds one training sample (numpy / python objects only) from a global row id."""

    def __init__(self, index: BlockIndex, cfg: SampleConfig):
        self.index, self.cfg = index, cfg

    def build(self, global_idx: int) -> dict:
        cfg = self.cfg
        rec = self.index.row(global_idx)

        summ = rec.get("summary")
        if not isinstance(summ, str) or not summ.strip():
            raise SkipSample("empty summary")
        img_name = str(rec.get("img_name") or "")

        # train: fresh randomness every call; val: deterministic per row
        rng = random.Random(random.getrandbits(64) if cfg.train else 7919 * int(global_idx) + 17)

        try:
            img = Image.open(io.BytesIO(rec["image"])).convert("RGB")
        except Exception as e:  # corrupt / truncated / null image bytes
            raise SkipSample(f"unreadable image for {img_name or global_idx!r}") from e
        iw, ih = img.size
        if cfg.train:
            box = sample_resized_crop_box(iw, ih, cfg.crop_scale, rng=rng)
            flip = rng.random() < cfg.hflip_prob
        else:
            box, flip = center_square_box(iw, ih), False
        l, t, cw, ch = box
        res = cfg.image_resolution
        img = img.crop((l, t, l + cw, t + ch)).resize((res, res), Image.Resampling.BICUBIC)
        if flip:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mean = np.asarray(cfg.image_mean, dtype=np.float32)
        std = np.asarray(cfg.image_std, dtype=np.float32)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
        out = {
            "image": np.ascontiguousarray(arr.transpose(2, 0, 1)),
            "summary": summ.strip(),
            "dense": [], "dense_text": "", "hard_negs": [], "cf_cap": None,
            "keywords": [], "region_kws": [],
            "region_cov": np.zeros((0, cfg.grid, cfg.grid), np.float32),
            "translated": None,
        }

        dense = rec.get("dense_caption") or ""
        cf = rec.get("cf_dense_caption") or ""
        if cfg.use_dense:
            out["dense_text"] = dense.strip()
            full = split_sentences_exact(dense)
            if len(full) > cfg.dense_max_sentences:
                sel = sorted(rng.sample(range(len(full)), cfg.dense_max_sentences))
            else:
                sel = list(range(len(full)))
            out["dense"] = [full[i] for i in sel]
            if cfg.use_hard_negatives and sel and cf:
                cf_full = split_sentences_exact(cf)
                if len(cf_full) == len(full):  # cf sentence j negates dense sentence j
                    picks = rng.sample(sel, min(cfg.hard_neg_per_image, len(sel)))
                    out["hard_negs"] = [cf_full[i].strip() for i in picks if cf_full[i].strip()]
        if cfg.use_cf_cap and cf.strip():
            out["cf_cap"] = cf.strip()

        if cfg.use_translated:
            tr = rec.get("translated_col")
            if isinstance(tr, str) and tr.strip():
                out["translated"] = tr.strip()

        if cfg.use_keywords:
            out["keywords"] = sorted({k for k in parse_key_elements(rec.get("objects_list")) if k})

        if cfg.use_masks and img_name:
            stem = Path(img_name).stem
            b = self.index.block_of(global_idx)
            masks, objects = self.index.load_masks(b, stem)
            if masks is not None:
                # unnamed placeholder channels are not keywords and get no text target
                sel = [j for j, o in enumerate(objects) if o and MASK_PLACEHOLDER not in o]
                if sel:
                    cov = masks_to_grid(masks, sel, box, (iw, ih), cfg.grid, flip)
                    vis = [j for j in range(len(sel)) if cov[j].max() > 0]  # still visible after crop
                    if len(vis) > cfg.max_regions_per_image:
                        vis = sorted(rng.sample(vis, cfg.max_regions_per_image))
                    out["region_kws"] = [objects[sel[j]] for j in vis]
                    out["region_cov"] = cov[vis]
        return out
