#!/usr/bin/env python
"""Generate SAM 3 masks for every object in `objects_list`, per image row.

Input
-----
A directory of parquet files (e.g. /data/ssarkar/vlm/datav0/block_XX.parquet).
Each row is an image-text pair. Columns used (all configurable):
- `image`        -- the image, stored as raw bytes in the parquet (or a path)
- `img_name`     -- unique row key, used to name the outputs
- `objects_list` -- comma-separated object keywords (from enrich_captions.py)

Output (default: <input-dir>/masks/block_xx/)
---------------------------------------------
Per image row (one numpy per row, only when at least one object was found):
- <img_name>.npy       -- uint8 array of shape (K, H, W). Layer i is the mask
                            of the i-th *non-empty* object; all instances of an
                            object are unioned into one layer (plus an optional
                            fraction-mask layer when `--mask-fraction > 0`).
- <img_name>_map.csv   -- the map of the i-th layer:
                            layer, object, num_instances, max_score, mean_score, pixels
Empty masks (object not found, or zero pixels) are NOT stored. If no object in
the list is found for an image, no .npy/.csv is written for that row.

Speed design
------------
- Official SAM 3 batched API: up to --batch-size images, each with ALL of its
  object text-queries, in ONE model forward per batch (backbone + text encoder
  amortized over the whole batch).
- bfloat16 autocast + TF32 (as in the official notebook).
- One model per GPU; --workers-per-gpu processes per GPU (default 2) for
  CPU/GPU overlap. Row partitioning (idx % nworkers) keeps load balanced.
- Parquet streamed with pyarrow.iter_batches -- the 13-73 GB files are never
  fully loaded into RAM.
- Resumable: rows whose .npy already exists are skipped (use --overwrite to redo).
- Files are written atomically (csv first, .npy last as the completion marker).

SAM 3 source
------------
Uses the repo at scripts/sam3 (facebookresearch/sam3). Either `pip install -e
scripts/sam3` or let this script add it to sys.path (done automatically).

Environment notes
-----------------
- Python >= 3.12, torch >= 2.7 (per the sam3 README).
- Weights: downloaded from huggingface.co/facebook/sam3 (access approval +
  `hf auth login` required), or point --checkpoint at a local sam3.pt.

Usage
-----
    python /home/ssarkar/open-vlm/scripts/generate_sam_masks.py --input-dir /data/ssarkar/vlm/datav0 --gpus 2,3,4,5,7

    # full run (resumable; re-running skips finished rows)
    python scripts/generate_sam_masks.py \
        --input-dir /data/ssarkar/vlm/datav0 \
        --gpus 1,6,7 --workers-per-gpu 2 --batch-size 16 --mask-fraction 0.5
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")

import argparse
import csv
import hashlib
import io
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable=None, **_kwargs):
        return iterable


# Make the sam3 repo (scripts/sam3) importable without pip install.
SAM3_REPO = Path(__file__).resolve().parent / "sam3"
if SAM3_REPO.is_dir() and str(SAM3_REPO) not in sys.path:
    sys.path.insert(0, str(SAM3_REPO))

# ---- Compat shim -------------------------------------------------------------
# setuptools >= 81 no longer ships pkg_resources, but sam3's model_builder
# imports it (only to locate assets/bpe_simple_vocab_16e6.txt.gz). Register a
# minimal fallback so this script works on both old and new setuptools.
try:
    import pkg_resources  # noqa: F401
except ImportError:
    import importlib
    import types

    _shim = types.ModuleType("pkg_resources")

    def _resource_filename(package_name: str, resource: str) -> str:
        parts = package_name.split(".")
        pkg = None
        for i in range(len(parts), 0, -1):
            try:
                pkg = importlib.import_module(".".join(parts[:i]))
                break
            except ImportError:
                continue
        if pkg is None:
            raise ImportError(f"cannot locate package {package_name!r}")
        base = (
            os.path.dirname(pkg.__file__)
            if getattr(pkg, "__file__", None)
            else os.path.abspath(pkg.__path__[0])
        )
        return os.path.join(base, *resource.split("/"))

    _shim.resource_filename = _resource_filename  # type: ignore[attr-defined]
    sys.modules["pkg_resources"] = _shim

CSV_HEADER_DEFAULT = [
    "layer",
    "object",
    "num_instances",
    "max_score",
    "mean_score",
    "pixels",
]
CSV_HEADER_INSTANCE = ["layer", "object", "instance", "score", "pixels"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def safe_name(name: str) -> str:
    """Filesystem-safe row key derived from img_name."""
    stem = Path(str(name)).stem or str(name)
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in stem)


def parse_objects(value, max_objects: int) -> list[str]:
    """Parse the objects_list cell into a deduped list of keywords."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items = [str(x) for x in value]
    else:
        items = str(value).split(",")
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        t = it.strip().lower()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
            if len(out) >= max_objects:
                break
    return out


def load_image(val):
    """Load an image from parquet cell bytes or a filesystem path."""
    if val is None or Image is None:
        return None
    try:
        if isinstance(val, (bytes, bytearray, memoryview)):
            b = bytes(val)
            if not b:
                return None
            return Image.open(io.BytesIO(b)).convert("RGB")
        p = Path(str(val))
        if p.is_file():
            return Image.open(p).convert("RGB")
    except Exception:
        return None
    return None


def make_fraction_mask(
    h: int, w: int, fraction: float, mode: str = "block", seed: int = 0
) -> np.ndarray:
    """Return a uint8 (H, W) mask with `fraction` of pixels set to 1."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if fraction <= 0.0:
        return mask
    fraction = min(float(fraction), 1.0)
    target_pix = int(round(h * w * fraction))
    if target_pix <= 0:
        return mask
    if target_pix >= h * w:
        return np.ones((h, w), dtype=np.uint8)

    rng = np.random.default_rng(seed)
    if mode == "random":
        flat_idx = rng.choice(h * w, size=target_pix, replace=False)
        mask.flat[flat_idx] = 1
        return mask

    # Contiguous rectangular block covering ~target_pix
    bh = max(1, min(h, int(round(h * np.sqrt(fraction)))))
    bw = max(1, min(w, int(round(target_pix / bh))))
    bw = min(w, bw)
    bh = min(h, max(1, target_pix // bw))
    top = int(rng.integers(0, max(1, h - bh + 1)))
    left = int(rng.integers(0, max(1, w - bw + 1)))
    mask[top : top + bh, left : left + bw] = 1
    return mask


def stable_seed(key: str) -> int:
    """Deterministic 32-bit seed from row key."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def list_gpus() -> list[int]:
    """Visible GPU indices: honour CUDA_VISIBLE_DEVICES, else query nvidia-smi."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd.strip():
        return [int(x) for x in cvd.split(",") if x.strip() != ""]
    try:
        out = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15
        ).stdout
        return list(range(out.count("GPU ")))
    except Exception:
        return [0]


# --------------------------------------------------------------------------- #
# Worker (one process per GPU-slot; spawned so CUDA state is clean)
# --------------------------------------------------------------------------- #
def run_worker(
    wid: int,
    nworkers: int,
    gpu: int,
    args: argparse.Namespace,
    files: list[str],
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, args.cpu_threads)))
    os.environ.setdefault("MKL_NUM_THREADS", str(max(1, args.cpu_threads)))

    import torch

    torch.set_num_threads(max(1, args.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # NOTE: hold references to these context managers for the worker's whole
    # lifetime. torch's inference_mode/autocast are RAII context objects - a
    # temporary like `torch.inference_mode().__enter__()` is garbage-collected
    # right away, which silently EXITS inference mode. The model then runs with
    # grad enabled and sam3's fused kernels raise "Expected grad to be disabled".
    autocast_cm = None
    if args.amp != "off":
        dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
        autocast_cm = torch.autocast("cuda", dtype=dtype)
        autocast_cm.__enter__()
    inference_cm = torch.inference_mode()
    inference_cm.__enter__()

    # ---- SAM 3 (from scripts/sam3) -----------------------------------------
    from sam3.eval.postprocessors import PostProcessImage
    from sam3.model.utils.misc import copy_data_to_device
    from sam3.model_builder import build_sam3_image_model
    from sam3.train.data.collator import collate_fn_api as collate
    from sam3.train.data.sam3_image_dataset import (
        Datapoint,
        FindQueryLoaded,
        Image as SAMImage,
        InferenceMetadata,
    )
    from sam3.train.transforms.basic_for_api import (
        ComposeAPI,
        NormalizeAPI,
        RandomResizeAPI,
        ToTensorAPI,
    )

    t0 = time.time()
    model = build_sam3_image_model(
        device="cuda",
        checkpoint_path=args.checkpoint,
        load_from_HF=args.checkpoint is None,
    )
    device = torch.device("cuda")

    transform = ComposeAPI(
        transforms=[
            RandomResizeAPI(
                sizes=args.resolution,
                max_size=args.resolution,
                square=True,
                consistent_transform=False,
            ),
            ToTensorAPI(),
            NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    postprocessor = PostProcessImage(
        max_dets_per_img=-1,
        iou_type="segm",
        use_original_sizes_box=True,
        use_original_sizes_mask=True,
        convert_mask_to_rle=False,
        detection_threshold=args.confidence,
        to_cpu=False,
    )
    print(f"[w{wid} gpu{gpu}] model ready in {time.time() - t0:.1f}s", flush=True)

    # ---- Per-row bookkeeping ------------------------------------------------
    stats = {"processed": 0, "empty": 0, "skipped_resume": 0, "errors": 0}

    def save_row(
        key: str,
        objs: list[str],
        qids: list[tuple[str, int]],
        results: dict,
        out_dir: Path,
    ) -> None:
        """Collect layers for one image and write <out_dir>/<key>.npy + _map.csv."""
        layers: list[np.ndarray] = []
        rows: list[list] = []
        for obj, qid in qids:
            res = results.get(qid)
            if res is None:
                continue
            masks = res.get("masks")
            if masks is None:
                continue
            # masks: Tensor (N, 1, H, W) [bool]  (never call bool() on it!)
            n_det = masks.shape[0] if isinstance(masks, torch.Tensor) else len(masks)
            if n_det == 0:
                continue
            scores = res.get("scores")
            if scores is not None:
                scores = [float(s) for s in scores]  # plain list -> no bool(tensor) traps
            else:
                scores = []
            insts: list[torch.Tensor] = []
            for m in masks:
                t = m.squeeze(0) if m.dim() > 2 else m
                if t.dtype != torch.bool:
                    t = t > 0.5  # logits -> binary
                if bool(t.any()):
                    insts.append(t)
            if not insts:
                continue  # object not found -> do not store empty mask

            if args.per_instance:
                for k, t in enumerate(insts):
                    arr = t.cpu().numpy().astype(np.uint8)
                    npix = int(arr.sum())
                    if npix < args.min_pixels:
                        continue
                    layers.append(arr)
                    s = float(scores[k]) if k < len(scores) else float("nan")
                    rows.append([len(layers) - 1, obj, k, f"{s:.4f}", npix])
            else:
                union = torch.stack(insts, dim=0).any(dim=0)
                arr = union.cpu().numpy().astype(np.uint8)
                npix = int(arr.sum())
                if npix < args.min_pixels:
                    continue
                layers.append(arr)
                sc = scores[: len(insts)]
                rows.append(
                    [
                        len(layers) - 1,
                        obj,
                        len(insts),
                        f"{max(sc):.4f}" if sc else "",
                        f"{(sum(sc) / len(sc)):.4f}" if sc else "",
                        npix,
                    ]
                )

        if not layers:
            stats["empty"] += 1
            return

        if args.mask_fraction > 0.0:
            h, w = layers[0].shape
            fmask = make_fraction_mask(
                h,
                w,
                fraction=args.mask_fraction,
                mode=args.mask_mode,
                seed=stable_seed(key),
            )
            npix = int(fmask.sum())
            if npix >= args.min_pixels:
                layers.append(fmask)
                label = f"mask_{args.mask_mode}_{args.mask_fraction:.2f}"
                if args.per_instance:
                    rows.append([len(layers) - 1, label, 0, "", npix])
                else:
                    rows.append([len(layers) - 1, label, 1, "", "", npix])

        out_dir.mkdir(parents=True, exist_ok=True)
        out_npy = out_dir / f"{key}.npy"
        out_csv = out_dir / f"{key}_map.csv"
        header = CSV_HEADER_INSTANCE if args.per_instance else CSV_HEADER_DEFAULT

        # csv first, .npy last -> .npy is the atomic "done" marker for resume.
        tmp_csv = out_csv.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

        # Pass an open binary handle to np.save so NumPy doesn't append ".npy"
        # and turn tmp_npy into "<key>.npy.tmp.npy".
        tmp_npy = out_npy.with_suffix(".npy.tmp")
        with open(tmp_npy, "wb") as f:
            np.save(f, np.stack(layers, axis=0), allow_pickle=False)

        os.replace(tmp_npy, out_npy)
        os.replace(tmp_csv, out_csv)
        stats["processed"] += 1

    def flush(rows: list[tuple[str, bytes | str, object]], out_dir: Path) -> None:
        """Run one batched forward for a list of (key, image_cell, objects_cell)."""
        prepared = []
        for key, img_cell, obj_cell in rows:
            pil = load_image(img_cell)
            if pil is None:
                stats["errors"] += 1
                print(f"[w{wid}] {key}: unreadable image, skipped", flush=True)
                continue
            objs = parse_objects(obj_cell, args.max_objects)
            if not objs:
                stats["empty"] += 1
                continue
            prepared.append((key, pil, objs))

        if not prepared:
            return

        datapoints = []
        qmaps: list[list[tuple[str, int]]] = []
        qid = 0
        for key, pil, objs in prepared:
            wpx, hpx = pil.size
            dp = Datapoint(find_queries=[], images=[])
            dp.images = [SAMImage(data=pil, objects=[], size=[hpx, wpx])]
            qids = []
            for obj in objs:
                qid += 1
                dp.find_queries.append(
                    FindQueryLoaded(
                        query_text=obj,
                        image_id=0,
                        object_ids_output=[],
                        is_exhaustive=True,
                        query_processing_order=0,
                        inference_metadata=InferenceMetadata(
                            coco_image_id=qid,
                            original_image_id=qid,
                            original_category_id=1,
                            original_size=[wpx, hpx],
                            object_id=0,
                            frame_index=0,
                        ),
                    )
                )
                qids.append((obj, qid))
            datapoints.append(transform(dp))
            qmaps.append(qids)

        batch = None
        output = None
        results = None
        try:
            batch = collate(datapoints, dict_key="dummy")["dummy"]
            batch = copy_data_to_device(batch, device, non_blocking=True)
            output = model(batch)
            results = postprocessor.process_results(output, batch.find_metadatas)
        except Exception as e:  # keep the long-running job alive
            stats["errors"] += len(prepared)
            if not stats.get("_tb_logged"):  # log the full traceback once
                stats["_tb_logged"] = True
                import traceback

                print(
                    f"[w{wid}] batch forward failed ({len(prepared)} rows):\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
            else:
                print(
                    f"[w{wid}] batch forward failed ({len(prepared)} rows): {e}",
                    flush=True,
                )
            return
        finally:
            del datapoints
            if batch is not None:
                del batch

        for (key, _pil, _objs), qids in zip(prepared, qmaps):
            try:
                save_row(key, _objs, qids, results, out_dir)
            except Exception as e:
                stats["errors"] += 1
                print(f"[w{wid}] {key}: save failed: {e}", flush=True)
        del output, results

    # ---- Stream every parquet file, our rows only ---------------------------
    columns = [args.image_col, args.name_col, args.objects_col]
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        stem = Path(fpath).stem
        out_dir = Path(args.output_dir) / stem
        out_dir.mkdir(parents=True, exist_ok=True)
        n_rows = pf.metadata.num_rows
        my_rows = (n_rows - 1 - wid) // nworkers + 1 if wid < n_rows else 0
        pbar = tqdm(
            total=my_rows,
            desc=f"w{wid}/{Path(fpath).name}",
            position=wid,
            leave=False,
            mininterval=2.0,
        )
        offset = 0
        pending: list[tuple[str, bytes | str, object]] = []
        done_limit = args.limit and stats["processed"] >= args.limit

        for rb in pf.iter_batches(batch_size=args.read_batch, columns=columns):
            if done_limit:
                break
            names = rb.column(args.name_col).to_pylist()
            imgs = rb.column(args.image_col).to_pylist()
            objs = rb.column(args.objects_col).to_pylist()
            for i in range(rb.num_rows):
                gidx = offset + i
                if gidx % nworkers != wid:
                    continue
                pbar.update(1)
                if args.limit and stats["processed"] >= args.limit:
                    done_limit = True
                    break
                name = names[i]
                if name is None:
                    continue
                key = safe_name(name)
                if not args.overwrite and (out_dir / f"{key}.npy").exists():
                    stats["skipped_resume"] += 1
                    continue
                pending.append((key, imgs[i], objs[i]))
                if len(pending) >= args.batch_size:
                    flush(pending, out_dir)
                    pending = []
            offset += rb.num_rows
            if done_limit:
                break
        if pending and not (args.limit and stats["processed"] >= args.limit):
            flush(pending, out_dir)
        pbar.close()

    print(
        f"[w{wid} gpu{gpu}] DONE: {stats['processed']} saved, "
        f"{stats['empty']} empty, {stats['skipped_resume']} resumed, "
        f"{stats['errors']} errors",
        flush=True,
    )


# --------------------------------------------------------------------------- #
# CLI / main
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Folder of block_XX.parquet files.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root (default: <input-dir>/masks).",
    )

    p.add_argument(
        "--image-col",
        default="image",
        help="Image column: raw bytes or a path (default: image).",
    )
    p.add_argument(
        "--name-col",
        default="img_name",
        help="Row-key column (default: img_name).",
    )
    p.add_argument(
        "--objects-col",
        default="objects_list",
        help="Objects column (default: objects_list).",
    )

    # Parallelism / speed
    p.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU indices (default: all visible).",
    )
    p.add_argument(
        "--workers-per-gpu",
        type=int,
        default=2,
        help="SAM 3 model processes per GPU (default: 2).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Images per batched forward (default: 16).",
    )
    p.add_argument(
        "--read-batch",
        type=int,
        default=128,
        help="Parquet rows buffered at once (default: 128).",
    )
    p.add_argument(
        "--cpu-threads",
        type=int,
        default=8,
        help="torch CPU threads per worker (default: 8).",
    )
    p.add_argument(
        "--amp",
        choices=["bf16", "fp16", "off"],
        default="bf16",
        help="Autocast dtype (default: bf16).",
    )
    p.add_argument(
        "--resolution",
        type=int,
        default=1008,
        help="SAM 3 input resolution (default: 1008).",
    )

    # Model / generation
    p.add_argument(
        "--checkpoint",
        default=None,
        help="Local sam3.pt path. If unset, download from HuggingFace facebook/sam3.",
    )
    p.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Detection confidence threshold (default: 0.5).",
    )
    p.add_argument(
        "--max-objects",
        type=int,
        default=20,
        help="Max keywords per image to query (default: 20).",
    )
    p.add_argument(
        "--min-pixels",
        type=int,
        default=1,
        help="Drop masks with fewer pixels than this (default: 1 = only truly empty).",
    )
    p.add_argument(
        "--per-instance",
        action="store_true",
        help="One layer per instance instead of one union layer per object.",
    )
    p.add_argument(
        "--mask-fraction",
        type=float,
        default=0.5,
        help="Optional fraction in (0, 1] of image area to mask as an extra layer (e.g. 0.5 for 50%%).",
    )
    p.add_argument(
        "--mask-mode",
        choices=["block", "random"],
        default="block",
        help="How to place the fraction mask: contiguous 'block' or 'random' pixels (default: block).",
    )

    # Ops
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Stop after N saved images PER WORKER (0 = no limit; for smoke tests).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Redo rows that already have an .npy.",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    input_dir: Path = args.input_dir
    if not input_dir.is_dir():
        raise SystemExit(f"ERROR: input dir not found: {input_dir}")
    files = sorted(input_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"ERROR: no *.parquet files in {input_dir}")

    args.output_dir = str(args.output_dir or input_dir / "masks")

    gpus = [int(x) for x in args.gpus.split(",")] if args.gpus else list_gpus()
    nworkers = len(gpus) * args.workers_per_gpu
    specs = [
        (gi * args.workers_per_gpu + k, gpus[gi])
        for gi in range(len(gpus))
        for k in range(args.workers_per_gpu)
    ]

    print(f"Input dir : {input_dir} ({len(files)} parquet file(s))")
    print(f"Output dir: {args.output_dir}/<block>/<img>.npy + _map.csv")
    print(
        f"GPUs      : {gpus}  x {args.workers_per_gpu} worker(s)/GPU = {nworkers} process(es)"
    )
    print(
        f"Batch size: {args.batch_size} images/forward | amp={args.amp} | conf={args.confidence}"
    )
    print(
        f"Checkpoint: {args.checkpoint or 'HuggingFace facebook/sam3 (download once)'}"
    )
    if args.mask_fraction > 0.0:
        print(
            f"Mask frac : {args.mask_fraction:.2f} (mode={args.mask_mode})"
        )
    if args.limit:
        print(f"LIMIT     : {args.limit} saved image(s) per worker (smoke test)")

    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    procs = []
    for wid, gpu in specs:
        pr = ctx.Process(
            target=run_worker,
            args=(wid, nworkers, gpu, args, [str(f) for f in files]),
            name=f"sam3-w{wid}-g{gpu}",
        )
        pr.start()
        procs.append(pr)

    rc = 0
    for pr in procs:
        pr.join()
        rc = rc or pr.exitcode
    if rc != 0:
        print(
            f"ERROR: {sum(1 for pr in procs if pr.exitcode)} worker(s) exited with an error (code {rc})",
            file=sys.stderr,
        )
        return rc

    # ---- Summary -------------------------------------------------------------
    print("\n=== Output summary ===")
    total_npy = 0
    for f in files:
        d = Path(args.output_dir) / f.stem
        n = len(list(d.glob("*.npy"))) if d.is_dir() else 0
        total_npy += n
        print(f"  {d}: {n} .npy file(s)")
    print(f"  TOTAL: {total_npy}")
    return 0


if __name__ == "__main__":
    sys.exit(main())