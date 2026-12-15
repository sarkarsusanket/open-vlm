"""Compute and store the modality gap ("d") vector for a trained CLIP checkpoint.

Implements the post-hoc gap-removal protocol:

  1. Extract L2-normalised image / text embeddings for N paired samples
     (embeddings exactly as the model was trained to emit them:
     image CLS summary and EOS-pooled text, both in the native joint space).
  2. Modality centroids   mu_i = mean(z_i),  mu_t = mean(z_t)
  3. Gap vector           g    = mu_t - mu_i ;  d_hat = g / ||g||
  4. Gap removal          z'   = z - (z . d_hat) d_hat
  5. Re-normalise         z''  = z' / ||z'||
  6. Evaluate             R@1/5/10 (I2T & T2I), centroid distance,
                          intra-modality similarity preservation,
                          positive-pair cosine -- ORIGINAL vs GAP-REMOVED.

The gap direction is estimated on the REFERENCE split only and applied
unchanged to the EVAL split (the eval rows are never used to estimate it).

Artifacts (out_dir):
  d_vector.npy / d_vector.pt   the stored direction d_hat (L2-normalised)
  mu_image.npy / mu_text.npy   modality centroids (reference split, raw)
  meta.json                    provenance + statistics
  eval_results.json            step-6 metrics (original vs gap-removed)
  USAGE.md                     how to use the stored d vector

GPU: pinned to a single device via CUDA_VISIBLE_DEVICES (default "0").
"""
import os

# ---- environment pins (must happen before torch / src.* imports) -------------
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from model import build_model  # noqa: E402  (src/ on path; setdefault keeps our GPU pin)
from utils.crops import center_square_box  # noqa: E402

DEFAULT_CKPT = str(REPO_ROOT / "open-vlm/3zwym4kt/checkpoints/epoch=12-step=13572.ckpt")
DEFAULT_IMAGE_PARQUET = "/data/ssarkar/vlm/datav1/image-00.parquet"
DEFAULT_CAPTION_PARQUET = "/data/ssarkar/vlm/datav1/caption-00.parquet"
DEFAULT_OUT = str(REPO_ROOT / "open-vlm/3zwym4kt/gap_vector")

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def log(msg: str) -> None:
    print(f"[gap] {msg}", flush=True)


# --------------------------------------------------------------------------- model
def load_trained_clip(ckpt_path: str, device: torch.device):
    """Build the exact trained architecture from the Lightning checkpoint.

    The checkpoint is a LightningModule state dict with an OpenAICLIP under the
    ``model.`` prefix (303 keys, incl. logit_scale + logit_bias for the siglip
    loss variant). We strip the prefix, hand the plain state dict back to
    ``build_model`` (which infers every architectural dimension from the
    weights and loads strict=True), so the forward pass is byte-for-byte the
    one used in training.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    sd = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    assert "visual.conv1.weight" in sd, f"{ckpt_path}: no CLIP weights under 'model.'"
    # build_model() only accepts the official .pt layout: no logit_bias key. The
    # parameter is then created at its siglip init (-10) and never used by the
    # embedding forward passes (only the logits), so dropping the trained value
    # has zero effect on the embeddings we extract.
    has_bias = "logit_bias" in sd
    if has_bias:
        sd.pop("logit_bias")
    tmp = Path(ckpt_path).parent / "_plain_sd.tmp.pt"
    torch.save(sd, tmp)
    try:
        model = build_model(tmp, logit_scale_init=math.log(10.0),
                            logit_bias_init=-10.0 if has_bias else None)
    finally:
        tmp.unlink(missing_ok=True)
    model = model.to(device).eval()
    log(f"model: ViT-B/{sd['visual.conv1.weight'].shape[-1]}, embed_dim="
        f"{sd['text_projection'].shape[1]}, ctx={sd['positional_embedding'].shape[0]}, "
        f"logit_bias={'yes' if has_bias else 'no'} (loaded strict from {ckpt_path})")
    return model, {"embed_dim": int(sd["text_projection"].shape[1]),
                   "image_resolution": 224,
                   "context_length": int(sd["positional_embedding"].shape[0])}


# --------------------------------------------------------------------------- data
class RowGroupImageDataset(Dataset):
    """One image-*.parquet (file_name, image_bytes) served row-group by row-group.

    Returns (image_uint8 HxWx3, row_index). Corrupt rows are retried by moving
    to the next row, mirroring AerialClipDataset.
    """

    def __init__(self, parquet_path: str, image_resolution: int = 224,
                 row_group_cache: int = 2, rows: "np.ndarray | None" = None):
        import pyarrow.parquet as pq
        self.path = Path(parquet_path)
        self.resolution = image_resolution
        meta = pq.ParquetFile(parquet_path).metadata
        self.num_groups = meta.num_row_groups
        self.rows_per_group = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
        self.cum = np.cumsum(self.rows_per_group)
        self.total = int(self.cum[-1])
        self.subset = rows  # optional: only serve these global row ids (in iteration order)
        self._cache: dict = {}
        self._cache_max = row_group_cache
        self._pf = None  # opened lazily (not pickled; workers re-open from path)

    def __len__(self):
        return int(len(self.subset)) if self.subset is not None else self.total

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_pf"], d["_cache"] = None, {}
        return d

    def _group_cols(self, rg: int):
        cols = self._cache.get(rg)
        if cols is None:
            import pyarrow.parquet as pq
            if self._pf is None:
                self._pf = pq.ParquetFile(self.path)
            t = self._pf.read_row_group(rg, columns=["image_bytes"])
            cols = t.column("image_bytes").combine_chunks()
            self._cache[rg] = cols
            while len(self._cache) > self._cache_max:
                self._cache.pop(min(self._cache))
        return cols

    def __getitem__(self, i: int):
        import io
        from PIL import Image
        n = len(self)
        last_err = None
        for a in range(min(n, 64)):
            if self.subset is not None:
                j = int(self.subset[(i + a) % n])
            else:
                j = int((i + a) % self.total)
            rg = int(np.searchsorted(self.cum, j, side="right"))
            local = j - (0 if rg == 0 else int(self.cum[rg - 1]))
            try:
                raw = self._group_cols(rg)[local].as_py()
                img = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception as e:  # corrupt row: try the next one
                last_err = e
                continue
            iw, ih = img.size
            l, t, s, _ = center_square_box(iw, ih)
            img = img.crop((l, t, l + s, t + s)).resize(
                (self.resolution, self.resolution), Image.Resampling.BICUBIC)
            arr = np.asarray(img, dtype=np.uint8)
            return arr, j
        raise RuntimeError(f"no readable row near index {i}: {last_err}")


def collate(items):
    # np.array(): a fresh writable C-contiguous copy (pin_memory views can be read-only)
    imgs = torch.stack([torch.from_numpy(np.array(x)) for x, _ in items])  # (B,H,W,3) uint8
    rows = torch.tensor([r for _, r in items], dtype=torch.long)
    return imgs, rows


def load_summaries(caption_parquet: str):
    """(summaries, file_names) for every row; None where status!=ok or empty."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(caption_parquet)
    names, summaries = [], []
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=["file_name", "status", "summary"])
        names.extend(t["file_name"].to_pylist())
        sts = t["status"].to_pylist()
        sm = t["summary"].to_pylist()
        for s, x in zip(sts, sm):
            summaries.append(x if (s == "ok" and isinstance(x, str) and x.strip()) else None)
    return summaries, names


def pre_tokenize(summaries, tokenizer, context_length: int, chunk: int = 100_000):
    """ids/mask (N, L) int32/int8 for every summary (right padding, pad == EOS).
    ``summaries`` must contain no None entries (filter them first)."""
    n = len(summaries)
    ids = np.empty((n, context_length), dtype=np.int32)
    mask = np.zeros((n, context_length), dtype=np.int8)
    for i0 in range(0, n, chunk):
        enc = tokenizer(summaries[i0:i0 + chunk], padding="max_length",
                        max_length=context_length, truncation=True, return_tensors="np")
        ids[i0:i0 + chunk] = enc["input_ids"]
        mask[i0:i0 + chunk] = enc["attention_mask"]
    return ids, mask


# --------------------------------------------------------------------- inference
def encode_images_stream(model, dl, pos_of, n_valid, device, embed_dim: int):
    """Decode-then-encode in ONE streaming pass (no full-image RAM materialisation).

    ``pos_of`` maps original parquet row id -> position in the valid list (-1 = skip).
    Returns L2-normalised embeddings (n_valid, D) fp16 and the coverage count.
    """
    out = np.empty((n_valid, embed_dim), dtype=np.float16)
    mean = torch.from_numpy(CLIP_MEAN).reshape(1, 3, 1, 1).to(device)
    std = torch.from_numpy(CLIP_STD).reshape(1, 3, 1, 1).to(device)
    t0 = time.time()
    done = 0
    seen = np.zeros(n_valid, dtype=bool)
    for imgs, rows in dl:
        r = rows.cpu().numpy()
        pos = pos_of[r]
        keep = pos >= 0
        if not bool(keep.any()):
            continue
        imgs = imgs[torch.from_numpy(keep)]
        pos = pos[keep]
        x = torch.from_numpy(np.ascontiguousarray(imgs.numpy().transpose(0, 3, 1, 2)))
        x = x.to(device, non_blocking=True)
        x = (x.float() / 255.0 - mean) / std  # mean/std already on device
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.forward_image(x)
        z = F.normalize(z.float(), dim=-1)
        out[pos] = z.cpu().numpy().astype(np.float16)
        seen[pos] = True
        done += int(len(pos))
        if done % 102_400 < 1024:
            log(f"  images {done:,}/{n_valid:,}  "
                f"({done / max(time.time() - t0, 1e-6):,.0f} img/s)")
    missing = int((~seen).sum())
    if missing:
        raise RuntimeError(f"{missing} valid rows never encoded (corrupt neighbours?); aborting")
    return out


def encode_text_pass(model, ids, mask, device, batch_size: int, embed_dim: int):
    """L2-normalised text embeddings (N, D) fp16; rows in the order of ``ids``."""
    out = np.empty((len(ids), embed_dim), dtype=np.float16)
    n = len(ids)
    t0 = time.time()
    for b0 in range(0, n, batch_size):
        t = torch.from_numpy(ids[b0:b0 + batch_size]).to(device, non_blocking=True)
        m = torch.from_numpy(mask[b0:b0 + batch_size]).to(device, non_blocking=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.forward_text(t, m)
        z = F.normalize(z.float(), dim=-1)
        out[b0:b0 + batch_size] = z.cpu().numpy().astype(np.float16)
        if b0 % (batch_size * 20) < batch_size:
            log(f"  texts  {b0 + batch_size:,}/{n:,}  "
                f"({(b0 + batch_size) / max(time.time() - t0, 1e-6):,.0f} txt/s)")
    return out


# ----------------------------------------------------------------------- metrics
def recall_at_k(zi, zt, k_max=10):
    """In-set retrieval R@k for query set zi against target set zt (rows aligned)."""
    dev = zi.device
    n = zi.shape[0]
    ranks = torch.empty(n, dtype=torch.long, device=dev)
    chunk = 4096
    for i0 in range(0, n, chunk):
        S = (zi[i0:i0 + chunk] @ zt.t())
        true = torch.diagonal(S)
        ranks[i0:i0 + chunk] = (S > true.unsqueeze(1)).sum(1) + 1
    return {f"r@{k}": float((ranks <= k).float().mean().item()) for k in (1, 5, 10)
            if k <= k_max}


def mean_offdiag_cosine(z):
    """Mean cosine over all distinct pairs.  Uses sum_{i,j} z_i.z_j = ||sum_i z_i||^2
    minus the diagonal sum ||z_i||^2 -- O(N*D), no N x N matrix."""
    n = z.shape[0]
    c = z.sum(0)  # (D,)
    total = float(c @ c)
    diag = float((z * z).sum())
    return (total - diag) / (n * (n - 1))


def gap_remove(z, d_hat):
    proj = z @ d_hat  # (N,)
    z = z - proj[:, None] * d_hat[None, :]
    return z / torch.norm(z, dim=1, keepdim=True).clamp_min(1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--image_parquet", default=DEFAULT_IMAGE_PARQUET)
    ap.add_argument("--caption_parquet", default=DEFAULT_CAPTION_PARQUET)
    ap.add_argument("--out_dir", default=DEFAULT_OUT)
    ap.add_argument("--n_ref", type=int, default=800_000,
                    help="reference split size used to ESTIMATE the gap vector")
    ap.add_argument("--n_eval", type=int, default=200_000,
                    help="held-out split used only to EVALUATE (gap applied unchanged)")
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--batch_images", type=int, default=512)
    ap.add_argument("--batch_texts", type=int, default=2048)
    ap.add_argument("--num_workers", type=int, default=16)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} -> {device}, "
        f"{torch.cuda.get_device_name(0)}")

    # ---- model ---------------------------------------------------------------
    model, arch = load_trained_clip(args.ckpt, device)

    # ---- data ----------------------------------------------------------------
    summaries, cap_names = load_summaries(args.caption_parquet)
    ds = RowGroupImageDataset(args.image_parquet, arch["image_resolution"])
    n = min(len(ds), len(summaries))
    log(f"pairs: {n:,} (images={len(ds):,}, captions={len(summaries):,})")
    assert n >= args.n_ref + args.n_eval, "not enough paired rows for ref+eval splits"

    # row-alignment sanity (image-00/caption-00 are emitted row-aligned; verify a sample)
    if len(cap_names) == n:
        import pyarrow.parquet as pq
        im_names = pq.ParquetFile(args.image_parquet).read_row_group(0,
                                                                     columns=["file_name"])["file_name"].to_pylist()
        bad = sum(1 for a, b in zip(im_names, cap_names) if a != b)
        log(f"row-alignment check on first group: {len(im_names)} rows, {bad} mismatches")

    # keep only rows with a usable summary (a few caption rows can be non-ok/empty)
    valid_rows = np.flatnonzero([s is not None for s in summaries[:n]]).astype(np.int64)
    n_valid_rows = int(len(valid_rows))
    if n_valid_rows < n:
        log(f"excluding {n - n_valid_rows:,} rows without a usable summary -> {n_valid_rows:,} pairs")
    assert n_valid_rows >= args.n_ref + args.n_eval, "not enough valid pairs for ref+eval splits"
    n = n_valid_rows

    # fixed split (seeded): estimate on ref, evaluate on eval -- eval never used for estimation
    perm = np.random.RandomState(args.split_seed).permutation(n)
    ref_rows = valid_rows[perm[:args.n_ref]]
    eval_rows = valid_rows[perm[args.n_ref:args.n_ref + args.n_eval]]
    all_rows = valid_rows  # sorted (flatnonzero), so position <-> row maps by searchsorted
    ref_pos = np.searchsorted(all_rows, ref_rows)
    eval_pos = np.searchsorted(all_rows, eval_rows)
    log(f"splits: reference={len(ref_pos):,}  eval={len(eval_pos):,} (seed={args.split_seed})")

    # pre-tokenize the valid summaries once (right padding, pad == EOS == 49407);
    # order matches all_rows exactly
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    log(f"tokenizer: pad/eos={tok.pad_token_id}")
    valid_summaries = [summaries[i] for i in all_rows]
    t0 = time.time()
    ids, tmask = pre_tokenize(valid_summaries, tok, arch["context_length"])
    log(f"pre-tokenized {len(valid_summaries):,} summaries in {time.time() - t0:.0f}s")

    n_ds = len(ds)
    dl = DataLoader(ds, batch_size=args.batch_images, num_workers=args.num_workers,
                    multiprocessing_context="forkserver",
                    collate_fn=collate, pin_memory=True)

    # ---- passes ----------------------------------------------------------------
    # image rows -> position in the valid list (invalid rows are skipped in-stream)
    pos_of = np.full(n_ds, -1, dtype=np.int64)
    pos_of[all_rows] = np.arange(n)

    t0 = time.time()
    z_i = encode_images_stream(model, dl, pos_of, n, device, arch["embed_dim"])
    log(f"image embeddings done in {time.time() - t0:.0f}s")
    del dl, pos_of
    gc.collect()

    t0 = time.time()
    z_t = encode_text_pass(model, ids, tmask, device, args.batch_texts, arch["embed_dim"])
    log(f"text embeddings done in {time.time() - t0:.0f}s")
    del ids, tmask
    gc.collect()

    # ---- gap vector (reference split only) --------------------------------------
    mu_i = z_i[ref_pos].astype(np.float32).mean(axis=0)
    mu_t = z_t[ref_pos].astype(np.float32).mean(axis=0)
    g = mu_t - mu_i
    g_norm = float(np.linalg.norm(g))
    d_hat = (g / g_norm).astype(np.float32)
    log(f"||g|| = {g_norm:.4f}  (N_ref={len(ref_rows):,})")
    log(f"cos(mu_i, mu_t) = {float(mu_i @ mu_t):.6f}")

    np.save(out_dir / "d_vector.npy", d_hat)
    torch.save(d_hat, out_dir / "d_vector.pt")
    np.save(out_dir / "mu_image.npy", mu_i)
    np.save(out_dir / "mu_text.npy", mu_t)
    log(f"stored d vector -> {out_dir / 'd_vector.npy'}")

    # ---- step 6: evaluate on the held-out eval split (gap applied unchanged) ----
    Ei = torch.from_numpy(z_i[eval_pos]).float().to(device)
    Et = torch.from_numpy(z_t[eval_pos]).float().to(device)
    log(f"eval split: {Ei.shape[0]:,} pairs")

    def centroid_distance(Zi, Zt):
        return float(torch.norm(Zt.mean(0) - Zi.mean(0)))

    def pos_pair_cosine(Zi, Zt):
        return float((Zi * Zt).sum(1).mean())

    def evaluate(zi, zt, tag):
        out = {
            "i2t": recall_at_k(zi, zt),
            "t2i": recall_at_k(zt, zi),
            "centroid_distance": centroid_distance(zi, zt),
            "img_img_mean_cos": mean_offdiag_cosine(zi),
            "txt_txt_mean_cos": mean_offdiag_cosine(zt),
            "pos_pair_cos": pos_pair_cosine(zi, zt),
        }
        log(f"[{tag}] " + "  ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in out.items()))
        return out

    t0 = time.time()
    res_orig = evaluate(Ei, Et, "original")
    log(f"original metrics in {time.time() - t0:.0f}s")

    d_gpu = torch.from_numpy(d_hat).to(device)
    t0 = time.time()
    res_gap = evaluate(gap_remove(Ei, d_gpu), gap_remove(Et, d_gpu), "gap-removed")
    log(f"gap-removed metrics in {time.time() - t0:.0f}s")

    meta = {
        "artifact": "d_vector",
        "definition": "d_hat = (mu_text - mu_image) / ||mu_text - mu_image||, "
                      "L2-normalised modality gap direction, estimated on the reference split",
        "checkpoint": args.ckpt,
        "checkpoint_epoch": 12,
        "checkpoint_step": 13572,
        "architecture": arch,
        "loss_type": "siglip",
        "image_parquet": args.image_parquet,
        "caption_parquet": args.caption_parquet,
        "n_pairs": int(n),
        "n_reference": int(len(ref_rows)),
        "n_eval": int(len(eval_rows)),
        "split_seed": args.split_seed,
        "gap_norm": g_norm,
        "cos_mu_i_mu_t": float(mu_i @ mu_t),
        "d_hat_l2_norm": float(np.linalg.norm(d_hat)),
        "embedding_convention": {
            "image": "center square crop -> 224 bicubic -> CLIP mean/std -> visual CLS -> L2 norm",
            "text": "summary, CLIP BPE ctx 77, right padding (pad==EOS 49407), "
                    "EOS-pooled text_projection -> L2 norm",
            "precision": "bf16 autocast forward, fp32 normalisation/accumulation",
        },
        "how_to_use": "z' = z - (z.d_hat).d_hat;  z'' = z'/||z'||  (apply to BOTH modalities)",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    with open(out_dir / "eval_results.json", "w") as f:
        json.dump({"reference_split_estimates": {"gap_norm": g_norm,
                                                  "cos_mu_i_mu_t": float(mu_i @ mu_t)},
                   "original": res_orig, "gap_removed": res_gap}, f, indent=2)
    log(f"wrote {out_dir / 'meta.json'} and {out_dir / 'eval_results.json'}")
    log("done.")


if __name__ == "__main__":
    main()
