"""Plot the matched (positive) vs random (negative) image-text cosine similarity
distributions BEFORE vs AFTER modality-gap removal, for the eval split of the
d-vector run.

Reuses the exact pipeline from compute_gap_vector.py (same model loading, same
deterministic split seed -> the SAME 198,856 eval pairs), and applies the STORED
d vector unchanged (as the protocol requires).

Outputs: <out_dir>/gap_sim_distributions.png  (two panels: before | after)
         <out_dir>/sim_distributions.npz      (positives + sampled negatives)
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from compute_gap_vector import (  # noqa: E402
    RowGroupImageDataset, collate, encode_images_stream, encode_text_pass,
    gap_remove, load_summaries, load_trained_clip, log, pre_tokenize)

CKPT = str(REPO_ROOT / "open-vlm/3zwym4kt/checkpoints/epoch=12-step=13572.ckpt")
IMAGE_PARQUET = "/data/ssarkar/vlm/datav1/image-00.parquet"
CAPTION_PARQUET = "/data/ssarkar/vlm/datav1/caption-00.parquet"
OUT_DIR = REPO_ROOT / "open-vlm/3zwym4kt/gap_vector"
D_VECTOR = OUT_DIR / "d_vector.npy"

# same split as the production run (seed 0): 795,421 ref / 198,856 eval
N_REF, N_EVAL, SPLIT_SEED = 795_421, 198_856, 0
N_NEG = 64            # random negatives sampled per positive image
NEG_CHUNK = 4096      # query chunk for negative sampling


def sample_negatives(zi, zt, n_neg: int, chunk: int, device):
    """Cosines of each image with n_neg random OTHER texts (uniform, i != j)."""
    n = zi.shape[0]
    out = np.empty((n, n_neg), dtype=np.float32)
    for i0 in range(0, n, chunk):
        m = min(chunk, n - i0)
        idx = torch.randint(0, n, (m, n_neg), device=device)
        diag = torch.arange(i0, i0 + m, device=device)[:, None]
        bad = idx == diag
        while bool(bad.any()):  # collision probability ~ n_neg/n per draw; exits almost instantly
            idx[bad] = torch.randint(0, n, (int(bad.sum()),), device=device)
            bad = idx == diag
        zq = zi[i0:i0 + m].unsqueeze(1)                # (m, 1, D)
        zg = zt[idx]                                   # (m, n_neg, D)
        out[i0:i0 + m] = (zq * zg).sum(-1).cpu().numpy()
    return out


def main():
    device = torch.device("cuda:0")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"device: {device} ({torch.cuda.get_device_name(0)})")

    model, arch = load_trained_clip(CKPT, device)

    # ---- same eval split as the production run ---------------------------------
    summaries, _ = load_summaries(CAPTION_PARQUET)
    n = min(1_000_000, len(summaries))
    valid_rows = np.flatnonzero([s is not None for s in summaries[:n]]).astype(np.int64)
    n_valid = len(valid_rows)
    perm = np.random.RandomState(SPLIT_SEED).permutation(n_valid)
    eval_rows = np.sort(valid_rows[perm[N_REF:N_REF + N_EVAL]]).astype(np.int64)
    log(f"eval rows: {len(eval_rows):,} (seed={SPLIT_SEED}, same split as production run)")

    # ---- embeddings (eval rows only) -------------------------------------------
    ds = RowGroupImageDataset(IMAGE_PARQUET, arch["image_resolution"], rows=eval_rows)
    dl = DataLoader(ds, batch_size=512, num_workers=16,
                    multiprocessing_context="forkserver",
                    collate_fn=collate, pin_memory=True)
    n_ds_full = 1_000_000
    pos_of = np.full(n_ds_full, -1, dtype=np.int64)
    pos_of[eval_rows] = np.arange(len(eval_rows))

    log("encoding eval images ...")
    z_i = encode_images_stream(model, dl, pos_of, len(eval_rows), device, arch["embed_dim"])
    del dl, pos_of

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids, tmask = pre_tokenize([summaries[i] for i in eval_rows], tok, arch["context_length"])
    z_t = encode_text_pass(model, ids, tmask, device, 2048, arch["embed_dim"])
    log(f"eval embeddings: {z_i.shape} / {z_t.shape}")

    # ---- stored d vector (applied unchanged) -----------------------------------
    d = np.load(D_VECTOR)
    log(f"loaded stored d vector: norm={np.linalg.norm(d):.6f}")
    d_gpu = torch.from_numpy(d).to(device)

    Ei, Et = torch.from_numpy(z_i).float().to(device), torch.from_numpy(z_t).float().to(device)
    Ei_r, Et_r = gap_remove(Ei, d_gpu), gap_remove(Et, d_gpu)

    # ---- distributions -----------------------------------------------------------
    pos_before = (Ei * Et).sum(-1).cpu().numpy()
    neg_before = sample_negatives(Ei, Et, N_NEG, NEG_CHUNK, device)
    pos_after = (Ei_r * Et_r).sum(-1).cpu().numpy()
    neg_after = sample_negatives(Ei_r, Et_r, N_NEG, NEG_CHUNK, device)

    for name, a in (("pos_before", pos_before), ("neg_before", neg_before),
                    ("pos_after", pos_after), ("neg_after", neg_after)):
        a = np.asarray(a)
        log(f"{name}: mean={a.mean():+.4f} std={a.std():.4f} "
            f"p50={np.median(a):+.4f} p90={np.percentile(a, 90):+.4f}")

    np.savez_compressed(OUT_DIR / "sim_distributions.npz",
                        pos_before=pos_before, neg_before=neg_before,
                        pos_after=pos_after, neg_after=neg_after)
    log(f"wrote {OUT_DIR / 'sim_distributions.npz'}")

    # ---- plot --------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("Before gap removal", pos_before, neg_before),
        ("After gap removal", pos_after, neg_after),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    lo, hi = -0.15, 1.0
    for ax, (title, pos, neg) in zip(axes, panels):
        pos = np.asarray(pos); neg = np.asarray(neg).ravel()
        ax.hist(neg, bins=np.arange(lo, hi + 0.005, 0.005), density=True,
                color="#4C72B0", alpha=0.80,
                label=f"negatives (i≠j, n={len(neg):,}, μ={neg.mean():+.3f})")
        ax.hist(pos, bins=np.arange(lo, hi + 0.005, 0.005), density=True,
                color="#DD8452", alpha=0.90,
                label=f"positives (matched, n={len(pos):,}, μ={pos.mean():+.3f})")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("cosine similarity  (image · text)")
        ax.set_ylabel("density")
        ax.set_xlim(lo, hi)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9, loc="upper left")
    fig.suptitle("Image-text cosine similarity — eval split (198,856 pairs, ckpt 3zwym4kt, "
                 "gap direction applied unchanged)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    png = OUT_DIR / "gap_sim_distributions.png"
    fig.savefig(png, dpi=150)
    log(f"wrote {png}")


if __name__ == "__main__":
    main()
