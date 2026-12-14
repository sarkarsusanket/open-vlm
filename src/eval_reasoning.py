"""Reasoning-caption fine-tune evaluation — measures whether the model is "a bit smarter".

Runs a battery of out-of-training tests against a checkpoint and writes a JSON summary:

  T0  non-regression      image<->caption retrieval on EXTERNAL benchmarks
                          (RSICD / UCM / RSITMD test splits — different images + phrasing)
  T1  the reasoning skill c_j<->t_j retrieval on the reasoning val split (unseen images)
                          and on the train split (seen images) -> memorisation gap
  T2  generalisation      c_j->t_j on targets that NEVER appeared in training (novel targets)
  T3  discriminative      (a) reasoning advantage: does the reasoning caption predict its
                                          target better than the global caption does?
                          (b) mismatch rejection: does a caption point to ITS OWN target over
                              a different image's target (content-specific, not "any sentence")?
                          (c) word-drop robustness: does the prediction survive removing a word?

Ranking is cosine over L2-normalised embeddings (logit scale/bias are irrelevant to rank).

Usage:
  python eval_reasoning.py --ckpt PATH --label before --num-val 2000 --out before.json
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from model import load_clip_checkpoint_state_dict, build_model_from_state_dict  # noqa: E402
from reasoning_data import ReasoningIndex, MEAN, STD  # noqa: E402
from utils.crops import center_square_box  # noqa: E402

REASONING_DIR = "/data/susanket/vlm/reasoning_captions"
EVAL_DIR = "/data/susanket/vlm/eval/image-cap"
SPLIT_SEED, VAL_FRACTION = 0, 0.1  # must match config-reasoning.yaml


# ----------------------------------------------------------------------------- helpers
def split_indices(index: ReasoningIndex):
    """Reproduce the exact train/val split used in training."""
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(index))
    n_val = int(len(perm) * VAL_FRACTION)
    val_idx, train_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    return val_idx, train_idx


def pick(idx: np.ndarray, n: int) -> np.ndarray:
    """n evenly-spaced global row ids (deterministic, covers the whole split)."""
    if len(idx) <= n:
        return idx
    return np.sort(idx[:: len(idx) // n][:n])


def preprocess(img: Image.Image, res: int = 224) -> torch.Tensor:
    iw, ih = img.size
    l, t, cw, ch = center_square_box(iw, ih)
    img = img.crop((l, t, l + cw, t + ch)).resize((res, res), Image.Resampling.BICUBIC)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


def encode_images(model, images: List[torch.Tensor], device, bs: int = 128) -> torch.Tensor:
    out = []
    for i in range(0, len(images), bs):
        x = torch.stack(images[i:i + bs]).to(device)
        with torch.no_grad():
            out.append(F.normalize(model.encode_image(x), dim=-1).float().cpu())
    return torch.cat(out, 0)


def encode_texts(model, tokenizer, texts: List[str], device, bs: int = 256) -> torch.Tensor:
    out = []
    for i in range(0, len(texts), bs):
        enc = tokenizer(texts[i:i + bs], padding=True, truncation=True, max_length=77,
                        return_tensors="pt").to(device)
        with torch.no_grad():
            out.append(F.normalize(model.encode_text(enc), dim=-1).float().cpu())
    return torch.cat(out, 0)


def retrieval_recall(query: torch.Tensor, pool: torch.Tensor,
                     pos_idx: List[List[int]], ks=(1, 5, 10)) -> Dict[str, float]:
    """For each query, fraction of its positives that land in the top-k of the pool."""
    sim = query @ pool.t()  # (M, N)
    N = sim.shape[1]
    out = {}
    for k in ks:
        k = min(k, N)
        topk = sim.topk(k, dim=1).indices  # (M, k)
        topk_set = [set(r.tolist()) for r in topk]
        hits = 0
        tot = 0
        for i, pos in enumerate(pos_idx):
            if not pos:
                continue
            hits += len(set(pos) & topk_set[i])
            tot += len(pos)
        out[f"R@{k}"] = round(hits / max(tot, 1), 4)
    return out


def mean_rank(query: torch.Tensor, pool: torch.Tensor, pos_idx: List[int]) -> float:
    """1-based mean rank of the (single) positive for each query. Lower = better."""
    sim = query @ pool.t()
    pos_sim = sim[torch.arange(len(query)), torch.tensor(pos_idx)]
    rank = (sim > pos_sim[:, None]).sum(1).float() + 1.0
    return float(rank.mean())


# ----------------------------------------------------------------------------- datasets
def load_reasoning_split(index: ReasoningIndex, idx: np.ndarray, n: int, device,
                         model, tokenizer):
    """Encode n evenly-spaced rows of a split -> dicts of embeddings + raw text + image."""
    rows = pick(idx, n)
    images, globals_, caps, tgts, cap_img, cap_tgt = [], [], [], [], [], []
    for gi in rows:
        rec = index.row(int(gi))
        g = (rec.get("global_caption") or "").strip()
        cs = [c.strip() for c in (rec.get("reasoning_captions") or []) if c and c.strip()]
        ts = [t.strip() for t in (rec.get("targets") or []) if t and t.strip()]
        if not g or not cs or len(cs) != len(ts):
            continue
        try:
            im = Image.open(io.BytesIO(rec["image"])).convert("RGB")
        except Exception:
            continue
        images.append(preprocess(im))
        gi_ = len(globals_)
        globals_.append(g)
        for c, t in zip(cs, ts):
            caps.append(c)
            tgts.append(t)
            cap_img.append(gi_)
            cap_tgt.append(gi_)
    if not images:
        return None
    img_emb = encode_images(model, images, device)
    g_emb = encode_texts(model, tokenizer, globals_, device)
    c_emb = encode_texts(model, tokenizer, caps, device)
    t_emb = encode_texts(model, tokenizer, tgts, device)
    return dict(img=img_emb, g=g_emb, c=c_emb, t=t_emb, caps=caps, tgts=tgts,
                globals_=globals_, cap_img=cap_img, cap_tgt=cap_tgt, n_img=len(images))


def load_external(parquet_path: str, split_col_values, device, model, tokenizer, cap: int = 0):
    """External image-caption benchmark -> per-image positive caption groups for retrieval."""
    pf = pq.ParquetFile(parquet_path)
    names = [f.name for f in pf.schema]
    img_col = "image" if "image" in names else "img"
    cap_col = "caption" if "caption" in names else None
    split_col = "split" if "split" in names else None
    rows_img, rows_cap = [], []
    seen = set()
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=[img_col, cap_col, split_col])
        imgs = t[img_col].to_pylist()
        caps = t[cap_col].to_pylist()
        splits = t[split_col].to_pylist() if split_col else [None] * len(imgs)
        for im, cp, sp in zip(imgs, caps, splits):
            if split_col and sp not in split_col_values:
                continue
            try:
                pil = Image.open(io.BytesIO(im)).convert("RGB")
            except Exception:
                continue
            if not cp or not str(cp).strip():
                continue
            rows_img.append(preprocess(pil))
            rows_cap.append(str(cp).strip())
            if cap and len(rows_img) >= cap:
                break
        if cap and len(rows_img) >= cap:
            break
    if not rows_img:
        return None
    img_emb = encode_images(model, rows_img, device)
    cap_emb = encode_texts(model, tokenizer, rows_cap, device)
    # 1:1 by row: each (image, caption) row is its own pair (RSICD repeats an image across
    # several caption rows -> several query rows, which is the standard 1:1 retrieval setup)
    pos = [[j] for j in range(len(rows_img))]
    return dict(img=img_emb, cap=cap_emb, pos=pos, n=len(rows_img))


def seen_target_set(index: ReasoningIndex, train_idx: np.ndarray, max_rows: int = 200_000) -> set:
    """All target strings in the train split (sampled to max_rows for speed)."""
    rows = train_idx[:: max(1, len(train_idx) // max_rows)][:max_rows]
    out = set()
    for gi in rows:
        rec = index.row(int(gi))
        for t in (rec.get("targets") or []):
            if t and t.strip():
                out.add(t.strip())
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", default="model")
    ap.add_argument("--num-val", type=int, default=2000, help="reasoning rows per split to encode")
    ap.add_argument("--num-ext", type=int, default=0, help="cap per external set (0=all)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    sd = load_clip_checkpoint_state_dict(a.ckpt)
    model = build_model_from_state_dict(sd, logit_scale_init=math.log(10.0), logit_bias_init=-10.0)
    model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    index = ReasoningIndex(REASONING_DIR, row_group_cache=4, verbose=False)
    val_idx, train_idx = split_indices(index)
    res: Dict = {
        "label": a.label, "ckpt": a.ckpt,
        "logit_scale": round(float(model.logit_scale.exp()), 2),
        "logit_bias": round(float(model.logit_bias), 3),
        "n_val_rows": int(len(val_idx)), "n_train_rows": int(len(train_idx)),
    }

    # ---- T1: reasoning skill on val (unseen) + train (seen) -> memorisation gap
    val = load_reasoning_split(index, val_idx, a.num_val, device, model, tokenizer)
    tr = load_reasoning_split(index, train_idx, a.num_val, device, model, tokenizer)
    if val:
        pool_t = val["t"]
        # c -> t : caps and tgts are aligned 1:1 in load_reasoning_split
        c2t_pos = [[j] for j in range(len(val["tgts"]))]
        res["T1_val_c2t"] = retrieval_recall(val["c"], pool_t, c2t_pos)
        res["T1_val_t2c"] = retrieval_recall(val["t"], val["c"], [[j] for j in range(len(val["t"]))])
        res["T1_val_c2t_rank"] = round(mean_rank(val["c"], pool_t, list(range(len(val["t"])))), 2)
    if tr:
        res["T1_train_c2t"] = retrieval_recall(tr["c"], tr["t"], [[j] for j in range(len(tr["t"]))])
        res["T1_train_t2c"] = retrieval_recall(tr["t"], tr["c"], [[j] for j in range(len(tr["t"]))])
        res["T1_train_c2t_rank"] = round(mean_rank(tr["c"], tr["t"], list(range(len(tr["t"])))), 2)

    # ---- T2: generalisation to targets never seen in training
    if val:
        seen = seen_target_set(index, train_idx)
        novel = [j for j, t in enumerate(val["tgts"]) if t not in seen]
        if len(novel) >= 20:
            q = val["c"][novel]
            pos = [[j] for j in novel]
            res["T2_novel_target_c2t"] = retrieval_recall(q, val["t"], pos)
            res["T2_novel_n"] = len(novel)

    # ---- T3: discriminative probes (on val)
    if val and val["n_img"] >= 2:
        # (a) reasoning advantage: rank of t_i under its reasoning cap vs its global cap
        #     build a shared target pool; query with cap vs with global
        pool = val["t"]
        # per image: its caps (reasoning) and its global caption
        imgs = val["cap_img"]
        # group cap indices by image
        from collections import defaultdict
        caps_by_img = defaultdict(list)
        for j, im in enumerate(imgs):
            caps_by_img[im].append(j)
        rank_reason, rank_global = [], []
        for im in range(val["n_img"]):
            js = caps_by_img.get(im, [])
            if not js:
                continue
            # target of this image = the targets aligned to its caps
            t_idx = js[0]  # first cap's target as the image's representative target
            q_reason = val["c"][js]           # (n_caps, D)
            # pool rank of the image's own target(s) under its own caps
            r = mean_rank(q_reason, pool, [t_idx] * len(js))
            rank_reason.append(r)
            g = val["g"][im]
            rg = mean_rank(g.unsqueeze(0), pool, [t_idx])
            rank_global.append(rg)
        res["T3_reasoning_adv"] = {
            "mean_rank_reasoning": round(float(np.mean(rank_reason)), 2),
            "mean_rank_global": round(float(np.mean(rank_global)), 2),
            "advantage(global-reasoning)": round(float(np.mean(rank_global) - np.mean(rank_reason)), 2),
            "note": "positive => the reasoning caption ranks the target HIGHER than the global caption",
        }
        # (b) mismatch rejection: cap of image A should rank ITS target above image B's target
        ims = list(range(val["n_img"]))
        rng = np.random.RandomState(0)
        rej = 0
        tested = 0
        for A in ims:
            jsA = caps_by_img.get(A, [])
            if not jsA:
                continue
            tA = jsA[0]
            B = int(rng.randint(val["n_img"]))
            if B == A:
                continue
            jsB = caps_by_img.get(B, [])
            if not jsB:
                continue
            tB = jsB[0]
            # query = cap of A; does it rank tA above tB (its own target over B's)?
            q = val["c"][jsA]
            sim = q @ pool.t()  # (n_capsA, N_pool)
            rA = int((sim > sim[:, tA][:, None]).sum(1).min().item()) + 1  # best rank of tA
            rB = int((sim > sim[:, tB][:, None]).sum(1).min().item()) + 1  # best rank of tB
            rej += 1 if rA < rB else 0
            tested += 1
        res["T3_mismatch_rejection"] = {
            "rate": round(rej / max(tested, 1), 4),
            "n": tested,
            "note": "fraction where cap(A) ranks target(A) above target(B) — content-specificity",
        }
        # (c) word-drop robustness: remove one random content word from a cap, rank stability
        def drop_word(s):
            ws = s.split()
            if len(ws) <= 2:
                return s
            j = int(rng.randint(len(ws)))
            return " ".join(ws[:j] + ws[j + 1:])
        sample = [j for j in range(len(val["caps"]))][:200]
        r_orig, r_drop = [], []
        for j in sample:
            q0 = val["c"][j:j + 1]
            r_orig.append(mean_rank(q0, pool, [j]))
            qd = encode_texts(model, tokenizer, [drop_word(val["caps"][j])], device)
            r_drop.append(mean_rank(qd, pool, [j]))
        res["T3_worddrop"] = {
            "rank_orig_mean": round(float(np.mean(r_orig)), 2),
            "rank_drop_mean": round(float(np.mean(r_drop)), 2),
            "degradation": round(float(np.mean(r_drop) - np.mean(r_orig)), 2),
            "n": len(sample),
            "note": "positive degradation => prediction is fragile to a single dropped word",
        }

    # ---- T0: non-regression on external benchmarks
    ext = {}
    for name, splits in [("RSICD", {"test"}), ("UCM", {"test", "val"}), ("RSITMD", {"test"})]:
        p = f"{EVAL_DIR}/{name}.parquet"
        if not Path(p).exists():
            continue
        d = load_external(p, splits, device, model, tokenizer, cap=a.num_ext)
        if d and d["n"] >= 20:
            i2t = retrieval_recall(d["img"], d["cap"], d["pos"])
            t2i = retrieval_recall(d["cap"], d["img"], [[j] for j in range(len(d["cap"]))])
            ext[name] = {"n": d["n"], **{f"I2T_{k}": v for k, v in i2t.items()},
                         **{f"T2I_{k}": v for k, v in t2i.items()}}
    res["T0_external"] = ext

    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
