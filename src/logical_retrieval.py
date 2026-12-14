"""Open logical-question retrieval — no target, just a question + a big image pool.

For each *logical* question (e.g. "where might a new building be built?") we do
text->image retrieval over a pool of ~500 UNSEEN images, for BOTH checkpoints, and
render the top-k (k=5) the before-ckpt and the after-ckpt each retrieve.

The point is to SEE the difference:
  before  (weak/collapsed)  -> tends to retrieve images that merely CONTAIN the keyword
                               object (e.g. lots of buildings), i.e. shallow matching.
  after   (fine-tuned)      -> should retrieve images that are LOGICALLY suitable for the
                               event (e.g. vacant / developable / cleared land), i.e. sound
                               inference about WHERE it would happen.

There is NO ground-truth answer here. The output is a set of PNGs (top-5 before vs top-5
after per question) plus a text dump of the retrieved captions/scores, so the cases can be
judged by eye.

Usage:
  CUDA_VISIBLE_DEVICES=1 python logical_retrieval.py --n 500 --k 5
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from model import load_clip_checkpoint_state_dict, build_model_from_state_dict  # noqa: E402
from reasoning_data import ReasoningIndex, MEAN, STD  # noqa: E402
from utils.crops import center_square_box  # noqa: E402

REASONING_DIR = "/data/susanket/vlm/reasoning_captions"
BEFORE_CKPT = "/data/susanket/vlm/checkpoints/open-vlm/OpenCLIP-finetune-12epoch/checkpoints/epoch=12-step=13572.ckpt"
AFTER_CKPT = "/data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt"
OUT_DIR = Path("/data/susanket/vlm/reasoning-finetune/logical")
SPLIT_SEED, VAL_FRACTION = 0, 0.1

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# "slightly logical" questions: the sensible answer is a SUITABLE PLACE, not the object itself.
# Batch 1 (Q1-Q5) already judged. Batch 2 (Q6-Q15) maps the logic boundary:
#   Q6-Q10  = more SUITABILITY ("where would X be built/fit")  -> expected strength
#   Q11-Q15 = more CAUSAL/HAZARD (dry, unstable, eroded)       -> expected weakness
QUESTIONS = [
    # --- batch 1 ---
    "where might a new building be built?",
    "where might a new road be built?",
    "where is a flood most likely to occur?",
    "where is a forest fire most likely to start?",
    "where might crops be planted next season?",
    # --- batch 2: suitability (expected strength) ---
    "where might a new school be built?",
    "where might a sports stadium be built?",
    "where might a parking lot be built?",
    "where might a new house be built?",
    "where might a farm be expanded?",
    # --- batch 2: causal / hazard (expected weakness) ---
    "where is a landslide most likely to occur?",
    "where is drought most likely to be severe?",
    "where would the pond dry up first?",
    "where is soil erosion most likely to occur?",
    "where is the ground most likely to be unstable?",
]


def split_val(index):
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(index))
    return np.sort(perm[: int(len(perm) * VAL_FRACTION)])


def preprocess(img, res=224):
    iw, ih = img.size
    l, t, cw, ch = center_square_box(iw, ih)
    img = img.crop((l, t, l + cw, t + ch)).resize((res, res), Image.Resampling.BICUBIC)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1)), img


def enc_img(model, imgs, device, bs=128):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack(imgs[i:i + bs]).to(device)
        with torch.no_grad():
            out.append(F.normalize(model.encode_image(x), dim=-1).float().cpu())
    return torch.cat(out, 0)


def enc_q(model, tok, q, device):
    e = tok(q, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
    with torch.no_grad():
        return F.normalize(model.encode_text(e), dim=-1).float().cpu()[0]


def wrap(draw, text, font, max_w, max_lines=3):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(0, len(lines[-1]) - 1)] + "…"
    return lines


def draw_row(img, d, y, label, label_color, tiles, captions, scores, font, fontb, thumb=210, pad=26):
    d.text((pad, y), label, font=fontb, fill=label_color)
    y += 30
    x = pad
    for i, (tile, cap, sc) in enumerate(zip(tiles, captions, scores)):
        is_top1 = (i == 0)
        d.rectangle([x, y, x + thumb, y + thumb],
                    outline=(200, 60, 0) if is_top1 else (150, 150, 150),
                    width=4 if is_top1 else 2)
        img.paste(tile.resize((thumb, thumb), Image.Resampling.BICUBIC), (x + 2, y + 2))
        # rank badge
        badge = str(i + 1)
        d.rectangle([x, y, x + 30, y + 28], fill=(20, 40, 80) if is_top1 else (90, 90, 90))
        d.text((x + 8, y + 5), badge, font=fontb, fill="white")
        # caption
        cy = y + thumb + 6
        for ln in wrap(d, cap, font, thumb, max_lines=3):
            d.text((x, cy), ln, font=font, fill=(40, 40, 40)); cy += 16
        d.text((x, cy), f"cos={sc:+.3f}", font=font, fill=(110, 110, 110))
        x += thumb + 18
    return y + thumb + 6 + 3 * 16 + 18


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="image pool size (unseen)")
    ap.add_argument("--k", type=int, default=5, help="top-k to retrieve/plot")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    index = ReasoningIndex(REASONING_DIR, row_group_cache=8, verbose=False)
    val = split_val(index)
    rows = val[:: max(1, len(val) // a.n)][:a.n]

    imgs, tiles, captions = [], [], []
    for gi in rows:
        rec = index.row(int(gi))
        g = (rec.get("global_caption") or "").strip()
        if not g:
            continue
        try:
            im = Image.open(io.BytesIO(rec["image"])).convert("RGB")
        except Exception:
            continue
        t, tile = preprocess(im)
        imgs.append(t); tiles.append(tile); captions.append(g)
    N = len(imgs)
    print(f"pool: {N} unseen images", file=sys.stderr)

    mB = build_model_from_state_dict(load_clip_checkpoint_state_dict(BEFORE_CKPT),
                                     logit_scale_init=math.log(10.0), logit_bias_init=-10.0).to(device).eval()
    mA = build_model_from_state_dict(load_clip_checkpoint_state_dict(AFTER_CKPT),
                                     logit_scale_init=math.log(10.0), logit_bias_init=-10.0).to(device).eval()
    pool = enc_img(mA, imgs, device)   # image tower identical -> encode once

    font = ImageFont.truetype(FONT, 14)
    fontb = ImageFont.truetype(FONT_B, 17)

    results = []
    for qi, q in enumerate(QUESTIONS, 1):
        qB = enc_q(mB, tok, q, device)
        qA = enc_q(mA, tok, q, device)
        simB = (qB @ pool.t()).tolist()
        simA = (qA @ pool.t()).tolist()
        topB = np.argsort(simB)[::-1][:a.k]
        topA = np.argsort(simA)[::-1][:a.k]

        # ---- plot
        thumb, pad = 210, 26
        W = pad * 2 + 5 * thumb + 4 * 18
        H = 70 + 2 * (30 + thumb + 6 + 3 * 16 + 26) + 40
        canvas = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, W, 46], fill=(20, 40, 80))
        d.text((16, 12), f'LOGICAL Q{qi}   "{q}"   (text->image over {N} unseen images; NO target)',
               font=fontb, fill="white")
        y = 58
        y = draw_row(canvas, d, y, "BEFORE (collapsed base) — top-k:", (150, 0, 0),
                     [tiles[i] for i in topB], [captions[i] for i in topB],
                     [simB[i] for i in topB], font, fontb, thumb, pad)
        y += 18
        y = draw_row(canvas, d, y, "AFTER (fine-tuned) — top-k:", (0, 110, 0),
                     [tiles[i] for i in topA], [captions[i] for i in topA],
                     [simA[i] for i in topA], font, fontb, thumb, pad)
        p = OUT_DIR / f"logical_q{qi}.png"
        canvas.save(p)

        results.append({
            "q": q, "file": p.name,
            "before_top": [{"rank": r + 1, "cap": captions[i], "cos": round(simB[i], 4)} for r, i in enumerate(topB)],
            "after_top":  [{"rank": r + 1, "cap": captions[i], "cos": round(simA[i], 4)} for r, i in enumerate(topA)],
        })
        print(f"Q{qi} {q}\n  before top1: {captions[topB[0]]} ({simB[topB[0]]:+.3f})\n"
              f"  after  top1: {captions[topA[0]]} ({simA[topA[0]]:+.3f})\n  -> {p.name}", file=sys.stderr)

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {len(results)} question figures + results.json to {OUT_DIR}", file=sys.stderr)


if __name__ == "__main__":
    main()
