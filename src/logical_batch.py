"""Batch logical-question retrieval — render a big set of before/after top-k figures.

Reads a list of logical questions (one per line; '#' and blank lines ignored) from
``logical_questions.txt`` (or --questions), and for EACH question does text->image retrieval
over a pool of UNSEEN images for BOTH checkpoints, then renders one figure
(BEFORE top-k vs AFTER top-k, with captions + cosines) into the output dir.

The image pool is encoded ONCE (the image tower is identical across the two checkpoints), so
rendering 50+ questions is fast after the initial load.

Outputs (default dir /data/susanket/vlm/reasoning-finetune/logical_batch/):
    logical_q01.png ... logical_qNN.png   one figure per question (zero-padded)
    results.json                          every question's before/after top-k captions + cosines
    index.txt                             question + before/after top-1 for quick scanning

Usage:
  CUDA_VISIBLE_DEVICES=1 python3 logical_batch.py                 # all 50, pool=500, k=5
  CUDA_VISIBLE_DEVICES=1 python3 logical_batch.py --n 800 --k 5   # bigger pool
  CUDA_VISIBLE_DEVICES=1 python3 logical_batch.py --start 20 --limit 10   # subset
  CUDA_VISIBLE_DEVICES=1 python3 logical_batch.py --questions my_questions.txt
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
DEFAULT_QUESTIONS = SRC / "logical_questions.txt"
DEFAULT_OUT = Path("/data/susanket/vlm/reasoning-finetune/logical_batch")
SPLIT_SEED, VAL_FRACTION = 0, 0.1

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def load_questions(path: Path) -> list[str]:
    qs = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        qs.append(s)
    return qs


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
        d.rectangle([x, y, x + 30, y + 28], fill=(20, 40, 80) if is_top1 else (90, 90, 90))
        d.text((x + 8, y + 5), str(i + 1), font=fontb, fill="white")
        cy = y + thumb + 6
        for ln in wrap(d, cap, font, thumb, max_lines=3):
            d.text((x, cy), ln, font=font, fill=(40, 40, 40)); cy += 16
        d.text((x, cy), f"cos={sc:+.3f}", font=font, fill=(110, 110, 110))
        x += thumb + 18
    return y + thumb + 6 + 3 * 16 + 18


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    ap.add_argument("--n", type=int, default=500, help="image pool size (unseen)")
    ap.add_argument("--k", type=int, default=5, help="top-k to retrieve/plot")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--start", type=int, default=0, help="0-based index of first question")
    ap.add_argument("--limit", type=int, default=0, help="how many to render (0=all)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    questions = load_questions(Path(a.questions))
    if a.limit > 0:
        questions = questions[a.start:a.start + a.limit]
    else:
        questions = questions[a.start:]
    nq = len(questions)
    width = 2 if nq >= 10 else 1
    print(f"{nq} questions, pool={a.n}, k={a.k}, out={out_dir}", file=sys.stderr)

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
    thumb, pad = 210, 26

    results, index_lines = [], []
    for qi, q in enumerate(questions, 1):
        qB = enc_q(mB, tok, q, device)
        qA = enc_q(mA, tok, q, device)
        simB = (qB @ pool.t()).tolist()
        simA = (qA @ pool.t()).tolist()
        topB = np.argsort(simB)[::-1][:a.k]
        topA = np.argsort(simA)[::-1][:a.k]

        W = pad * 2 + a.k * thumb + (a.k - 1) * 18
        H = 70 + 2 * (30 + thumb + 6 + 3 * 16 + 26) + 40
        canvas = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, W, 46], fill=(20, 40, 80))
        d.text((16, 12), f'LOGICAL Q{qi:0{width}d}   "{q}"   (text->image over {N} unseen images; NO target)',
               font=fontb, fill="white")
        y = 58
        y = draw_row(canvas, d, y, "BEFORE (collapsed base) — top-k:", (150, 0, 0),
                     [tiles[i] for i in topB], [captions[i] for i in topB],
                     [simB[i] for i in topB], font, fontb, thumb, pad)
        y += 18
        draw_row(canvas, d, y, "AFTER (fine-tuned) — top-k:", (0, 110, 0),
                 [tiles[i] for i in topA], [captions[i] for i in topA],
                 [simA[i] for i in topA], font, fontb, thumb, pad)

        tag = f"logical_q{qi:0{width}d}.png"
        canvas.save(out_dir / tag)

        results.append({
            "q": q, "file": tag,
            "before_top": [{"rank": r + 1, "cap": captions[i], "cos": round(simB[i], 4)} for r, i in enumerate(topB)],
            "after_top":  [{"rank": r + 1, "cap": captions[i], "cos": round(simA[i], 4)} for r, i in enumerate(topA)],
        })
        index_lines.append(f"q{qi:0{width}d}\t{q}\tbefore#1={captions[topB[0]]}\tafter#1={captions[topA[0]]}")
        print(f"[{qi}/{nq}] {q}\n        before#1: {captions[topB[0]]}\n        after #1: {captions[topA[0]]}\n        -> {tag}", file=sys.stderr)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    (out_dir / "index.txt").write_text("\n".join(index_lines) + "\n")
    print(f"\nwrote {len(results)} figures + results.json + index.txt to {out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
