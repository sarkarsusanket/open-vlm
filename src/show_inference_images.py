"""Render the before-WRONG -> after-RIGHT inference flips as PNG cards.

Same setup as show_inference.py (500 unseen images, twisted 4-option MCQs,
I->A = cosine(image, option) is the 'infer from the image' signal), but instead of
printing to the terminal it draws one PNG per flip case plus a montage, so the
result can be *seen*: the image tile, the twisted question, the 4 options (correct
one marked), and what the before-ckpt vs after-ckpt each picked.

Outputs (default dir):
    <out>/case_01.png ... case_NN.png     one card per flip case
    <out>/montage.png                     grid of the top cases
    <out>/index.txt                       what each file shows

Usage:
  CUDA_VISIBLE_DEVICES=1 python show_inference_images.py --n 500 --show 8
"""
from __future__ import annotations

import argparse
import io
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
OUT_DIR = Path("/data/susanket/vlm/reasoning-finetune/showcase")
SPLIT_SEED, VAL_FRACTION = 0, 0.1

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def split_val(index):
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(index))
    return np.sort(perm[: int(len(perm) * VAL_FRACTION)])


def preprocess(img, res=224):
    iw, ih = img.size
    l, t, cw, ch = center_square_box(iw, ih)
    img = img.crop((l, t, l + cw, t + ch)).resize((res, res), Image.Resampling.BICUBIC)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1)), img  # tensor + PIL tile


def enc_img(model, imgs, device, bs=128):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack(imgs[i:i + bs]).to(device)
        with torch.no_grad():
            out.append(F.normalize(model.encode_image(x), dim=-1).float().cpu())
    return torch.cat(out, 0)


def enc_txt(model, tok, texts, device, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i + bs], padding=True, truncation=True, max_length=77,
               return_tensors="pt").to(device)
        with torch.no_grad():
            out.append(F.normalize(model.encode_text(e), dim=-1).float().cpu())
    return torch.cat(out, 0)


# --------------------------------------------------------------------------- drawing
def wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


BANNER = {
    "improved":   "before-ckpt WRONG  ->  after-ckpt RIGHT   (inference over the image improved)",
    "regressed":  "before-ckpt RIGHT  ->  after-ckpt WRONG   (regression — the before-ckpt had it)",
    "both_wrong": "both WRONG   (hard case neither checkpoint solves)",
    "both_right": "both RIGHT   (both get it — not a differentiator)",
}
VERDICT = {
    "improved":   lambda b, a: f"=> BEFORE picks [{b}]  (WRONG)     AFTER picks [{a}]  (RIGHT)",
    "regressed":  lambda b, a: f"=> BEFORE picks [{b}]  (RIGHT)     AFTER picks [{a}]  (WRONG)",
    "both_wrong": lambda b, a: f"=> BEFORE picks [{b}]  (WRONG)     AFTER picks [{a}]  (WRONG)",
    "both_right": lambda b, a: f"=> BEFORE picks [{b}]  (RIGHT)     AFTER picks [{a}]  (RIGHT)",
}
V_COLOR = {"improved": (0, 100, 0), "regressed": (150, 0, 0),
           "both_wrong": (120, 90, 0), "both_right": (40, 40, 40)}


def card(case, idx, font, fontb, quadrant="improved"):
    """Draw one case to a PIL image and return it."""
    W, H = 1040, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    # header banner
    d.rectangle([0, 0, W, 44], fill=(20, 40, 80))
    d.text((16, 12), f"CASE {idx:02d}   {BANNER[quadrant]}", font=fontb, fill="white")

    # image tile (left)
    tile = case["tile"].resize((320, 320), Image.Resampling.BICUBIC)
    img.paste(tile, (20, 70))
    d.rectangle([20, 70, 340, 390], outline=(120, 120, 120), width=2)
    d.text((20, 396), "image (unseen, val split)", font=font, fill=(90, 90, 90))

    x0 = 370
    y = 66
    d.text((x0, y), "IMAGE:", font=fontb, fill=(20, 40, 80)); y += 24
    for ln in wrap(d, case["global"], font, W - x0 - 20):
        d.text((x0 + 8, y), ln, font=font, fill=(40, 40, 40)); y += 20
    y += 6
    d.text((x0, y), "QUESTION (twisted):", font=fontb, fill=(20, 40, 80)); y += 24
    for ln in wrap(d, case["question"], font, W - x0 - 20):
        d.text((x0 + 8, y), ln, font=fontb, fill=(20, 30, 60)); y += 21
    y += 8

    # options
    d.text((x0, y), "OPTIONS  (I->A = cosine(image, option) = infer from the image)",
           font=fontb, fill=(20, 40, 80)); y += 26
    for o in case["options"]:
        letter = "ABCD"[o["disp"]]
        is_correct = o["is_correct"]
        col = (30, 120, 30) if is_correct else (30, 30, 30)
        d.text((x0, y), f"{letter}) {o['text']:<30}", font=fontb if is_correct else font, fill=col)
        if is_correct:
            d.text((x0 + 250, y), "<-- CORRECT", font=fontb, fill=(0, 130, 0))
        d.text((x0 + 380, y), f"I->A before={o['sB']:+.3f}  after={o['sA']:+.3f}",
               font=font, fill=(70, 70, 70))
        y += 22

    y += 8
    # verdict line
    b_pick = case["b_pick"]; a_pick = case["a_pick"]
    d.text((x0, y), VERDICT[quadrant](b_pick, a_pick), font=fontb, fill=V_COLOR[quadrant]); y += 26
    d.text((x0, y), "Image embeddings identical across ckpts (frozen tower) -> this is real text-side learning.",
           font=font, fill=(110, 110, 110))
    return img


def montage(cards, cols=2, pad=14, cw=None, ch=None):
    cw = cw or cards[0].width
    ch = ch or cards[0].height
    rows = (len(cards) + cols - 1) // cols
    M = Image.new("RGB", (cols * cw + (cols + 1) * pad, rows * ch + (rows + 1) * pad), (235, 238, 245))
    for i, c in enumerate(cards):
        r, cc = divmod(i, cols)
        M.paste(c, (pad + cc * (cw + pad), pad + r * (ch + pad)))
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--show", type=int, default=8, help="how many cases to render")
    ap.add_argument("--options", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--quadrant", default="improved",
                    choices=["improved", "regressed", "both_wrong", "both_right"],
                    help="which before/after quadrant to render (improved = the cherry-picked showcase)")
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

    imgs, tiles, globals_, caps, tgts, cap_img = [], [], [], [], [], []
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
        t, tile = preprocess(im)
        imgs.append(t); tiles.append(tile)
        gi_ = len(globals_); globals_.append(g)
        for c, tt in zip(cs, ts):
            caps.append(c); tgts.append(tt); cap_img.append(gi_)
    n_img, U = len(imgs), len(caps)
    print(f"loaded {n_img} unseen images, {U} pairs", file=sys.stderr)

    mB = build_model_from_state_dict(load_clip_checkpoint_state_dict(BEFORE_CKPT),
                                     logit_scale_init=math.log(10.0), logit_bias_init=-10.0).to(device).eval()
    mA = build_model_from_state_dict(load_clip_checkpoint_state_dict(AFTER_CKPT),
                                     logit_scale_init=math.log(10.0), logit_bias_init=-10.0).to(device).eval()
    img = enc_img(mA, imgs, device)
    capB, tgtB = enc_txt(mB, tok, caps, device), enc_txt(mB, tok, tgts, device)
    capA, tgtA = enc_txt(mA, tok, caps, device), enc_txt(mA, tok, tgts, device)

    tgt_img = np.array(cap_img)
    rng = np.random.RandomState(1234)

    def pick_distractors(pos, k):
        others = [i for i in range(U) if tgt_img[i] != tgt_img[pos]]
        others = [i for i in others if tgts[i] != tgts[pos]]
        if len(others) < k:
            others = [i for i in range(U) if i != pos]
        return list(rng.choice(np.asarray(others), size=k, replace=False))

    font = ImageFont.truetype(FONT, 16)
    fontb = ImageFont.truetype(FONT_B, 17)

    cases = []
    for j in range(U):
        opts = [j] + pick_distractors(j, a.options - 1)
        order = list(rng.permutation(len(opts)))
        opts = [opts[o] for o in order]
        correct_disp = opts.index(j)
        sB = img[tgt_img[j]] @ tgtB[opts].t()
        sA = img[tgt_img[j]] @ tgtA[opts].t()
        b_top, a_top = int(sB.argmax()), int(sA.argmax())
        b_ok, a_ok = (b_top == correct_disp), (a_top == correct_disp)
        sel = {"improved": (not b_ok) and a_ok,
               "regressed": b_ok and (not a_ok),
               "both_wrong": (not b_ok) and (not a_ok),
               "both_right": b_ok and a_ok}[a.quadrant]
        if not sel:
            continue
        after_margin = float(sA[correct_disp] - max(float(sA[o]) for o in range(len(sA)) if o != correct_disp))
        before_margin = float(sB[correct_disp] - max(float(sB[o]) for o in range(len(sB)) if o != correct_disp))
        if a.quadrant == "improved":
            quality = after_margin
        elif a.quadrant == "regressed":
            quality = before_margin          # how strongly the before-ckpt had it right
        else:
            quality = abs(after_margin - before_margin)
        gi = tgt_img[j]
        options = []
        for disp, oi in enumerate(opts):
            options.append({"disp": disp, "text": tgts[oi], "is_correct": oi == j,
                            "sB": float(sB[disp]), "sA": float(sA[disp])})
        cases.append({"quality": quality, "tile": tiles[gi],
                      "global": globals_[gi], "question": caps[j], "options": options,
                      "b_pick": "ABCD"[b_top], "a_pick": "ABCD"[a_top]})

    cases.sort(key=lambda x: -x["quality"])
    cases = cases[:a.show]
    print(f"rendering {len(cases)} flip cases", file=sys.stderr)

    q = a.quadrant
    idx_lines = []
    rendered = []
    for i, c in enumerate(cases, 1):
        im = card(c, i, font, fontb, q)
        p = OUT_DIR / f"{q}_case_{i:02d}.png"
        im.save(p)
        rendered.append(im)
        corr = next(o["text"] for o in c["options"] if o["is_correct"])
        idx_lines.append(f"{p.name}\tQ: {c['question']}\tcorrect={corr}\t"
                         f"BEFORE->'{c['b_pick']}'  AFTER->'{c['a_pick']}'  [{q}]")
    (OUT_DIR / f"{q}_index.txt").write_text("\n".join(idx_lines) + "\n")
    if len(rendered) > 1:
        montage(rendered, cols=2).save(OUT_DIR / f"{q}_montage.png")
    print(f"wrote {len(cases)} '{q}' cards to {OUT_DIR}", file=sys.stderr)
    for l in idx_lines:
        print("  " + l, file=sys.stderr)


if __name__ == "__main__":
    main()
